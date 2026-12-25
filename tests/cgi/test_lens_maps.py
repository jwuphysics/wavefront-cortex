from dataclasses import replace

import numpy as np
import pytest

from wavefront_cortex.cgi import CgiCalibration, CgiNetwork, PupilField, StarImage
from wavefront_cortex.cgi.aperture import trace_aperture
from wavefront_cortex.cgi.data import FIT_PX, READ_NOISE_E
from wavefront_cortex.cgi.instrument import DEFOCUS_LENSES, LENSES
from wavefront_cortex.cgi.lens_fit import LensMapFit, _differentiate_map, expected_size_nm
from wavefront_cortex.cgi.lens_maps import LensMaps, iterate_terms, list_terms, zernike
from wavefront_cortex.cgi.linear import LinearProblem
from wavefront_cortex.cgi.network import pull_back, push_forward
from wavefront_cortex.cgi.solver import POLISHED, FieldFit

FLUX_E = 13000


def _maps(rng, order=4, size=1.0, beam=0.0):
    expected = expected_size_nm(order)
    return LensMaps(
        size * expected * rng.normal(size=(4, len(expected))), np.full((4, 2), beam)
    )


@pytest.fixture(scope="module")
def pupil_image():
    size = FIT_PX["PUPIL"]
    axis = np.arange(size) - (size - 1) / 2
    distance = np.hypot(axis[:, None], axis) / 149.5
    electrons = FLUX_E * ((distance < 1) & (distance > 0.3)).astype(float)
    bad = np.zeros(electrons.shape, bool)
    return StarImage("PUPIL", electrons, electrons + READ_NOISE_E**2, bad, (350, 360))


@pytest.fixture(scope="module")
def network(pupil_image):
    maps = _maps(np.random.default_rng(1))
    calibration = replace(CgiCalibration(), delayed_charge=0.0, lens_maps=maps)
    aperture = trace_aperture(pupil_image, calibration=calibration)
    return CgiNetwork(aperture, [pupil_image], calibration)


@pytest.fixture
def state(network, rng):
    shape = network.aperture.transmission.shape
    return PupilField(
        rng.normal(0, 5, shape).astype("f4"),
        rng.normal(0, 0.03, shape).astype("f4"),
        rng.normal(0, 0.5, (4, 2)),
    )


def _observe(network, state, rng, noise=1.0):
    """Simulated defocused images."""
    images = []
    for lens in DEFOCUS_LENSES:
        model = network.predict(lens, state)
        electrons = model * FLUX_E / np.percentile(model, 90)
        variance = (electrons + READ_NOISE_E**2) / 2
        noisy = electrons + noise * rng.normal(size=model.shape) * np.sqrt(variance)
        images.append(StarImage(lens, noisy, variance, np.zeros(model.shape, bool), (0, 0)))
    return images


def test_polynomials_are_orthonormal():
    axis = np.linspace(-1, 1, 401)
    radius, angle = np.hypot(axis[:, None], axis), np.arctan2(axis[:, None], axis)
    inside = radius < 1
    shapes = np.array([zernike(n, m, radius, angle)[inside] for n, m in list_terms(6)])
    products = shapes @ shapes.T / inside.sum()
    np.testing.assert_allclose(products, np.eye(len(shapes)), atol=0.02)


def test_map_is_the_sum_of_its_terms(rng):
    maps = _maps(rng, order=9)
    rows, columns = np.linspace(-2.4, 2.4, 60)[:, None], np.linspace(-2.4, 2.4, 50)[None, :]
    terms = np.array(list(iterate_terms(rows, columns, 9)))
    for lens, coefficients in zip(DEFOCUS_LENSES, maps.coefficients_nm, strict=True):
        expected = np.tensordot(coefficients, terms, 1)
        np.testing.assert_allclose(maps.path_nm(lens, rows, columns), expected, atol=2e-3)
    assert not terms[:, np.hypot(rows, columns) > 2.3].any()


def test_maps_survive_a_round_trip(tmp_path, rng):
    maps = _maps(rng, beam=3.0)
    maps.write(tmp_path / "maps.fits", visits="0116101005001001001")
    again = LensMaps.read(tmp_path / "maps.fits")
    np.testing.assert_array_equal(again.coefficients_nm, maps.coefficients_nm)
    np.testing.assert_array_equal(again.beam, maps.beam)
    assert again.order == 4


def test_incomplete_orders_are_refused():
    with pytest.raises(ValueError, match="whole Zernike orders"):
        _ = LensMaps(np.zeros((4, 5)), np.zeros((4, 2))).order


@pytest.mark.parametrize("curvature", [False, True])
def test_backward_pass_through_a_map_is_adjoint(network, state, rng, curvature):
    for lens in ("DEFOCUS1", "DEFOCUS4"):
        paths = network.paths(lens, state, curvature)
        response = network.response(lens, 0.1, curvature)
        change = rng.normal(size=(2, *state.amplitude.shape)).astype("f4")
        image = rng.normal(size=(FIT_PX[lens], FIT_PX[lens])).astype("f4")
        pushed = push_forward(paths, response, [p.field_change(*change) for p in paths])
        *maps, _ = pull_back(paths, response, image)
        expected = sum(np.vdot(c, m) for c, m in zip(change, maps, strict=True))
        assert np.vdot(pushed, image) == pytest.approx(expected, rel=1e-3)


def test_products_approximate_the_map(network, state):
    for lens in DEFOCUS_LENSES:
        (path,) = network.paths(lens, state, curvature=True)
        full = path.layer.full
        exact, ideal = full.forward(path.field), full.ideal.forward(path.field)
        error = np.linalg.norm(path.focal - exact)
        assert error < 0.5 * np.linalg.norm(ideal - exact)


def test_zero_maps_are_perfect_lenses(network, state):
    perfect = network.with_calibration(replace(network.calibration, lens_maps=None))
    maps = network.calibration.lens_maps
    zero = network.with_lens_maps(LensMaps(0 * maps.coefficients_nm, maps.beam))
    for lens in LENSES:
        np.testing.assert_allclose(zero.predict(lens, state), perfect.predict(lens, state))


def test_maps_stay_on_the_glass(network, pupil_image, rng):
    """When the star's image moves, the maps have to move across the beam."""
    flat = PupilField.flat(network.aperture)
    images = [pupil_image, *_observe(network, flat, rng)]
    images = [replace(image, origin=(380, 390)) for image in images]
    here = CgiNetwork(network.aperture, images, network.calibration)
    moved_images = [images[0], *(replace(i, origin=(390, 390)) for i in images[1:])]
    there = CgiNetwork(network.aperture, moved_images, network.calibration)
    shift = there.beam_shifts() - here.beam_shifts()
    # Ten pixels are 0.13 mm. The lens sits before the detector, so the beam moves by a
    # fraction of that, and against the image.
    assert (shift[:, 0] < -0.02).all()
    np.testing.assert_allclose(shift[:, 1], 0, atol=1e-12)
    radii = here._weights["DEFOCUS1"][0][2].radii
    maps = network.calibration.lens_maps
    row, column = there.beam_shifts()[0]
    expected = maps.path_nm("DEFOCUS1", radii[:, None] + row, radii[None, :] + column)
    layer = there._weights["DEFOCUS1"][0][2]
    actual = np.angle(1 + layer.change) * layer.wavelength_m / (2e-9 * np.pi)
    np.testing.assert_allclose(actual, expected, atol=0.01)


def test_map_gradient_matches_the_objective(network, state, rng):
    images = _observe(network, state, rng)
    maps = network.calibration.lens_maps
    other = network.with_lens_maps(LensMaps(0.8 * maps.coefficients_nm, maps.beam))
    fit = FieldFit(images, other, state)
    index = 1
    _, gradient = _differentiate_map(LinearProblem(fit, POLISHED), index)
    change = np.zeros_like(maps.coefficients_nm)
    change[index] = rng.normal(0, 0.05, len(gradient))
    values = []
    for sign in (1, -1):
        fit.network = other.with_lens_maps(
            LensMaps(0.8 * maps.coefficients_nm + sign * change, maps.beam)
        )
        values.append(LinearProblem(fit, POLISHED).objective())
    expected = -2 * gradient @ change[index]
    assert (values[0] - values[1]) / 2 == pytest.approx(expected, rel=0.03)


@pytest.mark.slow
def test_joint_fit_recovers_known_maps(network, rng):
    """Maps are recovered from the defocused images alone, apart from what lenses share."""
    fits = []
    maps = network.calibration.lens_maps
    zero = network.with_lens_maps(LensMaps(0 * maps.coefficients_nm, maps.beam))
    rows, columns = network.row_radii, network.column_radii
    for _ in range(2):
        wavefront = np.zeros_like(rows)
        for _ in range(8):
            frequency = rng.uniform(-30, 30, 2)
            phase = np.pi * (frequency[0] * rows + frequency[1] * columns)
            wavefront += 12 * np.sin(phase + rng.uniform(0, 6))
        truth = PupilField(
            (wavefront * network.aperture.is_open).astype("f4"), np.zeros_like(rows)
        )
        fits.append(FieldFit(_observe(network, truth, rng), zero, truth))
    joint = LensMapFit(fits)
    before = np.mean(joint.chi2())
    for _ in range(3):
        joint.update(25)
    assert np.mean(joint.chi2()) < 1.2 < before
    found, true = (
        m - m.mean(axis=0) for m in (joint.maps.coefficients_nm, maps.coefficients_nm)
    )
    # The outer part of the lenses is poorly lit, so compare the maps inside the beam.
    axis = np.linspace(-1, 1, 41)
    terms = np.array(list(iterate_terms(axis[:, None], axis[None, :], 4)))
    inside = np.hypot(axis[:, None], axis) < 0.95
    error, size = (
        np.tensordot(m, terms, 1)[:, inside].std(axis=1) for m in (found - true, true)
    )
    assert (error < 0.4 * size).all()
