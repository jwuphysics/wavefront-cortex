from dataclasses import replace

import numpy as np
import pytest

from wavefront_cortex.cgi import (
    CgiCalibration,
    CgiNetwork,
    PupilField,
    StarImage,
    trace_aperture,
)
from wavefront_cortex.cgi.aberration import PupilMap
from wavefront_cortex.cgi.data import FIT_PX, READ_NOISE_E
from wavefront_cortex.cgi.instrument import LENSES
from wavefront_cortex.cgi.network import pull_back, push_forward


def _pupil_image(radius_px=149.5, center=(0.4, -0.7), inner=0.3):
    """A ring with one strut, blurred by the size of a pixel."""
    size = FIT_PX["PUPIL"]
    fine = (np.arange(4 * size) + 0.5) / 4 - size / 2
    rows, columns = np.meshgrid(fine - center[0], fine - center[1], indexing="ij")
    distance = np.hypot(rows, columns) / radius_px
    is_open = (distance < 1) & (distance > inner) & ~((np.abs(rows) < 4) & (columns > 0))
    electrons = 13000 * is_open.reshape(size, 4, size, 4).mean(axis=(1, 3))
    variance = electrons + READ_NOISE_E**2
    return StarImage(
        "PUPIL", electrons, variance, np.zeros_like(is_open[::4, ::4]), (350, 360)
    )


@pytest.fixture(scope="module")
def pupil_image():
    return _pupil_image()


@pytest.fixture(scope="module")
def aperture(pupil_image):
    return trace_aperture(pupil_image, calibration=CgiCalibration.ideal())


@pytest.fixture(scope="module")
def cgi_network(aperture, pupil_image):
    return CgiNetwork(aperture, [pupil_image])


@pytest.fixture
def state(aperture, rng):
    shape = aperture.transmission.shape
    return PupilField(
        wavefront_nm=rng.normal(0, 20, shape).astype("f4"),
        amplitude=rng.normal(0, 0.05, shape).astype("f4"),
        star_px=rng.normal(0, 1, (4, 2)),
        jitter_px2=0.2,
    )


def test_aperture_is_traced_on_the_pupil_image(aperture):
    middle = (FIT_PX["PUPIL"] - 1) / 2
    assert aperture.radius_px == pytest.approx(149.5, abs=0.1)
    assert aperture.center_px == pytest.approx(
        (350 + middle + 0.4, 360 + middle - 0.7), abs=0.1
    )
    rows, columns = np.meshgrid(aperture.radii, aperture.radii, indexing="ij")
    distance = np.hypot(rows, columns)
    assert aperture.is_open[(distance > 0.35) & (distance < 0.95) & (columns < -0.1)].all()
    assert not aperture.is_open[(distance < 0.25) | (distance > 1.05)].any()
    assert not aperture.is_open[(np.abs(rows) < 0.01) & (columns > 0)].any()


def test_tracing_undoes_the_distortion_of_the_pupil_lens():
    # A centered lens images circles as circles, but not in proportion to their size.
    edges = [float(PupilMap().position(0.0, radius)[1]) for radius in (0.6, 1.0)]
    image = _pupil_image(center=(0.0, 0.0), inner=edges[0] / edges[1])
    # The ring is not blurred by the readout, so there is no delayed charge to undo.
    centered = replace(CgiCalibration(), pupil_lens_offset=(0.0, 0.0), delayed_charge=0.0)
    inner = []
    for calibration in (centered, CgiCalibration.ideal()):
        aperture = trace_aperture(image, calibration=calibration)
        rows, columns = np.meshgrid(aperture.radii, aperture.radii, indexing="ij")
        # Measure the hole from its area, on the side without a strut.
        inside = (np.hypot(rows, columns) < 0.8) & (columns < 0)
        inner.append(0.8 * np.sqrt(1 - aperture.transmission[inside].mean()))
    assert inner[0] == pytest.approx(0.6, abs=0.003)
    assert inner[0] - inner[1] == pytest.approx(0.6 - edges[0] / edges[1], abs=3e-4)


@pytest.mark.parametrize("lens", LENSES)
def test_backward_pass_is_adjoint(cgi_network, state, rng, lens):
    paths = cgi_network.paths(lens, state)
    response = cgi_network.response(lens, state.jitter_px2)
    change = rng.normal(size=(2, *state.amplitude.shape)).astype("f4")
    image = rng.normal(size=(FIT_PX[lens], FIT_PX[lens])).astype("f4")
    pushed = push_forward(paths, response, [p.field_change(*change) for p in paths])
    *maps, phase = pull_back(paths, response, image)
    expected = sum(np.vdot(c, p) for c, p in zip(change, maps, strict=True))
    assert np.vdot(pushed, image) == pytest.approx(expected, rel=1e-4)

    pushed = push_forward(paths, response, [p.phase_change(change[0]) for p in paths])
    assert np.vdot(pushed, image) == pytest.approx(np.vdot(change[0], phase), rel=1e-4)


@pytest.mark.parametrize("lens", ["PUPIL", "DEFOCUS2"])
def test_linearized_pass_matches_finite_difference(cgi_network, state, rng, lens):
    shape = state.amplitude.shape
    wavefront = rng.normal(0, 1, shape).astype("f4")
    amplitude = rng.normal(0, 0.01, shape).astype("f4")
    step = np.float32(0.02)
    above, below = (
        cgi_network.predict(
            lens,
            replace(
                state,
                wavefront_nm=state.wavefront_nm + sign * step * wavefront,
                amplitude=state.amplitude + sign * step * amplitude,
            ),
        )
        for sign in (1, -1)
    )
    paths = cgi_network.paths(lens, state)
    changes = [p.field_change(wavefront, amplitude) for p in paths]
    actual = push_forward(paths, cgi_network.response(lens, state.jitter_px2), changes)
    expected = (above - below) / (2 * step)
    np.testing.assert_allclose(actual, expected, atol=0.01 * np.abs(expected).max())


def test_readout_delay_moves_light_toward_higher_columns(aperture, pupil_image):
    flat = PupilField.flat(aperture)
    center = []
    for fraction in (0.0, 0.1):
        calibration = replace(CgiCalibration(), delayed_charge=fraction)
        network = CgiNetwork(aperture, [pupil_image], calibration)
        image = network.predict("DEFOCUS2", flat)
        pixels = np.arange(len(image))
        center.append([image.sum(axis=1 - axis) @ pixels / image.sum() for axis in (0, 1)])
    shift = np.subtract(*center[::-1])
    assert shift[0] == pytest.approx(0, abs=1e-3)
    assert shift[1] == pytest.approx(0.1 / (1 - np.exp(-1 / 2.5)), rel=0.02)


def test_images_choose_the_readout_delay_by_date(aperture, pupil_image):
    early = CgiNetwork(aperture, [replace(pupil_image, date="2026-10-14T00:00:00")])
    late = CgiNetwork(aperture, [replace(pupil_image, date="2026-12-07T00:00:00")])
    assert 0 < early.delayed_charge < late.delayed_charge


def test_star_position_moves_every_image_by_one_pixel(cgi_network, aperture):
    flat = PupilField.flat(aperture)
    moved = replace(flat, star_px=np.tile([1.0, 0.0], (4, 1)))
    for lens in LENSES[1:]:
        still = cgi_network.predict(lens, flat)
        shifted = cgi_network.predict(lens, moved)
        np.testing.assert_allclose(shifted[1:], still[:-1], atol=0.02 * still.max())


def test_light_in_the_shadow_reaches_the_defocused_images(cgi_network, aperture):
    flat = PupilField.flat(aperture)
    distance = np.hypot(cgi_network.row_radii, cgi_network.column_radii)
    amplitude = np.where(distance < 0.1, 0.05, 0).astype("f4")
    faint = replace(flat, amplitude=amplitude)
    # At 5% amplitude the light is 0.25% as bright as the open pupil, but it changes the
    # defocused image much more, because it interferes with the rest.
    pupil = cgi_network.predict("PUPIL", faint) - cgi_network.predict("PUPIL", flat)
    defocused = cgi_network.predict("DEFOCUS3", flat)
    change = cgi_network.predict("DEFOCUS3", faint) - defocused
    assert pupil.max() < 0.004 * cgi_network.predict("PUPIL", flat).max()
    assert np.abs(change).max() > 0.01 * defocused.max()


def test_wavefront_in_the_shadow_is_the_imaginary_part(aperture):
    flat = PupilField.flat(aperture)
    ones = np.ones_like(flat.amplitude)
    field = replace(flat, wavefront_nm=ones).complex_field(aperture)
    shadow = ~aperture.is_open
    np.testing.assert_allclose(field.imag[shadow], 2 * np.pi / 574.49, rtol=1e-4)
    np.testing.assert_allclose(field.real[shadow], aperture.transmission[shadow], atol=1e-6)
