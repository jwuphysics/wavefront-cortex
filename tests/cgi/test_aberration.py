import numpy as np
import pytest

from wavefront_cortex.cgi.aberration import PupilMap, lens_phase, trace_rays
from wavefront_cortex.cgi.instrument import (
    LENSES,
    MEAN_WAVELENGTH_M,
    PIXEL_PITCH_M,
    PUPIL_DIAMETER_M,
    ray_matrix,
)
from wavefront_cortex.cgi.propagation import ideal_lens_layer, lens_layer

RADIUS_M = PUPIL_DIAMETER_M / 2


@pytest.mark.parametrize("lens", [*LENSES, "IMAGING"])
def test_rays_near_the_axis_follow_the_ray_matrix(lens):
    small = 1e-6
    a, b = ray_matrix(lens)[0]
    assert trace_rays(lens, small, 0.0) / small == pytest.approx(a, abs=1e-5)
    assert trace_rays(lens, 0.0, small) / small == pytest.approx(b, abs=1e-6)


def test_phase_on_one_plane_reproduces_the_traced_rays(rng):
    height = rng.uniform(-1, 1, 200) * RADIUS_M
    angle = rng.uniform(-100, 100, 200) * MEAN_WAVELENGTH_M / PUPIL_DIAMETER_M
    a, b = ray_matrix("PUPIL")[0]
    moved = trace_rays("PUPIL", height, angle) - a * height - b * np.tan(angle)

    phase = lens_phase("PUPIL")
    slope = np.gradient(phase.path_m, phase.height_m)
    crossing = height + phase.plane_m * np.tan(angle)
    turned = np.sign(crossing) * np.interp(np.abs(crossing), phase.height_m, slope)
    expected = turned * (b - a * phase.plane_m)
    assert np.abs(moved).max() > 5 * PIXEL_PITCH_M
    np.testing.assert_allclose(moved, expected, atol=0.1 * PIXEL_PITCH_M)


def test_aberration_of_the_defocus_lenses_is_much_weaker():
    paths = {
        lens: np.interp(RADIUS_M, lens_phase(lens).height_m, lens_phase(lens).path_m)
        for lens in LENSES
    }
    strongest = max(abs(path) for lens, path in paths.items() if lens != "PUPIL")
    assert abs(paths["PUPIL"]) > 10 * strongest


def test_offset_lens_moves_and_enlarges_the_rim():
    row, column, radius = PupilMap(offset=(0.0, 0.15)).rim()
    assert radius == pytest.approx(1.009, abs=0.001)
    # Points far from the axis move most, so the image shifts away from the axis.
    assert column < -0.002
    assert row == pytest.approx(0, abs=1e-6)
    assert PupilMap(strength=0.0, offset=(0.0, 0.15)).rim() == pytest.approx((0, 0, 1))


@pytest.fixture(scope="module")
def settings():
    pupil_m = np.linspace(-1.14, 1.14, 352) * RADIUS_M
    return ray_matrix("PUPIL"), pupil_m, (pupil_m, 320, 2, MEAN_WAVELENGTH_M)


@pytest.mark.parametrize(("start", "offset"), [(0.5, 0.0), (0.8, 0.0), (-0.8, 0.15)])
def test_light_moves_as_the_rays_do(settings, rng, start, offset):
    matrix, pupil_m, sampling = settings
    phase, width_m = lens_phase("PUPIL"), 0.03 * RADIUS_M
    row, column = (
        np.exp(-(((pupil_m - x) / width_m / 2) ** 2)) for x in (0, start * RADIUS_M)
    )
    position = (np.arange(640) - 319.5) / 2
    centers = []
    for layer in (
        ideal_lens_layer(matrix, *sampling),
        lens_layer(matrix, phase, 1.0, (0.0, offset * RADIUS_M), *sampling),
    ):
        light = np.abs(layer.forward(np.outer(row, column))) ** 2
        centers.append(np.average(position, weights=light.sum(axis=0)))

    # Average the traced rays over the spot, which has grown by diffraction at the lens.
    grown_m = phase.plane_m * MEAN_WAVELENGTH_M / (4 * np.pi * width_m)
    spread = np.hypot(width_m, grown_m) / RADIUS_M
    rows, columns = rng.normal(0, spread, (2, 100000))
    columns += start
    moved = np.mean(PupilMap(offset=(0.0, offset)).position(rows, columns)[1] - columns)
    radius_px = abs(matrix[0, 0]) * RADIUS_M / PIXEL_PITCH_M
    assert centers[1] - centers[0] == pytest.approx(moved * radius_px, rel=0.03)


def test_layer_without_aberration_is_an_ideal_lens(settings):
    matrix, pupil_m, sampling = settings
    beam = np.exp(-(np.hypot(pupil_m[:, None], pupil_m) ** 8) / (0.8 * RADIUS_M) ** 8)
    layer = lens_layer(matrix, lens_phase("PUPIL"), 0.0, (0.0, 0.0), *sampling)
    actual, expected = layer.forward(beam), ideal_lens_layer(matrix, *sampling).forward(beam)
    np.testing.assert_allclose(
        np.abs(actual) ** 2, np.abs(expected) ** 2, atol=5e-3 * np.abs(expected).max() ** 2
    )
