import numpy as np
import pytest

from wavefront_cortex.cgi import CgiCalibration
from wavefront_cortex.cgi.instrument import (
    LENSES,
    MEAN_WAVELENGTH_M,
    PIXEL_PITCH_M,
    ray_matrix,
)
from wavefront_cortex.cgi.propagation import fresnel_weights, lens_weights, pixel_response


@pytest.mark.parametrize("distance_m", [0.02, 0.4, -1.1])
def test_weights_match_the_analytic_gaussian_beam(distance_m):
    waist = 0.4e-3
    x = np.linspace(-2.5e-3, 2.5e-3, 401)
    step = x[1] - x[0]
    weights = fresnel_weights(x, x, distance_m, MEAN_WAVELENGTH_M, 0.5 / step)
    actual = weights @ np.exp(-((x / waist) ** 2)) * step

    spread = 1 + 1j * MEAN_WAVELENGTH_M * distance_m / (np.pi * waist**2)
    expected = np.exp(-((x / waist) ** 2) / spread) / np.sqrt(spread)
    # The kernel leaves out a constant phase, which no image can show.
    overlap = np.vdot(actual, expected)
    actual = actual * overlap / abs(overlap)
    np.testing.assert_allclose(actual, expected, atol=1e-3)


@pytest.mark.parametrize("lens", LENSES)
def test_ray_matrix_conserves_etendue(lens):
    assert np.linalg.det(ray_matrix(lens)) == pytest.approx(1.0)


def test_imaging_lens_puts_the_star_in_focus():
    # In focus, where a ray lands depends on its angle and not on its height in the pupil.
    a, b = ray_matrix("IMAGING")[0]
    assert abs(a) < 0.01
    assert b == pytest.approx(0.26, abs=0.005)


def test_wider_air_gap_explains_the_two_detector_shifts():
    # All lenses should be as far from the detector as the defocus lenses. With 0.03 mm more
    # air inside, the pupil lens then images as it does with its own calibrated shift.
    calibration = CgiCalibration()
    alone = ray_matrix("PUPIL", detector_shift_m=calibration.pupil_lens_shift_mm / 1000)[0]
    shared = {"detector_shift_m": calibration.detector_shift_mm / 1000}
    with_gap = ray_matrix("PUPIL", air_gap_change_m=0.027e-3, **shared)[0]
    assert with_gap[1] / with_gap[0] == pytest.approx(alone[1] / alone[0], rel=0.01)
    assert with_gap[0] == pytest.approx(alone[0], rel=2e-3)


@pytest.mark.parametrize("lens", LENSES)
def test_lens_weights_conserve_energy(lens):
    pupil_m = np.linspace(-2.8e-3, 2.8e-3, 350)
    beam = np.exp(-((pupil_m / 1.2e-3) ** 8))
    weights = lens_weights(ray_matrix(lens), pupil_m, 320, 2, MEAN_WAVELENGTH_M)
    image = np.abs(weights @ beam) ** 2
    assert image.sum() == pytest.approx(np.sum(beam**2), rel=2e-3)


def test_center_moves_the_image():
    pupil_m = np.linspace(-2.8e-3, 2.8e-3, 350)
    beam = np.exp(-((pupil_m / 1.2e-3) ** 8))
    position = (np.arange(640) - 319.5) / 2
    centers = []
    for center_px in (0.0, 3.5):
        weights = lens_weights(
            ray_matrix("PUPIL"), pupil_m, 320, 2, MEAN_WAVELENGTH_M, center_px
        )
        centers.append(np.average(position, weights=np.abs(weights @ beam) ** 2))
    assert centers[1] - centers[0] == pytest.approx(3.5, abs=1e-3)


@pytest.mark.parametrize("variance_px2", [0.0, 0.3])
def test_pixels_keep_all_the_light(variance_px2):
    response = pixel_response(40, 2, variance_px2)
    inner = np.s_[:, 12:-12]
    np.testing.assert_allclose(response[inner].sum(axis=0), 1.0, atol=1e-5)


def test_pixel_response_has_the_requested_blur():
    distance = np.arange(41) - 20.0
    sharp, blurred = (pixel_response(41, 1, v)[:, 20] for v in (0.0, 0.5))
    widths = [np.average(distance**2, weights=response) for response in (sharp, blurred)]
    # A pixel is itself a square of variance 1/12.
    assert widths[1] == pytest.approx(0.5 + 1 / 12, rel=1e-2)
    assert widths[0] == 0


def test_pixel_pitch():
    assert PIXEL_PITCH_M == 13e-6
