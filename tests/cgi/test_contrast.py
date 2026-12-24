import numpy as np
import pytest

from wavefront_cortex.cgi.aperture import Aperture, grid_radii
from wavefront_cortex.cgi.contrast import contrast_image, radial_contrast, speckle_field


@pytest.fixture(scope="module")
def disk():
    radii = grid_radii(160)
    distance = np.hypot(radii[:, None], radii[None, :])
    is_open = distance < 1
    return Aperture(is_open.astype("f4"), is_open, is_open, (0.0, 0.0), 70.0)


def test_unaberrated_star_has_unit_peak_and_airy_rings(disk):
    image, separations = contrast_image(disk.transmission.astype(complex), disk, 5.0, 401)
    middle = len(separations) // 2
    assert image[middle, middle] == pytest.approx(1.0)
    first_dark_ring = np.argmin(np.abs(separations - 1.22))
    assert image[middle, first_dark_ring] < 2e-4
    # The first bright ring of an Airy pattern peaks at 1.75%.
    ring = image[middle][(separations > 1.3) & (separations < 2.1)]
    assert ring.max() == pytest.approx(0.0175, rel=0.05)


def test_ripple_makes_speckles_at_its_own_frequency(disk):
    cycles, phase_rad = 8.0, 0.02
    ripple = phase_rad * np.sin(np.pi * cycles * disk.radii)[None, :]
    field = disk.transmission * np.exp(1j * ripple)
    image, separations = contrast_image(speckle_field(field, disk), disk)
    middle = len(separations) // 2
    at_speckle = np.argmin(np.abs(separations - cycles))
    assert image[middle, at_speckle] == pytest.approx((phase_rad / 2) ** 2, rel=0.02)


def test_ideal_coronagraph_ignores_pointing_focus_and_brightness(disk):
    rows, columns = disk.radii[:, None], disk.radii[None, :]
    phase = 0.4 + 0.3 * rows - 0.2 * columns + 0.25 * (rows**2 + columns**2)
    field = 1.1 * disk.transmission * np.exp(1j * phase)
    image, _ = contrast_image(speckle_field(field, disk), disk)
    assert image.max() < 1e-12


def test_identical_measurements_leave_no_speckles(disk, rng):
    phase = rng.normal(0, 0.1, disk.transmission.shape)
    field = disk.transmission * np.exp(1j * phase)
    assert np.abs(speckle_field(field, disk, reference=field)).max() < 1e-12


def test_radial_average_uses_the_right_rings():
    separations = np.linspace(-10, 10, 201)
    distance = np.hypot(separations[:, None], separations[None, :])
    profile = radial_contrast(distance, separations, np.array([2.0, 3.0, 4.0]))
    assert profile == pytest.approx([2.53, 3.52], abs=0.02)
