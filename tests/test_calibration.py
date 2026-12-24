import numpy as np
import pytest

from wavefront_cortex.nircam import Calibration
from wavefront_cortex.nircam.calibration import N_TERMS
from wavefront_cortex.nircam.instrument import load_bandpass, load_pupil


def test_calibration_survives_a_round_trip(tmp_path, rng):
    original = Calibration(amplitude_percent=rng.normal(size=(16, 16))).with_vector(
        rng.normal(size=N_TERMS)
    )
    path = tmp_path / "calibration.fits"
    original.write(path, detector="NRCA1")
    restored = Calibration.read(path)
    np.testing.assert_allclose(restored.to_vector(), original.to_vector())
    np.testing.assert_allclose(
        restored.amplitude_percent, original.amplitude_percent, rtol=1e-6
    )


def test_wrong_number_of_terms_is_rejected():
    with pytest.raises(ValueError, match="expected 27 terms"):
        Calibration().with_vector(np.zeros(3))


def test_shipped_geometry_agrees_with_the_published_values():
    """Compare with SIAF PRDOPSSOC-075, aperture NRCA1_FP6, which the fit never used."""
    calibration = Calibration.nrca1()
    assert calibration.axis_tilts_deg == pytest.approx((0.232, 0.172), abs=0.03)
    assert calibration.pixel_aspect == pytest.approx(0.0311453 / 0.0309940, abs=1e-3)


def test_pupil_has_22_pieces_and_unit_power():
    pupil = load_pupil()
    assert pupil.segments.max() == 22
    assert np.sum(pupil.amplitude**2) == pytest.approx(1.0)
    np.testing.assert_array_equal(pupil.segments > 0, pupil.mask)


def test_pupil_size_must_divide_the_native_map():
    with pytest.raises(ValueError, match="does not divide"):
        load_pupil(300)


@pytest.mark.parametrize("n_wavelengths", [1, 3, 5])
def test_bandpass_is_centered_on_f212n(n_wavelengths):
    wavelengths_m, weights = load_bandpass(n_wavelengths)
    assert weights.sum() == pytest.approx(1.0)
    assert np.sum(wavelengths_m * weights) == pytest.approx(2.12e-6, rel=0.01)
