import numpy as np
import pytest
from astropy.io import fits

from wavefront_cortex.nircam import data, fetch_strip, read_pair


@pytest.fixture
def calibrated_files(tmp_path, simulated_pair):
    """Two full-frame files in the archive's layout, with a star off center."""
    rng = np.random.default_rng(0)
    paths = []
    for lens, image in zip(("WLP8", "WLM8"), simulated_pair.images, strict=True):
        activity = "03105" if lens == "WLP8" else "03104"
        exposure = f"jw07464177001_{activity}_00001"
        frame = rng.normal(0, 1, (1024, 1024)).astype("f4")
        frame[600:728, 500:628] += image * 5000 / image.max()

        primary = fits.PrimaryHDU()
        primary.header["PUPIL"] = lens
        primary.header["DATE-BEG"] = "2025-12-17T08:00:43"
        primary.header["TARG_RA"], primary.header["TARG_DEC"] = 10.0, 20.0
        science = fits.ImageHDU(frame, name="SCI")
        science.header.update(
            CTYPE1="RA---TAN",
            CTYPE2="DEC--TAN",
            CRVAL1=10.0,
            CRVAL2=20.0,
            CRPIX1=564.5,
            CRPIX2=664.5,
            CDELT1=-8.6e-6,
            CDELT2=8.6e-6,
        )
        error = fits.ImageHDU(np.full_like(frame, 2.0), name="ERR")

        folder = tmp_path / "jw07464" / "jw07464177001"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{exposure}_nrca1_cal.fits"
        fits.HDUList([primary, science, error]).writeto(path)
        paths.append(path)
    return paths


def test_read_pair_masks_bad_pixels(calibrated_files):
    with fits.open(calibrated_files[0], mode="update") as hdus:
        hdus["SCI"].data[660, 560] = np.nan
        hdus["SCI"].data[665, 565] = 2 * data.SATURATION_MJY_SR
    pair = read_pair(*calibrated_files)
    assert pair.images.shape == (2, 128, 128)
    assert pair.masked[0].sum() == 2
    assert pair.masked[1].sum() == 0
    assert np.isfinite(pair.images).all()
    assert pair.date.startswith("2025-12-17")


def test_lenses_in_the_wrong_order_are_rejected(calibrated_files):
    with pytest.raises(ValueError, match="not WLP8"):
        read_pair(*reversed(calibrated_files))


def test_strip_gives_the_same_cutout_as_the_full_frame(
    calibrated_files, tmp_path, monkeypatch
):
    monkeypatch.setattr(data, "ARCHIVE_URL", f"file://{tmp_path}")
    monkeypatch.setattr(data, "_READ_OPTIONS", {})
    exposures = [path.name.removesuffix("_nrca1_cal.fits") for path in calibrated_files]
    strips = [fetch_strip(name, directory=tmp_path / "strips") for name in exposures]
    assert fits.getheader(strips[0], "SCI")["NAXIS2"] == 340

    from_strips = read_pair(*strips)
    from_frames = read_pair(*calibrated_files)
    np.testing.assert_array_equal(from_strips.images, from_frames.images)


def test_holdout_hides_the_requested_fraction(simulated_pair):
    held_out = simulated_pair.with_holdout(0.1)
    assert held_out.masked.mean() == pytest.approx(0.1, abs=0.02)
    np.testing.assert_array_equal(held_out.images, simulated_pair.images)
