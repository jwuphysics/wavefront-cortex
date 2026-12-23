"""Find, download, and read NIRCam weak-lens pairs.

Calibrated NIRCam files are about 118 MB each, and the star covers less than one percent
of the detector. `fetch_strip` therefore reads only the detector rows around the star
from the public copy of the archive on Amazon Web Services.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS, FITSFixedWarning

from .instrument import LENSES

logger = logging.getLogger(__name__)

ARCHIVE_URL = "https://stpubdata.s3.us-east-1.amazonaws.com/jwst/public"

SATURATION_MJY_SR = 12000.0
"""Brightest usable pixel value, as adopted by camino."""

# Small blocks keep the cost of reading a header close to the size of the header.
_READ_OPTIONS = {
    "block_size": 2**16,
    "cache_type": "readahead",
    "client_kwargs": {"trust_env": True},
}


@dataclass(frozen=True)
class WeakLensPair:
    """Matched WLP8 and WLM8 images of one star.

    Attributes
    ----------
    images : ndarray, shape (2, n, n)
        Surface brightness in MJy/sr, in the order of `wavefront_cortex.instrument.LENSES`.
    errors : ndarray, shape (2, n, n)
        Pipeline uncertainties, in the same units.
    masked : ndarray of bool, shape (2, n, n)
        True for pixels to ignore.
    date : str
        Start of the first exposure, in UTC.
    """

    images: np.ndarray
    errors: np.ndarray
    masked: np.ndarray
    date: str = ""

    def with_holdout(self, fraction: float, seed: int = 0, block: int = 4) -> WeakLensPair:
        """Hide a random set of pixel blocks, for testing a fit on unseen data.

        Blocks are hidden rather than single pixels because neighboring pixels share so
        much light that a fit can predict an isolated one without understanding it.

        Parameters
        ----------
        fraction : float
            Share of blocks to hide.
        seed : int
            Seed of the random generator.
        block : int
            Block width in pixels.

        Returns
        -------
        WeakLensPair
        """
        rng = np.random.default_rng(seed)
        n_blocks = self.images.shape[-1] // block
        hidden = np.stack(
            [
                np.kron(rng.random((n_blocks, n_blocks)) < fraction, np.ones((block, block)))
                for _ in LENSES
            ]
        )
        return WeakLensPair(self.images, self.errors, self.masked | (hidden > 0), self.date)


def read_pair(wlp8_path: str | Path, wlm8_path: str | Path, size: int = 128) -> WeakLensPair:
    """Read a weak-lens pair from calibrated files or strips.

    The images are cut out with camino's own routines, so both codes see exactly the same
    pixels.

    Parameters
    ----------
    wlp8_path, wlm8_path : str or Path
        Stage 2 ``cal`` products, or strips saved by `fetch_strip`.
    size : int
        Width of the cutout around the star, in pixels.

    Returns
    -------
    WeakLensPair
    """
    # camino loads JAX and STPSF on import, which nothing else in this module needs.
    from camino.core import cutout_around_defocused_psf_multi, extract_cutout

    images, errors, masked, dates = [], [], [], []
    for lens, path in zip(LENSES, (wlp8_path, wlm8_path), strict=True):
        with fits.open(path) as hdus:
            header = hdus[0].header
            if header["PUPIL"].strip().upper() != lens:
                raise ValueError(f"{path} was taken with {header['PUPIL']}, not {lens}")
            image, center = cutout_around_defocused_psf_multi(hdus["SCI"].data, size=size)
            error, _ = extract_cutout(hdus["ERR"].data, center, size)
            dates.append(header.get("DATE-BEG", header.get("DATE-OBS", "")))
        image = np.asarray(image, dtype=float)
        error = np.asarray(error, dtype=float)
        bad = ~np.isfinite(image) | ~np.isfinite(error) | (error <= 0)
        bad |= np.nan_to_num(image) > SATURATION_MJY_SR
        images.append(np.where(bad, 0.0, image))
        errors.append(np.where(bad, 1.0, error))
        masked.append(bad)
    return WeakLensPair(np.stack(images), np.stack(errors), np.stack(masked), min(dates))


def fetch_strip(
    exposure: str,
    detector: str = "nrca1",
    directory: str | Path = "data",
    half_height: int = 170,
) -> Path:
    """Download the detector rows around the target star.

    Parameters
    ----------
    exposure : str
        Exposure name, for example ``jw07464177001_03105_00001``.
    detector : str
        Detector name.
    directory : str or Path
        Where to save the strip. An existing strip is reused.
    half_height : int
        Rows to keep on each side of the star.

    Returns
    -------
    Path
        FITS file with the original primary header and the SCI and ERR strips.
    """
    directory = Path(directory)
    output = directory / f"{exposure}_{detector}_strip.fits"
    if output.exists():
        return output

    program, visit = exposure[:7], exposure.split("_")[0]
    url = f"{ARCHIVE_URL}/{program}/{visit}/{exposure}_{detector}_cal.fits"
    with fits.open(url, use_fsspec=True, fsspec_kwargs=_READ_OPTIONS) as remote:
        primary = remote[0].header
        science = remote["SCI"]
        with warnings.catch_warnings():
            # The headers predate a FITS convention for observatory position. astropy
            # repairs them, and the repair does not affect sky coordinates.
            warnings.simplefilter("ignore", FITSFixedWarning)
            wcs = WCS(science.header).celestial
        _, row = wcs.all_world2pix(primary["TARG_RA"], primary["TARG_DEC"], 0)

        n_rows = science.header["NAXIS2"]
        start = int(np.clip(row - half_height, 0, max(n_rows - 2 * half_height, 0)))
        rows = slice(start, start + 2 * half_height)
        strips = [
            fits.ImageHDU(np.asarray(remote[name].section[rows, :], dtype="f4"), name=name)
            for name in ("SCI", "ERR")
        ]
        hdus = fits.HDUList([fits.PrimaryHDU(header=primary), *strips])

    hdus[0].header["STRIPROW"] = (start, "First detector row (0-based) in this strip")
    for hdu in strips:
        hdu.header["BUNIT"] = "MJy/sr"
    directory.mkdir(parents=True, exist_ok=True)
    hdus.writeto(output, output_verify="silentfix")
    logger.info("saved %s", output)
    return output


def find_pairs(start: str, end: str, detector: str = "nrca1") -> Table:
    """List routine wavefront-sensing pairs in the MAST archive.

    Parameters
    ----------
    start, end : str
        Date range, for example ``"2025-01-01"``.
    detector : str
        NRCA1 has been used since December 2024, and NRCA3 before that.

    Returns
    -------
    astropy.table.Table
        Columns ``date``, ``wlp8``, ``wlm8``, and ``detector``, in time order.
    """
    # Imported here so that everything else works offline.
    from astroquery.mast import MastMissions

    rows = MastMissions(mission="jwst").query_criteria(
        detector=detector.upper(),
        exp_type="NRC_IMAGE",
        opticalElements="*F212N*",
        date_obs=f"{start}..{end}",
        limit=5000,
        select_cols=["fileSetName", "date_obs", "opticalElements"],
    )
    visits: dict[str, dict[str, str]] = {}
    for row in sorted(rows, key=lambda row: str(row["date_obs"])):
        name = str(row["fileSetName"])
        lens = next((lens for lens in LENSES if lens in str(row["opticalElements"])), None)
        # Activity 031 marks routine monitoring. Science programs also use the lenses,
        # but with subarrays and dithers that this package does not handle.
        if lens is None or not name.partition("_")[2].startswith("031"):
            continue
        visit = visits.setdefault(name.split("_")[0], {"date": str(row["date_obs"])})
        visit.setdefault(lens, name)
    complete = [visit for visit in visits.values() if all(lens in visit for lens in LENSES)]
    return Table(
        {
            "date": [visit["date"] for visit in complete],
            "wlp8": [visit["WLP8"] for visit in complete],
            "wlm8": [visit["WLM8"] for visit in complete],
            "detector": [detector.lower()] * len(complete),
        }
    )
