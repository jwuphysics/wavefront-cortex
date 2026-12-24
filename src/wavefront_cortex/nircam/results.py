"""Save retrieved wavefronts as FITS files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from .. import __version__
from .data import WeakLensPair
from .instrument import PUPIL_DIAMETER_M
from .solver import RetrievalResult


def write_result(
    path: str | Path, pair: WeakLensPair, result: RetrievalResult, overwrite: bool = False
) -> None:
    """Save a retrieval as a FITS file.

    Parameters
    ----------
    path : str or Path
        Output file, with extensions OPD, MODEL, and RESIDUAL.
    pair : WeakLensPair
        The images that were fitted.
    result : RetrievalResult
    overwrite : bool
        Replace an existing file.
    """
    primary = fits.PrimaryHDU()
    header = primary.header
    header["DATE-OBS"] = (pair.date, "Start of the first exposure (UTC)")
    header["CREATOR"] = f"wavefront-cortex {__version__}"
    for lens, chi2, (x, y, defocus) in zip("PM", result.chi2, result.alignment, strict=True):
        header[f"CHI2_{lens}"] = (chi2, "Mean squared residual per pixel")
        header[f"XOFF_{lens}"] = (x, "[pix] Image shift along x")
        header[f"YOFF_{lens}"] = (y, "[pix] Image shift along y")
        header[f"DEFOC_{lens}"] = (defocus, "[um] Defocus offset from nominal")

    opd = fits.ImageHDU(result.opd_nm.astype("f4"), name="OPD")
    opd.header["BUNIT"] = "nm"
    opd.header["PUPLSCAL"] = (PUPIL_DIAMETER_M / result.opd_nm.shape[0], "[m/pix] Pupil scale")
    model = fits.ImageHDU(result.models.astype("f4"), name="MODEL")
    model.header["BUNIT"] = "MJy/sr"
    residual = np.where(pair.masked, np.nan, (pair.images - result.models) / pair.errors)
    residual_hdu = fits.ImageHDU(residual.astype("f4"), name="RESIDUAL")
    residual_hdu.header["COMMENT"] = "Data minus model, divided by the uncertainty"
    fits.HDUList([primary, opd, model, residual_hdu]).writeto(path, overwrite=overwrite)
