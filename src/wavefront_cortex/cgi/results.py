"""Save retrieved pupil fields as FITS files, and read them back."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

from .aperture import Aperture
from .instrument import LENSES
from .network import PupilField


def write_field(
    path: str | Path, field: PupilField, aperture: Aperture, chi2: np.ndarray, **header
) -> None:
    """Save a pupil field.

    Parameters
    ----------
    path : str or Path
        Output file, with extensions WAVEFRONT, AMPLITUDE, APERTURE, OPEN, and INTERIOR. An
        existing file is replaced.
    field : PupilField
    aperture : Aperture
    chi2 : ndarray, shape (5,)
        Mean squared residual per pixel for each lens.
    **header
        Further keywords for the primary header.
    """
    primary = fits.PrimaryHDU()
    card = primary.header
    card.update({key.upper(): value for key, value in header.items()})
    for index, lens in enumerate(LENSES):
        card[f"CHI2_{index}"] = (chi2[index], f"Mean squared residual, {lens}")
    for index, (row, column) in enumerate(field.star_px, start=1):
        card[f"STARROW{index}"] = (row, f"[pix] Star in the DEFOCUS{index} cutout")
        card[f"STARCOL{index}"] = column
    card["JITTER"] = (field.jitter_px2, "[pix2] Image motion in DEFOCUS4")
    card["PUPILROW"] = (aperture.center_px[0], "[pix] Center of the pupil on EXCAM")
    card["PUPILCOL"] = aperture.center_px[1]
    card["RADIUS"] = (aperture.radius_px, "[pix] Radius of the pupil image")

    wavefront = fits.ImageHDU(field.wavefront_nm, name="WAVEFRONT")
    wavefront.header["BUNIT"] = "nm"
    wavefront.header["COMMENT"] = "In shadow, the imaginary part times wavelength / 2 pi"
    amplitude = fits.ImageHDU(field.amplitude, name="AMPLITUDE")
    amplitude.header["COMMENT"] = "Added to APERTURE"
    fits.HDUList(
        [
            primary,
            wavefront,
            amplitude,
            fits.ImageHDU(aperture.transmission, name="APERTURE"),
            fits.ImageHDU(aperture.is_open.astype("u1"), name="OPEN"),
            fits.ImageHDU(aperture.interior.astype("u1"), name="INTERIOR"),
        ]
    ).writeto(path, overwrite=True)


def read_field(path: str | Path) -> tuple[PupilField, Aperture, fits.Header]:
    """Read a file from `write_field`.

    Returns
    -------
    field : PupilField
    aperture : Aperture
    header : astropy.io.fits.Header
        Primary header, with chi-squared and any extra keywords.
    """
    with fits.open(path) as hdus:
        header = hdus[0].header
        star = [(header[f"STARROW{i}"], header[f"STARCOL{i}"]) for i in range(1, len(LENSES))]
        field = PupilField(
            wavefront_nm=hdus["WAVEFRONT"].data.astype(np.float32),
            amplitude=hdus["AMPLITUDE"].data.astype(np.float32),
            star_px=np.array(star),
            jitter_px2=header["JITTER"],
        )
        aperture = Aperture(
            transmission=hdus["APERTURE"].data.astype(np.float32),
            is_open=hdus["OPEN"].data.astype(bool),
            interior=hdus["INTERIOR"].data.astype(bool),
            center_px=(header["PUPILROW"], header["PUPILCOL"]),
            radius_px=header["RADIUS"],
        )
    return field, aperture, header
