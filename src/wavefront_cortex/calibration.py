"""Instrument terms that are fitted once and then held fixed.

These describe how the real camera departs from the ideal optics: a slightly rotated
detector, pixels that are not square, a small difference between the two weak lenses,
and an uneven amplitude across the mirror.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from importlib.resources import files
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

N_LENS_TERMS = 20


@dataclass(frozen=True)
class TermGroup:
    """A set of related calibration terms.

    Attributes
    ----------
    name : str
        Matching attribute of `Calibration`.
    size : int
        Number of terms.
    prior_sigma : tuple of float
        Width of the zero-centered Gaussian prior on each term. The priors are much
        wider than the fitted values. They only stop terms that the data cannot
        separate, such as plate scale and defocus, from drifting together.
    unit : str
        FITS-style unit string.
    """

    name: str
    size: int
    prior_sigma: tuple[float, ...]
    unit: str


TERM_GROUPS = (
    TermGroup("shear_percent", 2, (1.0,) * 2, "percent"),
    TermGroup("scale_percent", 2, (1.0,) * 2, "percent"),
    TermGroup("pixel_blur_px2", 2, (0.3,) * 2, "pix2"),
    TermGroup("charge_spreading", 1, (1.0,), ""),
    # The first eight are familiar low-order aberrations. The rest are finer and are
    # expected to be smaller.
    TermGroup("lens_difference_nm", N_LENS_TERMS, (30.0,) * 8 + (15.0,) * 12, "nm"),
)

N_TERMS = sum(group.size for group in TERM_GROUPS)
PRIOR_SIGMA = np.concatenate([group.prior_sigma for group in TERM_GROUPS])


@dataclass(frozen=True)
class Calibration:
    """Fixed instrument terms used by `wavefront_cortex.network.WeakLensNetwork`.

    Attributes
    ----------
    shear_percent : ndarray, shape (2,)
        Shift of detector rows along x, and of columns along y, per pixel of distance
        from the center. Equal and opposite values are a rotation.
    scale_percent : ndarray, shape (2,)
        Departure of the x and y pixel scales from the nominal value.
    pixel_blur_px2 : ndarray, shape (2,)
        Gaussian variance along x and y, for charge diffusion and pointing jitter.
    charge_spreading : ndarray, shape (1,)
        Strength of the flux-dependent spreading known as the brighter-fatter effect.
    lens_difference_nm : ndarray, shape (20,)
        Coefficients of the wavefront difference between WLP8 and WLM8.
    amplitude_percent : ndarray or None
        Logarithmic amplitude map across the mirror, in percent.
    """

    shear_percent: np.ndarray = field(default_factory=lambda: np.zeros(2))
    scale_percent: np.ndarray = field(default_factory=lambda: np.zeros(2))
    pixel_blur_px2: np.ndarray = field(default_factory=lambda: np.zeros(2))
    charge_spreading: np.ndarray = field(default_factory=lambda: np.zeros(1))
    lens_difference_nm: np.ndarray = field(default_factory=lambda: np.zeros(N_LENS_TERMS))
    amplitude_percent: np.ndarray | None = None

    def to_vector(self) -> np.ndarray:
        """Return all terms except the amplitude map as one vector."""
        return np.concatenate([getattr(self, group.name) for group in TERM_GROUPS])

    def with_vector(self, vector: np.ndarray) -> Calibration:
        """Return a copy whose terms are taken from ``vector``."""
        if len(vector) != N_TERMS:
            raise ValueError(f"expected {N_TERMS} terms, got {len(vector)}")
        stops = np.cumsum([group.size for group in TERM_GROUPS])[:-1]
        parts = np.split(np.asarray(vector, dtype=float), stops)
        names = [group.name for group in TERM_GROUPS]
        return replace(self, **dict(zip(names, parts, strict=True)))

    @property
    def axis_tilts_deg(self) -> tuple[float, float]:
        """Tilt of the pixel rows and of the pixel columns, in degrees."""
        column_tilt, row_tilt = np.degrees(np.arctan(self.shear_percent / 100))
        return abs(row_tilt), abs(column_tilt)

    @property
    def pixel_aspect(self) -> float:
        """Ratio of pixel height to pixel width."""
        width, height = 1 + self.scale_percent / 100
        return height / width

    def write(self, path: str | Path, overwrite: bool = False, **header) -> None:
        """Write the calibration to a FITS file.

        Parameters
        ----------
        path : str or Path
            Output file.
        overwrite : bool
            Replace an existing file.
        **header
            Extra primary-header keywords, such as the source observations.
        """
        rows = [
            (group.name, index, value, group.unit)
            for group in TERM_GROUPS
            for index, value in enumerate(getattr(self, group.name))
        ]
        terms = Table(rows=rows, names=("GROUP", "INDEX", "VALUE", "UNIT"))

        primary = fits.PrimaryHDU()
        primary.header.update({key.upper(): value for key, value in header.items()})
        hdus = fits.HDUList([primary, fits.table_to_hdu(terms)])
        hdus[1].name = "TERMS"
        if self.amplitude_percent is not None:
            image = fits.ImageHDU(self.amplitude_percent.astype("f4"), name="AMPLITUDE")
            image.header["BUNIT"] = "percent"
            hdus.append(image)
        hdus.writeto(path, overwrite=overwrite)

    @classmethod
    def read(cls, path: str | Path) -> Calibration:
        """Read a calibration written by `write`."""
        with fits.open(path) as hdus:
            vector = np.asarray(hdus["TERMS"].data["VALUE"], dtype=float)
            amplitude = None
            if "AMPLITUDE" in hdus:
                amplitude = np.asarray(hdus["AMPLITUDE"].data, dtype=float)
        return cls(amplitude_percent=amplitude).with_vector(vector)

    @classmethod
    def nrca1(cls) -> Calibration:
        """Return the calibration shipped for detector NRCA1.

        It was fitted to the pair taken on 2025 December 17 and applies to the
        wavefront-sensing field point used since December 2024.
        """
        path = files("wavefront_cortex").joinpath("data", "calibration_nrca1.fits")
        return cls.read(str(path))
