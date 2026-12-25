"""Aberrations of the defocus lenses, measured in flight.

Each defocus lens adds a small aberration of its own, 2 to 5 nm RMS across the beam. Here it is
an extra optical path on the glass, written as a sum of Zernike polynomials. The maps are the
same in every visit and stay in place on the glass, while the beam moves with the star.

The images do not show everything about a lens. An aberration that all lenses share looks like
an error of the telescope, tilt only moves the image, and focus is nearly the same as a change
of the distance to the detector. The fit of the maps leaves out tilt, and picks the smallest
maps that explain the images.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import factorial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from astropy.io import fits

from .instrument import (
    DEFOCUS_LENSES,
    PIXEL_PITCH_M,
    PUPIL_DIAMETER_M,
    distance_to_glass,
    ray_matrix,
)

if TYPE_CHECKING:
    from .aperture import Aperture
    from .data import StarImage

MEASURED_PATH = Path(__file__).with_name("lens_maps.fits")

EXTENT, FADE = 2.0, 0.3
"""Radius of the maps, and the width over which they fade to zero beyond it, in pupil radii.

Fine structure in the pupil scatters light out to about two radii on the lenses. A sharp edge
would displace some of that light.
"""


@dataclass(frozen=True, eq=False)
class LensMaps:
    """Optical path that each defocus lens adds.

    Attributes
    ----------
    coefficients_nm : ndarray, shape (4, n_terms)
        Zernike coefficients of each lens, in the order of `list_terms`. A polynomial with
        coefficient 1 has an RMS of 1 nm over the disk of `EXTENT` pupil radii.
    beam : ndarray, shape (4, 2)
        Row and column where the beam crossed each lens when the maps were measured, from
        `locate_beam`.
    """

    coefficients_nm: np.ndarray
    beam: np.ndarray

    @classmethod
    @lru_cache
    def measured(cls) -> LensMaps:
        """Return the maps that come with the package."""
        return cls.read(MEASURED_PATH)

    @classmethod
    def read(cls, path: str | Path) -> LensMaps:
        """Read a file from `write`."""
        with fits.open(path) as hdus:
            return cls(*(hdus[name].data.astype(float) for name in ("ZERNIKE", "BEAM")))

    def write(self, path: str | Path, **header) -> None:
        """Save the maps as a FITS file, with extra header keywords."""
        zernike_hdu = fits.ImageHDU(self.coefficients_nm, name="ZERNIKE")
        zernike_hdu.header["BUNIT"] = "nm"
        zernike_hdu.header["EXTENT"] = (EXTENT, "Radius of the polynomials, pupil radii")
        primary = fits.PrimaryHDU()
        primary.header.update({key.upper(): value for key, value in header.items()})
        beam = fits.ImageHDU(self.beam, name="BEAM")
        fits.HDUList([primary, zernike_hdu, beam]).writeto(path, overwrite=True)

    @property
    def order(self) -> int:
        """Highest order of the polynomials."""
        n_terms = self.coefficients_nm.shape[1]
        order = round((np.sqrt(8 * (n_terms + 3) + 1) - 3) / 2)
        if len(list_terms(order)) != n_terms:
            raise ValueError(f"{n_terms} terms do not fill whole Zernike orders")
        return order

    def path_nm(self, lens: str, rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
        """Evaluate the map of one lens.

        Parameters
        ----------
        lens : str
        rows, columns : ndarray
            Points on the glass, in pupil radii from the place where the beam crossed the lens
            when the maps were measured. They are broadcast together.
        """
        radius, angle, fade = _polar(rows, columns)
        profile_radius = np.linspace(0, 1, 2001)
        profiles: dict[int, np.ndarray] = {}
        coefficients = self.coefficients_nm[DEFOCUS_LENSES.index(lens)]
        # Terms with the same azimuthal frequency share one radial profile.
        for (n, m), value in zip(list_terms(self.order), coefficients, strict=True):
            along = zernike(n, m, profile_radius, 0.0 if m >= 0 else np.pi / (2 * abs(m)))
            profiles[m] = profiles.get(m, 0.0) + value * along
        path = np.zeros(radius.shape)
        for m, profile in profiles.items():
            wave = np.cos(m * angle) if m >= 0 else np.sin(-m * angle)
            path += np.interp(radius, profile_radius, profile) * wave
        return fade * path


def zernike(n: int, m: int, radius: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Zernike polynomial with unit RMS over the unit disk.

    Parameters
    ----------
    n, m : int
        Radial order and azimuthal frequency. A negative ``m`` selects the sine.
    radius, angle : ndarray
        Polar coordinates.
    """
    half_sum, half_difference = (n + abs(m)) // 2, (n - abs(m)) // 2
    radial = sum(
        (-1) ** k
        * factorial(n - k)
        / (factorial(k) * factorial(half_sum - k) * factorial(half_difference - k))
        * radius ** (n - 2 * k)
        for k in range(half_difference + 1)
    )
    norm = np.sqrt(n + 1) if m == 0 else np.sqrt(2 * (n + 1))
    return norm * radial * (np.cos(m * angle) if m >= 0 else np.sin(-m * angle))


def list_terms(order: int) -> list[tuple[int, int]]:
    """List the Zernike indices (n, m) of a map, from focus and astigmatism up to an order."""
    return [(n, m) for n in range(2, order + 1) for m in range(-n, n + 1, 2)]


def iterate_terms(rows: np.ndarray, columns: np.ndarray, order: int) -> Iterator[np.ndarray]:
    """Evaluate the polynomials of a map one by one, for points as in `LensMaps.path_nm`."""
    radius, angle, fade = _polar(rows, columns)
    for n, m in list_terms(order):
        yield (fade * zernike(n, m, radius, angle)).astype(np.float32)


def _polar(rows: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radius in units of `EXTENT`, angle, and the fade beyond the edge."""
    radius = np.hypot(rows, columns)
    angle = np.arctan2(*np.broadcast_arrays(rows, columns))
    fade = (1 + np.cos(np.pi * np.clip((radius - EXTENT) / FADE, 0, 1))) / 2
    # High orders grow steeply outside their disk, so they keep their edge values there.
    return np.minimum(radius / EXTENT, 1), angle, fade


def locate_beam(
    images: Sequence[StarImage], aperture: Aperture, detector_shift_m: float
) -> np.ndarray:
    """Find where the beam crosses each defocus lens.

    A pupil point at height x whose light travels at angle t lands at ``A x + B t`` on the
    detector, and crosses the lens at ``x + z t``. The places of the pupil image and of the
    star's image therefore fix the crossing point.

    Parameters
    ----------
    images : sequence of StarImage
        They have to include the four defocused images.
    aperture : Aperture
    detector_shift_m : float
        Calibrated extra distance from the lenses to the detector.

    Returns
    -------
    ndarray, shape (4, 2)
        Row and column in pupil radii. The zero point is arbitrary, so only differences
        between visits have a meaning.
    """
    radius_m = PUPIL_DIAMETER_M / 2
    pupil_m = np.array(aperture.center_px) / aperture.radius_px * radius_m
    by_lens = {image.lens: image for image in images}
    crossings = []
    for lens in DEFOCUS_LENSES:
        image = by_lens[lens]
        a, b = ray_matrix(lens, detector_shift_m=detector_shift_m)[0]
        star_m = (np.array(image.origin) + (image.size - 1) / 2) * PIXEL_PITCH_M
        # In the frame of the pupil image, both coordinates of the pupil change sign.
        angle = -(star_m + a * pupil_m) / b
        crossings.append((pupil_m + distance_to_glass(lens) * angle) / radius_m)
    return np.array(crossings)
