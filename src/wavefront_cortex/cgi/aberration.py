"""Spherical aberration of the CGI lenses, from rays traced through their surfaces.

Ray matrices describe light close to the optical axis. Farther out, a spherical surface bends
light more strongly than an ideal lens. In the pupil lens, this moves the rim of the telescope
pupil outward by 1.3 pixels, and it moves the light that fine structure scatters by several
pixels.

How far a ray is moved depends on its height in the pupil and on its angle. To a few hundredths
of a pixel, however, all rays that cross one plane near the lens at the same height are moved
by the same amount. The aberration can therefore be written as a phase on that plane.

The aberration of the defocus lenses is ten times weaker, and the network leaves it out. In a
test, including it did not improve the prediction of a new exposure.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import minimize_scalar

from .instrument import (
    MEAN_WAVELENGTH_M,
    PUPIL_DIAMETER_M,
    distance_to_detector,
    distance_to_lens,
    lens_surfaces,
    ray_matrix,
)

_PUPIL_RADIUS_M = PUPIL_DIAMETER_M / 2
_MAX_HEIGHT_M = 4.5 * _PUPIL_RADIUS_M

# Angle of light scattered by structure with 150 cycles per pupil, the finest that the pupil
# image can show.
_MAX_ANGLE = 150 * MEAN_WAVELENGTH_M / PUPIL_DIAMETER_M


@dataclass(frozen=True)
class LensPhase:
    """Optical path that a real lens adds to the path through an ideal lens.

    Attributes
    ----------
    plane_m : float
        Distance from the last pupil to the plane where the path is added.
    height_m, path_m : ndarray
        Distance from the axis, and the optical path there.
    """

    plane_m: float
    height_m: np.ndarray
    path_m: np.ndarray


@dataclass(frozen=True)
class PupilMap:
    """Where the pupil lens puts each point of the pupil on the detector.

    Attributes
    ----------
    strength : float
        Aberration relative to the ray trace.
    offset : tuple of float
        Row and column of the lens's axis in the pupil, in pupil radii.
    """

    strength: float = 1.0
    offset: tuple[float, float] = (0.0, 0.0)

    def position(self, rows: np.ndarray, columns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find the image of points in the pupil.

        Parameters
        ----------
        rows, columns : ndarray
            Position in the pupil, in pupil radii.

        Returns
        -------
        rows, columns : ndarray
            Position in the image, in units of the radius that the image of the pupil would
            have without aberration.
        """
        from_axis = rows - self.offset[0], columns - self.offset[1]
        stretch = self.strength * np.interp(np.hypot(*from_axis), *_pupil_stretch())
        return rows + stretch * from_axis[0], columns + stretch * from_axis[1]

    def rim(self) -> tuple[float, float, float]:
        """Row and column of the center of the imaged rim, and its mean radius."""
        angle = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        rows, columns = self.position(np.sin(angle), np.cos(angle))
        row, column = rows.mean(), columns.mean()
        return row, column, np.hypot(rows - row, columns - column).mean()


def trace_rays(lens: str, height_m: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Trace rays from the last pupil to the detector with Snell's law.

    Parameters
    ----------
    lens : str
        One of `wavefront_cortex.cgi.instrument.LENSES`, or ``"IMAGING"``.
    height_m, angle : ndarray
        Height of each ray in the pupil, and its angle to the axis.

    Returns
    -------
    ndarray
        Height at the detector.
    """
    height, angle = np.broadcast_arrays(np.asarray(height_m, float), np.asarray(angle, float))
    y = height + distance_to_lens() * np.tan(angle)
    z = np.zeros_like(y)
    sine, cosine = np.sin(angle), np.cos(angle)
    index = 1.0
    for vertex, radius, next_index in lens_surfaces(lens):
        # Go to the sphere, choosing the intersection on the side of its vertex.
        center = vertex + radius
        along = (z - center) * cosine + y * sine
        root = np.sqrt(along**2 - (z - center) ** 2 - y**2 + radius**2)
        step = -along - np.sign(radius) * root
        y, z = y + step * sine, z + step * cosine
        # Refract about the normal, which points along the light.
        normal_y, normal_z = -y / radius, (center - z) / radius
        ratio = index / next_index
        incident = normal_y * sine + normal_z * cosine
        turn = np.sqrt(1 - ratio**2 * (1 - incident**2)) - ratio * incident
        sine, cosine = ratio * sine + turn * normal_y, ratio * cosine + turn * normal_z
        index = next_index
    return y + (vertex + distance_to_detector(lens) - z) * sine / cosine


@lru_cache
def lens_phase(lens: str) -> LensPhase:
    """Find the plane and the phase that reproduce the traced rays.

    Parameters
    ----------
    lens : str

    Returns
    -------
    LensPhase
    """
    a, b = ray_matrix(lens)[0]
    height = np.linspace(0, _MAX_HEIGHT_M, 2001)
    moved = trace_rays(lens, height, 0.0) - a * height

    start, angle = np.meshgrid(
        np.linspace(-_PUPIL_RADIUS_M, _PUPIL_RADIUS_M, 21),
        np.linspace(-_MAX_ANGLE, _MAX_ANGLE, 31),
    )
    target = trace_rays(lens, start, angle) - a * start - b * np.tan(angle)

    def misfit(plane_m):
        crossing = start + plane_m * np.tan(angle)
        same = np.sign(crossing) * np.interp(np.abs(crossing), height, moved)
        return np.mean((target - same) ** 2)

    near = distance_to_lens()
    plane_m = minimize_scalar(misfit, bounds=(near, near + 0.1), method="bounded").x
    # A slope in the added path turns the ray, which then has the rest of the way to move.
    path = cumulative_trapezoid(moved, height, initial=0) / (b - a * plane_m)
    return LensPhase(float(plane_m), height, path)


@lru_cache
def _pupil_stretch() -> tuple[np.ndarray, np.ndarray]:
    """Distances from the axis, and the fraction by which the pupil lens increases them."""
    distance = np.linspace(1e-3, 2.5, 1000)
    height_m = distance * _PUPIL_RADIUS_M
    ideal_m = ray_matrix("PUPIL")[0, 0] * height_m
    return distance, trace_rays("PUPIL", height_m, 0.0) / ideal_m - 1
