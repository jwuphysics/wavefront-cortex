"""Trace the telescope aperture on CGI's image of the pupil."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import fft
from scipy.ndimage import gaussian_filter, label, map_coordinates, spline_filter

from .aberration import PupilMap
from .calibration import CgiCalibration
from .data import StarImage
from .instrument import PUPIL_DIAMETER_M
from .readout import delayed_fraction, undo_delay

N_PUPIL = 352
"""Width of the pupil grid. One sample is about one pixel of the pupil image."""

GRID_HALF_WIDTH = 1.144
"""Half-width of the pupil grid, in pupil radii.

The margin holds the light found outside the rim. A patch near the lower left reaches 1.07.
"""

# A straight edge diffracts to one quarter of the open intensity at its true position. The
# contour at that level marks the edge even though its image is blurred.
_EDGE_LEVEL = 0.25

_MAX_RADIUS = 1.12
_SUBSAMPLES = 8
_PASSBAND = 0.72


@dataclass(frozen=True)
class Aperture:
    """Telescope aperture on the pupil grid, in the orientation of the pupil image.

    Attributes
    ----------
    transmission : ndarray of float32, shape (n, n)
        Band-limited transmission: near 1 inside and 0 outside. It overshoots slightly at
        the edges, because a sharp edge has no other exact band-limited form.
    is_open : ndarray of bool
        Samples that are more than half open. The rest are in shadow.
    interior : ndarray of bool
        Fully open samples, for comparing wavefront maps.
    center_px : tuple of float
        Row and column of the pupil's center on EXCAM.
    radius_px : float
        Radius at which the pupil image falls to half of its open level. It sets the unit of
        the grid.
    """

    transmission: np.ndarray
    is_open: np.ndarray
    interior: np.ndarray
    center_px: tuple[float, float]
    radius_px: float

    @property
    def radii(self) -> np.ndarray:
        """Grid coordinate along either axis, in pupil radii."""
        return grid_radii(len(self.transmission))


def grid_radii(n_pupil: int) -> np.ndarray:
    """Return the pupil-grid coordinate along one axis, in pupil radii."""
    return (np.arange(n_pupil) - (n_pupil - 1) / 2) * (2 * GRID_HALF_WIDTH / n_pupil)


def grid_meters(n_pupil: int, beam_diameter_percent: float = 0.0) -> np.ndarray:
    """Return the pupil-grid coordinate along one axis, in meters at the last pupil."""
    return grid_radii(n_pupil) * PUPIL_DIAMETER_M / 2 * (1 + beam_diameter_percent / 100)


def trace_aperture(
    pupil_image: StarImage,
    n_pupil: int = N_PUPIL,
    calibration: CgiCalibration | None = None,
) -> Aperture:
    """Find the aperture's outline on a pupil image.

    Parameters
    ----------
    pupil_image : StarImage
        Image through the PUPIL lens with the deformable mirrors in their flat state.
    n_pupil : int
        Width of the pupil grid.
    calibration : CgiCalibration, optional
        Describes the distortion of the image by the pupil lens and the charge that the
        detector delays, which are both undone. The default is the calibration from flight
        data.

    Returns
    -------
    Aperture
    """
    calibration = calibration or CgiCalibration()
    fraction = calibration.delayed_charge
    if fraction is None:
        fraction = delayed_fraction(pupil_image.date)
    pupil_image = replace(pupil_image, data=undo_delay(pupil_image.data, fraction))
    row, column, radius = _fit_outer_edge(pupil_image)
    middle = (pupil_image.size - 1) / 2

    radii = grid_radii(n_pupil)
    step = radii[1] - radii[0]
    fine = radii[0] - step / 2 + step / _SUBSAMPLES * (np.arange(n_pupil * _SUBSAMPLES) + 0.5)
    smooth = gaussian_filter(np.where(pupil_image.bad, 0, pupil_image.data), 0.5)
    level = np.median(pupil_image.data[pupil_image.lit])
    pupil_map = PupilMap(calibration.pupil_lens_aberration, calibration.pupil_lens_offset)
    rim_row, rim_column, rim_radius = pupil_map.rim()
    rows, columns = pupil_map.position(*np.meshgrid(fine, fine, indexing="ij"))
    points = [
        row + (rows - rim_row) * radius / rim_radius + middle,
        column + (columns - rim_column) * radius / rim_radius + middle,
    ]
    intensity = map_coordinates(
        spline_filter(smooth / level, order=3), points, order=3, prefilter=False
    )
    is_open = (intensity > _EDGE_LEVEL) & (
        np.hypot(fine[:, None], fine[None, :]) < _MAX_RADIUS
    )

    # Dust darkens small patches, but it belongs to the amplitude map and not to the outline.
    is_open = ~_large_regions(~is_open, 40 * _SUBSAMPLES**2)
    is_open = _large_regions(is_open, 200 * _SUBSAMPLES**2)
    blocks = (n_pupil, _SUBSAMPLES, n_pupil, _SUBSAMPLES)
    coverage = is_open.reshape(blocks).mean(axis=(1, 3))
    return Aperture(
        transmission=_band_limit(is_open),
        is_open=coverage > 0.5,
        interior=coverage > 0.98,
        center_px=(
            row + pupil_image.origin[0] + middle,
            column + pupil_image.origin[1] + middle,
        ),
        radius_px=radius,
    )


def _band_limit(is_open: np.ndarray) -> np.ndarray:
    """Low-pass filter the fine mask, then sample it at the grid points.

    Averaging over grid cells instead would weaken the finest diffraction fringes and add
    false ones, by about 20% each.
    """
    size = len(is_open)
    frequency = np.abs(fft.fftfreq(size, 1 / _SUBSAMPLES))
    ramp = np.clip((frequency - _PASSBAND / 2) / ((1 - _PASSBAND) / 2), 0, 1)
    taper = (1 + np.cos(np.pi * ramp)) / 2
    spectrum = fft.rfft2(is_open.astype(np.float32), workers=-1)
    spectrum *= taper[:, None] * taper[None, : spectrum.shape[1]]
    filtered = fft.irfft2(spectrum, is_open.shape, workers=-1)
    # A grid point falls between two fine samples, so average the four around it.
    low = slice(_SUBSAMPLES // 2 - 1, None, _SUBSAMPLES)
    high = slice(_SUBSAMPLES // 2, None, _SUBSAMPLES)
    corners = [filtered[rows, columns] for rows in (low, high) for columns in (low, high)]
    return np.mean(corners, axis=0).astype(np.float32)


def _large_regions(mask: np.ndarray, min_size: int) -> np.ndarray:
    labels, _ = label(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return (sizes > min_size)[labels]


def _fit_outer_edge(image: StarImage) -> tuple[float, float, float]:
    """Fit a circle to the outer edge, skipping the gaps at the support struts."""
    level = np.median(image.data[image.data > 0.5 * np.percentile(image.data, 95)])
    middle = (image.size - 1) / 2
    rows, columns = np.indices(image.data.shape) - middle
    bright = image.data > level / 2
    row, column, radius = rows[bright].mean(), columns[bright].mean(), 150.0

    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    sines, cosines = np.sin(angles), np.cos(angles)
    for _ in range(20):
        trial = np.arange(radius - 12, radius + 12, 0.25)
        along = map_coordinates(
            image.data,
            [
                row + middle + trial[None, :] * sines[:, None],
                column + middle + trial[None, :] * cosines[:, None],
            ],
            order=1,
        )
        inside = along[:, :20].mean(axis=1) >= 0.7 * level
        dark = along < level / 2
        usable = inside & dark.any(axis=1)
        after = dark.argmax(axis=1)[usable]
        bright, dim = along[usable, after - 1], along[usable, after]
        edge = trial[after - 1] + 0.25 * (bright - level / 2) / (bright - dim)
        design = np.stack([np.ones(usable.sum()), sines[usable], cosines[usable]], axis=1)
        good = np.abs(edge - np.median(edge)) < 4
        fit = np.linalg.lstsq(design[good], edge[good], rcond=None)[0]
        radius, row, column = fit[0], row + fit[1], column + fit[2]
        if abs(fit[1]) + abs(fit[2]) < 1e-3:
            break
    return row, column, radius
