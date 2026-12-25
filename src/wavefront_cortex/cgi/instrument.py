"""Roman Coronagraph Instrument (CGI) optics used for phase retrieval.

CGI images a star through five lenses in turn. One images the telescope pupil, and four
defocus the star by different amounts. Each lens is reduced here to its ray-transfer matrix
from the last pupil to the EXCAM detector, which is all that the propagation weights need.

Distances, lens shapes, and glass indices are from JPL's public diffraction prescription
(roman_preflight_proper 2.0.3; Krist et al. 2023). The filter curve is from corgidrp.
"""

from __future__ import annotations

import numpy as np

LENSES = ("PUPIL", "DEFOCUS1", "DEFOCUS2", "DEFOCUS3", "DEFOCUS4")
"""Order of the lenses along the first axis of every per-lens array."""

DEFOCUS_LENSES = LENSES[1:]

PIXEL_PITCH_M = 13e-6
PUPIL_DIAMETER_M = 5.0518203e-3
"""Diameter of the collimated beam at the last pupil, before the lenses."""

# Three samples that each carry a third of the light through band 1B. Nine samples change
# the predicted images by less than 1% of the photon noise.
WAVELENGTHS_M = np.array([568.4489e-9, 574.4752e-9, 580.5490e-9])
WAVELENGTH_WEIGHTS = np.full(3, 1 / 3)
MEAN_WAVELENGTH_M = 574.4910e-9

ACTUATOR_PITCH_M = 0.9906e-3
N_ACTUATORS = 48

_PUPIL_TO_FILTER_M = 0.130
_FILTER_THICKNESS_M = 0.0040161058
_FILTER_TO_LENS_M = 0.2105812693
_LENS_TO_DETECTOR_M = 0.2524323306

# Refractive index in band 1B: quadratic in (wavelength - 574.5 nm) / 10 nm.
_GLASS = {
    "silica": (1.4589378183, -3.744580e-4, 8.7924e-6),
    "S-BSL7R": (1.5168928171, -4.452956e-4, 1.08140e-5),
    "PBM2R": (1.6212080063, -9.277653e-4, 2.58595e-5),
}

# Front radius, back radius, and center thickness in meters, measured by JPL.
_SINGLETS = {
    "DEFOCUS1": (0.074908, -93.62, 0.004995),
    "DEFOCUS2": (0.079650, -98.35, 0.004990),
    "DEFOCUS3": (0.085518, -99.12, 0.004978),
    "DEFOCUS4": (0.174872, -70.41, 0.004967),
}
_PUPIL_DOUBLET = (
    ("S-BSL7R", 0.0345, -0.2079, 0.002979),
    ("PBM2R", 190.0, 0.05462, 0.002453),
)
_IMAGING_DOUBLET = (
    ("S-BSL7R", 0.1079266072, -0.1079266072, 0.003),
    ("PBM2R", 1e10, 0.1060837981, 0.0025),
)
_PUPIL_DOUBLET_GAP_M = 0.000441
_IMAGING_DOUBLET_GAP_M = 0.0005

# The prescription places the defocus lenses 2 mm, and the pupil lens 1 mm, farther from the
# detector than the imaging lens.
_EXTRA_DISTANCE_M = {"PUPIL": 1e-3, "IMAGING": 0.0} | dict.fromkeys(DEFOCUS_LENSES, 2e-3)


def refractive_index(glass: str, wavelength_m: float) -> float:
    """Return the index of one of the lens glasses near 575 nm."""
    x = (wavelength_m * 1e9 - 574.5) / 10
    a, b, c = _GLASS[glass]
    return a + b * x + c * x**2


def distance_to_lens(wavelength_m: float = MEAN_WAVELENGTH_M) -> float:
    """Return the distance from the last pupil to the lenses.

    The filter in between counts with its thickness divided by its refractive index.
    """
    filter_m = _FILTER_THICKNESS_M / refractive_index("silica", wavelength_m)
    return _PUPIL_TO_FILTER_M + filter_m + _FILTER_TO_LENS_M


def distance_to_glass(lens: str) -> float:
    """Return the distance from the last pupil to a defocus lens, taken as thin.

    Errors of the glass act at the front principal plane of the lens.
    """
    return distance_to_lens() + _thick_lens("silica", MEAN_WAVELENGTH_M, *_SINGLETS[lens])[1]


def distance_to_detector(lens: str) -> float:
    """Return the distance from the last surface of a lens to the detector."""
    return _LENS_TO_DETECTOR_M + _EXTRA_DISTANCE_M[lens]


def lens_surfaces(
    lens: str, wavelength_m: float = MEAN_WAVELENGTH_M
) -> list[tuple[float, float, float]]:
    """List the surfaces of a lens in the order that light meets them.

    Returns
    -------
    list of tuple
        Distance of the vertex from the first one, radius of curvature, and refractive index
        behind the surface.
    """
    if lens in _SINGLETS:
        elements, gap = (("silica", *_SINGLETS[lens]),), 0.0
    elif lens == "PUPIL":
        elements, gap = _PUPIL_DOUBLET, _PUPIL_DOUBLET_GAP_M
    else:
        elements, gap = _IMAGING_DOUBLET, _IMAGING_DOUBLET_GAP_M
    surfaces, vertex = [], 0.0
    for glass, front, back, thickness in elements:
        surfaces.append((vertex, front, refractive_index(glass, wavelength_m)))
        surfaces.append((vertex + thickness, back, 1.0))
        vertex += thickness + gap
    return surfaces


def ray_matrix(
    lens: str,
    wavelength_m: float = MEAN_WAVELENGTH_M,
    detector_shift_m: float = 0.0,
    focal_length_error: float = 0.0,
    air_gap_change_m: float = 0.0,
) -> np.ndarray:
    """Ray-transfer matrix from the last pupil to the detector.

    Parameters
    ----------
    lens : str
        One of `LENSES`, or ``"IMAGING"`` for the in-focus lens.
    wavelength_m : float
        Sets the refractive indices.
    detector_shift_m : float
        Extra distance between the lens and the detector.
    focal_length_error : float
        Fractional change in the focal length of a defocus lens.
    air_gap_change_m : float
        Extra air between the two elements of the pupil or the imaging lens.

    Returns
    -------
    ndarray, shape (2, 2)
        ``[[A, B], [C, D]]``. A pupil point at height x, tilted by angle t, lands at
        ``A x + B t`` on the detector.
    """
    to_lens = distance_to_lens(wavelength_m)
    to_detector = distance_to_detector(lens) + detector_shift_m

    if lens in _SINGLETS:
        focal, front, back = _thick_lens("silica", wavelength_m, *_SINGLETS[lens])
        focal *= 1 + focal_length_error
        return _space(to_detector - back) @ _thin_lens(focal) @ _space(to_lens + front)

    first, second = _PUPIL_DOUBLET if lens == "PUPIL" else _IMAGING_DOUBLET
    gap = _PUPIL_DOUBLET_GAP_M if lens == "PUPIL" else _IMAGING_DOUBLET_GAP_M
    focal_a, front_a, back_a = _thick_lens(first[0], wavelength_m, *first[1:])
    focal_b, front_b, back_b = _thick_lens(second[0], wavelength_m, *second[1:])
    return (
        _space(to_detector - back_b)
        @ _thin_lens(focal_b)
        @ _space(gap + air_gap_change_m - back_a + front_b)
        @ _thin_lens(focal_a)
        @ _space(to_lens + front_a)
    )


def _space(distance_m: float) -> np.ndarray:
    return np.array([[1.0, distance_m], [0.0, 1.0]])


def _thin_lens(focal_length_m: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [-1.0 / focal_length_m, 1.0]])


def _thick_lens(glass, wavelength_m, front_radius, back_radius, thickness):
    """Focal length and principal-plane offsets of a thick lens in vacuum."""
    n = refractive_index(glass, wavelength_m)
    power = 1 / front_radius - 1 / back_radius
    power += (n - 1) * thickness / (n * front_radius * back_radius)
    focal = 1 / ((n - 1) * power)
    front = -focal * (n - 1) * thickness / (n * back_radius)
    back = -focal * (n - 1) * thickness / (n * front_radius)
    return focal, front, back
