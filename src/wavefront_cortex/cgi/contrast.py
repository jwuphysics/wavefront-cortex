"""Turn retrieved pupil fields into coronagraphic contrast.

Contrast here is normalized intensity: surface brightness divided by the peak of the star's
image without a coronagraph. Separations are in units of wavelength over telescope diameter.
"""

from __future__ import annotations

import numpy as np

from .aperture import Aperture


def speckle_field(
    field: np.ndarray, aperture: Aperture, reference: np.ndarray | None = None
) -> np.ndarray:
    """Return the part of a pupil field that an ideal coronagraph would let through.

    The ideal coronagraph removes the star's light when the wavefront is perfect. Pointing and
    focus are removed as well, because CGI's low-order loop corrects them.

    Parameters
    ----------
    field : ndarray of complex
        Field at the pupil, from `PupilField.complex_field`.
    aperture : Aperture
    reference : ndarray of complex, optional
        Another measurement of the same field. The result is then the difference between the
        two, or the speckles that one measurement would fail to predict from the other. The
        default is the unaberrated aperture.

    Returns
    -------
    ndarray of complex
        Zero in the shadows, where a Lyot stop would block the light.
    """
    is_open = aperture.is_open
    rows, columns = np.meshgrid(aperture.radii, aperture.radii, indexing="ij")
    shapes = np.stack([np.ones_like(rows), rows, columns, rows**2 + columns**2], axis=-1)
    shapes = shapes[is_open]
    target = field[is_open]
    model = (aperture.transmission if reference is None else reference)[is_open]
    model = model.astype(complex)
    for _ in range(4):
        # A brightness factor and small phase changes, linearized about the current model.
        design = np.column_stack([model, 1j * model[:, None] * shapes])
        stacked = np.concatenate([design.real, design.imag])
        residual = target - model
        solution = np.linalg.lstsq(
            stacked, np.concatenate([residual.real, residual.imag]), rcond=None
        )[0]
        model = model * (1 + solution[0]) * np.exp(1j * (shapes @ solution[1:]))
    speckles = np.zeros_like(field)
    speckles[is_open] = target - model
    return speckles


def contrast_image(
    field: np.ndarray, aperture: Aperture, max_separation: float = 26.0, n_samples: int = 209
) -> tuple[np.ndarray, np.ndarray]:
    """Image a pupil field, in units of the unaberrated star's peak.

    Parameters
    ----------
    field : ndarray of complex
    aperture : Aperture
        Its transmission sets the peak of the star.
    max_separation : float
        Half-width of the image.
    n_samples : int
        Width of the image in samples.

    Returns
    -------
    image : ndarray, shape (n_samples, n_samples)
    separations : ndarray
        Coordinate along either axis.
    """
    separations = np.linspace(-max_separation, max_separation, n_samples)
    # Pupil coordinates are in radii, so one cycle across the diameter is half a cycle here.
    weights = np.exp(-1j * np.pi * np.outer(separations, aperture.radii))
    amplitude = weights @ field @ weights.T / aperture.transmission.sum()
    return np.abs(amplitude) ** 2, separations


def radial_contrast(
    image: np.ndarray, separations: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Average a contrast image in rings.

    Parameters
    ----------
    image : ndarray
    separations : ndarray
        Coordinate along either axis of the image.
    edges : ndarray
        Edges of the rings, in the same units.

    Returns
    -------
    ndarray, shape (len(edges) - 1,)
    """
    rows, columns = np.meshgrid(separations, separations, indexing="ij")
    ring = np.digitize(np.hypot(rows, columns), edges) - 1
    return np.array([image[ring == index].mean() for index in range(len(edges) - 1)])
