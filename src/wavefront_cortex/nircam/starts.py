"""Starting guesses for observations taken after a mirror segment has moved."""

from __future__ import annotations

import logging

import numpy as np

from .data import WeakLensPair
from .instrument import pupil_path
from .network import WeakLensNetwork
from .solver import PairFit

logger = logging.getLogger(__name__)

DEFAULT_TILTS_NM = (-1600.0, -800.0, 0.0, 800.0, 1600.0)
"""Edge heights to try along each axis of a segment."""


def find_tilted_segment(
    pair: WeakLensPair,
    network: WeakLensNetwork,
    tilts_nm: tuple[float, ...] = DEFAULT_TILTS_NM,
    n_alignment_iterations: int = 6,
) -> np.ndarray:
    """Find a starting wavefront by tilting each mirror segment in turn.

    Once a segment's wavefront error approaches the wavelength, the images stop changing
    smoothly with its tilt, and `wavefront_cortex.nircam.solver.retrieve` can settle on the
    wrong solution from a flat start. A coarse search over every segment avoids that.

    Parameters
    ----------
    pair : WeakLensPair
        Measured images.
    network : WeakLensNetwork
        Forward model.
    tilts_nm : tuple of float
        Tilts to try along each axis, as the height at the segment's outer edge.
    n_alignment_iterations : int
        Iterations used to align the images before the search.

    Returns
    -------
    ndarray
        Best starting wavefront in nanometers, for ``initial_opd_nm``. It is flat if no
        tilt improves on a flat mirror.
    """
    from camino.fitting import build_physical_ptt_basis, build_segment_labels

    factor = 1024 // network.n_pupil
    _, basis = build_physical_ptt_basis(build_segment_labels(pupil_path(), factor))
    # camino orders the maps as piston, x tilt, and y tilt for each of the 18 mirrors.
    tilt_maps = np.asarray(basis).reshape(18, 3, network.n_pupil, network.n_pupil)[:, 1:]

    fit = PairFit(pair, network, smoothing=0.0, n_cg_steps=0)
    for index in range(n_alignment_iterations):
        fit.align(fit_defocus=index > 0)

    best_chi2, best_opd, best_label = fit.result().chi2.sum(), fit.opd_nm, "flat"
    for segment, (tilt_x, tilt_y) in enumerate(tilt_maps, start=1):
        for x_nm in tilts_nm:
            for y_nm in tilts_nm:
                if x_nm == 0 and y_nm == 0:
                    continue
                fit.opd_nm = x_nm * tilt_x + y_nm * tilt_y
                chi2 = fit.result().chi2.sum()
                if chi2 < best_chi2:
                    best_chi2, best_opd = chi2, fit.opd_nm
                    best_label = f"segment {segment} at ({x_nm:.0f}, {y_nm:.0f}) nm"
    logger.info("best start: %s", best_label)
    return best_opd
