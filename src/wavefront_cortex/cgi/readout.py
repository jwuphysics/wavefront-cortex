"""Charge that EXCAM reads out late.

Part of the charge in each pixel arrives with the next few pixels of the same detector row.
Every bright edge therefore has a faint tail toward higher columns. The tail shows in hits by
cosmic rays, at the edges of the pupil masks, and at the rim of the central shadow in the pupil
images.

The network adds the delay to its predictions. Removing it from the images would amplify their
noise. The aperture is the exception: it is traced on an image without the delay, which would
otherwise shift it by a fraction of a pixel.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

DECAY_PX = 2.5
"""Distance over which the delayed charge falls by a factor of e."""

DELAYED_FRACTIONS = (("", 0.03), ("2026-10-23", 0.09))
"""First day of each epoch, and the fraction of the charge that is delayed.

The second value is a compromise, uncertain by about 0.03. The rim of the central shadow in the
pupil images gives 0.11 (``scripts/cgi/measure_readout_delay.py``), the edges of pupil masks
0.09 to 0.11, hits by cosmic rays 0.06, and the prediction of a new exposure 0.07
(``scripts/cgi/scan_calibration.py``). In the shadow, the first epoch has a third of the delay
of the second. The gain constants in the image headers change between 2026-10-22 12:55 and
2026-10-23 05:18, so the settings of the detector probably changed then.
"""


def delayed_fraction(date: str) -> float:
    """Return the fraction of the charge that is read out late.

    Parameters
    ----------
    date : str
        Date of the image, as in ``"2026-10-23T05:18"``. An image without a date gets the
        value of the latest epoch.
    """
    if not date:
        return DELAYED_FRACTIONS[-1][1]
    return [fraction for start, fraction in DELAYED_FRACTIONS if start <= date][-1]


def delay_weights(n_pixels: int, fraction: float) -> np.ndarray:
    """Weights that spread the charge of each pixel over the next ones in its row.

    Parameters
    ----------
    n_pixels : int
    fraction : float
        Share of the charge that arrives late.

    Returns
    -------
    ndarray of float32, shape (n_pixels, n_pixels)
        Applied to the columns of an image from the left. Charge that leaves the cutout is
        lost.
    """
    lag = np.arange(n_pixels)[:, None] - np.arange(n_pixels)[None, :]
    decay = np.exp(-1 / DECAY_PX)
    late = fraction * (1 - decay) * decay ** np.maximum(lag - 1, 0)
    return np.where(lag > 0, late, np.where(lag == 0, 1 - fraction, 0)).astype(np.float32)


def undo_delay(image: np.ndarray, fraction: float) -> np.ndarray:
    """Return an image with the delayed charge back in its own pixels.

    This is the exact inverse of `delay_weights` if the image is dark at its left edge.
    """
    decay = np.exp(-1 / DECAY_PX)
    return lfilter(
        [1, -decay], [1 - fraction, fraction * (1 - decay) - (1 - fraction) * decay], image
    )
