"""Measure JWST's wavefront with a network whose weights come from the optics.

The subpackage `wavefront_cortex.cgi` does the same for the Roman Coronagraph Instrument.
"""

from .calibration import Calibration
from .data import WeakLensPair, fetch_strip, find_pairs, read_pair
from .network import WeakLensNetwork
from .solver import RetrievalResult, fit_calibration, retrieve
from .starts import find_tilted_segment

__version__ = "0.1.0"

__all__ = [
    "Calibration",
    "RetrievalResult",
    "WeakLensNetwork",
    "WeakLensPair",
    "fetch_strip",
    "find_pairs",
    "find_tilted_segment",
    "fit_calibration",
    "read_pair",
    "retrieve",
]
