"""Calibrated CGI terms, which are held fixed during wavefront retrieval."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CgiCalibration:
    """Departures of the instrument from JPL's optical prescription.

    The defaults come from the unpoked state of Program 1161, pass 4 (visit
    0116101004001001001). Only the first two terms are needed. With the others free as well,
    the beam diameter and the focal lengths stay close to the prescription.

    Attributes
    ----------
    detector_shift_mm : float
        Extra distance from the defocus lenses to the detector. The value puts these lenses
        level with the imaging lens. A new exposure is predicted best within 0.2 mm of it, and
        much worse with the prescription.
    charge_diffusion_px2 : float
        Gaussian variance along each axis from charge diffusion in the detector.
    beam_diameter_percent : float
        Departure of the beam diameter from the prescription.
    focal_length_percent : tuple of float
        Departure of each defocus lens from its prescribed focal length.
    """

    detector_shift_mm: float = -2.0
    charge_diffusion_px2: float = 0.32
    beam_diameter_percent: float = 0.0
    focal_length_percent: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    @classmethod
    def prescription(cls) -> CgiCalibration:
        """Return the prescription as published, with a detector that does not blur."""
        return cls(detector_shift_mm=0.0, charge_diffusion_px2=0.0)
