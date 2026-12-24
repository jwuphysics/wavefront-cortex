"""Calibrated CGI terms, which are held fixed during wavefront retrieval."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CgiCalibration:
    """Departures of the instrument from JPL's optical prescription.

    The defaults come from the unpoked state of Program 1161, pass 4 (visit
    0116101004001001001). The beam diameter and the focal lengths keep their prescribed values.
    They are here to test the prescription.

    Attributes
    ----------
    detector_shift_mm : float
        Extra distance from the defocus lenses to the detector. The value puts these lenses
        level with the imaging lens.
    pupil_lens_shift_mm : float
        The same for the pupil lens. With this value, the computed size of the pupil image
        agrees with the measured size. An air gap in the lens that is wider by 0.03 mm would
        explain why the two shifts differ.
    pupil_lens_offset : tuple of float
        Row and column of the pupil lens's axis, relative to the middle of the beam, in pupil
        radii.
    charge_diffusion_px2 : float
        Gaussian variance along each axis from charge diffusion in the detector.
    pupil_lens_aberration : float
        Spherical aberration of the pupil lens, relative to the ray trace of the prescription.
        Zero is for images from JPL's diffraction model, which has ideal lenses.
    beam_diameter_percent : float
        Departure of the beam diameter from the prescription.
    focal_length_percent : tuple of float
        Departure of each defocus lens from its prescribed focal length.
    """

    detector_shift_mm: float = -2.0
    pupil_lens_shift_mm: float = -1.6
    pupil_lens_offset: tuple[float, float] = (0.0, 0.15)
    charge_diffusion_px2: float = 0.32
    pupil_lens_aberration: float = 1.0
    beam_diameter_percent: float = 0.0
    focal_length_percent: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    @classmethod
    def ideal(cls) -> CgiCalibration:
        """Return the prescription with centered, ideal lenses and a detector without blur."""
        return cls(
            detector_shift_mm=0.0,
            pupil_lens_shift_mm=0.0,
            pupil_lens_offset=(0.0, 0.0),
            charge_diffusion_px2=0.0,
            pupil_lens_aberration=0.0,
        )
