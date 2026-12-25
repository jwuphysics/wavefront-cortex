"""Calibrated CGI terms, which are held fixed during wavefront retrieval."""

from __future__ import annotations

from dataclasses import dataclass, field

from .lens_maps import LensMaps


@dataclass(frozen=True)
class CgiCalibration:
    """Departures of the instrument from JPL's optical prescription.

    The default numbers come from the unpoked state of Program 1161, pass 4 (visit
    0116101004001001001), and the default lens maps from the same state and that of Program
    1107, pass 2. The beam diameter and the focal lengths keep their prescribed values. They
    are here to test the prescription.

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
    delayed_charge : float, optional
        Fraction of the charge in each pixel that is read out late. The default looks up the
        value for the date of the images, in `wavefront_cortex.cgi.readout`.
    lens_maps : LensMaps, optional
        Aberrations of the individual defocus lenses. The default is the maps from flight data.
        ``None`` is for perfect lenses, which make a retrieval two to three times faster.
    """

    detector_shift_mm: float = -2.0
    pupil_lens_shift_mm: float = -1.6
    pupil_lens_offset: tuple[float, float] = (0.0, 0.15)
    charge_diffusion_px2: float = 0.32
    pupil_lens_aberration: float = 1.0
    beam_diameter_percent: float = 0.0
    focal_length_percent: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    delayed_charge: float | None = None
    lens_maps: LensMaps | None = field(default_factory=LensMaps.measured)

    @classmethod
    def ideal(cls) -> CgiCalibration:
        """Return the prescription with centered, ideal lenses and an ideal detector."""
        return cls(
            detector_shift_mm=0.0,
            pupil_lens_shift_mm=0.0,
            pupil_lens_offset=(0.0, 0.0),
            charge_diffusion_px2=0.0,
            pupil_lens_aberration=0.0,
            delayed_charge=0.0,
            lens_maps=None,
        )
