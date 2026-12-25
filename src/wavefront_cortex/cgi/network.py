"""CGI's phase-retrieval optics as network layers with computed weights.

One complex field at the last pupil predicts all five images. For each lens the layers are the
pupil field, the lens, propagation to the detector, and the pixel response. The propagation
weights are Fresnel integrals of the optical prescription, from
`wavefront_cortex.cgi.propagation`. The aberration of a lens is an extra layer between two
steps of the propagation. The pupil lens has spherical aberration, and each defocus lens can
have a measured map.

Conventions
-----------
* Arrays are in the frame of the pupil image on EXCAM: rows, then columns.
* Wavefront maps are optical path differences in nanometers. Positive values delay the phase
  by ``+2 pi OPD / wavelength``, as in PROPER.
* The model allows light in the shadows of the secondary mirror and its supports, although the
  pupil images show that they are almost dark. The light stands in for effects that the model
  lacks, and it keeps some of them out of the wavefront.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field, replace

import numpy as np

from .aberration import PupilMap, lens_phase
from .aperture import Aperture, grid_meters
from .calibration import CgiCalibration
from .data import FIT_PX, StarImage
from .instrument import (
    DEFOCUS_LENSES,
    LENSES,
    MEAN_WAVELENGTH_M,
    PIXEL_PITCH_M,
    WAVELENGTH_WEIGHTS,
    WAVELENGTHS_M,
    distance_to_glass,
    ray_matrix,
)
from .lens_maps import LensMaps, locate_beam
from .propagation import (
    DetectorLayer,
    IdealLensLayer,
    LensLayer,
    MappedLensLayer,
    SeparableLensLayer,
    ideal_lens_layer,
    lens_layer,
    mapped_lens_layer,
    pixel_response,
)
from .readout import delay_weights, delayed_fraction

NM = 1e-9
OVERSAMPLE = 2

# The curvature of the fit needs the same sampling as the images wherever fringes or edges
# are finer than two pixels. Anything coarser stalls the solver.
_CURVATURE_OVERSAMPLE = dict(zip(LENSES, (2, 2, 2, 1, 1), strict=True))

# Products of row and column factors that stand for a lens map in the curvature.
_CURVATURE_PRODUCTS = 3


@dataclass(frozen=True)
class PupilField:
    """Quantities retrieved for one set of images.

    Attributes
    ----------
    wavefront_nm, amplitude : ndarray of float32, shape (n, n)
        In the open aperture, the wavefront and the departure of the amplitude from
        `Aperture.transmission`. In the shadows, where a faint field's phase is ill defined,
        the imaginary and real parts of the field. The imaginary part is multiplied by
        ``wavelength / (2 pi)`` so that both regions have the same units.
    star_px : ndarray, shape (4, 2)
        Row and column of the star in each defocused cutout, relative to its middle.
    jitter_px2 : float
        Variance of the image motion along each axis, in pixels of the DEFOCUS4 image.
    """

    wavefront_nm: np.ndarray
    amplitude: np.ndarray
    star_px: np.ndarray = field(default_factory=lambda: np.zeros((4, 2)))
    jitter_px2: float = 0.3

    @classmethod
    def flat(cls, aperture: Aperture) -> PupilField:
        """Return a flat wavefront with uniform amplitude."""
        zeros = np.zeros_like(aperture.transmission)
        return cls(zeros, zeros.copy())

    def complex_field(
        self, aperture: Aperture, wavelength_m: float = MEAN_WAVELENGTH_M
    ) -> np.ndarray:
        """Return the field at the pupil, with the open aperture near unit amplitude."""
        phasor, _, amplitude = _field_terms(self, aperture, 2 * np.pi * NM / wavelength_m)
        return phasor * amplitude


@dataclass(frozen=True)
class LightPath:
    """Light of one wavelength through one lens, kept for the linearized passes.

    Attributes
    ----------
    field : ndarray
        Pupil field, tilted by the star's position.
    phasor : ndarray
        Change in ``field`` per unit change of `PupilField.amplitude`.
    lever : ndarray
        Amplitude that turns when the wavefront changes, or 1 in the shadows.
    focal : ndarray
        Field at the detector.
    layer : LensLayer, IdealLensLayer, MappedLensLayer, or SeparableLensLayer
        Propagation weights.
    wavenumber : float
        Phase change per nanometer of wavefront.
    weight : float
        Share of the bandpass.
    """

    field: np.ndarray
    phasor: np.ndarray
    lever: np.ndarray
    focal: np.ndarray
    layer: LensLayer | IdealLensLayer | MappedLensLayer | SeparableLensLayer
    wavenumber: float
    weight: float

    def field_change(self, d_wavefront: np.ndarray, d_amplitude: np.ndarray) -> np.ndarray:
        """Change in the pupil field for a small change of the retrieved maps."""
        change = np.empty(self.phasor.shape, np.complex64)
        change.real = d_amplitude
        change.imag = np.float32(self.wavenumber) * self.lever * d_wavefront
        return self.phasor * change

    def phase_change(self, d_phase_nm: np.ndarray) -> np.ndarray:
        """Change in the pupil field when all of its light is delayed, shadows included."""
        return self.field * (1j * np.float32(self.wavenumber) * d_phase_nm)


class CgiNetwork:
    """Predict the pupil image and the four defocused images of a star.

    Parameters
    ----------
    aperture : Aperture
        From `wavefront_cortex.cgi.aperture.trace_aperture`.
    images : sequence of StarImage
        The images that will be fitted. The pupil image is required. It locates the pupil in
        its cutout, and its date sets how much charge the detector delays. The defocused images
        locate the beam on the lenses, which matters only for lens maps.
    calibration : CgiCalibration, optional
        Fixed terms. The default is the calibration from flight data.
    """

    def __init__(
        self,
        aperture: Aperture,
        images: Sequence[StarImage],
        calibration: CgiCalibration | None = None,
    ):
        self.aperture = aperture
        self._images = {image.lens: image for image in images}
        pupil_image = self._images["PUPIL"]
        n_pupil = len(aperture.transmission)
        self.row_radii = np.repeat(aperture.radii[:, None], n_pupil, 1).astype(np.float32)
        self.column_radii = self.row_radii.T.copy()
        middle = (pupil_image.size - 1) / 2
        self._rim_offset = tuple(
            aperture.center_px[axis] - pupil_image.origin[axis] - middle for axis in (0, 1)
        )
        self.calibrate(calibration or CgiCalibration())

    def calibrate(self, calibration: CgiCalibration) -> None:
        """Rebuild the weights for a calibration."""
        self.calibration = calibration
        n_pupil = len(self.aperture.transmission)
        self.pupil_m = grid_meters(n_pupil, calibration.beam_diameter_percent)
        self._matrices = {lens: self._ray_matrix(lens) for lens in LENSES}
        # The pupil image sets its own scale: its measured radius fixes the magnification.
        nominal_px = abs(self._matrices["PUPIL"][0, 0]) * self._beam_radius_m / PIXEL_PITCH_M
        pupil_map = PupilMap(calibration.pupil_lens_aberration, calibration.pupil_lens_offset)
        rim_row, rim_column, rim_radius = pupil_map.rim()
        scale_px = self.aperture.radius_px / rim_radius
        self._pupil_magnification_error = scale_px / nominal_px - 1
        self._pupil_offset = (
            self._rim_offset[0] - rim_row * scale_px,
            self._rim_offset[1] - rim_column * scale_px,
        )

        self._weights = {lens: self._build(lens) for lens in LENSES}
        self._curvature_weights = {lens: self._build(lens, curvature=True) for lens in LENSES}
        if calibration.lens_maps is not None:
            self._place_maps()

    # ------------------------------------------------------------- geometry

    @property
    def _beam_radius_m(self) -> float:
        return self.pupil_m[-1] / self.aperture.radii[-1]

    def magnification(self, lens: str) -> float:
        """Signed image size relative to the pupil, in the pupil image's orientation."""
        return -self._matrices[lens][0, 0]

    def distance_m(self, lens: str) -> float:
        """Equivalent free-space propagation distance."""
        a, b = self._matrices[lens][0]
        return b / a

    def tilt_nm(self, lens: str) -> float:
        """Tilt that moves the image by one pixel, in nanometers per pupil radius."""
        lever_m = self.magnification(lens) * self.distance_m(lens)
        return PIXEL_PITCH_M / lever_m * self._beam_radius_m / NM

    def _ray_matrix(self, lens: str, wavelength_m: float = MEAN_WAVELENGTH_M) -> np.ndarray:
        if lens == "PUPIL":
            return ray_matrix(lens, wavelength_m, self.calibration.pupil_lens_shift_mm / 1000)
        error = self.calibration.focal_length_percent[DEFOCUS_LENSES.index(lens)] / 100
        shift = self.calibration.detector_shift_mm / 1000
        return ray_matrix(lens, wavelength_m, shift, error)

    def beam_shifts(self) -> np.ndarray:
        """Move of the beam on each lens since its map was measured, in pupil radii.

        Finding it takes all four defocused images. Without them, it is taken as zero.
        """
        maps = self.calibration.lens_maps
        if not set(DEFOCUS_LENSES) <= set(self._images):
            return np.zeros_like(maps.beam)
        shift_m = self.calibration.detector_shift_mm / 1000
        return locate_beam(list(self._images.values()), self.aperture, shift_m) - maps.beam

    def _place_maps(self) -> None:
        """Put the maps on the lenses. They stay in place on the glass when the beam moves."""
        shifts = self.beam_shifts()
        for lens, (row, column) in zip(DEFOCUS_LENSES, shifts, strict=True):
            radii = self._weights[lens][0][2].radii
            points = radii[:, None] + row, radii[None, :] + column
            path_nm = self.calibration.lens_maps.path_nm(lens, *points)
            self._weights[lens] = [
                (*band, layer.with_path(path_nm)) for *band, layer in self._weights[lens]
            ]
            self._curvature_weights[lens] = [
                (*band, layer.full.with_path(path_nm).simplify(_CURVATURE_PRODUCTS))
                for *band, layer in self._curvature_weights[lens]
            ]

    def _build(self, lens: str, curvature: bool = False) -> list[tuple]:
        # The pupil image has barely propagated, so its fringes do not depend on wavelength.
        if curvature or lens == "PUPIL":
            bands = [(MEAN_WAVELENGTH_M, 1.0)]
        else:
            bands = list(zip(WAVELENGTHS_M, WAVELENGTH_WEIGHTS, strict=True))
        oversample = _CURVATURE_OVERSAMPLE[lens] if curvature else OVERSAMPLE
        is_pupil = lens == "PUPIL"
        centers = self._pupil_offset if is_pupil else (0.0, 0.0)
        error = self._pupil_magnification_error if is_pupil else 0.0
        built = []
        for wavelength_m, weight in bands:
            matrix = self._ray_matrix(lens, wavelength_m)
            settings = (self.pupil_m, FIT_PX[lens], oversample, wavelength_m, centers, error)
            strength = self.calibration.pupil_lens_aberration if is_pupil else 0.0
            if strength:
                offset_m = [
                    x * self._beam_radius_m for x in self.calibration.pupil_lens_offset
                ]
                layer = lens_layer(matrix, lens_phase(lens), strength, offset_m, *settings)
            elif self.calibration.lens_maps is not None and not is_pupil:
                glass_m = distance_to_glass(lens)
                layer = mapped_lens_layer(matrix, glass_m, self._beam_radius_m, *settings[:4])
                if curvature:
                    layer = layer.simplify(_CURVATURE_PRODUCTS)
            else:
                layer = ideal_lens_layer(matrix, *settings)
            built.append((wavelength_m, float(weight), layer))
        return built

    def with_calibration(self, calibration: CgiCalibration) -> CgiNetwork:
        """Return a copy of the network that uses another calibration."""
        other = copy(self)
        other.calibrate(calibration)
        return other

    def with_lens_maps(self, lens_maps: LensMaps) -> CgiNetwork:
        """Return a copy with other lens maps. It is faster than `with_calibration`."""
        if self.calibration.lens_maps is None:
            return self.with_calibration(replace(self.calibration, lens_maps=lens_maps))
        other = copy(self)
        other.calibration = replace(self.calibration, lens_maps=lens_maps)
        other._weights = dict(self._weights)
        other._curvature_weights = dict(self._curvature_weights)
        other._place_maps()
        return other

    # -------------------------------------------------------------- forward

    def paths(self, lens: str, state: PupilField, curvature: bool = False) -> list[LightPath]:
        """Propagate the pupil field through one lens at every wavelength.

        Parameters
        ----------
        lens : str
        state : PupilField
        curvature : bool
            Use the mean wavelength only, for the solver's inner iterations.
        """
        tilt_nm = None
        if lens != "PUPIL":
            per_pixel = self.tilt_nm(lens)
            row_tilt, column_tilt = per_pixel * state.star_px[DEFOCUS_LENSES.index(lens)]
            tilt_nm = np.float32(row_tilt) * self.row_radii
            tilt_nm += np.float32(column_tilt) * self.column_radii

        weights = self._curvature_weights if curvature else self._weights
        paths = []
        for wavelength_m, weight, layer in weights[lens]:
            wavenumber = 2 * np.pi * NM / wavelength_m
            phasor, lever, amplitude = _field_terms(state, self.aperture, wavenumber)
            if tilt_nm is not None:
                phasor = phasor * _unit_phasor(np.float32(wavenumber) * tilt_nm)
            pupil = phasor * amplitude
            focal = layer.forward(pupil)
            paths.append(LightPath(pupil, phasor, lever, focal, layer, wavenumber, weight))
        return paths

    @property
    def delayed_charge(self) -> float:
        """Fraction of the charge that the detector reads out late."""
        if self.calibration.delayed_charge is None:
            return delayed_fraction(self._images["PUPIL"].date)
        return self.calibration.delayed_charge

    def response(self, lens: str, jitter_px2: float, curvature: bool = False) -> DetectorLayer:
        """Response of the detector to one lens's image, including pointing jitter."""
        variance = self.calibration.charge_diffusion_px2
        if lens != "PUPIL":
            # Jitter is an angle, so it blurs each image in proportion to its lever arm.
            reference = self.magnification("DEFOCUS4") * self.distance_m("DEFOCUS4")
            lever = self.magnification(lens) * self.distance_m(lens)
            variance += jitter_px2 * (lever / reference) ** 2
        if not curvature or _CURVATURE_OVERSAMPLE[lens] == OVERSAMPLE:
            pixels = pixel_response(FIT_PX[lens], OVERSAMPLE, max(variance, 0.0))
        else:
            pixels = _point_sampled_response(FIT_PX[lens], max(variance, 0.0))
        return DetectorLayer(pixels, delay_weights(len(pixels), self.delayed_charge) @ pixels)

    def predict(self, lens: str, state: PupilField) -> np.ndarray:
        """Predicted image for unit flux."""
        return expose(self.paths(lens, state), self.response(lens, state.jitter_px2))


def _unit_phasor(phase: np.ndarray) -> np.ndarray:
    phasor = np.empty(phase.shape, np.complex64)
    phasor.real, phasor.imag = np.cos(phase), np.sin(phase)
    return phasor


def _field_terms(state: PupilField, aperture: Aperture, wavenumber: float):
    """Split the pupil field into a phasor, the wavefront's lever, and an amplitude."""
    is_open = aperture.is_open
    phase = np.float32(wavenumber) * state.wavefront_nm
    phasor = np.where(is_open, _unit_phasor(phase), np.complex64(1))
    amplitude = (aperture.transmission + state.amplitude).astype(np.complex64)
    lever = np.where(is_open, amplitude.real, np.float32(1))
    amplitude.imag = np.where(is_open, 0, phase)
    return phasor, lever, amplitude


def expose(paths: list[LightPath], response: DetectorLayer) -> np.ndarray:
    """Turn the fields at the detector into an image."""
    intensity = sum(p.weight * (p.focal.real**2 + p.focal.imag**2) for p in paths)
    return response.forward(intensity)


def push_forward(
    paths: list[LightPath], response: DetectorLayer, changes: list[np.ndarray]
) -> np.ndarray:
    """Change in an image for a small change in the pupil field.

    Parameters
    ----------
    paths : list of LightPath
    response : DetectorLayer
    changes : list of ndarray
        Change of the pupil field at each wavelength, from `LightPath.field_change` or
        `LightPath.phase_change`.
    """
    d_intensity = 0.0
    for p, change in zip(paths, changes, strict=True):
        d_focal = p.layer.forward(change)
        product = p.focal.real * d_focal.real + p.focal.imag * d_focal.imag
        d_intensity = d_intensity + np.float32(2 * p.weight) * product
    return response.forward(d_intensity)


def pull_back(
    paths: list[LightPath], response: DetectorLayer, image: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Adjoint of `push_forward`: carry an image residual back to the pupil.

    Parameters
    ----------
    paths : list of LightPath
    response : DetectorLayer
    image : ndarray

    Returns
    -------
    wavefront, amplitude : ndarray
        The matching arguments of `LightPath.field_change`.
    phase : ndarray
        The matching argument of `LightPath.phase_change`.
    """
    samples = response.adjoint(image)
    wavefront, amplitude, phase = 0.0, 0.0, 0.0
    for p in paths:
        at_pupil = p.layer.adjoint(p.focal * samples)
        product = p.phasor.conj() * at_pupil
        factor = np.float32(2 * p.weight)
        per_nm = np.float32(2 * p.weight * p.wavenumber)
        wavefront = wavefront + per_nm * p.lever * product.imag
        amplitude = amplitude + factor * product.real
        phase = phase + per_nm * (p.field.conj() * at_pupil).imag
    return wavefront, amplitude, phase


def _point_sampled_response(n_detector: int, variance_px2: float) -> np.ndarray:
    """Pixel response for images sampled once per pixel, as a short symmetric filter."""
    frequency = (np.arange(400) + 0.5) / 400 - 0.5
    transfer = np.sinc(frequency) * np.exp(-2 * np.pi**2 * variance_px2 * frequency**2)
    taps = np.array([np.mean(transfer * np.cos(2 * np.pi * frequency * k)) for k in range(10)])
    lag = np.abs(np.arange(n_detector)[:, None] - np.arange(n_detector)[None, :])
    return np.where(lag < 10, taps[np.minimum(lag, 9)], 0).astype(np.float32)
