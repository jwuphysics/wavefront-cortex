"""The telescope written as network layers, with the matching backward pass.

A forward pass takes a wavefront map to a predicted pair of star images through four
layers: mirror, weak lens, propagation, and detector. Every weight is computed from the
optics or read from a `~wavefront_cortex.nircam.calibration.Calibration`. Each layer also has a
linearized and an adjoint form, which `wavefront_cortex.nircam.solver` uses to turn image
residuals into wavefront corrections.

Conventions
-----------
* Image pairs have shape ``(2, n, n)`` in the order of
  `wavefront_cortex.nircam.instrument.LENSES`.
* Wavefront maps are optical path differences in nanometers, with camino's sign: the
  pupil phase is ``-2 pi OPD / wavelength``.
* ``alignment`` has shape ``(2, 3)``: for each lens, the image shift along x and y in
  pixels, then the defocus offset in micrometers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import legendre
from scipy import fft

from . import instrument
from .calibration import N_LENS_TERMS, Calibration

NM = 1e-9
UM = 1e-6

# Offsets of four sub-samples across a pixel. camino integrates over pixels this way, and
# sharing the convention lets the two codes be compared directly.
_SUBPIXEL_OFFSETS = (0.125, 0.375)

# Sets the unit of `Calibration.charge_spreading` so that fitted values are near one or
# below. It has no physical meaning by itself.
_CHARGE_SPREADING_UNIT = 0.1


@dataclass(frozen=True)
class PropagatedField:
    """One wavelength's light path through one lens.

    Attributes
    ----------
    wavelength_m : float
    weight : float
        Share of the bandpass carried by this wavelength.
    pupil : ndarray
        Complex field leaving the weak lens.
    kernel_x, kernel_y : ndarray
        Propagation matrices, shape ``(n_detector, n_pupil)``.
    focal : ndarray
        Complex field at the detector.
    """

    wavelength_m: float
    weight: float
    pupil: np.ndarray
    kernel_x: np.ndarray
    kernel_y: np.ndarray
    focal: np.ndarray


@dataclass(frozen=True)
class ForwardPass:
    """Predicted images, with the fields needed to linearize about them.

    Attributes
    ----------
    images : ndarray, shape (2, n, n)
        Predicted images for unit stellar flux and no background.
    fields : tuple
        For each lens, a tuple of `PropagatedField`, one per wavelength.
    detector : DetectorLayer
    """

    images: np.ndarray
    fields: tuple[tuple[PropagatedField, ...], ...]
    detector: DetectorLayer


class DetectorLayer:
    """Resample focal-plane intensity onto the real, slightly skewed pixels.

    Parameters
    ----------
    n_detector : int
        Width of the returned image.
    guard : int
        Extra pixels computed on every side, then discarded.
    calibration : Calibration
    """

    def __init__(self, n_detector: int, guard: int, calibration: Calibration):
        self.guard = guard
        self.n_padded = n_detector + 2 * guard
        self.shear = calibration.shear_percent / 100

        freq = fft.fftfreq(self.n_padded)
        freq_half = fft.rfftfreq(self.n_padded)
        blur_x, blur_y = calibration.pixel_blur_px2
        transfer_x = _pixel_response(freq_half) * np.exp(-2 * np.pi**2 * blur_x * freq_half**2)
        transfer_y = _pixel_response(freq) * np.exp(-2 * np.pi**2 * blur_y * freq**2)
        self._transfer = transfer_y[:, None] * transfer_x[None, :]

        distance = np.arange(self.n_padded) - (self.n_padded - 1) / 2
        phase = -2j * np.pi * np.outer(distance, freq_half)
        self._shear_x = np.exp(phase * self.shear[0])
        self._shear_y = np.exp(phase.T * self.shear[1])

    def apply(self, intensity: np.ndarray) -> np.ndarray:
        """Map padded focal-plane intensity to detector pixels."""
        sheared = self._shift(intensity, self._shear_x, axis=1)
        sheared = self._shift(sheared, self._shear_y, axis=0)
        # The y axis runs the other way on the detector than in the pupil frame.
        return self._convolve(sheared)[::-1][self._inner, self._inner]

    def adjoint(self, image: np.ndarray) -> np.ndarray:
        """Map detector pixels back to the padded focal plane."""
        padded = self._convolve(np.pad(image, self.guard)[::-1])
        sheared = self._shift(padded, self._shear_y.conj(), axis=0)
        return self._shift(sheared, self._shear_x.conj(), axis=1)

    @property
    def _inner(self) -> slice:
        return slice(self.guard, self.n_padded - self.guard)

    def _convolve(self, image: np.ndarray) -> np.ndarray:
        shape = (self.n_padded, self.n_padded)
        return fft.irfft2(fft.rfft2(image) * self._transfer, shape)

    def _shift(self, image: np.ndarray, phase: np.ndarray, axis: int) -> np.ndarray:
        # Fourier shifts are exact here because native pixels already sample the
        # intensity finely enough. Interpolating instead would add its own blur, which
        # the fit would confuse with charge diffusion.
        return fft.irfft(fft.rfft(image, axis=axis) * phase, self.n_padded, axis=axis)


class WeakLensNetwork:
    """Predict NIRCam weak-lens image pairs from a wavefront map.

    Parameters
    ----------
    calibration : Calibration, optional
        Fixed instrument terms. The default is ideal optics.
    n_pupil : int
        Width of the pupil grid.
    n_detector : int
        Width of the predicted images, in pixels.
    n_wavelengths : int
        Samples across the F212N filter. Three are enough: five gave no better fit to
        real pairs.
    guard : int
        Extra detector pixels computed on every side.
    """

    def __init__(
        self,
        calibration: Calibration | None = None,
        n_pupil: int = 256,
        n_detector: int = 128,
        n_wavelengths: int = 3,
        guard: int = 16,
    ):
        self.calibration = calibration or Calibration()
        self.pupil = instrument.load_pupil(n_pupil)
        self.wavelengths_m, self.weights = instrument.load_bandpass(n_wavelengths)
        self.n_pupil = n_pupil
        self.n_detector = n_detector
        self.guard = guard

        n_padded = n_detector + 2 * guard
        self._detector_m = (
            np.arange(n_padded) - (n_padded - 1) / 2
        ) * instrument.PIXEL_PITCH_M
        x = self.pupil.coordinate_m
        self._radius2_m2 = x[:, None] ** 2 + x[None, :] ** 2
        self.lens_basis = _lens_difference_basis(self.pupil)

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        opd_nm: np.ndarray,
        alignment: np.ndarray,
        calibration: Calibration | None = None,
    ) -> ForwardPass:
        """Predict both images.

        Parameters
        ----------
        opd_nm : ndarray, shape (n_pupil, n_pupil)
            Wavefront error.
        alignment : ndarray, shape (2, 3)
            Image shift and defocus offset for each lens.
        calibration : Calibration, optional
            Overrides the network's own, which is how the calibration itself is fitted.

        Returns
        -------
        ForwardPass
        """
        calibration = calibration or self.calibration
        detector = DetectorLayer(self.n_detector, self.guard, calibration)

        amplitude = self.pupil.amplitude
        if calibration.amplitude_percent is not None:
            amplitude = amplitude * np.exp(calibration.amplitude_percent / 100)
        difference_nm = np.tensordot(calibration.lens_difference_nm, self.lens_basis, axes=1)
        scale = 1 + calibration.scale_percent / 100

        images, fields = [], []
        for lens, (shift_x, shift_y, defocus_um) in zip(
            instrument.LENSES, alignment, strict=True
        ):
            # Only the difference between the lenses can be measured. Anything common to
            # both is indistinguishable from the telescope's own wavefront.
            share = 0.5 if lens == "WLP8" else -0.5
            defocus_m = instrument.NOMINAL_DEFOCUS_M[lens] + defocus_um * UM
            paths = tuple(
                self._propagate(
                    amplitude,
                    opd_nm + share * difference_nm,
                    defocus_m,
                    (shift_x, shift_y),
                    scale,
                    wavelength_m,
                    weight,
                )
                for wavelength_m, weight in zip(self.wavelengths_m, self.weights, strict=True)
            )
            intensity = sum(path.weight * np.abs(path.focal) ** 2 for path in paths)
            image = detector.apply(intensity)
            images.append(_spread_charge(image, calibration.charge_spreading[0]))
            fields.append(paths)
        return ForwardPass(np.stack(images), tuple(fields), detector)

    def _propagate(
        self, amplitude, opd_nm, defocus_m, shift_px, scale, wavelength_m, weight
    ) -> PropagatedField:
        focal_length = instrument.FOCAL_LENGTH_M
        distance = focal_length + defocus_m

        # Moving the detector out of focus is equivalent to a quadratic phase on the
        # pupil, so one matrix product per axis replaces a sampled Fresnel integral.
        mirror_phase = -2 * np.pi * opd_nm * NM / wavelength_m
        lens_phase = (
            -np.pi * defocus_m / focal_length * self._radius2_m2 / (wavelength_m * distance)
        )
        pupil = amplitude * np.exp(1j * (mirror_phase + lens_phase))

        kernel_x = self._kernel(shift_px[0], scale[0], wavelength_m, distance)
        kernel_y = self._kernel(shift_px[1], scale[1], wavelength_m, distance)
        focal = kernel_y @ pupil @ kernel_x.T
        return PropagatedField(wavelength_m, weight, pupil, kernel_x, kernel_y, focal)

    def _kernel(self, shift_px, scale, wavelength_m, distance_m) -> np.ndarray:
        # Shifts are angles on the sky, so they grow with the propagation distance.
        shift_m = shift_px * instrument.PIXEL_PITCH_M * distance_m / instrument.FOCAL_LENGTH_M
        position_m = self._detector_m * scale + shift_m
        pupil_step_m = instrument.PUPIL_DIAMETER_M / self.n_pupil
        norm = np.sqrt(pupil_step_m * instrument.PIXEL_PITCH_M / (wavelength_m * distance_m))
        phase = np.outer(position_m, self.pupil.coordinate_m) / (wavelength_m * distance_m)
        return norm * np.exp(-2j * np.pi * phase)

    # ------------------------------------------------- linearized and backward

    # Charge spreading is left out of the four methods below. It alters neighboring
    # pixels by well under one percent, too little to affect the direction of a
    # correction, and every residual is still computed with the full forward pass.

    def opd_to_images(self, state: ForwardPass, d_opd_nm: np.ndarray) -> np.ndarray:
        """Change in the images for a small change in the wavefront."""
        return self._linear_images(state, d_opd_nm, _opd_response)

    def amplitude_to_images(self, state: ForwardPass, d_percent: np.ndarray) -> np.ndarray:
        """Change in the images for a small change in the amplitude map."""
        return self._linear_images(state, d_percent, _amplitude_response)

    def images_to_opd(self, state: ForwardPass, images: np.ndarray) -> np.ndarray:
        """Adjoint of `opd_to_images`: carry an image residual back to the mirror."""
        return self._backward(state, images, _opd_response)

    def images_to_amplitude(self, state: ForwardPass, images: np.ndarray) -> np.ndarray:
        """Adjoint of `amplitude_to_images`."""
        return self._backward(state, images, _amplitude_response)

    def _linear_images(self, state, change, response) -> np.ndarray:
        images = []
        for paths in state.fields:
            intensity = 0.0
            for path in paths:
                d_pupil = path.pupil * response(path.wavelength_m) * change
                d_focal = path.kernel_y @ d_pupil @ path.kernel_x.T
                intensity = intensity + 2 * path.weight * np.real(path.focal.conj() * d_focal)
            images.append(state.detector.apply(intensity))
        return np.stack(images)

    def _backward(self, state, images, response) -> np.ndarray:
        gradient = np.zeros((self.n_pupil, self.n_pupil))
        for paths, image in zip(state.fields, images, strict=True):
            residual = state.detector.adjoint(image)
            for path in paths:
                at_pupil = (
                    path.kernel_y.conj().T @ (path.focal * residual) @ path.kernel_x.conj()
                )
                gradient += (
                    2
                    * path.weight
                    * np.real(at_pupil.conj() * response(path.wavelength_m) * path.pupil)
                )
        return gradient * self.pupil.mask


def _opd_response(wavelength_m: float) -> complex:
    return -2j * np.pi * NM / wavelength_m


def _amplitude_response(wavelength_m: float) -> float:  # noqa: ARG001
    return 0.01


def _pixel_response(frequency: np.ndarray) -> np.ndarray:
    return np.mean([np.cos(2 * np.pi * frequency * x) for x in _SUBPIXEL_OFFSETS], axis=0)


def _spread_charge(image: np.ndarray, strength: float) -> np.ndarray:
    """Move charge from bright pixels to fainter neighbors, conserving the total."""
    if strength == 0:
        return image
    spread = image.copy()
    for axis in (0, 1):
        mean = (np.roll(image, -1, axis) + image) / 2
        flow = np.diff(image, axis=axis) * mean.take(range(image.shape[axis] - 1), axis)
        flow *= strength * _CHARGE_SPREADING_UNIT / image.max()
        after = [(0, 0), (0, 0)]
        before = [(0, 0), (0, 0)]
        after[axis], before[axis] = (0, 1), (1, 0)
        spread += np.pad(flow, after) - np.pad(flow, before)
    return spread


def _lens_difference_basis(pupil: instrument.Pupil) -> np.ndarray:
    """Build the maps that describe how the two lenses differ.

    The first eight are astigmatism, coma, trefoil, spherical, and one secondary
    astigmatism term. The rest are Legendre products of degree 3 to 7, made orthogonal
    to the first eight and to image shift and defocus, which are fitted separately.

    Returns
    -------
    ndarray, shape (20, n_pupil, n_pupil)
        Maps with unit RMS over the mirror.
    """
    radius = instrument.PUPIL_DIAMETER_M / 2
    x = pupil.coordinate_m[None, :] / radius
    y = pupil.coordinate_m[:, None] / radius
    r2 = x**2 + y**2
    mask = pupil.mask

    low_order = [
        x**2 - y**2,
        2 * x * y,
        (3 * r2 - 2) * x,
        (3 * r2 - 2) * y,
        x**3 - 3 * x * y**2,
        3 * x**2 * y - y**3,
        6 * r2**2 - 6 * r2 + 1,
        (4 * r2 - 3) * (x**2 - y**2),
    ]
    basis = []
    for term in low_order:
        term = term - term[mask].mean()
        basis.append(np.where(mask, term / term[mask].std(), 0.0))

    fitted_elsewhere = [np.ones_like(r2), x + 0 * y, y + 0 * x, r2]
    spanned = np.stack([term[mask] for term in (*fitted_elsewhere, *basis)], axis=1)
    orthonormal = np.linalg.qr(spanned)[0]

    for degree in range(3, 8):
        for order_x in range(degree + 1):
            if len(basis) == N_LENS_TERMS:
                return np.stack(basis)
            product = _legendre(x, order_x) * _legendre(y, degree - order_x)
            values = product[mask]
            # Projecting twice removes the rounding error left by the first pass.
            remainder = values - orthonormal @ (orthonormal.T @ values)
            remainder -= orthonormal @ (orthonormal.T @ remainder)
            if remainder.std() < 1e-3 * values.std():
                continue
            unit = remainder / np.linalg.norm(remainder)
            orthonormal = np.column_stack([orthonormal, unit])
            term = np.zeros_like(r2)
            term[mask] = unit / unit.std()
            basis.append(term)
    return np.stack(basis)


def _legendre(x: np.ndarray, order: int) -> np.ndarray:
    return legendre.legval(x, np.eye(order + 1)[order])
