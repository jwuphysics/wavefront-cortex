"""Predict in-focus star images from the retrieved fields, through a lens the fit never used.

Every mirror state starts with four images in focus. For each, the position, blur, flux, and
background of the star are fitted, first with the retrieved wavefront and then with a perfect
one. The wavefront error of the imaging lens itself is not known, and it is left out.

The star would saturate the detector in focus, so these images go through a neutral-density
filter. Its transmission follows from the flux of the same star in the defocused images.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table

from wavefront_cortex.cgi import CgiNetwork, read_field, read_state
from wavefront_cortex.cgi.aperture import grid_meters, grid_radii
from wavefront_cortex.cgi.archive import search_frames
from wavefront_cortex.cgi.data import average_frames, read_cutouts, read_dark
from wavefront_cortex.cgi.instrument import (
    PIXEL_PITCH_M,
    WAVELENGTH_WEIGHTS,
    WAVELENGTHS_M,
    ray_matrix,
)
from wavefront_cortex.cgi.linear import fit_flux
from wavefront_cortex.cgi.maps import remove_pointing, rms_by_band
from wavefront_cortex.cgi.propagation import lens_weights, pixel_response
from wavefront_cortex.cgi.readout import delay_weights, delayed_fraction

VISITS = Path(__file__).with_name("visits.ecsv")
N_FRAMES = 4
CUTOUT_PX = 80
FIT_PX = 48
OVERSAMPLE = 3
LARGE_ERROR_NM = 30.0


class StarModel:
    """Image of a star through the imaging lens."""

    def __init__(self, n_pupil: int):
        pupil_m = grid_meters(n_pupil)
        self.weights = [
            lens_weights(ray_matrix("IMAGING", w), pupil_m, FIT_PX, OVERSAMPLE, w)
            for w in WAVELENGTHS_M
        ]
        radii = grid_radii(n_pupil)
        self.rows, self.columns = np.meshgrid(radii, radii, indexing="ij")
        # Tilt that moves the image by one pixel. The pupil image is inverted, hence the sign.
        lever_m = ray_matrix("IMAGING")[0, 1]
        beam_radius_m = pupil_m[-1] / radii[-1]
        self.tilt_nm = -PIXEL_PITCH_M / lever_m * beam_radius_m * 1e9

        self.delay = np.eye(FIT_PX)

    def set_date(self, date: str) -> None:
        """Choose the readout delay of the detector."""
        self.delay = delay_weights(FIT_PX, delayed_fraction(date))

    def predict(self, amplitude, wavefront_nm, row, column, variance_px2) -> np.ndarray:
        """Return the image for a pupil field given by its amplitude and wavefront."""
        tilt_nm = self.tilt_nm * (row * self.rows + column * self.columns)
        opd_m = 1e-9 * (wavefront_nm + tilt_nm)
        intensity = 0.0
        for wavelength, share, weights in zip(
            WAVELENGTHS_M, WAVELENGTH_WEIGHTS, self.weights, strict=True
        ):
            field = amplitude * np.exp(2j * np.pi * opd_m / wavelength)
            focal = weights @ field.astype(np.complex64) @ weights.T
            intensity = intensity + share * (focal.real**2 + focal.imag**2)
        response = pixel_response(FIT_PX, OVERSAMPLE, max(variance_px2, 0.0))
        return response @ intensity @ response.T @ self.delay.T


def fetch_images(visit: str, n_states: int, directory: Path) -> Path:
    """Save the in-focus frames taken just before the pupil images of every mirror state."""
    path = directory / f"in_focus_{visit}.fits"
    if path.exists():
        return path
    frames = search_frames(visit_id=visit)
    pupil_dates = frames["date"][frames["lens"] == "PUPIL"]
    stars = frames[(frames["lens"] == "IMAGING") & (frames["focal_mask"] == "ND225")]
    defocused = frames[frames["lens"] == "DEFOCUS1"]
    hdus = fits.HDUList([fits.PrimaryHDU()])
    for state in range(n_states):
        before = stars[stars["date"] < pupil_dates[state * len(pupil_dates) // n_states]]
        cube, _ = read_cutouts(before[-N_FRAMES:], CUTOUT_PX, read_dark(), compact=True)
        hdu = fits.ImageHDU(cube, name=f"STATE{state}")
        hdu.header["EXPTIME"] = before["exposure_s"][-1]
        hdu.header["DEFTIME"] = (defocused["exposure_s"][0], "Exposure time of DEFOCUS1")
        hdus.append(hdu)
    hdus.writeto(path)
    return path


def fit_star(model: StarModel, image, amplitude, wavefront_nm) -> tuple[float, float]:
    """Fit the position, blur, flux, and background of one star.

    Returns
    -------
    residual : float
        Sum of the absolute residuals where the star is brighter than 2% of its peak, as a
        share of its light there.
    flux : float
    """
    weight = image.inverse_error.ravel()
    middle = (FIT_PX - 1) / 2
    peak = np.unravel_index(np.argmax(image.data), image.data.shape)
    values = np.array([peak[0] - middle, peak[1] - middle, 0.35])
    step = 0.02

    def solve(columns):
        design = np.stack([*columns, np.ones(FIT_PX**2)], axis=1) * weight[:, None]
        return np.linalg.lstsq(design, image.data.ravel() * weight, rcond=None)[0]

    for _ in range(12):
        base = model.predict(amplitude, wavefront_nm, *values).ravel()
        slopes = [
            (model.predict(amplitude, wavefront_nm, *(values + change)).ravel() - base) / step
            for change in step * np.eye(3)
        ]
        flux, *changes, _ = solve([base, *slopes])
        values += np.clip(np.array(changes) / flux, -0.5, 0.5)

    base = model.predict(amplitude, wavefront_nm, *values).ravel()
    flux, background = solve([base])
    difference = image.data.ravel() - flux * base - background
    bright = base > 0.02 * base.max()
    return np.abs(difference[bright]).sum() / (flux * base[bright].sum()), flux


def main() -> None:
    """Compare every in-focus image with its prediction."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--fields", type=Path, default=Path("data/fields"))
    parser.add_argument("--output", type=Path, default=Path("in_focus.ecsv"))
    args = parser.parse_args()

    rows, model = [], None
    for visit in Table.read(VISITS):
        path = fetch_images(str(visit["visit"]), int(visit["n_states"]), args.directory)
        for state in range(visit["n_states"]):
            field, aperture, _ = read_field(args.fields / f"cgi_{visit['visit']}_{state}.fits")
            model = model or StarModel(len(aperture.radii))
            model.set_date(visit["date"])
            is_open, region = aperture.is_open, aperture.interior
            wavefront = remove_pointing(field.wavefront_nm, aperture.radii, region)
            error_nm = rms_by_band(wavefront, region, ((0, 23),))[0]

            cube, header = fits.getdata(path, f"STATE{state}", header=True)
            trim = (CUTOUT_PX - FIT_PX) // 2
            image = average_frames(cube.astype(float), "IMAGING", (0, 0), trim)
            amplitude = (aperture.transmission + field.amplitude) * is_open
            retrieved, flux = fit_star(model, image, amplitude, field.wavefront_nm * is_open)
            perfect, _ = fit_star(model, image, aperture.transmission * is_open, 0.0)

            images = read_state(args.directory / f"cgi_{visit['visit']}.fits", state)
            defocused = CgiNetwork(aperture, images).predict("DEFOCUS1", field)
            unfiltered = fit_flux(images[1], defocused)[0] / header["DEFTIME"]
            transmission = flux / header["EXPTIME"] / unfiltered
            rows.append(
                (visit["visit"], state, visit["role"], error_nm, 100 * retrieved)
                + (100 * perfect, transmission)
            )
            print(*rows[-1][:2], *(f"{value:.4g}" for value in rows[-1][3:]), flush=True)

    names = ("visit", "state", "role", "error_nm", "retrieved", "perfect", "transmission")
    table = Table(rows=rows, names=names)
    table.write(args.output, overwrite=True)
    held_out = table[table["role"] == "evaluation"]
    print("median residual for the held-out states, as a share of the light in the image:")
    large = held_out["error_nm"] > LARGE_ERROR_NM
    for label, part in (("large", held_out[large]), ("small", held_out[~large])):
        medians = (np.median(part[name]) for name in ("retrieved", "perfect"))
        print(f"  {label} wavefront errors, {len(part)} states:", end=" ")
        print("retrieved {:.1f}%, perfect {:.1f}%".format(*medians))
    values = table["transmission"]
    print(f"transmission of ND225: median {np.median(values):.3e}, scatter {values.std():.0e}")


if __name__ == "__main__":
    main()
