"""Recover a known pupil field from images made with JPL's diffraction model of CGI.

The images come from roman_preflight_proper, which propagates light through every optic with
its measured surface errors. It shares the lens shapes and distances with this package, but no
code. Install it and PROPER from https://sourceforge.net/projects/cgisim. Making the images
takes about fifteen minutes, so they are saved and reused.

With ``--fit-maps``, the script first measures maps of the defocus lenses from the simulated
images, as with the flight images. The error of the wavefront then shows how much such maps can
correct.
"""

import argparse
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import map_coordinates

from wavefront_cortex.cgi import (
    CgiCalibration,
    CgiNetwork,
    LensMaps,
    StarImage,
    read_state,
    retrieve,
    trace_aperture,
)
from wavefront_cortex.cgi.data import FRAMES_PER_EXPOSURE, READ_NOISE_E
from wavefront_cortex.cgi.instrument import (
    LENSES,
    MEAN_WAVELENGTH_M,
    PIXEL_PITCH_M,
    PUPIL_DIAMETER_M,
    ray_matrix,
)
from wavefront_cortex.cgi.lens_fit import measure_lens_maps
from wavefront_cortex.cgi.lens_maps import locate_beam
from wavefront_cortex.cgi.maps import BANDS, band_limit, remove_pointing, rms_by_band
from wavefront_cortex.cgi.propagation import pixel_response
from wavefront_cortex.cgi.solver import FieldFit, predict_exposure

# Five samples that each carry a fifth of the light through band 1B. The retrieval uses three.
WAVELENGTHS_M = (567.090e-9, 571.052e-9, 574.466e-9, 578.018e-9, 581.828e-9)
OVERSAMPLE = 2
PUPIL_RADIUS_SAMPLES = 154.5
"""Radius of JPL's exit pupil, in samples of its grid."""

REFERENCE = "cgi_0116101005001001001.fits"
"""Observation that sets the flux of the simulated images."""

IMAGING_LENS = "roman_phasec_LENS_phase_error_V1.0.fits"
"""Errors of the lens that makes in-focus images.

JPL's model returns the pupil field after this lens. The images for phase retrieval do not pass
it, so its errors must not count as part of the true wavefront.
"""

FITTED_EXPOSURES = (0, 1)
TO_NM = MEAN_WAVELENGTH_M / (2 * np.pi) * 1e9


def simulate(path: Path, lens_errors: bool) -> None:
    """Save one set of images, and the true field at the pupil."""
    import proper
    import roman_preflight_proper
    from roman_preflight_proper.roman_preflight import roman_preflight

    proper.print_it = False
    source = Path(roman_preflight_proper.data_dir)
    hdus = fits.HDUList([fits.PrimaryHDU()])
    with tempfile.TemporaryDirectory() as folder:
        # Copy the model's data as links, and flatten the maps of the lenses if asked to.
        data = Path(folder)
        (data / "maps").mkdir()
        for item in source.iterdir():
            if item.name != "maps":
                (data / item.name).symlink_to(item)
        for item in (source / "maps").iterdir():
            if item.name == IMAGING_LENS or ("LENS" in item.name and not lens_errors):
                with fits.open(item) as hdu:
                    hdu[0].data *= 0
                    hdu.writeto(data / "maps" / item.name)
            else:
                (data / "maps" / item.name).symlink_to(item)

        def run(wavelength_m, size, **options):
            settings = {
                "cor_type": "hlc",
                "use_fpm": 0,
                "use_lyot_stop": 0,
                "use_field_stop": 0,
                "output_dim": size,
                "data_dir": str(data),
            }
            return roman_preflight(wavelength_m, size, settings | options)[0]

        field = run(WAVELENGTHS_M[2], 1000, end_at_exit_pupil=1)
        hdus.append(fits.ImageHDU(np.stack([field.real, field.imag]), name="FIELD"))
        sampling = PIXEL_PITCH_M / OVERSAMPLE
        for index, lens in enumerate(LENSES):
            if index == 0:
                options, wavelengths = {"use_pupil_lens": 1}, WAVELENGTHS_M[2:3]
            else:
                options, wavelengths = {"use_defocus_lens": index}, WAVELENGTHS_M
            size = 800 if index == 0 else 600
            fields = [run(w, size, final_sampling_m=sampling, **options) for w in wavelengths]
            image = np.mean([np.abs(f) ** 2 for f in fields], axis=0)
            hdus.append(fits.ImageHDU(image.astype("f4"), name=lens))
    hdus.writeto(path)


def make_images(
    path: Path, reference: list[StarImage], blur_px2: float, n_exposures: int, seed: int
) -> list[StarImage]:
    """Put the simulated light on detector pixels, with the flux and noise of real images."""
    rng = np.random.default_rng(seed)
    images = []
    for real in reference:
        light = fits.getdata(path, real.lens).astype(float)
        # PROPER centers its images on a sample, which lies half a sample from the middle.
        response = pixel_response(real.size + 1, OVERSAMPLE, blur_px2)
        extra = (len(light) - response.shape[1]) // 2
        inner = slice(extra, extra + response.shape[1])
        electrons = (response @ light[inner, inner] @ response.T)[:-1, :-1]
        sky = np.percentile(real.data, 2)
        electrons *= np.sum(real.data - sky) / electrons.sum()
        n_frames = n_exposures * FRAMES_PER_EXPOSURE[real.lens]
        variance = (electrons + READ_NOISE_E**2) / n_frames
        noisy = electrons + rng.normal(size=electrons.shape) * np.sqrt(variance)
        bad = np.zeros(electrons.shape, dtype=bool)
        images.append(StarImage(real.lens, noisy, variance, bad, (0, 0)))
    return images


def true_field(path: Path, radii: np.ndarray) -> np.ndarray:
    """Resample the true field to the pupil grid. ``radii`` are in units of JPL's pupil."""
    real, imaginary = fits.getdata(path, "FIELD")
    position = radii * PUPIL_RADIUS_SAMPLES + len(real) // 2
    points = np.meshgrid(position, position, indexing="ij")
    return map_coordinates(real, points, order=3) + 1j * map_coordinates(
        imaginary, points, order=3
    )


def load(directory: Path, lens_errors: bool, fit_maps: bool = False):
    """Return simulated images, one more exposure, their network, and the true field.

    Lens maps take several minutes to fit, so they are saved and reused.
    """
    label = "measured" if lens_errors else "ideal"
    path = directory / f"simulated_{label}_lenses.fits"
    if not path.exists():
        simulate(path, lens_errors)
    blur = CgiCalibration().charge_diffusion_px2
    reference = read_state(directory / REFERENCE, 1, FITTED_EXPOSURES)
    images = make_images(path, reference, blur, len(FITTED_EXPOSURES), seed=1)
    left_out = make_images(path, reference, blur, 1, seed=2)

    # JPL's model has ideal lenses in their prescribed places. Its telescope is slightly small.
    calibration = replace(CgiCalibration.ideal(), charge_diffusion_px2=blur)
    aperture = trace_aperture(images[0], calibration=calibration)
    nominal_px = abs(ray_matrix("PUPIL")[0, 0]) * PUPIL_DIAMETER_M / 2 / PIXEL_PITCH_M
    scale = aperture.radius_px / nominal_px
    calibration = replace(calibration, beam_diameter_percent=100 * (scale - 1))
    network = CgiNetwork(aperture, images, calibration)
    if fit_maps:
        maps_path = directory / f"simulated_{label}_lens_maps.fits"
        if not maps_path.exists():
            fit = FieldFit(images[1:], network, retrieve(images[1:], network).field)
            beam = locate_beam(images, aperture, detector_shift_m=0.0)
            measure_lens_maps([fit], beam).write(maps_path)
        network = network.with_lens_maps(LensMaps.read(maps_path))
    return images, left_out, network, true_field(path, aperture.radii * scale)


def wavefront_error(field, truth: np.ndarray, aperture) -> np.ndarray:
    """Return the error of a retrieved wavefront in nanometers, without tilt and focus."""
    region = aperture.interior
    product = field.complex_field(aperture) * truth.conj()
    phase = np.angle(product * np.exp(-1j * np.angle(product[region].sum())))
    return remove_pointing(phase * TO_NM, aperture.radii, region)


def main() -> None:
    """Retrieve the field and compare it with the truth."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument(
        "--lens-errors",
        action="store_true",
        help="include the surface errors of the lenses that JPL measured on the ground",
    )
    parser.add_argument(
        "--fit-maps", action="store_true", help="measure and correct the aberrations"
    )
    args = parser.parse_args()

    images, left_out, network, truth = load(args.directory, args.lens_errors, args.fit_maps)
    result = retrieve(images, network)
    predicted = predict_exposure(left_out, network, result.field)

    aperture = network.aperture
    region = aperture.interior
    error = wavefront_error(result.field, truth, aperture)
    wavefront = remove_pointing(np.angle(truth) * TO_NM, aperture.radii, region)
    table = Table(np.array(BANDS), names=("low", "high"))
    table["true_wavefront"] = rms_by_band(wavefront, region)
    table["error"] = rms_by_band(error, region)

    # Light in the shadow of the secondary mirror, as a percentage of the open amplitude.
    shadow = np.hypot(aperture.radii[:, None], aperture.radii[None, :]) < 0.2
    truth = truth / np.median(np.abs(truth[region]))
    retrieved = result.field.complex_field(aperture)
    for name, field in (("shadow_true", truth), ("shadow_retrieved", retrieved)):
        inside = np.where(shadow, field, 0)
        bands = [band_limit(inside, high, low)[shadow] for low, high in BANDS]
        table[name] = [100 * np.sqrt(np.mean(np.abs(values) ** 2)) for values in bands]
    for name in table.colnames[2:]:
        table[name].info.format = ".2f"
    table.meta["chi2"] = round(float(result.chi2[1:].mean()), 3)
    table.meta["chi2_left_out"] = round(float(predicted[1:].mean()), 3)
    limits = (23, 60, 80)
    for high, value in zip(
        limits, rms_by_band(error, region, [(0, x) for x in limits]), strict=True
    ):
        table.meta[f"error_{high}"] = round(float(value), 3)
    table.meta["error_total"] = round(float(error[region].std()), 3)
    label = "measured" if args.lens_errors else "ideal"
    label += "_maps" if args.fit_maps else ""
    table.write(f"simulation_{label}.ecsv", overwrite=True)
    table.pprint()
    print("chi2 {chi2}, left out {chi2_left_out}".format(**table.meta))
    for limit in limits:
        print(
            f"error below {limit} cycles per pupil: {table.meta[f'error_{limit}']:.2f} nm RMS"
        )
    print(f"error over all scales: {table.meta['error_total']:.2f} nm RMS")


if __name__ == "__main__":
    main()
