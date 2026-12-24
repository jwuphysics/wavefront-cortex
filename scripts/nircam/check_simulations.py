"""Retrieve known wavefronts from images simulated with camino's optics.

The images come from a different implementation on a finer grid, with 1024 points across the
mirror, four samples per pixel, and five wavelengths. The network therefore cannot succeed
by repeating its own approximations. The simulated camera has no rotation, blur, or uneven
amplitude, so the network runs without its calibration.

``--camino`` also fits each pair with camino. Its fit shares the optics that made the images,
which favors it slightly here.
"""

import argparse
import tempfile
from pathlib import Path

import dLux.utils as dlu
import jax
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from camino.core import calc_throughput
from camino.fitting import (
    NIRCamFresnelOptics,
    build_physical_ptt_basis,
    build_segment_labels,
)
from compare_with_camino import fit_with_camino

from wavefront_cortex.nircam import WeakLensNetwork, find_tilted_segment, read_pair, retrieve
from wavefront_cortex.nircam.instrument import (
    NOMINAL_DEFOCUS_M,
    PIXEL_SCALE_ARCSEC,
    pupil_path,
)
from wavefront_cortex.nircam.maps import remove_alignment, rms_difference, segment_interiors

N_PUPIL = 1024
N_DETECTOR = 160
OVERSAMPLE = 4
STELLAR_ELECTRONS = 3e7
BACKGROUND_ELECTRONS = 30
READ_NOISE_ELECTRONS = 12
ELECTRONS_PER_UNIT = 2000.0

# Random seed, and optionally a segment index with its x tilt, y tilt, and piston in nm.
CASES = (
    (11, None),
    (12, None),
    (13, (5, 700.0, -400.0, 100.0)),
    (14, (9, 1500.0, 900.0, -300.0)),
)


def random_wavefront(seed: int, tilted_segment, pupil: np.ndarray) -> np.ndarray:
    """Draw a wavefront (nm) with segment misalignments, figure errors, and one deep bump."""
    rng = np.random.default_rng(seed)
    row, column = np.indices(pupil.shape)
    masks, basis = map(
        np.asarray, build_physical_ptt_basis(build_segment_labels(pupil_path(), 1))
    )

    # Shared polishing-scale structure with a steep power spectrum.
    frequency = N_PUPIL * np.hypot(*np.meshgrid(*[np.fft.fftfreq(N_PUPIL)] * 2))
    frequency[0, 0] = 1
    noise = np.fft.fft2(rng.normal(size=pupil.shape))
    texture = np.real(np.fft.ifft2(noise * frequency**-1.5 * (frequency < 40)))
    texture *= 14 / texture[pupil].std()

    opd = np.zeros(pupil.shape)
    for index, mask in enumerate(masks):
        piston_tilt = basis[3 * index : 3 * index + 3]
        opd += np.tensordot(rng.normal(size=3) * 60 / np.sqrt(1.5), piston_tilt, 1)
        x, y = piston_tilt[1:]
        c = rng.normal(size=4)
        figure = c[0] * (2 * x**2 + 2 * y**2 - 1) + 2 * c[1] * (x**2 - y**2)
        figure += 2 * c[2] * x * y + c[3] * (3 * (x**2 + y**2) - 2) * x
        opd += np.where(mask, figure * 50 / figure[mask > 0].std(), 0)

    # A narrow dent like the one a micrometeoroid left on segment C3 in 2022.
    dented = masks[14] > 0
    distance2 = (row - row[dented].mean()) ** 2 + (column - column[dented].mean()) ** 2
    opd -= 180 * np.exp(-distance2 / (2 * 28**2)) * dented

    if tilted_segment:
        index, x_tilt, y_tilt, piston = tilted_segment
        opd += np.tensordot((piston, x_tilt, y_tilt), basis[3 * index : 3 * index + 3], 1)
    opd = (opd + texture) * pupil
    return opd - opd[pupil].mean()


def write_images(seed: int, opd_nm: np.ndarray, pupil: np.ndarray, folder: Path) -> list[Path]:
    """Simulate both exposures with camino's optics and write them as FITS files."""
    rng = np.random.default_rng(1000 + seed)
    wavelengths, weights = calc_throughput("F212N", nwavels=5)
    # Focus is never set perfectly, so each lens gets a small error the fit has to find.
    defocus_nm = np.array(list(NOMINAL_DEFOCUS_M.values())) * 1e9 + 3e5 * rng.normal(size=2)
    paths = []
    for lens, defocus in zip(NOMINAL_DEFOCUS_M, defocus_nm, strict=True):
        optics = NIRCamFresnelOptics(
            jnp.asarray(pupil, dtype=float),
            defocus=defocus,
            opd=jnp.asarray(opd_nm) * 1e-9,
            wf_npixels=N_PUPIL,
            psf_npixels=N_DETECTOR,
            oversample=OVERSAMPLE,
            orientation="output_flip",
        )
        offset = jnp.asarray(rng.uniform(-0.4, 0.4, 2)) * dlu.arcsec2rad(PIXEL_SCALE_ARCSEC)
        psf = optics.propagate(wavelengths, offset, weights, return_psf=True).data
        frame = np.zeros((512, 512))
        frame[176:336, 176:336] = STELLAR_ELECTRONS * dlu.downsample(
            psf, OVERSAMPLE, mean=False
        )
        electrons = rng.poisson(frame + BACKGROUND_ELECTRONS)
        electrons = electrons + rng.normal(0, READ_NOISE_ELECTRONS, frame.shape)
        variance = frame.clip(0) + BACKGROUND_ELECTRONS + READ_NOISE_ELECTRONS**2

        header = fits.Header(
            {
                "OBS_ID": f"SIM{seed}{lens}",
                "PUPIL": lens,
                "FILTER": "F212N",
                "EXPSTART": 61000.0 + seed,
            }
        )
        science = (electrons / ELECTRONS_PER_UNIT).astype("f4")
        error = (np.sqrt(variance) / ELECTRONS_PER_UNIT).astype("f4")
        hdus = [
            fits.PrimaryHDU(header=header),
            fits.ImageHDU(science, name="SCI"),
            fits.ImageHDU(error, name="ERR"),
        ]
        paths.append(folder / f"{lens}.fits")
        fits.HDUList(hdus).writeto(paths[-1], overwrite=True)
    return paths


def main() -> None:
    """Print the error of each retrieved wavefront."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camino", action="store_true", help="also fit with camino")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)

    native = np.asarray(fits.getdata(pupil_path()), dtype=float)
    pupil = native >= native.max()
    network = WeakLensNetwork()
    factor = N_PUPIL // network.n_pupil
    blocks = (network.n_pupil, factor, network.n_pupil, factor)
    n_open = pupil.reshape(blocks).sum(axis=(1, 3)).clip(1)
    interior = segment_interiors(network.pupil)

    for seed, tilted_segment in CASES:
        truth = random_wavefront(seed, tilted_segment, pupil)
        with tempfile.TemporaryDirectory() as folder:
            exposures = write_images(seed, truth, pupil, Path(folder))
            pair = read_pair(*exposures)
            if args.camino:
                camino_opd, _ = fit_with_camino(exposures, pair.masked)
        truth = truth.reshape(blocks).sum(axis=(1, 3)) / n_open
        size = remove_alignment(truth, network.pupil, interior)[interior].std()

        starts = {"flat start": None}
        if tilted_segment:
            starts["tilt search"] = find_tilted_segment(pair, network)
        if args.camino:
            error = rms_difference(camino_opd, truth, network.pupil)
            print(
                f"true wavefront {size:5.1f} nm RMS, camino      error {error:5.1f} nm",
                flush=True,
            )
        for name, start in starts.items():
            result = retrieve(pair, network, initial_opd_nm=start)
            error = rms_difference(result.opd_nm, truth, network.pupil)
            print(
                f"true wavefront {size:5.1f} nm RMS, {name:11s} error {error:5.1f} nm, "
                f"chi2 {result.chi2.mean():.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
