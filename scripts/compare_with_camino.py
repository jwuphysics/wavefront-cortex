"""Compare this package with camino on the held-out image pairs.

Both codes fit the same pixels with the same uncertainties, and camino runs with its default
settings. ``--rotate-pupil 0.19`` rotates camino's pupil mask by the calibrated detector
rotation, which tests that rotation in an independent code.
"""

import argparse
import tempfile
from pathlib import Path

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from astropy.io import fits
from astropy.table import Table
from camino.fitting import FitConfig, fit_data, load_data
from scipy.ndimage import rotate

from wavefront_cortex.nircam import (
    Calibration,
    WeakLensNetwork,
    WeakLensPair,
    fetch_strip,
    read_pair,
    retrieve,
)
from wavefront_cortex.nircam.instrument import LENSES, pupil_path
from wavefront_cortex.nircam.maps import rms_difference
from wavefront_cortex.nircam.network import NM

OBSERVATIONS = Path(__file__).with_name("observations.ecsv")


def rotated_pupil(angle_deg: float, directory: str) -> str:
    """Write a rotated copy of camino's pupil map and return its path."""
    native = np.asarray(fits.getdata(pupil_path()), dtype=float)
    illuminated = (native >= native.max()).astype(float)
    # The cut is at half because camino treats any pixel below the maximum as opaque.
    # Interpolated edges would otherwise all be lost and every segment would shrink.
    turned = rotate(illuminated, angle_deg, reshape=False, order=1) >= 0.5
    path = Path(directory) / "pupil.fits"
    fits.writeto(path, turned * native.max())
    return str(path)


def fit_with_camino(
    strips: list[Path],
    masked: np.ndarray,
    n_wavelengths: int = 1,
    pupil: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return camino's wavefront map (nm) and its best-fitting images."""
    config = FitConfig.for_mode(
        "pixel", show_plots=False, progress=False, n_wavels=n_wavelengths
    )
    problem = load_data(*strips, pupil_path=pupil, config=config)
    for lens, mask in zip(LENSES, masked, strict=True):
        exposure = problem.exposures[lens]
        problem.exposures[lens] = eqx.tree_at(
            lambda e: e.bad, exposure, jnp.asarray(mask, dtype=exposure.bad.dtype)
        )
    fit = fit_data(data=problem)
    opd_nm = np.asarray(fit.params["aberrations_shared"]) / NM
    # camino's map is twice as fine as the network's.
    opd_nm = opd_nm.reshape(256, 2, 256, 2).mean(axis=(1, 3))
    return opd_nm, np.stack([fit.products[lens]["model"] for lens in LENSES])


def mean_chi2(pair: WeakLensPair, models: np.ndarray, pixels: np.ndarray) -> float:
    """Mean squared residual over the chosen pixels, averaged over both images."""
    squared = ((pair.images - models) / pair.errors) ** 2
    return float(np.mean([squared[i][pixels[i]].mean() for i in range(len(LENSES))]))


def main() -> None:
    """Fit each held-out pair with both codes and tabulate the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--dates", nargs="+", help="default: all held-out pairs")
    parser.add_argument("--rotate-pupil", type=float, default=0.0, metavar="DEG")
    parser.add_argument("--wavelengths", type=int, default=1, help="used by camino")
    parser.add_argument("--output", type=Path, default=Path("camino_comparison.ecsv"))
    args = parser.parse_args()

    network = WeakLensNetwork(Calibration.nrca1())
    observations = Table.read(OBSERVATIONS)
    if args.dates:
        observations = observations[np.isin(observations["date"], args.dates)]
    else:
        observations = observations[observations["role"] == "evaluation"]

    columns = ("network", "camino", "network_masked", "camino_masked", "map_difference_nm")
    table = Table(names=("date", *columns), dtype=("U10", *["f8"] * len(columns)))
    for name in columns:
        table[name].info.format = ".2f"

    with tempfile.TemporaryDirectory() as scratch:
        pupil = rotated_pupil(args.rotate_pupil, scratch) if args.rotate_pupil else None
        for row in observations:
            strips = [
                fetch_strip(row[lens], row["detector"], args.directory)
                for lens in ("wlp8", "wlm8")
            ]
            pair = read_pair(*strips)
            partial = pair.with_holdout(0.1, seed=1)
            masked_only = partial.masked & ~pair.masked

            ours = retrieve(pair, network)
            ours_partial = retrieve(partial, network)
            settings = (args.wavelengths, pupil)
            camino_opd, camino_images = fit_with_camino(strips, pair.masked, *settings)
            _, camino_partial = fit_with_camino(strips, partial.masked, *settings)
            table.add_row(
                (
                    row["date"],
                    mean_chi2(pair, ours.models, ~pair.masked),
                    mean_chi2(pair, camino_images, ~pair.masked),
                    mean_chi2(pair, ours_partial.models, masked_only),
                    mean_chi2(pair, camino_partial, masked_only),
                    rms_difference(ours.opd_nm, camino_opd, network.pupil),
                )
            )
            table[-1:].pprint(max_width=-1)
    table.write(args.output, overwrite=True)

    print("\nmean")
    for name in columns:
        print(f"  {name:18s} {np.mean(table[name]):.2f}")


if __name__ == "__main__":
    main()
