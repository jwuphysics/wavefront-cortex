"""Fit the calibration pair with camino's default pixel fit, for comparison.

With ``--rotate-pupil 0.19``, camino's pupil map is turned by the detector rotation that
this package finds, which tests the rotation in an independent code.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from camino.fitting import FitConfig, fit_data, load_data
from scipy.ndimage import rotate

from wavefront_cortex import Calibration, WeakLensNetwork, fetch_strip, read_pair, retrieve
from wavefront_cortex.instrument import LENSES, pupil_path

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


def main() -> None:
    """Fit the same strips with both codes and print chi-squared."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--rotate-pupil", type=float, default=0.0, metavar="DEG")
    args = parser.parse_args()

    observations = Table.read(OBSERVATIONS)
    row = observations[observations["role"] == "calibration"][0]
    strips = [
        fetch_strip(row[lens], row["detector"], args.directory) for lens in ("wlp8", "wlm8")
    ]

    network = WeakLensNetwork(Calibration.nrca1())
    chi2 = {"network": retrieve(read_pair(*strips), network).chi2}

    with tempfile.TemporaryDirectory() as scratch:
        pupil = rotated_pupil(args.rotate_pupil, scratch) if args.rotate_pupil else None
        problem = load_data(
            *strips,
            pupil_path=pupil,
            config=FitConfig.for_mode("pixel", show_plots=False, progress=False),
        )
        fit = fit_data(data=problem)
    chi2["camino"] = [fit.products[lens]["mean_z2"] for lens in LENSES]

    for name, (wlp8, wlm8) in chi2.items():
        print(f"{name:7s} WLP8 {wlp8:.2f}  WLM8 {wlm8:.2f}")


if __name__ == "__main__":
    main()
