"""Fit the fixed instrument terms to the December 2025 calibration pair."""

import argparse
import logging
from pathlib import Path

from astropy.table import Table

from wavefront_cortex.nircam import WeakLensNetwork, fetch_strip, fit_calibration, read_pair

OBSERVATIONS = Path(__file__).with_name("observations.ecsv")

# The masked blocks were used to choose the smoothing strengths. They stay masked here so
# that this script reproduces the calibration that ships with the package.
HOLDOUT_FRACTION = 0.10
HOLDOUT_SEED = 0


def main() -> None:
    """Fit the calibration and write it to a FITS file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("calibration_nrca1.fits"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    observations = Table.read(OBSERVATIONS)
    row = observations[observations["role"] == "calibration"][0]
    strips = [
        fetch_strip(row[lens], row["detector"], args.directory) for lens in ("wlp8", "wlm8")
    ]
    pair = read_pair(*strips)
    calibration = fit_calibration(
        pair.with_holdout(HOLDOUT_FRACTION, HOLDOUT_SEED), WeakLensNetwork()
    )
    calibration.write(
        args.output,
        overwrite=True,
        detector=row["detector"].upper(),
        wlp8=row["wlp8"],
        wlm8=row["wlm8"],
        holdout=HOLDOUT_FRACTION,
        seed=HOLDOUT_SEED,
    )

    rows_deg, columns_deg = calibration.axis_tilts_deg
    print(f"tilt of pixel rows:    {rows_deg:.2f} deg")
    print(f"tilt of pixel columns: {columns_deg:.2f} deg")
    print(f"pixel height / width:  {calibration.pixel_aspect:.4f}")
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
