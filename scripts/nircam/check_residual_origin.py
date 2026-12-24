"""Test whether the systematic residuals come from the optics or the detector.

In the first half of 2025 the star was centered five pixels from its later position. Optical
residuals move with the star, and detector residuals stay on the same pixels.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from camino.core import cutout_around_defocused_psf_multi

from wavefront_cortex.nircam import (
    Calibration,
    WeakLensNetwork,
    fetch_strip,
    read_pair,
    retrieve,
)
from wavefront_cortex.nircam.instrument import LENSES

OBSERVATIONS = Path(__file__).with_name("observations.ecsv")

# Pixels dropped along each edge, so that no column wraps around when an image is shifted.
EDGE = 8


def star_column(strip: Path) -> int:
    """Detector column at the center of the cutout around the star."""
    _, center = cutout_around_defocused_psf_multi(fits.getdata(strip, "SCI"))
    return int(round(center[1]))


def correlation(first: np.ndarray, second: np.ndarray, shift: int = 0) -> float:
    """Correlation coefficient after moving the second image by whole columns."""
    inside = (slice(EDGE, -EDGE), slice(EDGE, -EDGE))
    moved = np.roll(second, shift, axis=1)
    return float(np.corrcoef(first[inside].ravel(), moved[inside].ravel())[0, 1])


def main() -> None:
    """Correlate the mean residuals from before and after the move."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    args = parser.parse_args()

    # The amplitude map is left out because it was fitted to this same pattern.
    calibration = replace(Calibration.nrca1(), amplitude_percent=None)
    network = WeakLensNetwork(calibration)

    observations = Table.read(OBSERVATIONS)
    residuals, columns = [], []
    for row in observations[observations["role"] == "evaluation"]:
        strips = [
            fetch_strip(row[lens], row["detector"], args.directory)
            for lens in ("wlp8", "wlm8")
        ]
        pair = read_pair(*strips)
        models = retrieve(pair, network).models
        residuals.append(np.where(pair.masked, 0, (pair.images - models) / pair.errors))
        columns.append(star_column(strips[0]))
        print(f"{row['date']} star at column {columns[-1]}", flush=True)

    residuals, columns = np.stack(residuals), np.array(columns)
    is_early = columns > columns.mean()
    offset = round(columns[is_early].mean() - columns[~is_early].mean())
    early, late = residuals[is_early].mean(axis=0), residuals[~is_early].mean(axis=0)

    print(f"\ncorrelation of the mean residuals for a {offset}-pixel shift")
    print(f"{'lens':6s} {'aligned on star':>20s} {'aligned on detector':>21s}")
    for lens, first, second in zip(LENSES, early, late, strict=True):
        moved = correlation(first, second, -offset)
        print(f"{lens:6s} {correlation(first, second):20.2f} {moved:21.2f}")


if __name__ == "__main__":
    main()
