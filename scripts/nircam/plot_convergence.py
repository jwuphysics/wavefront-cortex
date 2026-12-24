"""Plot the image residuals and the wavefront at each iteration."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.colors import LinearSegmentedColormap

from wavefront_cortex.nircam import (
    Calibration,
    WeakLensNetwork,
    fetch_strip,
    read_pair,
    retrieve,
)
from wavefront_cortex.nircam.maps import remove_alignment, segment_interiors

OBSERVATIONS = Path(__file__).with_name("observations.ecsv")

ITERATIONS = (0, 1, 2, 3, 6)
RESIDUAL_LIMIT = 8  # in units of the pixel uncertainty
WAVEFRONT_LIMIT_NM = 200

# Blue to red through near-white. The two ends also differ from the middle in lightness,
# so the sign of a feature is still visible to readers with red-green color blindness.
DIVERGING = LinearSegmentedColormap.from_list(
    "wavefront", ["#23307E", "#6F82C9", "#F4F4F6", "#D77A95", "#8E1F48"]
)


def main() -> None:
    """Fit one image pair and save the figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--date", default="2026-09-29", help="a date in observations.ecsv")
    parser.add_argument("--output", type=Path, default=Path("convergence.png"))
    args = parser.parse_args()

    observations = Table.read(OBSERVATIONS)
    row = observations[observations["date"] == args.date][0]
    strips = [
        fetch_strip(row[lens], row["detector"], args.directory) for lens in ("wlp8", "wlm8")
    ]
    pair = read_pair(*strips)
    network = WeakLensNetwork(Calibration.nrca1())
    result = retrieve(pair, network, n_iterations=max(ITERATIONS), keep_history=True)

    figure, axes = plt.subplots(
        2, len(ITERATIONS), figsize=(2.6 * len(ITERATIONS), 5.6), layout="constrained"
    )
    region = segment_interiors(network.pupil, margin=0)
    for column, number in zip(axes.T, ITERATIONS, strict=True):
        state = result.history[number]
        residual = (pair.images[0] - state.models[0]) / pair.errors[0]
        residual = np.where(pair.masked[0], np.nan, residual)
        opd_nm = remove_alignment(state.opd_nm, network.pupil, region, focus=False)
        opd_nm = np.where(network.pupil.mask, opd_nm, np.nan)

        detector_image = column[0].imshow(
            residual, cmap=DIVERGING, vmin=-RESIDUAL_LIMIT, vmax=RESIDUAL_LIMIT, origin="lower"
        )
        wavefront_image = column[1].imshow(
            opd_nm,
            cmap=DIVERGING,
            vmin=-WAVEFRONT_LIMIT_NM,
            vmax=WAVEFRONT_LIMIT_NM,
            origin="lower",
        )
        column[0].set_title(f"Iteration {number}: $\\chi^2$ = {state.chi2.mean():.3g}")
        for axis in column:
            axis.set(xticks=[], yticks=[])
            axis.spines[:].set_visible(False)

    axes[0, 0].set_ylabel("Residual, WLP8")
    axes[1, 0].set_ylabel("Wavefront")
    figure.colorbar(detector_image, ax=axes[0], label="(data − model) / error")
    figure.colorbar(wavefront_image, ax=axes[1], label="OPD (nm)")
    figure.savefig(args.output, dpi=200)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
