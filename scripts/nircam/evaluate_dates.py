"""Evaluate the calibration on held-out image pairs."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.table import Table

from wavefront_cortex.nircam import (
    Calibration,
    WeakLensNetwork,
    fetch_strip,
    read_pair,
    retrieve,
)
from wavefront_cortex.nircam.maps import rms_difference

OBSERVATIONS = Path(__file__).with_name("observations.ecsv")


def main() -> None:
    """Fit every pair with three versions of the network and tabulate chi-squared."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("chi2_by_date.ecsv"))
    args = parser.parse_args()

    calibration = Calibration.nrca1()
    # All three use the same smoothing, so any difference in chi-squared comes from the
    # calibration and not from a more flexible wavefront.
    networks = {
        "optics_only": WeakLensNetwork(),
        "with_terms": WeakLensNetwork(replace(calibration, amplitude_percent=None)),
        "with_amplitude": WeakLensNetwork(calibration),
    }

    pupil = networks["with_amplitude"].pupil

    columns = [*networks, *(f"{name}_masked" for name in networks)]
    table = Table(
        names=("date", "role", *columns), dtype=("U10", "U11", *["f8"] * len(columns))
    )
    for name in columns:
        table[name].info.format = ".2f"

    repeat_maps, map_changes = {}, []
    for row in Table.read(OBSERVATIONS):
        strips = [
            fetch_strip(row[lens], row["detector"], args.directory)
            for lens in ("wlp8", "wlm8")
        ]
        pair = read_pair(*strips)
        # Chi-squared in the fitted pixels can also drop through overfitting. Masked pixels
        # test the predictions of the model instead.
        partial = pair.with_holdout(0.1, seed=1)
        masked_only = partial.masked & ~pair.masked

        fitted, predicted, maps = [], [], {}
        for name, network in networks.items():
            result = retrieve(pair, network)
            fitted.append(result.chi2.mean())
            maps[name] = result.opd_nm
            models = retrieve(partial, network).models
            squared = ((pair.images - models) / pair.errors) ** 2
            predicted.append(np.mean([squared[i][masked_only[i]].mean() for i in range(2)]))
        table.add_row((row["date"], row["role"], *fitted, *predicted))
        if row["role"] == "evaluation":
            map_changes.append(
                rms_difference(maps["optics_only"], maps["with_amplitude"], pupil)
            )
        else:
            repeat_maps[row["role"]] = maps["with_amplitude"]
        table[-1:].pprint(max_width=-1)
    table.write(args.output, overwrite=True)

    held_out = table[table["role"] == "evaluation"]
    print("\nmean chi2 for the held-out pairs")
    for name in columns:
        print(f"  {name:21s} {np.mean(held_out[name]):.2f}")
    print(f"the calibration changes the maps by {np.mean(map_changes):.1f} nm RMS on average")
    repeat = rms_difference(repeat_maps["calibration"], repeat_maps["repeat"], pupil)
    print(f"maps taken four days apart differ by {repeat:.1f} nm RMS")


if __name__ == "__main__":
    main()
