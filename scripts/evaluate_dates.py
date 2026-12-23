"""Test the frozen calibration on dates that were not used to fit it."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.table import Table

from wavefront_cortex import Calibration, WeakLensNetwork, fetch_strip, read_pair, retrieve
from wavefront_cortex.maps import rms_difference

OBSERVATIONS = Path(__file__).with_name("observations.ecsv")


def main() -> None:
    """Retrieve every date with three networks and tabulate chi-squared."""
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

    table = Table(names=("date", "role", *networks), dtype=("U10", "U11", *["f8"] * 3))
    maps = {}
    for row in Table.read(OBSERVATIONS):
        strips = [
            fetch_strip(row[lens], row["detector"], args.directory)
            for lens in ("wlp8", "wlm8")
        ]
        pair = read_pair(*strips)
        results = {name: retrieve(pair, network) for name, network in networks.items()}
        table.add_row(
            (row["date"], row["role"], *[result.chi2.mean() for result in results.values()])
        )
        maps[row["role"]] = results["with_amplitude"].opd_nm
        print(
            *(
                f"{value:.2f}" if name in networks else value
                for name, value in zip(table.colnames, table[-1], strict=True)
            )
        )

    for name in networks:
        table[name].info.format = ".2f"
    table.write(args.output, overwrite=True)

    unseen = table[table["role"] == "evaluation"]
    print("\nmean chi2 over the evaluation dates")
    for name in networks:
        print(f"  {name:15s} {np.mean(unseen[name]):.2f}")
    repeat = rms_difference(
        maps["calibration"], maps["repeat"], networks["with_amplitude"].pupil
    )
    print(f"maps taken four days apart differ by {repeat:.1f} nm RMS")


if __name__ == "__main__":
    main()
