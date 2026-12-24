"""Calibrate the distance from the defocus lenses to the detector, and the detector's blur.

The wavefront adapts to a wrong distance or blur, so a joint fit stays near its starting point.
Here each value gets its own retrieval from two exposures of the calibration visit, and the
third exposure decides between them.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.table import Table

from wavefront_cortex.cgi import (
    CgiCalibration,
    CgiNetwork,
    fetch_visit,
    read_state,
    retrieve,
    trace_aperture,
)
from wavefront_cortex.cgi.solver import predict_exposure

VISITS = Path(__file__).with_name("visits.ecsv")
VALUES = {
    "detector_shift_mm": (-2.5, -2.25, -2.0, -1.75, -1.5, 0.0),
    "charge_diffusion_px2": (0.22, 0.32, 0.42),
}


def try_value(path: Path, state: int, name: str, value: float) -> tuple[float, float]:
    """Retrieve the field with one value, and predict the third exposure."""
    images = read_state(path, state, (0, 1))
    calibration = replace(CgiCalibration(), **{name: value})
    network = CgiNetwork(trace_aperture(read_state(path, state)[0]), images[0], calibration)
    result = retrieve(images, network)
    predicted = predict_exposure(read_state(path, state, (2,)), network, result.field)
    return float(result.chi2[1:].mean()), float(predicted[1:].mean())


def main() -> None:
    """Tabulate chi-squared against each number."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("calibration_scan.ecsv"))
    parser.add_argument("--workers", type=int, default=1, help="simultaneous fits")
    args = parser.parse_args()

    visits = Table.read(VISITS)
    row = visits[visits["role"] == "calibration"][0]
    path, state = fetch_visit(row["visit"], args.directory), int(row["flat_state"])
    todo = [(name, value) for name, values in VALUES.items() for value in values]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(try_value, path, state, name, value) for name, value in todo]
        rows = [(*item, *job.result()) for item, job in zip(todo, jobs, strict=True)]
    table = Table(rows=rows, names=("term", "value", "chi2", "chi2_left_out"))
    for name in table.colnames[2:]:
        table[name].info.format = ".3f"
    table.write(args.output, overwrite=True)
    table.pprint(max_lines=-1)
    for name in VALUES:
        # The minimum of the parabola through the best value and its neighbors.
        part = table[table["term"] == name]
        best = int(np.clip(np.argmin(part["chi2_left_out"]), 1, len(part) - 2))
        near = part[best - 1 : best + 2]
        curve = np.polyfit(near["value"], near["chi2_left_out"], 2)
        print(f"{name}: best value {-curve[1] / (2 * curve[0]):.2f}")


if __name__ == "__main__":
    main()
