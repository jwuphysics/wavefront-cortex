"""Calibrate the positions of the lenses, and the blur and readout delay of the detector.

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
from wavefront_cortex.cgi.linear import InstrumentTerm
from wavefront_cortex.cgi.readout import delayed_fraction
from wavefront_cortex.cgi.solver import INSTRUMENT_TERMS, predict_exposure

VISITS = Path(__file__).with_name("visits.ecsv")
FITTED_EXPOSURES = (0, 1)
TERMS = (*INSTRUMENT_TERMS, InstrumentTerm("delayed_charge", tolerance=0.05, step=0.01))
STEPS = {
    "detector_shift_mm": (-0.4, -0.2, 0.2, 0.4, 2.0),
    "pupil_lens_shift_mm": (-0.8, -0.4, 0.4, 0.8, 1.6),
    "pupil_lens_offset": (-0.1, -0.05, 0.05, 0.1),
    "charge_diffusion_px2": (-0.2, -0.1, 0.1),
    "delayed_charge": (-0.09, -0.06, -0.03, 0.03),
}
"""Changes from the adopted values. The last ones of the shifts are the prescription, and the
first one of the delayed charge is a detector without delay.
"""


def try_calibration(path: Path, state: int, calibration: CgiCalibration):
    """Retrieve the field with one calibration, and predict the third exposure."""
    images = read_state(path, state, FITTED_EXPOSURES)
    aperture = trace_aperture(read_state(path, state)[0], calibration=calibration)
    network = CgiNetwork(aperture, images, calibration)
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
    # The lens maps are measured after these numbers, and depend on them.
    adopted = replace(
        CgiCalibration(), delayed_charge=delayed_fraction(row["date"]), lens_maps=None
    )
    todo = [(term, step) for term in TERMS for step in STEPS[term.name] if step != 0]
    with ProcessPoolExecutor(args.workers) as pool:
        reference = pool.submit(try_calibration, path, state, adopted)
        jobs = [
            pool.submit(try_calibration, path, state, term.changed(adopted, step))
            for term, step in todo
        ]
        results = {item: job.result() for item, job in zip(todo, jobs, strict=True)}
        results |= {(term, 0.0): reference.result() for term in TERMS}

    names = {term: term.name for term in TERMS}
    for term in TERMS:
        if term.index is not None:
            names[term] += ("_row", "_column")[term.index]
    rows = [
        (names[term], term.value(adopted) + step, *results[term, step])
        for term in TERMS
        for step in sorted((*STEPS[term.name], 0.0))
    ]
    table = Table(rows=rows, names=("term", "value", "chi2", "chi2_left_out"))
    table["value"].info.format = ".2f"
    for name in table.colnames[2:]:
        table[name].info.format = ".3f"
    table.write(args.output, overwrite=True)
    table.pprint(max_lines=-1)
    for name in names.values():
        # The minimum of the parabola through the best value and its neighbors.
        part = table[table["term"] == name]
        best = int(np.clip(np.argmin(part["chi2_left_out"]), 1, len(part) - 2))
        near = part[best - 1 : best + 2]
        curve = np.polyfit(near["value"], near["chi2_left_out"], 2)
        print(f"{name}: best value {-curve[1] / (2 * curve[0]):.3f}")


if __name__ == "__main__":
    main()
