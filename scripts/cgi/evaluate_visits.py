"""Retrieve the pupil field of every visit, and predict an exposure that was left out."""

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
    read_field,
    read_state,
    retrieve,
    trace_aperture,
    write_field,
)
from wavefront_cortex.cgi.solver import POLISHED, predict_exposure

VISITS = Path(__file__).with_name("visits.ecsv")
FITTED_EXPOSURES = (0, 1)
TEST_EXPOSURE = (2,)

# A state with pokes differs from the flat state only near the pokes, so it can start from
# there and needs fewer iterations.
POKE_SCHEDULE = ((POLISHED, 3, 30), (POLISHED, 5, 40))


def fit_state(
    visit, state, flat, directory, output, dark_shadows, calibration
) -> tuple[float, float]:
    """Fit one mirror state, unless it is done, and return its two chi-squared values."""
    path = output / f"cgi_{visit}_{state}.fits"
    if not path.exists():
        data = directory / f"cgi_{visit}.fits"
        # Pokes leave marks on the pupil image, so trace the aperture without them.
        aperture = trace_aperture(read_state(data, flat)[0], calibration=calibration)
        images = read_state(data, state, FITTED_EXPOSURES)
        network = CgiNetwork(aperture, images, calibration)
        if state == flat:
            # Each visit starts from a flat wavefront, so that visits stay independent.
            result = retrieve(images, network, dark_shadows=dark_shadows)
        else:
            start, *_ = read_field(output / f"cgi_{visit}_{flat}.fits")
            result = retrieve(images, network, schedule=POKE_SCHEDULE, start=start)
        left_out = read_state(data, state, TEST_EXPOSURE)
        predicted = predict_exposure(left_out, network, result.field)
        header = {f"TEST_{index}": value for index, value in enumerate(predicted)}
        header |= {"VISITID": visit, "STATE": state, "DATE-OBS": images[1].date}
        write_field(path, result.field, aperture, result.chi2, **header)
    *_, header = read_field(path)
    fitted, predicted = (
        float(np.mean([header[f"{name}_{index}"] for index in range(1, 5)]))
        for name in ("CHI2", "TEST")
    )
    print(f"{visit} state {state}: chi2 {fitted:.2f}, left out {predicted:.2f}", flush=True)
    return fitted, predicted


def main() -> None:
    """Fit every mirror state and tabulate chi-squared. Finished states are skipped."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("data/fields"))
    parser.add_argument("--workers", type=int, default=1, help="simultaneous fits")
    parser.add_argument(
        "--dark-shadows",
        action="store_true",
        help="assume that no light enters the shadows, and fit only the states without pokes",
    )
    parser.add_argument(
        "--perfect-lenses",
        action="store_true",
        help="leave out the aberrations of the defocus lenses",
    )
    args = parser.parse_args()
    calibration = CgiCalibration()
    if args.perfect_lenses:
        calibration = replace(calibration, lens_maps=None)
    args.output.mkdir(parents=True, exist_ok=True)

    visits = Table.read(VISITS)
    for visit in visits["visit"]:
        fetch_visit(visit, args.directory)
    states = [
        (str(row["visit"]), state, int(row["flat_state"]), str(row["role"]))
        for row in visits
        for state in range(row["n_states"])
    ]
    rounds = [[s for s in states if s[1] == s[2]]]
    if not args.dark_shadows:
        rounds.append([s for s in states if s[1] != s[2]])
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for batch in rounds:
            jobs = [
                pool.submit(
                    fit_state,
                    *state[:3],
                    args.directory,
                    args.output,
                    args.dark_shadows,
                    calibration,
                )
                for state in batch
            ]
            rows += [
                (visit, role, state, state == flat, *job.result())
                for (visit, state, flat, role), job in zip(batch, jobs, strict=True)
            ]

    names = ("visit", "role", "state", "is_flat", "chi2", "chi2_left_out")
    table = Table(rows=rows, names=names)
    table.write(args.output / "chi2.ecsv", overwrite=True)
    held_out = table[table["role"] == "evaluation"]
    print("mean chi2 per pixel for the held-out visits")
    print(f"  fitted exposures  {np.mean(held_out['chi2']):.2f}")
    print(f"  exposure left out {np.mean(held_out['chi2_left_out']):.2f}")


if __name__ == "__main__":
    main()
