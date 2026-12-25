"""Test the maps of the defocus lenses on mirror states that were not used to measure them.

The light of the pupil image does not pass the defocus lenses, and the fit of the maps does not
use it. The script retrieves the field from the four defocused images alone, once with perfect
lenses and once with the maps. It then compares the pupil image that each field predicts with
the observed one.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.table import Table
from check_pupil_image import BANDS, correlate

from wavefront_cortex.cgi import (
    CgiCalibration,
    CgiNetwork,
    LensMaps,
    read_state,
    retrieve,
    trace_aperture,
)

VISITS = Path(__file__).with_name("visits.ecsv")


def test_state(path: Path, state: int, flat: int, with_maps: bool) -> list[float]:
    """Correlate the pupil image with its prediction in each range of spatial frequency."""
    images = read_state(path, state)
    calibration = replace(
        CgiCalibration(), lens_maps=LensMaps.measured() if with_maps else None
    )
    aperture = trace_aperture(read_state(path, flat)[0], calibration=calibration)
    network = CgiNetwork(aperture, images, calibration)
    field = retrieve(images[1:], network).field
    return correlate(images[0], network.predict("PUPIL", field), aperture.radius_px)


def main() -> None:
    """Tabulate the correlations with and without the maps."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("lens_maps_check.ecsv"))
    parser.add_argument("--workers", type=int, default=1, help="simultaneous fits")
    args = parser.parse_args()

    states = [
        (row["visit"], state, int(row["flat_state"]))
        for row in Table.read(VISITS)
        if row["role"] == "evaluation"
        for state in range(row["n_states"])
        if state != row["flat_state"]
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            [
                pool.submit(
                    test_state, args.directory / f"cgi_{visit}.fits", state, flat, with_maps
                )
                for with_maps in (False, True)
            ]
            for visit, state, flat in states
        ]
        rows = [
            (visit, state, low, high, perfect, mapped)
            for (visit, state, _), pair in zip(states, jobs, strict=True)
            for (low, high), perfect, mapped in zip(
                BANDS, *(job.result() for job in pair), strict=True
            )
        ]
    names = ("visit", "state", "low", "high", "perfect_lenses", "lens_maps")
    table = Table(rows=rows, names=names)
    for name in names[4:]:
        table[name].info.format = ".3f"
    table.write(args.output, overwrite=True)
    table.pprint(max_lines=-1)
    print("mean correlation with perfect lenses and with the maps:")
    for low, high in BANDS:
        band = table[table["low"] == low]
        means = np.mean(band["perfect_lenses"]), np.mean(band["lens_maps"])
        print(f"  {low}-{high} cycles per pupil: {means[0]:.3f} {means[1]:.3f}")


if __name__ == "__main__":
    main()
