"""Test the maps of the defocus lenses on mirror states that were not used to measure them.

The light of the pupil image does not pass the defocus lenses, and the fit of the maps does not
use it. The script retrieves the field from the four defocused images alone, once with perfect
lenses and once with the maps. It then compares the pupil image that each field predicts with
the observed one.

In some visits the beam crosses the lenses at another place. For these, the script adds a fit
with maps that move with the beam. Errors of a lens stay on the glass, so this fit should be
worse.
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
from wavefront_cortex.cgi.solver import FIRM, POLISHED

VISITS = Path(__file__).with_name("visits.ecsv")
MODELS = ("perfect_lenses", "lens_maps", "moved_maps")
MIN_SHIFT = 0.05
"""Move of the beam, in pupil radii, that makes the third fit worthwhile."""

# Without the pupil image, a fit to a state with pokes takes about 20 iterations to converge.
# All models share the first 14, with perfect lenses, which take a quarter of the time.
SHARED_SCHEDULE = ((FIRM, 5, 15), (POLISHED, 9, 40))
FINAL_SCHEDULE = ((POLISHED, 8, 40),)


def test_state(path: Path, state: int, flat: int) -> tuple[dict, dict, float]:
    """Correlate the pupil image with its prediction in each range of spatial frequency.

    Returns
    -------
    correlations : dict
        A list for each model. They are undefined for ``"moved_maps"`` if the beam has not
        moved.
    chi2 : dict
        Mean chi-squared of the fitted images for each model.
    shift : float
        Mean move of the beam on the lenses, in pupil radii.
    """
    images = read_state(path, state)
    calibration = CgiCalibration()
    aperture = trace_aperture(read_state(path, flat)[0], calibration=calibration)
    mapped = CgiNetwork(aperture, images, calibration)
    shifts, maps = mapped.beam_shifts(), calibration.lens_maps
    shift = float(np.hypot(*shifts.T).mean())
    perfect = mapped.with_calibration(replace(calibration, lens_maps=None))
    networks = {"perfect_lenses": perfect, "lens_maps": mapped}
    if shift >= MIN_SHIFT:
        moved = LensMaps(maps.coefficients_nm, maps.beam + shifts)
        networks["moved_maps"] = mapped.with_lens_maps(moved)

    start = retrieve(images[1:], perfect, schedule=SHARED_SCHEDULE).field
    correlations = {model: [np.nan] * len(BANDS) for model in MODELS}
    chi2 = dict.fromkeys(MODELS, np.nan)
    for model, network in networks.items():
        result = retrieve(images[1:], network, schedule=FINAL_SCHEDULE, start=start)
        predicted = network.predict("PUPIL", result.field)
        correlations[model] = correlate(images[0], predicted, aperture.radius_px)
        chi2[model] = float(result.chi2.mean())
    return correlations, chi2, shift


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
            pool.submit(test_state, args.directory / f"cgi_{visit}.fits", state, flat)
            for visit, state, flat in states
        ]
        rows = []
        for (visit, state, _), job in zip(states, jobs, strict=True):
            correlations, chi2, shift = job.result()
            for number, (low, high) in enumerate(BANDS):
                values = [correlations[model][number] for model in MODELS]
                rows.append((visit, state, shift, low, high, *values, *chi2.values()))
            print(visit, state, *(np.round(correlations[m], 3) for m in MODELS), end=" ")
            print("chi2", *(f"{value:.2f}" for value in chi2.values()), flush=True)
    names = ("visit", "state", "beam_shift", "low", "high", *MODELS)
    table = Table(rows=rows, names=(*names, *(f"chi2_{model}" for model in MODELS)))
    for name in ("beam_shift", *table.colnames[5:]):
        table[name].info.format = ".3f"
    table.write(args.output, overwrite=True)
    print("mean correlation with perfect lenses and with the maps:")
    for low, high in BANDS:
        band = table[table["low"] == low]
        means = np.mean(band["perfect_lenses"]), np.mean(band["lens_maps"])
        print(f"  {low}-{high} cycles per pupil: {means[0]:.3f} {means[1]:.3f}")
    moved = table[(table["low"] == 40) & np.isfinite(table["moved_maps"])]
    print("states where the beam has moved, at 40-60 cycles per pupil:")
    moved["visit", "state", "beam_shift", "lens_maps", "moved_maps"].pprint(max_lines=-1)


if __name__ == "__main__":
    main()
