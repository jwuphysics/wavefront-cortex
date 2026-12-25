"""Compare versions of the model, on simulated images and on repeated visits.

The simulations include the lens errors that JPL measured on the ground, so they show which
version recovers the true wavefront best. Chi-squared of an exposure that was left out does not
show that, because errors of the lenses are the same in every exposure.

JPL's model has an ideal pupil lens. The version with such a lens therefore differs from the
adopted one only on the repeated visits. The lenses in the simulation have their own errors, so
their maps are measured from the simulated images.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.table import Table
from check_simulations import FITTED_EXPOSURES, load, wavefront_error
from compare_visits import REPEATED

from wavefront_cortex.cgi import (
    CgiCalibration,
    CgiNetwork,
    find_unpoked_state,
    read_state,
    retrieve,
    trace_aperture,
)
from wavefront_cortex.cgi.linear import Smoothing
from wavefront_cortex.cgi.maps import remove_pointing, rms_by_band
from wavefront_cortex.cgi.solver import DEFAULT_SCHEDULE, POLISHED, predict_exposure

WEAK = Smoothing(
    wavefront_slope=1e-6,
    wavefront_bend=5e-6,
    amplitude_slope=0.015,
    amplitude_bend=0.05,
    amplitude_size=0.2,
)
MODELS = {
    "adopted": (POLISHED, False),
    "perfect defocus lenses": (POLISHED, False),
    "ideal pupil lens": (POLISHED, False),
    "dark shadows": (POLISHED, True),
    "weak smoothing": (WEAK, False),
}
IDEAL_PUPIL_LENS = replace(
    CgiCalibration(),
    pupil_lens_aberration=0.0,
    pupil_lens_offset=(0.0, 0.0),
    pupil_lens_shift_mm=1.05,
)
"""The distance is the one that predicts new exposures best without the aberration."""

CALIBRATIONS = {
    "ideal pupil lens": IDEAL_PUPIL_LENS,
    "perfect defocus lenses": replace(CgiCalibration(), lens_maps=None),
}
CONTROLLED = ((0, 23),)


def fit(model: str, images, network):
    """Retrieve a field with one version of the model."""
    smoothing, dark_shadows = MODELS[model]
    schedule = tuple(
        (smoothing if prior is POLISHED else prior, n_iterations, n_steps)
        for prior, n_iterations, n_steps in DEFAULT_SCHEDULE
    )
    return retrieve(images, network, schedule=schedule, dark_shadows=dark_shadows)


def fit_simulation(model: str, directory: Path) -> tuple[float, float, float]:
    """Error below 23 cycles per pupil and in total, and chi-squared of a new exposure."""
    with_maps = model != "perfect defocus lenses"
    images, left_out, network, truth = load(directory, lens_errors=True, fit_maps=with_maps)
    result = fit(model, images, network)
    region = network.aperture.interior
    error = wavefront_error(result.field, truth, network.aperture)
    chi2 = predict_exposure(left_out, network, result.field)[1:].mean()
    return rms_by_band(error, region, CONTROLLED)[0], error[region].std(), chi2


def fit_visit(model: str, directory: Path, visit: str):
    """Wavefront of one visit, and chi-squared of the exposure that was left out."""
    path = directory / f"cgi_{visit}.fits"
    state = find_unpoked_state(path)
    calibration = CALIBRATIONS.get(model, CgiCalibration())
    aperture = trace_aperture(read_state(path, state)[0], calibration=calibration)
    images = read_state(path, state, FITTED_EXPOSURES)
    network = CgiNetwork(aperture, images, calibration)
    result = fit(model, images, network)
    chi2 = predict_exposure(read_state(path, state, (2,)), network, result.field)[1:].mean()
    return result.field.wavefront_nm, aperture, chi2


def main() -> None:
    """Fit every version and write the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("models.ecsv"))
    parser.add_argument("--workers", type=int, default=1, help="simultaneous fits")
    args = parser.parse_args()

    # Measure the simulated maps once, before several processes need them.
    load(args.directory, lens_errors=True, fit_maps=True)
    with ProcessPoolExecutor(args.workers) as pool:
        simulated = {
            m: pool.submit(fit_simulation, m, args.directory)
            for m in MODELS
            if m != "ideal pupil lens"
        }
        observed = {
            m: [pool.submit(fit_visit, m, args.directory, visit) for visit in REPEATED]
            for m in MODELS
        }
        rows = []
        for model in MODELS:
            (first, aperture, chi2), (second, other, other_chi2) = (
                job.result() for job in observed[model]
            )
            region = aperture.interior & other.interior
            difference = remove_pointing(first - second, aperture.radii, region) / np.sqrt(2)
            repeat = rms_by_band(difference, region, CONTROLLED)[0]
            left_out = (chi2 + other_chi2) / 2
            in_simulation = simulated.get(model, simulated["adopted"]).result()
            rows.append((model, *in_simulation, repeat, difference[region].std(), left_out))
    names = ("simulated_23", "simulated_all", "simulated_left_out")
    names += ("repeat_23", "repeat_all", "left_out")
    table = Table(rows=rows, names=("model", *names))
    for name in names:
        table[name].info.format = ".2f"
    table.write(args.output, overwrite=True)
    table.pprint(max_width=-1)


if __name__ == "__main__":
    main()
