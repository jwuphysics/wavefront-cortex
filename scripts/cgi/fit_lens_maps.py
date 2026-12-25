"""Measure the aberrations of the four defocus lenses.

One map per lens has to explain the defocused images of all visits in the fit, together with a
pupil field for each visit. Two visits with different wavefronts are enough. The pupil images
are left out, so they can test the maps.
"""

import argparse
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

from wavefront_cortex.cgi import (
    CgiCalibration,
    CgiNetwork,
    LensMaps,
    fetch_visit,
    find_unpoked_state,
    read_state,
    retrieve,
    trace_aperture,
)
from wavefront_cortex.cgi.lens_fit import LensMapFit, expected_size_nm
from wavefront_cortex.cgi.lens_maps import locate_beam
from wavefront_cortex.cgi.solver import FieldFit

VISITS = ("0116101004001001001", "0110702002002001001")
"""The calibration visit, and one whose wavefront differs from it by 50 nm RMS."""

FITTED_EXPOSURES = (0, 1)
ORDERS = (6, 10, 14)
"""Highest order of the maps in each stage. Starting with few terms saves time."""


def main() -> None:
    """Fit the maps and save them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("visits", nargs="*", default=VISITS)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("lens_maps.fits"))
    parser.add_argument("--iterations", type=int, default=4, help="iterations at each order")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    calibration = replace(CgiCalibration(), lens_maps=None)
    shift_m = calibration.detector_shift_mm / 1000
    data = []
    for visit in args.visits:
        path = fetch_visit(visit, args.directory)
        state = find_unpoked_state(path)
        aperture = trace_aperture(read_state(path, state)[0], calibration=calibration)
        data.append((read_state(path, state, FITTED_EXPOSURES), aperture))
    beam = np.mean(
        [locate_beam(images, aperture, shift_m) for images, aperture in data], axis=0
    )

    maps, fits = LensMaps(np.zeros((4, len(expected_size_nm(ORDERS[0])))), beam), []
    for images, aperture in data:
        defocused = images[1:]
        start = retrieve(defocused, CgiNetwork(aperture, images, calibration)).field
        network = CgiNetwork(aperture, images, replace(calibration, lens_maps=maps))
        fits.append(FieldFit(defocused, network, start))

    for order in ORDERS:
        missing = len(expected_size_nm(order)) - maps.coefficients_nm.shape[1]
        maps = LensMaps(np.pad(maps.coefficients_nm, ((0, 0), (0, missing))), beam)
        for fit in fits:
            fit.network = fit.network.with_lens_maps(maps)
        joint = LensMapFit(fits)
        for _ in range(args.iterations):
            if not joint.update():
                break
        maps = joint.maps
        maps.write(args.output, visits=" ".join(args.visits), order=order)
        print(f"order {order}: chi2 {np.round(joint.chi2(), 3)}", flush=True)
    relative = maps.coefficients_nm - maps.coefficients_nm.mean(axis=0)
    print("RMS over two pupil radii, relative to the mean of the lenses (nm):")
    print(np.sqrt(np.sum(relative**2, axis=1)).round(1))


if __name__ == "__main__":
    main()
