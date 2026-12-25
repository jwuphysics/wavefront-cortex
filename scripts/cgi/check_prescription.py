"""Test the optical prescription by fitting more of it to the calibration visit.

The beam diameter and the focal lengths of the four defocus lenses are fitted together with the
pupil field and the positions of the lenses. The images barely constrain some combinations of
them, so the fit drifts slowly. An exposure that was left out shows how much the changes help.
"""

import argparse
import logging
from dataclasses import replace
from pathlib import Path

from astropy.table import Table
from scan_calibration import FITTED_EXPOSURES, VISITS, try_calibration

from wavefront_cortex.cgi import (
    CgiCalibration,
    CgiNetwork,
    fetch_visit,
    read_state,
    trace_aperture,
)
from wavefront_cortex.cgi.solver import (
    FIRM,
    INSTRUMENT_TERMS,
    OPTICAL_TERMS,
    POLISHED,
    FieldFit,
    fit_instrument,
)

# The detector's blur keeps its adopted value. In a joint fit it comes out too small, because
# the wavefront adapts to it.
TERMS = tuple(x for x in INSTRUMENT_TERMS if x.name != "charge_diffusion_px2") + OPTICAL_TERMS


def main() -> None:
    """Fit all terms, print them, and predict the exposure that was left out."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--iterations", type=int, default=30, help="of the joint fit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    visits = Table.read(VISITS)
    row = visits[visits["role"] == "calibration"][0]
    path, state = fetch_visit(row["visit"], args.directory), int(row["flat_state"])
    images = read_state(path, state, FITTED_EXPOSURES)
    # The lens maps would hide errors of the focal lengths, because they include focus.
    adopted = replace(CgiCalibration(), lens_maps=None)
    aperture = trace_aperture(read_state(path, state)[0], calibration=adopted)
    fit = FieldFit(images, CgiNetwork(aperture, images, adopted))
    fit.align()
    for _ in range(5):
        fit.update(FIRM, 15, solve_low_orders=True)
    for _ in range(3):
        fit.update(POLISHED, 30)

    joint = fit_instrument(fit, args.iterations, TERMS)
    focal = ", ".join(f"{value:+.3f}" for value in joint.focal_length_percent)
    offset = ", ".join(f"{value:+.2f}" for value in joint.pupil_lens_offset)
    print(f"detector shift:   {joint.detector_shift_mm:.2f} mm")
    print(f"pupil lens:       {joint.pupil_lens_shift_mm:.2f} mm, axis at {offset}")
    print(f"beam diameter:    {joint.beam_diameter_percent:+.3f}% from the prescription")
    print(f"focal lengths:    {focal}% from the prescription")
    for name, calibration in (("adopted", adopted), ("joint fit", joint)):
        fitted, left_out = try_calibration(path, state, calibration)
        print(f"{name:10s} chi2 {fitted:.3f}, left out {left_out:.3f}", flush=True)


if __name__ == "__main__":
    main()
