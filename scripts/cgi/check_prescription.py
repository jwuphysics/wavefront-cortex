"""Test the optical prescription by fitting more of it to the calibration visit.

The beam diameter and the focal lengths of the four defocus lenses are fitted together with the
pupil field and the two calibrated numbers.
"""

import argparse
import logging
from pathlib import Path

from astropy.table import Table

from wavefront_cortex.cgi import CgiNetwork, fetch_visit, read_state, trace_aperture
from wavefront_cortex.cgi.solver import (
    FIRM,
    INSTRUMENT_TERMS,
    OPTICAL_TERMS,
    POLISHED,
    FieldFit,
    fit_instrument,
)

VISITS = Path(__file__).with_name("visits.ecsv")


def main() -> None:
    """Fit all terms and print how far they are from the prescription."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    visits = Table.read(VISITS)
    row = visits[visits["role"] == "calibration"][0]
    images = read_state(fetch_visit(row["visit"], args.directory), int(row["flat_state"]))
    fit = FieldFit(images, CgiNetwork(trace_aperture(images[0]), images[0]))
    fit.align()
    for _ in range(5):
        fit.update(FIRM, 15, solve_low_orders=True)
    for _ in range(3):
        fit.update(POLISHED, 30)
    print(f"chi2 with two calibrated numbers: {fit.chi2()[1:].mean():.3f}")

    calibration = fit_instrument(fit, 12, INSTRUMENT_TERMS + OPTICAL_TERMS)
    focal = ", ".join(f"{value:+.3f}" for value in calibration.focal_length_percent)
    print(f"detector shift:   {calibration.detector_shift_mm:.3f} mm")
    print(f"charge diffusion: {calibration.charge_diffusion_px2:.3f} pix2")
    print(f"beam diameter:    {calibration.beam_diameter_percent:+.3f}% from the prescription")
    print(f"focal lengths:    {focal}% from the prescription")
    print(f"chi2:             {fit.chi2()[1:].mean():.3f}")


if __name__ == "__main__":
    main()
