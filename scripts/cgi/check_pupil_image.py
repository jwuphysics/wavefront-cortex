"""Predict the fine structure of the pupil image from the four defocused images alone.

The retrieval usually fits all five images. Here the pupil image is left out, so it can test
the model of the pupil lens. The script correlates it with its prediction, scale by scale,
once with the calibrated lens and once with an ideal lens at the distance that suits it best.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy import fft
from scipy.ndimage import binary_erosion

from wavefront_cortex.cgi import (
    CgiCalibration,
    CgiNetwork,
    find_unpoked_state,
    read_state,
    retrieve,
    trace_aperture,
)
from wavefront_cortex.cgi.linear import fit_flux
from wavefront_cortex.cgi.solver import FIRM, POLISHED

VISITS = (
    "0116101004001001001",
    "0110701003002001001",
    "0110801002001001001",
    "0116001001001001001",
    "0116101005001001001",
)
"""The calibration visit, and four held-out visits from different programs or months."""

BANDS = ((9, 23), (23, 40), (40, 60), (60, 80))
IDEAL_SHIFTS_MM = np.arange(-1.0, 2.6, 0.5)

# Fits converge more slowly without the pupil image.
SCHEDULE = ((FIRM, 5, 15), (POLISHED, 12, 40))


def correlate(image, model: np.ndarray, radius_px: float) -> list[float]:
    """Correlation of an image with a model in each range of spatial frequency."""
    # Leave out the edges of the aperture, which would dominate.
    region = binary_erosion(image.data > 0.6 * np.median(image.data[image.lit]), iterations=6)
    frequency = fft.fftfreq(image.size) * 2 * radius_px
    radius = np.hypot(frequency[:, None], frequency)
    model = fit_flux(image, model)[0] * model
    spectra = [
        fft.fft2(np.where(region, x - x[region].mean(), 0)) for x in (image.data, model)
    ]
    values = []
    for low, high in BANDS:
        band = (radius >= low) & (radius < high)
        one, other = (fft.ifft2(spectrum * band).real[region] for spectrum in spectra)
        values.append(float(np.corrcoef(one, other)[0, 1]))
    return values


def test_visit(path: Path) -> tuple[list[float], list[float]]:
    """Fit the defocused images of one visit, and compare the predicted pupil images."""
    images = read_state(path, find_unpoked_state(path))
    network = CgiNetwork(trace_aperture(images[0]), images)
    field = retrieve(images[1:], network, schedule=SCHEDULE).field

    radius_px = network.aperture.radius_px
    calibrated = correlate(images[0], network.predict("PUPIL", field), radius_px)
    ideal = []
    for shift in IDEAL_SHIFTS_MM:
        lens = replace(
            CgiCalibration(),
            pupil_lens_aberration=0.0,
            pupil_lens_offset=(0.0, 0.0),
            pupil_lens_shift_mm=float(shift),
        )
        model = network.with_calibration(lens).predict("PUPIL", field)
        ideal.append(correlate(images[0], model, radius_px))
    return calibrated, ideal[int(np.argmax(np.sum(ideal, axis=1)))]


def main() -> None:
    """Tabulate the correlations."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("pupil_image.ecsv"))
    parser.add_argument("--workers", type=int, default=1, help="simultaneous fits")
    args = parser.parse_args()

    paths = [args.directory / f"cgi_{visit}.fits" for visit in VISITS]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(test_visit, paths))
    rows = [
        (visit, low, high, one, other)
        for visit, result in zip(VISITS, results, strict=True)
        for (low, high), one, other in zip(BANDS, *result, strict=True)
    ]
    table = Table(rows=rows, names=("visit", "low", "high", "calibrated", "ideal"))
    for name in table.colnames[3:]:
        table[name].info.format = ".2f"
    table.write(args.output, overwrite=True)
    table.pprint(max_lines=-1)
    print("mean correlation in the held-out visits, with the calibrated and an ideal lens:")
    held_out = table[table["visit"] != VISITS[0]]
    for low, high in BANDS:
        band = held_out[held_out["low"] == low]
        means = np.mean(band["calibrated"]), np.mean(band["ideal"])
        print(f"  {low}-{high} cycles per pupil: {means[0]:.2f} {means[1]:.2f}")


if __name__ == "__main__":
    main()
