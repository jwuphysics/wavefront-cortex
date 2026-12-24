"""Test whether the residuals move with the star, stay on the detector, or belong to a lens.

The star falls on a different place in each visit. Errors in the pupil move with the star's
image, and errors of the detector stay in place. Errors of a lens move by an amount that
follows from the optics. The script measures how far the residuals of two visits are displaced,
compared with the star.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy import fft
from scipy.ndimage import gaussian_filter

from wavefront_cortex.cgi import CgiCalibration, CgiNetwork, read_field, read_state
from wavefront_cortex.cgi.instrument import DEFOCUS_LENSES, distance_to_lens, ray_matrix
from wavefront_cortex.cgi.linear import fit_flux

VISITS = Path(__file__).with_name("visits.ecsv")
FITTED_EXPOSURES = (0, 1)
FRAME = slice(330, 750)
"""Part of the detector that holds every defocused image."""

MIN_CORRELATION = 0.12


def lens_ratio(lens: str) -> float:
    """Distance that a feature of the lens moves, compared with the star."""
    shift_m = CgiCalibration().detector_shift_mm / 1000
    a, b = ray_matrix(lens, detector_shift_m=shift_m)[0]
    # The star's image moves by b times the angle. A point on the lens is seen at an angle
    # that changes only the last part of the path.
    return (b - a * distance_to_lens()) / b


def find_residuals(data: Path, field_path: Path, state: int) -> dict:
    """Place the fine structure of each image's residual on the detector."""
    field, aperture, _ = read_field(field_path)
    images = read_state(data, state, FITTED_EXPOSURES)
    network = CgiNetwork(aperture, images[0])
    found = {}
    for lens, image, star in zip(DEFOCUS_LENSES, images[1:], field.star_px, strict=True):
        _, residual = fit_flux(image, network.predict(lens, field))
        weight = np.maximum(gaussian_filter(image.lit.astype(float), 6), 1e-3)
        smooth = gaussian_filter(np.where(image.lit, residual, 0), 6) / weight
        on_detector = np.zeros((1024, 1024))
        rows, columns = (slice(start, start + image.size) for start in image.origin)
        on_detector[rows, columns] = np.where(image.lit, residual - smooth, 0)
        position = np.array(image.origin) + (image.size - 1) / 2 + star
        found[lens] = on_detector[FRAME, FRAME], position
    return found


def measure_shift(first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, float]:
    """Displacement of one map from another, from the peak of their correlation."""
    reach = 60
    product = fft.rfft2(second) * fft.rfft2(first).conj()
    correlation = fft.irfft2(product, first.shape)
    correlation /= np.sqrt(np.sum(first**2) * np.sum(second**2))
    near = np.roll(correlation, (reach, reach), (0, 1))[: 2 * reach + 1, : 2 * reach + 1]
    row, column = np.unravel_index(np.argmax(near), near.shape)
    row, column = (int(np.clip(x, 1, 2 * reach - 1)) for x in (row, column))
    peak = near[row, column]
    offset = []
    for low, high in (
        (near[row - 1, column], near[row + 1, column]),
        (near[row, column - 1], near[row, column + 1]),
    ):
        offset.append(0.5 * (low - high) / (low - 2 * peak + high))
    return np.array([row - reach, column - reach]) + offset, float(peak)


def main() -> None:
    """Compare the displacement of the residuals with that of the star."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--fields", type=Path, default=Path("data/fields"))
    parser.add_argument("--output", type=Path, default=Path("residual_origin.ecsv"))
    args = parser.parse_args()

    found = [
        find_residuals(
            args.directory / f"cgi_{row['visit']}.fits",
            args.fields / f"cgi_{row['visit']}_{row['flat_state']}.fits",
            int(row["flat_state"]),
        )
        for row in Table.read(VISITS)
    ]
    rows = []
    for lens in DEFOCUS_LENSES:
        star, moved, weights = [], [], []
        for one, other in combinations(found, 2):
            shift, correlation = measure_shift(one[lens][0], other[lens][0])
            if correlation > MIN_CORRELATION:
                star.append(other[lens][1] - one[lens][1])
                moved.append(shift)
                weights.append(correlation)
        star, moved, weights = np.array(star), np.array(moved), np.array(weights)[:, None]
        ratio = np.sum(weights * star * moved) / np.sum(weights * star**2)
        scatter = np.std(moved - ratio * star)
        rows.append((lens, len(star), np.mean(weights), ratio, scatter, lens_ratio(lens)))
    names = ("lens", "pairs", "correlation", "ratio", "scatter_px", "ratio_if_lens")
    table = Table(rows=rows, names=names)
    for name in names[2:]:
        table[name].info.format = ".2f"
    table.write(args.output, overwrite=True)
    print("displacement of the residuals, compared with that of the star")
    print("(1 for errors in the pupil, 0 for the detector, the last column for the lens):")
    table.pprint(max_width=-1)


if __name__ == "__main__":
    main()
