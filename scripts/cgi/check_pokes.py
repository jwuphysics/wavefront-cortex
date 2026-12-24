"""Test the retrieved wavefronts against known pokes of the deformable mirrors.

Most visits include a state with a grid of poked actuators. The spacing of the grid in the
retrieved map tests its scale, which the calibration took from the optical prescription. Strong
pokes of DM2 also leave marks on the raw pupil image, because DM2 is not at a pupil. Their
spacing needs no model at all. To compare both, the map is projected onto the detector with the
distortion of the pupil lens.

The pupil image has shrunk since the ground tests. The script compares this change with the one
that follows from the calibrated distance of the pupil lens.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import binary_erosion, gaussian_filter, maximum_filter
from scipy.optimize import least_squares

from wavefront_cortex.cgi import CgiCalibration, read_state
from wavefront_cortex.cgi.aberration import PupilMap
from wavefront_cortex.cgi.aperture import grid_radii
from wavefront_cortex.cgi.instrument import ray_matrix
from wavefront_cortex.cgi.maps import remove_pointing

VISITS = Path(__file__).with_name("visits.ecsv")

# Actuator spacing on EXCAM from ground tests (roman_preflight_proper), rows then columns.
GROUND_PITCH_PX = {"DM1": (6.3394, 6.4362), "DM2": (6.3350, 6.4309)}
STATE_OF_MIRROR = {"DM1": 0, "DM2": 2}

# Changes to the prescription that JPL's phase retrieval needed in the same ground tests (Marx
# and Shi 2024).
GROUND_CHANGES = {"detector_shift_m": -1e-3, "air_gap_change_m": 0.02e-3}

# Height of the surface around one poked actuator, measured on the ground. It is close to the
# product of this profile along rows and columns. The spacing is 2/13 of an actuator.
_PROFILE = np.array(
    [0.9946, 0.961, 0.855, 0.688, 0.4981, 0.326, 0.1968, 0.1062, 0.0421, 0.0019]
    + [-0.0171, -0.0219, -0.0194, -0.0145, -0.0097, -0.0055, -0.0014, 0.0, 0.0]
)
_PROFILE_STEP = 2 / 13


def influence(rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Relative height at a distance from a poked actuator, in actuator spacings."""
    distance = np.arange(len(_PROFILE)) * _PROFILE_STEP
    height = [np.interp(np.abs(x), distance, _PROFILE) for x in (rows, columns)]
    return height[0] * height[1] / _PROFILE[0] ** 2


def find_spots(image: np.ndarray, region: np.ndarray, blur: float, separation: int):
    """Locate the pokes to a fraction of a pixel, whichever sign they have."""
    weight = gaussian_filter(region.astype(float), blur)
    smooth = gaussian_filter(np.where(region, image, 0), blur) / np.maximum(weight, 0.3)
    smooth = np.where(weight > 0.6, smooth, 0)
    high, low = np.percentile(smooth[region], (99.8, 0.2))
    smooth *= 1 if high > -low else -1
    peaks = smooth == maximum_filter(smooth, separation)
    peaks &= smooth > 0.45 * max(high, -low)
    rows, columns = np.indices(image.shape)
    spots = []
    for row, column in np.argwhere(peaks).astype(float):
        start = np.array([row, column])
        for _ in range(12):
            near = np.exp(-((rows - row) ** 2 + (columns - column) ** 2) / (2 * 2.6**2))
            near = near * np.clip(smooth, 0, None) * region
            # The Gaussian window halves the shift of the centroid, so double it.
            row += 2 * (np.average(rows, weights=near) - row)
            column += 2 * (np.average(columns, weights=near) - column)
        if np.hypot(row - start[0], column - start[1]) < 3:
            spots.append((row, column))
    return np.array(spots)


def fit_grid(spots: np.ndarray, pitch, stride: int = 4):
    """Fit a straight grid to spot positions.

    Returns
    -------
    spacing, error : ndarray
        Actuator spacing along rows and columns, and its uncertainty.
    n_used : int
    """
    spots = spots - spots.mean(axis=0)
    step = stride * np.asarray(pitch)
    phase = np.angle(np.exp(2j * np.pi * spots / step).sum(axis=0)) / (2 * np.pi) * step
    index = np.round((spots - phase) / step)
    used = np.ones(len(spots), dtype=bool)
    for _ in range(6):
        design = np.column_stack([np.ones(len(spots)), index])
        solution = np.linalg.lstsq(design[used], spots[used], rcond=None)[0]
        distance = np.hypot(*(spots - design @ solution).T)
        used = distance < max(3 * np.median(distance), 0.3)
        index = np.round((spots - solution[0]) @ np.linalg.inv(solution[1:]))
    design = np.column_stack([np.ones(len(spots)), index])[used]
    solution = np.linalg.lstsq(design, spots[used], rcond=None)[0]
    scatter = (spots[used] - design @ solution).std(axis=0)
    covariance = np.linalg.inv(design.T @ design)
    spacing = np.hypot(*solution[1:].T) / stride
    error = scatter * np.sqrt(np.diag(covariance)[1:]) / stride
    return spacing, error, int(used.sum())


def detector_positions(radii: np.ndarray, radius_px: float) -> np.ndarray:
    """Rows and columns where the pupil lens puts every sample of a map, in EXCAM pixels."""
    calibration = CgiCalibration()
    pupil_map = PupilMap(calibration.pupil_lens_aberration, calibration.pupil_lens_offset)
    positions = np.array(pupil_map.position(*np.meshgrid(radii, radii, indexing="ij")))
    return positions * radius_px / pupil_map.rim()[2]


def fit_actuators(change_nm, region, positions, pitch, spots, stride: int = 4) -> dict:
    """Fit the measured influence function at every point of a poke grid.

    Parameters
    ----------
    change_nm : ndarray
        Wavefront with pokes minus wavefront without.
    region : ndarray of bool
    positions : ndarray
        Rows and columns of the samples on the detector.
    pitch : tuple of float
        First guess of the actuator spacing in pixels.
    spots : ndarray
        Rough positions of the pokes on the detector.

    Returns
    -------
    dict
        Spacing, rotation, their errors, heights, and residual.
    """
    rows, columns, data = *(x[region] for x in positions), change_nm[region]
    scale_px = np.mean(np.diff(positions[0], axis=0)[region[1:]])
    step = stride * np.asarray(pitch)
    offset = np.angle(np.exp(2j * np.pi * spots / step).sum(axis=0)) / (2 * np.pi) * step
    limits = [np.round((edge - offset) / step) for edge in (spots.min(0), spots.max(0))]
    index = np.array(
        [
            (i, j)
            for i in np.arange(limits[0][0], limits[1][0] + 1)
            for j in np.arange(limits[0][1], limits[1][1] + 1)
        ]
    )

    def grid_points(p):
        along_rows = (
            stride * p[2] * np.stack([np.cos(p[4]) * index[:, 0], -np.sin(p[4]) * index[:, 0]])
        )
        along_columns = (
            stride * p[3] * np.stack([np.sin(p[5]) * index[:, 1], np.cos(p[5]) * index[:, 1]])
        )
        return np.array(p[:2])[:, None] + along_rows + along_columns

    start = np.array([*offset, *pitch, 0.0, 0.0])
    # Leave out pokes that the edge of the aperture cuts off.
    reach_px = 4.5
    covered = [
        np.sum(np.hypot(rows - y, columns - x) < reach_px) * scale_px**2
        > 0.8 * np.pi * reach_px**2
        for y, x in grid_points(start).T
    ]
    index = index[covered]
    radius = np.hypot(rows, columns).max()
    smooth = (
        np.stack(
            [np.ones_like(rows), rows, columns, rows**2, columns**2, rows * columns], axis=1
        )
        / radius
    )

    def solve(p):
        design = np.zeros((len(rows), len(index)))
        for column, (y, x) in enumerate(grid_points(p).T):
            near = np.hypot(rows - y, columns - x) < 2.7 * max(p[2], p[3])
            design[near, column] = influence(
                (rows[near] - y) / p[2], (columns[near] - x) / p[3]
            )
        design = np.hstack([design, smooth])
        heights = np.linalg.lstsq(design, data, rcond=None)[0]
        return heights[: len(index)], data - design @ heights

    fit = least_squares(
        lambda p: solve(p)[1],
        start,
        x_scale=[0.1, 0.1, 0.01, 0.01, 1e-3, 1e-3],
        diff_step=1e-4,
        max_nfev=12,
    )
    heights, residual = solve(fit.x)
    covariance = np.linalg.inv(fit.jac.T @ fit.jac) * residual.var()
    error = np.sqrt(np.diag(covariance))
    return {
        "spacing": fit.x[2:4],
        "spacing_error": error[2:4],
        "rotation_deg": np.degrees(fit.x[4:]),
        "heights_nm": heights,
        "residual_nm": residual.std(),
        "signal_nm": data.std(),
    }


def scale_from_distances() -> float:
    """Size of the pupil image in flight relative to the ground, from the distances alone."""
    flight = {"detector_shift_m": CgiCalibration().pupil_lens_shift_mm / 1000}
    return ray_matrix("PUPIL", **flight)[0, 0] / ray_matrix("PUPIL", **GROUND_CHANGES)[0, 0]


def main() -> None:
    """Fit the poke grids of every visit and compare their spacing."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--fields", type=Path, default=Path("data/fields"))
    parser.add_argument("--output", type=Path, default=Path("pokes.ecsv"))
    args = parser.parse_args()

    ruler, ratios, rows = [], [], []
    for visit in Table.read(VISITS):
        path = args.directory / f"cgi_{visit['visit']}.fits"
        flat = int(visit["flat_state"])
        with fits.open(args.fields / f"cgi_{visit['visit']}_{flat}.fits") as hdus:
            reference = hdus["WAVEFRONT"].data
            region = hdus["INTERIOR"].data.astype(bool)
            radius_px = hdus[0].header["RADIUS"]
        radii = grid_radii(len(reference))
        for mirror, state in STATE_OF_MIRROR.items():
            if state == flat or state >= visit["n_states"]:
                continue
            with fits.open(args.fields / f"cgi_{visit['visit']}_{state}.fits") as hdus:
                change = hdus["WAVEFRONT"].data - reference
            change = remove_pointing(change, radii, region)
            spots = find_spots(np.where(region, change, 0), region, 2.5, 9)
            positions = detector_positions(radii, radius_px)
            nearest = tuple(np.round(spots).astype(int).T)
            fit = fit_actuators(
                change, region, positions, GROUND_PITCH_PX[mirror], positions[:, *nearest].T
            )
            ratio = fit["spacing"] / GROUND_PITCH_PX[mirror]
            ratios.append(ratio)
            rows.append((visit["visit"], mirror, "wavefront", *ratio))
            print(
                "{} {}: {} pokes of {:.0f} nm, spacing {:.4f} x {:.4f} px (+-{:.4f}, {:.4f}), "
                "ratio to ground {:.4f} {:.4f}, rotation {:+.2f} {:+.2f} deg, "
                "residual {:.1f} of {:.1f} nm".format(
                    visit["visit"],
                    mirror,
                    len(fit["heights_nm"]),
                    np.median(fit["heights_nm"]),
                    *fit["spacing"],
                    *fit["spacing_error"],
                    *ratio,
                    *fit["rotation_deg"],
                    fit["residual_nm"],
                    fit["signal_nm"],
                )
            )
        if visit["n_states"] > STATE_OF_MIRROR["DM2"]:
            poked, unpoked = (read_state(path, s)[0] for s in (STATE_OF_MIRROR["DM2"], flat))
            inside = unpoked.data > 0.6 * np.median(unpoked.data[unpoked.lit])
            spots = find_spots(
                poked.data - unpoked.data, binary_erosion(inside, iterations=4), 1.6, 13
            )
            spacing, error, n_used = fit_grid(spots, GROUND_PITCH_PX["DM2"])
            ruler.append(spacing)
            ratio = spacing / GROUND_PITCH_PX["DM2"]
            rows.append((visit["visit"], "DM2", "pupil image", *ratio))
            print(
                f"{visit['visit']} DM2 in the raw pupil image: {n_used} spots, spacing "
                f"{spacing[0]:.4f} x {spacing[1]:.4f} px (+-{error[0]:.4f}, {error[1]:.4f})"
            )
    if ruler:
        raw = np.mean(ruler, axis=0) / GROUND_PITCH_PX["DM2"]
        print(f"raw pupil images:     {raw[0]:.4f} {raw[1]:.4f} of the ground spacing")
    names = ("visit", "mirror", "source", "ratio_rows", "ratio_columns")
    table = Table(rows=rows, names=names)
    table.meta["from_distances"] = round(float(scale_from_distances()), 4)
    table.write(args.output, overwrite=True)
    print(f"from the distances:   {table.meta['from_distances']:.4f} of the ground spacing")
    mean, scatter = np.mean(ratios, axis=0), np.std(ratios, axis=0)
    print(
        f"retrieved wavefronts: {mean[0]:.4f} {mean[1]:.4f} of the ground spacing, "
        f"scatter {scatter[0]:.4f} {scatter[1]:.4f}"
    )


if __name__ == "__main__":
    main()
