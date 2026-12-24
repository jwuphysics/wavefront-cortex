"""Measure contrast against angular separation, from the wavefront and from the dark hole.

Contrast is surface brightness divided by the peak of the unocculted star. The script writes
four profiles:

star
    The star without a coronagraph, from its retrieved pupil field.
speckles
    What an ideal coronagraph would leave of the same field, before the mirrors correct it.
repeat
    Speckles from the error of one measurement, which is half of the difference between two
    visits half an hour apart.
dark_hole
    What the hybrid Lyot coronagraph reached on beta Carinae after the mirrors were corrected.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.ndimage import gaussian_filter

from wavefront_cortex.cgi import contrast_image, radial_contrast, read_field, speckle_field
from wavefront_cortex.cgi.archive import search_frames
from wavefront_cortex.cgi.data import read_cutouts, shift_image

FIELD = "cgi_0116101005001001001_1.fits"
REPEATED_FIELDS = ("cgi_0116101004001001001_1.fits", "cgi_0111102002001001001_0.fits")
DARK_HOLE_VISIT = "0111801001001001001"

PIXELS_PER_LAMBDA_D = 2.276
"""EXCAM pixels per wavelength over diameter in band 1, from the optical prescription."""

# The unocculted star was observed in the narrow filter 1B through a neutral-density filter,
# and the dark hole in the broad filter 1F without it. The transmission is from
# check_in_focus.py. The ratio of photon rates is for an 8900 K star and the filter curves in
# corgidrp.
ND225_TRANSMISSION = 5.58e-3
RATIO_1F_TO_1B = 3.195

STEP = 0.5
EDGES = np.arange(0, 26.01, STEP)


def fetch_dark_hole(directory: Path) -> Path:
    """Save cutouts of the dark hole, its calibration spots, and the unocculted star."""
    path = directory / f"dark_hole_{DARK_HOLE_VISIT}.fits"
    if path.exists():
        return path
    frames = search_frames(visit_id=DARK_HOLE_VISIT)
    frames = frames[(frames["lens"] == "IMAGING") & (frames["lyot_stop"] == "NFOV")]
    dark = frames[(frames["focal_mask"] == "HLC12_C2R5") & (frames["filter"] == "1F")]
    star = frames[(frames["focal_mask"] == "ND225") & (frames["filter"] == "1B")]
    hdus = fits.HDUList([fits.PrimaryHDU()])
    for name, selected in (
        ("STAR", star),
        # Satellite spots were switched on for the short exposures. They mark the center.
        ("SPOTS", dark[dark["exposure_s"] < 10]),
        ("DARK", dark[dark["exposure_s"] > 100]),
    ):
        cube, _ = read_cutouts(selected, 120, compact=True)
        hdu = fits.ImageHDU(cube, name=name)
        hdu.header["EXPTIME"] = selected["exposure_s"][0]
        hdus.append(hdu)
    hdus.writeto(path)
    return path


def centered_peak(image: np.ndarray, half: int = 30) -> float:
    """Brightness of the central pixel if the star were centered on it.

    The image is sampled finely enough to be shifted by a fraction of a pixel without loss.
    """
    row, column = np.unravel_index(np.argmax(image), image.shape)
    cutout = image[row - half : row + half + 1, column - half : column + half + 1]
    offsets = np.arange(-0.6, 0.61, 0.1)
    return max(
        shift_image(cutout[:-1, :-1], np.array([dy, dx]))[half, half]
        for dy in offsets
        for dx in offsets
    )


def find_center(image: np.ndarray, separation_px: float = 14.1) -> np.ndarray:
    """Locate the star behind the mask from four satellite spots around it."""
    rows, columns = np.indices(image.shape)
    smooth = gaussian_filter(image, 1.5).clip(0)
    center = np.array(
        np.unravel_index(np.argmax(gaussian_filter(image, 8)), image.shape), float
    )
    for _ in range(20):
        spots = []
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            row, column = center + separation_px * np.array([dy, dx])
            near = np.exp(-((rows - row) ** 2 + (columns - column) ** 2) / (2 * 2.5**2))
            weights = near * smooth
            spots.append(
                (np.average(rows, weights=weights), np.average(columns, weights=weights))
            )
        center += 2 * (np.mean(spots, axis=0) - center)
    return center


def measure_dark_hole(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the contrast image of the dark hole and the separation of every pixel."""
    with fits.open(path) as hdus:
        star = hdus["STAR"].data.astype(float)
        star_s = hdus["STAR"].header["EXPTIME"]
        spots = np.median(hdus["SPOTS"].data, axis=0).astype(float)
        cube = hdus["DARK"].data.astype(float)
        dark_s = hdus["DARK"].header["EXPTIME"]
    star -= np.median(star[:, :15], axis=(1, 2), keepdims=True)
    peak = np.mean([centered_peak(frame) for frame in star]) / star_s
    peak *= RATIO_1F_TO_1B / ND225_TRANSMISSION

    median = np.median(cube, axis=0)
    spread = 1.4826 * np.median(np.abs(cube - median), axis=0)
    # Cosmic rays are common in two-minute exposures.
    cube = np.where(np.abs(cube - median) < 5 * spread, cube, np.nan)
    dark = np.nanmean(cube, axis=0)
    center = find_center(spots - np.median(spots[:15]))
    rows, columns = np.indices(dark.shape)
    separation = np.hypot(rows - center[0], columns - center[1]) / PIXELS_PER_LAMBDA_D
    # The field stop blocks all light beyond about 10 lambda/D.
    dark -= np.median(dark[separation > 16])
    return dark / dark_s / peak, separation


def main() -> None:
    """Write the four contrast profiles and print their averages."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--fields", type=Path, default=Path("data/fields"))
    parser.add_argument("--output", type=Path, default=Path("contrast.ecsv"))
    args = parser.parse_args()

    field, aperture, _ = read_field(args.fields / FIELD)
    pupil = field.complex_field(aperture)
    pairs = [read_field(args.fields / name) for name in REPEATED_FIELDS]
    first, second = (f.complex_field(a) for f, a, _ in pairs)
    # Both measurements have errors, so each accounts for half of the difference.
    difference = speckle_field(first, pairs[0][1], reference=second) / np.sqrt(2)

    profiles = {
        "separation": EDGES[:-1] + STEP / 2,
        "star": radial_contrast(*contrast_image(pupil * aperture.is_open, aperture), EDGES),
        "speckles": radial_contrast(
            *contrast_image(speckle_field(pupil, aperture), aperture), EDGES
        ),
        "repeat": radial_contrast(*contrast_image(difference, aperture), EDGES),
    }
    image, separation = measure_dark_hole(fetch_dark_hole(args.directory))
    ring = np.digitize(separation, EDGES) - 1
    profiles["dark_hole"] = np.array(
        [
            image[ring == index].mean() if 3 <= EDGES[index] < 9.5 else np.nan
            for index in range(len(EDGES) - 1)
        ]
    )
    table = Table(profiles)
    for name in table.colnames[1:]:
        table[name].info.format = ".2e"
    table.write(args.output, overwrite=True)

    print("mean contrast        3-9 lambda/D   9-23 lambda/D")
    zones = [
        (table["separation"] > a) & (table["separation"] < b) for a, b in ((3, 9), (9, 23))
    ]
    for name in table.colnames[1:]:
        # Weight each ring by its area.
        means = [
            np.average(table[name][zone], weights=table["separation"][zone]) for zone in zones
        ]
        print(f"  {name:18s} {means[0]:.1e}        {means[1]:.1e}")


if __name__ == "__main__":
    main()
