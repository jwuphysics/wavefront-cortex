"""Search for companions of 11 UMi and beta Carinae, and measure how faint they could be.

The hybrid Lyot coronagraph observed both stars on 2026-12-04, each at two roll angles 29
degrees apart. When the telescope rolls, a companion turns with the sky, but the speckles stay
in place. They are also nearly the same on both stars. The script therefore subtracts the other
roll and the other star from each image (angular and reference-star differential imaging). A
matched filter then searches both rolls for a point source at the same place on the sky.

To find the limits, the script adds simulated companions to the images before the subtraction.
The contrast limit is the contrast at which 90% of them reach a signal-to-noise ratio of 5.

The limits are specific to these observations. They depend on the dark hole, the two rolls, and
the reference star. For other data, use the team's pipeline, corgidrp.
"""

import argparse
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.table import Table
from matplotlib import font_manager
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
from matplotlib.patches import Annulus
from measure_contrast import (
    ND225_TRANSMISSION,
    PIXELS_PER_LAMBDA_D,
    RATIO_1F_TO_1B,
    centered_peak,
    find_center,
)
from scipy.ndimage import gaussian_filter, map_coordinates, shift

from wavefront_cortex.cgi.archive import read_header, search_frames
from wavefront_cortex.cgi.data import read_cutouts

VISITS = {
    "11 UMi": ("0111901001001001001", "0112001001001001001"),
    "beta Car": ("0111801001001001001", "0112101001001001001"),
}

ARCSEC_PER_LAMBDA_D = 0.0502
NORTH_OFFSET_DEG = 0.3
"""Angle between north from the roll in the header and from Gaia stars (Program 1128)."""

FLUX_RATIO = 0.051
"""Brightness of 11 UMi relative to beta Carinae in filter 1F, from their satellite spots and
unocculted images. It is uncertain by about 8%."""

SIZE = 140
INNER, OUTER = 2.8, 9.7
"""Edges of the dark hole in lambda/D."""

# The speckles are fitted in rings, because their brightness changes differently in each.
RING_EDGES = (INNER, 4.5, 6.5, 8.2, OUTER)
SEPARATIONS = np.arange(3, 9.51, 0.25)
ANGLES_DEG = np.arange(0, 360, 3.0)

PSF_HALF = 7
SPOT_SEPARATION_PX = 14.1
THRESHOLD = 5.0
COMPLETENESS = 90

# The figure shows a typical place, where the limit is close to the median at this separation.
FIGURE_STAR, FIGURE_REFERENCE = "11 UMi", "beta Car"
FIGURE_SEPARATION, FIGURE_ANGLE_DEG = 7.0, 260.0
FIGURE_CONTRASTS = {"10⁻⁷": 1e-7, "3 × 10⁻⁸": 3e-8, "10⁻⁸": 1e-8, "3 × 10⁻⁹": 3e-9}
HEADLINE = "10⁻⁸"

# The color map "ice" from cmocean (Thyng et al. 2016).
ICE = (
    "#040613",
    "#212041",
    "#383975",
    "#3f57a3",
    "#427bb7",
    "#589dc3",
    "#7bbfd0",
    "#b1dee2",
    "#eafdfd",
)


@dataclass(frozen=True)
class Roll:
    """Combined image of one star at one roll angle.

    Attributes
    ----------
    image, error : ndarray
        Electrons per second, and the error of the mean.
    roll_deg : float
        Position angle of the detector's rows, which increase toward it.
    star : float
        Peak of the unocculted star in electrons per second.
    """

    image: np.ndarray
    error: np.ndarray
    roll_deg: float
    star: float


@dataclass(frozen=True)
class Geometry:
    """Place of the star on the cutouts, and the image of a point source."""

    center: np.ndarray
    psf: np.ndarray

    @cached_property
    def separation(self) -> np.ndarray:
        """Distance of every pixel from the star in lambda/D."""
        return measure_separation(self.center)

    @cached_property
    def dark_hole(self) -> np.ndarray:
        """Pixels that are searched."""
        return (self.separation >= INNER) & (self.separation < OUTER)

    def draw_companion(self, separation: float, angle_deg: float, roll_deg: float):
        """Draw a point source with a peak of one at a place on the sky."""
        angle = np.radians(angle_deg - roll_deg)
        offset = separation * PIXELS_PER_LAMBDA_D * np.array([np.cos(angle), -np.sin(angle)])
        place = self.center + offset
        row, column = np.rint(place).astype(int)
        image = np.zeros(self.separation.shape)
        area = np.s_[
            row - PSF_HALF : row + PSF_HALF + 1, column - PSF_HALF : column + PSF_HALF + 1
        ]
        image[area] = shift(self.psf, place - (row, column))
        return image


def measure_separation(center: np.ndarray) -> np.ndarray:
    """Return the distance of every pixel from the star in lambda/D."""
    rows, columns = np.indices((SIZE, SIZE))
    return np.hypot(rows - center[0], columns - center[1]) / PIXELS_PER_LAMBDA_D


def fetch(directory: Path) -> Path:
    """Save the same pixels of every visit, and the unocculted image of beta Carinae."""
    path = directory / "companion_search.fits"
    if path.exists():
        return path
    hdus, origin = fits.HDUList([fits.PrimaryHDU()]), None
    for star, visits in VISITS.items():
        for number, visit in enumerate(visits):
            frames = search_frames(visit_id=visit)
            frames = frames[(frames["lens"] == "IMAGING") & (frames["lyot_stop"] == "NFOV")]
            masked = (frames["focal_mask"] == "HLC12_C2R5") & (frames["filter"] == "1F")
            deep = frames[masked & (frames["exposure_s"] > 100)]
            # Satellite spots were switched on for the short exposures. They mark the center.
            spots = frames[masked & (frames["exposure_s"] < 30)]
            for name, selected in (("SPOTS", spots), ("DARK", deep)):
                cube, origin = read_cutouts(selected, SIZE, compact=True, origin=origin)
                hdu = fits.ImageHDU(cube, name=f"{name}_{star}_{number}")
                hdu.header["EXPTIME"] = selected["exposure_s"][0]
                hdu.header["ROLL"] = read_header(selected["name"][0])["PA_APER"]
                hdus.append(hdu)
            bare = frames[(frames["focal_mask"] == "ND225") & (frames["filter"] == "1B")]
            if star == "beta Car" and number == 0:
                cube, _ = read_cutouts(bare, SIZE, compact=True)
                hdus.append(fits.ImageHDU(cube, name="STAR"))
                hdus[-1].header["EXPTIME"] = bare["exposure_s"][0]
    directory.mkdir(parents=True, exist_ok=True)
    hdus.writeto(path)
    return path


def combine_frames(cube: np.ndarray, exposure_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Average frames without their cosmic rays, and return the error of the mean."""
    mean, kept = np.median(cube, axis=0), cube
    for _ in range(3):
        spread = 1.4826 * np.nanmedian(np.abs(kept - mean), axis=0)
        spread = np.maximum(spread, np.median(spread))
        kept = np.where(np.abs(cube - mean) < 4 * spread, cube, np.nan)
        mean = np.nanmean(kept, axis=0)
    error = np.nanstd(kept, axis=0) / np.sqrt(np.isfinite(kept).sum(axis=0))
    return mean / exposure_s, error / exposure_s


def subtract_background(image: np.ndarray, separation: np.ndarray) -> np.ndarray:
    """Remove the level outside the field stop, which blocks all light from the sky."""
    return image - np.median(image[(separation > 16) & (separation < 28)])


def measure_psf(images: list[np.ndarray], center: np.ndarray) -> np.ndarray:
    """Average the satellite spots, which are copies of the star's image."""
    spots = []
    for image in images:
        for direction in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            place = center + SPOT_SEPARATION_PX * np.array(direction)
            row, column = np.rint(place).astype(int)
            near = image[row - 2 : row + 3, column - 2 : column + 3]
            dy, dx = np.array(np.unravel_index(np.argmax(near), near.shape)) - 2
            row, column = row + dy, column + dx
            core = image[row - 2 : row + 3, column - 2 : column + 3].clip(0)
            rows, columns = np.indices(core.shape) - 2
            offset = [np.average(rows, weights=core), np.average(columns, weights=core)]
            wide = np.s_[
                row - PSF_HALF : row + PSF_HALF + 1,
                column - PSF_HALF : column + PSF_HALF + 1,
            ]
            spot = shift(image[wide], -np.array(offset), mode="nearest")
            spots.append(spot / spot[PSF_HALF, PSF_HALF])
    psf = np.median(spots, axis=0)
    rows, columns = np.indices(psf.shape) - PSF_HALF
    return np.where(np.hypot(rows, columns) < 5.5, psf, 0) / psf.max()


def read_rolls(path: Path) -> tuple[dict[str, list[Roll]], Geometry]:
    """Combine the frames of each visit, and measure the center and the point-source image."""
    with fits.open(path) as hdus:
        star_s = hdus["STAR"].header["EXPTIME"]
        bare = hdus["STAR"].data.astype(float)
        bare -= np.median(bare[:, :15], axis=(1, 2), keepdims=True)
        flux = np.mean([centered_peak(frame) for frame in bare]) / star_s
        flux *= RATIO_1F_TO_1B / ND225_TRANSMISSION
        centers, spot_images, combined = [], [], {}
        for star, visits in VISITS.items():
            for number in range(len(visits)):
                spots, dark = (hdus[f"{name}_{star}_{number}"] for name in ("SPOTS", "DARK"))
                spot_image = np.median(spots.data, axis=0) / spots.header["EXPTIME"]
                centers.append(find_center(spot_image - np.median(spot_image[:15])))
                image, error = combine_frames(dark.data.astype(float), dark.header["EXPTIME"])
                if star == "beta Car":
                    spot_images.append(spot_image - image)
                combined[star, number] = (image, error, dark.header["ROLL"] + NORTH_OFFSET_DEG)
    center = np.mean(centers, axis=0)
    separation = measure_separation(center)
    spot_images = [subtract_background(image, separation) for image in spot_images]
    rolls = {star: [] for star in VISITS}
    for (star, _), (image, error, roll_deg) in combined.items():
        peak = flux * (FLUX_RATIO if star == "11 UMi" else 1)
        rolls[star].append(Roll(subtract_background(image, separation), error, roll_deg, peak))
    return rolls, Geometry(center, measure_psf(spot_images, center))


def subtract_speckles(
    image: np.ndarray, references: list[np.ndarray], separation: np.ndarray
) -> np.ndarray:
    """Subtract the combination of reference images that matches the speckles best."""
    residual = np.full(image.shape, np.nan)
    for low, high in zip(RING_EDGES[:-1], RING_EDGES[1:], strict=True):
        fitted = (separation > low - 0.4) & (separation < min(high + 0.4, 9.9))
        ring = (separation >= low) & (separation < high)
        columns = [*references, np.ones(image.shape)]
        design = np.stack([column[fitted] for column in columns], axis=1)
        weights = np.linalg.lstsq(design, image[fitted], rcond=None)[0]
        model = sum(w * column[ring] for w, column in zip(weights, columns, strict=True))
        residual[ring] = image[ring] - model
    return residual


class Search:
    """Matched filter for point sources around one star, on both of its rolls.

    Parameters
    ----------
    rolls : list of Roll
        The star at each roll angle.
    others : list of Roll
        The reference star.
    geometry : Geometry
    """

    def __init__(self, rolls: list[Roll], others: list[Roll], geometry: Geometry):
        self.rolls, self.others, self.geometry = rolls, others, geometry
        hole = geometry.dark_hole
        self.templates = []
        for roll in rolls:
            grid = [
                geometry.draw_companion(separation, angle, roll.roll_deg)[hole]
                for separation in SEPARATIONS
                for angle in ANGLES_DEG
            ]
            templates = np.array(grid).reshape(len(SEPARATIONS), len(ANGLES_DEG), -1)
            self.templates.append(np.where(templates > 0.1, templates, 0))

    def add_companion(self, contrast: float, separation: float, angle_deg: float):
        """Return the images of both rolls with a simulated companion."""
        draw = self.geometry.draw_companion
        return [
            replace(
                roll,
                image=roll.image
                + contrast * roll.star * draw(separation, angle_deg, roll.roll_deg),
            )
            for roll in self.rolls
        ]

    def subtract(self, rolls: list[Roll]) -> list[np.ndarray]:
        """Subtract the other roll and the reference star from the image at each roll."""
        images = []
        for number, roll in enumerate(rolls):
            references = [*rolls[:number], *rolls[number + 1 :], *self.others]
            images.append(
                subtract_speckles(
                    roll.image, [r.image for r in references], self.geometry.separation
                )
            )
        return images

    def filter(self, rolls: list[Roll], rings=slice(None)) -> list[tuple]:
        """Return the numerator and the weight of the matched filter for each roll."""
        hole = self.geometry.dark_hole
        parts = []
        for roll, residual, templates in zip(
            rolls, self.subtract(rolls), self.templates, strict=True
        ):
            speckles = roll.image[hole].clip(0)
            variance = roll.error[hole] ** 2
            for other in (*self.rolls, *self.others):
                if other.roll_deg != roll.roll_deg:
                    scale = np.median(speckles) / np.median(other.image[hole])
                    variance += (0.5 * scale * other.error[hole]) ** 2
            variance += (fit_speckle_noise(residual[hole], variance, speckles) * speckles) ** 2
            selected = templates[rings]
            parts.append(
                (selected @ (residual[hole] / variance), selected**2 @ (1 / variance))
            )
        return parts

    def limit(self, separation: float, angle_deg: float) -> float:
        """Return the contrast at which a companion reaches the detection threshold."""
        ring = [int(np.argmin(np.abs(SEPARATIONS - separation)))]
        near = np.abs((ANGLES_DEG - angle_deg + 180) % 360 - 180) < 4.5
        empty = measure_snr(self.filter(self.rolls, ring))[0, near].max()
        contrast = 1.2e-8
        for _ in range(4):
            added = self.add_companion(contrast, separation, angle_deg)
            snr = measure_snr(self.filter(added, ring))[0, near].max()
            if abs(snr - THRESHOLD) < 0.1:
                break
            # The signal-to-noise ratio is nearly linear in the contrast.
            contrast *= (THRESHOLD - empty) / max(snr - empty, 0.3)
            contrast = np.clip(contrast, 1e-9, 1e-7)
        return contrast


def fit_speckle_noise(
    residual: np.ndarray, variance: np.ndarray, speckles: np.ndarray
) -> float:
    """Find the noise that the speckles leave, as a fraction of their brightness.

    Bright speckles are not subtracted perfectly. Without this term they look like companions.
    """
    fractions = np.linspace(0, 0.3, 61)[:, None]
    total = variance + (fractions * speckles) ** 2
    likelihood = -np.sum(np.minimum(residual**2 / total, 25) + np.log(total), axis=1)
    return float(fractions[np.argmax(likelihood), 0])


def measure_snr(parts: list[tuple], steps: int = 0) -> np.ndarray:
    """Combine both rolls, and compare every place with the others at the same separation.

    Parameters
    ----------
    parts : list of tuple
        From `Search.filter`.
    steps : int
        Turns the second roll by this many steps of the grid. A real companion disappears, so
        the highest peak shows what noise alone can do.
    """
    first, second = parts
    signal = first[0] + np.roll(second[0], steps, axis=1)
    significance = signal / np.sqrt(first[1] + np.roll(second[1], steps, axis=1))
    significance = significance - np.median(significance, axis=1, keepdims=True)
    return significance / (1.4826 * np.median(np.abs(significance), axis=1, keepdims=True))


def turn_north_up(image: np.ndarray, geometry: Geometry, roll_deg: float, arcsec: np.ndarray):
    """Resample an image with north up and east to the left."""
    east, north = np.meshgrid(-arcsec, arcsec)
    radius = np.hypot(east, north) / ARCSEC_PER_LAMBDA_D * PIXELS_PER_LAMBDA_D
    angle = np.arctan2(east, north) - np.radians(roll_deg)
    places = [
        geometry.center[0] + radius * np.cos(angle),
        geometry.center[1] - radius * np.sin(angle),
    ]
    return map_coordinates(image, places, order=1, cval=np.nan)


def smooth_image(image: np.ndarray, dark_hole: np.ndarray) -> np.ndarray:
    """Smooth the dark hole by less than the width of a point source."""
    valid = dark_hole & np.isfinite(image)
    weight = gaussian_filter(valid.astype(float), 0.9)
    smooth = gaussian_filter(np.where(valid, image, 0), 0.9)
    return np.where(weight > 0.02, smooth / weight.clip(0.02), np.nan)


def draw_figure(path: Path, search: Search) -> None:
    """Show simulated companions of decreasing brightness, before and after the subtraction."""
    geometry = search.geometry
    half = 0.505
    arcsec = np.linspace(-half, half, 601)

    def average(images, rolls):
        turned = [
            turn_north_up(
                smooth_image(image, geometry.dark_hole) / roll.star,
                geometry,
                roll.roll_deg,
                arcsec,
            )
            for image, roll in zip(images, rolls, strict=True)
        ]
        return np.mean(turned, axis=0)

    installed = font_manager.get_font_names()
    fonts = [name for name in ("Fira Sans", "Helvetica", "Arial") if name in installed]
    style = {"font.family": [*fonts, "DejaVu Sans"], "font.size": 15, "text.color": "#d8e2e8"}
    # One scale for all images. It is linear near zero and logarithmic for bright speckles.
    scale = AsinhNorm(3e-9, vmin=-4e-9, vmax=1.2e-7)
    colors = LinearSegmentedColormap.from_list("ice", ICE)
    width, height = 12, 6.75
    size = 0.228
    outer = (OUTER - 0.1) * ARCSEC_PER_LAMBDA_D
    ring_width = outer - (INNER + 0.2) * ARCSEC_PER_LAMBDA_D
    with plt.rc_context(style):
        figure = plt.figure(figsize=(width, height), facecolor="black")
        for column, (label, contrast) in enumerate(FIGURE_CONTRASTS.items()):
            rolls = search.add_companion(contrast, FIGURE_SEPARATION, FIGURE_ANGLE_DEG)
            images = ([roll.image for roll in rolls], search.subtract(rolls))
            for row, pair in enumerate(images):
                left, bottom = 0.066 + 0.233 * column, 0.492 - 0.443 * row
                axis = figure.add_axes([left, bottom, size, size * width / height])
                shown = axis.imshow(
                    average(pair, rolls),
                    cmap=colors,
                    norm=scale,
                    origin="lower",
                    extent=(half, -half, -half, half),
                )
                ring = Annulus((0, 0), outer, ring_width, transform=axis.transData)
                shown.set_clip_path(ring)
                axis.axis("off")
            is_headline = label == HEADLINE
            figure.text(
                0.066 + 0.233 * column + size / 2,
                0.93,
                label,
                ha="center",
                fontsize=21 if is_headline else 16,
                fontweight="bold" if is_headline else "normal",
                color="white" if is_headline else "#8fa3ad",
            )
        for text, center in (("Raw", 0.695), ("PSF subtracted", 0.252)):
            figure.text(0.036, center, text, rotation=90, ha="center", va="center")
        figure.text(0.022, 0.932, "Injected\ncompanion", fontsize=12.5, va="center")
        bar = figure.add_axes([0.066 + 0.233 * 3, 0.012, size, 0.05])
        bar.set(xlim=(half, -half), ylim=(0, 1))
        bar.plot([-0.46, 0.04], [0.5, 0.5], color="#d8e2e8", linewidth=1.5)
        bar.text(0.07, 0.5, "0.5″", ha="right", va="center", fontsize=13)
        bar.axis("off")
        figure.savefig(path, dpi=150, facecolor="black")


def main() -> None:
    """Search both stars, and write the contrast limits."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("companion_limits.ecsv"))
    parser.add_argument("--trials", type=int, default=60, help="companions per separation")
    parser.add_argument("--figure", type=Path, help="also draw the figure in the docs")
    args = parser.parse_args()

    rolls, geometry = read_rolls(fetch(args.directory))
    if args.figure:
        search = Search(rolls[FIGURE_STAR], rolls[FIGURE_REFERENCE], geometry)
        draw_figure(args.figure, search)
    generator = np.random.default_rng(0)
    rows = []
    for star, other in (("11 UMi", "beta Car"), ("beta Car", "11 UMi")):
        search = Search(rolls[star], rolls[other], geometry)
        parts = search.filter(rolls[star])
        snr = measure_snr(parts)
        ring, step = np.unravel_index(np.argmax(snr), snr.shape)
        # Steps near zero would keep a companion, and other small steps would align speckles.
        noise = [measure_snr(parts, steps).max() for steps in range(20, 100)]
        print(
            f"{star}: highest peak S/N {snr.max():.1f} at {SEPARATIONS[ring]:.2f} lambda/D, "
            f"position angle {ANGLES_DEG[step]:.0f} degrees. With wrong rolls: median "
            f"{np.median(noise):.1f}, 95% below {np.percentile(noise, 95):.1f}"
        )
        for separation in np.arange(3, 9.51, 0.5):
            limits = [
                search.limit(separation + generator.uniform(-0.12, 0.12), angle)
                for angle in generator.uniform(0, 360, args.trials)
            ]
            half, most = np.percentile(limits, (50, COMPLETENESS))
            rows.append((star, separation, separation * ARCSEC_PER_LAMBDA_D, half, most))
            print(f"  {rows[-1][2]:.2f} arcsec: 50% {half:.1e}, {COMPLETENESS}% {most:.1e}")
    names = ("star", "lambda_d", "arcsec", "contrast_50", f"contrast_{COMPLETENESS}")
    table = Table(rows=rows, names=names)
    for name in names[2:]:
        table[name].info.format = ".3g"
    table.write(args.output, overwrite=True)


if __name__ == "__main__":
    main()
