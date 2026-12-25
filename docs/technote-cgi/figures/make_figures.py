"""Make the figures of the CGI note.

Run this from the directory with the output of the scripts in ``scripts/cgi``: the visits in
``data``, the retrieved fields in ``data/fields``, and the tables from ``compare_visits.py``,
``check_simulations.py``, and ``measure_contrast.py``.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import NullFormatter

from wavefront_cortex.cgi import CgiNetwork, LensMaps, read_field, read_state
from wavefront_cortex.cgi.instrument import DEFOCUS_LENSES
from wavefront_cortex.cgi.linear import fit_flux
from wavefront_cortex.cgi.maps import band_limit, remove_pointing

VISIT, STATE = "0116101005001001001", 1
FITTED_EXPOSURES = (0, 1)

STAR = LinearSegmentedColormap.from_list(
    "star", ["#0A1020", "#1E3563", "#5A86C4", "#BCD3EE", "#FFFFFF"]
)
SIGNED = LinearSegmentedColormap.from_list(
    "signed", ["#23307E", "#6F82C9", "#F4F4F6", "#D77A95", "#8E1F48"]
)
AMPLITUDE = LinearSegmentedColormap.from_list("amplitude", ["#6B3A12", "#D98A3D", "#FBEBD8"])
BLUE, ORANGE, GREEN, INK, GRAY = "#2F5FA8", "#D9701A", "#1B8A6B", "#1B2A41", "#8A93A3"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Latin Modern Sans", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
    }
)


def draw_retrieval(directory: Path, fields: Path) -> None:
    """Draw the images, their residuals, and the retrieved field of one held-out visit."""
    field, aperture, header = read_field(fields / f"cgi_{VISIT}_{STATE}.fits")
    images = read_state(directory / f"cgi_{VISIT}.fits", STATE, FITTED_EXPOSURES)
    network = CgiNetwork(aperture, images)

    figure = plt.figure(figsize=(7.1, 4.3), layout="constrained")
    top, bottom = figure.subfigures(2, 1, height_ratios=(1.62, 1))
    axes = top.subplots(2, 5, gridspec_kw={"wspace": 0.02, "hspace": 0.02})
    for column, image, index in zip(axes.T, images, range(5), strict=True):
        _, residual = fit_flux(image, network.predict(image.lens, field))
        level = np.percentile(image.data, 99.7)
        column[0].imshow(
            np.sqrt(image.data.clip(0) / level), cmap=STAR, vmin=0, vmax=1, origin="lower"
        )
        shown = column[1].imshow(residual, cmap=SIGNED, vmin=-5, vmax=5, origin="lower")
        name = image.lens.capitalize().replace("Defocus", "Defocus ")
        column[0].set_title(f"{name}\n$\\chi^2$ = {header[f'CHI2_{index}']:.2f}")
        for axis in column:
            axis.set(xticks=[], yticks=[])
            axis.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("Image")
    axes[1, 0].set_ylabel("Residual")
    # The bar belongs to the lower row, but it takes room from both, so that they stay aligned.
    bar = top.colorbar(
        shown,
        ax=axes,
        label=r"Residual ($\sigma$)",
        ticks=(-5, 0, 5),
        shrink=0.45,
        anchor=(0, 0),
        aspect=12,
    )
    bar.outline.set_visible(False)

    is_open = aperture.is_open
    wavefront = remove_pointing(field.wavefront_nm, aperture.radii, aperture.interior)
    correctable = band_limit(np.where(is_open, wavefront, 0), 23)
    panels = (
        ("(a) Wavefront", wavefront, SIGNED, (-40, 40), "nm"),
        ("(b) Amplitude", 100 * field.amplitude, AMPLITUDE, (-25, 25), "%"),
        ("(c) Wavefront below 23 cycles", correctable, SIGNED, (-25, 25), "nm"),
    )
    for axis, (title, values, colormap, limits, unit) in zip(
        bottom.subplots(1, 3), panels, strict=True
    ):
        shown = axis.imshow(
            np.where(is_open, values, np.nan),
            cmap=colormap,
            vmin=limits[0],
            vmax=limits[1],
            origin="lower",
        )
        axis.set(title=title, xticks=[], yticks=[])
        axis.set_facecolor("#E4EAF3")
        axis.spines[:].set_visible(False)
        bar = bottom.colorbar(shown, ax=axis, ticks=(limits[0], sum(limits) / 2, limits[1]))
        bar.outline.set_visible(False)
        bar.set_label(unit)
    figure.savefig("retrieval.pdf", dpi=220)


def map_lenses(axis: np.ndarray) -> np.ndarray:
    """Return the map of each lens relative to their mean, without tilt across the beam.

    What all lenses share cannot be told from an error of the telescope.
    """
    rows, columns = np.meshgrid(axis, axis, indexing="ij")
    inside = np.hypot(rows, columns) < 1
    paths = np.array([LensMaps.measured().path_nm(x, rows, columns) for x in DEFOCUS_LENSES])
    paths -= paths.mean(axis=0)
    plane = np.stack([np.ones_like(rows), rows, columns], axis=-1)
    for path in paths:
        path -= plane @ np.linalg.lstsq(plane[inside], path[inside], rcond=None)[0]
    return np.where(inside, paths, np.nan)


def draw_lens_maps() -> None:
    """Draw how the aberration of each defocus lens differs from their mean."""
    maps = map_lenses(np.linspace(-1, 1, 301))
    figure, axes = plt.subplots(1, 4, figsize=(3.4, 1.02), layout="constrained")
    for axis, lens, values in zip(axes, DEFOCUS_LENSES, maps, strict=True):
        shown = axis.imshow(values, cmap=SIGNED, vmin=-10, vmax=10, origin="lower")
        axis.set_title(lens.capitalize().replace("Defocus", "Defocus "), fontsize=7)
        axis.set(xticks=[], yticks=[])
        axis.spines[:].set_visible(False)
    bar = figure.colorbar(shown, ax=axes, ticks=(-10, 0, 10), shrink=0.75, aspect=8, pad=0.02)
    bar.outline.set_visible(False)
    bar.set_label("nm", fontsize=7)
    figure.savefig("lenses.pdf", dpi=220)


def draw_accuracy(scales: Table, simulations: dict[str, Table], contrast: Table) -> None:
    """Draw the errors by spatial scale, and the contrast by separation."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(7.1, 2.7), layout="constrained", gridspec_kw={"width_ratios": (1, 1.25)}
    )
    scales = scales[scales["high"] <= 80]
    middle = np.sqrt(np.maximum(scales["low"], 1.5) * scales["high"])
    for values, label, color in (
        (scales["wavefront"], "wavefront", INK),
        (simulations["measured_maps"]["error"], "simulated error, real lenses", GREEN),
        (simulations["ideal"]["error"], "simulated error, ideal lenses", BLUE),
        (scales["repeat"], "difference between visits", ORANGE),
    ):
        left.plot(middle, values, "-o", color=color, markersize=4, linewidth=1.4, label=label)
    left.legend(loc="lower right", fontsize=7, frameon=False, handlelength=1.5, borderpad=0)
    left.set(
        xscale="log",
        yscale="log",
        ylim=(0.008, 30),
        xlabel="Spatial frequency (cycles per pupil)",
        ylabel="RMS in each band (nm)",
    )
    left.set_xticks((3, 10, 30, 80), labels=("3", "10", "30", "80"))
    left.set_yticks((0.1, 1, 10), labels=("0.1", "1", "10"))
    left.xaxis.set_minor_formatter(NullFormatter())

    x = contrast["separation"]
    right.axvspan(3, 9, color="#EEF2F8", linewidth=0)
    right.axvline(23, color=GRAY, linewidth=0.8, linestyle=":")
    for name, label, color, where in (
        ("star", "star without a coronagraph", GRAY, (4.3, 3e-3)),
        ("speckles", "speckles before correction", BLUE, (10.5, 1.6e-6)),
        ("repeat", "difference between visits", ORANGE, (10.5, 6e-8)),
        ("dark_hole", "dark hole on $\\beta$ Car", INK, (3.2, 1.7e-7)),
    ):
        right.plot(x, contrast[name], color=color, linewidth=1.6)
        right.text(*where, label, color="#333333", fontsize=7, va="center")
    right.text(6, 2e-9, "dark-hole region", color="#5B6B85", fontsize=7, ha="center")
    right.text(
        22.7,
        0.25,
        "limit of mirror\ncontrol",
        color="#5B6B85",
        fontsize=7,
        ha="right",
        va="top",
    )
    right.set(
        yscale="log",
        xlim=(0, 26),
        ylim=(1e-9, 1),
        xlabel=r"Angular separation ($\lambda/D$)",
        ylabel="Contrast",
    )
    arcsec = right.secondary_xaxis(
        "top", functions=(lambda s: 0.0501 * s, lambda s: s / 0.0501)
    )
    arcsec.set_xlabel("arcsec", fontsize=7, labelpad=2)
    # A fixed height keeps the titles level, although only one panel has an axis on top.
    left.set_title("(a) Wavefront", y=1.0, pad=28)
    right.set_title("(b) Contrast", y=1.0, pad=28)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#E6E9EF", linewidth=0.6)
        axis.set_axisbelow(True)
    figure.savefig("accuracy.pdf")


def main() -> None:
    """Draw every figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--fields", type=Path, default=Path("data/fields"))
    args = parser.parse_args()
    draw_retrieval(args.directory, args.fields)
    draw_lens_maps()
    simulations = {x: Table.read(f"simulation_{x}.ecsv") for x in ("ideal", "measured_maps")}
    draw_accuracy(Table.read("scales.ecsv"), simulations, Table.read("contrast.ecsv"))


if __name__ == "__main__":
    main()
