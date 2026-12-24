"""Make every image panel and data figure in the note.

Requires the wavefront-cortex package (https://github.com/jwuphysics/wavefront-cortex).
Run from this directory. The images are downloaded if ``--data`` does not contain them.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from wavefront_cortex.nircam import (
    Calibration,
    WeakLensNetwork,
    fetch_strip,
    read_pair,
    retrieve,
)
from wavefront_cortex.nircam.maps import remove_alignment, segment_interiors
from wavefront_cortex.nircam.solver import PairFit

EXPOSURES = ("jw12641055001_03105_00001", "jw12641055001_03104_00001")
ITERATIONS = (0, 1, 2, 3, 6)

# SIAF PRDOPSSOC-075, aperture NRCA1_FP6: axis tilts (deg) and pixel scales (arcsec).
PUBLISHED_TILTS_DEG = (0.1724927, 0.2317936)
PUBLISHED_SCALES = (0.03099397, 0.0311453)
NOMINAL_SCALE = 0.031

STAR = LinearSegmentedColormap.from_list(
    "star", ["#0A1020", "#1E3563", "#5A86C4", "#BCD3EE", "#FFFFFF"]
)
SIGNED = LinearSegmentedColormap.from_list(
    "signed", ["#23307E", "#6F82C9", "#F4F4F6", "#D77A95", "#8E1F48"]
)
AMPLITUDE = LinearSegmentedColormap.from_list("amplitude", ["#6B3A12", "#D98A3D", "#FBEBD8"])
INK = LinearSegmentedColormap.from_list("ink", ["#1B2A41", "#FFFFFF"])
ORANGE = "#D9701A"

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


def save_panel(name, image, colormap, low, high, alpha=None):
    """Save an image with no axes, for use inside the TikZ figure."""
    rgba = colormap(np.clip((image - low) / (high - low), 0, 1))
    if alpha is not None:
        rgba[..., 3] = alpha
    plt.imsave(f"panels/{name}.png", np.kron(rgba, np.ones((2, 2, 1)))[::-1])


def main():
    """Run one retrieval and draw the figures from it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data")
    args = parser.parse_args()

    calibration = Calibration.nrca1()
    network = WeakLensNetwork(calibration)
    pupil = network.pupil
    pair = read_pair(*[fetch_strip(name, directory=args.data) for name in EXPOSURES])
    result = retrieve(pair, network, keep_history=True)
    region = segment_interiors(pupil, margin=0)
    inner = segment_interiors(pupil)
    alpha = pupil.amplitude / pupil.amplitude.max()

    def residual(state, lens):
        z = (pair.images[lens] - state.models[lens]) / pair.errors[lens]
        return np.where(pair.masked[lens], 0, z)

    def flat(opd_nm):
        return remove_alignment(opd_nm, pupil, region, focus=False)

    draw_loop_panels(network, pair, result, residual, flat, alpha)
    draw_program(network, calibration, inner)
    draw_convergence(pupil, result, residual, flat)

    step = flat(result.history[2].opd_nm - result.history[1].opd_nm)
    print(
        "chi2 by iteration:", [round(float(state.chi2.mean()), 2) for state in result.history]
    )
    print(f"correction in iteration 2: {step[region].std():.1f} nm RMS")
    print(f"wavefront: {flat(result.opd_nm)[region].std():.1f} nm RMS")
    print(f"amplitude: {calibration.amplitude_percent[inner].std():.2f}% RMS")
    print(f"lens difference: {lens_difference(network)[pupil.mask].std():.1f} nm RMS")
    print("terms:", calibration.shear_percent, calibration.scale_percent)


def lens_difference(network):
    """Wavefront difference between WLP8 and WLM8, in nanometers."""
    return np.tensordot(network.calibration.lens_difference_nm, network.lens_basis, axes=1)


def draw_loop_panels(network, pair, result, residual, flat, alpha):
    """Save the pictures used in the loop diagram. They show iteration 2."""
    before, after = result.history[1], result.history[2]
    for lens, name in enumerate(("plus", "minus")):
        peak = np.percentile(pair.images[lens], 99.7)
        # Masked pixels are filled from the model so that they do not draw the eye.
        measured = np.where(pair.masked[lens], result.models[lens], pair.images[lens])
        for label, image in (("measured", measured), ("predicted", before.models[lens])):
            save_panel(f"{label}_{name}", np.sqrt(image.clip(0) / peak), STAR, 0, 1)
        save_panel(f"residual_{name}", residual(before, lens), SIGNED, -8, 8)

    fit = PairFit(pair, network, smoothing=0.0, n_cg_steps=0, initial_opd_nm=before.opd_nm)
    fit.alignment = before.alignment
    state = network.forward(before.opd_nm, before.alignment)
    flux, scaled = fit._scale_to_data(state.images)
    images = flux[:, None, None] * fit.inverse_error * scaled.reshape(pair.images.shape)
    gradient = network.images_to_opd(state, images)
    limit = np.percentile(np.abs(gradient[network.pupil.mask]), 97)

    save_panel("wavefront", flat(before.opd_nm), SIGNED, -200, 200, alpha)
    save_panel("backward", gradient, SIGNED, -limit, limit, alpha)
    save_panel("correction", flat(after.opd_nm - before.opd_nm), SIGNED, -100, 100, alpha)
    amplitude = network.calibration.amplitude_percent
    save_panel("amplitude", amplitude, AMPLITUDE, -7, 7, alpha)
    save_panel(
        "mirror",
        np.ones_like(alpha),
        LinearSegmentedColormap.from_list("gold", ["#D9B65E", "#D9B65E"]),
        0,
        1,
        alpha,
    )

    kernel = state.fields[0][1].kernel_x.real
    save_panel("kernel", kernel / np.abs(kernel).max(), INK, -1, 1)
    axis = np.linspace(-1, 1, 256)
    r2 = axis[:, None] ** 2 + axis[None, :] ** 2
    for name, sign in (("plus", 1), ("minus", -1)):
        rings = sign * np.cos(2 * np.pi * 7.7 * r2)
        save_panel(f"lens_{name}", rings, INK, -1, 1, (r2 < 1).astype(float))


def displacement(shear_percent, scale_percent, x, y):
    """Shift of an image feature caused by the detector geometry, in pixels."""
    # The network applies the terms before flipping the y axis to the detector's.
    up = -y
    dx = (shear_percent[0] * up - scale_percent[0] * x) / 100
    dy = -(shear_percent[1] * x - scale_percent[1] * up) / 100
    return dx, dy


def draw_program(network, calibration, inner):
    """Draw one propagation matrix and the calibrated components."""
    figure, axes = plt.subplots(
        1,
        4,
        figsize=(7.1, 2.0),
        layout="constrained",
        gridspec_kw={"width_ratios": (1.15, 1, 1, 1.05)},
    )
    pupil = network.pupil
    outside = ~(pupil.amplitude > 0.5 * pupil.amplitude.max())
    half = 6.603464 / 2

    path = network.forward(np.zeros(inner.shape), np.zeros((2, 3))).fields[0][1]
    kernel = path.kernel_x.real[16:-16]
    axes[0].imshow(
        kernel / np.abs(kernel).max(),
        cmap=INK,
        vmin=-1,
        vmax=1,
        aspect="auto",
        extent=(-half, half, -64, 64),
        origin="lower",
    )
    axes[0].set(
        title="(a) Propagation, Re $K_x$",
        xlabel="Pupil position (m)",
        ylabel="Detector position (pixels)",
        yticks=(-50, 0, 50),
    )

    maps = (
        ("(b) Pupil amplitude", calibration.amplitude_percent, AMPLITUDE, 7, "%"),
        ("(c) Lens difference", lens_difference(network), SIGNED, 150, "nm"),
    )
    for axis, (title, image, colormap, limit, unit) in zip(axes[1:3], maps, strict=True):
        shown = axis.imshow(
            np.where(outside, np.nan, image),
            cmap=colormap,
            vmin=-limit,
            vmax=limit,
            origin="lower",
        )
        axis.set(title=title, xticks=[], yticks=[])
        axis.spines[:].set_visible(False)
        # An inset keeps the color bar next to its map. A normal color bar would line up with
        # the axis labels of the outer panels and leave a gap.
        bar = figure.colorbar(
            shown,
            cax=axis.inset_axes([0.14, -0.1, 0.72, 0.045]),
            orientation="horizontal",
            ticks=(-limit, 0, limit),
        )
        bar.ax.set_xticklabels([f"$-${limit}", "0", f"{limit} {unit}"])
        bar.outline.set_visible(False)

    grid = np.linspace(-54, 54, 5)
    x, y = np.meshgrid(grid, grid)
    # The published tilts have no sign that carries over to this frame, so the one overall
    # sense of rotation is taken from the fit. Everything else is independent of it.
    shear = 100 * np.tan(np.radians(PUBLISHED_TILTS_DEG)) * np.array([1, -1])
    scale = 100 * (np.array(PUBLISHED_SCALES) / NOMINAL_SCALE - 1)
    magnify = 60
    for terms, color, width, label in (
        ((shear, scale), "#8FA3C4", 0.02, "published"),
        ((calibration.shear_percent, calibration.scale_percent), ORANGE, 0.009, "calibrated"),
    ):
        dx, dy = displacement(*terms, x, y)
        axes[3].quiver(
            x,
            y,
            magnify * dx,
            magnify * dy,
            color=color,
            width=width,
            label=label,
            angles="xy",
            scale_units="xy",
            scale=1,
            headwidth=3.2,
            headlength=3.6,
            headaxislength=3.4,
            minlength=0,
        )
    axes[3].plot(x, y, ".", color="#14213A", markersize=1.6)
    axes[3].set(
        title=f"(d) Distortion ($\\times${magnify})",
        xlim=(-82, 82),
        ylim=(-82, 82),
        aspect="equal",
        xticks=(-50, 0, 50),
        yticks=(-50, 0, 50),
        xlabel="Detector position (pixels)",
    )
    # Named in the figure's own text, since the arrows sit too close together to label.
    axes[3].text(-78, 70, "calibrated", color="#A34A08", fontsize=7)
    axes[3].text(78, 70, "published", color="#4F6791", fontsize=7, ha="right")
    figure.savefig("program.pdf", dpi=400)


def draw_convergence(pupil, result, residual, flat):
    """Draw the residual and the wavefront after selected iterations."""
    figure, axes = plt.subplots(
        2,
        len(ITERATIONS),
        figsize=(7.1, 2.8),
        layout="constrained",
        gridspec_kw={"wspace": 0.02, "hspace": 0.02},
    )
    outside = ~(pupil.amplitude > 0.5 * pupil.amplitude.max())
    for column, number in zip(axes.T, ITERATIONS, strict=True):
        state = result.history[number]
        top = column[0].imshow(
            residual(state, 0), cmap=SIGNED, vmin=-8, vmax=8, origin="lower"
        )
        opd_nm = np.where(outside, np.nan, flat(state.opd_nm))
        bottom = column[1].imshow(opd_nm, cmap=SIGNED, vmin=-200, vmax=200, origin="lower")
        column[1].set_facecolor("#E4EAF3")
        column[0].set_title(f"Iteration {number}: $\\chi^2$ = {state.chi2.mean():.3g}")
        for axis in column:
            axis.set(xticks=[], yticks=[])
            axis.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("Image residual")
    axes[1, 0].set_ylabel("Wavefront")
    for row, shown, label, ticks in (
        (0, top, r"Residual ($\sigma$)", (-8, 0, 8)),
        (1, bottom, "OPD (nm)", (-200, 0, 200)),
    ):
        bar = figure.colorbar(shown, ax=axes[row], label=label, ticks=ticks, aspect=12)
        bar.outline.set_visible(False)
    figure.savefig("convergence.pdf", dpi=400)


if __name__ == "__main__":
    main()
