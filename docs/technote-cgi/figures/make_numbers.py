"""Write every number that the CGI note quotes from the analysis to numbers.tex.

Run this from the directory with the output of the scripts in ``scripts/cgi``.
"""

import argparse
from collections.abc import Iterator
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.time import Time
from make_figures import map_lenses

from wavefront_cortex.cgi import CgiNetwork, PupilField, StarImage, read_field
from wavefront_cortex.cgi.data import FIT_PX
from wavefront_cortex.cgi.instrument import LENSES
from wavefront_cortex.cgi.readout import DELAYED_FRACTIONS

NOTE = Path(__file__).resolve().parents[1]
VISITS = NOTE.parents[1] / "scripts" / "cgi" / "visits.ecsv"
LARGE_ERROR_NM = 30.0
FIELD = "cgi_0116101005001001001_1.fits"
FIRST_STABLE = 7
"""Position of the visit on October 30, after which the wavefront error stayed near 10 nm."""


def power(value: float) -> str:
    """Write a small number as a power of ten."""
    exponent = int(np.floor(np.log10(value)))
    return rf"{value / 10**exponent:.1f}\times10^{{{exponent}}}"


def mean_contrast(table: Table, column: str) -> float:
    """Average between 3 and 9 lambda/D, weighted by the area of each ring."""
    zone = (table["separation"] > 3) & (table["separation"] < 9)
    return np.average(table[column][zone], weights=table["separation"][zone])


def best_value(scan: Table, term: str) -> float:
    """Minimum of the parabola through the lowest chi-squared and its neighbors."""
    part = scan[scan["term"] == term]
    best = int(np.argmin(part["chi2_left_out"]))
    near = part[best - 1 : best + 2]
    curve = np.polyfit(near["value"], near["chi2_left_out"], 2)
    return -curve[1] / (2 * curve[0])


def list_weights(layer, shared_axes: bool) -> Iterator[np.ndarray]:
    """Yield the computed weights of a layer, but not the measured map of a lens."""
    for item in fields(layer):
        value = getattr(layer, item.name)
        if is_dataclass(value):
            yield from list_weights(value, shared_axes)
        elif np.iscomplexobj(value) and item.name != "change":
            # If the image is centered, its rows and columns share one matrix.
            if not (shared_axes and item.name == "columns"):
                yield value


def count_weights(field: Path) -> float:
    """Independent propagation weights in millions."""
    _, aperture, _ = read_field(field)
    size = FIT_PX["PUPIL"]
    origin = tuple(round(center - size / 2) for center in aperture.center_px)
    blank = np.ones((size, size))
    image = StarImage("PUPIL", blank, blank, blank == 0, origin)
    network, total = CgiNetwork(aperture, [image]), 0
    for lens in LENSES:
        for path in network.paths(lens, PupilField.flat(aperture)):
            total += sum(w.size for w in list_weights(path.layer, lens != "PUPIL"))
    return total / 1e6


def visit_rows(chi2: Table, wavefronts: Table) -> str:
    """Rows of the table of visits."""
    rows = []
    for visit, date in zip(wavefronts["visit"], wavefronts["date"], strict=True):
        fit = chi2[(chi2["visit"] == visit) & chi2["is_flat"]][0]
        entry = wavefronts[wavefronts["visit"] == visit][0]
        day = Time(date).strftime("%b %d").replace(" 0", " ")
        rows.append(
            f"{int(visit[:5])} & {int(visit[7:10])} & {day} & "
            f"{fit['chi2']:.2f} & {fit['chi2_left_out']:.2f} & {entry['rms_0_23']:.1f}"
        )
    return " \\\\\n    ".join(rows) + r" \\"


def model_row(row) -> str:
    """One row of the table of models."""
    # The simulations have an ideal pupil lens, so they say nothing about it.
    simulated = "-- & --"
    if row["model"] != "ideal pupil lens":
        simulated = f"{row['simulated_23']:.1f} & {row['simulated_all']:.1f}"
    return (
        f"{str(row['model']).capitalize()} & {simulated} & {row['repeat_23']:.2f} & "
        f"{row['repeat_all']:.1f} & {row['left_out']:.2f}"
    )


def main() -> None:
    """Collect the numbers and write them as LaTeX macros."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fields", type=Path, default=Path("data/fields"))
    args = parser.parse_args()

    scales, contrast = Table.read("scales.ecsv"), Table.read("contrast.ecsv")
    ideal, measured, mapped = (
        Table.read(f"simulation_{x}.ecsv") for x in ("ideal", "measured", "measured_maps")
    )
    chi2 = Table.read(args.fields / "chi2.ecsv")
    held_out = chi2[chi2["role"] == "evaluation"]
    models = Table.read("models.ecsv")
    in_focus = Table.read("in_focus.ecsv")
    in_focus = in_focus[in_focus["role"] == "evaluation"]
    large = in_focus["error_nm"] > LARGE_ERROR_NM
    focus, others = in_focus[large], in_focus[~large]
    pokes = Table.read("pokes.ecsv")
    ratios = {
        source: np.array(
            [
                pokes[name][pokes["source"] == source]
                for name in ("ratio_rows", "ratio_columns")
            ]
        )
        for source in ("wavefront", "pupil image")
    }
    dates = [Time(str(date)) for date in Table.read(VISITS)["date"]]
    wavefronts = Table.read("wavefronts.ecsv")
    # Changes since October 30, without the two visits half an hour apart.
    changes = Table.read("changes.ecsv")["change_nm"][FIRST_STABLE:]
    changes = np.delete(changes, np.argmin(changes))
    scan = Table.read("calibration_scan.ecsv")
    origin = Table.read("residual_origin.ecsv")
    pupil = Table.read("pupil_image.ecsv")
    pupil = pupil[(pupil["visit"] != pupil["visit"][0]) & (pupil["low"] == 40)]
    lenses = Table.read("lens_maps_check.ecsv")
    lenses = lenses[lenses["low"] == 40]
    moved = lenses[np.isfinite(lenses["moved_maps"])]
    map_sizes = np.nanstd(map_lenses(np.linspace(-1, 1, 201)), axis=(1, 2))
    speckles, repeat, dark = (
        mean_contrast(contrast, name) for name in ("speckles", "repeat", "dark_hole")
    )

    numbers = {
        "Weights": f"{count_weights(args.fields / FIELD):.1f}~million",
        "FirstDate": f"{dates[0].strftime('%Y %B')}~{dates[0].datetime.day}",
        "LastDate": f"{dates[-1].strftime('%B')}~{dates[-1].datetime.day}",
        "RepeatLow": f"{scales.meta['repeat_23']:.2f}",
        "RepeatMid": f"{scales.meta['repeat_60']:.1f}",
        "RepeatAll": f"{scales.meta['repeat_total']:.1f}",
        "RepeatZernike": f"{scales['repeat'][0]:.2f}",
        "SimLow": f"{ideal.meta['error_23']:.2f}",
        "SimMid": f"{ideal.meta['error_60']:.1f}",
        "SimLensLow": f"{measured.meta['error_23']:.1f}",
        "SimLensMid": f"{measured.meta['error_60']:.1f}",
        "SimMapsLow": f"{mapped.meta['error_23']:.1f}",
        "SimMapsMid": f"{mapped.meta['error_60']:.1f}",
        "SimMapsSmooth": f"{mapped['error'][0]:.1f}",
        "ChiSimMaps": f"{mapped.meta['chi2_left_out']:.2f}",
        "WaveSmooth": f"{scales['wavefront'][0]:.1f}",
        "ChiSimLens": f"{measured.meta['chi2_left_out']:.2f}",
        "NStates": f"{len(held_out)}",
        "ChiFit": f"{np.mean(held_out['chi2']):.2f}",
        "ChiOut": f"{np.mean(held_out['chi2_left_out']):.2f}",
        "ChiWeak": f"{models['left_out'][models['model'] == 'weak smoothing'][0]:.2f}",
        "ShadowObserved": f"{scales.meta['shadow_observed_percent']:.2f}",
        "ShadowFitted": f"{scales.meta['shadow_fitted_percent']:.1f}",
        "ContrastSpeckles": power(speckles),
        "ContrastRepeat": power(repeat),
        "ContrastDark": power(dark),
        "ContrastRatio": f"{round(speckles / repeat, -2):.0f}",
        "FocusStates": f"{len(focus)}",
        "FocusRetrieved": f"{np.median(focus['retrieved']):.0f}",
        "FocusPerfect": f"{np.median(focus['perfect']):.0f}",
        "FocusOthers": f"{len(others)}",
        "FocusOthersLargest": f"{others['error_nm'].max():.0f}",
        "FocusOthersRetrieved": f"{np.median(others['retrieved']):.1f}",
        "FocusOthersPerfect": f"{np.median(others['perfect']):.1f}",
        "DelayBefore": f"{100 * DELAYED_FRACTIONS[0][1]:.0f}",
        "DelayAfter": f"{100 * DELAYED_FRACTIONS[-1][1]:.0f}",
        "MapSizes": f"{map_sizes.min():.0f}--{map_sizes.max():.0f}",
        "PokedStates": f"{len(lenses)}",
        "PokedPerfect": f"{np.mean(lenses['perfect_lenses']):.2f}",
        "PokedMaps": f"{np.mean(lenses['lens_maps']):.2f}",
        "MovedStates": f"{len(moved)}",
        "MovedOnGlass": f"{np.mean(moved['lens_maps']):.2f}",
        "MovedWithBeam": f"{np.mean(moved['moved_maps']):.2f}",
        "PupilTraced": f"{pupil['calibrated'].mean():.2f}",
        "PupilIdeal": f"{pupil['ideal'].mean():.2f}",
        "OriginRatio": f"{origin['ratio'].min():.2f}--{origin['ratio'].max():.2f}",
        "PokeMaps": f"{ratios['wavefront'].mean():.3f}",
        "PokeImages": f"{ratios['pupil image'].mean():.3f}",
        "PokeDistances": f"{pokes.meta['from_distances']:.3f}",
        "BestShift": f"${best_value(scan, 'detector_shift_mm'):.1f}$",
        "BestPupilShift": f"${best_value(scan, 'pupil_lens_shift_mm'):.1f}$",
        "BestOffset": f"{best_value(scan, 'pupil_lens_offset_column'):.2f}",
        "BestDiffusion": f"{best_value(scan, 'charge_diffusion_px2'):.2f}",
        "BestDelay": f"{100 * best_value(scan, 'delayed_charge'):.0f}",
        "ChangeMin": f"{changes.min():.1f}",
        "ChangeMax": f"{changes.max():.1f}",
        "WaveFirst": f"{wavefronts['rms_0_23'][0]:.0f}",
        "WaveLast": f"{wavefronts['rms_0_23'][-1]:.0f}",
        "VisitRows": visit_rows(chi2, wavefronts),
        "ModelRows": " \\\\\n    ".join(model_row(row) for row in models) + r" \\",
    }
    lines = [rf"\newcommand{{\{name}}}{{{value}}}" for name, value in numbers.items()]
    (NOTE / "numbers.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
