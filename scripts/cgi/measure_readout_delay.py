"""Measure how much charge EXCAM reads out late, from the shadow in the pupil images.

The shadow of the secondary mirror is dark, with a sharp round rim. Charge that arrives late
falls into it from the bright side of the rim at lower columns. The light just inside that
side, minus the light inside the opposite side, therefore measures the delay. The same
difference between the upper and the lower side shows how far other causes can mislead the
measurement.
"""

import argparse
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.ndimage import map_coordinates

from wavefront_cortex.cgi import read_state, trace_aperture
from wavefront_cortex.cgi.readout import DECAY_PX, delayed_fraction

VISITS = Path(__file__).with_name("visits.ecsv")
DISTANCES_PX = np.arange(3, 11)
"""Distances inside the rim. Closer to it, the blur of the detector dominates."""

RIM_SEARCH_PX = np.arange(20, 75, 0.25)
HALF_ANGLE = np.radians(50)
SIDES = {"low column": np.pi, "high column": 0.0, "low row": -np.pi / 2, "high row": np.pi / 2}


def measure_side(image, center: np.ndarray, direction: float) -> np.ndarray:
    """Mean light inside one side of the rim, relative to the open pupil."""
    level = np.median(image.data[image.lit])
    profiles = []
    for angle in direction + np.linspace(-HALF_ANGLE, HALF_ANGLE, 201):
        points = center[:, None] + RIM_SEARCH_PX * np.array([[np.sin(angle)], [np.cos(angle)]])
        light = map_coordinates(image.data, points, order=1)
        if light[RIM_SEARCH_PX > 60].min() < 0.5 * level:
            continue  # a support strut
        rim = RIM_SEARCH_PX[np.flatnonzero(light < level / 2)[-1]]
        profiles.append(np.interp(rim - DISTANCES_PX, RIM_SEARCH_PX, light))
    return np.mean(profiles, axis=0) / level


def main() -> None:
    """Tabulate the delayed fraction of every visit."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("readout_delay.ecsv"))
    args = parser.parse_args()

    # A delay of one unit behind a straight edge leaves this much light at each distance.
    shape = np.exp(-(DISTANCES_PX - 1) / DECAY_PX)
    rows = []
    for row in Table.read(VISITS):
        path = args.directory / f"cgi_{row['visit']}.fits"
        image = read_state(path, int(row["flat_state"]))[0]
        center = np.array(trace_aperture(image).center_px) - image.origin
        light = {side: measure_side(image, center, angle) for side, angle in SIDES.items()}
        delayed, control = (
            float((light[f"low {axis}"] - light[f"high {axis}"]) @ shape / (shape @ shape))
            for axis in ("column", "row")
        )
        rows.append(
            (row["visit"], row["date"], delayed, control, delayed_fraction(row["date"]))
        )
    table = Table(rows=rows, names=("visit", "date", "delayed", "control", "adopted"))
    for name in table.colnames[2:]:
        table[name].info.format = ".3f"
    table.write(args.output, overwrite=True)
    table.pprint(max_lines=-1)


if __name__ == "__main__":
    main()
