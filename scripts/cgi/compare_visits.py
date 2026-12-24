"""Compare the retrieved fields of different visits, scale by scale.

Two visits half an hour apart test how well the wavefront repeats. The script also compares the
light that the fits place in the shadow of the secondary mirror with the pupil images, which
see that shadow directly.
"""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np
from astropy.table import Table

from wavefront_cortex.cgi import read_field, read_state
from wavefront_cortex.cgi.maps import BANDS, rms_by_band
from wavefront_cortex.cgi.solver import remove_pointing

VISITS = Path(__file__).with_name("visits.ecsv")
REFERENCE = "0116101005001001001"
REPEATED = ("0116101004001001001", "0111102002001001001")
ALL_BANDS = (*BANDS, (80, 110), (110, 220))
BELOW = ((0, 23), (0, 60))
SHADOW_RADIUS = 0.18


def measure_shadow(path: Path, state: int, field, aperture) -> tuple[float, float]:
    """Mean light in the central shadow, observed and fitted, relative to the open aperture."""
    image = read_state(path, state)[0]
    rows, columns = np.indices(image.data.shape)
    center = np.array(aperture.center_px) - image.origin
    distance = np.hypot(rows - center[0], columns - center[1]) / aperture.radius_px
    observed = np.mean(image.data[distance < SHADOW_RADIUS]) / np.median(image.data[image.lit])
    pupil = np.abs(field.complex_field(aperture)) ** 2
    distance = np.hypot(aperture.radii[:, None], aperture.radii[None, :])
    fitted = np.mean(pupil[distance < SHADOW_RADIUS]) / np.median(pupil[aperture.interior])
    return observed, fitted


def subtract(one, other) -> tuple[np.ndarray, np.ndarray]:
    """Difference of two wavefronts without tilt and focus, and the area they share."""
    region = one[1] & other[1]
    return remove_pointing(one[0] - other[0], one[2], region), region


def main() -> None:
    """Write the comparison tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--fields", type=Path, default=Path("data/fields"))
    args = parser.parse_args()

    maps, rows, shadows = {}, [], []
    for row in Table.read(VISITS):
        visit, state = str(row["visit"]), int(row["flat_state"])
        field, aperture, header = read_field(args.fields / f"cgi_{visit}_{state}.fits")
        region = aperture.interior
        wavefront = remove_pointing(field.wavefront_nm, aperture.radii, region)
        maps[visit] = wavefront, region, aperture.radii
        bands = rms_by_band(wavefront, region, (*ALL_BANDS, BELOW[0]))
        rows.append((visit, header["DATE-OBS"][:10], *bands))
        path = args.directory / f"cgi_{visit}.fits"
        shadows.append(measure_shadow(path, state, field, aperture))

    names = [f"rms_{low}_{high}" for low, high in (*ALL_BANDS, BELOW[0])]
    table = Table(rows=rows, names=("visit", "date", *names))
    for name in names:
        table[name].info.format = ".2f"
    table.write("wavefronts.ecsv", overwrite=True)
    table.pprint(max_width=-1, max_lines=-1)

    rows = []
    for one, other in pairwise(maps):
        difference, region = subtract(maps[one], maps[other])
        rows.append((one, other, rms_by_band(difference, region, BELOW[:1])[0]))
    changes = Table(rows=rows, names=("visit", "next_visit", "change_nm"))
    changes["change_nm"].info.format = ".2f"
    changes.write("changes.ecsv", overwrite=True)
    print("changes between successive visits below 23 cycles per pupil:")
    changes.pprint(max_lines=-1)

    difference, region = subtract(*(maps[visit] for visit in REPEATED))
    scales = Table(np.array(ALL_BANDS), names=("low", "high"))
    wavefront, own_region, _ = maps[REFERENCE]
    scales["wavefront"] = rms_by_band(wavefront, own_region, ALL_BANDS)
    # Both measurements have errors, so each accounts for half of the variance.
    scales["repeat"] = rms_by_band(difference, region, ALL_BANDS) / np.sqrt(2)
    for name in scales.colnames[2:]:
        scales[name].info.format = ".2f"
    observed, fitted = 100 * np.mean(shadows, axis=0)
    for (_, high), value in zip(BELOW, rms_by_band(difference, region, BELOW), strict=True):
        scales.meta[f"repeat_{high}"] = round(float(value / np.sqrt(2)), 4)
    scales.meta["repeat_total"] = round(float(difference[region].std() / np.sqrt(2)), 3)
    scales.meta["shadow_observed_percent"] = round(float(observed), 4)
    scales.meta["shadow_fitted_percent"] = round(float(fitted), 3)
    scales.write("scales.ecsv", overwrite=True)
    scales.pprint()
    print("differences below 23 and 60 cycles per pupil, and over all scales (nm RMS):")
    print("  {repeat_23} {repeat_60} {repeat_total}".format(**scales.meta))
    print(f"light in the central shadow: {observed:.3f}% observed, {fitted:.2f}% in the fits")


if __name__ == "__main__":
    main()
