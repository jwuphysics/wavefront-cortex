"""Test each group of calibrated terms by itself, and the effect of solver settings."""

import argparse
from dataclasses import replace
from pathlib import Path

from astropy.table import Table

from wavefront_cortex.nircam import (
    Calibration,
    WeakLensNetwork,
    WeakLensPair,
    fetch_strip,
    read_pair,
    retrieve,
)
from wavefront_cortex.nircam.maps import rms_difference

OBSERVATIONS = Path(__file__).with_name("observations.ecsv")

# camino's default penalty weight. Both packages sum squared differences between neighboring
# pixels, a sum that does not depend on how finely the mirror is sampled.
CAMINO_SMOOTHING = 6e-3

GROUPS = {
    "none": (),
    "detector tilts": ("shear_percent",),
    "pixel scale": ("scale_percent",),
    "blur": ("pixel_blur_px2",),
    "charge spreading": ("charge_spreading",),
    "lens difference": ("lens_difference_nm",),
    "amplitude map": ("amplitude_percent",),
}


def main() -> None:
    """Print chi-squared for each group of terms and for two changes of settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    parser.add_argument("--date", default="2026-09-29", help="a date in observations.ecsv")
    args = parser.parse_args()

    observations = Table.read(OBSERVATIONS)

    def load(key: str, value: str) -> WeakLensPair:
        row = observations[observations[key] == value][0]
        return read_pair(
            *(
                fetch_strip(row[lens], row["detector"], args.directory)
                for lens in ("wlp8", "wlm8")
            )
        )

    calibration = Calibration.nrca1()
    pair = load("date", args.date)
    print(f"chi2 on {args.date} with one group of terms at a time")
    for name, fields in GROUPS.items():
        # The values come from a fit of all the groups together. A group can therefore look
        # worse alone than with the others it was fitted alongside, as pixel scale does.
        alone = replace(Calibration(), **{f: getattr(calibration, f) for f in fields})
        result = retrieve(pair, WeakLensNetwork(alone))
        print(f"  {name:18s} {result.chi2.mean():.2f}", flush=True)

    # camino smooths three times as strongly as this package and by default uses a single
    # wavelength. Matching both separates the effect of the calibration from those choices.
    print(f"chi2 on {args.date} with camino's smoothing and wavelength")
    for name, terms in {"uncalibrated": Calibration(), "calibrated": calibration}.items():
        matched = WeakLensNetwork(terms, n_wavelengths=1)
        result = retrieve(pair, matched, smoothing=CAMINO_SMOOTHING)
        print(f"  {name:18s} {result.chi2.mean():.2f}", flush=True)

    network = WeakLensNetwork(calibration)
    first, second = load("role", "calibration"), load("role", "repeat")
    print("difference between maps taken four days apart")
    for smoothing in (2e-3, 1e-4):
        maps = [retrieve(p, network, smoothing=smoothing).opd_nm for p in (first, second)]
        difference = rms_difference(*maps, network.pupil)
        print(f"  smoothing {smoothing:.0e}: {difference:.1f} nm RMS", flush=True)


if __name__ == "__main__":
    main()
