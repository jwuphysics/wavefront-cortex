"""Download the image strips used by the other scripts (about 110 MB in total)."""

import argparse
from pathlib import Path

from astropy.table import Table

from wavefront_cortex.nircam import fetch_strip

OBSERVATIONS = Path(__file__).with_name("observations.ecsv")


def main() -> None:
    """Fetch every exposure listed in ``observations.ecsv``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    args = parser.parse_args()

    # One file at a time, to stay a considerate user of a free public archive.
    for row in Table.read(OBSERVATIONS):
        for exposure in (row["wlp8"], row["wlm8"]):
            print(fetch_strip(exposure, row["detector"], args.directory))


if __name__ == "__main__":
    main()
