"""Download and reduce the CGI phase-retrieval visits."""

import argparse
import logging
from pathlib import Path

from astropy.table import Table

from wavefront_cortex.cgi import fetch_visit

VISITS = Path(__file__).with_name("visits.ecsv")


def main() -> None:
    """Fetch every visit listed in visits.ecsv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for row in Table.read(VISITS):
        print(fetch_visit(row["visit"], args.directory))


if __name__ == "__main__":
    main()
