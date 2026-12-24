"""Command-line interface."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from . import __version__, cgi, nircam
from .cgi.instrument import LENSES
from .cgi.maps import remove_pointing


def _fetch_nircam(args: argparse.Namespace) -> None:
    for exposure in args.exposures:
        print(nircam.fetch_strip(exposure, args.detector, args.directory))


def _retrieve_nircam(args: argparse.Namespace) -> None:
    if args.calibration:
        calibration = nircam.Calibration.read(args.calibration)
    else:
        calibration = nircam.Calibration.nrca1()
    network = nircam.WeakLensNetwork(calibration)
    pair = nircam.read_pair(args.wlp8, args.wlm8)
    start = nircam.find_tilted_segment(pair, network) if args.search_tilts else None
    result = nircam.retrieve(pair, network, initial_opd_nm=start)
    nircam.write_result(args.output, pair, result, overwrite=args.overwrite)

    rms = result.opd_nm[network.pupil.mask].std()
    print(f"chi2: WLP8 {result.chi2[0]:.2f}, WLM8 {result.chi2[1]:.2f}")
    print(f"wavefront error: {rms:.1f} nm RMS")
    print(f"saved {args.output}")


def _fetch_cgi(args: argparse.Namespace) -> None:
    for visit in args.visits:
        print(cgi.fetch_visit(visit, args.directory))


def _retrieve_cgi(args: argparse.Namespace) -> None:
    if Path(args.output).exists() and not args.overwrite:
        raise SystemExit(f"{args.output} exists; add --overwrite to replace it")
    unpoked = cgi.find_unpoked_state(args.file)
    state = unpoked if args.state is None else args.state
    images = cgi.read_state(args.file, state)
    # Pokes leave marks on the pupil image, so trace the aperture without them.
    aperture = cgi.trace_aperture(cgi.read_state(args.file, unpoked)[0])
    result = cgi.retrieve(images, cgi.CgiNetwork(aperture, images[0]))
    header = {"DATE-OBS": images[1].date, "STATE": state}
    cgi.write_field(args.output, result.field, aperture, result.chi2, **header)

    region = aperture.interior
    wavefront = remove_pointing(result.field.wavefront_nm, aperture.radii, region)
    values = ", ".join(f"{x} {y:.2f}" for x, y in zip(LENSES, result.chi2, strict=True))
    print(f"chi2: {values}")
    print(f"wavefront error: {wavefront[region].std():.1f} nm RMS without tilt and focus")
    print(f"saved {args.output}")


def main(argv: list[str] | None = None) -> None:
    """Run the ``wavefront-cortex`` command."""
    parser = argparse.ArgumentParser(prog="wavefront-cortex", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-v", "--verbose", action="store_true", help="log progress")
    commands = parser.add_subparsers(required=True)

    fetch = commands.add_parser(
        "fetch", help="download JWST images, only the rows around the star"
    )
    fetch.add_argument("exposures", nargs="+", help="e.g. jw07464177001_03105_00001")
    fetch.add_argument("--detector", default="nrca1")
    fetch.add_argument("--directory", default="data")
    fetch.set_defaults(run=_fetch_nircam)

    measure = commands.add_parser("retrieve", help="measure JWST's wavefront from a pair")
    measure.add_argument("wlp8", help="WLP8 cal file or strip")
    measure.add_argument("wlm8", help="WLM8 cal file or strip")
    measure.add_argument("-o", "--output", default="wavefront.fits")
    measure.add_argument("--calibration", help="calibration file (default: NRCA1)")
    measure.add_argument(
        "--search-tilts",
        action="store_true",
        help="search for a tilted segment first; use after a tilt event",
    )
    measure.add_argument("--overwrite", action="store_true")
    measure.set_defaults(run=_retrieve_nircam)

    fetch = commands.add_parser("fetch-cgi", help="download a Roman CGI visit")
    fetch.add_argument("visits", nargs="+", help="e.g. 0116101005001001001")
    fetch.add_argument("--directory", default="data")
    fetch.set_defaults(run=_fetch_cgi)

    measure = commands.add_parser("retrieve-cgi", help="measure CGI's pupil field")
    measure.add_argument("file", help="file from fetch-cgi")
    measure.add_argument(
        "--state", type=int, help="mirror state in the visit (default: the one without pokes)"
    )
    measure.add_argument("-o", "--output", default="field.fits")
    measure.add_argument("--overwrite", action="store_true")
    measure.set_defaults(run=_retrieve_cgi)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    args.run(args)


if __name__ == "__main__":
    main()
