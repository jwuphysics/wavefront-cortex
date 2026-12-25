"""Search the Roman archive for CGI frames, and read only the parts that are needed.

A raw EXCAM frame is 5.3 MB, and a star image covers about a tenth of it. The archive accepts
requests for a range of bytes, so `read_rows` asks for the detector rows around the star.
"""

from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
from astropy.io import fits
from astropy.table import Table

ARCHIVE_URL = "https://mast.stsci.edu/search/roman_cgi/api/v0.1"

N_ROWS, N_COLUMNS = 1200, 2200
"""Size of a raw frame, including the prescan and overscan."""

_ROW_BYTES = 2 * N_COLUMNS
_FITS_BLOCK = 2880

# The archive sometimes reports an existing file as missing or forbidden. Asking again helps.
_WAITS_S = (2, 10, 30)

_COLUMNS = {
    "fileSetName": "name",
    "visit_id": "visit",
    "ftimeutc": "date",
    "target_name": "target",
    "exposure_time": "exposure_s",
    "emgain_c": "em_gain",
    "spamname": "pupil_mask",
    "fpamname": "focal_mask",
    "lsamname": "lyot_stop",
    "cfamname": "filter",
    "dpamname": "lens",
}


def search_frames(**conditions: str) -> Table:
    """List raw CGI frames in time order.

    Parameters
    ----------
    **conditions
        Values of the archive's own columns, such as ``visit_id="0116101004001001001"``,
        ``dpamname="DEFOCUS1"``, or a range of dates, ``ftimeutc="2026-12-01..2026-12-23"``.

    Returns
    -------
    astropy.table.Table
        One row per frame, with the name, visit, date, target, exposure time, gain, and the
        optics in the beam.
    """
    query = {
        "conditions": [{key: value} for key, value in conditions.items()],
        "select_cols": list(_COLUMNS),
        "limit": 20000,
    }
    request = urllib.request.Request(
        f"{ARCHIVE_URL}/search",
        data=json.dumps(query).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        results = json.load(response)["results"]
    results.sort(key=lambda result: result["ftimeutc"])
    rows = [[_clean(name, result[name]) for name in _COLUMNS] for result in results]
    dtypes = [float if name in ("exposure_time", "emgain_c") else str for name in _COLUMNS]
    return Table(rows=rows or None, names=list(_COLUMNS.values()), dtype=dtypes)


def _clean(name: str, value):
    if name in ("exposure_time", "emgain_c"):
        return np.nan if value is None else float(value)
    # Some lens names carry an alias, as in "IMAGING;IMAGING_FFT".
    return str(value).split(";")[0]


def data_offset(name: str) -> int:
    """Find the byte where a frame's pixels start, by reading past its two headers."""
    head = _read_bytes(name, 0, 20 * _FITS_BLOCK)
    offset = 0
    for _ in range(2):
        while head[offset : offset + 80].strip() != b"END":
            offset += 80
        offset = (offset // _FITS_BLOCK + 1) * _FITS_BLOCK
    return offset


def read_header(name: str) -> fits.Header:
    """Read the primary header of a raw frame, which holds the pointing and the roll."""
    return fits.Header.fromfile(io.BytesIO(_read_bytes(name, 0, 20 * _FITS_BLOCK)))


def read_rows(name: str, offset: int, start: int = 0, stop: int = N_ROWS) -> np.ndarray:
    """Read detector rows from a raw frame.

    Parameters
    ----------
    name : str
        Frame name from `search_frames`.
    offset : int
        From `data_offset`. It is the same for all frames of a visit.
    start, stop : int
        Range of rows in the raw frame.

    Returns
    -------
    ndarray of int, shape (stop - start, 2200)
        Counts, including the bias.
    """
    content = _read_bytes(name, offset + start * _ROW_BYTES, offset + stop * _ROW_BYTES)
    # FITS stores unsigned 16-bit data as signed integers with an offset of 32768.
    return np.frombuffer(content, ">i2").reshape(-1, N_COLUMNS).astype(np.int32) + 32768


class _DropDefaultPort(urllib.request.HTTPRedirectHandler):
    """Follow the archive's redirects to signed storage links.

    The links spell out port 443, but their signature covers the host name alone. urllib would
    repeat the port in the Host header, and the storage server would reject the signature.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        newurl = newurl.replace(":443/", "/", 1)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_opener = urllib.request.build_opener(_DropDefaultPort)


def _read_bytes(name: str, start: int, stop: int) -> bytes:
    product = urllib.parse.quote(f"{name}_l1_.fits")
    request = urllib.request.Request(
        f"{ARCHIVE_URL}/retrieve_product?product_name={product}",
        headers={"Range": f"bytes={start}-{stop - 1}"},
    )
    for wait_s in (*_WAITS_S, None):
        try:
            with _opener.open(request, timeout=120) as response:
                content = response.read()
            break
        except urllib.error.HTTPError:
            if wait_s is None:
                raise
            time.sleep(wait_s)
    if len(content) != stop - start:
        raise OSError(f"{product}: expected {stop - start} bytes, got {len(content)}")
    return content
