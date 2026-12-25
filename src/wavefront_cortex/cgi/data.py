"""Download and reduce CGI phase-retrieval images.

The reduction follows corgidrp, CGI's public pipeline, for frames without EM gain: bias,
nonlinearity, gain, frame-transfer smear, and the fixed pattern of the detector.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack
from scipy import fft
from scipy.ndimage import gaussian_filter
from scipy.signal import lfilter

from .archive import data_offset, read_rows, search_frames
from .instrument import DEFOCUS_LENSES, LENSES

logger = logging.getLogger(__name__)

CUTOUT_PX = {"PUPIL": 336, "DEFOCUS1": 296, "DEFOCUS2": 256, "DEFOCUS3": 224, "DEFOCUS4": 216}
"""Width saved for each lens. The fits use the middle `FIT_PX`."""

FIT_PX = {"PUPIL": 320, "DEFOCUS1": 272, "DEFOCUS2": 240, "DEFOCUS3": 208, "DEFOCUS4": 208}

N_EXPOSURES = 3
FRAMES_PER_EXPOSURE = {"PUPIL": 3} | dict.fromkeys(DEFOCUS_LENSES, 1)
"""Frames per exposure. Each mirror state has three exposures through every lens.

The archive does not group the nine pupil frames. Splitting them in three leaves the same
share of the pupil data for testing when an exposure is held out.
"""

READ_NOISE_E = 180.0
"""Standard deviation in electrons, from differences between frames of the pupil."""

GAIN_E_PER_DN = 8.7
ROW_TRANSFER_S = 223.5e-6
SATURATION_E = 78000.0

DARK_PATH = Path(__file__).with_name("dark.fits")
DARK_AREA = (slice(320, 704), slice(320, 720))
"""Rows and columns of the image that the dark covers."""

_DARK_VISIT = "0110001002002001001"

# Where the image and the bias pixels lie in a raw frame.
_FIRST_ROW, _FIRST_COLUMN, _IMAGE_SIZE = 13, 1088, 1024
_PRESCAN = slice(800, 1000)

# Unity-gain column of corgidrp's default nonlinearity table (2024 March 22).
_COUNTS_DN = np.array(
    [800, 850, 900, 950, 1000, 1100, 1200, 1300, 1400, 1600]
    + [2000, 2400, 2800, 3200, 3600, 4000, 5000, 6500, 8000, 9000]
)
_NONLINEARITY = np.array(
    [1.01232, 1.01041, 1.00851, 1.00662, 1.00474, 1.00383, 1.00296, 1.00208, 1.00121, 1.00033]
    + [1.00001, 0.99977, 0.99978, 0.99998, 1.00048, 1.00107, 1.00056, 1.00005, 1.0005, 1.00135]
)


@dataclass(frozen=True)
class StarImage:
    """Average of the frames taken through one lens in one mirror state.

    Attributes
    ----------
    lens : str
    data, variance : ndarray, shape (size, size)
        Electrons per frame, and the variance of that average.
    bad : ndarray of bool
        Pixels to ignore.
    origin : tuple of int
        Row and column of the first pixel on EXCAM.
    date : str
        Time of the first frame, in UTC.
    """

    lens: str
    data: np.ndarray
    variance: np.ndarray
    bad: np.ndarray
    origin: tuple[int, int]
    date: str = ""

    @property
    def size(self) -> int:
        """Width of the image in pixels."""
        return len(self.data)

    @property
    def lit(self) -> np.ndarray:
        """Pixels brighter than 15% of the bright part of the image.

        Chi-squared is quoted for these, since the dark surroundings would dilute it.
        """
        return (self.data > 0.15 * np.percentile(self.data, 98)) & ~self.bad

    @property
    def inverse_error(self) -> np.ndarray:
        """One over the uncertainty, or zero for bad pixels."""
        return np.where(self.bad, 0, 1 / np.sqrt(self.variance)).astype(np.float32)


def find_visits(start: str, end: str) -> Table:
    """List the visits that contain defocused star images.

    Parameters
    ----------
    start, end : str
        Date range, for example ``"2026-10-01"``.

    Returns
    -------
    astropy.table.Table
        Columns ``visit``, ``date``, ``target``, ``pupil_mask``, and ``n_states``, in time
        order. A pupil mask other than OPEN is one of the shaped pupils.
    """
    dates = f"{start}..{end}"
    frames = vstack([search_frames(dpamname=lens, ftimeutc=dates) for lens in DEFOCUS_LENSES])
    # Some early frames were taken with the dark filter in, and show no star.
    frames = frames[frames["filter"] != "DARK"]
    rows = []
    for group in frames.group_by("visit").groups:
        n_states = int(np.sum(group["lens"] == DEFOCUS_LENSES[0])) // N_EXPOSURES
        first = group[np.argmin(group["date"])]
        rows.append(
            (
                first["visit"],
                first["date"][:19],
                first["target"],
                first["pupil_mask"],
                n_states,
            )
        )
    rows.sort(key=lambda row: row[1])
    return Table(rows=rows, names=("visit", "date", "target", "pupil_mask", "n_states"))


def fetch_visit(visit: str, directory: str | Path = "data", workers: int = 4) -> Path:
    """Download and reduce the phase-retrieval frames of one visit.

    Parameters
    ----------
    visit : str
        19-digit visit identifier.
    directory : str or Path
        Where to save the reduced cutouts. An existing file is reused.
    workers : int
        Simultaneous downloads. Keep this small, out of courtesy to a public archive.

    Returns
    -------
    Path
        FITS file with one cube of cutouts per lens, in electrons.
    """
    path = Path(directory) / f"cgi_{visit}.fits"
    if path.exists():
        return path
    dark = read_dark()
    frames = search_frames(visit_id=visit)
    frames = frames[frames["filter"] != "DARK"]
    hdus = fits.HDUList([fits.PrimaryHDU()])
    hdus[0].header["VISITID"] = visit
    for lens in LENSES:
        selected = frames[frames["lens"] == lens]
        cube, (row, column) = read_cutouts(selected, CUTOUT_PX[lens], dark, workers=workers)
        hdu = fits.ImageHDU(cube, name=lens)
        hdu.header["BUNIT"] = "electron"
        hdu.header["ROW0"], hdu.header["COLUMN0"] = row, column
        hdu.header["DATE-OBS"] = selected["date"][0][:23]
        hdus.append(hdu)
        logger.info("%s: %d frames through %s", visit, len(selected), lens)
    path.parent.mkdir(parents=True, exist_ok=True)
    hdus.writeto(path)
    return path


def read_dark() -> np.ndarray:
    """Read the fixed pattern of the detector that comes with the package.

    The pattern has a standard deviation of 66 electrons, a third of the read noise of one
    frame. It is the same in every frame, so averaging star images does not reduce it.

    Returns
    -------
    ndarray of float32, shape (1024, 1024)
        Electrons per frame, or NaN outside the area that phase retrieval uses.
    """
    dark = np.full((_IMAGE_SIZE, _IMAGE_SIZE), np.nan, dtype=np.float32)
    dark[DARK_AREA] = fits.getdata(DARK_PATH)
    return dark


def average_darks(n_frames: int = 200, workers: int = 4) -> np.ndarray:
    """Measure the fixed pattern from dark frames in the archive.

    Program 1100, pass 1 has 150 dark frames without EM gain at each of five exposure times.
    The pattern has the same strength in all of them, and in star images from October to
    December.

    Parameters
    ----------
    n_frames : int
        Frames to average. The default leaves an error of 13 electrons per pixel, and downloads
        340 MB.
    workers : int
        Simultaneous downloads.

    Returns
    -------
    ndarray of float32
        Electrons per frame in `DARK_AREA`.
    """
    frames = search_frames(visit_id=_DARK_VISIT, cfamname="DARK")
    frames = frames[(frames["em_gain"] == 1) & (frames["exposure_s"] > 0)]
    frames = frames[:: max(len(frames) // n_frames, 1)][:n_frames]
    offset = data_offset(frames["name"][0])
    rows, columns = DARK_AREA

    def read(frame):
        raw = read_rows(frame["name"], offset, rows.start + _FIRST_ROW, rows.stop + _FIRST_ROW)
        return reduce_rows(raw, np.inf)[:, columns]

    with ThreadPoolExecutor(workers) as pool:
        cube = np.stack(list(pool.map(read, frames)))
    is_hit = np.abs(cube - np.median(cube, axis=0)) > 5 * READ_NOISE_E
    return np.mean(cube, axis=0, where=~is_hit).astype(np.float32)


def read_cutouts(
    frames: Table,
    size: int,
    dark: np.ndarray | None = None,
    *,
    compact: bool = False,
    origin: tuple[int, int] | None = None,
    workers: int = 4,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Read and reduce the part of each frame around the star.

    Parameters
    ----------
    frames : astropy.table.Table
        Frames of one visit from `wavefront_cortex.cgi.archive.search_frames`. They are cut
        out at the same place, found on the first frame.
    size : int
        Width of the cutouts.
    dark : ndarray, optional
        Fixed pattern to subtract, from `read_dark`. It is for frames without EM gain.
    compact : bool
        Set to True for an image in focus, which covers only a few pixels.
    origin : tuple of int, optional
        Row and column of the first pixel on EXCAM. Set it to cut out the same pixels in
        several visits, instead of the pixels around the star.
    workers : int
        Simultaneous downloads.

    Returns
    -------
    cube : ndarray of float32, shape (n_frames, size, size)
        Electrons per frame.
    origin : tuple of int
        Row and column of the first pixel on EXCAM.
    """
    offset = data_offset(frames["name"][0])

    def read(frame, top, left, height, width):
        # Extra rows above the cutout hold the light that smears into it.
        margin = min(10, top + _FIRST_ROW)
        start = top + _FIRST_ROW - margin
        raw = read_rows(frame["name"], offset, start, start + margin + height)
        reduced = reduce_rows(raw, frame["exposure_s"], frame["em_gain"])
        return reduced[margin:, left : left + width]

    if origin is None:
        # A cosmic ray can outshine a star in focus, but it does not appear in the next frame.
        whole = (0, 0, _IMAGE_SIZE, _IMAGE_SIZE)
        first = [read(frame, *whole) for frame in frames[: 1 + compact]]
        row, column = _locate_star(np.min(first, axis=0), compact)
        origin = round(row) - size // 2, round(column) - size // 2
    top, left = origin
    with ThreadPoolExecutor(workers) as pool:
        cube = np.stack(list(pool.map(lambda f: read(f, top, left, size, size), frames)))
    if dark is not None:
        cube -= dark[top : top + size, left : left + size]
    return cube, (top, left)


def read_state(
    path: str | Path, state: int, exposures: Sequence[int] = range(N_EXPOSURES)
) -> list[StarImage]:
    """Average the frames of one mirror state.

    Parameters
    ----------
    path : str or Path
        File saved by `fetch_visit`.
    state : int
        Position of the state in the visit. Visits with two or three states start with a grid
        of DM1 pokes, followed by the flat state and then DM2 pokes.
    exposures : sequence of int
        Exposures to average. Leaving one out gives independent data to test a fit against.

    Returns
    -------
    list of StarImage
        One image per lens, in the order of `LENSES`.
    """
    images = []
    with fits.open(path) as hdus:
        for lens in LENSES:
            per_exposure = FRAMES_PER_EXPOSURE[lens]
            n_frames = N_EXPOSURES * per_exposure
            cube = hdus[lens].data[state * n_frames : (state + 1) * n_frames].astype(float)
            selected = [e * per_exposure + i for e in exposures for i in range(per_exposure)]
            header = hdus[lens].header
            trim = (CUTOUT_PX[lens] - FIT_PX[lens]) // 2
            origin = (header["ROW0"] + trim, header["COLUMN0"] + trim)
            images.append(
                average_frames(cube, lens, origin, trim, header["DATE-OBS"], selected)
            )
    return images


def find_unpoked_state(path: str | Path) -> int:
    """Return the position of the mirror state without test pokes in a file."""
    with fits.open(path) as hdus:
        n_states = len(hdus[DEFOCUS_LENSES[0]].data) // N_EXPOSURES
    return min(n_states - 1, 1)


def average_frames(
    cube: np.ndarray,
    lens: str,
    origin: tuple[int, int],
    trim: int = 0,
    date: str = "",
    selected: Sequence[int] | None = None,
) -> StarImage:
    """Register and average frames, leaving out cosmic rays.

    Parameters
    ----------
    cube : ndarray, shape (n_frames, n, n)
        Frames in electrons.
    lens : str
    origin : tuple of int
        Position on EXCAM of the first pixel that is kept.
    trim : int
        Pixels to drop on every side after registration.
    date : str
    selected : sequence of int, optional
        Frames to average. The others only help to identify cosmic rays. The default is to
        average all frames.

    Returns
    -------
    StarImage
    """
    n_frames = len(cube)
    selected = list(range(n_frames)) if selected is None else list(selected)
    missing = ~np.isfinite(cube)
    cube = np.where(missing, np.nanmedian(cube, axis=0), cube)
    cube = np.nan_to_num(cube)
    median = np.median(cube, axis=0)

    # The star drifts by up to a few pixels between frames. The pupil image does not move.
    offsets = np.zeros((n_frames, 2))
    if lens != "PUPIL":
        bright = median > 0.15 * np.percentile(median, 98)
        first = cube[selected[0]]
        for index in range(n_frames):
            offset = _measure_offset(first, cube[index], bright)
            if index != selected[0] and np.hypot(*offset) > 0.04:
                offsets[index] = offset

    # Cosmic rays have to go before a frame is shifted by a fraction of a pixel, which would
    # spread each hit along its row and column. Whole-pixel shifts are enough to find them.
    # They only add charge, so just the brighter frame of a pair is suspect.
    noise = np.sqrt(np.maximum(median, 0) + READ_NOISE_E**2)
    limit = 6 * np.hypot(noise, 0.15 * np.hypot(*np.gradient(median)))
    is_hit, clean = missing.copy(), cube.copy()
    for index in range(n_frames if n_frames > 1 else 0):
        others = [
            _roll(cube[other], offsets[index] - offsets[other])
            for other in range(n_frames)
            if other != index
        ]
        expected = np.median(others, axis=0)
        is_hit[index] |= cube[index] - expected > limit
        clean[index] = np.where(is_hit[index], expected, cube[index])

    registered = [
        shift_image(clean[index], -offsets[index]) if offsets[index].any() else clean[index]
        for index in selected
    ]
    mean = np.mean(registered, axis=0)
    lost = [_roll(is_hit[index], -offsets[index]) for index in selected]
    n_good = len(selected) - np.sum(lost, axis=0)
    bad = (n_good == 0) | (median > SATURATION_E)
    keep = slice(trim, len(median) - trim)
    return StarImage(
        lens=lens,
        data=np.where(bad, 0, mean)[keep, keep],
        variance=((np.maximum(mean, 0) + READ_NOISE_E**2) / np.maximum(n_good, 1))[keep, keep],
        bad=bad[keep, keep],
        origin=origin,
        date=date,
    )


def reduce_rows(raw_dn: np.ndarray, exposure_s: float, em_gain: float = 1.0) -> np.ndarray:
    """Convert raw detector rows to electrons in the 1024 image columns.

    Parameters
    ----------
    raw_dn : ndarray, shape (n_rows, 2200)
    exposure_s : float
    em_gain : float
        Commanded gain of the electron-multiplying register. The nonlinearity correction is
        for a gain of one, and is left out for other values.

    Returns
    -------
    ndarray of float32, shape (n_rows, 1024)
    """
    counts = raw_dn.astype(np.float32)
    counts = counts - np.median(counts[:, _PRESCAN], axis=1)[:, None]
    counts = counts[:, _FIRST_COLUMN : _FIRST_COLUMN + _IMAGE_SIZE]
    if em_gain == 1:
        counts = counts * np.interp(counts, _COUNTS_DN, _NONLINEARITY)
    electrons = counts * GAIN_E_PER_DN / em_gain
    # EXCAM has no shutter. Each row keeps collecting light as it is shifted past the star.
    ratio = ROW_TRANSFER_S / exposure_s
    smear = lfilter([ratio / (1 + ratio)], [1, -1 / (1 + ratio)], electrons, axis=0)
    return (electrons - smear).astype(np.float32)


def shift_image(image: np.ndarray, offset_px: np.ndarray) -> np.ndarray:
    """Shift a square image by a fraction of a pixel in Fourier space."""
    size = len(image)
    rows, columns = fft.fftfreq(size), fft.rfftfreq(size)
    phase = rows[:, None] * offset_px[0] + columns[None, :] * offset_px[1]
    return fft.irfft2(fft.rfft2(image) * np.exp(-2j * np.pi * phase), (size, size))


def _roll(image: np.ndarray, offset_px: np.ndarray) -> np.ndarray:
    return np.roll(image, np.round(offset_px).astype(int), axis=(0, 1))


def _measure_offset(
    reference: np.ndarray, image: np.ndarray, bright: np.ndarray
) -> np.ndarray:
    smooth = gaussian_filter(reference, 1.0)
    slope_rows, slope_columns = np.gradient(smooth)
    design = np.stack([slope_rows[bright], slope_columns[bright], smooth[bright]], axis=1)
    offset = np.zeros(2)
    for _ in range(4):
        change = gaussian_filter(shift_image(image, -offset), 1.0) - smooth
        offset -= np.linalg.lstsq(design, change[bright], rcond=None)[0][:2]
    return offset


def _locate_star(image: np.ndarray, compact: bool = False) -> tuple[float, float]:
    """Return the centroid of the bright pixels, after binning by eight."""
    binned = image[:1008, :1008].reshape(126, 8, 126, 8).mean(axis=(1, 3))
    bright = binned > 0.25 * (binned.max() if compact else np.percentile(binned, 99.5))
    rows, columns = np.nonzero(bright)
    row, column = np.average([rows, columns], axis=1, weights=binned[bright]) * 8 + 3.5
    return row, column
