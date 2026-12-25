import io
import urllib.error
import urllib.request

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

from wavefront_cortex.cgi import archive, data


def _raw_rows(electrons, exposure_s, bias_dn=1500.0):
    """Turn an image into raw counts, with the smear from the frame transfer."""
    ratio = data.ROW_TRANSFER_S / exposure_s
    smeared = electrons + ratio * np.cumsum(electrons, axis=0)
    counts = np.full((len(electrons), 2200), bias_dn)
    counts[:, 1088 : 1088 + 1024] += smeared / data.GAIN_E_PER_DN
    return counts


def test_reduction_recovers_the_image():
    rows, columns = np.indices((200, 1024))
    electrons = 2e4 * np.exp(-((rows - 100) ** 2 + (columns - 500) ** 2) / (2 * 20.0**2))
    reduced = data.reduce_rows(_raw_rows(electrons, exposure_s=3.0), 3.0)
    # The detector's nonlinearity correction is at most 1.3%.
    np.testing.assert_allclose(reduced, electrons, atol=0.014 * electrons.max())
    # Below the star, light that arrived during the frame transfer would add 75 electrons.
    assert np.abs(reduced - electrons)[170:, 480:520].max() < 2


@pytest.fixture
def pattern(rng):
    """Fixed pattern of the detector, in electrons."""
    return rng.normal(0, 66, (1024, 1024))


@pytest.fixture
def fake_archive(monkeypatch, pattern):
    """Serve frames with a star and the fixed pattern, instead of the real archive."""
    rows, columns = np.indices((1024, 1024))
    star = 9000 * (np.hypot(rows - 500, columns - 520) < 60)

    def read_rows(name, _, start, stop):
        light = star if name == "star" else 0 * star
        frame = np.full((1200, 2200), 1500.0)
        frame[13 : 13 + 1024, 1088 : 1088 + 1024] += (light + pattern) / 8.7
        return frame[start:stop]

    monkeypatch.setattr(data, "read_rows", read_rows)
    monkeypatch.setattr(data, "data_offset", lambda _: 0)
    monkeypatch.setattr(data, "search_frames", lambda **_: _frames("dark", 6))


def _frames(name, number):
    return Table(
        {"name": [name] * number, "exposure_s": [1e6] * number, "em_gain": [1.0] * number}
    )


@pytest.mark.usefixtures("fake_archive")
def test_dark_removes_the_fixed_pattern(monkeypatch, pattern, tmp_path):
    average = data.average_darks(n_frames=6)
    # The nonlinearity correction changes the pattern by up to 1.3%.
    np.testing.assert_allclose(average, pattern[data.DARK_AREA], atol=5)

    monkeypatch.setattr(data, "DARK_PATH", tmp_path / "dark.fits")
    fits.writeto(data.DARK_PATH, average)
    dark = data.read_dark()
    cube, (row, column) = data.read_cutouts(_frames("star", 3), 200, dark)
    assert (row, column) == pytest.approx((400, 420), abs=2)
    corner = cube[:, :20, :20]
    assert corner.std() < 5
    assert np.median(cube[:, 90:110, 90:110]) == pytest.approx(9000, rel=0.02)


@pytest.mark.usefixtures("fake_archive")
def test_cutouts_can_start_at_a_given_pixel():
    frames = _frames("star", 2)
    centered, (row, column) = data.read_cutouts(frames, 200)
    shifted, origin = data.read_cutouts(frames, 180, origin=(row + 10, column + 20))
    assert origin == (row + 10, column + 20)
    np.testing.assert_allclose(shifted, centered[:, 10:190, 20:200], atol=1e-2)


def test_shipped_dark_covers_every_cutout():
    dark = data.read_dark()
    largest = data.CUTOUT_PX["PUPIL"] // 2
    middle = data._IMAGE_SIZE // 2
    area = slice(middle - largest, middle + largest)
    assert np.isfinite(dark[area, area]).all()
    assert dark[area, area].std() == pytest.approx(66, abs=5)


def _star(size=80, center=(0.0, 0.0), width=9.0):
    rows, columns = np.indices((size, size)) - (size - 1) / 2
    ring = np.hypot(rows - center[0], columns - center[1])
    return 1e4 * np.exp(-((ring - 20) ** 2) / (2 * width**2))


def test_averaging_registers_frames_and_rejects_cosmic_rays():
    offsets = [(0.0, 0.0), (1.3, -0.6), (-0.4, 0.9)]
    cube = np.array([_star(center=offset) for offset in offsets])
    cube[1, 30, 30] += 3e4
    image = data.average_frames(cube, "DEFOCUS1", (0, 0), trim=8)
    np.testing.assert_allclose(image.data, _star()[8:-8, 8:-8], atol=60)
    assert image.size == 64
    assert not image.bad.any()


def test_cosmic_rays_are_found_in_a_single_exposure():
    cube = np.array([_star(), _star(center=(0.7, 0.2)), _star()])
    cube[2, 30, 30] += 3e4
    image = data.average_frames(cube, "DEFOCUS1", (0, 0), selected=[2])
    assert image.bad.sum() == 1
    assert image.bad[30, 30]


def test_saturated_and_missing_pixels_are_marked():
    cube = np.array([_star(), _star(), _star()])
    cube[:, 40, 40] = 2 * data.SATURATION_E
    cube[0, 10, 10] = np.nan
    image = data.average_frames(cube, "PUPIL", (0, 0))
    assert image.inverse_error[40, 40] == 0
    # A pixel missing from one frame is averaged over the other two.
    assert image.data[10, 10] == pytest.approx(_star()[10, 10])
    assert image.variance[10, 10] == pytest.approx(1.5 * image.variance[10, 69], rel=1e-3)
    assert np.isfinite(image.data).all()


@pytest.fixture
def visit_file(tmp_path):
    """Two mirror states whose frames differ only in brightness."""
    hdus = fits.HDUList([fits.PrimaryHDU()])
    for lens in data.LENSES:
        size = data.CUTOUT_PX[lens]
        n_frames = 2 * data.N_EXPOSURES * data.FRAMES_PER_EXPOSURE[lens]
        levels = np.arange(n_frames, dtype="f4")[:, None, None]
        cube = (1000 + 10 * levels) * np.ones((1, size, size), "f4")
        hdu = fits.ImageHDU(cube, name=lens)
        hdu.header["ROW0"], hdu.header["COLUMN0"] = 300, 400
        hdu.header["DATE-OBS"] = "2026-12-07T05:27:25"
        hdus.append(hdu)
    path = tmp_path / "cgi_visit.fits"
    hdus.writeto(path)
    return path


def test_read_state_selects_the_right_frames(visit_file):
    first = data.read_state(visit_file, 0)
    assert [image.lens for image in first] == list(data.LENSES)
    assert first[0].data.mean() == pytest.approx(1000 + 10 * np.mean(np.arange(9)))
    assert first[1].data.mean() == pytest.approx(1000 + 10 * np.mean([0, 1, 2]))
    second = data.read_state(visit_file, 1)
    assert second[1].data.mean() == pytest.approx(1000 + 10 * np.mean([3, 4, 5]))


def test_unpoked_state_comes_second(visit_file):
    assert data.find_unpoked_state(visit_file) == 1


def test_read_state_can_leave_an_exposure_out(visit_file):
    partial = data.read_state(visit_file, 1, exposures=(0, 1))
    assert partial[0].data.mean() == pytest.approx(1000 + 10 * np.mean(np.arange(9, 15)))
    assert partial[1].data.mean() == pytest.approx(1000 + 10 * np.mean([3, 4]))


def test_origin_follows_the_trimmed_cutout(visit_file):
    image = data.read_state(visit_file, 0)[1]
    trim = (data.CUTOUT_PX["DEFOCUS1"] - data.FIT_PX["DEFOCUS1"]) // 2
    assert image.origin == (300 + trim, 400 + trim)


def test_redirects_match_the_signed_host_name():
    request = urllib.request.Request(
        "https://archive.test/file", headers={"Range": "bytes=0-9"}
    )
    redirected = archive._DropDefaultPort().redirect_request(
        request, None, 307, "", {}, "https://storage.test:443/file?signature=x"
    )
    assert redirected.host == "storage.test"
    assert redirected.get_header("Range") == "bytes=0-9"


def test_header_ends_at_its_last_card(monkeypatch):
    primary = fits.PrimaryHDU()
    primary.header["PA_APER"] = -64.6
    buffer = io.BytesIO()
    fits.HDUList([primary, fits.ImageHDU(np.zeros((4, 4)))]).writeto(buffer)
    monkeypatch.setattr(archive, "_read_bytes", lambda *_: buffer.getvalue())
    header = archive.read_header("frame")
    assert header["PA_APER"] == -64.6
    assert "XTENSION" not in header


def test_reading_continues_after_a_false_error(monkeypatch):
    class Opener:
        answers = [404, 403, b"0123456789"]

        def open(self, request, **_):
            answer = self.answers.pop(0)
            if isinstance(answer, int):
                raise urllib.error.HTTPError(request.full_url, answer, "", {}, None)
            return io.BytesIO(answer)

    monkeypatch.setattr(archive, "_opener", Opener())
    monkeypatch.setattr(archive, "_WAITS_S", (0, 0))
    assert archive._read_bytes("frame", 0, 10) == b"0123456789"
