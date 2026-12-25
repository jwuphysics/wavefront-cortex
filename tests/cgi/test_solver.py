from dataclasses import replace

import numpy as np
import pytest

from wavefront_cortex.cgi import (
    CgiCalibration,
    CgiNetwork,
    PupilField,
    StarImage,
    read_field,
    retrieve,
    trace_aperture,
    write_field,
)
from wavefront_cortex.cgi.data import FIT_PX, READ_NOISE_E
from wavefront_cortex.cgi.instrument import LENSES
from wavefront_cortex.cgi.linear import LinearProblem, fit_flux, low_order_maps
from wavefront_cortex.cgi.maps import remove_pointing
from wavefront_cortex.cgi.solver import INSTRUMENT_TERMS, POLISHED, FieldFit

FLUX_E = 13000


def _open_fraction(size, scale_px):
    """Fraction of each pixel inside an aperture with a central obscuration and a strut."""
    fine = (np.arange(4 * size) + 0.5) / 4 - size / 2
    rows, columns = np.meshgrid(fine, fine, indexing="ij")
    distance = np.hypot(rows, columns) / scale_px
    is_open = (distance < 1) & (distance > 0.3) & ~((np.abs(rows) < 4) & (columns > 0))
    return is_open.reshape(size, 4, size, 4).mean(axis=(1, 3))


@pytest.fixture(scope="module")
def cgi_network():
    electrons = FLUX_E * _open_fraction(FIT_PX["PUPIL"], 149.5)
    bad = np.zeros(electrons.shape, dtype=bool)
    image = StarImage("PUPIL", electrons, electrons + READ_NOISE_E**2, bad, (350, 360))
    # Perfect lenses keep these tests fast. The lens maps have their own tests.
    return CgiNetwork(
        trace_aperture(image), [image], replace(CgiCalibration(), lens_maps=None)
    )


@pytest.fixture(scope="module")
def truth(cgi_network):
    """A 25 nm wavefront, 3% amplitude ripples, and faint light in the central shadow."""
    rng = np.random.default_rng(5)
    aperture = cgi_network.aperture
    rows, columns = cgi_network.row_radii, cgi_network.column_radii
    wavefront, amplitude = np.zeros_like(rows), np.zeros_like(rows)
    for scale, target in ((25.0, wavefront), (0.03, amplitude)):
        for _ in range(12):
            frequency = rng.uniform(-40, 40, 2)
            phase = np.pi * (frequency[0] * rows + frequency[1] * columns)
            target += scale / 6**0.5 * np.sin(phase + rng.uniform(0, 6))
    is_open = aperture.is_open
    glow = 0.05 * np.cos(60 * rows) * (np.hypot(rows, columns) < 0.2)
    return PupilField(
        wavefront_nm=(wavefront * is_open).astype("f4"),
        amplitude=np.where(is_open, amplitude, glow).astype("f4"),
        star_px=rng.normal(0, 0.5, (4, 2)),
        jitter_px2=0.1,
    )


@pytest.fixture(scope="module")
def star_images(cgi_network, truth):
    rng = np.random.default_rng(6)
    images = []
    for lens in LENSES:
        model = cgi_network.predict(lens, truth)
        electrons = model * FLUX_E / np.percentile(model, 90)
        variance = (electrons + READ_NOISE_E**2) / 3
        noisy = electrons + rng.normal(size=model.shape) * np.sqrt(variance)
        origin = (350, 360) if lens == "PUPIL" else (0, 0)
        images.append(StarImage(lens, noisy, variance, np.zeros(model.shape, bool), origin))
    return images


def test_gradient_matches_the_objective(cgi_network, star_images, truth, rng):
    fit = FieldFit(
        star_images, cgi_network, replace(truth, wavefront_nm=0.8 * truth.wavefront_nm)
    )
    problem = LinearProblem(fit, POLISHED, terms=INSTRUMENT_TERMS)
    shape = truth.amplitude.shape
    maps = [rng.normal(0, 1, shape).astype("f4"), rng.normal(0, 0.01, shape).astype("f4")]
    small = np.array(
        [0.01 if label[0] in ("star", "instrument") else 0 for label in problem.labels]
    )
    start, network = fit.field, fit.network
    values = []
    for fraction in (0.02, -0.02):
        fit.field = problem.moved_field(start, maps, small, fraction)
        fit.network = network.with_calibration(
            problem.moved_calibration(network.calibration, small, fraction)
        )
        values.append(problem.objective())
    actual = (values[0] - values[1]) / 0.04
    assert problem.slope(maps, small) == pytest.approx(actual, rel=0.05)


def test_low_orders_are_orthonormal(cgi_network):
    is_open = cgi_network.aperture.is_open
    shapes = np.array(low_order_maps(cgi_network.aperture.radii, is_open))
    products = shapes[:, is_open] @ shapes[:, is_open].T / is_open.sum()
    np.testing.assert_allclose(products, np.eye(len(shapes)), atol=1e-3)
    assert not shapes[:, ~is_open].any()


def test_light_spread_over_the_detector_is_not_hidden(cgi_network, star_images, truth):
    image = star_images[1]
    model = cgi_network.predict(image.lens, truth)
    _, residual = fit_flux(image, model)
    assert np.mean(residual**2) == pytest.approx(1, abs=0.05)
    _, residual = fit_flux(image, model + 0.02 * model.max())
    assert np.mean(residual**2) > 5


def test_remove_pointing_keeps_the_rest(cgi_network, truth):
    aperture = cgi_network.aperture
    rows, columns = cgi_network.row_radii, cgi_network.column_radii
    disturbed = truth.wavefront_nm + 7 + 20 * rows - 13 * columns + 8 * (rows**2 + columns**2)
    region = aperture.interior
    np.testing.assert_allclose(
        remove_pointing(disturbed, aperture.radii, region)[region],
        remove_pointing(truth.wavefront_nm, aperture.radii, region)[region],
        atol=1e-4,
    )


def test_field_survives_a_round_trip(tmp_path, cgi_network, truth):
    path = tmp_path / "field.fits"
    write_field(
        path, truth, cgi_network.aperture, np.arange(5.0), visitid="0116101004001001001"
    )
    field, aperture, header = read_field(path)
    np.testing.assert_array_equal(field.wavefront_nm, truth.wavefront_nm)
    np.testing.assert_allclose(field.star_px, truth.star_px)
    np.testing.assert_array_equal(aperture.is_open, cgi_network.aperture.is_open)
    assert header["VISITID"] == "0116101004001001001"
    assert header["CHI2_3"] == 3


def test_calibration_puts_the_defocus_lenses_level_with_the_imaging_lens():
    # The prescription has these lenses 2 mm farther from the detector.
    assert CgiCalibration.ideal().detector_shift_mm == 0
    assert CgiCalibration().detector_shift_mm == pytest.approx(-2, abs=0.05)


@pytest.mark.slow
def test_retrieval_recovers_a_known_field(cgi_network, star_images, truth):
    result = retrieve(star_images, cgi_network)
    aperture = cgi_network.aperture
    region = aperture.interior
    error = remove_pointing(
        result.field.wavefront_nm - truth.wavefront_nm, aperture.radii, region
    )
    # The fit absorbs much of the noise, because the field has about one unknown per pixel.
    assert (result.chi2 < 1.1).all()

    size = len(error)
    frequency = np.fft.fftfreq(size, 1 / size) / 1.144
    low = np.hypot(frequency[:, None], frequency[None, :]) < 46
    smooth = np.fft.ifft2(np.fft.fft2(np.where(region, error, 0)) * low).real
    assert smooth[region].std() < 1.5

    rows, columns = cgi_network.row_radii, cgi_network.column_radii
    center = np.hypot(rows, columns) < 0.2
    glow = np.fft.ifft2(np.fft.fft2(np.where(center, result.field.amplitude, 0)) * low).real
    assert np.corrcoef(glow[center], truth.amplitude[center])[0, 1] > 0.8


@pytest.mark.slow
def test_dark_shadows_fit_worse(cgi_network, star_images):
    schedule = ((POLISHED, 6, 25),)
    free = retrieve(star_images, cgi_network, schedule=schedule)
    dark = retrieve(star_images, cgi_network, schedule=schedule, dark_shadows=True)
    assert not dark.field.amplitude[~cgi_network.aperture.is_open].any()
    assert dark.chi2[1:].mean() > free.chi2[1:].mean()
