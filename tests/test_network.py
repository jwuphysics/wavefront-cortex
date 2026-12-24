import numpy as np
import pytest

from wavefront_cortex.nircam import Calibration, WeakLensNetwork
from wavefront_cortex.nircam.network import _spread_charge

ALIGNMENT = np.array([[0.3, -0.2, 100.0], [-0.4, 0.1, -80.0]])


@pytest.mark.parametrize(
    ("forward", "backward"),
    [
        ("opd_to_images", "images_to_opd"),
        ("amplitude_to_images", "images_to_amplitude"),
    ],
)
def test_backward_pass_is_adjoint(network, wavefront, rng, forward, backward):
    state = network.forward(wavefront, ALIGNMENT)
    change = rng.normal(size=wavefront.shape) * network.pupil.mask
    images = rng.normal(size=state.images.shape)
    through_images = np.sum(getattr(network, forward)(state, change) * images)
    through_mirror = np.sum(change * getattr(network, backward)(state, images))
    assert through_images == pytest.approx(through_mirror, rel=1e-10)


def test_linearized_pass_matches_finite_difference(wavefront, rng):
    # Charge spreading is left out of the linearized pass on purpose, so it is turned off.
    network = WeakLensNetwork(n_wavelengths=1)
    state = network.forward(wavefront, ALIGNMENT)
    change = rng.normal(size=wavefront.shape) * network.pupil.mask
    step = 1e-3
    above = network.forward(wavefront + step * change, ALIGNMENT).images
    below = network.forward(wavefront - step * change, ALIGNMENT).images
    expected = (above - below) / (2 * step)
    actual = network.opd_to_images(state, change)
    np.testing.assert_allclose(actual, expected, atol=1e-6 * np.abs(expected).max())


def test_opposite_shears_rotate_the_image(wavefront):
    angle = np.radians(1.0)
    shear = 100 * np.tan(angle) * np.array([1.0, -1.0])
    straight = WeakLensNetwork(n_wavelengths=1).forward(wavefront, np.zeros((2, 3))).images[0]
    turned = (
        WeakLensNetwork(Calibration(shear_percent=shear), n_wavelengths=1)
        .forward(wavefront, np.zeros((2, 3)))
        .images[0]
    )

    axis = np.arange(128) - 63.5
    x, y = np.meshgrid(axis, axis)
    change = turned - straight
    gradient_y, gradient_x = np.gradient(straight)
    rotation = x * gradient_y - y * gradient_x
    inner = np.s_[8:-8, 8:-8]
    fitted = np.sum(change[inner] * rotation[inner]) / np.sum(rotation[inner] ** 2)
    # First-order estimate from pixel-sized gradients, so only the size is tested.
    assert abs(fitted) == pytest.approx(angle, rel=0.3)


def test_charge_spreading_conserves_flux(rng):
    image = rng.random((32, 32))
    spread = _spread_charge(image, 0.5)
    assert spread.sum() == pytest.approx(image.sum())
    assert spread.std() < image.std()


def test_lens_basis_has_unit_rms(network):
    values = network.lens_basis[:, network.pupil.mask]
    np.testing.assert_allclose(values.std(axis=1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(values.mean(axis=1), 0.0, atol=1e-10)


@pytest.mark.slow
def test_forward_pass_matches_camino(wavefront):
    """Compare with camino's optics on its finer pupil grid."""
    import dLux.utils as dlu
    import jax
    import jax.numpy as jnp
    from astropy.io import fits
    from camino.fitting import NIRCamFresnelOptics

    from wavefront_cortex.nircam.instrument import pupil_path

    jax.config.update("jax_enable_x64", True)
    transmission = (np.asarray(fits.getdata(pupil_path()), dtype=float) >= 256).astype(float)
    optics = NIRCamFresnelOptics(
        jnp.asarray(transmission),
        defocus=4.3e7,
        opd=jnp.asarray(np.kron(wavefront, np.ones((4, 4))) * 1e-9),
        wf_npixels=1024,
        psf_npixels=160,
        oversample=4,
        orientation="output_flip",
    )
    network = WeakLensNetwork(n_wavelengths=1)
    fine = optics.propagate(network.wavelengths_m, return_psf=True).data
    expected = np.asarray(dlu.downsample(fine, 4, mean=False))[16:-16, 16:-16]
    actual = network.forward(wavefront, np.zeros((2, 3))).images[0]

    # The grids treat segment edges differently, which changes the images by about 1%.
    difference = actual / actual.sum() - expected / expected.sum()
    assert difference.std() < 0.02 * (expected / expected.sum()).std()
