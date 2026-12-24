import numpy as np
import pytest

from wavefront_cortex.nircam import Calibration, WeakLensNetwork, WeakLensPair


@pytest.fixture(scope="session")
def network():
    """A monochromatic network with the shipped calibration, to keep tests quick."""
    return WeakLensNetwork(Calibration.nrca1(), n_wavelengths=1)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def wavefront(network):
    """A smooth 60 nm RMS wavefront with a different height on every segment."""
    rng = np.random.default_rng(7)
    pupil = network.pupil
    x, y = pupil.coordinate_m[None, :], pupil.coordinate_m[:, None]
    opd_nm = np.sin(1.7 * x + 0.4) * np.cos(1.3 * y)
    for label in np.unique(pupil.segments[pupil.mask]):
        opd_nm = opd_nm + rng.normal() * (pupil.segments == label)
    opd_nm = np.where(pupil.mask, opd_nm - opd_nm[pupil.mask].mean(), 0.0)
    return 60 * opd_nm / opd_nm[pupil.mask].std()


@pytest.fixture
def simulated_pair(network, wavefront):
    """Images of a bright star with Gaussian noise at a peak signal-to-noise near 130."""
    rng = np.random.default_rng(3)
    alignment = np.array([[0.3, -0.2, 150.0], [-0.1, 0.4, 150.0]])
    images = 1e7 * network.forward(wavefront, alignment).images
    errors = np.sqrt(images.clip(0) * images.max() / 130**2 + (images.max() / 1000) ** 2)
    noisy = images + errors * rng.normal(size=images.shape)
    return WeakLensPair(noisy, errors, np.zeros(images.shape, dtype=bool))
