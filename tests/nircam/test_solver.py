import numpy as np
import pytest

from wavefront_cortex.nircam import find_tilted_segment, retrieve
from wavefront_cortex.nircam.maps import remove_alignment, rms_difference, segment_interiors


def test_retrieval_recovers_a_known_wavefront(network, wavefront, simulated_pair):
    result = retrieve(simulated_pair, network, n_iterations=6, keep_history=True)
    # The wavefront map is flexible enough to absorb some noise, so an ideal fit ends a
    # little below one.
    assert np.all((result.chi2 > 0.8) & (result.chi2 < 1.0))
    assert rms_difference(result.opd_nm, wavefront, network.pupil) < 5.0
    assert len(result.history) == 7
    assert result.history[0].chi2.mean() > 50 * result.chi2.mean()


def test_masked_pixels_do_not_affect_the_fit(network, simulated_pair):
    held_out = simulated_pair.with_holdout(0.1)
    corrupted = held_out.images.copy()
    corrupted[held_out.masked] = 1e9
    options = {"n_iterations": 1, "n_cg_steps": 5}
    expected = retrieve(held_out, network, **options)
    actual = retrieve(
        type(held_out)(corrupted, held_out.errors, held_out.masked), network, **options
    )
    np.testing.assert_allclose(actual.opd_nm, expected.opd_nm)


def test_zero_margin_keeps_the_whole_mirror(network):
    whole = segment_interiors(network.pupil, margin=0)
    trimmed = segment_interiors(network.pupil, margin=2)
    assert 0 < trimmed.sum() < whole.sum() <= network.pupil.mask.sum()


def test_remove_alignment_removes_tilt_and_focus(network, wavefront):
    pupil = network.pupil
    region = segment_interiors(pupil)
    x, y = pupil.coordinate_m[None, :], pupil.coordinate_m[:, None]
    disturbed = wavefront + 5 + 20 * x - 13 * y + 8 * (x**2 + y**2)
    np.testing.assert_allclose(
        remove_alignment(disturbed, pupil, region)[region],
        remove_alignment(wavefront, pupil, region)[region],
        atol=1e-8,
    )


@pytest.mark.slow
def test_tilt_search_finds_a_moved_segment(network, wavefront, simulated_pair):
    pupil = network.pupil
    moved = pupil.segments == 12
    x = np.broadcast_to(pupil.coordinate_m[None, :], moved.shape)
    offset = x - x[moved].mean()
    tilted = wavefront + moved * 1500 * offset / np.abs(offset[moved]).max()
    images = 1e7 * network.forward(tilted, np.zeros((2, 3))).images
    pair = type(simulated_pair)(images, simulated_pair.errors, simulated_pair.masked)

    flat_start = retrieve(pair, network, n_iterations=6)
    start = find_tilted_segment(pair, network)
    searched = retrieve(pair, network, n_iterations=6, initial_opd_nm=start)
    assert searched.chi2.sum() < flat_start.chi2.sum()
    assert rms_difference(searched.opd_nm, tilted, pupil) < 10.0
