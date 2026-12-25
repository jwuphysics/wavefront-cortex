import numpy as np
import pytest

from wavefront_cortex.cgi.readout import (
    DELAYED_FRACTIONS,
    delay_weights,
    delayed_fraction,
    undo_delay,
)


def test_delayed_fraction_follows_the_date():
    (_, before), (start, after) = DELAYED_FRACTIONS
    assert delayed_fraction("2026-10-22T12:55:14") == before
    assert delayed_fraction(start) == after
    assert delayed_fraction("2026-12-22T00:00:00") == after
    assert delayed_fraction("") == after


def test_delayed_charge_goes_to_higher_columns_and_is_conserved():
    image = np.zeros((3, 60))
    image[1, 20] = 1000.0
    delayed = image @ delay_weights(60, 0.1).T
    assert delayed[1, 20] == pytest.approx(900)
    assert delayed[1, 21:].sum() == pytest.approx(100, rel=1e-4)
    assert not delayed[:, :20].any()
    assert not delayed[[0, 2]].any()
    # The mean delay of an exponential tail that starts in the next pixel.
    lag = np.arange(60) - 20
    mean = np.sum(delayed[1, 21:] * lag[21:]) / delayed[1, 21:].sum()
    assert mean == pytest.approx(1 / (1 - np.exp(-1 / 2.5)), rel=1e-3)


def test_undoing_the_delay_restores_the_image(rng):
    image = rng.uniform(0, 1000, (20, 50))
    image[:, :5] = 0
    delayed = image @ delay_weights(50, 0.12).T.astype(float)
    np.testing.assert_allclose(undo_delay(delayed, 0.12), image, atol=0.01)
