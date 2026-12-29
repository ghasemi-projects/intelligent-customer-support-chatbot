import numpy as np

from customer_support.advanced_oos import energy, optimal, similarity


def test_energy_stability_and_direction():
    x = np.array([[1000, 1000], [-1000, -1000]])
    np.testing.assert_allclose(energy(x), [-1000 - np.log(2), 1000 - np.log(2)])
    assert energy(x)[1] > energy(x)[0]


def test_top_ten_cosine_and_order():
    index = np.vstack([np.tile([1.0, 0.0], (9, 1)), [0.0, 1.0], [-1.0, 0.0]])
    for reference in (index, index[::-1]):
        assert similarity(reference, np.array([1.0, 0.0])) == 0.9


def test_unbounded_threshold_is_reproducible():
    scores = np.array([-5.0, -4.0] + [3.0] * 9 + [-7.0, -4.0])
    positive = np.arange(13) >= 11
    for order in (slice(None), slice(None, None, -1)):
        stats = optimal(scores[order], positive[order], ~positive[order])
        assert stats["threshold"] == np.nextafter(-7.0, np.inf)
        assert stats["acceptance"] == 1
        assert stats["tp"] == 1
