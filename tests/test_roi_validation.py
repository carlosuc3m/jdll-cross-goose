import numpy as np

from jdll_cross_goose.full_validation import membership_ap


def test_validation_counts_an_occluded_object():
    prediction = np.array([[1, 1, 0], [1, 1, 0]])
    visible = [0, 1, 3, 4]
    occluded = [1, 4]
    np.testing.assert_array_equal(membership_ap([visible, occluded], prediction), [.5, .5, .5])
    np.testing.assert_array_equal(membership_ap([visible], prediction), [1, 1, 1])
    np.testing.assert_array_equal(membership_ap([], prediction), [0, 0, 0])
    np.testing.assert_array_equal(membership_ap([], np.zeros_like(prediction)), [1, 1, 1])
