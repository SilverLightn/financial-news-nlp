import unittest

import numpy as np
from sklearn.metrics import log_loss

from calibration import calibrated, expected_calibration_error, fit_temperature, selectivity


class CalibrationTests(unittest.TestCase):
    def test_identity_at_one(self):
        p = np.array([[.2, .3, .5], [.8, .1, .1]])
        np.testing.assert_allclose(calibrated(p, 1.), p)

    def test_temperature_does_not_change_top_class(self):
        p = np.array([[.1, .7, .2], [.4, .3, .3]])
        adjusted = calibrated(p, 2.)
        np.testing.assert_array_equal(adjusted.argmax(axis=1), p.argmax(axis=1))
        np.testing.assert_allclose(adjusted.sum(axis=1), 1.)
        self.assertTrue((adjusted.max(axis=1) < p.max(axis=1)).all())

    def test_optimize_on_overconfident_labels(self):
        y = np.array([0, 1, 2, 0, 1, 2])
        p = np.array([[.95, .025, .025]] * 6)
        t = fit_temperature(y, p)
        self.assertGreater(t, 1.)
        self.assertLess(log_loss(y, calibrated(p, t)), log_loss(y, p))

    def test_calibration_error_and_selective_accuracy(self):
        p = np.array([[.9, .05, .05], [.3, .4, .3]])
        y = np.array([0, 2])
        self.assertAlmostEqual(expected_calibration_error(y, p), .25)
        self.assertEqual(selectivity(y, p, .8), {"count": 1, "coverage": .5, "accuracy_accepted": 1.})


if __name__ == "__main__":
    unittest.main()
