import unittest
import numpy as np
from transformer_benchmark import masked_mean


class TransformerTests(unittest.TestCase):
    def test_padding_is_ignored(self):
        hidden = np.array([[[3., 0.], [1., 4.], [999., 999.]]])
        mask = np.array([[1, 1, 0]])
        expected = np.array([[1 / np.sqrt(2), 1 / np.sqrt(2)]])
        np.testing.assert_allclose(masked_mean(hidden, mask), expected)

    def test_empty_mask_is_finite(self):
        pooled = masked_mean(np.ones((1, 2, 4)), np.zeros((1, 2)))
        self.assertTrue(np.isfinite(pooled).all())
        np.testing.assert_array_equal(pooled, np.zeros((1, 4)))


if __name__ == "__main__":
    unittest.main()
