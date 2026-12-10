#!/usr/bin/env python3
import unittest
import numpy as np
from vision_inference_common import (
    INPUT_SHAPE, deterministic_input, fill_tensor, TensorDigester, validate_probabilities
)


class InferenceCommonTest(unittest.TestCase):
    def test_deterministic_parameters_and_hash(self):
        def filled(key):
            x = np.empty((17, 3, 3, 3), np.float32)
            fill_tensor(x, key, 'weight')
            h = TensorDigester()
            h.update(key, x)
            return x, h.hexdigest()
        a, a_hash = filled('conv/weight')
        b, b_hash = filled('conv/weight')
        c, c_hash = filled('other/weight')
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a_hash, b_hash)
        self.assertNotEqual(a_hash, c_hash)
        self.assertGreater(float(np.std(a)), 0)
        self.assertFalse(np.array_equal(a, c))

    def test_bn_and_input_contract(self):
        x = np.empty((32,), np.float32)
        fill_tensor(x, 'bn/gamma', 'one')
        np.testing.assert_array_equal(x, 1)
        fill_tensor(x, 'bn/mean', 'zero')
        np.testing.assert_array_equal(x, 0)
        a = deterministic_input()
        b = deterministic_input()
        self.assertEqual(a.shape, INPUT_SHAPE)
        self.assertEqual(a.dtype, np.float32)
        np.testing.assert_array_equal(a, b)
        self.assertGreater(float(np.std(a)), 0)

    def test_reject_invalid_inference(self):
        p = np.arange(1, 1001, dtype=np.float64).reshape(1, -1)
        p = (p / p.sum()).astype(np.float32)
        validate_probabilities(p, p.copy(), p[:, ::-1].copy())
        for variant in (np.zeros_like(p), np.full_like(p, np.nan), p[:, :-1]):
            with self.assertRaises((AssertionError, ValueError)):
                validate_probabilities(variant, variant, variant)
        with self.assertRaises((AssertionError, ValueError)):
            validate_probabilities(p, p, p)
        with self.assertRaises((AssertionError, ValueError)):
            validate_probabilities(p, p[:, ::-1], p[:, ::-1])


if __name__ == '__main__':
    unittest.main()
