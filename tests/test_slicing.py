import unittest

import numpy as np
import pyqmlcore as pyq


class PythonTensorSlicingTests(unittest.TestCase):
    def setUp(self):
        self.values = np.arange(24, dtype=np.int32).reshape(2, 3, 4)
        self.tensor = pyq.Tensor(self.values, dim=[2, 3, 4])

    def as_numpy(self, value):
        return pyq.to_numpy(value)

    def test_basic_integer_and_slice_tuple(self):
        actual = self.as_numpy(self.tensor[1, :, ::-1])
        np.testing.assert_array_equal(actual, self.values[1, :, ::-1])
        self.assertEqual(actual.shape, (3, 4))

    def test_ellipsis_and_omitted_axes(self):
        np.testing.assert_array_equal(
            self.as_numpy(self.tensor[..., 1]), self.values[..., 1]
        )
        np.testing.assert_array_equal(
            self.as_numpy(self.tensor[1]), self.values[1]
        )

    def test_negative_and_clipped_slice_bounds(self):
        np.testing.assert_array_equal(
            self.as_numpy(self.tensor[-1, 1:99, -99:99:2]),
            self.values[-1, 1:99, -99:99:2],
        )

    def test_negative_stop_follows_python_slice_rules(self):
        actual = self.as_numpy(self.tensor[0, 0, 3:-1:-1])
        np.testing.assert_array_equal(actual, self.values[0, 0, 3:-1:-1])
        self.assertEqual(actual.shape, (0,))

    def test_numpy_integer_scalar_index(self):
        self.assertEqual(self.as_numpy(self.tensor[np.int64(1)]).shape, (3, 4))
        np.testing.assert_array_equal(
            self.as_numpy(self.tensor[np.int64(1)]), self.values[1]
        )

    def test_view_shares_storage(self):
        view = self.as_numpy(self.tensor[0, :, 1:3])
        self.assertTrue(np.shares_memory(view, self.values))
        view[0, 0] = -123
        self.assertEqual(self.values[0, 0, 1], -123)

    def test_fancy_index_returns_independent_copy(self):
        selected = self.as_numpy(self.tensor[[1, 0], 1])
        np.testing.assert_array_equal(selected, self.values[[1, 0], 1])
        self.assertFalse(np.shares_memory(selected, self.values))
        selected[0, 0] = -456
        self.assertNotEqual(self.values[1, 1, 0], -456)

    def test_empty_fancy_index(self):
        selected = self.as_numpy(self.tensor[np.array([], dtype=np.int64)])
        self.assertEqual(selected.shape, (0, 3, 4))
        self.assertEqual(selected.size, 0)
        self.assertEqual(self.as_numpy(self.tensor[[]]).shape, (0, 3, 4))

    def test_scalar_index_returns_scalar_array(self):
        self.assertEqual(self.as_numpy(self.tensor[1, 2, 3]).item(), 23)

    def test_invalid_keys_raise_python_index_errors(self):
        with self.assertRaises((ValueError, IndexError)):
            _ = self.tensor[::0]
        with self.assertRaises(IndexError):
            _ = self.tensor[3]
        with self.assertRaises(IndexError):
            _ = self.tensor[None]
        with self.assertRaises(IndexError):
            _ = self.tensor[0, 1, 2, 3]
        with self.assertRaises(IndexError):
            _ = self.tensor[np.array([[0, 1]])]
        with self.assertRaises(IndexError):
            _ = self.tensor[[99]]
        with self.assertRaises(IndexError):
            _ = self.tensor[..., ...]

    def test_multiple_fancy_axes_fail_explicitly(self):
        with self.assertRaises(NotImplementedError):
            _ = self.tensor[[0, 1], [1, 2]]


if __name__ == "__main__":
    unittest.main()
