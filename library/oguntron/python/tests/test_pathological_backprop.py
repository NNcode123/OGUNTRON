import unittest

import numpy as np
import oguntron as ogu


def as_tensor(values, requires_grad=False):
    values = np.ascontiguousarray(values, dtype=np.float32)
    return ogu.Tensor(
        values,
        list(values.shape),
        type=ogu.float32,
        requires_grad=requires_grad,
    )


def finite_difference_gradient(function, values, epsilon=1e-3):
    values = np.asarray(values, dtype=np.float64)
    gradient = np.empty_like(values)

    for index in np.ndindex(values.shape):
        positive = values.copy()
        negative = values.copy()
        positive[index] += epsilon
        negative[index] -= epsilon
        gradient[index] = (function(positive) - function(negative)) / (2.0 * epsilon)

    return gradient.astype(np.float32)


class PathologicalBackpropTests(unittest.TestCase):
    def test_shared_intermediate_fan_out_matches_finite_differences(self):
        x_values = np.array([0.25, -0.4, 0.8, 1.1], dtype=np.float32)
        y_values = np.array([1.2, 0.7, -0.3, 0.5], dtype=np.float32)
        left_values = np.array([0.4, -0.2, 0.6, 1.3], dtype=np.float32)
        right_values = np.array([-0.1, 0.9, 0.2, -0.7], dtype=np.float32)

        x = as_tensor(x_values, requires_grad=True)
        y = as_tensor(y_values, requires_grad=True)
        left_weight = as_tensor(left_values, requires_grad=True)
        right_weight = as_tensor(right_values, requires_grad=True)

        shared = x * y
        left_branch = shared * left_weight
        right_branch = shared * right_weight
        loss = (left_branch + right_branch).sum([0], keepdim=True)
        loss.backward()

        def objective(x_candidate, y_candidate, left_candidate, right_candidate):
            shared_values = x_candidate * y_candidate
            return float(
                np.sum(
                    shared_values * left_candidate
                    + shared_values * right_candidate,
                    dtype=np.float64,
                )
            )

        expected_gradients = (
            finite_difference_gradient(
                lambda candidate: objective(
                    candidate, y_values, left_values, right_values
                ),
                x_values,
            ),
            finite_difference_gradient(
                lambda candidate: objective(
                    x_values, candidate, left_values, right_values
                ),
                y_values,
            ),
            finite_difference_gradient(
                lambda candidate: objective(
                    x_values, y_values, candidate, right_values
                ),
                left_values,
            ),
            finite_difference_gradient(
                lambda candidate: objective(
                    x_values, y_values, left_values, candidate
                ),
                right_values,
            ),
        )
        actual_gradients = tuple(
            ogu.to_numpy(tensor.grad)
            for tensor in (x, y, left_weight, right_weight)
        )

        for actual, expected in zip(actual_gradients, expected_gradients):
            np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-3)

    def test_reusing_same_operand_accumulates_both_gradient_edges(self):
        values = np.array([-1.25, -0.2, 0.35, 1.6], dtype=np.float32)
        x = as_tensor(values, requires_grad=True)

        loss = (x * x).sum([0], keepdim=True)
        loss.backward()

        expected = finite_difference_gradient(
            lambda candidate: float(np.sum(candidate * candidate)), values
        )
        np.testing.assert_allclose(ogu.to_numpy(x.grad), expected, rtol=1e-3, atol=1e-3)

    def test_deep_elementwise_graph_matches_finite_differences(self):
        values = np.array([0.5, -0.7, 1.2], dtype=np.float32)
        depth = 32
        factors = np.linspace(0.95, 1.05, depth, dtype=np.float32)
        offsets = np.linspace(-0.03, 0.04, depth, dtype=np.float32)

        x = as_tensor(values, requires_grad=True)
        result = x
        for factor, offset in zip(factors, offsets):
            scale = as_tensor(np.full_like(values, factor))
            bias = as_tensor(np.full_like(values, offset))
            result = result * scale + bias

        loss = result.sum([0], keepdim=True)
        loss.backward()

        def objective(candidate):
            transformed = np.asarray(candidate, dtype=np.float64)
            for factor, offset in zip(factors, offsets):
                transformed = transformed * float(factor) + float(offset)
            return float(np.sum(transformed))

        expected = finite_difference_gradient(objective, values, epsilon=1e-4)
        np.testing.assert_allclose(ogu.to_numpy(x.grad), expected, rtol=2e-3, atol=2e-3)


class NoGradContextTests(unittest.TestCase):
    def test_no_grad_suppresses_leaf_and_operation_tracking(self):
        tracked_values = np.array([1.0, -2.0, 3.0], dtype=np.float32)
        tracked_input = as_tensor(tracked_values, requires_grad=True)

        with ogu.no_grad():
            untracked_leaf = as_tensor([4.0, 5.0, 6.0], requires_grad=True)
            untracked_result = tracked_input * tracked_input
            integer_values = np.array([7, -3, 12], dtype=np.int32)
            integer_tensor = ogu.Tensor(
                integer_values,
                list(integer_values.shape),
                type=ogu.int32,
            )

            self.assertFalse(ogu.thread_local_grad_state())
            self.assertFalse(untracked_leaf.requires_grad)
            self.assertFalse(untracked_result.requires_grad)

        self.assertTrue(ogu.thread_local_grad_state())

        tracked_result = tracked_input * tracked_input
        loss = tracked_result.sum([0], keepdim=True)
        loss.backward()

        print("integer tensor after backward:", integer_tensor)
        np.testing.assert_array_equal(ogu.to_numpy(integer_tensor), integer_values)
        np.testing.assert_allclose(
            ogu.to_numpy(tracked_input.grad),
            2.0 * tracked_values,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_nested_no_grad_restores_the_outer_disabled_state(self):
        self.assertTrue(ogu.thread_local_grad_state())

        with ogu.no_grad():
            self.assertFalse(ogu.thread_local_grad_state())
            with ogu.no_grad():
                self.assertFalse(ogu.thread_local_grad_state())
            self.assertFalse(ogu.thread_local_grad_state())

        self.assertTrue(ogu.thread_local_grad_state())

    def test_no_grad_restores_state_after_exception(self):
        self.assertTrue(ogu.thread_local_grad_state())

        with self.assertRaisesRegex(RuntimeError, "context restoration"):
            with ogu.no_grad():
                self.assertFalse(ogu.thread_local_grad_state())
                raise RuntimeError("context restoration")

        self.assertTrue(ogu.thread_local_grad_state())

        tracked_input = as_tensor([0.5, -1.5], requires_grad=True)
        tracked_result = tracked_input * tracked_input
        self.assertTrue(tracked_result.requires_grad)


if __name__ == "__main__":
    unittest.main()
