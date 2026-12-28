
import gc
import operator
import statistics
import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import oguntron as ogu
import torch


DTYPES = (
    ("int8", np.int8, ogu.int8, torch.int8),
    ("int16", np.int16, ogu.int16, torch.int16),
    ("int32", np.int32, ogu.int32, torch.int32),
    ("int64", np.int64, ogu.int64, torch.int64),
    ("float32", np.float32, ogu.float32, torch.float32),
    ("float64", np.float64, ogu.float64, torch.float64),
)

SHAPES = (
    (128, 128),
    (512, 512),
    (1024, 1024),
    (2048, 1024),
)

OPERATIONS = {
    "add": (operator.add, torch.add, np.add),
    "subtract": (operator.sub, torch.sub, np.subtract),
    "multiply": (operator.mul, torch.mul, np.multiply),
    "divide": (operator.truediv, torch.div, np.divide),
}

INTEGER_DTYPES = {"int8", "int16", "int32", "int64"}

# Benchmark configuration
WARMUP_ITERATIONS = 20
TIMED_ITERATIONS = 100
MEASUREMENT_ROUNDS = 7


class CudaInteropTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.values = np.arange(48, dtype=np.float32).reshape(6, 8)[:, ::2]
        cls.other_values = np.full(cls.values.shape, 2, dtype=np.float32)

        cls.tensor = ogu.Tensor(
            cls.values,
            dim=list(cls.values.shape),
            type=ogu.float32,
            device=ogu.Device.cuda,
        )

        cls.other = ogu.Tensor(
            cls.other_values,
            dim=list(cls.other_values.shape),
            type=ogu.float32,
            device=ogu.Device.cuda,
        )

    def test_constructor_round_trip_materializes_noncontiguous_input(self):
        actual = ogu.to_numpy(self.tensor)

        np.testing.assert_array_equal(actual, self.values)
        self.assertFalse(np.shares_memory(actual, self.values))

    def test_cuda_binary_results_match_numpy(self):
        cases = (
            (self.tensor + self.other, self.values + self.other_values),
            (self.tensor - self.other, self.values - self.other_values),
            (self.tensor * self.other, self.values * self.other_values),
            (self.tensor / self.other, self.values / self.other_values),
        )

        for result, expected in cases:
            np.testing.assert_allclose(ogu.to_numpy(result), expected)

    def test_cuda_exp_matches_pytorch(self):
        values = np.linspace(-2.0, 2.0, num=24, dtype=np.float32).reshape(4, 6)
        tensor = ogu.Tensor(
            values,
            dim=list(values.shape),
            type=ogu.float32,
            device=ogu.Device.cuda,
        )

        actual = ogu.to_numpy(tensor.exp())
        expected = torch.exp(torch.tensor(values, dtype=torch.float32)).numpy()

        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is not available")
    def test_cuda_backpropagation_matches_pytorch(self):
        left_values = np.array(
            [[0.5, -1.0, 2.0], [1.5, 0.25, -0.75]], dtype=np.float32
        )
        right_values = np.array(
            [[-2.0, 0.5, 1.25], [0.75, -1.5, 2.0]], dtype=np.float32
        )

        left = ogu.Tensor(
            left_values,
            dim=list(left_values.shape),
            type=ogu.float32,
            requires_grad=True,
            device=ogu.Device.cuda,
        )
        right = ogu.Tensor(
            right_values,
            dim=list(right_values.shape),
            type=ogu.float32,
            requires_grad=True,
            device=ogu.Device.cuda,
        )

        (left * right).sum([0, 1], keepdim=True).backward()

        torch_left = torch.tensor(
            left_values, dtype=torch.float32, device="cuda", requires_grad=True
        )
        torch_right = torch.tensor(
            right_values, dtype=torch.float32, device="cuda", requires_grad=True
        )
        (torch_left * torch_right).sum().backward()

        np.testing.assert_allclose(
            ogu.to_numpy(left.grad), torch_left.grad.cpu().numpy(),
            rtol=1e-5, atol=1e-6,
        )
        np.testing.assert_allclose(
            ogu.to_numpy(right.grad), torch_right.grad.cpu().numpy(),
            rtol=1e-5, atol=1e-6,
        )


def apply_torch_operation(name, left, right, dtype_name):
    if name == "divide" and dtype_name in INTEGER_DTYPES:
        return torch.div(left, right, rounding_mode="trunc")

    return OPERATIONS[name][1](left, right)


def make_inputs(shape, numpy_dtype):
    values = np.arange(np.prod(shape), dtype=np.int64)

    left = ((values % 29) + 1).astype(numpy_dtype).reshape(shape)
    right = ((values % 11) + 1).astype(numpy_dtype).reshape(shape)

    return left, right


def expected_result(name, left, right, dtype_name, numpy_operation):
    if name == "divide" and dtype_name in INTEGER_DTYPES:
        return np.trunc(
            left.astype(np.float64) / right
        ).astype(left.dtype)

    return numpy_operation(left, right)


def assert_results_equal(actual, expected, dtype_name):
    if dtype_name in INTEGER_DTYPES:
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-6,
        )


def measure_batch(operation, stream, iterations):
    """
    Measures a batch of operations using CUDA events.

    All operations must enqueue their GPU work on `stream`.
    """
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    output = None

    start.record(stream)

    for _ in range(iterations):
        output = operation()

    end.record(stream)

    # Wait only for the ending event, not the entire device.
    end.synchronize()

    elapsed_ms = start.elapsed_time(end)

    return elapsed_ms / iterations, output


def benchmark_pair(
    pyq_operation,
    torch_operation,
    stream,
    iterations=TIMED_ITERATIONS,
    warmup=WARMUP_ITERATIONS,
    rounds=MEASUREMENT_ROUNDS,
):
    """
    Benchmarks both backends using the same stream.

    Alternates measurement order between rounds to reduce
    systematic backend-order bias.
    """

    pyq_output = None
    torch_output = None

    # Warm up both implementations.
    for _ in range(warmup):
        with torch.cuda.stream(stream):
            pyq_output = pyq_operation()

    for _ in range(warmup):
        with torch.cuda.stream(stream):
            torch_output = torch_operation()

    stream.synchronize()

    pyq_timings = []
    torch_timings = []

    for round_index in range(rounds):

        if round_index % 2 == 0:
            # OGUNTRON first.
            with torch.cuda.stream(stream):
                pyq_ms, pyq_output = measure_batch(
                    pyq_operation, stream, iterations
                )

            with torch.cuda.stream(stream):
                torch_ms, torch_output = measure_batch(
                    torch_operation, stream, iterations
                )

        else:
            # PyTorch first.
            with torch.cuda.stream(stream):
                torch_ms, torch_output = measure_batch(
                    torch_operation, stream, iterations
                )

            with torch.cuda.stream(stream):
                pyq_ms, pyq_output = measure_batch(
                    pyq_operation, stream, iterations
                )

        pyq_timings.append(pyq_ms)
        torch_timings.append(torch_ms)

    return (
        statistics.median(pyq_timings),
        statistics.median(torch_timings),
        pyq_output,
        torch_output,
    )


def plot_results(results):
    figure, axes = plt.subplots(
        2, 3,
        figsize=(18, 10),
        sharex=True,
    )

    colors = {
        "add": "tab:blue",
        "subtract": "tab:orange",
        "multiply": "tab:green",
        "divide": "tab:red",
    }

    x_values = range(len(SHAPES))
    shape_labels = [
        f"{rows}x{columns}" for rows, columns in SHAPES
    ]

    handles = []
    labels = []

    for axis, (dtype_name, _, _, _) in zip(axes.flat, DTYPES):
        for operation_name, color in colors.items():
            for backend, linestyle, marker in (
                ("OGUNTRON", "-", "o"),
                ("PyTorch", "--", "x"),
            ):
                line, = axis.plot(
                    x_values,
                    results[dtype_name][operation_name][backend],
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    label=f"{operation_name} / {backend}",
                )

                if dtype_name == DTYPES[0][0]:
                    handles.append(line)
                    labels.append(line.get_label())

        axis.set_title(dtype_name)
        axis.set_xticks(
            list(x_values),
            shape_labels,
            rotation=25,
        )
        axis.set_yscale("log")
        axis.grid(True, which="both", alpha=0.25)
        axis.set_ylabel("CUDA event time (ms)")

    figure.suptitle(
        "Elementwise CUDA operation latency by dtype and shape"
    )

    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
    )

    figure.tight_layout(rect=(0, 0.11, 1, 0.94))

    output_path = (
        Path(__file__).resolve().parents[1] / "cuda_benchmark.png"
    )

    figure.savefig(output_path, dpi=160)
    plt.close(figure)

    print(f"Benchmark graph saved to: {output_path}")


def benchmark_cuda_operations(
    iterations=TIMED_ITERATIONS,
    warmup=WARMUP_ITERATIONS,
    rounds=MEASUREMENT_ROUNDS,
):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "The benchmark requires CUDA-enabled PyTorch."
        )

    device = torch.cuda.current_device()

    # Your custom kernel uses kernel<<<grid, block>>>(),
    # which launches on CUDA stream 0.
    #
    # ExternalStream(0) lets PyTorch enqueue its operations
    # and timing events on that same stream.
    stream = torch.cuda.ExternalStream(
        0,
        device=device,
    )

    if stream.cuda_stream != 0:
        raise RuntimeError(
            "PyTorch did not bind the benchmark to CUDA stream 0."
        )

    print(f"CUDA device: {torch.cuda.get_device_name(device)}")
    print("Benchmark stream: CUDA stream 0")
    print(f"Warmup iterations: {warmup}")
    print(f"Timed iterations per round: {iterations}")
    print(f"Measurement rounds: {rounds}")
    print()

    results = {
        dtype_name: {
            operation_name: {
                "OGUNTRON": [],
                "PyTorch": [],
            }
            for operation_name in OPERATIONS
        }
        for dtype_name, _, _, _ in DTYPES
    }

    for dtype_name, numpy_dtype, oguntron_dtype, torch_dtype in DTYPES:

        for shape in SHAPES:

            left_values, right_values = make_inputs(
                shape,
                numpy_dtype,
            )

            left = ogu.Tensor(
                left_values,
                dim=list(shape),
                type=oguntron_dtype,
                device=ogu.Device.cuda,
            )

            right = ogu.Tensor(
                right_values,
                dim=list(shape),
                type=oguntron_dtype,
                device=ogu.Device.cuda,
            )

            torch_left = torch.from_numpy(left_values).to(
                device="cuda",
                dtype=torch_dtype,
            )

            torch_right = torch.from_numpy(right_values).to(
                device="cuda",
                dtype=torch_dtype,
            )

            # Ensure input construction and transfers are complete.
            stream.synchronize()

            for operation_name, (
                oguntron_operation,
                _,
                numpy_operation,
            ) in OPERATIONS.items():

                expected = expected_result(
                    operation_name,
                    left_values,
                    right_values,
                    dtype_name,
                    numpy_operation,
                )

                pyq_operation = lambda: oguntron_operation(left, right)

                torch_operation = lambda: apply_torch_operation(
                    operation_name,
                    torch_left,
                    torch_right,
                    dtype_name,
                )

                # Correctness checks happen outside timed regions.
                with torch.cuda.stream(stream):
                    oguntron_result = pyq_operation()

                pyq_actual = ogu.to_numpy(oguntron_result)

                with torch.cuda.stream(stream):
                    torch_result = torch_operation()

                torch.cuda.synchronize()

                torch_actual = torch_result.cpu().numpy()

                assert_results_equal(
                    pyq_actual,
                    expected,
                    dtype_name,
                )

                assert_results_equal(
                    torch_actual,
                    expected,
                    dtype_name,
                )

                # Benchmark both implementations.
                (
                    pyq_ms,
                    torch_ms,
                    _,
                    _,
                ) = benchmark_pair(
                    pyq_operation,
                    torch_operation,
                    stream,
                    iterations=iterations,
                    warmup=warmup,
                    rounds=rounds,
                )

                results[dtype_name][operation_name][
                    "OGUNTRON"
                ].append(pyq_ms)

                results[dtype_name][operation_name][
                    "PyTorch"
                ].append(torch_ms)

                # Approximate read + read + write traffic.
                element_count = np.prod(shape)
                element_size = np.dtype(numpy_dtype).itemsize
                traffic_bytes = 3 * element_count * element_size

                pyq_bandwidth = (
                    traffic_bytes / (pyq_ms * 1e6)
                )

                torch_bandwidth = (
                    traffic_bytes / (torch_ms * 1e6)
                )

                print(
                    f"{dtype_name} {shape[0]}x{shape[1]} "
                    f"{operation_name}:"
                )

                print(
                    f"  OGUNTRON:   {pyq_ms:.5f} ms "
                    f"({pyq_bandwidth:.2f} GB/s)"
                )

                print(
                    f"  PyTorch:    {torch_ms:.5f} ms "
                    f"({torch_bandwidth:.2f} GB/s)"
                )

            del left, right, torch_left, torch_right
            gc.collect()

    plot_results(results)

    return results


if __name__ == "__main__":

    test_result = unittest.TextTestRunner(
        verbosity=2
    ).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(
            CudaInteropTests
        )
    )

    if not test_result.wasSuccessful():
        raise SystemExit(1)

    benchmark_cuda_operations()
