
import numpy as np
import torch
import time
import oguntron as pyq
import matplotlib.pyplot as plt

# ---------------- CONFIGURATION ----------------

WARMUP = 10
ITERATIONS = 100
REPEATS = 5

# Set to 1 for a controlled single-thread CPU comparison.
# You can also experiment with torch's default thread count.

torch.set_num_threads(8)

print("PyTorch version:", torch.__version__)
print("PyTorch CPU threads:", torch.get_num_threads())
print("CUDA available:", torch.cuda.is_available())

# ---------------- BENCHMARK HELPER ----------------

def time_block(name, fn):
    for _ in range(WARMUP):
        fn()

    timings = []

    for _ in range(REPEATS):
        t0 = time.perf_counter()

        for _ in range(ITERATIONS):
            out = fn()

        t1 = time.perf_counter()
        timings.append((t1 - t0) / ITERATIONS)

    result = np.median(timings)

    print(f"{name}: {result * 1000:.4f} ms")

    return result


# ---------------- PREBUILD ----------------

def build_inputs(shape_1, shape_2):
    size_1 = np.prod(shape_1)
    size_2 = np.prod(shape_2)

    data_1 = [i % 97 for i in range(size_1)]
    data_2 = [(i * 3) % 89 for i in range(size_2)]

    # PyQML-Core
    t1 = pyq.Tensor(data_1, dim=list(shape_1))
    t2 = pyq.Tensor(data_2, dim=list(shape_2))

    # NumPy
    a = np.array(data_1, dtype=np.int64).reshape(shape_1)
    b = np.array(data_2, dtype=np.int64).reshape(shape_2)

    # PyTorch (shares the NumPy input memory)
    p1 = torch.from_numpy(a)
    p2 = torch.from_numpy(b)

    return (t1, t2), (a, b), (p1, p2)


# ---------------- OPERATIONS ----------------

def pyq_op(a, b, op):
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "einsum":
        return pyq.einsum(
            a, b,
            [len(a.shape) - 1],
            [len(b.shape) - 2]
        )


def numpy_op(a, b, op):
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "mul":
        return a * b
    if op == "einsum":
        return np.matmul(a, b)


def torch_op(a, b, op):
    if op == "add":
        return torch.add(a, b)
    if op == "sub":
        return torch.sub(a, b)
    if op == "mul":
        return torch.mul(a, b)
    if op == "einsum":
        return torch.matmul(a, b)


# ---------------- TEST CONFIGURATION ----------------

ops = ["sub", "add", "mul"]

broadcast_shapes = [
    ((64, 640, 64), (64, 640, 64)),
    ((128, 128, 64), (1, 128, 1)),
    ((128, 128, 128), (1, 128, 1))
]

einsum_shapes = [
    ((64, 64), (64, 64)),
    ((128, 128), (128, 128)),
    ((256, 256), (256, 256))
]

results_pyq = []
results_np = []
results_torch = []
labels = []


# ---------------- BROADCASTING BENCHMARKS ----------------

for op in ops:
    for s1, s2 in broadcast_shapes:

        pyq_inputs, np_inputs, torch_inputs = build_inputs(s1, s2)

        t1, t2 = pyq_inputs
        a, b = np_inputs
        p1, p2 = torch_inputs

        pyq_fn = lambda: pyq_op(t1, t2, op)
        np_fn = lambda: numpy_op(a, b, op)
        torch_fn = lambda: torch_op(p1, p2, op)

        print(f"\n{op.upper()} {s1}")

        pyq_time = time_block("PyQML-Core", pyq_fn)
        np_time = time_block("NumPy", np_fn)
        torch_time = time_block("PyTorch", torch_fn)

        # Validate correctness outside the timed region.
        expected = np_fn()

        pyq_result = pyq.to_numpy(pyq_fn())
        torch_result = torch_fn().numpy()

        assert np.allclose(expected, pyq_result)
        assert np.allclose(expected, torch_result)

        results_pyq.append(pyq_time)
        results_np.append(np_time)
        results_torch.append(torch_time)

        labels.append(f"{op}_{s1}")


# ---------------- MATRIX MULTIPLICATION ----------------

for s1, s2 in einsum_shapes:

    pyq_inputs, np_inputs, torch_inputs = build_inputs(s1, s2)

    t1, t2 = pyq_inputs
    a, b = np_inputs
    p1, p2 = torch_inputs

    pyq_fn = lambda: pyq_op(t1, t2, "einsum")
    np_fn = lambda: numpy_op(a, b, "einsum")
    torch_fn = lambda: torch_op(p1, p2, "einsum")

    print(f"\nMATMUL {s1}")

    pyq_time = time_block("PyQML-Core", pyq_fn)
    np_time = time_block("NumPy", np_fn)
    torch_time = time_block("PyTorch", torch_fn)

    expected = np_fn()

    pyq_result = pyq.to_numpy(pyq_fn())
    torch_result = torch_fn().numpy()

    assert np.allclose(expected, pyq_result)
    assert np.allclose(expected, torch_result)

    results_pyq.append(pyq_time)
    results_np.append(np_time)
    results_torch.append(torch_time)

    labels.append(f"matmul_{s1}")


# ---------------- PERFORMANCE SUMMARY ----------------

print("\n========== SPEEDUP SUMMARY ==========")

for i, label in enumerate(labels):
    print(f"\n{label}")
    print(f"PyQML-Core vs NumPy: {results_np[i] / results_pyq[i]:.2f}x")
    print(f"PyQML-Core vs PyTorch: {results_torch[i] / results_pyq[i]:.2f}x")
    print(f"PyTorch vs NumPy: {results_np[i] / results_torch[i]:.2f}x")


# ---------------- PLOT ----------------

x = np.arange(len(labels))
width = 0.25

plt.figure(figsize=(16, 8))

plt.bar(x - width, results_pyq, width, label="PyQML-Core")
plt.bar(x, results_np, width, label="NumPy")
plt.bar(x + width, results_torch, width, label="PyTorch")

plt.xticks(x, labels, rotation=45, ha="right")
plt.ylabel("Execution time (seconds)")
plt.title("PyQML-Core vs NumPy vs PyTorch (CPU)")
plt.legend()

plt.tight_layout()
plt.savefig("pyq_numpy_torch_benchmark.png", dpi=200)
plt.show()
