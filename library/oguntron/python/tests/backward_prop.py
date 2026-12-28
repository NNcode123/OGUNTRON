import argparse
import os
import sys
import time

import numpy as np
import oguntron as ogu


def tensor(values, requires_grad=False):
    values = np.ascontiguousarray(values, dtype=np.float32)
    return ogu.Tensor(
        values,
        list(values.shape),
        type=ogu.float32,
        requires_grad=requires_grad,
    )


def print_tensor(label, value):
    values = ogu.to_numpy(value)
    flat = values.reshape(-1)
    print(
        f"{label}: shape={values.shape}, size={values.size:,}, "
        f"min={values.min():.6g}, max={values.max():.6g}, "
        f"mean={values.mean():.6g}, first={np.array2string(flat[:8], precision=6)}"
    )


def backward_without_native_dump(loss):
    sys.stdout.flush()
    stdout_fd = sys.stdout.fileno()
    saved_stdout = os.dup(stdout_fd)
    null_stdout = os.open(os.devnull, os.O_WRONLY)
    start = time.perf_counter_ns()
    try:
        os.dup2(null_stdout, stdout_fd)
        loss.backward()
        sys.stdout.flush()
    finally:
        os.dup2(saved_stdout, stdout_fd)
        os.close(null_stdout)
        os.close(saved_stdout)
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
    print(f"Backward pass runtime: {elapsed_ms:.3f} ms")


def main():
    parser = argparse.ArgumentParser(
        description="Stress PyQml-Core elementwise operations and autograd."
    )
    parser.add_argument("--rows", type=int, default=10)
    parser.add_argument("--columns", type=int, default=10_000)
    parser.add_argument("--depth", type=int, default=12)
    args = parser.parse_args()
    if args.rows < 1 or args.columns < 1 or args.depth < 1:
        parser.error("rows, columns, and depth must be positive")

    print("Forward stress: 100k-element tensor through a chained multiply graph")
    values = (
        0.125
        + (np.arange(args.rows * args.columns, dtype=np.float32) % 1000) / 8000
    ).reshape(args.rows, args.columns)
    result = tensor(values)
    print_tensor("input", result)

    for step in range(args.depth):
        scale = np.full(
            args.columns,
            1.001 + (step % 4) * 0.0001,
            dtype=np.float32,
        )
        result = result * tensor(scale)
        print_tensor(f"step {step + 1:02d}: result = result * scale", result)

    print("\nBackward stress: 10k-element three-operation graph")
    grad_input = tensor(np.full(args.columns, 0.2, dtype=np.float32), requires_grad=True)
    grad_scale = tensor(np.full(args.columns, 0.5, dtype=np.float32))
    first = grad_input * grad_scale
    print_tensor("grad_step 1: input * scale", first)
    second = first * grad_scale
    print_tensor("grad_step 2: step 1 * scale", second)
    output = second * grad_scale
    print_tensor("grad_step 3: step 2 * scale", output)
    loss = output.sum([0], keepdim=True)
    print_tensor("loss: sum(step 3)", loss)

    backward_without_native_dump(loss)
    expected_gradient = np.full(args.columns, 0.125, dtype=np.float32)
    np.testing.assert_allclose(
        ogu.to_numpy(grad_input.grad),
        expected_gradient,
        rtol=1e-5,
        atol=1e-6,
    )
    print("gradient d(loss)/d(input)", grad_input.grad)
    print("Backward pass passed: all 10,000 gradients equal 0.125.")


if __name__ == "__main__":
    main()
