import argparse
import gc
import statistics

import numpy as np
import oguntron as ogu
import torch


INPUTS = 28 * 28
OUTPUTS = 10
HIDDEN_SIZE = 1258
PARAMETER_COUNT = HIDDEN_SIZE * (INPUTS + OUTPUTS + 1) + OUTPUTS


def make_parameters(seed):
    rng = np.random.default_rng(seed)
    w1 = rng.standard_normal((1, HIDDEN_SIZE, INPUTS), dtype=np.float32)
    w1 *= np.float32(np.sqrt(2.0 / INPUTS))
    b1 = np.zeros((1, HIDDEN_SIZE, 1), dtype=np.float32)
    w2 = rng.standard_normal((1, HIDDEN_SIZE, OUTPUTS), dtype=np.float32)
    w2 *= np.float32(np.sqrt(2.0 / HIDDEN_SIZE))
    b2 = np.zeros((1, 1, OUTPUTS), dtype=np.float32)
    return w1, b1, w2, b2


def make_oguntron_tensor(values, requires_grad=False):
    return ogu.Tensor(
        values,
        dim=list(values.shape),
        type=ogu.float32,
        requires_grad=requires_grad,
        device=ogu.Device.cuda,
    )


def build_oguntron_graph(parameter_values, input_values, target_values):
    parameters = [
        make_oguntron_tensor(values, requires_grad=True)
        for values in parameter_values
    ]
    inputs = make_oguntron_tensor(input_values)
    targets = make_oguntron_tensor(target_values)
    w1, b1, w2, b2 = parameters

    hidden_linear = (inputs * w1).sum([2], keepdim=True) + b1
    hidden = hidden_linear * hidden_linear
    prediction = (hidden * w2).sum([1], keepdim=True) + b2
    error = prediction - targets
    loss = (error * error).sum([0, 1, 2], keepdim=True)
    return loss, parameters


def build_torch_graph(parameter_values, input_values, target_values):
    parameters = [
        torch.tensor(values, dtype=torch.float32, device="cuda", requires_grad=True)
        for values in parameter_values
    ]
    inputs = torch.tensor(input_values, dtype=torch.float32, device="cuda")
    targets = torch.tensor(target_values, dtype=torch.float32, device="cuda")
    w1, b1, w2, b2 = parameters

    hidden_linear = (inputs * w1).sum(dim=2, keepdim=True) + b1
    hidden = hidden_linear * hidden_linear
    prediction = (hidden * w2).sum(dim=1, keepdim=True) + b2
    error = prediction - targets
    loss = (error * error).sum()
    return loss, parameters


def measure_backward(build_graph, stream, capture_gradients=False):
    loss, parameters = build_graph()
    stream.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    loss.backward()
    end.record(stream)
    end.synchronize()

    elapsed_ms = start.elapsed_time(end)
    gradients = None
    if capture_gradients:
        if isinstance(parameters[0], ogu.Tensor):
            gradients = [ogu.to_numpy(parameter.grad) for parameter in parameters]
        else:
            gradients = [
                parameter.grad.detach().cpu().numpy() for parameter in parameters
            ]
    del loss, parameters
    gc.collect()
    return elapsed_ms, gradients


def check_gradients(pyq_gradients, torch_gradients):
    for index, (pyq_gradient, torch_gradient) in enumerate(
        zip(pyq_gradients, torch_gradients)
    ):
        np.testing.assert_allclose(
            pyq_gradient,
            torch_gradient,
            rtol=2e-4,
            atol=2e-5,
            err_msg=f"Gradient mismatch for parameter {index}",
        )


def run_benchmark(warmup, iterations, rounds, batch_size, seed):
    if not hasattr(ogu, "Device") or not hasattr(ogu.Device, "cuda"):
        raise RuntimeError(
            "The imported OGUNTRON extension does not expose CUDA. "
            "Build and import the current CUDA-enabled extension before running this benchmark."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA-enabled PyTorch.")

    device = torch.cuda.current_device()
    stream = torch.cuda.ExternalStream(0, device=device)
    parameter_values = make_parameters(seed)
    rng = np.random.default_rng(seed + 1)
    input_values = rng.standard_normal(
        (batch_size, 1, INPUTS), dtype=np.float32
    ) * np.float32(0.1)
    target_values = rng.standard_normal(
        (batch_size, 1, OUTPUTS), dtype=np.float32
    ) * np.float32(0.1)

    def build_pyq():
        return build_oguntron_graph(parameter_values, input_values, target_values)

    def build_torch():
        with torch.cuda.stream(stream):
            return build_torch_graph(parameter_values, input_values, target_values)

    print(f"CUDA device: {torch.cuda.get_device_name(device)}")
    print(f"Architecture: {INPUTS}-{HIDDEN_SIZE}-{OUTPUTS}")
    print(f"Parameters: {PARAMETER_COUNT:,}")
    print(f"Batch size: {batch_size}")
    print("Timing: backward only; graph construction and forward are excluded")

    _, pyq_gradients = measure_backward(
        build_pyq, stream, capture_gradients=True
    )
    _, torch_gradients = measure_backward(
        build_torch, stream, capture_gradients=True
    )
    check_gradients(pyq_gradients, torch_gradients)
    print("Gradient check: passed")
    del pyq_gradients, torch_gradients

    for _ in range(warmup):
        measure_backward(build_pyq, stream)
        with torch.cuda.stream(stream):
            measure_backward(build_torch, stream)

    pyq_timings = []
    torch_timings = []
    for round_index in range(rounds):
        pyq_samples = []
        torch_samples = []
        for _ in range(iterations):
            if round_index % 2 == 0:
                pyq_samples.append(measure_backward(build_pyq, stream)[0])
                with torch.cuda.stream(stream):
                    torch_samples.append(measure_backward(build_torch, stream)[0])
            else:
                with torch.cuda.stream(stream):
                    torch_samples.append(measure_backward(build_torch, stream)[0])
                pyq_samples.append(measure_backward(build_pyq, stream)[0])
        pyq_timings.append(statistics.median(pyq_samples))
        torch_timings.append(statistics.median(torch_samples))

    pyq_median = statistics.median(pyq_timings)
    torch_median = statistics.median(torch_timings)
    print(f"PyQML-Core backward: {pyq_median:.4f} ms")
    print(f"PyTorch backward:    {torch_median:.4f} ms")
    print(f"PyTorch / PyQML-Core: {torch_median / pyq_median:.2f}x")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare CUDA backward latency for a roughly 1-million-parameter "
            "OGUNTRON network and an equivalent PyTorch network."
        )
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if args.batch_size < 1 or args.iterations < 1 or args.rounds < 1:
        parser.error("batch-size, iterations, and rounds must be positive")
    if args.warmup < 0:
        parser.error("warmup must be non-negative")

    run_benchmark(
        args.warmup,
        args.iterations,
        args.rounds,
        args.batch_size,
        args.seed,
    )


if __name__ == "__main__":
    main()
