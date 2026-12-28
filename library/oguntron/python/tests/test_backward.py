import argparse
from pathlib import Path

import numpy as np
import oguntron as ogu


INPUTS = 28 * 28
CLASSES = 10
DEFAULT_HIDDEN = 512


def as_tensor(values, requires_grad=False):
    values = np.ascontiguousarray(values, dtype=np.float32)
    return ogu.Tensor(
        values,
        list(values.shape),
        type=ogu.float32,
        requires_grad=requires_grad,
    )


class MLP:
    def __init__(self, hidden_size, rng):
        self.hidden_size = hidden_size
        w1 = rng.standard_normal((1, hidden_size, INPUTS), dtype=np.float32)
        w1 *= np.float32(np.sqrt(2.0 / INPUTS))
        b1 = np.zeros((1, hidden_size, 1), dtype=np.float32)
        w2 = rng.standard_normal((1, hidden_size, CLASSES), dtype=np.float32)
        w2 *= np.float32(np.sqrt(2.0 / hidden_size))
        b2 = np.zeros((1, 1, CLASSES), dtype=np.float32)

        self.parameters = [
            as_tensor(w1, requires_grad=True),
            as_tensor(b1, requires_grad=True),
            as_tensor(w2, requires_grad=True),
            as_tensor(b2, requires_grad=True),
        ]
        self.parameter_arrays = [
            ogu.to_numpy(parameter) for parameter in self.parameters
        ]

    @property
    def parameter_count(self):
        return sum(array.size for array in self.parameter_arrays)

    def forward(self, inputs):
        w1, b1, w2, b2 = self.parameters
        hidden_linear = (inputs * w1).sum([2], keepdim=True) + b1
        hidden = hidden_linear * hidden_linear
        return (hidden * w2).sum([1], keepdim=True) + b2


class SGD:
    def __init__(self, model, learning_rate):
        self.model = model
        self.learning_rate = learning_rate
        self.parameter_values = [as_tensor(array) for array in model.parameter_arrays]
        self.learning_rates = [
            as_tensor(np.full_like(array, learning_rate))
            for array in model.parameter_arrays
        ]

    def step(self):
        with ogu.no_grad():
            for parameter, parameter_value, learning_rate, parameter_array in zip(
                self.model.parameters,
                self.parameter_values,
                self.learning_rates,
                self.model.parameter_arrays,
            ):
                gradient = parameter.grad
                updated = parameter_value - gradient * learning_rate
                np.copyto(parameter_array, ogu.to_numpy(updated))
                ogu.to_numpy(gradient).fill(0.0)


def make_batches(dataset, batch_size, rng, shuffle, limit):
    indices = rng.permutation(len(dataset)) if shuffle else np.arange(len(dataset))
    if limit is not None:
        indices = indices[:limit]
    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        images = np.empty((len(batch_indices), 1, INPUTS), dtype=np.float32)
        targets = np.zeros((len(batch_indices), 1, CLASSES), dtype=np.float32)
        labels = np.empty(len(batch_indices), dtype=np.int64)
        for row, index in enumerate(batch_indices):
            image, label = dataset[int(index)]
            images[row, 0] = np.asarray(image, dtype=np.float32).reshape(INPUTS) / 255.0
            labels[row] = int(label)
            targets[row, 0, int(label)] = 1.0
        yield images, targets, labels


def train(model, dataset, optimizer, batch_size, rng, epochs, limit):
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_correct = 0
        total_seen = 0
        for images, targets, labels in make_batches(
            dataset, batch_size, rng, shuffle=True, limit=limit
        ):
            inputs = as_tensor(images, requires_grad=True)
            target = as_tensor(targets)
            prediction = model.forward(inputs)
            error = prediction - target
            loss = (error * error).sum([0, 1, 2], keepdim=True)
            loss.backward()
            optimizer.step()

            prediction_values = ogu.to_numpy(prediction)
            total_correct += int(
                np.count_nonzero(
                    np.argmax(prediction_values[:, 0, :], axis=1) == labels
                )
            )
            total_loss += float(ogu.to_numpy(loss).reshape(-1)[0])
            total_seen += labels.size

        print(
            f"epoch {epoch}/{epochs}: "
            f"train_loss={total_loss / (total_seen * CLASSES):.4f}, "
            f"train_accuracy={total_correct / total_seen:.4%} "
            f"({total_seen} examples)"
        )


def evaluate(model, dataset, batch_size, rng, limit):
    total_correct = 0
    total_seen = 0
    for images, _, labels in make_batches(
        dataset, batch_size, rng, shuffle=False, limit=limit
    ):
        prediction = model.forward(as_tensor(images))
        prediction_values = ogu.to_numpy(prediction)
        total_correct += int(
            np.count_nonzero(np.argmax(prediction_values[:, 0, :], axis=1) == labels)
        )
        total_seen += labels.size
    accuracy = total_correct / total_seen
    print(f"test_accuracy={accuracy:.4%} ({total_correct}/{total_seen})")
    return accuracy


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate an approximately 100,000-parameter MNIST MLP "
            "with PyQml-Core."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".cache" / "oguntron" / "mnist",
        help="MNIST download/cache directory",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=60)
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--test-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.hidden_size < 1
        or args.learning_rate <= 0
    ):
        parser.error(
            "epochs, batch-size, hidden-size, and learning-rate must be positive"
        )
    if args.train_limit is not None and args.train_limit < 1:
        parser.error("train-limit must be positive")
    if args.test_limit is not None and args.test_limit < 1:
        parser.error("test-limit must be positive")

    try:
        from torchvision.datasets import MNIST
    except ImportError as exc:
        raise RuntimeError(
            "MNIST loading requires torchvision. Install it in the Python environment "
            "used to run this script."
        ) from exc

    try:
        train_set = MNIST(root=str(args.data_dir), train=True, download=True)
        test_set = MNIST(root=str(args.data_dir), train=False, download=True)
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"Unable to load or download MNIST at {args.data_dir}"
        ) from exc

    rng = np.random.default_rng(args.seed)
    model = MLP(args.hidden_size, rng)
    print(f"parameters={model.parameter_count:,}")
    """
    if args.hidden_size == DEFAULT_HIDDEN:
        assert 99_000 <= model.parameter_count <= 101_000
    """

    optimizer = SGD(model, args.learning_rate)
    train(
        model,
        train_set,
        optimizer,
        args.batch_size,
        rng,
        args.epochs,
        args.train_limit,
    )
    evaluate(model, test_set, args.batch_size, rng, args.test_limit)


if __name__ == "__main__":
    main()
