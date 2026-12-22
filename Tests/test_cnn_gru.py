"""Tests for the convolutional and recurrent layers."""

import numpy as np
import pytest

from Core.activation import relu, softmax
from Core.convolution import Conv2D, Flatten, MaxPool2D
from Core.layer import Linear
from Core.loss import categorical_cross_entropy, mse_loss
from Core.model import NeuralNetwork
from Core.optimizer import Adam
from Core.recurrent import GRU
from Core.tensor import Tensor, stack
from Export.model_io import load_model, save_model


def check_gradients(layer, x0: np.ndarray, step: float = 1e-5) -> None:
    """Compare every gradient of ``layer`` with its numerical value."""

    weights = np.random.randn(*layer(Tensor(x0)).shape)
    x = Tensor(x0, requires_grad=True)
    (layer(x) * Tensor(weights)).sum().backward()

    def total() -> float:
        return float((layer(x).data * weights).sum())

    for tensor in [x, *layer.parameters()]:
        expected = np.zeros_like(tensor.data)
        for index in np.ndindex(tensor.shape):
            value = tensor.data[index]
            tensor.data[index] = value + step
            up = total()
            tensor.data[index] = value - step
            down = total()
            tensor.data[index] = value
            expected[index] = (up - down) / (2 * step)
        assert np.allclose(tensor.grad, expected, atol=1e-6)


def test_conv2d_slides_its_filter_over_the_image():
    layer = Conv2D(1, 1, kernel_size=2)
    layer.weight.data[...] = [[[[1.0, 2.0], [3.0, 4.0]]]]
    layer.bias.data[...] = 10.0
    image = Tensor(np.arange(9.0).reshape(1, 1, 3, 3))
    assert layer(image).numpy().tolist() == [[[[37.0, 47.0], [67.0, 77.0]]]]


@pytest.mark.parametrize("stride, padding, size", [(1, 0, (3, 4)), (1, 1, (5, 6)), (2, 1, (3, 3)), (2, 0, (2, 2))])
def test_conv2d_gradients(stride, padding, size):
    layer = Conv2D(2, 3, kernel_size=3, stride=stride, padding=padding)
    x = np.random.randn(2, 2, 5, 6)
    assert layer(Tensor(x)).shape == (2, 3, *size)
    check_gradients(layer, x)


def test_conv2d_refuses_wrong_images():
    layer = Conv2D(2, 3, kernel_size=3)
    for shape in [(1, 1, 5, 5), (2, 5, 5), (1, 2, 2, 5)]:
        with pytest.raises(ValueError):
            layer(Tensor(np.zeros(shape)))


def test_maxpool2d_keeps_the_largest_value():
    image = Tensor(np.arange(16.0).reshape(1, 1, 4, 4))
    assert MaxPool2D(2)(image).numpy().tolist() == [[[[5.0, 7.0], [13.0, 15.0]]]]


@pytest.mark.parametrize("size, stride", [(2, None), (3, 1)])
def test_maxpool2d_gradients(size, stride):
    check_gradients(MaxPool2D(size, stride), np.random.randn(2, 2, 5, 6))


def test_flatten_keeps_one_row_per_sample():
    x = np.random.randn(2, 3, 4, 5)
    assert np.array_equal(Flatten()(Tensor(x)).numpy(), x.reshape(2, 60))
    check_gradients(Flatten(), np.random.randn(2, 2, 2, 2))


def test_stack_gradients():
    a, b = Tensor(np.ones((2, 3)), requires_grad=True), Tensor(np.zeros((2, 3)), requires_grad=True)
    out = stack([a, b], axis=1)
    weights = np.random.randn(2, 2, 3)
    (out * Tensor(weights)).sum().backward()
    assert out.shape == (2, 2, 3)
    assert np.allclose(a.grad, weights[:, 0])
    assert np.allclose(b.grad, weights[:, 1])


@pytest.mark.parametrize("return_sequences", [False, True])
def test_gru_gradients(return_sequences):
    check_gradients(GRU(2, 3, return_sequences=return_sequences), np.random.randn(2, 4, 2))


def test_gru_step_by_step_matches_the_whole_sequence():
    layer = GRU(2, 5, return_sequences=True)
    x = np.random.randn(3, 6, 2)
    whole = layer(Tensor(x)).numpy()
    memory = None
    for time in range(6):
        memory = layer.step(Tensor(x[:, time]), memory)
        assert np.allclose(memory.numpy(), whole[:, time])
    assert np.allclose(GRU.forward(layer, Tensor(x)).numpy()[:, -1], memory.numpy())


def test_gru_refuses_wrong_sequences():
    for shape in [(2, 3), (1, 4, 3), (1, 0, 2)]:
        with pytest.raises(ValueError):
            GRU(2, 3)(Tensor(np.zeros(shape)))


def test_cnn_learns_to_tell_horizontal_from_vertical_lines():
    def lines(count):
        labels = np.random.randint(0, 2, count)
        images = np.random.randn(count, 1, 8, 8) * 0.1
        for image, label, position in zip(images, labels, np.random.randint(0, 8, count)):
            image[0][(position, slice(None)) if label == 0 else (slice(None), position)] += 1.0
        return Tensor(images), labels

    model = NeuralNetwork([Conv2D(1, 4, kernel_size=3)]).add(relu)
    model.add(MaxPool2D(2)).add(Flatten()).add(Linear(36, 2)).add(softmax)
    optimizer = Adam(model.parameters(), lr=0.01)
    for _ in range(150):
        images, labels = lines(32)
        optimizer.zero_grad()
        categorical_cross_entropy(Tensor(np.eye(2)[labels]), model(images)).backward()
        optimizer.step()
    images, labels = lines(200)
    assert (model.predict(images).numpy().argmax(axis=1) == labels).mean() > 0.95


def test_gru_learns_to_remember_the_first_value():
    model = NeuralNetwork([GRU(1, 8), Linear(8, 1)])
    optimizer = Adam(model.parameters(), lr=0.02)
    for _ in range(300):
        x = np.random.uniform(-1, 1, (32, 8, 1))
        optimizer.zero_grad()
        mse_loss(Tensor(x[:, 0]), model(Tensor(x))).backward()
        optimizer.step()
    x = np.random.uniform(-1, 1, (200, 8, 1))
    # Always answering 0 would give 0.33.
    assert mse_loss(Tensor(x[:, 0]), model.predict(Tensor(x))).data < 0.03


@pytest.mark.parametrize("model, shape", [
    (NeuralNetwork([Conv2D(2, 3, 3, stride=2, padding=1), MaxPool2D(2, 1), Flatten(), Linear(12, 2)]), (4, 2, 5, 5)),
    (NeuralNetwork([Conv2D(1, 2, 2, bias=False)]), (1, 1, 3, 3)),
    (NeuralNetwork([GRU(2, 4, return_sequences=True), GRU(4, 3), Linear(3, 1)]), (4, 5, 2)),
])
def test_cnn_and_gru_save_and_load(tmp_path, model, shape):
    x = Tensor(np.random.randn(*shape))
    loaded = load_model(save_model(model, tmp_path / "model.json"))
    assert np.array_equal(loaded(x).numpy(), model(x).numpy())
