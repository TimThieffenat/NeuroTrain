"""Layers for images, of shape ``(samples, channels, height, width)``."""

import numpy as np

from Core.layer import Layer
from Core.tensor import Tensor


def _windows(images: np.ndarray, size: int, stride: int) -> np.ndarray:
    """Every ``size`` x ``size`` patch: (samples, channels, rows, columns, size, size)."""

    if min(images.shape[2:]) < size:
        raise ValueError(f"Images of {images.shape[2]}x{images.shape[3]} are smaller than the {size}x{size} window")
    patches = np.lib.stride_tricks.sliding_window_view(images, (size, size), axis=(2, 3))
    return patches[:, :, ::stride, ::stride]


class Conv2D(Layer):
    """Slide small filters over an image, each looking for one pattern.

    Every filter gives one channel of the output, bright where its pattern is found.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ):
        if min(in_channels, out_channels, kernel_size, stride) < 1 or padding < 0:
            raise ValueError("Conv2D sizes must be >= 1 and padding >= 0")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        limit = np.sqrt(6.0 / ((in_channels + out_channels) * kernel_size ** 2))
        self.weight = Tensor(
            np.random.uniform(-limit, limit, size=(out_channels, in_channels, kernel_size, kernel_size)),
            requires_grad=True,
        )
        self.bias = Tensor.zeros(out_channels, requires_grad=True) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"Expected images of shape (samples, {self.in_channels}, height, width), got {x.shape}")

        size, stride, padding = self.kernel_size, self.stride, self.padding
        padded = np.pad(x.data, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
        patches = _windows(padded, size, stride)
        data = np.moveaxis(np.tensordot(patches, self.weight.data, axes=([1, 4, 5], [1, 2, 3])), -1, 1)
        if self.bias is not None:
            data = data + self.bias.data[:, None, None]

        out = Tensor(data, copy=False, requires_grad=True, _children=(x, *self.parameters()), _op="conv2d")

        def _backward() -> None:
            self.weight._accumulate_grad(np.tensordot(out.grad, patches, axes=([0, 2, 3], [0, 2, 3])))
            if self.bias is not None:
                self.bias._accumulate_grad(out.grad.sum(axis=(0, 2, 3)))
            if not x.requires_grad:
                return

            # Each output pixel sends its gradient back to the patch it came from.
            rows, columns = out.shape[2:]
            grad = np.zeros_like(padded, dtype=float)
            for i in range(size):
                for j in range(size):
                    share = np.tensordot(out.grad, self.weight.data[:, :, i, j], axes=([1], [0]))
                    grad[:, :, i : i + rows * stride : stride, j : j + columns * stride : stride] += np.moveaxis(share, -1, 1)
            height, width = x.shape[2:]
            x._accumulate_grad(grad[:, :, padding : padding + height, padding : padding + width])

        out._backward = _backward
        return out

    def parameters(self) -> list[Tensor]:
        return [self.weight] if self.bias is None else [self.weight, self.bias]


class MaxPool2D(Layer):
    """Shrink an image by keeping only the largest value of each window."""

    def __init__(self, size: int = 2, stride: int | None = None):
        self.size = size
        self.stride = size if stride is None else stride
        if min(self.size, self.stride) < 1:
            raise ValueError("MaxPool2D size and stride must be >= 1")

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected images of shape (samples, channels, height, width), got {x.shape}")

        patches = _windows(x.data, self.size, self.stride)
        patches = patches.reshape(*patches.shape[:4], -1)
        best = patches.argmax(axis=-1)
        data = np.take_along_axis(patches, best[..., None], axis=-1)[..., 0]
        out = Tensor(data, copy=False, requires_grad=x.requires_grad, _children=(x,), _op="maxpool2d")

        def _backward() -> None:
            # Only the pixel that won gets the gradient.
            samples, channels, rows, columns = np.indices(best.shape)
            rows = rows * self.stride + best // self.size
            columns = columns * self.stride + best % self.size
            grad = np.zeros_like(x.data, dtype=float)
            np.add.at(grad, (samples, channels, rows, columns), out.grad)
            x._accumulate_grad(grad)

        out._backward = _backward
        return out


class Flatten(Layer):
    """Turn each sample into a flat row, to go from ``Conv2D`` to ``Linear``."""

    def forward(self, x: Tensor) -> Tensor:
        return x.reshape(len(x), -1)
