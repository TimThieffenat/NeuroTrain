"""Layers with a memory, for sequences of shape ``(samples, time, features)``."""

from Core.activation import sigmoid, tanh
from Core.layer import Layer, Linear
from Core.tensor import Tensor, stack


class GRU(Layer):
    """Gated recurrent unit: reads a sequence step by step and keeps a memory.

    At every step, two gates between 0 and 1 decide what to do with the memory:

    - ``reset``: how much of the memory to use when imagining a new one;
    - ``update``: how much of the memory to replace with it.

    Returns the final memory, of shape ``(samples, hidden_size)``, or the memory
    at every step with ``return_sequences=True``, needed to stack several GRUs.
    """

    def __init__(self, input_size: int, hidden_size: int, return_sequences: bool = False):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.return_sequences = return_sequences

        # For each gate and the new memory: one layer reads the input, one the memory.
        self.update_input, self.update_memory = self._pair()
        self.reset_input, self.reset_memory = self._pair()
        self.new_input, self.new_memory = self._pair()

    def _pair(self) -> tuple[Linear, Linear]:
        return Linear(self.input_size, self.hidden_size), Linear(self.hidden_size, self.hidden_size, bias=False)

    def step(self, x: Tensor, memory: Tensor | None = None) -> Tensor:
        """Read one step, of shape ``(samples, input_size)``, and return the new memory.

        Use it to play a game live: keep the result and pass it to the next step.
        """

        if memory is None:
            memory = Tensor.zeros((len(x), self.hidden_size))
        update = sigmoid(self.update_input(x) + self.update_memory(memory))
        reset = sigmoid(self.reset_input(x) + self.reset_memory(memory))
        new = tanh(self.new_input(x) + self.new_memory(reset * memory))
        return memory + update * (new - memory)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[1] == 0 or x.shape[2] != self.input_size:
            raise ValueError(f"Expected sequences of shape (samples, time, {self.input_size}), got {x.shape}")

        memory = None
        memories: list[Tensor] = []
        for time in range(x.shape[1]):
            memory = self.step(x[:, time], memory)
            memories.append(memory)
        return stack(memories, axis=1) if self.return_sequences else memory

    def sublayers(self) -> dict[str, Linear]:
        """The six inner layers by name."""

        return {name: value for name, value in vars(self).items() if isinstance(value, Linear)}

    def parameters(self) -> list[Tensor]:
        return [parameter for layer in self.sublayers().values() for parameter in layer.parameters()]
