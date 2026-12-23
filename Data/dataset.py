"""Dataset utilities for training loops."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from Core.tensor import Tensor


@dataclass
class Dataset:
    """Container for input features ``x`` and targets ``y``.

    Attributes:
        x: Input features tensor
        y: Target values tensor
        class_names: Optional mapping of class indices to names (e.g., ['cat', 'dog'])
        categories: Texts replaced by numbers in each text feature, by feature position. See ``load_csv``.
    """

    x: Tensor
    y: Tensor
    class_names: list[str] | None = None
    categories: dict[int, list[str]] | None = None

    def __post_init__(self) -> None:
        if len(self.x) != len(self.y):
            raise ValueError("x and y must have the same number of samples")

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int | slice) -> tuple[Tensor, Tensor]:
        return self.x[index], self.y[index]

    def batches(self, batch_size: int, shuffle: bool = True) -> Iterator[tuple[Tensor, Tensor]]:
        """Yield mini-batches as ``(x_batch, y_batch)``."""

        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")

        indices = np.arange(len(self))
        if shuffle:
            np.random.shuffle(indices)

        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            yield self.x[batch_indices], self.y[batch_indices]


def _to_numbers(column: np.ndarray, dtype: np.dtype) -> np.ndarray | None:
    """Convert a text column to numbers, empty cells to NaN. Returns None if it holds text."""

    empty = np.char.strip(column) == ""
    if not empty.all():
        column = np.where(empty, "nan", column)
    try:
        return column.astype(dtype)
    except ValueError:
        return None


def _to_codes(column: np.ndarray, names: list[str]) -> np.ndarray:
    """Replace each text by its position in ``names``, which is sorted."""

    unknown = sorted(set(column.tolist()) - set(names))
    if unknown:
        raise ValueError(f"Unknown categories: {unknown}. Known categories: {names}")
    return np.searchsorted(names, column)


def _column_indices(columns: int | Iterable[int], n_columns: int, name: str) -> list[int]:
    """Turn one or several column numbers, possibly counted from the end, into positions."""

    columns = [columns] if isinstance(columns, int) else list(columns)
    if any(not -n_columns <= column < n_columns for column in columns):
        raise IndexError(f"{name} column index out of range")
    columns = [column % n_columns for column in columns]
    if len(set(columns)) != len(columns):
        raise ValueError(f"{name}_columns contains duplicates")
    return columns


def load_csv(
    file_path: str | Path,
    target_columns: int | list[int] | tuple[int, ...] | None = -1,
    delimiter: str = ",",
    skip_header: bool = False,
    dtype: type | np.dtype = np.float64,
    id_columns: int | list[int] | tuple[int, ...] | None = None,
    categories: dict[int, list[str]] | None = None,
) -> Dataset:
    """Load a CSV file and return a ``Dataset``.

    By default, the last column is treated as target and all others as features.
    ID columns (if specified) are dropped before any processing.

    If target_columns=None, all columns (except id_columns) are treated as features,
    and a dummy target column of zeros is created.

    An empty cell in a column of numbers becomes NaN. Text features become numbers,
    and text targets one-hot classes. The numbers depend on the texts found in the
    file: to load a second file for the same model, pass the ``categories`` of the
    first dataset, so that each text keeps its number.
    """

    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    data = np.genfromtxt(
        path,
        delimiter=delimiter,
        dtype=str,
        comments=None,
        skip_header=1 if skip_header else 0,
        ndmin=2,
    )
    n_columns = data.shape[1]
    if n_columns < 2:
        raise ValueError("CSV must contain at least 2 columns")

    ids = [] if id_columns is None else _column_indices(id_columns, n_columns, "id")
    targets = [] if target_columns is None else _column_indices(target_columns, n_columns, "target")
    if target_columns is not None and not targets:
        raise ValueError("target_columns cannot be empty")
    if set(ids) & set(targets):
        raise ValueError("A column cannot be both an ID and a target")
    features = [column for column in range(n_columns) if column not in ids + targets]
    if not features:
        raise ValueError("No feature columns left after selecting targets")

    dtype = np.dtype(dtype)
    can_encode = np.issubdtype(dtype, np.floating)

    known = categories or {}
    found: dict[int, list[str]] = {}
    x = np.empty((len(data), len(features)), dtype=dtype)
    for position, column in enumerate(features):
        numbers = None if position in known else _to_numbers(data[:, column], dtype)
        if numbers is None:
            if not can_encode:
                raise ValueError("String feature columns require a floating dtype for label encoding")
            if categories is not None and position not in known:
                raise ValueError(f"Feature {position} holds text, but has no known categories")
            found[position] = known.get(position) or np.unique(data[:, column]).tolist()
            numbers = _to_codes(data[:, column], found[position])
        x[:, position] = numbers

    if not targets:
        return Dataset(Tensor(x), Tensor.zeros((len(data), 1), dtype=dtype), categories=found)

    class_names: list[str] | None = None
    target_blocks: list[np.ndarray] = []
    for column in targets:
        numbers = _to_numbers(data[:, column], dtype)
        if numbers is not None:
            target_blocks.append(numbers.reshape(-1, 1))
            continue
        if not can_encode:
            raise ValueError("String target columns require a floating dtype for one-hot encoding")
        names, classes = np.unique(data[:, column], return_inverse=True)
        target_blocks.append(np.eye(len(names), dtype=dtype)[classes])
        # Class names come from the first text target.
        class_names = class_names or names.tolist()

    y = np.concatenate(target_blocks, axis=1)
    return Dataset(Tensor(x), Tensor(y), class_names=class_names, categories=found)


def train_val_split(
    dataset: Dataset,
    val_ratio: float = 0.2,
    shuffle: bool = True,
) -> tuple[Dataset, Dataset]:
    """Split a dataset into train and validation datasets."""

    if not isinstance(dataset, Dataset):
        raise TypeError("dataset must be a Dataset instance")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")

    indices = np.arange(len(dataset))
    if shuffle:
        np.random.shuffle(indices)

    val_size = int(len(indices) * val_ratio)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_dataset, val_dataset = (
        Dataset(dataset.x[rows], dataset.y[rows], class_names=dataset.class_names, categories=dataset.categories)
        for rows in (train_indices, val_indices)
    )
    return train_dataset, val_dataset
