"""Follow a training run: early stopping and history files.

Both work on their own, for example in a reinforcement learning loop.
"""

import json
import math
from pathlib import Path


class EarlyStopping:
    """Remember the best value and tell when it has stopped improving.

    ``mode`` is ``"min"`` for a loss and ``"max"`` for a score.

        stopper = EarlyStopping(patience=10, mode="max")
        if stopper.update(score):
            save_model(model, "best.json")
        if stopper.should_stop:
            break
    """

    def __init__(self, patience: int = 5, min_delta: float = 0.0, mode: str = "min"):
        if patience < 1:
            raise ValueError("patience must be >= 1")
        if min_delta < 0:
            raise ValueError("min_delta must be >= 0")
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")

        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = math.inf if mode == "min" else -math.inf
        self.waited = 0

    def update(self, value: float) -> bool:
        """Record a new value. Returns True when it is the best so far."""

        gain = self.best - value if self.mode == "min" else value - self.best
        if gain > self.min_delta:  # always False for NaN
            self.best = value
            self.waited = 0
            return True
        self.waited += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.waited >= self.patience


def save_history(history: list[dict[str, float]], file_path: str | Path) -> Path:
    """Write one record per epoch to JSON. NaN and infinity, which JSON lacks, become null."""

    rows = [
        {name: float(value) if math.isfinite(value) else None for name, value in row.items()}
        for row in history
    ]
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return output_path
