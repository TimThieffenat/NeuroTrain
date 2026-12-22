"""Principal component analysis."""

from typing import Optional

import numpy as np

from Core.model import Estimator
from Core.tensor import Tensor


class PCA(Estimator):
	"""Flatten samples onto the few directions along which they vary the most.

	``components_`` holds these directions, one per row, and
	``explained_variance_ratio_`` the share of the variation each one keeps.
	"""

	def __init__(self, n_components: int = 2):
		super().__init__()
		self.n_components = n_components

	def fit(self, x: Tensor, y: Optional[Tensor] = None) -> "PCA":
		"""Find the directions. ``y`` is ignored."""

		data = x.numpy().astype(float)
		if not 1 <= self.n_components <= min(data.shape):
			raise ValueError(f"n_components must be between 1 and {min(data.shape)}")

		self.mean_ = data.mean(axis=0)
		_, strengths, directions = np.linalg.svd(data - self.mean_, full_matrices=False)
		# A direction and its opposite are equivalent: always pick the same one.
		largest = np.abs(directions).argmax(axis=1)
		directions = directions * np.sign(directions[np.arange(len(directions)), largest])[:, None]

		variance = strengths ** 2
		self.components_ = directions[: self.n_components]
		self.explained_variance_ratio_ = variance[: self.n_components] / (variance.sum() or 1.0)
		self._mark_fitted()
		return self

	def transform(self, x: Tensor) -> Tensor:
		"""Position of each sample along the main directions."""

		if not self.is_fitted:
			raise ValueError("Model has not been fitted yet. Call fit() first.")
		return Tensor((x.numpy() - self.mean_) @ self.components_.T)

	def inverse_transform(self, x: Tensor) -> Tensor:
		"""Back to the original space, without what was flattened."""

		if not self.is_fitted:
			raise ValueError("Model has not been fitted yet. Call fit() first.")
		return Tensor(x.numpy() @ self.components_ + self.mean_)

	def predict(self, x: Tensor) -> Tensor:
		"""Same as ``transform``."""

		return self.transform(x)
