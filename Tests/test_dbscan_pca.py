"""Tests for DBSCAN and PCA."""

import numpy as np
import pytest

from Cluster.dbscan import DBSCAN
from Core.tensor import Tensor
from Export.model_io import load_model, save_model
from Reduction.pca import PCA


def rings() -> tuple[np.ndarray, np.ndarray]:
    """Two circles, one inside the other: k-means cannot separate them."""
    angles = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    circle = np.c_[np.cos(angles), np.sin(angles)]
    return np.r_[circle, circle * 5], np.repeat([0, 1], 60)


def test_dbscan_separates_rings_and_leaves_outliers_alone():
    x, labels = rings()
    model = DBSCAN(eps=0.8, min_samples=3).fit(Tensor(np.r_[x, [[20.0, 20.0]]]))
    assert model.labels_.tolist() == [*labels.tolist(), -1]
    assert model.n_clusters_ == 2


def test_dbscan_border_sample_joins_but_does_not_spread():
    # 2.0 touches the group but has too few neighbors to pull 3.0 in.
    x = Tensor([[0.0], [0.5], [1.0], [2.0], [3.0]])
    model = DBSCAN(eps=1.0, min_samples=4).fit(x)
    assert model.labels_.tolist() == [0, 0, 0, 0, -1]
    assert model.core_.tolist() == [False, False, True, False, False]


def test_dbscan_keeps_the_order_in_which_samples_join():
    x, _ = rings()
    model = DBSCAN(eps=0.8, min_samples=3).fit(Tensor(x))
    assert sorted(model.order_.tolist()) == list(range(120))
    # Each new sample is close to one that already joined, except a group's first.
    for position, sample in enumerate(model.order_):
        joined = [s for s in model.order_[:position] if model.labels_[s] == model.labels_[sample]]
        if joined:
            assert np.linalg.norm(x[joined] - x[sample], axis=1).min() <= 0.8


def test_dbscan_predicts_new_samples():
    x, _ = rings()
    model = DBSCAN(eps=0.8, min_samples=3).fit(Tensor(x))
    assert model.predict(Tensor([[1.1, 0.0], [0.0, 5.1], [20.0, 0.0]])).numpy().tolist() == [0, 1, -1]


def test_dbscan_without_any_group():
    model = DBSCAN(eps=0.1, min_samples=3).fit(Tensor([[0.0], [5.0]]))
    assert model.n_clusters_ == 0
    assert model.predict(Tensor([[0.0]])).numpy().tolist() == [-1]


@pytest.mark.parametrize("options", [{"eps": 0.0}, {"min_samples": 0}])
def test_dbscan_refuses_bad_options(options):
    with pytest.raises(ValueError):
        DBSCAN(**options)


def test_pca_finds_the_main_direction():
    t = np.random.randn(200)
    x = np.c_[t, 2 * t] + np.random.randn(200, 2) * 0.01 + 7.0
    model = PCA(n_components=1).fit(Tensor(x))
    assert np.allclose(model.components_, [np.array([1.0, 2.0]) / np.sqrt(5)], atol=1e-2)
    assert model.explained_variance_ratio_[0] > 0.99
    assert np.allclose(model.inverse_transform(model.transform(Tensor(x))).numpy(), x, atol=0.05)


def test_pca_with_every_component_loses_nothing():
    x = np.random.randn(50, 3) @ np.random.randn(3, 3) + 4.0
    model = PCA(n_components=3).fit(Tensor(x))
    projected = model.transform(Tensor(x))
    assert np.allclose(model.inverse_transform(projected).numpy(), x)
    assert np.isclose(model.explained_variance_ratio_.sum(), 1.0)
    covariance = np.cov(projected.numpy().T)
    assert np.allclose(covariance, np.diag(np.diag(covariance)))


def test_pca_accepts_identical_samples():
    model = PCA(n_components=1).fit(Tensor(np.ones((4, 2))))
    assert model.explained_variance_ratio_.tolist() == [0.0]


@pytest.mark.parametrize("n_components", [0, 3])
def test_pca_refuses_an_impossible_number_of_components(n_components):
    with pytest.raises(ValueError, match="n_components"):
        PCA(n_components=n_components).fit(Tensor(np.random.randn(10, 2)))


@pytest.mark.parametrize("model", [DBSCAN(eps=0.8, min_samples=3), PCA(n_components=1)])
def test_models_save_and_load(tmp_path, model):
    x = Tensor(rings()[0])
    model.fit(x)
    loaded = load_model(save_model(model, tmp_path / "model.json"))
    assert np.array_equal(loaded.predict(x).numpy(), model.predict(x).numpy())
    if isinstance(model, DBSCAN):
        assert np.array_equal(loaded.order_, model.order_)
