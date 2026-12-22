"""Tests for random forest seeding, k-nearest neighbors and k-means."""

import json

import numpy as np
import pytest

from Cluster.kmeans import KMeans
from Core.tensor import Tensor
from Export.model_io import load_model, save_model
from Neighbors.knn import KNeighborsClassifier
from Tree.decision_tree import DecisionTreeClassifier
from Tree.random_forest import RandomForestClassifier


def blobs() -> tuple[np.ndarray, np.ndarray]:
    labels = np.repeat([0, 1, 2], 30)
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    return centers[labels] + np.random.randn(90, 2), labels


def forest_data() -> tuple[Tensor, Tensor]:
    x = np.random.randn(150, 9)
    return Tensor(x), Tensor((x[:, :1] + x[:, 1:2] > 0).astype(float))


def test_seeded_forest_has_different_trees_and_is_reproducible():
    x, y = forest_data()
    forests = [RandomForestClassifier(n_trees=8, max_depth=3, random_state=0).fit(x, y) for _ in range(2)]
    features = [tuple(f) for f in forests[0].feature_indices_per_tree]
    assert len(set(features)) > 1
    assert np.array_equal(forests[0].predict_proba(x).numpy(), forests[1].predict_proba(x).numpy())


def test_creating_a_tree_does_not_reset_the_global_random_state():
    np.random.seed(1)
    expected = np.random.rand(2)[1]
    np.random.seed(1)
    np.random.rand()
    DecisionTreeClassifier(random_state=5)
    RandomForestClassifier(random_state=5)
    assert np.random.rand() == expected


def test_forest_survives_a_class_missing_from_a_bootstrap():
    x = Tensor(np.random.randn(60, 4))
    y = Tensor(np.r_[np.zeros(30), np.ones(29), 2.0][:, None])
    forest = RandomForestClassifier(n_trees=5, max_depth=3, random_state=0).fit(x, y)
    assert forest.predict_proba(x).shape == (60, 3)


def test_fitting_a_forest_again_replaces_its_trees():
    x, y = forest_data()
    forest = RandomForestClassifier(n_trees=3, max_depth=2, random_state=0)
    forest.fit(x, y).fit(x, y)
    assert len(forest.trees) == 3


def test_knn_votes_among_the_nearest_points():
    x = Tensor([[0.0], [1.0], [2.0], [10.0], [11.0]])
    model = KNeighborsClassifier(k=3).fit(x, Tensor([[0.0], [0.0], [1.0], [1.0], [1.0]]))
    assert model.neighbors(Tensor([[0.4]])).tolist() == [[0, 1, 2]]
    assert np.allclose(model.predict_proba(Tensor([[0.4]])).numpy(), [[2 / 3, 1 / 3]])
    assert model.predict(Tensor([[0.4], [10.6]])).numpy().tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_knn_refuses_more_neighbors_than_points():
    with pytest.raises(ValueError, match="k"):
        KNeighborsClassifier(k=3).fit(Tensor([[0.0], [1.0]]), Tensor([[0.0], [1.0]]))


def test_kmeans_finds_separate_groups():
    x, labels = blobs()
    model = KMeans(k=3, random_state=0).fit(Tensor(x))
    found = model.predict(Tensor(x)).numpy()
    assert all(len(set(found[labels == label])) == 1 for label in range(3))
    assert len(set(found)) == 3


def test_kmeans_keeps_every_step_and_always_improves():
    x, _ = blobs()
    model = KMeans(k=3, random_state=0).fit(Tensor(x))
    errors = [((x[:, None] - centers) ** 2).sum(-1).min(1).sum() for centers in model.history_]
    assert len(errors) >= 2
    assert all(after <= before + 1e-9 for before, after in zip(errors, errors[1:]))
    assert np.array_equal(model.history_[-1], model.centers_)
    assert np.isclose(model.inertia_, errors[-1])


def test_kmeans_accepts_identical_points():
    model = KMeans(k=2, random_state=0).fit(Tensor(np.ones((5, 2))))
    assert np.allclose(model.centers_, 1.0)


def test_kmeans_refuses_more_groups_than_points():
    with pytest.raises(ValueError, match="k"):
        KMeans(k=3).fit(Tensor([[0.0], [1.0]]))


@pytest.mark.parametrize("model", [KNeighborsClassifier(k=3), KMeans(k=3, random_state=0)])
def test_classic_models_save_and_load(tmp_path, model):
    x, labels = blobs()
    if isinstance(model, KMeans):
        model.fit(Tensor(x))
    else:
        model.fit(Tensor(x), Tensor(labels[:, None]))
    path = save_model(model, tmp_path / "model.json")
    json.loads(path.read_text("utf-8"))
    assert np.array_equal(load_model(path).predict(Tensor(x)).numpy(), model.predict(Tensor(x)).numpy())
