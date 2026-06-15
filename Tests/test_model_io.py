import json
from pathlib import Path

import numpy as np

from Core.activation import relu
from Core.dropout import Dropout
from Core.layer import Linear
from Core.model import NeuralNetwork
from Core.tensor import Tensor
from Export.model_io import load_model, save_model
from Tree.random_forest import RandomForestClassifier
from Tree.xgboost import XGBoostClassifier


def build_model(input_dim: int, hidden_dim: int, output_dim: int) -> NeuralNetwork:
    model = NeuralNetwork()
    model.add(Linear(input_dim, hidden_dim))
    model.add(relu)
    model.add(Linear(hidden_dim, output_dim))
    return model


def test_save_and_load_model_round_trip(tmp_path: Path):
    model = build_model(2, 4, 1)

    x = Tensor(np.array([[0.1, 0.2], [1.0, -1.0], [2.0, 3.0]]))
    y_before = model(x).numpy().copy()

    model_path = tmp_path / "model.json"
    save_model(model, model_path)

    loaded_model = load_model(model_path)
    y_after = loaded_model(x).numpy()

    assert np.allclose(y_before, y_after)


def test_saved_json_contains_layers_and_weights(tmp_path: Path):
    model = build_model(3, 5, 2)
    model_path = tmp_path / "model.json"

    save_model(model, model_path)
    payload = json.loads(model_path.read_text(encoding="utf-8"))

    assert payload["format"] == "neurotrain-model-v1"
    assert isinstance(payload["layers"], list)
    assert payload["layers"][0]["type"] == "Linear"
    assert "weight" in payload["layers"][0]


def test_save_model_ignores_dropout_layers(tmp_path: Path):
    model = NeuralNetwork()
    model.add(Linear(3, 4))
    model.add(relu)
    model.add(Dropout(0.5))
    model.add(Linear(4, 2))

    model_path = tmp_path / "model_with_dropout.json"
    save_model(model, model_path)
    payload = json.loads(model_path.read_text(encoding="utf-8"))

    layer_types = [layer["type"] for layer in payload["layers"]]
    assert "Dropout" not in layer_types
    assert layer_types == ["Linear", "Activation", "Linear"]


def test_save_and_load_random_forest_round_trip(tmp_path: Path):
    rng = np.random.default_rng(42)
    x = Tensor(rng.normal(size=(60, 4)).astype(np.float32))
    y_idx = (x.numpy()[:, 0] + x.numpy()[:, 1] > 0).astype(int)
    y = Tensor(np.eye(2, dtype=np.float32)[y_idx])

    model = RandomForestClassifier(
        n_trees=3,
        max_depth=4,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=123,
        bootstrap=True,
    )
    model.fit(x, y)

    model_path = tmp_path / "rf_model.json"
    save_model(model, model_path)

    loaded_model = load_model(model_path)
    pred_before = model.predict(x).numpy()
    pred_after = loaded_model.predict(x).numpy()

    assert np.allclose(pred_before, pred_after)


def test_save_and_load_xgboost_round_trip(tmp_path: Path):
    rng = np.random.default_rng(123)
    x = Tensor(rng.normal(size=(80, 4)).astype(np.float32))
    combined = x.numpy()[:, 0] - 0.75 * x.numpy()[:, 1] + 0.5 * x.numpy()[:, 2]
    y_idx = np.minimum(np.digitize(combined, bins=[-0.5, 0.5]), 2)
    y = Tensor(np.eye(3, dtype=np.float32)[y_idx])

    model = XGBoostClassifier(
        n_rounds=8,
        learning_rate=0.2,
        max_depth=2,
        subsample=0.85,
        split_strategy="unique",
        random_state=321,
    )
    model.fit(x, y)

    model_path = tmp_path / "xgb_model.json"
    save_model(model, model_path)

    loaded_model = load_model(model_path)
    proba_before = model.predict_proba(x).numpy()
    proba_after = loaded_model.predict_proba(x).numpy()

    assert np.allclose(proba_before, proba_after)
