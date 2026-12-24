"""Model serialization utilities (JSON) for NeuroTrain."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from Cluster.dbscan import DBSCAN
from Cluster.kmeans import KMeans
from Core.activation import relu, sigmoid, softmax, tanh
from Core.convolution import Conv2D, Flatten, MaxPool2D
from Core.dropout import Dropout
from Core.layer import Activation, Layer, Linear
from Core.model import Model, NeuralNetwork
from Core.normalization import BatchNorm, InstanceNorm, LayerNorm
from Core.recurrent import GRU
from Core.tensor import Tensor
from Neighbors.knn import KNeighborsClassifier
from Reduction.pca import PCA
from Tree.cart import TreeNode
from Tree.decision_tree import DecisionTreeClassifier
from Tree.random_forest import RandomForestClassifier
from Tree.regression_tree import RegressionTreeRegressor
from Tree.xgboost import XGBoostClassifier

_FORMAT_VERSION = "neurotrain-model-v1"

_ACTIVATION_REGISTRY = {
    "relu": relu,
    "sigmoid": sigmoid,
    "softmax": softmax,
    "tanh": tanh,
}


def _serialize_layer(layer: Layer) -> dict[str, Any]:
    if isinstance(layer, Linear):
        payload: dict[str, Any] = {
            "type": "Linear",
            "in_features": layer.in_features,
            "out_features": layer.out_features,
            "use_bias": layer.bias is not None,
            "weight": layer.weight.numpy().tolist(),
        }
        if layer.bias is not None:
            payload["bias"] = layer.bias.numpy().tolist()
        return payload

    if isinstance(layer, Activation):
        if layer.name not in _ACTIVATION_REGISTRY:
            supported = ", ".join(sorted(_ACTIVATION_REGISTRY))
            raise ValueError(f"Cannot save activation '{layer.name}'. Supported activations: {supported}")
        return {
            "type": "Activation",
            "name": layer.name,
        }

    if isinstance(layer, Conv2D):
        return {
            "type": "Conv2D",
            "in_channels": layer.in_channels,
            "out_channels": layer.out_channels,
            "kernel_size": layer.kernel_size,
            "stride": layer.stride,
            "padding": layer.padding,
            "weight": layer.weight.numpy().tolist(),
            "bias": None if layer.bias is None else layer.bias.numpy().tolist(),
        }

    if isinstance(layer, MaxPool2D):
        return {"type": "MaxPool2D", "size": layer.size, "stride": layer.stride}

    if isinstance(layer, Flatten):
        return {"type": "Flatten"}

    if isinstance(layer, GRU):
        return {
            "type": "GRU",
            "input_size": layer.input_size,
            "hidden_size": layer.hidden_size,
            "return_sequences": layer.return_sequences,
            **{name: _serialize_layer(sublayer) for name, sublayer in layer.sublayers().items()},
        }

    if isinstance(layer, BatchNorm):
        return {
            "type": "BatchNorm",
            "num_features": layer.num_features,
            "eps": layer.eps,
            "momentum": layer.momentum,
            "gamma": layer.gamma.numpy().tolist(),
            "beta": layer.beta.numpy().tolist(),
            "running_mean": layer.running_mean.tolist(),
            "running_var": layer.running_var.tolist(),
        }

    if isinstance(layer, (LayerNorm, InstanceNorm)):
        return {
            "type": type(layer).__name__,
            "num_features": layer.num_features,
            "eps": layer.eps,
            "gamma": layer.gamma.numpy().tolist(),
            "beta": layer.beta.numpy().tolist(),
        }

    raise ValueError(f"Unsupported layer type for serialization: {type(layer).__name__}")


def _parameter(values: list) -> Tensor:
    return Tensor(np.asarray(values, dtype=float), requires_grad=True)


def _deserialize_layer(payload: dict[str, Any]) -> Layer:
    layer_type = payload.get("type")

    if layer_type == "Linear":
        layer = Linear(
            payload["in_features"],
            payload["out_features"],
            bias=payload.get("use_bias", True),
        )
        layer.weight = _parameter(payload["weight"])
        if layer.bias is not None:
            layer.bias = _parameter(payload["bias"])
        return layer

    if layer_type == "Activation":
        name = str(payload["name"])
        function = _ACTIVATION_REGISTRY.get(name)
        if function is None:
            supported = ", ".join(sorted(_ACTIVATION_REGISTRY))
            raise ValueError(
                f"Unsupported activation '{name}' in JSON. Supported activations: {supported}"
            )
        return Activation(function=function, name=name)

    if layer_type == "Conv2D":
        layer = Conv2D(
            payload["in_channels"],
            payload["out_channels"],
            payload["kernel_size"],
            stride=payload["stride"],
            padding=payload["padding"],
            bias=payload["bias"] is not None,
        )
        layer.weight = _parameter(payload["weight"])
        if layer.bias is not None:
            layer.bias = _parameter(payload["bias"])
        return layer

    if layer_type == "MaxPool2D":
        return MaxPool2D(payload["size"], payload["stride"])

    if layer_type == "Flatten":
        return Flatten()

    if layer_type == "GRU":
        layer = GRU(payload["input_size"], payload["hidden_size"], payload["return_sequences"])
        for name in layer.sublayers():
            setattr(layer, name, _deserialize_layer(payload[name]))
        return layer

    if layer_type == "BatchNorm":
        layer = BatchNorm(
            payload["num_features"],
            eps=payload.get("eps", 1e-5),
            momentum=payload.get("momentum", 0.9),
        )
        layer.gamma = _parameter(payload["gamma"])
        layer.beta = _parameter(payload["beta"])
        layer.running_mean = np.asarray(payload["running_mean"], dtype=float)
        layer.running_var = np.asarray(payload["running_var"], dtype=float)
        return layer

    if layer_type in ("LayerNorm", "InstanceNorm"):
        layer_class = LayerNorm if layer_type == "LayerNorm" else InstanceNorm
        layer = layer_class(payload["num_features"], eps=payload.get("eps", 1e-5))
        layer.gamma = _parameter(payload["gamma"])
        layer.beta = _parameter(payload["beta"])
        return layer

    raise ValueError(f"Unsupported layer type in JSON: {layer_type}")


def _serialize_node(node: TreeNode, content: str) -> dict[str, Any]:
    """Describe a tree from this node down. ``content`` is the name given to the value of the nodes."""

    return {
        "is_leaf": node.is_leaf,
        content: np.asarray(node.value, dtype=float).tolist(),
        "feature_index": None if node.is_leaf else int(node.feature_index),
        "threshold": None if node.is_leaf else float(node.threshold),
        "left": None if node.is_leaf else _serialize_node(node.left, content),
        "right": None if node.is_leaf else _serialize_node(node.right, content),
    }


def _deserialize_node(payload: dict[str, Any], content: str) -> TreeNode:
    value = payload[content]
    node = TreeNode(np.asarray(value, dtype=float) if isinstance(value, list) else value)
    if not payload["is_leaf"]:
        node.is_leaf = False
        node.feature_index = payload["feature_index"]
        node.threshold = payload["threshold"]
        node.left = _deserialize_node(payload["left"], content)
        node.right = _deserialize_node(payload["right"], content)
    return node


def _params(model: Model, *names: str) -> dict[str, Any]:
    """The options a model was created with, to create it again."""

    return {name: getattr(model, name) for name in names}


def _serialize_decision_tree(model: DecisionTreeClassifier) -> dict[str, Any]:
    return {
        "model_type": "DecisionTreeClassifier",
        "params": _params(
            model,
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "criterion",
            "split_strategy",
            "max_split_candidates",
            "random_state",
        ),
        "classes": model.classes_.tolist(),
        "n_classes": model.n_classes_,
        "root": _serialize_node(model.root, "class_counts"),
    }


def _deserialize_decision_tree(payload: dict[str, Any]) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(**payload["params"])
    model.classes_ = np.asarray(payload["classes"], dtype=int)
    model.n_classes_ = payload["n_classes"]
    model.root = _deserialize_node(payload["root"], "class_counts")
    model._mark_fitted()
    return model


def _serialize_random_forest(model: RandomForestClassifier) -> dict[str, Any]:
    return {
        "model_type": "RandomForestClassifier",
        "params": _params(
            model,
            "n_trees",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "max_features",
            "criterion",
            "split_strategy",
            "max_split_candidates",
            "random_state",
            "bootstrap",
        ),
        "classes": model.classes_.tolist(),
        "n_classes": model.n_classes_,
        "trees": [
            {"feature_indices": feature_indices.tolist(), "tree": _serialize_decision_tree(tree)}
            for tree, feature_indices in zip(model.trees, model.feature_indices_per_tree)
        ],
    }


def _deserialize_random_forest(payload: dict[str, Any]) -> RandomForestClassifier:
    model = RandomForestClassifier(**payload["params"])
    model.classes_ = np.asarray(payload["classes"], dtype=int)
    model.n_classes_ = payload["n_classes"]
    model.trees = [_deserialize_decision_tree(item["tree"]) for item in payload["trees"]]
    model.feature_indices_per_tree = [np.asarray(item["feature_indices"], dtype=int) for item in payload["trees"]]
    model._mark_fitted()
    return model


def _serialize_regression_tree(model: RegressionTreeRegressor) -> dict[str, Any]:
    return {
        "model_type": "RegressionTreeRegressor",
        "params": _params(
            model,
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "split_strategy",
            "max_split_candidates",
            "l2_regularization",
            "random_state",
        ),
        "root": _serialize_node(model.root, "value"),
    }


def _deserialize_regression_tree(payload: dict[str, Any]) -> RegressionTreeRegressor:
    model = RegressionTreeRegressor(**payload["params"])
    model.root = _deserialize_node(payload["root"], "value")
    model._mark_fitted()
    return model


def _serialize_xgboost(model: XGBoostClassifier) -> dict[str, Any]:
    return {
        "model_type": "XGBoostClassifier",
        "params": _params(
            model,
            "n_rounds",
            "learning_rate",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "subsample",
            "split_strategy",
            "max_split_candidates",
            "l2_regularization",
            "random_state",
            "verbose",
            "min_child_weight",
        ),
        "classes": model.classes_.tolist(),
        "n_classes": model.n_classes_,
        "base_scores": model.base_scores_.tolist(),
        "boosters": [[_serialize_regression_tree(tree) for tree in trees] for trees in model.boosters_],
    }


def _deserialize_xgboost(payload: dict[str, Any]) -> XGBoostClassifier:
    model = XGBoostClassifier(**payload["params"])
    model.classes_ = np.asarray(payload["classes"], dtype=int)
    model.n_classes_ = payload["n_classes"]
    model.base_scores_ = np.asarray(payload["base_scores"], dtype=np.float32)
    model.boosters_ = [[_deserialize_regression_tree(tree) for tree in trees] for trees in payload["boosters"]]
    model._mark_fitted()
    return model


def _serialize_knn(model: KNeighborsClassifier) -> dict[str, Any]:
    return {
        "model_type": "KNeighborsClassifier",
        "k": model.k,
        "n_classes": model.n_classes_,
        "x": model.x_.tolist(),
        "labels": model.labels_.tolist(),
    }


def _deserialize_knn(payload: dict[str, Any]) -> KNeighborsClassifier:
    model = KNeighborsClassifier(k=payload["k"])
    model.n_classes_ = payload["n_classes"]
    model.x_ = np.asarray(payload["x"], dtype=float)
    model.labels_ = np.asarray(payload["labels"], dtype=int)
    model._mark_fitted()
    return model


def _serialize_kmeans(model: KMeans) -> dict[str, Any]:
    return {
        "model_type": "KMeans",
        "k": model.k,
        "max_iter": model.max_iter,
        "random_state": model.random_state,
        "inertia": model.inertia_,
        "history": [centers.tolist() for centers in model.history_],
    }


def _deserialize_kmeans(payload: dict[str, Any]) -> KMeans:
    model = KMeans(k=payload["k"], max_iter=payload["max_iter"], random_state=payload["random_state"])
    model.inertia_ = payload["inertia"]
    model.history_ = [np.asarray(centers, dtype=float) for centers in payload["history"]]
    model.centers_ = model.history_[-1]
    model._mark_fitted()
    return model


def _serialize_dbscan(model: DBSCAN) -> dict[str, Any]:
    return {
        "model_type": "DBSCAN",
        "eps": model.eps,
        "min_samples": model.min_samples,
        "n_clusters": model.n_clusters_,
        "x": model.x_.tolist(),
        "labels": model.labels_.tolist(),
        "core": model.core_.tolist(),
        "order": model.order_.tolist(),
    }


def _deserialize_dbscan(payload: dict[str, Any]) -> DBSCAN:
    model = DBSCAN(eps=payload["eps"], min_samples=payload["min_samples"])
    model.n_clusters_ = payload["n_clusters"]
    model.x_ = np.asarray(payload["x"], dtype=float)
    model.labels_ = np.asarray(payload["labels"], dtype=int)
    model.core_ = np.asarray(payload["core"], dtype=bool)
    model.order_ = np.asarray(payload["order"], dtype=int)
    model._mark_fitted()
    return model


def _serialize_pca(model: PCA) -> dict[str, Any]:
    return {
        "model_type": "PCA",
        "mean": model.mean_.tolist(),
        "components": model.components_.tolist(),
        "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
    }


def _deserialize_pca(payload: dict[str, Any]) -> PCA:
    model = PCA(n_components=len(payload["components"]))
    model.mean_ = np.asarray(payload["mean"], dtype=float)
    model.components_ = np.asarray(payload["components"], dtype=float)
    model.explained_variance_ratio_ = np.asarray(payload["explained_variance_ratio"], dtype=float)
    model._mark_fitted()
    return model


# How to save and load each type of model.
_ESTIMATORS = {
    DecisionTreeClassifier: (_serialize_decision_tree, _deserialize_decision_tree),
    RandomForestClassifier: (_serialize_random_forest, _deserialize_random_forest),
    RegressionTreeRegressor: (_serialize_regression_tree, _deserialize_regression_tree),
    XGBoostClassifier: (_serialize_xgboost, _deserialize_xgboost),
    KNeighborsClassifier: (_serialize_knn, _deserialize_knn),
    KMeans: (_serialize_kmeans, _deserialize_kmeans),
    DBSCAN: (_serialize_dbscan, _deserialize_dbscan),
    PCA: (_serialize_pca, _deserialize_pca),
}


def model_to_dict(model: Model) -> dict[str, Any]:
    """Describe a model (architecture and weights) with JSON types only."""

    if isinstance(model, NeuralNetwork):
        return {
            "format": _FORMAT_VERSION,
            "model_type": "NeuralNetwork",
            "model_class": model.__class__.__name__,
            # Dropout is a training-time regularization layer and should not be persisted.
            "layers": [_serialize_layer(layer) for layer in model.layers if not isinstance(layer, Dropout)],
        }

    for estimator, (serialize, _) in _ESTIMATORS.items():
        if isinstance(model, estimator):
            if not model.is_fitted:
                raise ValueError(f"Cannot serialize an unfitted {estimator.__name__}")
            return {"format": _FORMAT_VERSION, **serialize(model)}

    raise ValueError(f"Unsupported model type for serialization: {type(model).__name__}")


def model_from_dict(payload: dict[str, Any]) -> Model:
    """Rebuild a model described by ``model_to_dict``, ready to predict."""

    if payload.get("format") != _FORMAT_VERSION:
        raise ValueError(
            f"Unsupported model format: {payload.get('format')}. Expected '{_FORMAT_VERSION}'."
        )

    # The first JSON files had no model type.
    model_type = payload.get("model_type") or "NeuralNetwork"
    if model_type == "NeuralNetwork":
        layers = payload.get("layers")
        if not isinstance(layers, list):
            raise ValueError("Invalid model JSON: 'layers' must be a list")
        return NeuralNetwork([_deserialize_layer(layer) for layer in layers]).eval()

    for estimator, (_, deserialize) in _ESTIMATORS.items():
        if model_type == estimator.__name__:
            return deserialize(payload)

    raise ValueError(f"Unsupported model type in JSON: {model_type}")


def save_model(model: Model, file_path: str | Path) -> Path:
    """Save a model architecture and weights to JSON."""

    payload = model_to_dict(model)
    output_path = Path(file_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def load_model(file_path: str | Path) -> Model:
    """Load a model from JSON and return a model instance, ready to predict."""

    return model_from_dict(json.loads(Path(file_path).read_text(encoding="utf-8")))


def save_predictions(
    test_csv_path: str | Path,
    predictions: Tensor | np.ndarray,
    output_path: str | Path,
    class_names: list[str] | None = None,
    id_column: int = 0,
    delimiter: str = ",",
    skip_header: bool = False,
) -> None:
    """Save predictions with IDs to CSV.

    Extracts IDs from the test CSV, decodes one-hot predictions to class strings,
    and saves as CSV with columns: id, class.

    Args:
        test_csv_path: Path to test CSV (to extract IDs)
        predictions: Predictions array with shape (n_samples, n_classes)
        output_path: Path where to save the results CSV
        class_names: List of class names (from training dataset.class_names).
                    If None, uses 'class_0', 'class_1', ...
        id_column: Column index containing IDs (default 0)
        delimiter: CSV delimiter
        skip_header: Whether to skip the first row of test CSV (header)
    """

    # Load test CSV to extract IDs
    test_data = np.genfromtxt(
        test_csv_path, delimiter=delimiter, dtype=str, comments=None, skip_header=int(skip_header), ndmin=2
    )

    # Extract IDs from specified column
    ids = test_data[:, id_column]

    # Decode predictions: take argmax to get class indices
    predictions = np.asarray(predictions)
    class_indices = np.argmax(predictions, axis=1)
    if len(ids) != len(class_indices):
        raise ValueError(f"The CSV has {len(ids)} samples, but there are {len(class_indices)} predictions")

    # Use provided class names or generate default ones
    if class_names is None:
        class_names = [f"class_{i}" for i in range(predictions.shape[1])]

    # Map indices to class names
    predicted_classes = [class_names[int(idx)] for idx in class_indices]

    # Ensure output directory exists
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write results to CSV
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"id{delimiter}class\n")
        for id_val, pred_class in zip(ids, predicted_classes):
            f.write(f"{id_val}{delimiter}{pred_class}\n")
