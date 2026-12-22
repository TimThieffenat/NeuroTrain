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
from Core.normalization import BatchNorm, LayerNorm, InstanceNorm
from Core.recurrent import GRU
from Core.tensor import Tensor
from Neighbors.knn import KNeighborsClassifier
from Reduction.pca import PCA
from Tree.decision_tree import DecisionTreeClassifier, TreeNode
from Tree.random_forest import RandomForestClassifier
from Tree.regression_tree import RegressionTreeNode, RegressionTreeRegressor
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

    if isinstance(layer, LayerNorm):
        return {
            "type": "LayerNorm",
            "num_features": layer.num_features,
            "eps": layer.eps,
            "gamma": layer.gamma.numpy().tolist(),
            "beta": layer.beta.numpy().tolist(),
        }

    if isinstance(layer, InstanceNorm):
        return {
            "type": "InstanceNorm",
            "num_features": layer.num_features,
            "eps": layer.eps,
            "gamma": layer.gamma.numpy().tolist(),
            "beta": layer.beta.numpy().tolist(),
        }

    raise ValueError(f"Unsupported layer type for serialization: {type(layer).__name__}")


def _deserialize_layer(payload: dict[str, Any]) -> Layer:
    layer_type = payload.get("type")

    if layer_type == "Linear":
        layer = Linear(
            in_features=int(payload["in_features"]),
            out_features=int(payload["out_features"]),
            bias=bool(payload.get("use_bias", True)),
        )
        layer.weight = Tensor(np.asarray(payload["weight"], dtype=float), requires_grad=True)

        if payload.get("use_bias", True):
            layer.bias = Tensor(np.asarray(payload["bias"], dtype=float), requires_grad=True)
        else:
            layer.bias = None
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
        layer.weight = Tensor(np.asarray(payload["weight"], dtype=float), requires_grad=True)
        if layer.bias is not None:
            layer.bias = Tensor(np.asarray(payload["bias"], dtype=float), requires_grad=True)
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
            num_features=int(payload["num_features"]),
            eps=float(payload.get("eps", 1e-5)),
            momentum=float(payload.get("momentum", 0.9)),
        )
        layer.gamma = Tensor(np.asarray(payload["gamma"], dtype=float), requires_grad=True)
        layer.beta = Tensor(np.asarray(payload["beta"], dtype=float), requires_grad=True)
        layer.running_mean = np.asarray(payload["running_mean"], dtype=float)
        layer.running_var = np.asarray(payload["running_var"], dtype=float)
        return layer

    if layer_type == "LayerNorm":
        layer = LayerNorm(
            num_features=int(payload["num_features"]),
            eps=float(payload.get("eps", 1e-5)),
        )
        layer.gamma = Tensor(np.asarray(payload["gamma"], dtype=float), requires_grad=True)
        layer.beta = Tensor(np.asarray(payload["beta"], dtype=float), requires_grad=True)
        return layer

    if layer_type == "InstanceNorm":
        layer = InstanceNorm(
            num_features=int(payload["num_features"]),
            eps=float(payload.get("eps", 1e-5)),
        )
        layer.gamma = Tensor(np.asarray(payload["gamma"], dtype=float), requires_grad=True)
        layer.beta = Tensor(np.asarray(payload["beta"], dtype=float), requires_grad=True)
        return layer

    raise ValueError(f"Unsupported layer type in JSON: {layer_type}")


def _serialize_tree_node(node: TreeNode | None) -> dict[str, Any] | None:
    if node is None:
        return None

    payload: dict[str, Any] = {
        "is_leaf": bool(node.is_leaf),
        "class_counts": None,
        "feature_index": None,
        "threshold": None,
        "left": None,
        "right": None,
    }

    if node.class_counts is not None:
        payload["class_counts"] = np.asarray(node.class_counts, dtype=float).tolist()

    if not node.is_leaf:
        payload["feature_index"] = int(node.feature_index)
        payload["threshold"] = float(node.threshold)
        payload["left"] = _serialize_tree_node(node.left)
        payload["right"] = _serialize_tree_node(node.right)

    return payload


def _deserialize_tree_node(payload: dict[str, Any] | None) -> TreeNode | None:
    if payload is None:
        return None

    node = TreeNode()
    node.is_leaf = bool(payload.get("is_leaf", False))

    class_counts = payload.get("class_counts")
    if class_counts is not None:
        node.class_counts = np.asarray(class_counts, dtype=float)

    if not node.is_leaf:
        node.feature_index = int(payload["feature_index"])
        node.threshold = float(payload["threshold"])
        node.left = _deserialize_tree_node(payload.get("left"))
        node.right = _deserialize_tree_node(payload.get("right"))

    return node


def _serialize_regression_tree_node(
    node: RegressionTreeNode | None,
) -> dict[str, Any] | None:
    if node is None:
        return None

    payload: dict[str, Any] = {
        "is_leaf": bool(node.is_leaf),
        "value": None if node.value is None else float(node.value),
        "feature_index": None,
        "threshold": None,
        "left": None,
        "right": None,
    }

    if not node.is_leaf:
        payload["feature_index"] = int(node.feature_index)
        payload["threshold"] = float(node.threshold)
        payload["left"] = _serialize_regression_tree_node(node.left)
        payload["right"] = _serialize_regression_tree_node(node.right)

    return payload


def _deserialize_regression_tree_node(
    payload: dict[str, Any] | None,
) -> RegressionTreeNode | None:
    if payload is None:
        return None

    node = RegressionTreeNode()
    node.is_leaf = bool(payload.get("is_leaf", False))

    value = payload.get("value")
    if value is not None:
        node.value = float(value)

    if not node.is_leaf:
        node.feature_index = int(payload["feature_index"])
        node.threshold = float(payload["threshold"])
        node.left = _deserialize_regression_tree_node(payload.get("left"))
        node.right = _deserialize_regression_tree_node(payload.get("right"))

    return node


def _serialize_decision_tree_model(model: DecisionTreeClassifier) -> dict[str, Any]:
    if not model.is_fitted:
        raise ValueError("Cannot serialize an unfitted DecisionTreeClassifier")

    return {
        "model_type": "DecisionTreeClassifier",
        "params": {
            "max_depth": model.max_depth,
            "min_samples_split": model.min_samples_split,
            "min_samples_leaf": model.min_samples_leaf,
            "criterion": model.criterion,
            "split_strategy": model.split_strategy,
            "max_split_candidates": model.max_split_candidates,
            "random_state": model.random_state,
        },
        "classes": np.asarray(model.classes_, dtype=int).tolist(),
        "n_classes": int(model.n_classes_),
        "root": _serialize_tree_node(model.root),
    }


def _deserialize_decision_tree_model(payload: dict[str, Any]) -> DecisionTreeClassifier:
    params = payload.get("params", {})
    model = DecisionTreeClassifier(
        max_depth=params.get("max_depth"),
        min_samples_split=int(params.get("min_samples_split", 2)),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        criterion=str(params.get("criterion", "gini")),
        split_strategy=str(params.get("split_strategy", "quantile")),
        max_split_candidates=int(params.get("max_split_candidates", 128)),
        random_state=params.get("random_state"),
    )

    model.classes_ = np.asarray(payload.get("classes", []), dtype=int)
    model.n_classes_ = int(payload.get("n_classes", len(model.classes_)))
    model.root = _deserialize_tree_node(payload.get("root"))
    model._mark_fitted()
    return model


def _serialize_random_forest_model(model: RandomForestClassifier) -> dict[str, Any]:
    if not model.is_fitted:
        raise ValueError("Cannot serialize an unfitted RandomForestClassifier")

    trees_payload: list[dict[str, Any]] = []
    for tree, feature_indices in zip(model.trees, model.feature_indices_per_tree):
        trees_payload.append(
            {
                "feature_indices": np.asarray(feature_indices, dtype=int).tolist(),
                "tree": _serialize_decision_tree_model(tree),
            }
        )

    return {
        "model_type": "RandomForestClassifier",
        "params": {
            "n_trees": model.n_trees,
            "max_depth": model.max_depth,
            "min_samples_split": model.min_samples_split,
            "min_samples_leaf": model.min_samples_leaf,
            "max_features": model.max_features,
            "criterion": model.criterion,
            "split_strategy": model.split_strategy,
            "max_split_candidates": model.max_split_candidates,
            "random_state": model.random_state,
            "bootstrap": model.bootstrap,
        },
        "classes": np.asarray(model.classes_, dtype=int).tolist(),
        "n_classes": int(model.n_classes_),
        "trees": trees_payload,
    }


def _serialize_regression_tree_model(model: RegressionTreeRegressor) -> dict[str, Any]:
    if not model.is_fitted:
        raise ValueError("Cannot serialize an unfitted RegressionTreeRegressor")

    return {
        "model_type": "RegressionTreeRegressor",
        "params": {
            "max_depth": model.max_depth,
            "min_samples_split": model.min_samples_split,
            "min_samples_leaf": model.min_samples_leaf,
            "split_strategy": model.split_strategy,
            "max_split_candidates": model.max_split_candidates,
            "l2_regularization": model.l2_regularization,
            "random_state": model.random_state,
        },
        "root": _serialize_regression_tree_node(model.root),
    }


def _deserialize_regression_tree_model(payload: dict[str, Any]) -> RegressionTreeRegressor:
    params = payload.get("params", {})
    model = RegressionTreeRegressor(
        max_depth=params.get("max_depth"),
        min_samples_split=int(params.get("min_samples_split", 2)),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        split_strategy=str(params.get("split_strategy", "quantile")),
        max_split_candidates=int(params.get("max_split_candidates", 128)),
        l2_regularization=float(params.get("l2_regularization", 0.0)),
        random_state=params.get("random_state"),
    )

    model.root = _deserialize_regression_tree_node(payload.get("root"))
    model._mark_fitted()
    return model


def _serialize_xgboost_model(model: XGBoostClassifier) -> dict[str, Any]:
    if not model.is_fitted:
        raise ValueError("Cannot serialize an unfitted XGBoostClassifier")

    boosters_payload: list[list[dict[str, Any]]] = []
    for class_boosters in model.boosters_:
        boosters_payload.append(
            [_serialize_regression_tree_model(tree) for tree in class_boosters]
        )

    return {
        "model_type": "XGBoostClassifier",
        "params": {
            "n_rounds": model.n_rounds,
            "learning_rate": model.learning_rate,
            "max_depth": model.max_depth,
            "min_samples_split": model.min_samples_split,
            "min_samples_leaf": model.min_samples_leaf,
            "subsample": model.subsample,
            "split_strategy": model.split_strategy,
            "max_split_candidates": model.max_split_candidates,
            "l2_regularization": model.l2_regularization,
            "random_state": model.random_state,
            "verbose": model.verbose,
        },
        "classes": np.asarray(model.classes_, dtype=int).tolist(),
        "n_classes": int(model.n_classes_),
        "base_scores": np.asarray(model.base_scores_, dtype=float).tolist(),
        "boosters": boosters_payload,
    }


def _deserialize_random_forest_model(payload: dict[str, Any]) -> RandomForestClassifier:
    params = payload.get("params", {})
    model = RandomForestClassifier(
        n_trees=int(params.get("n_trees", 100)),
        max_depth=params.get("max_depth"),
        min_samples_split=int(params.get("min_samples_split", 2)),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        max_features=params.get("max_features", "sqrt"),
        criterion=str(params.get("criterion", "gini")),
        split_strategy=str(params.get("split_strategy", "quantile")),
        max_split_candidates=int(params.get("max_split_candidates", 128)),
        random_state=params.get("random_state"),
        bootstrap=bool(params.get("bootstrap", True)),
    )

    model.classes_ = np.asarray(payload.get("classes", []), dtype=int)
    model.n_classes_ = int(payload.get("n_classes", len(model.classes_)))

    trees_payload = payload.get("trees", [])
    model.trees = []
    model.feature_indices_per_tree = []
    for item in trees_payload:
        model.feature_indices_per_tree.append(np.asarray(item["feature_indices"], dtype=int))
        model.trees.append(_deserialize_decision_tree_model(item["tree"]))

    model._mark_fitted()
    return model


def _deserialize_xgboost_model(payload: dict[str, Any]) -> XGBoostClassifier:
    params = payload.get("params", {})
    model = XGBoostClassifier(
        n_rounds=int(params.get("n_rounds", 50)),
        learning_rate=float(params.get("learning_rate", 0.1)),
        max_depth=params.get("max_depth"),
        min_samples_split=int(params.get("min_samples_split", 2)),
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        subsample=float(params.get("subsample", 1.0)),
        split_strategy=str(params.get("split_strategy", "quantile")),
        max_split_candidates=int(params.get("max_split_candidates", 128)),
        l2_regularization=float(params.get("l2_regularization", 1.0)),
        random_state=params.get("random_state"),
        verbose=bool(params.get("verbose", False)),
    )

    model.classes_ = np.asarray(payload.get("classes", []), dtype=int)
    model.n_classes_ = int(payload.get("n_classes", len(model.classes_)))
    model.base_scores_ = np.asarray(payload.get("base_scores", []), dtype=np.float32)
    model.boosters_ = []
    for class_boosters in payload.get("boosters", []):
        model.boosters_.append(
            [_deserialize_regression_tree_model(tree_payload) for tree_payload in class_boosters]
        )

    model._mark_fitted()
    return model


def _serialize_knn_model(model: KNeighborsClassifier) -> dict[str, Any]:
    if not model.is_fitted:
        raise ValueError("Cannot serialize an unfitted KNeighborsClassifier")

    return {
        "model_type": "KNeighborsClassifier",
        "k": model.k,
        "n_classes": model.n_classes_,
        "x": model.x_.tolist(),
        "labels": model.labels_.tolist(),
    }


def _deserialize_knn_model(payload: dict[str, Any]) -> KNeighborsClassifier:
    model = KNeighborsClassifier(k=payload["k"])
    model.n_classes_ = payload["n_classes"]
    model.x_ = np.asarray(payload["x"], dtype=float)
    model.labels_ = np.asarray(payload["labels"], dtype=int)
    model._mark_fitted()
    return model


def _serialize_kmeans_model(model: KMeans) -> dict[str, Any]:
    if not model.is_fitted:
        raise ValueError("Cannot serialize an unfitted KMeans")

    return {
        "model_type": "KMeans",
        "k": model.k,
        "max_iter": model.max_iter,
        "random_state": model.random_state,
        "inertia": model.inertia_,
        "history": [centers.tolist() for centers in model.history_],
    }


def _deserialize_kmeans_model(payload: dict[str, Any]) -> KMeans:
    model = KMeans(k=payload["k"], max_iter=payload["max_iter"], random_state=payload["random_state"])
    model.inertia_ = payload["inertia"]
    model.history_ = [np.asarray(centers, dtype=float) for centers in payload["history"]]
    model.centers_ = model.history_[-1]
    model._mark_fitted()
    return model


def _serialize_dbscan_model(model: DBSCAN) -> dict[str, Any]:
    if not model.is_fitted:
        raise ValueError("Cannot serialize an unfitted DBSCAN")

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


def _deserialize_dbscan_model(payload: dict[str, Any]) -> DBSCAN:
    model = DBSCAN(eps=payload["eps"], min_samples=payload["min_samples"])
    model.n_clusters_ = payload["n_clusters"]
    model.x_ = np.asarray(payload["x"], dtype=float)
    model.labels_ = np.asarray(payload["labels"], dtype=int)
    model.core_ = np.asarray(payload["core"], dtype=bool)
    model.order_ = np.asarray(payload["order"], dtype=int)
    model._mark_fitted()
    return model


def _serialize_pca_model(model: PCA) -> dict[str, Any]:
    if not model.is_fitted:
        raise ValueError("Cannot serialize an unfitted PCA")

    return {
        "model_type": "PCA",
        "mean": model.mean_.tolist(),
        "components": model.components_.tolist(),
        "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
    }


def _deserialize_pca_model(payload: dict[str, Any]) -> PCA:
    model = PCA(n_components=len(payload["components"]))
    model.mean_ = np.asarray(payload["mean"], dtype=float)
    model.components_ = np.asarray(payload["components"], dtype=float)
    model.explained_variance_ratio_ = np.asarray(payload["explained_variance_ratio"], dtype=float)
    model._mark_fitted()
    return model


def model_to_dict(model: Model) -> dict[str, Any]:
    """Describe a model (architecture and weights) with JSON types only."""

    if isinstance(model, NeuralNetwork):
        # Dropout is a training-time regularization layer and should not be persisted.
        layers_payload = [
            _serialize_layer(layer)
            for layer in model.layers
            if not isinstance(layer, Dropout)
        ]
        payload = {
            "format": _FORMAT_VERSION,
            "model_type": "NeuralNetwork",
            "model_class": model.__class__.__name__,
            "layers": layers_payload,
        }
    elif isinstance(model, KNeighborsClassifier):
        payload = {
            "format": _FORMAT_VERSION,
            **_serialize_knn_model(model),
        }
    elif isinstance(model, KMeans):
        payload = {
            "format": _FORMAT_VERSION,
            **_serialize_kmeans_model(model),
        }
    elif isinstance(model, DBSCAN):
        payload = {
            "format": _FORMAT_VERSION,
            **_serialize_dbscan_model(model),
        }
    elif isinstance(model, PCA):
        payload = {
            "format": _FORMAT_VERSION,
            **_serialize_pca_model(model),
        }
    elif isinstance(model, RandomForestClassifier):
        payload = {
            "format": _FORMAT_VERSION,
            **_serialize_random_forest_model(model),
        }
    elif isinstance(model, XGBoostClassifier):
        payload = {
            "format": _FORMAT_VERSION,
            **_serialize_xgboost_model(model),
        }
    elif isinstance(model, RegressionTreeRegressor):
        payload = {
            "format": _FORMAT_VERSION,
            **_serialize_regression_tree_model(model),
        }
    elif isinstance(model, DecisionTreeClassifier):
        payload = {
            "format": _FORMAT_VERSION,
            **_serialize_decision_tree_model(model),
        }
    else:
        raise ValueError(f"Unsupported model type for serialization: {type(model).__name__}")

    return payload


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


def model_from_dict(payload: dict[str, Any]) -> Model:
    """Rebuild a model described by ``model_to_dict``, ready to predict."""

    if payload.get("format") != _FORMAT_VERSION:
        raise ValueError(
            f"Unsupported model format: {payload.get('format')}. Expected '{_FORMAT_VERSION}'."
        )

    model_type = payload.get("model_type")
    if model_type is None:
        # Backward compatibility with legacy JSON files.
        model_type = "NeuralNetwork"

    if model_type == "NeuralNetwork":
        layers_payload = payload.get("layers")
        if not isinstance(layers_payload, list):
            raise ValueError("Invalid model JSON: 'layers' must be a list")
        layers = [_deserialize_layer(item) for item in layers_payload]
        return NeuralNetwork(layers).eval()

    if model_type == "KNeighborsClassifier":
        return _deserialize_knn_model(payload)

    if model_type == "KMeans":
        return _deserialize_kmeans_model(payload)

    if model_type == "DBSCAN":
        return _deserialize_dbscan_model(payload)

    if model_type == "PCA":
        return _deserialize_pca_model(payload)

    if model_type == "RandomForestClassifier":
        return _deserialize_random_forest_model(payload)

    if model_type == "XGBoostClassifier":
        return _deserialize_xgboost_model(payload)

    if model_type == "RegressionTreeRegressor":
        return _deserialize_regression_tree_model(payload)

    if model_type == "DecisionTreeClassifier":
        return _deserialize_decision_tree_model(payload)

    raise ValueError(f"Unsupported model type in JSON: {model_type}")



def save_predictions(
    test_csv_path: str | Path,
    predictions: np.ndarray,
    output_path: str | Path,
    class_names: list[str] | None = None,
    id_column: int = 0,
    delimiter: str = ",",
    skip_header: bool = False,
) -> None:
    """
    Save predictions with IDs to CSV.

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
        test_csv_path, delimiter=delimiter, dtype=str, skip_header=int(skip_header)
    )

    if test_data.ndim == 1:
        test_data = test_data.reshape(-1, 1)

    # Extract IDs from specified column
    ids = test_data[:, id_column]

    # Decode predictions: take argmax to get class indices
    class_indices = np.argmax(predictions, axis=1)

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
