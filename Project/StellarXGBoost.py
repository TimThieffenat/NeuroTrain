"""
Stellar Classification Model Training using XGBoost-style Gradient Boosting

This script trains an XGBoost-style classifier to classify stellar objects
(GALAXY, STAR, QSO) using the StellarClassPrediction dataset.

The model uses:
  - One-vs-Rest gradient boosting for multi-class classification
  - Regression trees as weak learners
  - Learning-rate shrinkage and row subsampling
  - L2 regularization on leaf values
  - No dropout or normalization needed (tree-based model)

Execution modes:
  - training: Train and save a model
  - evaluation: Evaluate the model on validation data
  - inference: Make predictions on unlabeled test data and save results
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Core.loss import categorical_cross_entropy
from Data.dataset import load_csv, train_val_split
from Evaluation.eval import Tester
from Export.model_io import load_model, save_model, save_predictions
from Tree.xgboost import XGBoostClassifier

# ============================================================================
# CONFIGURATION
# ============================================================================

# File paths
data_path = "C:/Tim/NeuroT/Project/StellarClassPrediction/database/train.csv"
test_data_path = "C:/Tim/NeuroT/Project/StellarClassPrediction/database/test.csv"
model_path = "C:/Tim/NeuroT/Project/StellarClassPrediction/Models/stellar_xgboost.json"
result_path = "C:/Tim/NeuroT/Project/StellarClassPrediction/Results/predictions_xgb.csv"

# Execution flags
TRAIN = True      # Train a new model
EVAL = True       # Evaluate the trained model on validation data
INFERENCE = True  # Make predictions on test data

# Boosting profile for large tabular classification
RANDOM_STATE = 42
N_ROUNDS = 100
LEARNING_RATE = 0.1
MAX_DEPTH = 5
MIN_SAMPLES_SPLIT = 20
MIN_SAMPLES_LEAF = 10
SUBSAMPLE = 1
SPLIT_STRATEGY = "quantile"
MAX_SPLIT_CANDIDATES = 128
L2_REGULARIZATION = 1.0


# Larger eval batch reduces overhead in evaluation loop.
EVAL_BATCH_SIZE = 4096


# ============================================================================
# LOAD AND PREPARE DATA
# ============================================================================

# Load training data with ID column dropped
dataset = load_csv(
    data_path,
    target_columns=-1,  # Last column is the target (class label)
    delimiter=",",
    skip_header=True,
    id_columns=0,  # Drop the ID column (column 0)
)

# Split into training (80%) and validation (20%) datasets
train_dataset, val_dataset = train_val_split(dataset, val_ratio=0.2, shuffle=True)

print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
print(f"Input features: {train_dataset.x.shape[1]}, Output classes: {train_dataset.y.shape[1]}\n")

model = None


# ============================================================================
# TRAINING
# ============================================================================

if TRAIN:
    print("=" * 70)
    print("TRAINING XGBOOST-STYLE CLASSIFIER")
    print("=" * 70)

    xgb_model = XGBoostClassifier(
        n_rounds=N_ROUNDS,
        learning_rate=LEARNING_RATE,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        subsample=SUBSAMPLE,
        split_strategy=SPLIT_STRATEGY,
        max_split_candidates=MAX_SPLIT_CANDIDATES,
        l2_regularization=L2_REGULARIZATION,
        random_state=RANDOM_STATE,
        verbose=True,
    )

    print(
        f"Training XGBoost-style classifier with {N_ROUNDS} rounds, depth={MAX_DEPTH}, "
        f"learning_rate={LEARNING_RATE}, subsample={SUBSAMPLE}, "
        f"split={SPLIT_STRATEGY}({MAX_SPLIT_CANDIDATES})..."
    )
    xgb_model.fit(train_dataset.x, train_dataset.y)
    print("✓ Training complete\n")
    save_model(xgb_model, model_path)
    print(f"✓ Model saved to {model_path}\n")

    model = xgb_model

if model is None and (EVAL or INFERENCE):
    model = load_model(model_path)
    print(f"✓ Model loaded from {model_path}\n")


# ============================================================================
# EVALUATION
# ============================================================================

if EVAL:
    print("=" * 70)
    print("EVALUATION ON VALIDATION SET")
    print("=" * 70)

    tester = Tester(model=model, loss_fn=categorical_cross_entropy)
    metrics = tester.test(
        val_dataset,
        metrics=["accuracy", "precision", "recall", "f1", "balanced_accuracy"],
        batch_size=EVAL_BATCH_SIZE,
        average="macro",
    )

    print("\nValidation Metrics:")
    for metric_name, value in metrics.items():
        print(f"  {metric_name:.<30} {value:.4f}")
    print()


# ============================================================================
# INFERENCE
# ============================================================================

if INFERENCE:
    print("=" * 70)
    print("INFERENCE ON TEST SET")
    print("=" * 70)

    test_dataset = load_csv(
        test_data_path,
        target_columns=None,  # No labels in test data
        delimiter=",",
        skip_header=True,
        id_columns=0,  # Drop ID column
        categories=train_dataset.categories,  # Same number for each text as in training
    )

    print(f"Generating predictions for {len(test_dataset.x)} test samples...")
    y_pred = model.predict(test_dataset.x)

    save_predictions(
        test_data_path,
        y_pred.numpy(),
        result_path,
        class_names=train_dataset.class_names,
        id_column=0,
        delimiter=",",
        skip_header=True,
    )

    print(f"✓ Predictions saved to {result_path}\n")

print("=" * 70)
print("✅ XGBoost pipeline complete!")
print("=" * 70)
