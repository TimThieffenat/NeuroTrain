"""
Stellar Classification Model Training using Random Forest

This script trains a Random Forest classifier to classify stellar objects
(GALAXY, STAR, QSO) using the StellarClassPrediction dataset.

The model uses:
  - Random Forest ensemble with bootstrap sampling
  - Gini impurity-based decision trees
  - 100 trees with sqrt feature subsampling
  - No dropout or normalization needed (tree-based model)
  - Natural handling of class imbalance via leaf distribution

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
from Tree.random_forest import RandomForestClassifier

# ============================================================================
# CONFIGURATION
# ============================================================================

# File paths
data_path = "C:/Tim/NeuroT/Project/StellarClassPrediction/database/train.csv"
test_data_path = "C:/Tim/NeuroT/Project/StellarClassPrediction/database/test.csv"
model_path = "C:/Tim/NeuroT/Project/StellarClassPrediction/Models/stellar_random_forest.json"
result_path = "C:/Tim/NeuroT/Project/StellarClassPrediction/Results/predictions_rf.csv"

# Execution flags
TRAIN = True      # Train a new model
EVAL = True       # Evaluate the trained model on validation data
INFERENCE = True  # Make predictions on test data

# Fast training profile (balanced speed/quality for large datasets)
RANDOM_STATE = 42
N_TREES = 100
MAX_DEPTH = 10
MIN_SAMPLES_SPLIT = 20
MIN_SAMPLES_LEAF = 10
MAX_FEATURES = "sqrt"
SPLIT_STRATEGY = "quantile"
MAX_SPLIT_CANDIDATES = 128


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
    print("TRAINING RANDOM FOREST")
    print("=" * 70)

    train_x = train_dataset.x
    train_y = train_dataset.y

    # Build and train Random Forest classifier
    rf_model = RandomForestClassifier(
        n_trees=N_TREES,
        max_depth=MAX_DEPTH,
        min_samples_split=MIN_SAMPLES_SPLIT,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features=MAX_FEATURES,
        criterion="gini",
        split_strategy=SPLIT_STRATEGY,
        max_split_candidates=MAX_SPLIT_CANDIDATES,
        random_state=RANDOM_STATE,
        bootstrap=True,
        verbose=True,
    )

    print(
        f"Training Random Forest with {N_TREES} trees, depth={MAX_DEPTH}, "
        f"split={SPLIT_STRATEGY}({MAX_SPLIT_CANDIDATES})..."
    )
    rf_model.fit(train_x, train_y)
    print("✓ Training complete\n")
    save_model(rf_model, model_path)
    print(f"✓ Model saved to {model_path}\n")

    model = rf_model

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

    # Initialize tester for evaluation
    tester = Tester(model=model, loss_fn=categorical_cross_entropy)

    # Evaluate on validation dataset
    metrics = tester.test(
        val_dataset,
        metrics=["accuracy", "precision", "recall", "f1", "balanced_accuracy"],
        batch_size=EVAL_BATCH_SIZE,
        average="macro",  # Macro-average across all classes
    )

    # Print evaluation results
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

    # Load test data without labels
    test_dataset = load_csv(
        test_data_path,
        target_columns=None,  # No labels in test data
        delimiter=",",
        skip_header=True,
        id_columns=0,  # Drop ID column
        categories=train_dataset.categories,  # Same number for each text as in training
    )

    print(f"Generating predictions for {len(test_dataset.x)} test samples...")

    # Generate predictions on test data
    y_pred = model.predict(test_dataset.x)

    # Save predictions as CSV with original IDs and decoded class names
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
print("✅ Random Forest pipeline complete!")
print("=" * 70)
