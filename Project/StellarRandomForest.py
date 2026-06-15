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
	
	# Build and train Random Forest classifier
	rf_model = RandomForestClassifier(
		n_trees=100,
		max_depth=15,
		min_samples_split=5,
		min_samples_leaf=2,
		max_features='sqrt',
		criterion='gini',
		random_state=42,
		bootstrap=True
	)
	
	print(f"Training Random Forest with 100 trees (sqrt feature sampling)...")
	rf_model.fit(train_dataset.x, train_dataset.y)
	print(f"✓ Training complete\n")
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
		batch_size=128,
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
