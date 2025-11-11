"""
Test file for Task 2 — Feature Analysis and Model Extension
-----------------------------------------------------------
This file validates:
  1. Single feature ranking correctness and structure
  2. Stepwise feature selection progression
  3. Five-feature model performance
  4. Visualization of model complexity vs. performance

Run manually via:
    python -m pytest -s tests/test_2_feature_analysis.py
"""

import pandas as pd
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.feature_analysis import analyze_single_features, stepwise_selection
from src.baseline_model import evaluate_feature_set
from src.visualization import plot_feature_performance


# ---------------------------------------------------------------------
# 2.1 Test – Single feature ranking
# ---------------------------------------------------------------------
def test_single_feature_ranking():
    """Check that analyze_single_features returns a valid descending R² ranking."""
    df_train = pd.read_csv("data/train.csv")

    ranking = analyze_single_features(df_train)

    # --- Structural checks ---
    assert isinstance(ranking, list), "analyze_single_features() must return a list"
    assert all(isinstance(item, tuple) and len(item) == 2 for item in ranking), \
        "Each item must be a (feature_name, r2_score) tuple"
    assert all(isinstance(r2, (int, float)) for _, r2 in ranking), \
        "R² values must be numeric"

    # --- Logical checks ---
    assert all(0 <= r2 <= 1 for _, r2 in ranking), "R² values must be within [0, 1]"
    assert len(ranking) >= 10, "Expected at least 10 features in ranking"
    assert all(ranking[i][1] >= ranking[i+1][1] for i in range(len(ranking)-1)), \
        "R² values are not strictly descending"

    # --- Check categorical feature presence ---
    df_cols = df_train.columns
    cat_features = [f for f, _ in ranking if f.endswith("_num") and f.replace("_num", "") in df_cols]
    assert len(cat_features) >= 2, "At least two categorical (_num) features expected"

    print(f"✅ Single feature ranking valid ({len(ranking)} features, top: {ranking[0][0]})")


# ---------------------------------------------------------------------
# 2.2 Test – Stepwise selection structure
# ---------------------------------------------------------------------
def test_stepwise_selection_structure():
    """Check that stepwise_selection returns increasing R² values."""
    df_train = pd.read_csv("data/train.csv")
    df_val = pd.read_csv("data/validation.csv")

    result = stepwise_selection(df_train, df_val)

    assert isinstance(result, list), "Result must be a list"
    assert all(isinstance(r, tuple) and isinstance(r[0], list) for r in result), \
        "Each entry must be (feature_list, r2_value)"
    assert all(0 <= r2 <= 1 for _, r2 in result), "R² values must be within [0,1]"
    assert all(result[i][1] <= result[i+1][1] for i in range(len(result)-1)), \
        "R² values must increase monotonically"

    print(f"✅ Stepwise selection returns {len(result)} feature combinations.")


# ---------------------------------------------------------------------
# 2.3 Test – Model with five features meets performance threshold
# ---------------------------------------------------------------------
def test_stepwise_model_performance():
    """Check that the five-feature model achieves sufficient performance."""
    df_train = pd.read_csv("data/train.csv")
    df_val = pd.read_csv("data/validation.csv")

    # Run stepwise selection (Task 2.2)
    result = stepwise_selection(df_train, df_val)

    # Find the 5-feature combination
    five_feature_entry = next(((features, r2) for features, r2 in result if len(features) >= 5), None)
    assert five_feature_entry is not None, "No feature set with >=5 features found"

    feature_list, r2_value = five_feature_entry

    # Evaluate true model performance (Task 2.3)
    metrics = evaluate_feature_set(df_train, df_val, feature_list, target="totalRent")

    # Expected thresholds
    assert metrics["r2"] > 0.8, f"Expected R² > 0.8, got {metrics['r2']:.3f}"
    assert metrics["rmse"] < 230, f"Expected RMSE < 230 €, got {metrics['rmse']:.1f} €"

    print(f"✅ 5-feature model performance OK — R²={metrics['r2']:.3f}, RMSE={metrics['rmse']:.1f} €")


# ---------------------------------------------------------------------
# 2.4 Test – Visualization of feature complexity performance
# ---------------------------------------------------------------------
def test_visualization_feature_performance():
    """
    Create and verify the feature-complexity performance plot
    using real stepwise selection results from Task 2.
    """
    import os

    df_train = pd.read_csv("data/train.csv")
    df_val = pd.read_csv("data/validation.csv")

    # Use the actual stepwise selection results from Task 2
    stepwise_results = stepwise_selection(df_train, df_val)

    # Create visualization
    output_path = plot_feature_performance(
        stepwise_results,
        output_dir="results",
        file_name="Task_2_feature_performance.pdf"
    )

    # Check file existence
    assert os.path.exists(output_path), f"Expected plot not found: {output_path}"

    print(f"✅ Task 2 visualization successfully saved → {output_path}")