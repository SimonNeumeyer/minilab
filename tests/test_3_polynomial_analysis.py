"""
Test file for Task 3 — Polynomial Analysis
-----------------------------------------------------------
This file validates:
  1. Single feature ranking correctness and structure
  2. Stepwise feature selection progression
  3. Five-feature model performance
  4. Visualization of model complexity vs. performance

Run manually via:
    python -m pytest -s tests/test_3_polynomial_analysis.py
"""

import pandas as pd
import numpy as np
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import clean_data
from src.polynomial_analysis_dummy import evaluate_polynomial_models, get_best_polynomial_model
from src.visualization import plot_polynomial_results, plot_heatmap_performance

# ---------------------------------------------------------------------
# Helper: load and clean data
# ---------------------------------------------------------------------
def load_clean_data():
    """Load training and validation data, clean and return arrays."""
    df_train = pd.read_csv("data/train.csv")
    df_val = pd.read_csv("data/validation.csv")

    df_train_clean = clean_data(df_train)
    df_val_clean = clean_data(df_val)

    # Candidate numeric features
    # TODO for students: You have to select the optimal features.
    candidate_features = [
        "livingSpace",
        "yearConstructed",
        "americanArea",
        "picturecount",
        "totalRent",
    ]

    # Filter to only those that still exist
    selected_features = [f for f in candidate_features if f in df_train_clean.columns]
    if len(selected_features) < 2:
        raise ValueError(f"Not enough features found in cleaned data! Available: {df_train_clean.columns.tolist()}")

    print(f"✅ Using features: {selected_features}")

    # Prepare numpy arrays
    X_train = df_train_clean[selected_features].to_numpy()
    y_train = df_train_clean["totalRent"].to_numpy()
    X_val = df_val_clean[selected_features].to_numpy()
    y_val = df_val_clean["totalRent"].to_numpy()

    print(f"✅ Loaded and cleaned data: {len(X_train)} train, {len(X_val)} val samples")
    return X_train, y_train, X_val, y_val

# ---------------------------------------------------------------------
# 3.1 Test — Structure and plausibility of polynomial model results
# ---------------------------------------------------------------------
def test_polynomial_results_structure():
    """Check that evaluate_polynomial_models() returns plausible results."""
    X_train, y_train, X_val, y_val = load_clean_data()

    results = evaluate_polynomial_models(X_train, y_train, X_val, y_val)
    assert isinstance(results, list), "Expected list of feature-set results"
    assert len(results) > 0, "Expected non-empty results list"

    for feature_set_results in results:
        assert isinstance(feature_set_results, dict), "Each feature group must be a dict"
        expected_keys = {"features", "degree", "r2_train", "r2_val", "rmse_train", "rmse_val"}
        missing = expected_keys - set(feature_set_results.keys())
        assert not missing, f"Missing expected keys: {missing}"

        assert isinstance(feature_set_results["features"], (list, tuple)), "Features must be list or tuple"
        assert isinstance(feature_set_results["degree"], int) and 1 <= feature_set_results["degree"] <= 6, \
            f"Degree out of expected range: {r['degree']}"
        assert 0.0 <= feature_set_results["r2_train"] <= 1.0, f"Training R² out of range: {feature_set_results['r2_train']}"
        assert 0.0 <= feature_set_results["r2_val"] <= 1.0, f"Validation R² out of range: {feature_set_results['r2_val']}"
        assert feature_set_results["rmse_train"] >= 0, "RMSE (train) must be non-negative"
        assert feature_set_results["rmse_val"] >= 0, "RMSE (val) must be non-negative"

    print(f"✅ Polynomial results returned for {len(results)} feature sets, structure and R² values valid.")


# ---------------------------------------------------------------------
# 3.2 – 3.3 Test — Visualization output creation
# ---------------------------------------------------------------------

def test_visualization_output():
    """Ensure both polynomial curve and heatmap plots are generated and saved as PDFs."""
    X_train, y_train, X_val, y_val = load_clean_data()
    results = evaluate_polynomial_models(X_train, y_train, X_val, y_val)

    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    # Polynomial performance plot
    poly_pdf = plot_polynomial_results(results, output_dir=output_dir, file_name="Task_3_degree_r2")

    # Validation heatmap (uses flat list of dicts directly)
    heatmap_pdf = plot_heatmap_performance(
        results,  # just pass the list of dicts
        output_dir=output_dir,
        metric="r2_val",
        file_name="Task_3_polynomial_heatmap"
    )

    # Check both files exist
    assert os.path.exists(poly_pdf), f"Polynomial plot not found: {poly_pdf}"
    assert os.path.exists(heatmap_pdf), f"Heatmap plot not found: {heatmap_pdf}"

    print(f"✅ Visualization files created successfully:\n - {poly_pdf}\n - {heatmap_pdf}")


# ---------------------------------------------------------------------
# 3.4 Test — Best polynomial model quality
# ---------------------------------------------------------------------
def test_best_polynomial_model_quality():
    """Ensure that best polynomial model reaches expected performance range."""
    X_train, y_train, X_val, y_val = load_clean_data()

    results = evaluate_polynomial_models(X_train, y_train, X_val, y_val)
    best_model = get_best_polynomial_model(results)

    # TODO: Run the best model!

    r2_train = best_model.get("r2_train", 0)
    r2_val = best_model.get("r2_val", 0)

    assert r2_train > 0.85, f"Training R² too low: {r2_train:.3f}"
    assert 0.8 <= r2_val <= 0.90, f"Validation R² not in expected range: {r2_val:.3f}"

    print(f"✅ Best model performance OK — R² train: {r2_train:.3f}, val: {r2_val:.3f}")