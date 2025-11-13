"""
Polynomial Modeling and Model Selection (reference implementation for Task 3.1)

This version creates polynomial features (degrees 1–6),
fits linear regression models, and evaluates training and validation performance.
"""

import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
import itertools

def build_polynomial_design_matrix(X_full, n_features, degree):
    """
    Given the cleaned dataframe, a feature list, and a polynomial degree:
    - extracts X_train / X_val
    - expands them into polynomial features
    Returns (X_train_poly, X_val_poly, y_train, y_val)
    """

    # extract degree columns
    X_selected = X_full[:, :n_features]

    # normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_selected)

    # polynomial expansion
    poly = PolynomialFeatures(degree=degree, include_bias=True)
    X_poly = poly.fit_transform(X_scaled)

    return X_poly

# ---------------------------------------------------------------------
# Polynomial analysis (Task 3.1)
# ---------------------------------------------------------------------
def evaluate_polynomial_models(X_train, y_train, X_val, y_val, feature_names=None, max_degree=6):
    """
    Evaluate polynomial regression models for degrees 1–6.

    Parameters
    ----------
    X_train, X_val : np.ndarray
        Training and validation input features.
    y_train, y_val : np.ndarray
        Target variables.
    feature_names : list of str
        Names of the features used.
    max_degree : int
        Maximum polynomial degree to evaluate.

    Returns
    -------
    list of dict
        [
            {"features": ["livingSpace"], "degree": 1, "r2_train": ..., "r2_val": ..., "rmse_train": ..., "rmse_val": ...},
            ...
        ]
    """
    results = []
    all_features = ["livingSpace", "yearConstructed", "hasKitchen", "condition_num", "floor"]

    # feature subsets of size 1..len(all_features)
    feature_subsets = [
        all_features[:i]      # take first i features
        for i in range(1, 4)
    ]

    # loop over all subsets × degrees
    for feature_set in feature_subsets:
        # slice data
        fidx = [all_features.index(f) for f in feature_set]
        X_train_fs = X_train[:, fidx]
        X_val_fs = X_val[:, fidx]

        # --- Normalize features (CRUCIAL for polynomial stability) ---
        scaler = StandardScaler()
        X_train_fs = scaler.fit_transform(X_train_fs)
        X_val_fs = scaler.transform(X_val_fs)

        for degree in range(1, max_degree + 1):

            poly = PolynomialFeatures(degree=degree, include_bias=True)
            X_train_poly = poly.fit_transform(X_train_fs)
            X_val_poly = poly.transform(X_val_fs)

            model = LinearRegression()
            model.fit(X_train_poly, y_train)

            y_pred_train = model.predict(X_train_poly)
            y_pred_val = model.predict(X_val_poly)

            results.append({
                "features": feature_set,
                "degree": degree,
                "r2_train": r2_score(y_train, y_pred_train),
                "r2_val": r2_score(y_val, y_pred_val),
                "rmse_train": root_mean_squared_error(y_train, y_pred_train),
                "rmse_val": root_mean_squared_error(y_val, y_pred_val)
            })
    return results


#---------------------------------------------------------------------
# Analyze Performance of Polynomial Models (Task 3.1)
# ---------------------------------------------------------------------
def analyze_polynomial_performance(poly_results):
    """
    Analyze polynomial model evaluation results and determine
    the optimal and overfitting degrees for each feature combination.

    Parameters
    ----------
    poly_results : list of dict
        Output of evaluate_polynomial_models(), containing keys:
        'features', 'degree', 'r2_val', 'rmse_val', etc.

    Returns
    -------
    list of dict
        [
            {
                "features": ["livingSpace"],
                "optimal_degree": 3,
                "optimal_r2_val": 0.77,
                "optimal_rmse_val": 205,
                "overfit_degree": 5,
                "overfit_r2_val": 0.68,
                "overfit_rmse_val": 270
            },
            ...
        ]
    """
    results = []
    # group entries by feature combination
    from itertools import groupby
    poly_results_sorted = sorted(poly_results, key=lambda x: tuple(x["features"]))

    for features, group in groupby(poly_results_sorted, key=lambda x: tuple(x["features"])):
        group_list = list(group)

        # find degree with best validation R²
        best = max(group_list, key=lambda x: x["r2_val"])
        optimal_degree = best["degree"]

        # detect overfitting: first degree after optimal where val R² drops
        overfit_entry = None
        for entry in group_list:
            if entry["degree"] > optimal_degree and entry["r2_val"] < best["r2_val"] - 0.02:
                overfit_entry = entry
                break

        if overfit_entry is None:
            overfit_entry = group_list[-1]

        results.append({
            "features": list(features),
            "optimal_degree": optimal_degree,
            "optimal_r2_val": best["r2_val"],
            "optimal_rmse_val": best["rmse_val"],
            "overfit_degree": overfit_entry["degree"],
            "overfit_r2_val": overfit_entry["r2_val"],
            "overfit_rmse_val": overfit_entry["rmse_val"],
        })

    return results


# ---------------------------------------------------------------------
# Task 3.4 — Find and return best polynomial model
# ---------------------------------------------------------------------
def get_best_polynomial_model(results_list):
    """
    Given a flat list of polynomial results (dicts),
    return the entry with the best validation R².
    """

    if not results_list:
        raise ValueError("Empty results list provided.")

    best_model = max(results_list, key=lambda r: r["r2_val"])

    print(
        f"Best model: features={best_model['features']} "
        f"(degree {best_model['degree']}) → "
        f"R² train={best_model['r2_train']:.3f}, "
        f"R² val={best_model['r2_val']:.3f}"
    )
    return best_model