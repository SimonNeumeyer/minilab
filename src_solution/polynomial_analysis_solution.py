"""
Polynomial Modeling and Model Selection (reference implementation for Task 3.1)

This version creates polynomial features (degrees 1–6),
fits linear regression models, and evaluates training and validation performance.
"""

import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error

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
    feature_names = feature_names or ["livingSpace"]

    for degree in range(1, max_degree + 1):
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        X_train_poly = poly.fit_transform(X_train)
        X_val_poly = poly.transform(X_val)

        model = LinearRegression()
        model.fit(X_train_poly, y_train)

        y_pred_train = model.predict(X_train_poly)
        y_pred_val = model.predict(X_val_poly)

        # compute metrics
        r2_train = r2_score(y_train, y_pred_train)
        r2_val = r2_score(y_val, y_pred_val)
        rmse_train = root_mean_squared_error(y_train, y_pred_train)
        rmse_val = root_mean_squared_error(y_val, y_pred_val)

        # store results (matching dummy structure)
        results.append({
            "features": feature_names,
            "degree": degree,
            "r2_train": r2_train,
            "r2_val": r2_val,
            "rmse_train": rmse_train,
            "rmse_val": rmse_val
        })

    print(f"✅ Polynomial results computed for degrees 1–{max_degree} and features {feature_names}")
    return results


# ---------------------------------------------------------------------
# Task 3.4 — Find and return best polynomial model
# ---------------------------------------------------------------------
def get_best_polynomial_model(results_list):
    best_model = None
    best_r2_val = -np.inf

    for feature_set_results in results_list:
        for r in feature_set_results:
            if r["r2_val"] > best_r2_val:
                best_model = r
                best_r2_val = r["r2_val"]

    if best_model is None:
        raise ValueError("No valid results found.")

    print(f"✅ Best model: {best_model['features']} (degree {best_model['degree']}) "
          f"→ R² train: {best_model['r2_train']:.3f}, R² val: {best_model['r2_val']:.3f}")
    return best_model