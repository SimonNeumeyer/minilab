from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
import numpy as np
import pandas as pd

"""
Polynomial Modeling and Model Selection (reference implementation for Task 3.1)

Dummy version - contains only hardcoded values: returns fixed example data 
structures in the correct format so that tests and example notebooks can 
run successfully.
"""

def get_candidate_features():
    return [
        'livingSpace',
        'interiorQual_other',
        'lift',
        'hasKitchen_True',
        'yearConstructedRange'
    ]

def build_polynomial_design_matrix(X_full, n_features, degree):
    """
    Given the cleaned dataframe, a feature list, and a polynomial degree:
    - extracts X_train / X_val
    - expands them into polynomial features
    Returns (X_train_poly, X_val_poly, y_train, y_val)
    """

    # extract degree columns
    return PolynomialFeatures(degree=degree).fit_transform(X_full[:, :n_features])

# ---------------------------------------------------------------------
# Polynomial analysis
# ---------------------------------------------------------------------
def evaluate_polynomial_models(X_train=None, y_train=None, X_val=None, y_val=None, max_degree=6):
    """
    Evaluate polynomial regression models for degrees 1-6.
    Dummy function returning example results for polynomial model evaluation.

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
    feature_names = get_candidate_features()
    model = LinearRegression()
    results = []
    for n_features, _ in enumerate(feature_names, 1):
        for degree in range(1, max_degree + 1):
            Phi_train = build_polynomial_design_matrix(X_train, n_features, degree)
            model.fit(Phi_train, y_train)

            pred_train = model.predict(Phi_train)
            r2_train = r2_score(y_train, pred_train)
            rmse_train = np.sqrt(mean_squared_error(y_train, pred_train))

            Phi_val = build_polynomial_design_matrix(X_val, n_features, degree)
            pred_val = model.predict(Phi_val)
            r2_val = r2_score(y_val, pred_val)
            rmse_val = np.sqrt(mean_squared_error(y_val, pred_val))

            results.append({
                "features": feature_names[:n_features],
                "degree": degree,
                "r2_train": r2_train,
                "r2_val": r2_val,
                "rmse_train": rmse_train,
                "rmse_val": rmse_val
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
    df = pd.DataFrame(poly_results)
    df["features"] = df["features"].map(lambda x: tuple(x))
    result = (
        df.groupby('features')
        .apply(lambda group: {
            "features": group.name,
            "optimal_degree": group.loc[group['r2_val'].idxmax()]['degree'],
            "optimal_r2_val": group.loc[group['r2_val'].idxmax()]['r2_val'],
            "optimal_rmse_val": group.loc[group['r2_val'].idxmax()]['rmse_val'],
            "overfit_degree": group.loc[group['r2_val'].idxmax() + 1]['degree'],
            "overfit_r2_val": group.loc[group['r2_val'].idxmax() + 1]['r2_val'],
            "overfit_rmse_val": group.loc[group['r2_val'].idxmax() + 1]['rmse_val'],
        })
        .tolist()
    )
    for r in result:
        r["features"] = list(r["features"])

    return result

# ---------------------------------------------------------------------
# Task 3.4 — Dummy function for “best model” selection
# ---------------------------------------------------------------------
def get_best_polynomial_model(results_list):
    """
    Dummy implementation returning a fixed ‘best model’ entry.

    Students should later replace this with a real selection from
    the evaluated results (e.g., by highest validation R²).
    """
    result = sorted(
        results_list,
        key=lambda r: r['r2_val'],
        reverse=True
    )[0]
    print(result)
    return result