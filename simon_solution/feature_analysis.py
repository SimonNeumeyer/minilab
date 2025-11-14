"""
Implements the feature ranking and stepwise selection procedures
for Task 2 of the ENN Minilab project.

This module provides functions for:
  - Compute single-feature performance (analyze_single_features)
  - Implement stepwise feature selection (stepwise_selection)
  
Current version: Dummy implementation returning example data
so that tests can be applied (but will fail).
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures

# ---------------------------------------------------------------------
# Single-feature analysis (Task 2.1)
# ---------------------------------------------------------------------
def analyze_single_features(df: pd.DataFrame, target_col: str = "totalRent"):
    """
    Analyze each feature independently to assess its correlation
    (R² performance) with the target variable.
    
    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset including numeric and encoded categorical columns.
    target_col : str, default="totalRent"
        Name of the target variable.
    
    Returns
    -------
    list of dict
        Example format:
        [
            {"feature": "livingSpace", "r2": 0.75},
            {"feature": "numberOfRooms", "r2": 0.68},
            ...
        ]
        Sorted in descending order by R².
    """
    y = df['totalRent']
    model = LinearRegression()
    features = set(df.columns.tolist()) - {"totalRent"}

    univariate_results = []
    for feat in features:
        try:
            if df[feat].nunique() <= 1:
                continue  # Skip constant features
            X = df[[feat]]
            model.fit(X, y)
            y_pred = model.predict(X)
            r2 = r2_score(y, y_pred)
            rmse = np.sqrt(mean_squared_error(y, y_pred))
            corr = df[feat].corr(y)
            univariate_results.append({
                'feature': feat,
                'r2': r2,
                'correlation': corr,
                'rmse': rmse,
            })
        except Exception:
            continue

    univariate_results_sorted = sorted(
        univariate_results,
        key=lambda x: x['r2'],
        reverse=True
    )
    return univariate_results_sorted


# ---------------------------------------------------------------------
# Stepwise feature selection (Task 2.2)
# ---------------------------------------------------------------------
def stepwise_selection(df_train: pd.DataFrame, df_val: pd.DataFrame):
    """
    Simulate a stepwise feature selection process that gradually adds features
    and evaluates the model performance.

    Parameters
    ----------

    Returns
    -------
    list of dict
        Example format:
        [
            {"n_features": 1, "features": ["livingSpace"], "r2": 0.70, "rmse": 250.0},
            {"n_features": 2, "features": ["livingSpace", "numberOfRooms"], "r2": 0.78, "rmse": 210.0},
            ...
        ]
    """
    selected_features = []
    remaining_features = set(df_train.columns.tolist().copy()) - {"totalRent"}
    forward_selection_results = []
    model = LinearRegression()
    polynomial_degree = 1

    for i in range(20):
        best_r2 = -np.inf
        best_feature = None
        best_rmse = None
        
        # Teste jedes verbleibende Feature
        for feat in remaining_features:
            test_features = selected_features + [feat]
            Phi = PolynomialFeatures(degree=polynomial_degree).fit_transform(df_train[test_features])
            model.fit(Phi, df_train['totalRent'])
            Phi_validate = PolynomialFeatures(degree=polynomial_degree).fit_transform(df_val[test_features])
            y_pred = model.predict(Phi_validate)
            r2 = r2_score(df_val['totalRent'], y_pred)
            rmse = np.sqrt(mean_squared_error(df_val['totalRent'], y_pred))
            
            if r2 > best_r2:
                best_r2 = r2
                best_feature = feat
                best_rmse = rmse
                # r2_train = r2_score(df_train['totalRent'], model.predict(Phi))
        
        # Füge bestes Feature hinzu
        selected_features.append(best_feature)
        remaining_features.remove(best_feature)
        
        forward_selection_results.append({
            'n_features': len(selected_features),
            'features': selected_features.copy(),
            # 'Added_Feature': best_feature,
            # 'Features_Used': ', '.join(selected_features),
            # 'r2_train': r2_train,
            'r2': best_r2,
            'rmse': best_rmse,
            'R2_Improvement': best_r2 - forward_selection_results[-1]['r2'] if forward_selection_results else best_r2
        })
        
    return forward_selection_results