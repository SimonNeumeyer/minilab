"""
Preprocessing utilities for the regression exercises.
You have to implement the different functions (according to the exercises).

This module provides functions for:
- Cleaning raw housing data (handling missing values, removing outliers)
- Encoding categorical features into numeric representations
"""

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------
# Encode categorical features (required to fully implement for Task 1.3)
# ---------------------------------------------------------------------
def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical (object/bool) columns to numeric.
    The transformation should be simple and deterministic.

    Example:
    - 'condition' → string length
    - boolean features → {False: 0, True: 1}
    """
    df_encoded = df.copy()

    # Example categorical feature: 'condition' → encode via string length
    if "condition" in df_encoded.columns:
        df_encoded["condition_num"] = df_encoded["condition"].astype(str).str.len()

    # Boolean → 0/1
    bool_cols = df_encoded.select_dtypes(include=["bool"]).columns
    for col in bool_cols:
        df_encoded[col + "_num"] = df_encoded[col].astype(int)

    # Optional: encode heatingType or interiorQual if present
    for cat_col in ["heatingType", "interiorQual"]:
        if cat_col in df_encoded.columns:
            df_encoded[cat_col + "_num"] = df_encoded[cat_col].astype(str).str.len()

    return df_encoded


# ---------------------------------------------------------------------
# Clean full dataset (required to fully implement for Task 1.1)
# ---------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean dataset by keeping and transforming only specific columns:
      - balcony (bool → 0/1, NA→0)
      - picturecount (keep numeric)
      - yearConstructed (fill NA with median)
      - noParkSpaces (fill NA with 0)
      - hasKitchen (bool → 0/1, NA→0)
      - livingSpace (remove outliers, min=10)
      - noRooms (keep numeric)
      - floor (fill NA with 0)
      - heatingType (categorical → int mapping)
      - condition (ordered categorical → int mapping)
      - totalRent (computed if missing from baseRent + serviceCharge)
    """

    df_clean = df.copy()

    # --- Handle totalRent construction ---
    if "totalRent" not in df_clean.columns and {"baseRent", "serviceCharge"} <= set(df_clean.columns):
        df_clean["totalRent"] = df_clean["baseRent"] + df_clean["serviceCharge"]
        print("[clean_data] totalRent constructed from baseRent + serviceCharge.")
    elif "totalRent" in df_clean.columns and df_clean["totalRent"].isna().any():
        if {"baseRent", "serviceCharge"} <= set(df_clean.columns):
            mask = df_clean["totalRent"].isna()
            df_clean.loc[mask, "totalRent"] = (
                df_clean.loc[mask, "baseRent"] + df_clean.loc[mask, "serviceCharge"]
            )
            print(f"[clean_data] Filled {mask.sum()} missing totalRent values from baseRent + serviceCharge.")


    # Keep only the relevant columns
    keep_cols = [
        "balcony", "picturecount", "yearConstructed",
        "noParkSpaces", "hasKitchen", "livingSpace",
        "noRooms", "floor", "heatingType", "condition", "totalRent"
    ]
    df_clean = df_clean[[c for c in keep_cols if c in df_clean.columns]]

    # balcony → 0/1
    if "balcony" in df_clean.columns:
        df_clean["balcony"] = df_clean["balcony"].fillna(False).astype(int)

    # hasKitchen → 0/1
    if "hasKitchen" in df_clean.columns:
        df_clean["hasKitchen"] = df_clean["hasKitchen"].fillna(False).astype(int)

    # yearConstructed → fill with median
    if "yearConstructed" in df_clean.columns:
        median_year = df_clean["yearConstructed"].median()
        df_clean["yearConstructed"] = df_clean["yearConstructed"].fillna(median_year)

    # noParkSpaces → 0 if missing
    if "noParkSpaces" in df_clean.columns:
        df_clean["noParkSpaces"] = df_clean["noParkSpaces"].fillna(0)

    # heatingType → categorical encoding
    if "heatingType" in df_clean.columns:
        heating_map = {
            "central_heating": 1,
            "gas_heating": 2,
            "heat_pump": 3
        }
        df_clean["heatingType_num"] = (
            df_clean["heatingType"].astype(str).str.lower().map(heating_map).fillna(0).astype(int)
        )
        df_clean = df_clean.drop(columns=["heatingType"])

    # condition → ordered categorical encoding
    if "condition" in df_clean.columns:
        condition_map = {
            "fully_renovated": 1,
            "well_kept": 2,
            "modernized": 3,
            "mint_condition": 4,
            "first_time_use": 5
        }
        df_clean["condition_num"] = (
            df_clean["condition"].astype(str).str.lower().map(condition_map).fillna(0).astype(int)
        )
        df_clean = df_clean.drop(columns=["condition"])

    # floor → 0 if missing
    if "floor" in df_clean.columns:
        df_clean["floor"] = df_clean["floor"].fillna(0)

    # livingSpace → remove invalid and extreme outliers
    if "livingSpace" in df_clean.columns:
        mean_ls = df_clean["livingSpace"].mean()
        std_ls = df_clean["livingSpace"].std()
        lower = max(10, mean_ls - 3 * std_ls)
        upper = mean_ls + 3 * std_ls

        #print(f"[clean_data] livingSpace mean={mean_ls:.2f}, std={std_ls:.2f}, keeping [{lower:.1f}, {upper:.1f}]")

        df_clean = df_clean[
            (df_clean["livingSpace"] >= lower) &
            (df_clean["livingSpace"] <= upper)
        ]

    # Drop rows with missing picturetrend or noRooms (essential features)
    df_clean = df_clean.dropna(subset=["picturecount","noRooms"], how="any")

    # Final safety: drop any remaining NAs
    df_clean = df_clean.dropna(axis=0, how="any")

    # Keep only numeric columns
    df_clean = df_clean.select_dtypes(include=[np.number])

    return df_clean

# ---------------------------------------------------------------------
# Inspect missing values
#
# Function showcasing further panda DataFrame handling.
# ---------------------------------------------------------------------
def inspect_missing_values(df: pd.DataFrame):
    """
    Returns a summary of missing values per column.
    Useful for exploration and debugging.
    """
    missing = df.isnull().sum()
    total = len(df)
    percent = (missing / total * 100).round(2)
    summary = pd.DataFrame({"missing": missing, "percent": percent})
    return summary[summary["missing"] > 0].sort_values(by="percent", ascending=False)
