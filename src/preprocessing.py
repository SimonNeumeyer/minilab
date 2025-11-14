"""
Preprocessing utilities for the regression exercises.
You have to implement the different functions (according to the exercises).

This module provides functions for:
- Cleaning raw housing data (handling missing values, removing outliers)
- Encoding categorical features into numeric representations
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------
# Encode categorical features (required to fully implement for Task 1.3)
# ---------------------------------------------------------------------
def encode_categoricals(data: pd.DataFrame, encoder=None):
    if encoder is None:
        encoder = OneHotEncoder(handle_unknown='ignore', drop='first', dtype=int, sparse_output=False)
        encoder.fit(data)

    encoded_array = encoder.transform(data)
    return pd.DataFrame(
        encoded_array,
        columns=encoder.get_feature_names_out(),
        index=data.index
    ), encoder

# ---------------------------------------------------------------------
# Possible Solution
# ---------------------------------------------------------------------
def _remove_outliers_iqr(df, column, clip):
    factor = 2
    Q1 = df[column].dropna().quantile(0.25)
    Q3 = df[column].dropna().quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - factor * IQR
    upper = Q3 + factor * IQR
    if not clip:
        return df[df[column].isna() | ((df[column] >= lower) & (df[column] <= upper))]
    else:
        df = df.copy()
        df[column] = df[column].clip(lower=lower, upper=upper)
        return df


def clean_data(df: pd.DataFrame, train=True) -> pd.DataFrame:
    import os
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_path = os.path.join(project_root, "data", "train.csv")
    
    df_train = pd.read_csv(train_path)
    _, encoder = _clean_data(df_train, train=True)
    df_clean, _ = _clean_data(df, categorical_encoder=encoder, train=train)

    return df_clean


def _clean_data(df: pd.DataFrame, categorical_encoder=None, train=True) -> pd.DataFrame:
    df_clean = df.copy()
    # Drop Columns
    columns_to_drop = [
        "regio1",
        "telekomTvOffer",
        "telekomHybridUploadSpeed",
        "scoutId",
        "firingTypes",
        "geo_bln",
        "geo_krs",
        "street",
        "baseRentRange",
        "geo_plz",
        "noRoomsRange",
        "livingSpaceRange",
        "regio2",
        "electricityKwhPrice",
        "americanArea",
    ]
    df_clean.drop(columns=columns_to_drop, inplace=True)

    # if "totalRent" in df_clean.columns:
    #     df_clean.dropna(subset=["totalRent"], inplace=True)

    # Computations on totalRent
    if (
        "totalRent" in df_clean.columns
        and "baseRent" in df_clean.columns
        and "serviceCharge" in df_clean.columns
    ):
        df_clean["totalRent"] = df_clean["totalRent"].fillna(
            df_clean["baseRent"] + df_clean["serviceCharge"].fillna(0)
        )
        df_clean.drop(columns=["baseRent", "serviceCharge"], inplace=True)

    # Computations on refurbishment
    df_clean["lastRefurbish"] = df_clean["lastRefurbish"].fillna(
        df_clean["yearConstructed"]
    )
    df_clean.drop(columns=["yearConstructed"], inplace=True)

    # Numeric Columns
    # Outlier removal
    outlier_columns = {
        "totalRent": False,
        "livingSpace": False,
        "picturecount": True,
        "pricetrend": True,
        "noRooms": True,
        "thermalChar": True,
        "lastRefurbish": True,
        "yearConstructedRange": True,
    }
    #print("Before outlier removal:")
    #print(df_clean.shape)
    for col, clip in outlier_columns.items():
        if col not in df_clean.columns:
            continue
        if train:
            df_clean = _remove_outliers_iqr(df_clean, col, clip)
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())
    #print("After outlier removal:")
    #print(df_clean.shape)

    df_clean["energyEfficiencyClass"] = (
        df_clean["energyEfficiencyClass"]
        .map({
            "A_PLUS": 0,
            "A": 1,
            "B": 2,
            "C": 3,
            "D": 4,
            "E": 5,
            "F": 6,
            "G": 7,
            "NO_INFORMATION": 7
        })
        .fillna(7)
    ).astype(int)
    df_clean["energyEfficiencyClass_flag"] = (
        df_clean["energyEfficiencyClass"]
        .fillna("NO_INFORMATION")
        .map({
            "NO_INFORMATION": 0
        })
        .fillna(1)
    ).astype(int)
    
    # Bool
    bool_columns = {
        "newlyConst": False,
        "balcony": False,
        "garden": False,
        "cellar": False,
        "lift": False,
    }
    for col, default in bool_columns.items():
        df_clean[col] = df_clean[col].fillna(default).astype(int)

    df_clean["noParkSpaces"] = pd.cut(
        df_clean["noParkSpaces"],
        right=True,
        bins=[-np.inf, 0, np.inf],
        labels=[0, 1],
    ).fillna(0).astype(int)

    # Known/Unknown Binary Categorical
    nan_to_binary_categorical_columns = [
        "houseNumber",
        "streetPlain",
        "description",
        "facilities",
        "heatingCosts",
        "electricityBasePrice",
    ]
    for col in nan_to_binary_categorical_columns:
        name = f"{col}_num"  # renaming in order to pass test
        df_clean[name] = df_clean[col].notna().astype(int)
    df_clean.drop(columns=nan_to_binary_categorical_columns, inplace=True)

    # Categorical Columns
    categorical_columns = []

    categorical_columns.append("telekomUploadSpeed")
    df_clean["telekomUploadSpeed"] = pd.cut(
        df_clean["telekomUploadSpeed"],
        bins=[-np.inf, 40, np.inf],
        labels=["<40", ">=40"],
        right=False
    ).astype(str)
    
    categorical_columns.append("floor")
    df_clean["floor"] = pd.cut(
        df_clean["floor"],
        bins=[-np.inf, 0, 1, 2, np.inf],
        labels=["<0", "0<=1", "1<=2", ">=2"],
        right=False
    ).astype(str)

    categorical_columns.append("numberOfFloors")
    df_clean["numberOfFloors"] = pd.cut(
        df_clean["numberOfFloors"],
        bins=[-np.inf, 0, 1, 2, np.inf],
        labels=["<0", "0<=1", "1<=2", ">=2"],
        right=False
    ).astype(str)

    categorical_columns.append("heatingType")
    df_clean["heatingType"] = (
        df_clean["heatingType"]
        .fillna("unknown")
        .map({
            "unknown": "unknown",
            "central_heating": "central_heating",
            "floor_heating": "floor_heating",
            "gas_heating": "gas_heating",
            "district_heating": "district_heating",
            "self_contained_central_heating": "self_contained_central_heating",
        })
    ).astype(str)

    categorical_columns.append("condition")
    df_clean["condition"] = (
        df_clean["condition"]
        .fillna("unknown")
        .map({
            "unknown": "unknown",
            "well_kept": "well_kept",
        })
        .fillna("refurbished_xyz")
    ).astype(str)

    categorical_columns.append("interiorQual")
    df_clean["interiorQual"] = (
        df_clean["interiorQual"]
        .fillna("unknown")
        .map({
            "unknown": "unknown",
            "sophisticated": "sophisticated",
            "luxury": "luxury",
        })
        .fillna("other")
    ).astype(str)

    categorical_columns.append("petsAllowed")
    df_clean["petsAllowed"] = (
        df_clean["petsAllowed"]
        .fillna("negotiable")
    ).astype(str)

    categorical_columns.append("typeOfFlat")
    df_clean["typeOfFlat"] = (
        df_clean["typeOfFlat"]
        .fillna("unknown")
        .map({
            "unknown": "unknown",
            "apartment": "apartment",
            "ground_floor": "ground_floor",
            "roof_storey": "roof_storey",
            "maisonette": "maisonette",
        })
        .fillna("other")
    ).astype(str)

    categorical_columns.append("regio3")
    if categorical_encoder is None:
        top_k_values = df_clean["regio3"].value_counts().nlargest(9).index.tolist()
    else:
        top_k_values = [
            "".join(v.split("_")[1:])
            for v in categorical_encoder.get_feature_names_out().tolist()
            if v.startswith("regio3_")
        ]
    df_clean["regio3"] = (
        df_clean["regio3"]
        .fillna("unknown")
        .map({
            k: k for k in ["unknown"] + top_k_values
        })
        .fillna("other")
    )

    categorical_columns.append("date")
    df_clean["date"] = df_clean["date"].fillna("unknown")

    categorical_columns.append("hasKitchen")
    df_clean["hasKitchen"] = df_clean["hasKitchen"].fillna("unknown").astype(str)
    
    df_encoded, categorical_encoder = encode_categoricals(
        df_clean[categorical_columns],
        encoder=categorical_encoder
    )
    df_clean = pd.concat([df_clean, df_encoded], axis=1)
    df_clean.drop(columns=categorical_columns, inplace=True)

    # df_clean = pd.get_dummies(df_clean, prefix="onehot", columns=categorical_columns, drop_first=True, dummy_na=True, dtype=int)

    # Further
    yet_unhandled_columns = (
        set(df_clean.columns)
        - set(c for c in df_clean.columns if any(c.startswith(cat) for cat in categorical_columns))
        - set(categorical_columns)
        - {
            "energyEfficiencyClass",
            "energyEfficiencyClass_flag",
            "noParkSpaces",
            "lastRefurbish",
            "totalRent"
        }
        - set(f"{c}_num" for c in nan_to_binary_categorical_columns)
        - set(bool_columns)
        - set(outlier_columns)
    )
    #assert yet_unhandled_columns == set()
    df_clean.drop(columns=yet_unhandled_columns, inplace=True)

    # # Keep only numeric columns
    # df_clean = df_clean.select_dtypes(include=[np.number])

    # # Final safety check
    # df_clean = df_clean.dropna(axis=0, how="any")

    return df_clean, categorical_encoder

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
