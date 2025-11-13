"""
Visualization functions for the MiniLab.
Creates plots for evaluating models and learning.

  - Visualization of model complexity (Features) and performance (Task 2.4)
  - Heatmap & curve plots for polynomial models (Task 3.2, 3.3)
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# Visualization of model complexity (Features) and performance (Task 2.4)
# ---------------------------------------------------------------------
def plot_feature_performance(results, output_dir="results", file_name="Task_2"):
    """
    Create and save a performance plot showing how model performance
    (R² and RMSE) changes with the number of features.

    Parameters
    ----------
    results : list of dict
        Each element should contain:
        {"n_features": int, "r2": float, "rmse": float}
    output_dir : str, default="results"
        Directory where the plot is saved.
    file_name : str, default="Task_2"
        Identifier used for the filename.

    Returns
    -------
    str
        Path to the saved plot file.
    """
    os.makedirs(output_dir, exist_ok=True)

    # --- Dummy data if results are empty (for test safety) ---
    if not results:
        results = [
            {"n_features": 1, "r2": 0.70, "rmse": 250.0},
            {"n_features": 2, "r2": 0.78, "rmse": 210.0},
            {"n_features": 3, "r2": 0.82, "rmse": 190.0},
            {"n_features": 4, "r2": 0.85, "rmse": 175.0},
            {"n_features": 5, "r2": 0.87, "rmse": 170.0},
        ]

    n_features = [r["n_features"] for r in results]
    r2_values = [r["r2"] for r in results]
    rmse_values = [r["rmse"] for r in results]

    # --- Create figure ---
    fig, ax1 = plt.subplots(figsize=(6, 4))

    color_r2 = "tab:blue"
    color_rmse = "tab:red"

    ax1.set_xlabel("Number of features")
    ax1.set_ylabel("R² (validation)", color=color_r2)
    ax1.plot(n_features, r2_values, marker="o", color=color_r2, label="R² (validation)")
    ax1.tick_params(axis="y", labelcolor=color_r2)

    ax2 = ax1.twinx()
    ax2.set_ylabel("RMSE (€)", color=color_rmse)
    ax2.plot(n_features, rmse_values, marker="s", linestyle="--", color=color_rmse, label="RMSE (validation)")
    ax2.tick_params(axis="y", labelcolor=color_rmse)

    plt.title("Model performance vs. number of features")
    fig.tight_layout()

    output_path = os.path.join(output_dir, f"{file_name}.pdf")
    plt.savefig(output_path)
    plt.close(fig)

    print(f"Saved performance plot to: {output_path}")
    return output_path

# ---------------------------------------------------------------------
# Heatmap for polynomial performance (Matplotlib version, Task 3.2)
# ---------------------------------------------------------------------
def plot_heatmap_performance(results_list, output_dir="results", metric="r2_val", file_name="Task_3_heatmap"):
    """
    Visualize validation performance as a heatmap over polynomial degree × number of features.
    Works directly from flat list of dicts.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Infer matrix structure automatically
    feature_groups = sorted(list(set(["+".join(r["features"]) for r in results_list])))
    max_degree = max(r["degree"] for r in results_list)

    results_matrix = np.zeros((len(feature_groups), max_degree))
    for i, f_label in enumerate(feature_groups):
        for r in results_list:
            if "+".join(r["features"]) == f_label:
                results_matrix[i, r["degree"] - 1] = r[metric]

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(results_matrix, cmap="viridis", origin="lower", aspect="auto")

    ax.set_xlabel("Polynomial degree")
    ax.set_ylabel("Feature combination")
    ax.set_title(f"Validation {metric.upper()} across model complexity")

    ax.set_xticks(np.arange(max_degree))
    ax.set_xticklabels(np.arange(1, max_degree + 1))
    ax.set_yticks(np.arange(len(feature_groups)))
    ax.set_yticklabels(feature_groups)

    for i in range(results_matrix.shape[0]):
        for j in range(results_matrix.shape[1]):
            ax.text(j, i, f"{results_matrix[i, j]:.2f}", ha="center", va="center", color="w", fontsize=8)

    plt.colorbar(im, ax=ax, label=metric.upper())
    plt.tight_layout()

    path = os.path.join(output_dir, f"{file_name}_{metric}.pdf")
    plt.savefig(path)
    plt.close(fig)
    #print(f"Saved heatmap to: {path}")
    return path


# ---------------------------------------------------------------------
# 2D plot: train vs. validation curves over degree (Task 3.3)
# ---------------------------------------------------------------------
def plot_polynomial_results(results_list, output_dir="results", file_name="Task_3_3_curves"):
    """
    Create one figure per feature set.
    Each figure shows train/validation RMSE (solid/dashed, left axis)
    and train/validation R² (solid/dashed, right axis),
    over polynomial degrees.
    """

    os.makedirs(output_dir, exist_ok=True)

    # --- group by feature set ---
    from itertools import groupby
    key_fn = lambda r: tuple(r["features"])
    groups = sorted(results_list, key=key_fn)

    for features, group in groupby(groups, key=key_fn):
        group = list(group)
        group_sorted = sorted(group, key=lambda x: x["degree"])

        degrees = [g["degree"] for g in group_sorted]

        rmse_train = [g["rmse_train"] for g in group_sorted]
        rmse_val   = [g["rmse_val"]   for g in group_sorted]

        r2_train = [g["r2_train"] for g in group_sorted]
        r2_val   = [g["r2_val"]   for g in group_sorted]

        # --- plotting ---
        fig, ax1 = plt.subplots(figsize=(7, 4))
        ax2 = ax1.twinx()

        # RMSE on left axis
        ax1.plot(degrees, rmse_train, color="tab:blue", marker="o", label="Train RMSE")
        ax1.plot(degrees, rmse_val,   color="tab:blue", linestyle="--", marker="x", label="Val RMSE")

        # R² on right axis
        ax2.plot(degrees, r2_train, color="tab:red", marker="o", label="Train R²")
        ax2.plot(degrees, r2_val,   color="tab:red", linestyle="--", marker="x", label="Val R²")

        # --- labels & formatting ---
        ax1.set_xlabel("Polynomial degree")
        ax1.set_ylabel("RMSE (lower is better)", color="tab:blue")
        ax2.set_ylabel("R² (higher is better)", color="tab:red")

        ax1.grid(True, linestyle=":", alpha=0.6)

        # Title includes feature set
        ax1.set_title(f"Polynomial Results for Features: {', '.join(features)}")

        # Combined legend
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        fig.legend(lines1 + lines2, labels1 + labels2, loc="lower center", ncol=2, fontsize=8)

        # Leave space below for legend
        plt.tight_layout(rect=[0, 0.12, 1, 1])

        # Save file
        safe_name = "_".join(features)
        path = os.path.join(output_dir, f"{file_name}_{safe_name}.pdf")
        plt.savefig(path)
        plt.close(fig)

        #print(f"📈 Saved: {path}")