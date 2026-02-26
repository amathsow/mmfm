"""
Plot MAPF comparison results: grid of (environment × metric).

Rows    = environments (label on the left)
Columns = success rate | planning time | data adherence

Usage:
  python mmf/scripts/inference/plot_mapf_comparison.py
  python mmf/scripts/inference/plot_mapf_comparison.py --csv comparison_results_random/comparison_2026-02-18-22-51-53.csv
  python mmf/scripts/inference/plot_mapf_comparison.py --latest
  python mmf/scripts/inference/plot_mapf_comparison.py --out my_figure.png
"""

import os
import argparse
from glob import glob
from typing import Optional

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── cosmetics ────────────────────────────────────────────────────────────────
MMFM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DEFAULT_CSV_DIR = os.path.join(MMFM_ROOT, "comparison_results")

# Short display name for each raw environment key
ENV_LABELS = {
    # Random placement
    "EnvEmpty2DRobotPlanarDiskRandom":           "Empty",
    "EnvHighways2DRobotPlanarDiskRandom":        "Highways",
    "EnvConveyor2DRobotPlanarDiskRandom":        "Conveyor",
    "EnvDropRegion2DRobotPlanarDiskRandom":      "Drop Region",
    # Circle formation
    "EnvEmpty2DRobotPlanarDiskCircle":           "Empty",
    "EnvHighways2DRobotPlanarDiskSmallCircle":   "Highways",
    "EnvConveyor2DRobotPlanarDiskCircle":        "Conveyor",
}
# Preferred row order (random first, then circle)
ENV_ORDER = [
    "EnvEmpty2DRobotPlanarDiskRandom",
    "EnvHighways2DRobotPlanarDiskRandom",
    "EnvConveyor2DRobotPlanarDiskRandom",
    "EnvDropRegion2DRobotPlanarDiskRandom",
    "EnvEmpty2DRobotPlanarDiskCircle",
    "EnvHighways2DRobotPlanarDiskSmallCircle",
    "EnvConveyor2DRobotPlanarDiskCircle",
]

# (csv_column, col_title, y_label, ylim_or_None, log_scale)
METRICS = [
    ("success_rate",        "Success Rate",      "SR",           (0.0, 1.05), False),
    ("avg_planning_time",   "Planning Time (s)", "Time (s)",     None,        False),
    ("avg_data_adherence",  "Data Adherence",    "Adherence",    (0.0, 1.05), False),
]

METHOD_STYLES = {
    "MMF:GLIDE+FlowMatching": dict(color="#2166ac", marker="o", linewidth=2.0, label="GLIDE (ours)"),
    "MMD:ECBS+MPD":           dict(color="#d6604d", marker="s", linewidth=1.5, linestyle="--", label="ECBS + MPD"),
    "MMD:PP+MPD":             dict(color="#4dac26", marker="^", linewidth=1.5, linestyle="--", label="PP + MPD"),
}
DEFAULT_STYLE = dict(marker="D", linewidth=1.5)


def _find_latest_csv(directory: str) -> Optional[str]:
    paths = sorted(glob(os.path.join(directory, "comparison_*.csv")))
    return paths[-1] if paths else None


def _method_style(method: str) -> dict:
    if method in METHOD_STYLES:
        return METHOD_STYLES[method].copy()
    # Auto-assign for unknown methods
    return {**DEFAULT_STYLE, "label": method}


def _auto_title(df: pd.DataFrame) -> str:
    envs = " ".join(df["environment"].unique())
    if "Circle" in envs:
        return "GLIDE vs Baselines — Circle Formation"
    if "Random" in envs:
        return "GLIDE vs Baselines — Random Placement"
    return "GLIDE vs Baselines"


def plot_grid(df: pd.DataFrame, out_png: str, title: str = ""):
    if not title:
        title = _auto_title(df)
    # Determine environments present (in preferred order)
    present_envs = [e for e in ENV_ORDER if e in df["environment"].unique()]
    # Add any extras not in ENV_ORDER
    for e in sorted(df["environment"].unique()):
        if e not in present_envs:
            present_envs.append(e)

    present_metrics = [(col, ct, yl, ylim, log) for col, ct, yl, ylim, log in METRICS
                       if col in df.columns]

    n_rows = len(present_envs)
    n_cols = len(present_metrics)

    fig, axes = plt.subplots(
        nrows=n_rows, ncols=n_cols,
        figsize=(4.2 * n_cols, 2.8 * n_rows),
        squeeze=False,
    )

    methods = sorted(df["comparison_method"].unique())

    for row_idx, env in enumerate(present_envs):
        df_env = df[df["environment"] == env]
        env_label = ENV_LABELS.get(env, env)

        for col_idx, (col, col_title, y_label, ylim, log_scale) in enumerate(present_metrics):
            ax = axes[row_idx][col_idx]

            for method in methods:
                df_m = (df_env[df_env["comparison_method"] == method]
                        .sort_values("num_agents"))
                if df_m.empty or col not in df_m.columns:
                    continue

                # For non-SR metrics skip agent counts where SR == 0
                if col != "success_rate" and "success_rate" in df_m.columns:
                    df_m = df_m[df_m["success_rate"] > 0]
                if df_m.empty:
                    continue

                x = df_m["num_agents"].to_numpy()
                y = df_m[col].to_numpy()
                style = _method_style(method)
                label = style.pop("label", method)
                ax.plot(x, y, label=label, **style)

            # Formatting
            if ylim:
                ax.set_ylim(*ylim)
            if log_scale:
                ax.set_yscale("log")
            ax.set_xlabel("# agents", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, linestyle="--", alpha=0.4)

            # Column title only on top row
            if row_idx == 0:
                ax.set_title(col_title, fontsize=10, fontweight="bold", pad=6)

            # Y-label only on leftmost column
            if col_idx == 0:
                ax.set_ylabel(y_label, fontsize=8)

        # Environment label on the left of each row
        axes[row_idx][0].annotate(
            env_label,
            xy=(0, 0.5), xycoords="axes fraction",
            xytext=(-0.52, 0.5), textcoords="axes fraction",
            ha="right", va="center",
            fontsize=10, fontweight="bold",
            rotation=0,
        )

    # Shared legend at the top
    handles, labels = [], []
    for method in methods:
        style = _method_style(method)
        label = style.pop("label", method)
        h = plt.Line2D([0], [0], label=label, **style)
        handles.append(h)
        labels.append(label)

    fig.legend(
        handles, labels,
        loc="upper center",
        ncol=len(methods),
        bbox_to_anchor=(0.5, 1.02),
        fontsize=9,
        frameon=True,
    )

    fig.suptitle(title, fontsize=12, y=1.06)
    fig.tight_layout(rect=[0.08, 0, 1, 1])  # leave room on left for env labels
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",    type=str, default="", help="Path to comparison CSV")
    parser.add_argument("--latest", action="store_true",  help="Use latest CSV in comparison_results_random/")
    parser.add_argument("--out",    type=str, default="", help="Output PNG (default: next to CSV)")
    args = parser.parse_args()

    csv_path = args.csv
    if args.latest or not csv_path:
        csv_path = _find_latest_csv(DEFAULT_CSV_DIR)
        if not csv_path:
            raise FileNotFoundError(f"No comparison_*.csv found in {DEFAULT_CSV_DIR}")

    df = pd.read_csv(csv_path)

    required = {"comparison_method", "num_agents", "environment"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing columns: {required - set(df.columns)}")

    out_png = args.out or csv_path.replace(".csv", "_grid.png")
    plot_grid(df, out_png)


if __name__ == "__main__":
    main()
