"""
Plot GLIDE vs GLIDE-Parallel Comparison Results.

Layout mirrors plot_ode_comparison.py:
  Rows    = environments (label on the left)
  Columns = planning time | success rate | data adherence

Usage:
  python mmf/scripts/inference/plot_glide_parallel_comparison.py
  python mmf/scripts/inference/plot_glide_parallel_comparison.py --csv glide_parallel_comparison_results/glide_parallel_comparison_2026-03-05-15-50-39.csv
  python mmf/scripts/inference/plot_glide_parallel_comparison.py --latest
  python mmf/scripts/inference/plot_glide_parallel_comparison.py --out my_figure.png
"""

import os
import argparse
from glob import glob
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── paths ─────────────────────────────────────────────────────────────────────
MMFM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DEFAULT_CSV_DIR = os.path.join(MMFM_ROOT, "glide_parallel_comparison_results")

# ── cosmetics ─────────────────────────────────────────────────────────────────
ENV_LABELS = {
    "EnvEmpty2D-RobotPlanarDisk":      "Empty",
    "EnvHighways2D-RobotPlanarDisk":   "Highways",
    "EnvConveyor2D-RobotPlanarDisk":   "Conveyor",
    "EnvDropRegion2D-RobotPlanarDisk": "Drop Region",
}
ENV_ORDER = [
    "EnvConveyor2D-RobotPlanarDisk",
    "EnvHighways2D-RobotPlanarDisk",
    "EnvEmpty2D-RobotPlanarDisk",
    "EnvDropRegion2D-RobotPlanarDisk",
]

# (csv_column, col_title, y_label, ylim_or_None)
METRICS = [
    ("avg_planning_time",  "Planning Time (s)", "Time (s)",  None),
    ("success_rate",       "Success Rate",      "SR",        (0.0, 1.05)),
    ("avg_data_adherence", "Data Adherence",    "Adherence", (0.0, 1.05)),
]

PLANNER_STYLES = {
    "GLIDE":          dict(color="#4C72B0", marker="o", linewidth=2.0, linestyle="--", label="GLIDE"),
    "GLIDE-Parallel": dict(color="#DD8452", marker="s", linewidth=2.0, linestyle="-",  label="GLIDE-Parallel"),
}
DEFAULT_STYLE = dict(marker="D", linewidth=1.5)
PLANNER_ORDER = ["GLIDE-Parallel", "GLIDE"]


# ── helpers ───────────────────────────────────────────────────────────────────
def _find_latest_csv(directory: str) -> Optional[str]:
    paths = sorted(glob(os.path.join(directory, "glide_parallel_comparison_*.csv")))
    return paths[-1] if paths else None


def _planner_style(planner: str) -> dict:
    if planner in PLANNER_STYLES:
        return PLANNER_STYLES[planner].copy()
    return {**DEFAULT_STYLE, "label": planner}


# ── main plot ─────────────────────────────────────────────────────────────────
def plot_grid(df: pd.DataFrame, out_png: str, title: str = "GLIDE vs GLIDE-Parallel"):
    present_envs = [e for e in ENV_ORDER if e in df["environment"].unique()]
    for e in sorted(df["environment"].unique()):
        if e not in present_envs:
            present_envs.append(e)

    present_metrics = [(col, ct, yl, ylim)
                       for col, ct, yl, ylim in METRICS
                       if col in df.columns]

    planners = [p for p in PLANNER_ORDER if p in df["planner"].unique()]
    for p in df["planner"].unique():
        if p not in planners:
            planners.append(p)

    n_rows = len(present_envs)
    n_cols = len(present_metrics)

    fig, axes = plt.subplots(
        nrows=n_rows, ncols=n_cols,
        figsize=(4.2 * n_cols, 2.8 * n_rows),
        squeeze=False,
    )

    for row_idx, env in enumerate(present_envs):
        df_env = df[df["environment"] == env]
        env_label = ENV_LABELS.get(env, env)

        for col_idx, (col, col_title, y_label, ylim) in enumerate(present_metrics):
            ax = axes[row_idx][col_idx]

            for planner in planners:
                df_p = df_env[df_env["planner"] == planner].sort_values("num_agents")
                if df_p.empty or col not in df_p.columns:
                    continue

                # For non-SR metrics skip agent counts where SR == 0
                if col != "success_rate" and "success_rate" in df_p.columns:
                    df_p = df_p[df_p["success_rate"] > 0]
                if df_p.empty:
                    continue

                x = df_p["num_agents"].to_numpy()
                y = df_p[col].to_numpy()
                style = _planner_style(planner)
                label = style.pop("label", planner)
                ax.plot(x, y, label=label, **style)

                # Mark partial success on success_rate plot
                if col == "success_rate":
                    fail = df_p[df_p["success_rate"] < 1.0]
                    if not fail.empty:
                        ax.scatter(fail["num_agents"], fail["success_rate"],
                                   marker="x", s=80, color="red", zorder=5, lw=2)

            if col == "success_rate":
                ax.axhline(1.0, color="green", ls=":", lw=1.0, alpha=0.4)

            if ylim:
                ax.set_ylim(*ylim)
            ax.set_xlabel("# agents", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if row_idx == 0:
                ax.set_title(col_title, fontsize=10, fontweight="bold", pad=6)

            if col_idx == 0:
                ax.set_ylabel(y_label, fontsize=8)

        axes[row_idx][0].annotate(
            env_label,
            xy=(0, 0.5), xycoords="axes fraction",
            xytext=(-0.52, 0.5), textcoords="axes fraction",
            ha="right", va="center",
            fontsize=10, fontweight="bold",
            rotation=0,
        )

    # Shared legend
    handles, labels = [], []
    for planner in planners:
        style = _planner_style(planner)
        label = style.pop("label", planner)
        h = plt.Line2D([0], [0], label=label, **style)
        handles.append(h)
        labels.append(label)

    fig.legend(
        handles, labels,
        loc="upper center",
        ncol=len(planners),
        bbox_to_anchor=(0.5, 1.02),
        fontsize=9,
        frameon=True,
    )

    fig.suptitle(title, fontsize=12, y=1.06)
    fig.tight_layout(rect=[0.08, 0, 1, 1])
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


# ── entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Plot GLIDE vs GLIDE-Parallel comparison")
    parser.add_argument("--csv",    type=str, default="",
                        help="Path to comparison CSV")
    parser.add_argument("--latest", action="store_true",
                        help="Use latest CSV in glide_parallel_comparison_results/")
    parser.add_argument("--out",    type=str, default="",
                        help="Output PNG (default: next to CSV as _grid.png)")
    args = parser.parse_args()

    csv_path = args.csv
    if args.latest or not csv_path:
        csv_path = _find_latest_csv(DEFAULT_CSV_DIR)
        if not csv_path:
            raise FileNotFoundError(
                f"No glide_parallel_comparison_*.csv found in {DEFAULT_CSV_DIR}. "
                f"Pass --csv path/to/file.csv explicitly."
            )

    df = pd.read_csv(csv_path)

    required = {"planner", "num_agents", "environment"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing columns: {required - set(df.columns)}")

    out_png = args.out or csv_path.replace(".csv", "_grid.png")
    plot_grid(df, out_png)


if __name__ == "__main__":
    main()
