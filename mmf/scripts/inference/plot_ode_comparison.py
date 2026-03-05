"""
Plot ODE Solver Comparison Results.

Layout mirrors plot_mapf_comparison.py:
  Rows    = environments (label on the left)
  Columns = planning time | speedup vs euler | success rate | data adherence

Usage:
  python mmf/scripts/inference/plot_ode_comparison.py
  python mmf/scripts/inference/plot_ode_comparison.py --csv ode_comparison_results/ode_comparison_2026-03-04-20-47-37.csv
  python mmf/scripts/inference/plot_ode_comparison.py --latest
  python mmf/scripts/inference/plot_ode_comparison.py --out my_figure.png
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
DEFAULT_CSV_DIR = os.path.join(MMFM_ROOT, "ode_comparison_results")

# ── cosmetics ─────────────────────────────────────────────────────────────────
ENV_LABELS = {
    "EnvEmpty2D-RobotPlanarDisk":      "Empty",
    "EnvHighways2D-RobotPlanarDisk":   "Highways",
    "EnvConveyor2D-RobotPlanarDisk":   "Conveyor",
    "EnvDropRegion2D-RobotPlanarDisk": "Drop Region",
}
ENV_ORDER = [
    "EnvEmpty2D-RobotPlanarDisk",
    "EnvHighways2D-RobotPlanarDisk",
    "EnvConveyor2D-RobotPlanarDisk",
    "EnvDropRegion2D-RobotPlanarDisk",
]

# (csv_column, col_title, y_label, ylim_or_None, pct)
METRICS = [
    ("avg_planning_time",  "Planning Time (s)", "Time (s)",       None,        False),
    ("success_rate",       "Success Rate",      "SR",             (0.0, 1.05), False),
    ("avg_data_adherence", "Data Adherence",    "Adherence",      (0.0, 1.05), False),
]

SOLVER_STYLES = {
    "euler": dict(color="#4C72B0", marker="o", linewidth=2.0, linestyle="-",  label="Euler"),
    "kar":   dict(color="#DD8452", marker="s", linewidth=2.0, linestyle="-",  label="KAR (ours)"),
    "rk4":   dict(color="#55A868", marker="^", linewidth=1.8, linestyle="--", label="RK4"),
}
DEFAULT_STYLE = dict(marker="D", linewidth=1.5)

SOLVER_ORDER = ["euler", "kar", "rk4"]


# ── helpers ───────────────────────────────────────────────────────────────────
def _find_latest_csv(directory: str) -> Optional[str]:
    paths = sorted(glob(os.path.join(directory, "ode_comparison_*.csv")))
    return paths[-1] if paths else None


def _solver_style(solver: str) -> dict:
    if solver in SOLVER_STYLES:
        return SOLVER_STYLES[solver].copy()
    return {**DEFAULT_STYLE, "label": solver.upper()}


def _add_speedup(df: pd.DataFrame) -> pd.DataFrame:
    """Add speedup column: euler_time / solver_time per (environment, num_agents)."""
    euler = (df[df["solver"] == "euler"]
             .set_index(["environment", "num_agents"])["avg_planning_time"])
    def _spd(row):
        key = (row["environment"], row["num_agents"])
        et = euler.get(key, float("nan"))
        return et / row["avg_planning_time"] if row["solver"] != "euler" else 1.0
    df = df.copy()
    df["speedup"] = df.apply(_spd, axis=1)
    return df


# ── main plot ─────────────────────────────────────────────────────────────────
def plot_grid(df: pd.DataFrame, out_png: str, title: str = "ODE Solver Comparison — GLIDE"):
    df = _add_speedup(df)

    present_envs = [e for e in ENV_ORDER if e in df["environment"].unique()]
    for e in sorted(df["environment"].unique()):
        if e not in present_envs:
            present_envs.append(e)

    present_metrics = [(col, ct, yl, ylim, pct)
                       for col, ct, yl, ylim, pct in METRICS
                       if col in df.columns]

    solvers = [s for s in SOLVER_ORDER if s in df["solver"].unique()]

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

        for col_idx, (col, col_title, y_label, ylim, pct) in enumerate(present_metrics):
            ax = axes[row_idx][col_idx]

            for solver in solvers:
                df_s = df_env[df_env["solver"] == solver].sort_values("num_agents")
                if df_s.empty or col not in df_s.columns:
                    continue

                # For non-SR metrics skip agent counts where SR == 0
                if col != "success_rate" and "success_rate" in df_s.columns:
                    df_s = df_s[df_s["success_rate"] > 0]
                if df_s.empty:
                    continue

                x = df_s["num_agents"].to_numpy()
                y = df_s[col].to_numpy()
                style = _solver_style(solver)
                label = style.pop("label", solver)
                ax.plot(x, y, label=label, **style)

                # Mark failed trials with a red cross on success_rate plot
                if col == "success_rate":
                    fail = df_s[df_s["success_rate"] < 1.0]
                    if not fail.empty:
                        ax.scatter(fail["num_agents"], fail["success_rate"],
                                   marker="x", s=80, color="red", zorder=5, lw=2)

            # Reference line for speedup and success rate
            if col == "speedup":
                ax.axhline(1.0, color="black", ls=":", lw=1.0, alpha=0.5)
            if col == "success_rate":
                ax.axhline(1.0, color="green", ls=":", lw=1.0, alpha=0.4)

            if ylim:
                ax.set_ylim(*ylim)
            ax.set_xlabel("# agents", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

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
    for solver in solvers:
        style = _solver_style(solver)
        label = style.pop("label", solver)
        h = plt.Line2D([0], [0], label=label, **style)
        handles.append(h)
        labels.append(label)

    fig.legend(
        handles, labels,
        loc="upper center",
        ncol=len(solvers),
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
    parser = argparse.ArgumentParser(description="Plot ODE solver comparison results")
    parser.add_argument("--csv",    type=str, default="",
                        help="Path to comparison CSV")
    parser.add_argument("--latest", action="store_true",
                        help="Use latest CSV in ode_comparison_results/")
    parser.add_argument("--out",    type=str, default="",
                        help="Output PNG (default: next to CSV as _grid.png)")
    args = parser.parse_args()

    csv_path = args.csv
    if args.latest or not csv_path:
        csv_path = _find_latest_csv(DEFAULT_CSV_DIR)
        if not csv_path:
            raise FileNotFoundError(
                f"No ode_comparison_*.csv found in {DEFAULT_CSV_DIR}. "
                f"Pass --csv path/to/file.csv explicitly."
            )

    df = pd.read_csv(csv_path)

    required = {"solver", "num_agents", "environment"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV missing columns: {required - set(df.columns)}")

    out_png = args.out or csv_path.replace(".csv", "_grid.png")
    plot_grid(df, out_png)


if __name__ == "__main__":
    main()
