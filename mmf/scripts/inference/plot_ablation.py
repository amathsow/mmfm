"""
Plot GLIDE Ablation Study results.

Single-panel line plot: success rate vs. number of agents,
with one curve per variant (GLIDE, Uniform-Mass, No-SCP, No-Certifier).

Usage:
  python mmf/scripts/inference/plot_ablation.py --latest
  python mmf/scripts/inference/plot_ablation.py --csv ablation_results/ablation_2026-03-22-14-00-00.csv
  python mmf/scripts/inference/plot_ablation.py --out docs/images/ablation.png
"""

import os
import argparse
from glob import glob
from typing import Optional

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MMFM_ROOT       = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DEFAULT_CSV_DIR = os.path.join(MMFM_ROOT, "ablation_results")
ICON_DIR        = os.path.join(MMFM_ROOT, "fm_ode_results")

ENV_ICONS = {
    "EnvEmpty2D-RobotPlanarDisk":    os.path.join(ICON_DIR, "empty_map.png"),
    "EnvHighways2D-RobotPlanarDisk": os.path.join(ICON_DIR, "highways_map.png"),
    "EnvConveyor2D-RobotPlanarDisk": os.path.join(ICON_DIR, "conveyor_map.png"),
}
ENV_LABELS = {
    "EnvEmpty2D-RobotPlanarDisk":    "Empty",
    "EnvHighways2D-RobotPlanarDisk": "Highways",
    "EnvConveyor2D-RobotPlanarDisk": "Conveyor",
}

VARIANT_STYLES = {
    "GLIDE":        dict(color="#1a6faf", marker="o", markersize=9, linewidth=2.4, linestyle="-",  label="GLIDE (full)"),
    "Uniform-Mass": dict(color="#e87d2b", marker="s", markersize=7, linewidth=1.6, linestyle="--", label="Uniform Mass"),
    "No-SCP":       dict(color="#2e9e44", marker="^", markersize=7, linewidth=1.6, linestyle=":",  label="No SCP"),
    "No-Certifier": dict(color="#c62b2b", marker="D", markersize=6, linewidth=1.6, linestyle="-.", label="No Certifier"),
}
VARIANT_ORDER = ["GLIDE", "Uniform-Mass", "No-SCP", "No-Certifier"]


def _find_latest_csv(directory: str) -> Optional[str]:
    # New layout: ablation_results/ablation_<timestamp>/ablation_combined.csv
    nested = sorted(glob(os.path.join(directory, "ablation_*", "ablation_combined.csv")))
    if nested:
        return nested[-1]
    # Legacy flat layout: ablation_results/ablation_<timestamp>.csv
    flat = sorted(glob(os.path.join(directory, "ablation_*.csv")))
    return flat[-1] if flat else None


METRIC_INFO = {
    "success_rate":             dict(col="success_rate",             ylabel="Success rate",        ylim=(0.0, 1.05),  hline=1.0),
    "avg_planning_time":        dict(col="avg_planning_time",        ylabel="Planning time (s)",   ylim=None,         hline=None),
    "fail_rate_collision_agents": dict(col="fail_rate_collision_agents", ylabel="Collision-failure rate", ylim=(0.0, 1.05), hline=0.0),
}


def plot_ablation(df: pd.DataFrame, out_png: str, metric: str = "success_rate"):
    info = METRIC_INFO[metric]
    col, ylabel, ylim, hline = info["col"], info["ylabel"], info["ylim"], info["hline"]

    variants = [v for v in VARIANT_ORDER if v in df["variant"].unique()]

    fig, ax = plt.subplots(figsize=(5.2, 3.4))

    # Use categorical x positions so N values are evenly spaced regardless of
    # gaps in the agent counts (e.g. dropping N=15).
    all_n = sorted(df["num_agents"].dropna().unique().astype(int).tolist())
    n_to_pos = {n: i for i, n in enumerate(all_n)}

    # Small horizontal offset to disambiguate overlapping lines
    offsets = {"GLIDE": 0.0, "Uniform-Mass": -0.08, "No-Certifier": 0.08, "No-SCP": 0.0}
    for variant in variants:
        df_v = df[df["variant"] == variant].sort_values("num_agents")
        if df_v.empty:
            continue
        style = VARIANT_STYLES[variant].copy()
        label = style.pop("label", variant)
        x_pos = [n_to_pos[int(n)] for n in df_v["num_agents"]]
        x_jit = [x + offsets.get(variant, 0.0) for x in x_pos]
        ax.plot(x_jit, df_v[col], label=label, **style)

    if hline is not None:
        ax.axhline(hline, color="green", ls=":", lw=1.0, alpha=0.4)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel("# agents", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)

    ax.set_xticks(list(n_to_pos.values()))
    ax.set_xticklabels([str(n) for n in all_n])

    # Embed environment icon (upper-right of the axes), if the CSV identifies one
    env_keys = df["environment"].dropna().unique().tolist() if "environment" in df.columns else []
    env_key  = env_keys[0] if env_keys else ""
    icon_path = ENV_ICONS.get(env_key, "")
    if icon_path and os.path.exists(icon_path):
        from matplotlib.image import imread
        from mpl_toolkits.axes_grid1.inset_locator import inset_axes
        img = imread(icon_path)
        axins = inset_axes(ax, width="22%", height="32%", loc="center")
        axins.imshow(img)
        axins.axis("off")
        axins.set_title(f"{ENV_LABELS.get(env_key, env_key)} Map",
                        fontsize=7, fontweight="bold", pad=2)

    ax.legend(loc="lower left", fontsize=9, frameon=True)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",    type=str, default="", help="Path to ablation CSV")
    parser.add_argument("--latest", action="store_true",  help="Use latest CSV in ablation_results/")
    parser.add_argument("--out",    type=str, default="", help="Output PNG path")
    parser.add_argument("--metric", type=str, default="success_rate",
                        choices=list(METRIC_INFO.keys()),
                        help="Metric to plot (default: success_rate)")
    args = parser.parse_args()

    csv_path = args.csv
    if args.latest or not csv_path:
        csv_path = _find_latest_csv(DEFAULT_CSV_DIR)
        if not csv_path:
            raise FileNotFoundError(f"No ablation_*.csv found in {DEFAULT_CSV_DIR}")

    df = pd.read_csv(csv_path)

    metric_col = METRIC_INFO[args.metric]["col"]
    required = {"variant", "num_agents", metric_col}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    # Default output: ablation_<metric>.png next to the CSV (inside the run folder)
    if args.out:
        out_png = args.out
    else:
        suffix  = "" if args.metric == "success_rate" else f"_{args.metric}"
        out_png = os.path.join(os.path.dirname(csv_path), f"ablation{suffix}.png")
    plot_ablation(df, out_png, metric=args.metric)


if __name__ == "__main__":
    main()
