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
ICON_DIR = os.path.join(MMFM_ROOT, "fm_ode_results")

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
    "EnvDropRegion2DRobotPlanarDiskCircle":      "Drop Region",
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
    "EnvDropRegion2DRobotPlanarDiskCircle",
]

ENV_ICONS = {
    "EnvEmpty2DRobotPlanarDiskRandom":         os.path.join(ICON_DIR, "empty_map.png"),
    "EnvHighways2DRobotPlanarDiskRandom":      os.path.join(ICON_DIR, "highways_map.png"),
    "EnvConveyor2DRobotPlanarDiskRandom":      os.path.join(ICON_DIR, "conveyor_map.png"),
    "EnvEmpty2DRobotPlanarDiskCircle":         os.path.join(ICON_DIR, "empty_map.png"),
    "EnvHighways2DRobotPlanarDiskSmallCircle": os.path.join(ICON_DIR, "highways_map.png"),
    "EnvConveyor2DRobotPlanarDiskCircle":      os.path.join(ICON_DIR, "conveyor_map.png"),
    "EnvDropRegion2DRobotPlanarDiskCircle":    os.path.join(ICON_DIR, "drop_region_map.png"),
}

# (csv_column, col_title, y_label, ylim_or_None, log_scale)
METRICS = [
    ("avg_planning_time",   "Planning Time (s)", "Time (s)",  None,        False),
    ("success_rate",        "Success Rate",      "SR",        (0.0, 1.05), False),
    ("avg_data_adherence",  "Data Adherence",    "Adherence", (0.0, 1.05), False),
]

METHOD_STYLES = {
    "MMF:GLIDE+FlowMatching":          dict(color="#1a6faf", marker="o",  markersize=8, linewidth=2.4, linestyle="-",  label="GLIDE (ours)"),
    "MMF:GLIDE-Parallel+FlowMatching": dict(color="#5aace0", marker="s",  markersize=7, linewidth=2.0, linestyle="-",  label="GLIDE-Parallel (ours)"),
    "MMF:PP+FlowMatching":             dict(color="#e87d2b", marker="^",  markersize=7, linewidth=1.8, linestyle="-",  label="PP + FM"),
    "MMD:ECBS+MPD":                    dict(color="#c62b2b", marker="s",  markersize=7, linewidth=1.8, linestyle="--", label="ECBS + MMD"),
    "MMD:PP+MPD":                      dict(color="#2e9e44", marker="D",  markersize=6, linewidth=1.8, linestyle="--", label="PP + MMD"),
    # Revision baselines. The "+FlowMatching" suffix is an artefact of the MMF
    # backend naming: ORCA ignores the generative model entirely, and the
    # Straight/RRT variants replace the learned rails with a non-learned prior.
    "MMD:GLIDE+MPD":                   dict(color="#7b3fa0", marker="v",  markersize=7, linewidth=1.8, linestyle="--", label="MMD + SCP"),
    "MMF:GLIDE-RRT+FlowMatching":      dict(color="#1b8a8a", marker="P",  markersize=7, linewidth=1.8, linestyle=":",  label="RRT + SCP"),
    "MMF:ORCA+FlowMatching":           dict(color="#555555", marker="*",  markersize=9, linewidth=1.8, linestyle="-.", label="ORCA"),
}
METHOD_ORDER = [
    "MMF:GLIDE+FlowMatching",
    "MMF:GLIDE-Parallel+FlowMatching",
    "MMF:PP+FlowMatching",
    "MMD:ECBS+MPD",
    "MMD:PP+MPD",
    "MMD:GLIDE+MPD",
    "MMF:GLIDE-RRT+FlowMatching",
    "MMF:ORCA+FlowMatching",
]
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

    present_envs = [e for e in ENV_ORDER if e in df["environment"].unique()]
    for e in sorted(df["environment"].unique()):
        if e not in present_envs:
            present_envs.append(e)

    present_metrics = [(col, ct, yl, ylim, log) for col, ct, yl, ylim, log in METRICS
                       if col in df.columns]

    all_methods = df["comparison_method"].unique()
    methods = [m for m in METHOD_ORDER if m in all_methods]

    n_rows = len(present_envs)
    n_cols = len(present_metrics)

    # Wider per-column footprint so the row of subplots is as wide as the legend
    fig, axes = plt.subplots(
        nrows=n_rows, ncols=n_cols,
        figsize=(3.6 * n_cols, 2.3 * n_rows),
        squeeze=False,
        gridspec_kw={'wspace': 0.35, 'hspace': 0.30},
    )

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
                if col != "success_rate" and "success_rate" in df_m.columns:
                    df_m = df_m[df_m["success_rate"] > 0]
                if df_m.empty:
                    continue

                x = df_m["num_agents"].to_numpy()
                y = df_m[col].to_numpy()
                style = _method_style(method)
                label = style.pop("label", method)
                ax.plot(x, y, label=label, **style)

            if col == "success_rate":
                ax.axhline(1.0, color="green", ls=":", lw=1.0, alpha=0.4)

            if ylim:
                ax.set_ylim(*ylim)
            if log_scale:
                ax.set_yscale("log")

            all_x = sorted(df_env["num_agents"].dropna().unique().astype(int).tolist())
            ax.set_xticks(all_x)
            ax.set_xticklabels([str(v) for v in all_x], fontsize=11)
            # Only put the x-axis label on the bottom row
            if row_idx == len(present_envs) - 1:
                ax.set_xlabel("# agents", fontsize=12)
            ax.tick_params(labelsize=11)
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if row_idx == 0:
                ax.set_title(col_title, fontsize=13, fontweight="bold", pad=14)

            if col_idx == 0:
                ax.set_ylabel(y_label, fontsize=12)
                icon_path = ENV_ICONS.get(env, "")
                if icon_path and os.path.exists(icon_path):
                    from matplotlib.image import imread
                    from mpl_toolkits.axes_grid1.inset_locator import inset_axes as _inset
                    img = imread(icon_path)
                    # Position inset with a small margin from the left edge so the
                    # title doesn't overflow into the y-axis area.
                    axins = _inset(
                        ax, width="100%", height="100%",
                        bbox_to_anchor=(0.08, 0.45, 0.28, 0.45),
                        bbox_transform=ax.transAxes,
                        borderpad=0,
                    )
                    axins.imshow(img)
                    axins.axis("off")
                    axins.set_title(f"{env_label} Map", fontsize=7, fontweight="bold", pad=2)

    # Shared legend (bold labels)
    handles, labels = [], []
    for method in methods:
        style = _method_style(method)
        label = style.pop("label", method)
        h = plt.Line2D([0], [0], label=label, **style)
        handles.append(h)
        labels.append(label)

    fig.tight_layout()
    # Legend clearance scales with number of rows (shorter figures need more headroom)
    legend_y = 1.04 + 0.04 * max(0, 3 - n_rows)
    leg = fig.legend(
        handles, labels,
        loc="upper center",
        ncol=min(len(methods), 5),
        bbox_to_anchor=(0.5, legend_y),
        fontsize=12,
        frameon=True,
    )
    for txt in leg.get_texts():
        txt.set_fontweight("bold")
    fig.subplots_adjust(top=0.86)
    fig.savefig(out_png, dpi=400, bbox_inches="tight")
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
