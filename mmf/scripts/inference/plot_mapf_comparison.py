"""
Plot MAPF comparison results from a combined comparison CSV.

Usage:
  conda run -n mmd python mmf/scripts/inference/plot_mapf_comparison.py --csv comparison_results/comparison_YYYY-mm-dd-HH-MM-SS.csv
  conda run -n mmd python mmf/scripts/inference/plot_mapf_comparison.py --latest
"""

import os
import argparse
from glob import glob
from typing import Optional


def _find_latest_comparison_csv(comparison_dir: str) -> Optional[str]:
    paths = sorted(glob(os.path.join(comparison_dir, "comparison_*.csv")))
    return paths[-1] if paths else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default="", help="Path to comparison_*.csv")
    parser.add_argument("--latest", action="store_true", help="Use latest comparison_*.csv in comparison_results/")
    parser.add_argument("--out", type=str, default="", help="Output PNG path (default: same as CSV but .png)")
    parser.add_argument("--by_env", action="store_true", help="Also generate one plot per environment")
    parser.add_argument("--env", type=str, default="", help="Only plot a single environment (exact match)")
    parser.add_argument("--no-std", action="store_true", help="Don't show standard deviation bands")
    args = parser.parse_args()

    mmfm_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
    comparison_dir = os.path.join(mmfm_root, "comparison_results")

    csv_path = args.csv
    if args.latest or not csv_path:
        csv_path = _find_latest_comparison_csv(comparison_dir)
        if not csv_path:
            raise FileNotFoundError(f"No comparison_*.csv found in {comparison_dir}")

    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)

    if args.env:
        if "environment" not in df.columns:
            raise ValueError("CSV has no 'environment' column; cannot filter by --env")
        df = df[df["environment"] == args.env].copy()
        if df.empty:
            raise ValueError(f"No rows found for environment={args.env!r}")

    # Filter out rows that look like "missing results" (all zeros)
    # We consider a row valid if any of these are true:
    # - success_rate > 0
    # - any fail_rate is > 0
    # This prevents averaging in placeholder zeros when some envs didn't finish.
    fail_cols = [c for c in ["fail_rate_runtime_limit", "fail_rate_no_solution", "fail_rate_collision_agents"] if c in df.columns]
    if "success_rate" in df.columns and fail_cols:
        valid = (df["success_rate"] > 0)
        for c in fail_cols:
            valid = valid | (df[c] > 0)
        df = df[valid].copy()

    if df.empty:
        raise ValueError("After filtering missing rows, no data remains to plot.")

    if not {"comparison_method", "num_agents"}.issubset(df.columns):
        raise ValueError("CSV must contain comparison_method and num_agents columns.")

    metric_specs = [
        ("success_rate", "Success rate", (0.0, 1.05), False),
        ("avg_planning_time", "Planning time (s)", None, True),
        ("avg_data_adherence", "Data adherence", (0.0, 1.05), False),
    ]
    metric_specs = [m for m in metric_specs if m[0] in df.columns]
    if not metric_specs:
        raise ValueError("No recognized metric columns found to plot.")

    def make_plot(df_plot: "pd.DataFrame", out_png: str, title_suffix: str = "", show_std: bool = True):
        group_cols = ["comparison_method", "num_agents"]
        mean_df = df_plot.groupby(group_cols)[[m[0] for m in metric_specs]].mean().reset_index()
        std_df = df_plot.groupby(group_cols)[[m[0] for m in metric_specs]].std().reset_index() if show_std else None
        methods = sorted(mean_df["comparison_method"].unique().tolist())

        n_plots = len(metric_specs)
        ncols = 2
        nrows = (n_plots + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(11, 3.8 * nrows), squeeze=False)

        for ax_idx, (col, title, ylim, logy) in enumerate(metric_specs):
            r = ax_idx // ncols
            c = ax_idx % ncols
            ax = axes[r][c]

            for method in methods:
                sub_mean = mean_df[mean_df["comparison_method"] == method].sort_values("num_agents")
                if sub_mean.empty:
                    continue

                # For non-success metrics, filter out points where success_rate is 0
                if col != "success_rate" and "success_rate" in sub_mean.columns:
                    sub_mean = sub_mean[sub_mean["success_rate"] > 0]
                    if sub_mean.empty:
                        continue

                x = sub_mean["num_agents"].to_numpy()
                y = sub_mean[col].to_numpy()
                ax.plot(x, y, marker="o", linewidth=2, label=method)

                if show_std and std_df is not None:
                    sub_std = std_df[std_df["comparison_method"] == method].sort_values("num_agents")
                    # Filter to same agent counts as mean
                    sub_std = sub_std[sub_std["num_agents"].isin(x)]
                    if len(sub_std) == len(x) and col in sub_std.columns:
                        y_std = sub_std[col].to_numpy()
                        if y_std is not None and not pd.isna(y_std).all():
                            ax.fill_between(x, y - y_std, y + y_std, alpha=0.15)

            ax.set_title(title)
            ax.set_xlabel("num_agents")
            if ylim is not None:
                ax.set_ylim(*ylim)
            if logy:
                ax.set_yscale("log")

        # Hide unused axes
        for ax_idx in range(n_plots, nrows * ncols):
            r = ax_idx // ncols
            c = ax_idx % ncols
            axes[r][c].axis("off")

        # Legend
        handles, labels = axes[0][0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), fontsize=8)
        fig.suptitle(f"MAPF Comparison{title_suffix}", y=1.08, fontsize=12)
        fig.tight_layout()
        fig.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved plot: {out_png}")

    # Overall plot (aggregated over environments)
    out_png = args.out or csv_path.replace(".csv", ".png")
    show_std = not args.no_std
    make_plot(df, out_png, title_suffix=" (aggregated)", show_std=show_std)

    # Per-environment plots
    if args.by_env:
        if "environment" not in df.columns:
            print("Skipping --by_env plots (CSV has no environment column).")
            return
        for env in sorted(df["environment"].unique().tolist()):
            df_env = df[df["environment"] == env].copy()
            env_safe = env.replace("/", "_")
            out_env = out_png.replace(".png", f"__{env_safe}.png")
            make_plot(df_env, out_env, title_suffix=f" ({env})", show_std=show_std)


if __name__ == "__main__":
    main()


