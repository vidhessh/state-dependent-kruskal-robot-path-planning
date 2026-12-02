#!/usr/bin/env python3
"""
analyze_results.py
------------------
Analyze experiment_results/target_comparison_results.csv produced by
warehouse2.py.

Outputs (all under experiment_results/analysis/):
  aggregate_summary.csv
  target_level_comparison.csv
  pairwise_summary.csv
  method_win_counts.csv
  coefficient_summary.csv
  analysis_report.txt
  *.png thesis-ready comparison plots

Usage:
    python3 analyze_results.py
    python3 analyze_results.py --csv experiment_results/target_comparison_results.csv
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Headless plotting: safe on macOS/SSH/CI and never opens a GUI window.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHOD_ORDER = ["Normal", "Enhanced", "Adaptive"]

METRICS = [
    ("distance_m", "Distance (m)", "distance_comparison.png"),
    ("energy", "Energy", "energy_comparison.png"),
    ("travel_time_s", "Travel time (s)", "travel_time_comparison.png"),
    ("composite_w", "Composite cost W*", "composite_cost_comparison.png"),
    ("turns", "Turns", "turns_comparison.png"),
    ("mean_congestion", "Mean congestion", "congestion_comparison.png"),
    ("conflicts", "Conflicts", "conflicts_comparison.png"),
    ("wait", "Wait steps", "wait_comparison.png"),
    ("deadlocks", "Deadlocks", "deadlocks_comparison.png"),
    ("path_switches_accepted", "Accepted path switches", "accepted_switches_comparison.png"),
    ("switches_rejected", "Rejected switches", "rejected_switches_comparison.png"),
    ("local_repairs", "Local repairs", "local_repairs_comparison.png"),
    ("mst_mean_ms", "Mean MST build time (ms)", "mst_time_comparison.png"),
    ("local_update_ms", "Mean local update time (ms)", "local_update_comparison.png"),
    ("edges_reevaluated", "Mean edges re-evaluated", "edges_reevaluated_comparison.png"),
    ("hard_blocked_cells", "Hard-blocked cells", "hard_blocked_comparison.png"),
]

# Metrics for which "lower" is the directly desirable direction.
LOWER_IS_BETTER = {
    "distance_m", "energy", "travel_time_s", "composite_w", "turns",
    "mean_congestion", "conflicts", "wait", "deadlocks",
    "path_switches_accepted", "switches_rejected", "local_repairs",
    "mst_mean_ms", "local_update_ms", "edges_reevaluated",
    "hard_blocked_cells",
}


def parse_args():
    p = argparse.ArgumentParser(description="Analyze Normal/Enhanced/Adaptive warehouse experiments.")
    p.add_argument(
        "--csv",
        default="experiment_results/target_comparison_results.csv",
        help="Input target-comparison CSV.",
    )
    p.add_argument(
        "--out-dir",
        default="experiment_results/analysis",
        help="Directory for summaries and PNG graphs.",
    )
    p.add_argument(
        "--rolling-window",
        type=int,
        default=25,
        help="Rolling mean window for target-level trend plots.",
    )
    return p.parse_args()


def load_and_validate(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {
        "target_number", "seed", "start_row", "start_col",
        "target_row", "target_col", "method",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    df["method"] = df["method"].astype(str)
    unknown = sorted(set(df["method"]) - set(METHOD_ORDER))
    if unknown:
        raise ValueError(f"Unknown method labels in CSV: {unknown}")

    for col, _, _ in METRICS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["target_number"] = pd.to_numeric(df["target_number"], errors="coerce").astype("Int64")

    # Remove exact duplicate rows only; never silently remove legitimate
    # repeated targets or repeated experiments.
    before = len(df)
    df = df.drop_duplicates().copy()
    removed = before - len(df)
    if removed:
        print(f"Removed {removed} exact duplicate CSV rows.")

    return df


def target_completeness(df: pd.DataFrame) -> pd.DataFrame:
    counts = (
        df.groupby("target_number")["method"]
        .agg(lambda s: sorted(set(s)))
        .reset_index(name="methods")
    )
    counts["complete"] = counts["methods"].apply(lambda x: x == METHOD_ORDER)
    counts["method_count"] = counts["methods"].apply(len)
    return counts


def aggregate_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHOD_ORDER:
        sub = df[df["method"] == method]
        for metric, label, _ in METRICS:
            if metric not in sub.columns:
                continue
            x = pd.to_numeric(sub[metric], errors="coerce").dropna()
            if len(x) == 0:
                continue
            rows.append({
                "method": method,
                "metric": metric,
                "label": label,
                "n": int(x.size),
                "mean": float(x.mean()),
                "std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
                "median": float(x.median()),
                "min": float(x.min()),
                "max": float(x.max()),
                "q25": float(x.quantile(0.25)),
                "q75": float(x.quantile(0.75)),
            })
    return pd.DataFrame(rows)


def target_level_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per target, with method-specific columns."""
    keys = [
        "target_number", "seed", "start_row", "start_col",
        "target_row", "target_col",
    ]
    keys = [k for k in keys if k in df.columns]
    base = df[keys].drop_duplicates("target_number").copy()

    for metric, _, _ in METRICS:
        if metric not in df.columns:
            continue
        wide = df.pivot_table(
            index="target_number",
            columns="method",
            values=metric,
            aggfunc="first",
        )
        wide = wide.reindex(columns=METHOD_ORDER)
        wide.columns = [f"{m.lower()}_{metric}" for m in wide.columns]
        base = base.merge(wide, left_on="target_number", right_index=True, how="left")

    # Adaptive-vs-Enhanced relative change. Negative means Adaptive is lower.
    for metric, _, _ in METRICS:
        a = f"adaptive_{metric}"
        e = f"enhanced_{metric}"
        if a in base.columns and e in base.columns:
            denom = base[e].replace(0, np.nan)
            base[f"adaptive_vs_enhanced_pct_{metric}"] = (base[a] - base[e]) / denom * 100.0

    return base.sort_values("target_number")


def pairwise_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric, label, _ in METRICS:
        if metric not in df.columns:
            continue
        wide = df.pivot_table(index="target_number", columns="method", values=metric, aggfunc="first")
        if not all(m in wide.columns for m in METHOD_ORDER):
            continue

        for a, b in [
            ("Adaptive", "Enhanced"),
            ("Adaptive", "Normal"),
            ("Enhanced", "Normal"),
        ]:
            pair = wide[[a, b]].dropna()
            if pair.empty:
                continue

            diff = pair[a] - pair[b]
            denom = pair[b].replace(0, np.nan)
            pct = diff / denom * 100.0

            if metric in LOWER_IS_BETTER:
                better_a = (pair[a] < pair[b]).sum()
                better_b = (pair[b] < pair[a]).sum()
            else:
                better_a = (pair[a] > pair[b]).sum()
                better_b = (pair[b] > pair[a]).sum()

            ties = (pair[a] == pair[b]).sum()

            rows.append({
                "metric": metric,
                "label": label,
                "comparison": f"{a} vs {b}",
                "n_paired_targets": int(len(pair)),
                "mean_a": float(pair[a].mean()),
                "mean_b": float(pair[b].mean()),
                "mean_difference_a_minus_b": float(diff.mean()),
                "median_difference_a_minus_b": float(diff.median()),
                "mean_relative_change_pct": float(pct.replace([np.inf, -np.inf], np.nan).dropna().mean())
                    if pct.notna().any() else np.nan,
                "a_lower_count": int(better_a) if metric in LOWER_IS_BETTER else np.nan,
                "b_lower_count": int(better_b) if metric in LOWER_IS_BETTER else np.nan,
                "a_better_count": int(better_a) if metric not in LOWER_IS_BETTER else np.nan,
                "b_better_count": int(better_b) if metric not in LOWER_IS_BETTER else np.nan,
                "ties": int(ties),
            })
    return pd.DataFrame(rows)


def win_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Per target: count the method with the lowest value for each metric."""
    rows = []
    complete = target_completeness(df)
    complete_ids = set(complete.loc[complete["complete"], "target_number"].tolist())
    d = df[df["target_number"].isin(complete_ids)]

    for metric, label, _ in METRICS:
        if metric not in d.columns:
            continue
        wide = d.pivot_table(index="target_number", columns="method", values=metric, aggfunc="first")
        if not all(m in wide.columns for m in METHOD_ORDER):
            continue
        wide = wide[["Normal", "Enhanced", "Adaptive"]]
        winners = wide.eq(wide.min(axis=1), axis=0)

        for method in METHOD_ORDER:
            rows.append({
                "metric": metric,
                "label": label,
                "method": method,
                "targets_with_minimum": int(winners[method].sum()),
                "targets_total": int(len(wide)),
                "percentage_of_targets": float(winners[method].mean() * 100.0),
            })

    return pd.DataFrame(rows)


def coefficient_summary() -> pd.DataFrame:
    """Read adaptive coefficient history if it exists."""
    path = Path("adaptive_coeff_history.csv")
    if not path.exists():
        return pd.DataFrame()

    coeff_df = pd.read_csv(path)
    coeff_names = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    coeffs = [name for name in coeff_names if name in coeff_df.columns]
    if not coeffs:
        return pd.DataFrame()

    rows = []
    for col in coeffs:
        x = pd.to_numeric(coeff_df[col], errors="coerce").dropna()
        rows.append({
            "coefficient": col,
            "n_predictions": len(x),
            "mean": x.mean(),
            "std": x.std(ddof=1) if len(x) > 1 else 0.0,
            "median": x.median(),
            "min": x.min(),
            "max": x.max(),
        })
    return pd.DataFrame(rows)


def save_bar_chart(agg: pd.DataFrame, metric: str, label: str, out_path: Path):
    sub = agg[agg["metric"] == metric].copy()
    if sub.empty:
        return
    sub = sub.set_index("method").reindex(METHOD_ORDER).reset_index()

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.bar(sub["method"], sub["mean"])
    ax.set_title(f"{label}: Normal vs Enhanced vs Adaptive")
    ax.set_ylabel(label)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_rolling_chart(df: pd.DataFrame, metric: str, label: str, out_path: Path, window: int):
    if metric not in df.columns:
        return
    wide = df.pivot_table(index="target_number", columns="method", values=metric, aggfunc="first")
    wide = wide.reindex(columns=METHOD_ORDER).sort_index()

    if wide.empty:
        return

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for method in METHOD_ORDER:
        if method in wide.columns:
            series = wide[method]
            ax.plot(
                series.index,
                series.rolling(window=max(1, window), min_periods=1).mean(),
                label=f"{method} ({window}-target rolling mean)",
            )
    ax.set_title(f"{label} across targets")
    ax.set_xlabel("Target number")
    ax.set_ylabel(label)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_coefficient_plot(c: pd.DataFrame, out_path: Path):
    if c.empty:
        return
    order = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    c = c.set_index("coefficient").reindex(order).reset_index()
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.bar(c["coefficient"], c["mean"])
    ax.set_title("Adaptive coefficient distribution")
    ax.set_ylabel("Mean coefficient")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_report(
    df: pd.DataFrame,
    complete: pd.DataFrame,
    agg: pd.DataFrame,
    pairs: pd.DataFrame,
    wins: pd.DataFrame,
    coeffs: pd.DataFrame,
    out_path: Path,
):
    n_rows = len(df)
    n_targets = int(df["target_number"].nunique())
    complete_n = int(complete["complete"].sum())

    lines = []
    lines.append("WAREHOUSE NORMAL / ENHANCED / ADAPTIVE EXPERIMENT REPORT")
    lines.append("=" * 72)
    lines.append(f"CSV rows: {n_rows}")
    lines.append(f"Unique targets: {n_targets}")
    lines.append(f"Complete targets (all 3 methods): {complete_n}")
    lines.append(f"Methods present: {', '.join(sorted(df['method'].unique()))}")
    if "seed" in df.columns:
        seeds = sorted(pd.to_numeric(df["seed"], errors="coerce").dropna().unique().tolist())
        lines.append(f"Seeds present: {seeds}")
    lines.append("")

    lines.append("AGGREGATE MEANS")
    lines.append("-" * 72)
    for metric, label, _ in METRICS:
        sub = agg[agg["metric"] == metric]
        if sub.empty:
            continue
        values = []
        for method in METHOD_ORDER:
            r = sub[sub["method"] == method]
            if not r.empty:
                values.append(f"{method}: {r.iloc[0]['mean']:.4f}")
        lines.append(f"{label}: " + " | ".join(values))
    lines.append("")

    lines.append("ADAPTIVE vs ENHANCED — PAIRED TARGET SUMMARY")
    lines.append("-" * 72)
    p = pairs[pairs["comparison"] == "Adaptive vs Enhanced"]
    for _, r in p.iterrows():
        change = r["mean_relative_change_pct"]
        change_txt = "n/a" if pd.isna(change) else f"{change:+.2f}%"
        lines.append(
            f"{r['label']}: mean difference={r['mean_difference_a_minus_b']:+.4f}, "
            f"relative change={change_txt}, paired targets={int(r['n_paired_targets'])}, "
            f"ties={int(r['ties'])}"
        )
    lines.append("")

    lines.append("MINIMUM-METRIC COUNTS BY TARGET")
    lines.append("-" * 72)
    if wins.empty:
        lines.append("No complete three-method targets available.")
    else:
        for metric, label, _ in METRICS:
            w = wins[wins["metric"] == metric]
            if w.empty:
                continue
            bits = [
                f"{r['method']}={int(r['targets_with_minimum'])}/{int(r['targets_total'])}"
                for _, r in w.iterrows()
            ]
            lines.append(f"{label}: " + " | ".join(bits))
    lines.append("")

    if not coeffs.empty:
        lines.append("ADAPTIVE COEFFICIENTS")
        lines.append("-" * 72)
        for _, r in coeffs.iterrows():
            lines.append(
                f"{r['coefficient']}: mean={r['mean']:.4f}, std={r['std']:.4f}, "
                f"min={r['min']:.4f}, max={r['max']:.4f}, n={int(r['n_predictions'])}"
            )
        lines.append("")

    lines.append("Interpretation note")
    lines.append("-" * 72)
    lines.append(
        "These are descriptive statistics from the recorded simulations. "
        "A lower mean is shown for cost-like metrics, but no method is assigned "
        "an overall score or ranking. Inspect the individual metrics and paired "
        "target results when drawing thesis conclusions."
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_validate(csv_path)
    complete = target_completeness(df)
    agg = aggregate_table(df)
    target_wide = target_level_table(df)
    pairs = pairwise_summary(df)
    wins = win_counts(df)
    coeffs = coefficient_summary()

    complete.to_csv(out_dir / "target_completeness.csv", index=False)
    agg.to_csv(out_dir / "aggregate_summary.csv", index=False)
    target_wide.to_csv(out_dir / "target_level_comparison.csv", index=False)
    pairs.to_csv(out_dir / "pairwise_summary.csv", index=False)
    wins.to_csv(out_dir / "method_win_counts.csv", index=False)
    if not coeffs.empty:
        coeffs.to_csv(out_dir / "coefficient_summary.csv", index=False)

    for metric, label, filename in METRICS:
        save_bar_chart(agg, metric, label, out_dir / filename)
        save_rolling_chart(
            df, metric, label,
            out_dir / filename.replace(".png", "_trend.png"),
            args.rolling_window,
        )

    save_coefficient_plot(coeffs, out_dir / "adaptive_coefficient_means.png")
    make_report(df, complete, agg, pairs, wins, coeffs, out_dir / "analysis_report.txt")

    print("=" * 72)
    print("ANALYSIS COMPLETE")
    print("=" * 72)
    print(f"Input              : {csv_path}")
    print(f"Rows               : {len(df)}")
    print(f"Unique targets     : {df['target_number'].nunique()}")
    print(f"Complete targets   : {int(complete['complete'].sum())}")
    print(f"Output directory   : {out_dir}")
    print(f"Aggregate CSV      : {out_dir / 'aggregate_summary.csv'}")
    print(f"Paired summary CSV : {out_dir / 'pairwise_summary.csv'}")
    print(f"Report             : {out_dir / 'analysis_report.txt'}")
    print(f"Graphs generated   : {len(list(out_dir.glob('*.png')))}")
    print("=" * 72)


if __name__ == "__main__":
    main()
