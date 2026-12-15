"""
Combine per-zone forecaster/scheduler results into one cross-region table and
figure for the paper.

Run this AFTER forecast_ci.py has been run once per zone, so you have:

    results/IN-EA/metrics_summary.csv,  results/IN-EA/scheduling_test.csv
    results/IN-NE/metrics_summary.csv,  results/IN-NE/scheduling_test.csv
    results/IN-NO/...
    results/IN-SO/...
    results/IN-WE/...

Usage:
    python combine_results.py --results-dir results --out results/combined

Produces, in the --out folder:
    cross_region_summary.csv   one row per zone: best model's MAE/skill, and
                                the oracle vs. forecast saving for 1h/4h/8h jobs
    oracle_ceiling.png         bar chart: oracle saving vs. lightgbm saving per
                                zone, for a 4h job, sorted high to low
    region_table.md            the same summary as a Markdown table, ready to
                                paste into the paper
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Full names, used for axis labels and the paper table. Edit if your zone
# folders are named differently.
ZONE_NAMES = {
    "IN-EA": "East",
    "IN-NE": "North-East",
    "IN-NO": "North",
    "IN-SO": "South",
    "IN-WE": "West",
}


def load_zone(zone_dir: Path) -> dict | None:
    m_path = zone_dir / "metrics_summary.csv"
    s_path = zone_dir / "scheduling_test.csv"
    if not (m_path.exists() and s_path.exists()):
        print(f"  skipping {zone_dir.name}: missing metrics_summary.csv or scheduling_test.csv")
        return None

    metrics = pd.read_csv(m_path)
    sched = pd.read_csv(s_path)

    # "best" model by accuracy = lowest MAE among everything except the
    # trivial persistence baseline (which can look artificially good on flat
    # stretches but is not a usable forecast).
    candidates = metrics[metrics["model"] != "persistence"]
    best_row = candidates.loc[candidates["MAE"].idxmin()]
    best_model = best_row["model"]

    # skill vs. the naive-24h baseline: 1 - MAE_model / MAE_naive24h
    # (positive = better than "same hour yesterday")
    naive_mae = metrics.loc[metrics["model"] == "naive_24h", "MAE"]
    skill = 1 - best_row["MAE"] / naive_mae.iloc[0] if len(naive_mae) else float("nan")

    row = {
        "zone": zone_dir.name,
        "region": ZONE_NAMES.get(zone_dir.name, zone_dir.name),
        "best_model": best_model,
        "MAE": best_row["MAE"],
        "RMSE": best_row["RMSE"],
        "MAPE_pct": best_row["MAPE_pct"],
        "skill_vs_naive24h": skill,
    }

    # oracle saving + how much of it the best model captures, for each job length
    for L in sorted(sched["job_hours"].unique()):
        oracle = sched[(sched["job_hours"] == L) & (sched["model"] == best_model)]["oracle_saving_pct"]
        model_saving = sched[(sched["job_hours"] == L) & (sched["model"] == best_model)]["saving_vs_run_now_pct"]
        share = sched[(sched["job_hours"] == L) & (sched["model"] == best_model)]["share_of_oracle_saving_pct"]
        row[f"oracle_saving_{L}h_pct"] = oracle.iloc[0] if len(oracle) else float("nan")
        row[f"{best_model}_saving_{L}h_pct"] = model_saving.iloc[0] if len(model_saving) else float("nan")
        row[f"share_of_oracle_{L}h_pct"] = share.iloc[0] if len(share) else float("nan")

    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default="results", help="folder holding one subfolder per zone")
    ap.add_argument("--out", default="results/combined", help="where to write the combined table and figure")
    ap.add_argument("--job-hours", type=int, default=4, help="job length to use in the figure")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for zone_dir in sorted(results_dir.iterdir()):
        if not zone_dir.is_dir() or zone_dir.name == "combined":
            continue
        print(f"reading {zone_dir.name}")
        row = load_zone(zone_dir)
        if row is not None:
            rows.append(row)

    if not rows:
        raise SystemExit(f"No zone results found under {results_dir}. "
                          f"Run forecast_ci.py for each zone first.")

    summary = pd.DataFrame(rows).sort_values(f"oracle_saving_{args.job_hours}h_pct", ascending=False)
    summary.round(2).to_csv(out / "cross_region_summary.csv", index=False)
    print(f"\nwrote {out / 'cross_region_summary.csv'}")

    # ---- Markdown table for the paper ---------------------------------- #
    L = args.job_hours
    best_col = next(c for c in summary.columns if c.endswith(f"_saving_{L}h_pct") and not c.startswith("oracle")
                     and not c.startswith("share"))
    md_cols = ["region", "best_model", "MAE", "skill_vs_naive24h",
               f"oracle_saving_{L}h_pct", best_col, f"share_of_oracle_{L}h_pct"]
    md = summary[md_cols].rename(columns={
        "region": "Zone",
        "best_model": "Best model",
        "MAE": "MAE (gCO2/kWh)",
        "skill_vs_naive24h": "Skill vs. naive-24h",
        f"oracle_saving_{L}h_pct": f"Oracle saving, {L}h job (%)",
        best_col: f"Forecast saving, {L}h job (%)",
        f"share_of_oracle_{L}h_pct": "Share of oracle captured (%)",
    })
    with open(out / "region_table.md", "w") as f:
        f.write(md.round(2).to_markdown(index=False))
    print(f"wrote {out / 'region_table.md'}")

    # ---- Figure: oracle ceiling vs. what the forecaster actually gets -- #
    fig, ax = plt.subplots(figsize=(7, 4))
    x = range(len(summary))
    width = 0.38
    ax.bar([i - width / 2 for i in x], summary[f"oracle_saving_{L}h_pct"],
           width, label="Oracle (perfect foresight)", color="#1baf7a")
    ax.bar([i + width / 2 for i in x], summary[best_col],
           width, label=f"Best forecaster ({summary['best_model'].iloc[0]})", color="#2a78d6")
    ax.set_xticks(list(x))
    ax.set_xticklabels(summary["region"])
    ax.set_ylabel(f"CO₂ saved vs. running now (%)\n{L}-hour job")
    ax.set_title(f"Ceiling on temporal-shifting savings, by region ({L}h job)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "oracle_ceiling.png", dpi=150)
    print(f"wrote {out / 'oracle_ceiling.png'}")

    print("\n" + md.round(2).to_string(index=False))


if __name__ == "__main__":
    main()