#!/usr/bin/env python3
"""
Day-ahead carbon-intensity forecaster for Indian grid zones.

Input : an Electricity Maps hourly CSV (columns include `datetime` and
        `carbonIntensity`; other columns are read for the quality report).
Output: a folder with
          quality_report.json      data-quality facts for the paper
          clean_hourly.csv         the cleaned hourly series used for modelling
          metrics_summary.csv      accuracy + scheduling metrics per model (test set)
          mae_by_horizon.csv       MAE for each hour ahead (1..24)
          forecasts_<model>.csv    rolling 24 h forecasts in the team's interface format
          grid_truth.csv           actual CI per hour (mef column left for the MEF owner)
          feature_importance.csv   LightGBM feature importance
          lgbm_model.txt           the trained model
          *.png                    three diagnostic plots

Pipeline
  1. load + clean      parse UTC times, drop duplicates, fill only short gaps
  2. quality report    estimated share, emission-factor type, daily swing
  3. build dataset     one row per (issue hour t, horizon h), features use data <= t only
  4. leakage check     change future values, confirm no feature moves
  5. models            persistence, same hour yesterday, same hour last week,
                       7-day same-hour mean, LightGBM
  6. evaluate          MAE / RMSE / MAPE, rank accuracy, and the scheduling test:
                       does the forecast pick the cleanest L-hour window?
  7. write files       forecasts in the interface format + plots

Run
  python forecast_ci.py --csv carbon_intensity_IN-EA.csv
  python forecast_ci.py --csv carbon_intensity_IN-EA.csv --train-end 2024-07-01 --test-start 2025-01-01
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HORIZON = 24                 # hours ahead
IST = "Asia/Kolkata"         # calendar features follow local time, files stay in UTC
JOB_LENGTHS = (1, 4, 8)      # hours, for the scheduling test
SEED = 42


# --------------------------------------------------------------------------- #
# 1. Load and clean
# --------------------------------------------------------------------------- #
def read_table(path: Path) -> pd.DataFrame:
    """Read .csv, .xlsx or .xls (first sheet)."""
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=0)
    return pd.read_csv(path)


def load_csv(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = read_table(path)
    raw.columns = [str(c).strip() for c in raw.columns]
    # accept a renamed UTC column; never use an IST column as the clock
    if "datetime" not in raw.columns and "datetime_utc" in raw.columns:
        raw = raw.rename(columns={"datetime_utc": "datetime"})
    needed = {"datetime", "carbonIntensity"}
    if not needed.issubset(raw.columns):
        sys.exit(f"File must contain {sorted(needed)}; found {list(raw.columns)}")

    raw["time"] = pd.to_datetime(raw["datetime"], utc=True)
    raw = raw.sort_values("time")

    facts: dict = {"file": path.name, "rows_in_file": int(len(raw))}
    if "zone" in raw:
        facts["zones"] = sorted(raw["zone"].dropna().unique().tolist())
    if "emissionFactorType" in raw:
        facts["emission_factor_type"] = raw["emissionFactorType"].value_counts().to_dict()
    if "isEstimated" in raw:
        est = raw["isEstimated"].astype(str).str.strip().str.upper().eq("TRUE")
        facts["share_estimated_pct"] = round(100 * est.mean(), 2)
    if "estimationMethod" in raw:
        facts["estimation_method"] = (
            raw["estimationMethod"].fillna("NONE").value_counts().to_dict()
        )
    if "flowTraced" in raw:
        ft = raw["flowTraced"].astype(str).str.strip().str.upper().eq("TRUE")
        facts["share_flow_traced_pct"] = round(100 * ft.mean(), 2)

    dupes = raw["time"].duplicated(keep="last")
    facts["duplicate_hours_dropped"] = int(dupes.sum())
    raw = raw[~dupes]

    series = raw.set_index("time")["carbonIntensity"].astype(float)
    return series, facts


def clean_hourly(series: pd.Series, max_gap: int) -> tuple[pd.DataFrame, dict]:
    """Reindex to a full hourly grid; interpolate gaps of <= max_gap hours only."""
    full = pd.date_range(series.index.min(), series.index.max(), freq="h", tz="UTC")
    s = series.reindex(full)
    missing = s.isna()

    # length of each run of consecutive missing hours
    run_id = (missing != missing.shift()).cumsum()
    run_len = missing.groupby(run_id).transform("sum")
    short_gap = missing & (run_len <= max_gap)

    filled = s.interpolate(method="time", limit_area="inside")
    s = s.where(~short_gap, filled)

    df = pd.DataFrame({"ci": s, "filled": short_gap})
    facts = {
        "first_hour_utc": str(full.min()),
        "last_hour_utc": str(full.max()),
        "hours_in_range": int(len(full)),
        "missing_hours": int(missing.sum()),
        "short_gaps_filled": int(short_gap.sum()),
        "hours_left_missing": int(df["ci"].isna().sum()),
    }
    return df, facts


def describe_series(df: pd.DataFrame) -> dict:
    """Facts that tell you whether temporal shifting can help at all in this zone."""
    s = df["ci"].dropna()
    local = s.tz_convert(IST)
    by_hour = local.groupby(local.index.hour).mean()
    daily = local.groupby(local.index.date)
    daily_swing = (daily.max() - daily.min())
    return {
        "mean_ci": round(s.mean(), 1),
        "min_ci": round(s.min(), 1),
        "max_ci": round(s.max(), 1),
        "std_ci": round(s.std(), 1),
        "cleanest_hour_ist": int(by_hour.idxmin()),
        "dirtiest_hour_ist": int(by_hour.idxmax()),
        "avg_diurnal_profile_range": round(by_hour.max() - by_hour.min(), 1),
        "median_daily_swing": round(float(daily_swing.median()), 1),
        "median_daily_swing_pct_of_mean": round(100 * float(daily_swing.median()) / s.mean(), 2),
    }


# --------------------------------------------------------------------------- #
# 3. Supervised dataset: one row per (issue time t, horizon h)
# --------------------------------------------------------------------------- #
def _india_holidays(years):
    try:
        import holidays
        return holidays.India(years=sorted(set(years)))
    except ImportError:
        return None


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Every feature is computed from values at or before the issue time t.
    Target-time lags use shift(k - h) with k >= h, so they never look past t.
    """
    s = df["ci"].reset_index(drop=True)
    times = df.index
    hol = _india_holidays(times.tz_convert(IST).year.tolist() + [times.max().year + 1])

    # issue-time features (same for every horizon)
    issue = pd.DataFrame({
        "issue_time": times,
        "last": s,
        "last_minus_1h": s.shift(1),
        "change_1h": s - s.shift(1),
        "change_vs_yesterday": s - s.shift(24),
        "mean_24h": s.rolling(24, min_periods=20).mean(),
        "std_24h": s.rolling(24, min_periods=20).std(),
        "mean_168h": s.rolling(168, min_periods=150).mean(),
    })
    issue["issue_hour_ist"] = times.tz_convert(IST).hour

    blocks = []
    for h in range(1, HORIZON + 1):
        b = issue.copy()
        b["horizon"] = h
        b["target_time"] = times + pd.Timedelta(hours=h)
        b["target"] = s.shift(-h)
        b["lag_24h_target"] = s.shift(24 - h)      # same hour yesterday
        b["lag_48h_target"] = s.shift(48 - h)
        b["lag_168h_target"] = s.shift(168 - h)    # same hour last week
        b["same_hour_mean_7d"] = pd.concat(
            [s.shift(24 * k - h) for k in range(1, 8)], axis=1
        ).mean(axis=1)

        local = b["target_time"].dt.tz_convert(IST)
        b["hour"] = local.dt.hour
        b["dow"] = local.dt.dayofweek
        b["month"] = local.dt.month
        doy = local.dt.day_of_year
        b["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        b["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        b["is_weekend"] = (b["dow"] >= 5).astype(int)
        b["is_holiday"] = (
            local.dt.date.map(lambda d: d in hol).astype(int) if hol is not None else 0
        )
        blocks.append(b)

    data = pd.concat(blocks, ignore_index=True)

    # Residual set-up. Indian grids get cleaner every year, so test-period values can
    # sit below anything seen in training, and trees cannot predict outside the range
    # they were trained on. So every level feature, and the target, is expressed
    # relative to a BASE forecast (the 7-day same-hour mean); the model learns only
    # the correction, which looks the same whatever the overall level.
    base = data[BASE]
    for col, rel in [("last", "rel_last"), ("last_minus_1h", "rel_last_minus_1h"),
                     ("lag_24h_target", "rel_lag_24h"), ("lag_48h_target", "rel_lag_48h"),
                     ("lag_168h_target", "rel_lag_168h"), ("mean_24h", "rel_mean_24h"),
                     ("mean_168h", "rel_mean_168h")]:
        data[rel] = data[col] - base
    data["target_rel"] = data["target"] - base
    return data.dropna(subset=["target"])


BASE = "same_hour_mean_7d"   # the baseline the model corrects

FEATURES = [
    "horizon", "issue_hour_ist", "hour", "dow", "month", "doy_sin", "doy_cos",
    "is_weekend", "is_holiday",
    "change_1h", "change_vs_yesterday", "std_24h",
    "rel_last", "rel_last_minus_1h", "rel_lag_24h", "rel_lag_48h", "rel_lag_168h",
    "rel_mean_24h", "rel_mean_168h",
]


def check_no_leakage(df: pd.DataFrame, n_checks: int = 3) -> None:
    """Scramble everything after an issue time; features at that issue time must not change."""
    rng = np.random.default_rng(SEED)
    base = build_dataset(df)
    valid = df.index[200:-50]
    for t in rng.choice(valid, size=n_checks, replace=False):
        changed = df.copy()
        after = changed.index > t
        changed.loc[after, "ci"] = rng.uniform(0, 2000, after.sum())
        rebuilt = build_dataset(changed)
        a = base[base["issue_time"] == t].sort_values("horizon")[FEATURES].reset_index(drop=True)
        b = rebuilt[rebuilt["issue_time"] == t].sort_values("horizon")[FEATURES].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b, check_dtype=False)
    print(f"  leakage check passed ({n_checks} random issue times)")


# --------------------------------------------------------------------------- #
# 5. Models
# --------------------------------------------------------------------------- #
BASELINES = {
    "persistence": "last",                 # tomorrow looks like right now
    "naive_24h": "lag_24h_target",         # same hour yesterday
    "naive_168h": "lag_168h_target",       # same hour last week
    "mean_7d_same_hour": "same_hour_mean_7d",
}


def train_lgbm(train: pd.DataFrame, val: pd.DataFrame):
    import lightgbm as lgb
    warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")  # newer LightGBM renamed it

    params = dict(
        objective="regression", learning_rate=0.03, num_leaves=63,
        min_child_samples=50, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1,
    )
    # step 1: pick the number of trees on the validation period
    probe = lgb.LGBMRegressor(n_estimators=3000, **params)
    train = train.dropna(subset=["target_rel"])
    val = val.dropna(subset=["target_rel"])
    probe.fit(
        train[FEATURES], train["target_rel"],
        eval_set=[(val[FEATURES], val["target_rel"])], eval_metric="l1",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    best = max(probe.best_iteration_ or 0, 50)
    # step 2: refit on train + validation with that many trees
    both = pd.concat([train, val])
    model = lgb.LGBMRegressor(n_estimators=best, **params)
    model.fit(both[FEATURES], both["target_rel"])
    return model, best


# --------------------------------------------------------------------------- #
# 6. Evaluation
# --------------------------------------------------------------------------- #
def accuracy_metrics(test: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    y = test["target"].to_numpy()
    for m in models:
        p = test[m].to_numpy()
        err = p - y
        rows.append({
            "model": m,
            "MAE": np.mean(np.abs(err)),
            "RMSE": np.sqrt(np.mean(err ** 2)),
            "MAPE_pct": 100 * np.mean(np.abs(err) / np.abs(y)),
        })
    return pd.DataFrame(rows)


def rank_accuracy(test: pd.DataFrame, models: list[str]) -> dict:
    """
    Mean Spearman correlation between forecast and actual across the 24 hours of each
    issue time. Persistence predicts a flat line, so its rank accuracy is undefined (NaN).
    """
    np.seterr(invalid="ignore", divide="ignore")
    full = test.groupby("issue_time").filter(lambda g: len(g) == HORIZON)
    ranks = full.groupby("issue_time")[["target"] + models].rank()
    ranks["issue_time"] = full["issue_time"].values
    out = {}
    for m in models:
        rho = ranks.groupby("issue_time")[["target", m]].apply(
            lambda g: g["target"].corr(g[m])
        )
        out[m] = rho.mean(skipna=True)
    return out


def scheduling_test(test: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """
    For each issue time and job length L: start the job in the L-hour window the
    forecast says is cleanest. Score that choice with ACTUAL carbon intensity against
    (a) running right away and (b) the truly cleanest window (oracle).
    """
    full = test.groupby("issue_time").filter(lambda g: len(g) == HORIZON)
    actual = full.pivot(index="issue_time", columns="horizon", values="target").to_numpy()
    rows = []
    for L in JOB_LENGTHS:
        kernel = np.ones(L)
        win_actual = np.apply_along_axis(lambda r: np.convolve(r, kernel, "valid"), 1, actual)
        run_now = win_actual[:, 0]
        best = win_actual.min(axis=1)
        oracle_saving = 100 * (run_now - best) / run_now
        for m in models:
            pred = full.pivot(index="issue_time", columns="horizon", values=m).to_numpy()
            win_pred = np.apply_along_axis(lambda r: np.convolve(r, kernel, "valid"), 1, pred)
            pick = win_pred.argmin(axis=1)
            chosen = win_actual[np.arange(len(pick)), pick]
            rows.append({
                "model": m,
                "job_hours": L,
                "saving_vs_run_now_pct": np.mean(100 * (run_now - chosen) / run_now),
                "oracle_saving_pct": np.mean(oracle_saving),
                "share_of_oracle_saving_pct": 100 * np.sum(run_now - chosen) / np.sum(run_now - best)
                if np.sum(run_now - best) > 0 else np.nan,
                "regret_vs_oracle_pct": np.mean(100 * (chosen - best) / best),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# 7. Outputs
# --------------------------------------------------------------------------- #
def iso(ts: pd.Series) -> pd.Series:
    return ts.dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%MZ")


def write_forecast_file(test: pd.DataFrame, model: str, out: Path) -> None:
    # the contract promises exactly 24 rows per issue time; drop the incomplete tail
    test = test.groupby("issue_time").filter(lambda g: len(g) == HORIZON)
    f = pd.DataFrame({
        "issue_time": iso(test["issue_time"]),
        "target_time": iso(test["target_time"]),
        "predicted_ci": test[model].round(2),
    }).sort_values(["issue_time", "target_time"])
    f.to_csv(out / f"forecasts_{model}.csv", index=False)


def make_plots(df: pd.DataFrame, test: pd.DataFrame, mae_h: pd.DataFrame,
               zone: str, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # each model keeps one colour in every chart
    colour = {"lightgbm": "#2a78d6", "naive_24h": "#eb6834", "mean_7d_same_hour": "#1baf7a",
              "naive_168h": "#eda100", "persistence": "#e87ba4"}
    ink, quiet, grid = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": quiet, "axes.labelcolor": ink,
        "xtick.color": quiet, "ytick.color": quiet, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": grid,
        "grid.linewidth": 0.6, "axes.titleweight": "bold", "figure.dpi": 150,
    })

    # 1. average CI by IST hour and month: where are the clean hours?
    local = df["ci"].dropna().tz_convert(IST)
    heat = local.groupby([local.index.month, local.index.hour]).mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    im = ax.imshow(heat.values, aspect="auto", cmap="Blues")
    ax.set_yticks(range(len(heat.index)))
    ax.set_yticklabels([pd.Timestamp(2000, m, 1).strftime("%b") for m in heat.index])
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlabel("Hour of day (IST)")
    ax.set_title(f"{zone}: average carbon intensity by month and hour", loc="left")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="gCO₂eq/kWh")
    fig.tight_layout()
    fig.savefig(out / "diurnal_profile.png")
    plt.close(fig)

    # 2. MAE by horizon
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for m in mae_h.columns:
        ax.plot(mae_h.index, mae_h[m], color=colour.get(m, quiet), lw=2, label=m)
    ax.set_xlabel("Hours ahead")
    ax.set_ylabel("MAE (gCO₂eq/kWh)")
    ax.set_title(f"{zone}: forecast error by horizon (test period)", loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "mae_by_horizon.png")
    plt.close(fig)

    # 3. one test week, 24 h-ahead forecasts against actual
    h24 = test[test["horizon"] == 24].set_index("target_time").sort_index()
    week = h24.iloc[: 24 * 7]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(week.index, week["target"], color=ink, lw=2, label="actual")
    ax.plot(week.index, week["naive_24h"], color=colour["naive_24h"], lw=1.5, label="naive_24h")
    ax.plot(week.index, week["lightgbm"], color=colour["lightgbm"], lw=2, label="lightgbm")
    ax.set_ylabel("gCO₂eq/kWh")
    ax.set_xlabel("Date (UTC)")
    ax.set_title(f"{zone}: first test week, forecasts made 24 h ahead", loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "test_week.png")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, type=Path, help="Electricity Maps file: .csv or .xlsx")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default results/<zone>)")
    ap.add_argument("--train-end", default="2024-07-01", help="first UTC date of validation")
    ap.add_argument("--test-start", default="2025-01-01", help="first UTC date of test")
    ap.add_argument("--max-gap", type=int, default=3, help="longest gap (hours) to interpolate")
    ap.add_argument("--skip-leakage-check", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    print("1. loading", args.csv)
    series, facts = load_csv(args.csv)
    zone = (facts.get("zones") or ["zone"])[0]
    out = args.out or Path("results") / zone
    out.mkdir(parents=True, exist_ok=True)

    df, gap_facts = clean_hourly(series, args.max_gap)
    facts.update(gap_facts)
    facts.update(describe_series(df))
    (out / "quality_report.json").write_text(json.dumps(facts, indent=2, default=str))
    df.rename_axis("time").reset_index().assign(time=lambda d: iso(d["time"])).to_csv(
        out / "clean_hourly.csv", index=False)

    print("2. quality report")
    for k, v in facts.items():
        print(f"     {k}: {v}")

    print("3. building dataset")
    data = build_dataset(df)
    print(f"     {len(data):,} rows ({data['issue_time'].nunique():,} issue times x {HORIZON} horizons)")

    if not args.skip_leakage_check:
        print("4. leakage check")
        check_no_leakage(df)

    val_start = pd.Timestamp(args.train_end, tz="UTC")
    test_start = pd.Timestamp(args.test_start, tz="UTC")
    if not (df.index.min() < val_start < test_start < df.index.max()):
        sys.exit(f"Split dates must fall inside {df.index.min()} .. {df.index.max()}")
    train = data[data["target_time"] < val_start]
    val = data[(data["issue_time"] >= val_start) & (data["target_time"] < test_start)]
    test = data[data["issue_time"] >= test_start].copy()
    print(f"     train {len(train):,} | validation {len(val):,} | test {len(test):,} rows")

    print("5. training LightGBM")
    model, n_trees = train_lgbm(train, val)
    print(f"     {n_trees} trees chosen on validation, refit on train + validation")
    model.booster_.save_model(str(out / "lgbm_model.txt"))
    pd.DataFrame({"feature": FEATURES, "importance_gain": model.booster_.feature_importance("gain")}) \
        .sort_values("importance_gain", ascending=False) \
        .to_csv(out / "feature_importance.csv", index=False)

    for name, col in BASELINES.items():
        test[name] = test[col]
    test["lightgbm"] = test[BASE] + model.predict(test[FEATURES])   # base + learned correction
    models = list(BASELINES) + ["lightgbm"]
    test = test.dropna(subset=models)   # same rows for every model

    print("6. evaluating on the test period")
    acc = accuracy_metrics(test, models)
    rho = rank_accuracy(test, models)
    acc["rank_accuracy_spearman"] = acc["model"].map(rho)
    sched = scheduling_test(test, models)
    four_h = sched[sched["job_hours"] == 4].set_index("model")
    acc["saving_4h_job_pct"] = acc["model"].map(four_h["saving_vs_run_now_pct"])
    acc["share_of_oracle_4h_pct"] = acc["model"].map(four_h["share_of_oracle_saving_pct"])
    acc = acc.round(3)
    acc.to_csv(out / "metrics_summary.csv", index=False)
    sched.round(3).to_csv(out / "scheduling_test.csv", index=False)

    mae_h = test.groupby("horizon").apply(
        lambda g: pd.Series({m: np.mean(np.abs(g[m] - g["target"])) for m in models})
    )
    mae_h.round(3).to_csv(out / "mae_by_horizon.csv")

    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(acc.to_string(index=False))
        print(f"\n     oracle saving for a 4 h job: {four_h['oracle_saving_pct'].iloc[0]:.2f}% "
              "(the most any forecast could achieve in this zone)")

    print("7. writing files to", out)
    for m in models:
        write_forecast_file(test, m, out)
    truth = df.loc[df.index >= test_start, "ci"].rename("actual_ci").rename_axis("time").reset_index()
    truth["time"] = iso(truth["time"])
    truth["mef"] = np.nan   # filled in by the MEF owner
    truth.to_csv(out / "grid_truth.csv", index=False)
    if not args.no_plots:
        make_plots(df, test, mae_h, zone, out)
    print("done")


if __name__ == "__main__":
    main()