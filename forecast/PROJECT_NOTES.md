# Carbon-Intensity Forecasting Project: Notes

Study notes on what the code does, what it outputs, and how to explain it. All numbers come from the `results/` files.

---

## 1. What the project does

A day-ahead (24-hour) forecaster for grid carbon intensity (gCO₂/kWh) in five Indian zones. A carbon-aware scheduler uses the forecasts to move flexible jobs to cleaner hours.

```
Electricity Maps data → forecast_ci.py → forecasts_*.csv ─┐
                                                           ├→ carbon-scheduler → CO₂ savings
                        grid_truth.csv (actual values) ────┘
```

The forecasting part is `forecast_ci.py`. `combine_results.py`, `combine-f.py` and `combine-gt.py` merge the per-zone outputs. The scheduler is in `carbon-scheduler/`.

## 2. Data

| Item | Detail |
|---|---|
| Source | Electricity Maps hourly carbon intensity |
| Zones | IN-EA (East), IN-NE (North-East), IN-NO (North), IN-SO (South), IN-WE (West) |
| Period | 1 Jan 2021 to 30 Dec 2025 |
| Size | 43,800 hourly rows per zone, no missing hours |
| Type | Lifecycle emission factor, flow-traced |
| Estimated share | 60.6% of East's hours and 77.5% of the other zones' hours are modeled estimates |
| Train / validation / test | to 2024-06-30 / to 2024-12-31 / calendar year 2025 (8,736 hours per zone) |

**Caveat:** the signal is modeled, not metered. Results mean "according to the Electricity Maps signal".

## 3. How `forecast_ci.py` works (step by step)

1. **Load and clean:** parse UTC times, drop duplicates, fill only short gaps (up to 3 hours).
2. **Quality report:** `quality_report.json` records the estimated share, emission-factor type, gaps and daily swing.
3. **Build the dataset:** one row per (issue hour `t`, horizon `h`), for `h = 1…24`. Every feature uses only data up to `t`.
4. **Leakage check:** future values are scrambled, and the run stops if any feature changes.
5. **Train LightGBM:** the number of trees is chosen on the validation set (early stopping), then the model is refit on train plus validation.
6. **Evaluate on the test year:** accuracy metrics plus the scheduling test.
7. **Write outputs:** metrics, forecasts, plots.

### What "day ahead" means

It is the forecast **horizon**, not a periodicity. At every hour `t`, the model predicts `t+1 … t+24`. A new 24-hour forecast is issued every hour (a rolling forecast). A stricter operational version would issue one forecast at a fixed time, such as 18:00, for the next calendar day (horizons about 6 to 30 hours). That is a possible extension.

### Features (what the model sees)

| Group | Features |
|---|---|
| Recent history | value now, 1 hour ago, change over 1 hour, change vs. yesterday, 24-hour mean and standard deviation, weekly mean |
| Lags of the target hour | same hour 24h, 48h and 168h ago |
| Calendar (IST) | hour, day of week, month, day-of-year sine/cosine, weekend flag, Indian holiday flag |
| Forecast distance | horizon (1 to 24) |

All level features are expressed **relative to a baseline** (the 7-day same-hour mean).

### Models compared

| Name | Prediction for hour `t+h` |
|---|---|
| `persistence` | the value right now |
| `naive_24h` | same hour yesterday |
| `naive_168h` | same hour last week |
| `mean_7d_same_hour` | average of that hour over the last 7 days |
| `lightgbm` | `mean_7d_same_hour` plus a learned correction |

**Why predict a correction?** Indian grids get cleaner every year, so test values can fall below anything seen in training, and trees can't predict outside their training range. Predicting the difference from a baseline removes the level and leaves the pattern.

### LightGBM settings

Learning rate 0.03, 63 leaves, up to 3000 trees with early stopping (patience 100), 80% row and 80% column sampling, L2 regularization 1.0, seed 42.

## 4. LightGBM in plain language

- **One sentence:** it builds many small decision trees one after another, where each new tree fixes the mistakes of the earlier ones, and the final prediction is the sum of all of them.
- **A tree** is a set of yes/no questions ("is it between 10am and 3pm? is yesterday's value below average?") that ends in a predicted correction.
- **Gradient:** each tree is fitted to the current errors, which is a step downhill on the loss, as in gradient descent.
- **Light:** it is fast and memory-efficient because it bins feature values into histograms and grows trees leaf-wise.
- **Why not a neural network?** The inputs are tabular features. Tree models usually match or beat neural networks on tabular data, with less tuning, and they are easy to explain.
- **Overfitting controls:** chronological split, early stopping on validation, row and column subsampling, L2 regularization.
- **Top features (North):** `rel_lag_24h` by far, then `change_vs_yesterday`, `rel_lag_48h`, the season (`doy_cos`, `doy_sin`) and day of week.

## 5. Project outputs (`results/<zone>/` and `results/combined/`)

| File | What it is |
|---|---|
| `metrics_summary.csv` | MAE, RMSE, MAPE, rank accuracy (Spearman), 4h saving, share of oracle, per model |
| `scheduling_test.csv` | For 1, 4 and 8 hour jobs: saving vs. run-now, oracle saving, share of oracle, regret |
| `mae_by_horizon.csv` / `.png` | Error for each hour ahead (1 to 24) |
| `forecasts_<model>.csv` | `issue_time, target_time, predicted_ci`, 24 rows per issue time, UTC |
| `grid_truth.csv` | `time, actual_ci, mef` (the `mef` column is empty; a teammate owns it) |
| `feature_importance.csv` | LightGBM gain per feature |
| `lgbm_model.txt` | The trained model |
| `quality_report.json` / `clean_hourly.csv` | Data-quality facts and the cleaned series |
| `diurnal_profile.png`, `test_week.png` | Daily pattern; forecast vs. actual for the first test week |
| `combined/cross_region_summary.csv`, `region_table.md`, `oracle_ceiling.png` | Cross-zone table and figure from `combine_results.py` |
| `forecasts_lightgbm_all_zones.csv`, `grid_truth_all_zones.csv` | Combined files the scheduler reads |

## 6. Key concepts

- **Ground truth:** the actual carbon intensity published for each hour (`actual_ci`). It is data.
- **Oracle:** a hypothetical scheduler that knows the actual future. For a job of length `L`, it picks the window with the lowest total actual carbon intensity in the next 24 hours. It is the upper bound on savings, not data.
- **Saving vs. run-now:** `(CI of starting now − CI of chosen window) / CI of starting now`, averaged over all issue times. The chosen window is picked using the forecast, but scored using actual values.
- **Share of oracle:** the fraction of the oracle's saving the forecast captures.
- **Skill vs. naive-24h:** `1 − MAE_model / MAE_naive24h`. Positive means better than "same hour yesterday".
- **Regret:** how much worse the chosen window is than the best one.

## 7. Results

### Forecast accuracy (test year 2025, LightGBM)

| Zone | MAE | RMSE | MAPE % | Skill vs naive-24h |
|---|---|---|---|---|
| East | 6.01 | 9.64 | 0.82 | 0.11 |
| North-East | 16.38 | 27.24 | 4.10 | 0.14 |
| North | 13.44 | 20.90 | 2.68 | 0.11 |
| South | 16.24 | 21.90 | 3.43 | 0.06 |
| West | 12.81 | 16.72 | 2.00 | 0.09 |

For scale, persistence has MAE 99.3 in North and 77.6 in South. LightGBM had the lowest MAE of all models in every zone.

### Scheduling (4-hour job, LightGBM vs. oracle)

| Zone | Forecast saving | Oracle saving | Share of oracle |
|---|---|---|---|
| North | 23.8% | 24.0% | 99.4% |
| South | 20.3% | 20.5% | 99.3% |
| West | 14.0% | 14.1% | 99.3% |
| North-East | 6.1% | 7.8% | 81.2% |
| East | 2.4% | 2.6% | 92.6% |

### Findings to be honest about

- **Accuracy does not equal savings.** In North (4h job), LightGBM saves 23.81% and naive-24h saves 23.75%. The daily pattern is so regular that the simple baseline already picks nearly the right hours. LightGBM matters most where the grid is less predictable, such as North-East.
- **Savings depend on how much the grid swings.** East's carbon intensity moves only about 4.7% a day, so even a perfect forecast saves little.
- **The data is modeled, not metered** (see section 2).

## 8. Checking that forecasts feed the scheduler

The scheduler's `data/` folder only has `jobs.csv`, so pass the files explicitly:

```bash
cd carbon-scheduler
../venv/bin/python run.py sweep --align-jobs-year --figures \
  --truth ../grid_truth_all_zones.csv \
  --forecast ../forecasts_lightgbm_all_zones.csv
```

`--align-jobs-year` is needed because the jobs are from January 2026 and the grid data is from 2025.

A check on the North zone (24h window, unlimited GPUs) showed:
- The combined forecast file matches `results/IN-NO/forecasts_lightgbm.csv` exactly.
- At a sample hour, the scheduler's 24 forecast values equal the file's.
- The scheduler follows the forecast:

| Run | CO₂ saved vs. run_now |
|---|---|
| `forecast_greedy`, real forecast | 23.15% |
| `forecast_greedy`, scrambled forecast | −8.1% |
| `oracle` (actual values) | 23.27% |

The scheduler also asserts that every forecast was issued before the decision time, so it can't see the future.

## 9. Bugs fixed along the way

- **`KeyError: 'skill_vs_naive24h'`:** `combine_results.py` read columns that `forecast_ci.py` never wrote. It now computes skill from MAE. (The README describes a skill column and a Diebold-Mariano test, but the local `forecast_ci.py` (3 Nov) does not contain them. The README is ahead of the code.)
- **`tabulate` missing:** `to_markdown` needs it. It was installed and added to `requirements.txt`.

## 10. Known limitations

- Modeled (not metered) data from a single source.
- Scheduler results use one synthetic job trace.
- Average, not marginal, emissions. The `mef` column is empty.
- A single train/test split.
- Rolling hourly forecasts, not a fixed daily issue time.
- No significance test yet: the README mentions `dm_tests.csv`, but the local `forecast_ci.py` does not write it. It has to be added.
- No ablation, no ARIMA baseline, and the window-sensitivity sweep (k = 6, 12, 24, 48) has not been summarized.

## 11. Ideas to strengthen it (saved plan)

1. Statistical rigor: Diebold-Mariano test, bootstrap confidence intervals, rolling-origin cross-validation.
2. Impact in real units: avoided CO₂ = job energy × (CI_now − CI_chosen), with stated assumptions.
3. Realistic constraints: deadlines, maximum deferral, a fixed daily issue time.
4. Spatial shifting across the 5 zones.
5. Probabilistic (quantile) forecasts for risk-aware scheduling.
6. Break down errors by estimated vs. non-estimated hours, season and extreme days; add ablations.
7. Marginal vs. average emissions.

## 12. Questions she might ask

- **Why 24 hours?** A day is the natural planning window for scheduling jobs.
- **How does it learn the daily pattern?** It isn't built in. We give it clues (hour, value 24h ago, weekly average) and it learns how they relate to the correction.
- **Why only 6 to 14% better than naive-24h?** Carbon intensity already repeats closely day to day, so "same as yesterday" is a strong baseline.
- **Where can it fail?** Sudden events such as outages or weather, because it only sees past values and calendar features.
- **How do you know there is no leakage?** Chronological split, features built only from data up to the issue time, and an automated check that perturbs future values.
