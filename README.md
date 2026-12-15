# Forecast-Driven Carbon-Aware Workload Scheduling on the Indian Grid

Does a more accurate carbon-intensity forecast give better carbon-aware scheduling? This repository answers that for the five Indian grid zones. It contains a day-ahead **LightGBM carbon-intensity forecaster**, a **trace-driven GPU-job scheduler/simulator**, and the results behind our paper
*"Forecast-Driven Carbon-Aware Workload Scheduling on the Indian Grid"* (Sreeya Chand, Shreyas Biradar, Srujan M P, Vachana B R; M. S. Ramaiah Institute of Technology, Bengaluru).

<p align="center">
  <img src="docs/figures/pipeline.png" width="92%" alt="Pipeline: Electricity Maps data, forecaster, scheduler and simulator, emissions scored with actual carbon intensity">
</p>

## Headline results

| | |
|---|---|
| **Forecast accuracy** | LightGBM has the lowest error in all 5 zones: test-year MAE of **6.0 to 16.4 gCO₂eq/kWh**, **6% to 14% lower** than "same hour yesterday". |
| **Scheduling savings** | For 4-hour jobs the forecasts save up to **23.8%** of emissions (North) and capture **81% to 99%** of what a perfect-foresight oracle could save. |
| **Accuracy ≠ savings** | The lowest-error model is *not* the best scheduler. A plain 7-day same-hour mean saves at least as much as LightGBM in every zone (by at most 0.13 points), and LightGBM beats the naive baseline by at most 0.42 points. A scheduler needs the *order* of clean and dirty hours, not exact values. |
| **The zone matters most** | With perfect foresight the saving is **24.0% in North but only 2.6% in East**, roughly 9× apart, using the same model and pipeline. |
| **Deadline window** | Savings rise steeply up to a 24 h window and then flatten, while added delay keeps growing. |

> **Read this before quoting numbers.** The carbon-intensity signal is modeled, not metered: 60.6% of East's hours and 77.5% of the other zones' hours are estimates by Electricity Maps. The scheduling results use four small synthetic traces (40–50 jobs, arrivals in January) and no significance tests were run. See [Limitations](#limitations).

## Contents

- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Data](#data)
- [The forecaster](#the-forecaster)
- [Forecast accuracy results](#forecast-accuracy-results)
- [Accuracy versus decision quality](#accuracy-versus-decision-quality)
- [The scheduler and simulator](#the-scheduler-and-simulator)
- [Scheduling results](#scheduling-results)
- [GreenShift demo (extension)](#greenshift-demo-extension)
- [Limitations](#limitations)
- [Authors and citation](#authors-and-citation)

## Repository layout

```
forecast/                   the forecasting module (run its commands from inside this folder)
  forecast_ci.py            forecaster: clean data, build features, train, evaluate (one zone per run)
  combine_results.py        merge the per-zone metrics into one cross-region table and chart
  combine-f.py              merge / split per-zone forecast files
  combine-gt.py             merge / split per-zone actual-carbon-intensity files
  mendeley_to_hourly.py     convert Grid-India monthly SCADA exports to hourly (exploratory, not used by the forecaster)
  PROJECT_NOTES.md          study notes: what each step does and how to explain it
  data/                     Electricity Maps input files (git-ignored, you download these)
  results/                  per-zone outputs of forecast_ci.py (git-ignored, regenerate it)
carbon-scheduler/           scheduler, simulator, CLI, React dashboard and Streamlit dashboard (own README)
paper/                      LaTeX source and the scripts for the forecasting figures
docs/figures/               figures used in this README
demo_terminal.py            command-line demo of the natural-language front end (see GreenShift section)
requirements.txt            Python dependencies for the forecaster and the demo
```

## Quick start

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt       # run from the repository root
```

**1. Forecast one zone.** Run steps 1 and 2 from the `forecast/` folder. Download the hourly series for each zone from the [Electricity Maps data portal](https://www.electricitymaps.com/data-portal) (see [Data](#data)), then run once per zone:

```bash
cd forecast
python forecast_ci.py --csv data/carbon_intensity_IN-NO.xlsx     # .csv or .xlsx; results go to forecast/results/IN-NO/
```

**2. Combine the zones** into the cross-region table (`forecast/results/combined/`), still inside `forecast/`:

```bash
python combine_results.py --results-dir results --out results/combined
python combine-f.py  --results-dir results --model lightgbm --out forecasts_lightgbm_all_zones.csv
python combine-gt.py --results-dir results --out grid_truth_all_zones.csv
```

**3. Run the scheduling sweep** (4 policies × 4 deadline windows × 4 GPU capacities × 5 zones):

```bash
cp forecasts_lightgbm_all_zones.csv grid_truth_all_zones.csv ../carbon-scheduler/data/
cd ../carbon-scheduler
pip install -r requirements.txt
python run.py sweep --align-jobs-year          # full sweep, writes results/summary.csv and plots
python run.py scenario --zone IN-NO --align-jobs-year   # one scenario (forecast_greedy, k = 24 h, 64 GPUs)
pytest                                          # test suite
```

`--align-jobs-year` moves the job arrival dates (January 2026) to the forecast year (2025) in memory; the job file is not edited. For the React dashboard (`python api.py` plus `npm run dev` in `frontend/`) and the Streamlit dashboard (`streamlit run app.py`), see [carbon-scheduler/README.md](carbon-scheduler/README.md).

Useful flags for `forecast_ci.py`: `--train-end` (first validation date, default 2024-07-01), `--test-start` (default 2025-01-01), `--max-gap` (longest gap to interpolate, default 3 h), `--skip-leakage-check`, `--no-plots`.

## Data

| Item | Detail |
|---|---|
| Source | Electricity Maps hourly carbon intensity (lifecycle emission factors, flow-traced) |
| Zones | IN-EA (East), IN-NE (North-East), IN-NO (North), IN-SO (South), IN-WE (West) |
| Period | 1 Jan 2021 to 30 Dec 2025, 43,800 hourly values per zone, no missing hours |
| Split (by time) | train 2021-01-01 to 2024-06-30 (30,648 h), validation 2024-07-01 to 2024-12-31 (4,416 h), test 2025-01-01 to 2025-12-30 (8,736 h) |
| Estimated share | East 60.6%, all other zones 77.5% of hours are modeled estimates |

| Zone | Mean (gCO₂eq/kWh) | Typical daily swing | Swing (% of mean) |
|---|---:|---:|---:|
| East | 706.8 | 33 | 4.7 |
| North-East | 427.7 | 43 | 10.1 |
| North | 530.6 | 152 | 28.7 |
| South | 516.0 | 126 | 24.4 |
| West | 657.7 | 80 | 12.2 |

<p align="center">
  <img src="docs/figures/daily_profile.png" width="60%" alt="Average daily carbon-intensity profile per zone in 2025, relative to each zone's daily mean">
</p>

East is dirty and nearly flat through the day. North and South swing by more than 120 g/kWh, with a deep midday dip when solar is high.

**The data files are not in the repository.** The raw Electricity Maps files (`*.xlsx`) are git-ignored. Put them in `forecast/data/`. Check the Electricity Maps terms of use before publishing the data or the derived forecast files (`forecast/forecasts_lightgbm_all_zones.csv` is about 50 MB). We plan to release only the code and the synthetic workloads.

## The forecaster

At every hour `t` the model predicts carbon intensity for `t+1 … t+24` using only data up to `t`, and a new 24-hour forecast is issued every hour. One model is trained per zone.

**Base plus correction.** The base forecast is the mean of the same hour over the previous 7 days. LightGBM predicts only the *correction* to that base:

```
base(t+h)     = mean of c(t+h-24i) for i = 1..7
forecast(t+h) = base(t+h) + LightGBM(features at t, horizon h)
```

India's grid gets cleaner every year, so 2025 values fall below anything in the training data, and tree models cannot predict outside their training range. Predicting the difference from the base removes the level and leaves the daily pattern for the trees to learn.

**Features (19).** Recent history (value now, 1 h ago, 1 h change, change versus the same hour yesterday, 24 h mean and standard deviation, 168 h mean), target-hour lags (24, 48, 168 h before the target hour), calendar features in IST (hour, day of week, month, day-of-year sine and cosine, weekend, Indian holiday), and the horizon and issue hour. Level features are written relative to the base.

**Training.** Learning rate 0.03, 63 leaves, at least 50 samples per leaf, 80% row and column sampling, L2 regularization 1.0, seed 42. The number of trees is chosen by early stopping on the validation set (patience 100) and gave 93 to 160 trees, then the model is refit on train plus validation.

**Leakage check.** The code picks three random issue hours, replaces everything after each one with random numbers, rebuilds the features, and stops the run if any feature at that issue hour changed.

**Baselines.** `persistence` (value now), `naive_24h` (same hour yesterday), `naive_168h` (same hour last week), and `mean_7d_same_hour`.

**Outputs of `forecast_ci.py`** (in `forecast/results/<zone>/`):

| File | What it is |
|---|---|
| `metrics_summary.csv` | MAE, RMSE, MAPE, rank accuracy and 4 h-job saving per model |
| `scheduling_test.csv` | For 1, 4 and 8 h jobs: saving versus starting now, oracle saving, share of oracle captured |
| `mae_by_horizon.csv` | Error for each hour ahead (1 to 24) |
| `forecasts_<model>.csv` | `issue_time,target_time,predicted_ci`, 24 rows per issue time (UTC) |
| `grid_truth.csv` | `time,actual_ci,mef` (the `mef` column is empty: we did not compute marginal emissions) |
| `quality_report.json` | Estimated share, emission-factor type, gaps filled, daily swing |
| `feature_importance.csv`, `lgbm_model.txt` | The trained model |
| `*.png` | Diurnal profile, error by horizon, first test week |

## Forecast accuracy results

Test-year MAE in gCO₂eq/kWh (lower is better). Skill is `1 − MAE_model / MAE_naive-24h`.

| Zone | Persistence | Naive-168h | 7-day mean | Naive-24h | **LightGBM** | Skill | MAPE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| East | 15.36 | 11.32 | 7.94 | 6.79 | **6.01** | 0.11 | 0.82 |
| North-East | 30.22 | 31.26 | 21.83 | 18.97 | **16.38** | 0.14 | 4.10 |
| North | 99.32 | 24.91 | 18.06 | 15.13 | **13.44** | 0.11 | 2.68 |
| South | 77.57 | 37.65 | 25.09 | 17.28 | **16.24** | 0.06 | 3.43 |
| West | 64.62 | 25.62 | 18.51 | 14.01 | **12.81** | 0.09 | 2.00 |

<p align="center">
  <img src="docs/figures/mae_by_horizon.png" width="95%" alt="Test-year MAE by forecast horizon for naive-24h, the 7-day mean and LightGBM, one panel per zone">
</p>

LightGBM is far better at short horizons (3.3 versus 6.8 g/kWh at 1 hour ahead in the East) but the advantage shrinks as the horizon grows, because recent values tell us less. In the East it is no better than naive-24h at hour 24, and in South and West it is slightly worse over the last hours. The averages in the table hide this: **the far end of the 24-hour forecast is the weak part.**

## Accuracy versus decision quality

A direct window test links forecast quality to decisions without the simulator. At each issue hour the policy picks the start time in the next 24 hours whose window has the lowest total *predicted* carbon intensity, and the saving is measured against starting now using the *actual* intensity. The oracle does the same with actual values. Results for 4-hour jobs, 2025:

| Zone | ρ naive-24h | ρ 7d mean | ρ LightGBM | Saving naive-24h (%) | Saving 7d mean (%) | Saving LightGBM (%) | Oracle (%) | Share of oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| East | 0.815 | 0.848 | 0.846 | 2.33 | 2.41 | 2.41 | 2.60 | 93% |
| North-East | 0.681 | 0.745 | 0.728 | 5.72 | 6.27 | 6.14 | 7.77 | 81% |
| North | 0.949 | 0.957 | 0.954 | 23.75 | 23.84 | 23.81 | 24.00 | 99% |
| South | 0.922 | 0.925 | 0.926 | 20.29 | 20.36 | 20.34 | 20.52 | 99% |
| West | 0.892 | 0.893 | 0.894 | 13.94 | 14.01 | 14.00 | 14.10 | 99% |

ρ is the mean Spearman rank correlation between predicted and actual hours within one forecast. Rank correlation explains the savings better than MAE does: naive-24h has the lowest rank correlation and the lowest saving in every zone, while the 7-day mean (higher MAE than naive-24h) saves more than it in every zone.

<p align="center">
  <img src="docs/figures/oracle_ceiling.png" width="60%" alt="Oracle saving versus forecast saving for 4-hour jobs, per zone">
</p>

The **oracle saving is a ceiling set by the grid**, not by the forecaster. Always report it next to the share captured, otherwise results get over-claimed.

<p align="center">
  <img src="docs/figures/test_week_north.png" width="48%" alt="North zone, first test week: actual carbon intensity versus 24-hour-ahead forecasts">
  <img src="docs/figures/test_week_northeast.png" width="48%" alt="North-East zone, first test week">
</p>

*Left: North has a regular daily pattern, so both forecasts follow it and the cleanest hours are easy to find (99% of the oracle saving). Right: North-East is irregular and the forecasts miss more (81%).* We only have five zones and no significance test, so we treat this as a pattern and not as a proven rule.

## The scheduler and simulator

The scheduler (in [`carbon-scheduler/`](carbon-scheduler/)) is an event-driven, hourly, trace-driven simulator. It decides at job arrivals, job completions and hour boundaries, and running jobs can be preempted and resumed. Decisions use the **forecast**; emissions are always scored with the **actual** carbon intensity.

| Policy | Idea |
|---|---|
| `run_now` | Carbon-agnostic baseline: run jobs in queue order whenever GPUs are free |
| `threshold` | Wait if the predicted intensity is not below the median of the previous 30 days; run anyway when slack is zero |
| `forecast_greedy` | Sort the predicted intensities up to the deadline and run in the cleanest hours; urgent jobs first, GPUs allocated greedily |
| `oracle` | The same greedy policy fed the actual future intensity (a perfect-foresight benchmark, **not** a global optimum) |

A job's deadline is `arrival + k`, where `k` includes its runtime, so a 4 h job with `k = 6` has 2 h of slack. Energy per execution segment is `GPUs × 0.4 kW × 1.5 PUE × (hours + resume overhead)`, with 5 minutes of extra GPU energy whenever an interrupted job resumes. Savings are `(M_run-now − M_policy) / M_run-now × 100%`, and are reported only if both compared runs finish all jobs.

The experiment sweeps `k ∈ {6, 12, 24, 48}` h and capacity `∈ {32, 64, 128, unlimited}` GPUs, giving 1,280 runs over the five zones and four workloads (zones are evaluated independently, with no migration between them):

| Workload | Jobs | Arrivals | Durations (h) | GPUs per job | GPU-hours |
|---|---:|---|---|---|---:|
| A | 40 | every 3 h, 2–6 Jan | 4 | 8 | 960 |
| B (mixed) | 50 | 2–15 Jan, any hour | 1, 2, 4, 6 | 1, 2, 4, 8, 16 | 936 |
| C (work hours) | 50 | 2–15 Jan, 04–12 UTC | 2, 4, 6 | 4, 8, 16, 32 | 3,760 |
| D (mixed-50) | 50 | first 50 jobs of an earlier 100-job file | mixed | mixed | 1,182 |

## Scheduling results

Unless stated otherwise: Forecast-Greedy, 64 GPUs, "zone-mean" is the average over the five zones.

### Deadline window

<p align="center">
  <img src="docs/figures/scheduling_savings_vs_deadline.png" width="95%" alt="Carbon saved versus deadline window k, and added delay versus k, for the four workloads">
</p>

For workloads A, B and D, zone-mean savings go from 1.3–2.6% at `k = 6` to 11.9–14.4% at `k = 24`. Extending to `k = 48` adds nothing, while mean added delay keeps growing (from 11.6 h to 33.1 h in A). A 24 h window captures the carbon benefit at roughly one third of the `k = 48` delay.

### Zones

<p align="center">
  <img src="docs/figures/scheduling_savings_by_zone.png" width="95%" alt="Carbon saved by Forecast-Greedy in each zone at k = 24 and 64 GPUs for the four workloads">
</p>

The ranking is stable across workloads. At `k = 24`, North saves 23.15%, 23.46%, 10.38% and 20.93% in A, B, C and D, while East saves only 4.28%, 4.61%, 0.52% and 3.54%. Where the gap between clean and dirty hours is small, there is little to gain even with a perfect forecast.

### Policies and the oracle

<p align="center">
  <img src="docs/figures/scheduling_policy_comparison.png" width="95%" alt="Zone-mean carbon saved by Threshold, Forecast-Greedy and the oracle at k = 24 and k = 48">
</p>

Forecast-Greedy roughly **doubles the savings of Threshold** (at `k = 24`: 14.44% vs 6.15% in A, 13.29% vs 6.30% in B, 5.71% vs 2.56% in C, 11.86% vs 5.86% in D), because it ranks the coming hours instead of asking whether the next hour is cleaner than usual. The zone-mean gap to the oracle at `k = 24` is only 0.10 to 0.44 points.

<p align="center">
  <img src="docs/figures/scheduling_oracle_gap.png" width="75%" alt="Heatmap of the gap between Forecast-Greedy and the oracle by zone and deadline window">
</p>

The gap grows at `k = 48`, mainly in North-East. The forecast policy sometimes beats the oracle, which is expected because the oracle only looks 24 hours ahead and is greedy.

### GPU capacity

<p align="center">
  <img src="docs/figures/scheduling_gpu_capacity.png" width="95%" alt="Zone-mean savings versus GPU capacity, and deadline misses for workload C">
</p>

Capacity only matters when a workload is large relative to the cluster. Workload C peaks at 108 GPUs and is capacity-bound: savings fall from 7.31% (128 or unlimited GPUs) to 5.71% (64) and 1.71% (32), and it is the only workload with deadline misses. Resume overhead raises total energy by 0.09–2.29% over Run-Now.

## GreenShift demo (extension)

`demo_terminal.py` is a command-line demo that turns a plain-English request into a carbon-aware schedule using the real LightGBM forecasts, the real 2025 carbon-intensity data and the scheduler from this repo:

```bash
pip install -r requirements.txt   # includes rich
python demo_terminal.py
# greenshift › Retrain the recommendation model on 2 GPUs, takes 3 hours, results needed by 9 am tomorrow
```

**The language-understanding step in this demo is simulated with regex rules, not an LLM.** A separate course project (*GreenShift: Prompt-Engineered Natural-Language Job Intake*) evaluates four LLM prompt versions (zero-shot, role and rules, few-shot, chain-of-thought) for extracting job constraints, on a six-query pilot with Gemini 2.5 Flash. That evaluation harness is not part of this repository.

## Limitations

- **Signal.** One carbon-intensity source (Electricity Maps), average intensity only (no marginal emissions), and 60.6–77.5% of hours are modeled estimates. Results are about forecasting and scheduling against this published signal; emissions actually avoided may differ.
- **Workloads.** Four small synthetic traces of 40–50 jobs, arriving in January only, evaluated on about two weeks of January 2025 carbon data. No production cluster trace, no other seasons. All jobs are deferrable and interruptible.
- **Statistics.** Five zones, one split, no confidence intervals or significance tests. Differences below about 0.5 points should not be interpreted. Some explanations (capacity contention in workload C, the gap growth at long windows) are hypotheses we did not test.
- **Energy model.** Fixed 0.4 kW GPU power, PUE 1.5 and a 5-minute resume overhead; no idle power, networking or checkpoint cost; one pool of identical GPUs per zone.
- **Scheduler.** Greedy heuristics, not a global optimization. The oracle looks only 24 h ahead, shorter than the `k = 48` window.
- **Forecaster.** Past carbon intensity and calendar features only (no weather, demand or renewable output), point forecasts, no retraining during the test year, and a forecast issued every hour, which is slightly optimistic compared with one forecast per day.

## Authors and citation

Sreeya Chand, Shreyas Biradar, Srujan M P and Vachana B R, Dept. of Computer Science and Engineering, M. S. Ramaiah Institute of Technology, Bengaluru, India.

```
S. Chand, S. Biradar, S. M. P, and V. B. R, "Forecast-driven carbon-aware workload scheduling
on the Indian grid," unpublished course project report, M. S. Ramaiah Inst. Technol.,
Bengaluru, India, 2026.
```


