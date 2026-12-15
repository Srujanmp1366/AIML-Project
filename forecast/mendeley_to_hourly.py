#!/usr/bin/env python3
"""
Convert raw Grid-India / Mendeley SCADA export files (one per month, 10-second
resolution) into one clean hourly CSV: national demand, generation by fuel,
wind, solar, and residual load.

The raw files (e.g. `May_2023.xlsx`) have this shape on "Sheet1":
  row 0: SCADA tag codes, e.g. "SCADA/ANALOG/044MQ068/0"   <- not used
  row 1: friendly names, e.g. "TOTAL_THM_ONLY|P"           <- used as columns
  row 2+: data, column 0 = Time (naive, IST, 10-second steps)

Only these friendly names are kept (others, like SPARE/inertia columns, are
dropped):
  NLDC_DEMAND      national demand, MW
  TOTAL_THM_ONLY   coal + lignite thermal generation, MW
  TOTAL_NLDC_HYD   hydro generation, MW
  TOTAL_NLDC_GAS   gas generation, MW
  TOTAL_NLDC_NPC   nuclear generation, MW
  ALL_INDIA_WIND   wind generation, MW
  ALL_IND_SOLAR    solar generation, MW

Output: one row per UTC hour, mean of the 10-second samples in that hour,
plus `residual_load_mw = demand - max(wind,0) - max(solar,0)` (the demand
left over once must-run renewables are netted out -- this is what thermal,
hydro and gas have to cover, and is the feature `forecast_ci.py --grid-india`
expects). Negative wind/solar readings are sensor noise around zero and are
clipped to 0 before the subtraction; the raw (unclipped) columns are kept too.

This is a NATIONAL series -- Grid-India/Mendeley does not publish it broken
out by Electricity Maps zone (IN-EA, IN-NO, ...). Treat it as a national
context feature, not a zone-specific one; see the caveat in forecast_ci.py.

Usage:
    python mendeley_to_hourly.py May_2023.xlsx June_2023.xlsx ... --out grid_india_hourly.csv
    python mendeley_to_hourly.py data/raw/*.xlsx --out grid_india_hourly.csv
"""
import argparse
from pathlib import Path

import pandas as pd

COLUMN_MAP = {
    "NLDC_DEMAND": "demand_mw",
    "TOTAL_THM_ONLY": "thermal_mw",
    "TOTAL_NLDC_HYD": "hydro_mw",
    "TOTAL_NLDC_GAS": "gas_mw",
    "TOTAL_NLDC_NPC": "nuclear_mw",
    "ALL_INDIA_WIND": "wind_mw",
    "ALL_IND_SOLAR": "solar_mw",
}


def load_one(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, sheet_name="Sheet1", header=None)
    names = raw.iloc[1].astype(str).str.replace("|P", "", regex=False).str.strip()
    data = raw.iloc[2:].copy()
    data.columns = [str(c).strip() if str(c) != "Time" else "Time" for c in names]
    # the Time column has no "|P" name, it keeps the literal header "Time"
    data = data.rename(columns={data.columns[0]: "time"})

    keep = ["time"] + [c for c in COLUMN_MAP if c in data.columns]
    missing = [c for c in COLUMN_MAP if c not in data.columns]
    if missing:
        print(f"  {path.name}: missing columns {missing} (skipped)")
    data = data[keep].rename(columns=COLUMN_MAP)

    data["time"] = pd.to_datetime(data["time"], errors="coerce")
    data = data.dropna(subset=["time"])
    for c in data.columns:
        if c != "time":
            data[c] = pd.to_numeric(data[c], errors="coerce")
    return data


def to_hourly(raw: pd.DataFrame) -> pd.DataFrame:
    # Grid-India SCADA timestamps are IST (naive); convert to UTC to match
    # the Electricity Maps carbon-intensity files forecast_ci.py uses.
    local = raw.set_index("time").tz_localize("Asia/Kolkata", ambiguous="NaT", nonexistent="NaT")
    utc = local.tz_convert("UTC")

    hourly = utc.resample("h").mean()
    hourly["wind_mw"] = hourly["wind_mw"].clip(lower=0)
    hourly["solar_mw"] = hourly["solar_mw"].clip(lower=0)
    hourly["residual_load_mw"] = hourly["demand_mw"] - hourly["wind_mw"] - hourly["solar_mw"]
    return hourly


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path, help="one or more raw monthly .xlsx files")
    ap.add_argument("--out", type=Path, default=Path("grid_india_hourly.csv"))
    args = ap.parse_args()

    monthly = []
    for f in args.files:
        print(f"reading {f.name}")
        raw = load_one(f)
        print(f"  {len(raw):,} rows at ~10s resolution, "
              f"{raw['time'].min()} .. {raw['time'].max()} (IST, naive)")
        monthly.append(raw)

    full = pd.concat(monthly, ignore_index=True).drop_duplicates(subset="time").sort_values("time")
    hourly = to_hourly(full)

    before = len(hourly)
    gaps = hourly["demand_mw"].isna().sum()
    print(f"\n{before:,} hourly rows, {gaps} with no data in that hour "
          f"({100 * gaps / before:.2f}%)")

    out_df = hourly.reset_index().rename(columns={"time": "time"})
    out_df["time"] = out_df["time"].dt.strftime("%Y-%m-%dT%H:%MZ")
    out_df.round(2).to_csv(args.out, index=False)
    print(f"wrote {args.out}")
    print("\nsample:")
    print(out_df.head())


if __name__ == "__main__":
    main()