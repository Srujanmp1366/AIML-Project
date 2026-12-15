#!/usr/bin/env python3
"""
Combine each zone's forecasts_<model>.csv (issue_time, target_time,
predicted_ci) into one file to send, or split a combined file back into one
forecasts_<model>.csv per zone.

Same situation as grid_truth.csv: their simulator reads ONE forecast file
per run with no zone column, so a combined file is for sending/reviewing
only -- split it back by zone before anyone runs the simulator against it.

Combine (picks one model per zone, lightgbm by default):
    python combine_forecasts.py --results-dir results --model lightgbm \
        --out forecasts_lightgbm_all_zones.csv

    python combine_forecasts.py results/IN-EA/forecasts_lightgbm.csv \
        results/IN-NO/forecasts_lightgbm.csv --out forecasts_lightgbm_all_zones.csv

Split back:
    python combine_forecasts.py --split forecasts_lightgbm_all_zones.csv --out-dir split
"""
import argparse
from pathlib import Path

import pandas as pd


def combine(files: list[Path], out: Path) -> None:
    frames = []
    for f in files:
        zone = f.parent.name
        df = pd.read_csv(f)
        missing = {"issue_time", "target_time", "predicted_ci"} - set(df.columns)
        if missing:
            raise SystemExit(f"{f} is missing columns {missing}")
        df.insert(0, "zone", zone)
        frames.append(df)
        print(f"  {zone}: {len(df):,} rows from {f}")
    combined = pd.concat(frames, ignore_index=True).sort_values(["zone", "issue_time", "target_time"])
    combined.to_csv(out, index=False)
    print(f"\nwrote {out}  ({len(combined):,} rows, {combined['zone'].nunique()} zones)")
    print("Remember: the simulator wants one forecasts_<model>.csv per zone (no zone column) -- "
          "split this back out before running it, e.g.:")
    print(f"  python {Path(__file__).name} --split {out} --out-dir split")


def split(combined_path: Path, out_dir: Path, model: str) -> None:
    df = pd.read_csv(combined_path)
    if "zone" not in df.columns:
        raise SystemExit(f"{combined_path} has no 'zone' column -- is this a combined file?")
    out_dir.mkdir(parents=True, exist_ok=True)
    for zone, g in df.groupby("zone"):
        zdir = out_dir / zone
        zdir.mkdir(exist_ok=True)
        path = zdir / f"forecasts_{model}.csv"
        g.drop(columns=["zone"]).to_csv(path, index=False)
        print(f"  wrote {path}  ({len(g):,} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="forecasts_<model>.csv files to combine")
    ap.add_argument("--results-dir", type=Path, default=None,
                     help="instead of listing files, auto-discover results/<zone>/forecasts_<model>.csv")
    ap.add_argument("--model", default="lightgbm",
                     help="which model's forecast file to use with --results-dir, "
                          "and the name to restore on --split (default: lightgbm)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--split", type=Path, default=None, help="a combined file to split back by zone")
    ap.add_argument("--out-dir", type=Path, default=Path("split"), help="output folder for --split")
    args = ap.parse_args()

    if args.split:
        split(args.split, args.out_dir, args.model)
        return

    if args.results_dir:
        files = sorted(args.results_dir.glob(f"*/forecasts_{args.model}.csv"))
    else:
        files = args.files
    if not files:
        raise SystemExit(f"No forecasts_{args.model}.csv files found. "
                          f"Pass files directly, or check --model / --results-dir.")
    out = args.out or Path(f"forecasts_{args.model}_all_zones.csv")
    combine(files, out)


if __name__ == "__main__":
    main()