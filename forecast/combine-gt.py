#!/usr/bin/env python3
"""
Combine each zone's grid_truth.csv (time, actual_ci, mef) into one file to
send, or split a combined file back into one grid_truth.csv per zone.

Their simulator reads ONE grid_truth.csv per run and does not expect a zone
column (see their README's Inputs section), so a combined file is for
sending/reviewing only -- split it back into per-zone files before anyone
runs the simulator against it.

Combine:
    python combine_grid_truth.py --results-dir results --out grid_truth_all_zones.csv

    (reads results/<zone>/grid_truth.csv for every zone folder under
    --results-dir; zone name = folder name)

    python combine_grid_truth.py results/IN-EA/grid_truth.csv results/IN-NO/grid_truth.csv \
        --out grid_truth_all_zones.csv

    (or list files directly; zone name = each file's parent folder name)

Split back:
    python combine_grid_truth.py --split grid_truth_all_zones.csv --out-dir split
"""
import argparse
from pathlib import Path

import pandas as pd


def combine(files: list[Path], out: Path) -> None:
    frames = []
    for f in files:
        zone = f.parent.name
        df = pd.read_csv(f)
        missing = {"time", "actual_ci", "mef"} - set(df.columns)
        if missing:
            raise SystemExit(f"{f} is missing columns {missing}")
        df.insert(0, "zone", zone)
        frames.append(df)
        print(f"  {zone}: {len(df):,} rows from {f}")
    combined = pd.concat(frames, ignore_index=True).sort_values(["zone", "time"])
    combined.to_csv(out, index=False)
    print(f"\nwrote {out}  ({len(combined):,} rows, {combined['zone'].nunique()} zones)")
    print("Remember: the simulator wants one grid_truth.csv per zone (no zone column) -- "
          "split this back out before running it, e.g.:")
    print(f"  python {Path(__file__).name} --split {out} --out-dir split")


def split(combined_path: Path, out_dir: Path) -> None:
    df = pd.read_csv(combined_path)
    if "zone" not in df.columns:
        raise SystemExit(f"{combined_path} has no 'zone' column -- is this a combined file?")
    out_dir.mkdir(parents=True, exist_ok=True)
    for zone, g in df.groupby("zone"):
        zdir = out_dir / zone
        zdir.mkdir(exist_ok=True)
        g.drop(columns=["zone"]).to_csv(zdir / "grid_truth.csv", index=False)
        print(f"  wrote {zdir / 'grid_truth.csv'}  ({len(g):,} rows)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="grid_truth.csv files to combine")
    ap.add_argument("--results-dir", type=Path, default=None,
                     help="instead of listing files, auto-discover results/<zone>/grid_truth.csv")
    ap.add_argument("--out", type=Path, default=Path("grid_truth_all_zones.csv"))
    ap.add_argument("--split", type=Path, default=None, help="a combined file to split back by zone")
    ap.add_argument("--out-dir", type=Path, default=Path("split"), help="output folder for --split")
    args = ap.parse_args()

    if args.split:
        split(args.split, args.out_dir)
        return

    if args.results_dir:
        files = sorted(args.results_dir.glob("*/grid_truth.csv"))
    else:
        files = args.files
    if not files:
        raise SystemExit("No grid_truth.csv files found. Pass files directly or --results-dir.")
    combine(files, args.out)


if __name__ == "__main__":
    main()