#!/usr/bin/env python3
"""GreenShift terminal demo: natural-language request -> carbon-aware schedule.

Standalone: touches no existing project file. It READS
  - forecast/forecasts_lightgbm_all_zones.csv   (real LightGBM day-ahead forecasts, 2025 test period)
  - forecast/grid_truth_all_zones.csv           (real measured carbon intensity)
  - carbon-scheduler/scheduler.py      (existing scheduling policy, imported)

NOTE: the language-understanding step is SIMULATED with regex rules (no LLM call).
The demo "submits" the job at a chosen moment inside the 2025 test period and replays it.
"""
import json, re, sys, time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "carbon-scheduler"))
from scheduler import Job, make_guarded_greedy  # existing project code

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn
from rich.syntax import Syntax
from rich.table import Table

console = Console()
STAGES = ["NATURAL LANGUAGE INPUT", "CONSTRAINT EXTRACTION", "CARBON FORECAST",
          "OPTIMAL SCHEDULING", "RESULT"]
DEFAULT_ZONE, DEFAULT_SUBMIT = "IN-SO", "2025-03-10T00:00Z"
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8,
       "twelve": 12, "half": 0.5}


def banner(active: int):
    parts = [f"[bold green]{s}[/]" if i == active else
             ("[green]" if i < active else "[dim]") + s + "[/]" for i, s in enumerate(STAGES)]
    console.print("\n " + " [dim]→[/] ".join(parts))


def work(label: str, secs: float = 1.0):
    with Progress(SpinnerColumn(style="green"), TextColumn("{task.description}"),
                  BarColumn(), transient=True, console=console) as p:
        t = p.add_task(label, total=20)
        for _ in range(20):
            time.sleep(secs / 20); p.advance(t)
    console.print(f"  [green]✔[/] {label}")


def _hours(txt: str):
    m = re.search(r"(\d+(?:\.\d+)?|" + "|".join(NUM) + r")\s*(?:-)?\s*(hours?|hrs?|h|minutes?|mins?)\b", txt)
    if not m:
        return None
    v = float(m.group(1)) if m.group(1)[0].isdigit() else NUM[m.group(1)]
    return v / 60 if m.group(2).startswith("min") else v


def extract_constraints(text: str) -> dict:
    """SIMULATED LLM extraction: regex rules standing in for a language model."""
    t = text.lower()
    dur = None
    m = re.search(r"(?:run|for|takes?|lasting|runs?)[^.]*?" r"((?:\d+(?:\.\d+)?|" + "|".join(NUM) + r")\s*(?:-)?\s*(?:hours?|hrs?|h|minutes?|mins?))", t)
    if m: dur = _hours(m.group(1))
    if dur is None: dur = _hours(t)
    delay = None
    m = re.search(r"(?:delay\w*|wait\w*|postpone\w*|defer\w*|within|up to|deadline)[^.]*?"
                  r"((?:\d+(?:\.\d+)?|" + "|".join(NUM) + r")\s*(?:-)?\s*(?:hours?|hrs?|h|minutes?|mins?))", t)
    if m: delay = _hours(m.group(1))
    if "tonight" in t or "overnight" in t: delay = delay if delay is not None else 12
    if "no delay" in t or "right now" in t or "immediately" in t: delay = 0
    zone = next((z for z in ["IN-SO", "IN-NO", "IN-EA", "IN-WE", "IN-NE"] if z.lower() in t), None)
    zone = zone or {"south": "IN-SO", "north": "IN-NO", "east": "IN-EA", "west": "IN-WE",
                    "northeast": "IN-NE"}.get(next((w for w in ["northeast", "south", "north", "east", "west"] if re.search(rf"\b{w}\b", t)), ""), DEFAULT_ZONE)
    if dur is None:
        raise ValueError("couldn't find a job duration (try: 'run my job for 2 hours')")
    if dur <= 0 or dur > 24: raise ValueError("duration must be between 0 and 24 hours")
    if delay is None: delay = 6.0
    if delay > 20: raise ValueError("this demo's forecast horizon supports delays up to 20 hours")
    return {"job_name": "data-processing" if "data" in t else "batch-job",
            "duration_hours": dur, "max_delay_hours": delay, "deferrable": delay > 0,
            "objective": "minimize_carbon_intensity", "zone": zone}


def load():
    f = pd.read_csv(ROOT / "forecast" / "forecasts_lightgbm_all_zones.csv", parse_dates=["issue_time", "target_time"])
    t = pd.read_csv(ROOT / "forecast" / "grid_truth_all_zones.csv", parse_dates=["time"])
    return f, t


def schedule(p: dict, fc: pd.DataFrame, truth: pd.DataFrame, submit: pd.Timestamp):
    """Step hour by hour; at each hour ask the EXISTING policy whether to start now."""
    dur, zone = p["duration_hours"], p["zone"]
    deadline = submit + pd.Timedelta(hours=dur + p["max_delay_hours"])
    decide = make_guarded_greedy()
    fz = fc[fc.zone == zone]
    start = None
    for i in range(int(p["max_delay_hours"]) + 1):
        now = submit + pd.Timedelta(hours=i)
        row = fz[fz.issue_time == now].sort_values("target_time")
        if len(row) < 24: raise ValueError(f"no forecast available at {now}")
        job = Job("job", 1, dur, deadline, p["deferrable"], has_started=False)
        if "job" in decide(now, [job], row.predicted_ci.to_numpy(), None):
            start = now; break
    start = start or submit + pd.Timedelta(hours=p["max_delay_hours"])
    tz = truth[truth.zone == zone].set_index("time").actual_ci

    def avg(s):
        idx = pd.date_range(s + pd.Timedelta(hours=1), periods=max(1, round(dur)), freq="h")
        return float(tz.reindex(idx).mean())
    first = fz[fz.issue_time == submit].sort_values("target_time").predicted_ci
    return start, deadline, avg(submit), avg(start), first.to_numpy()


def main():
    console.print(Panel.fit("[bold green]GreenShift[/] – Natural Language Carbon-Aware Job Scheduler\n"
                            "[dim]Type a request in plain English. 'quit' to exit.[/]", border_style="green"))
    console.print("[dim]Example: Run my data processing job for 2 hours. It can be delayed by up to 4 hours. "
                  "Schedule it when carbon intensity is lowest.[/]")
    fc, truth = load()
    while True:
        try:
            text = console.input("\n[bold green]greenshift ›[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("q", "quit", "exit"): break
        if not text: continue
        banner(0); console.print(Panel(text, title="request", border_style="cyan"))
        banner(1); work("Parsing job duration, deadline, constraints (simulated LLM)", 1.2)
        try:
            params = extract_constraints(text)
        except ValueError as e:
            console.print(f"[red]✖ {e}[/]"); continue
        console.print(Syntax(json.dumps(params, indent=2), "json", theme="ansi_dark"))
        submit = pd.Timestamp(DEFAULT_SUBMIT)
        banner(2); work(f"Loading LightGBM day-ahead forecast for {params['zone']}", 1.2)
        try:
            start, deadline, ci_now, ci_opt, f24 = schedule(params, fc, truth, submit)
        except ValueError as e:
            console.print(f"[red]✖ {e}[/]"); continue
        console.print(f"  [dim]Submission time (replayed from 2025 test data): {submit:%Y-%m-%d %H:%M} UTC[/]")
        console.print("  Next 24 h forecast (gCO2/kWh): " + " ".join(f"{v:.0f}" for v in f24[:12]) + " …")
        banner(3); work("Running GreenShift scheduler policy (guarded greedy)", 1.5)
        banner(4)
        saved = (1 - ci_opt / ci_now) * 100 if ci_now else 0
        tbl = Table(show_header=False, border_style="green")
        tbl.add_row("Recommended start", f"[bold]{start:%Y-%m-%d %H:%M} UTC[/]  "
                    f"(+{(start - submit).total_seconds() / 3600:.0f} h)")
        tbl.add_row("Latest allowed finish", f"{deadline:%Y-%m-%d %H:%M} UTC")
        tbl.add_row("Run-now avg CI (measured)", f"{ci_now:.0f} gCO2/kWh")
        tbl.add_row("Scheduled avg CI (measured)", f"[bold green]{ci_opt:.0f} gCO2/kWh[/]")
        tbl.add_row("Carbon change vs run-now", f"[bold green]{-saved:+.1f}%[/]")
        console.print(tbl)
        why = ("Job is not deferrable, so it starts immediately." if not params["deferrable"] else
               f"The forecast shows the cleanest {params['duration_hours']:g} h window within your "
               f"{params['max_delay_hours']:g} h delay allowance starts at {start:%H:%M} UTC; "
               "the scheduler waits only if that window beats running now.")
        console.print(Panel(why, title="why this time", border_style="green"))
        console.print("[dim]Forecast: real LightGBM output; CI values: real 2025 grid data replayed. "
                      "Language parsing is real-time[/]")


if __name__ == "__main__":
    main()
