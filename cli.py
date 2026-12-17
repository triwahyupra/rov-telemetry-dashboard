"""Command line: generate simulated missions and check mission logs.

    python cli.py generate deep-dive --out mission.csv
    python cli.py check mission.csv --report report.md --cleaned cleaned.csv
"""
import argparse
import sys
from pathlib import Path

from analysis import (Thresholds, events_table, find_warnings, mission_stats, overall_status,
                      prepare, report_markdown)
from cleaning import TelemetryError, read_and_clean
from simulator import SCENARIOS, inject_defects, simulate


def _generate(args) -> int:
    base = "survey" if args.scenario == "dirty" else args.scenario
    df = simulate(base, minutes=args.minutes, seed=args.seed)
    if args.scenario == "dirty":
        df, injected = inject_defects(df)
        print("Injected defects:", injected)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")
    return 0


def _check(args) -> int:
    try:
        df, report = read_and_clean(args.csv)
    except (TelemetryError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    th = Thresholds(args.max_depth, args.max_temp, args.voltage_warning, args.voltage_critical,
                    args.max_tilt, args.max_speed)
    data = prepare(df)
    stats, events = mission_stats(data), find_warnings(data, th)
    status = overall_status(events)

    print(f"Mission: {args.csv}")
    print(f"Status:  {status}")
    print(f"Duration {stats['duration_min']} min | max depth {stats['max_depth']} m | "
          f"voltage {stats['voltage_start']} -> {stats['voltage_end']} V | "
          f"temperature {stats['temp_min']} to {stats['temp_max']} °C")
    print("\nData quality:")
    for message in report.messages():
        print(f"  - {message}")
    print("\nWarnings:")
    print(events_table(events).to_string(index=False) if events else "  none")

    if args.cleaned:
        df.to_csv(args.cleaned, index=False)
        print(f"\nCleaned data written to {args.cleaned}")
    if args.report:
        Path(args.report).write_text(
            report_markdown(Path(args.csv).name, stats, events, report.messages(), th), encoding="utf-8")
        print(f"Report written to {args.report}")

    if args.fail_on == "critical" and status == "Critical":
        return 1
    if args.fail_on == "warning" and status != "Nominal":
        return 1
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="ROV telemetry tools.")
    sub = p.add_subparsers(dest="command", required=True)

    g = sub.add_parser("generate", help="write a simulated mission log")
    g.add_argument("scenario", choices=[*SCENARIOS, "dirty"])
    g.add_argument("--out", required=True)
    g.add_argument("--minutes", type=float, default=30.0)
    g.add_argument("--seed", type=int, default=7)
    g.set_defaults(func=_generate)

    c = sub.add_parser("check", help="clean a log and check it against thresholds")
    c.add_argument("csv")
    c.add_argument("--cleaned", help="write the cleaned data to this CSV file")
    c.add_argument("--report", help="write a Markdown report to this file")
    c.add_argument("--max-depth", type=float, default=15.0)
    c.add_argument("--max-temp", type=float, default=35.0)
    c.add_argument("--voltage-warning", type=float, default=22.5)
    c.add_argument("--voltage-critical", type=float, default=21.5)
    c.add_argument("--max-tilt", type=float, default=30.0)
    c.add_argument("--max-speed", type=float, default=10.0, help="vertical speed limit in m/min")
    c.add_argument("--fail-on", choices=["critical", "warning", "never"], default="critical",
                   help="exit code 1 at this severity (default: critical)")
    c.set_defaults(func=_check)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
