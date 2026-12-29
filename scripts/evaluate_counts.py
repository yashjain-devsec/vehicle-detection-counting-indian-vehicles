"""Compare the program's counts with your own hand count of the same video.

  python scripts/evaluate_counts.py runs/traffic.summary.json --truth Left.down=11 Right.up=8

Each --truth item is LINE.DIRECTION=NUMBER, using the names from your line setup.
"""

from __future__ import annotations

import argparse
import json


def parse_truth(items: list[str]) -> dict[tuple[str, str], int]:
    truth = {}
    for item in items:
        key, eq, number = item.rpartition("=")
        line, dot, direction = key.rpartition(".")
        if not (eq and dot and line and direction and number.isdigit()):
            raise ValueError(f"bad --truth {item!r}, expected LINE.DIRECTION=NUMBER")
        truth[line, direction] = int(number)
    return truth


def compare(totals: dict[str, dict[str, int]], truth: dict[tuple[str, str], int]) -> list[tuple[str, int, int]]:
    """-> [(label, hand count, program count)]"""
    rows = []
    for (line, direction), real in truth.items():
        if direction not in totals.get(line, {}):
            known = [f"{ln}.{d}" for ln, dirs in totals.items() for d in dirs]
            raise ValueError(f"{line}.{direction} is not in the summary, it has {known}")
        rows.append((f"{line}.{direction}", real, totals[line][direction]))
    return rows


def error_percent(rows: list[tuple[str, int, int]]) -> float | None:
    """Sum of the misses over the hand count, so +1 on one line cannot cancel -1 on another."""
    real = sum(r for _, r, _ in rows)
    return 100 * sum(abs(p - r) for _, r, p in rows) / real if real else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary", help="the .summary.json written by run.py")
    ap.add_argument("--truth", nargs="+", required=True, metavar="LINE.DIRECTION=NUMBER")
    args = ap.parse_args()
    with open(args.summary) as f:
        totals = json.load(f)["totals"]
    try:
        rows = compare(totals, parse_truth(args.truth))
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"{'line.direction':<24}{'hand':>6}{'program':>9}{'diff':>6}")
    for label, real, got in rows:
        print(f"{label:<24}{real:>6}{got:>9}{got - real:>+6}")
    err = error_percent(rows)
    print("\ncount error: " + ("n/a (hand count is 0)" if err is None else f"{err:.1f}%"))
