#!/usr/bin/env python3
"""Reproduce both Table III alpha ranges for every available PATROL circuit."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

from patrol import Circuit, run_experiment
from reproduce import PAPER_RESULTS


CIRCUITS = tuple(PAPER_RESULTS)
RANGES = (("low", 0.0, 0.1), ("mid", 0.1, 0.2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-seed", type=int, default=42)
    parser.add_argument("--search-seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/latest.csv"))
    parser.add_argument("--position-update", choices=("bernoulli", "flip"), default="bernoulli")
    parser.add_argument("--target-mode", choices=("zero-transition", "minority"), default="zero-transition")
    args = parser.parse_args()

    rows = []
    for name in CIRCUITS:
        path = Path(f"{name}.bench")
        if not path.exists():
            print(f"skip: {path} is missing")
            continue
        circuit = Circuit.from_bench(path)
        for range_name, low, high in RANGES:
            started = time.perf_counter()
            result = run_experiment(
                circuit,
                alpha_low=low,
                alpha_high=high,
                profile_seed=args.profile_seed,
                search_seed=args.search_seed,
                position_update=args.position_update,
                target_mode=args.target_mode,
            )
            elapsed = time.perf_counter() - started
            paper_rare, paper_coverage = PAPER_RESULTS[name][(low, high)]
            row = {
                "circuit": name,
                "range": range_name,
                "profile_seed": args.profile_seed,
                "search_seed": args.search_seed,
                "position_update": args.position_update,
                "target_mode": args.target_mode,
                "rare_nets": result.rare_net_count,
                "paper_rare_nets": paper_rare,
                "rare_net_delta": result.rare_net_count - paper_rare,
                "average_coverage_percent": round(result.average_coverage, 4),
                "paper_coverage_percent": paper_coverage,
                "coverage_delta_points": round(result.average_coverage - paper_coverage, 4),
                "elapsed_seconds": round(elapsed, 4),
            }
            rows.append(row)
            print(
                f"{name:6} {range_name}: rare {result.rare_net_count}/{paper_rare}, "
                f"coverage {result.average_coverage:.2f}/{paper_coverage:.2f}"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
