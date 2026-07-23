#!/usr/bin/env python3
"""Run a deterministic PATROL reconstruction experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from patrol import Circuit, run_experiment


PAPER_RESULTS = {
    "c880": {(0.0, 0.1): (48, 34.98), (0.1, 0.2): (28, 85.57)},
    "c1908": {(0.0, 0.1): (104, 25.73), (0.1, 0.2): (9, 77.33)},
    "c1355": {(0.0, 0.1): (105, 3.39), (0.1, 0.2): (9, 42.44)},
    "c2670": {(0.0, 0.1): (78, 25.41), (0.1, 0.2): (121, 54.52)},
    "c3540": {(0.0, 0.1): (257, 59.87), (0.1, 0.2): (222, 27.81)},
    "c5315": {(0.0, 0.1): (46, 36.69), (0.1, 0.2): (155, 50.90)},
    "c6288": {(0.0, 0.1): (68, 45.13), (0.1, 0.2): (195, 61.82)},
    "c7552": {(0.0, 0.1): (155, 23.90), (0.1, 0.2): (143, 32.62)},
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("bench", type=Path)
    parser.add_argument("--range", choices=("low", "mid"), default="low")
    parser.add_argument("--profile-seed", type=int, default=42)
    parser.add_argument("--search-seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument(
        "--position-update",
        choices=("bernoulli", "flip"),
        default="bernoulli",
        help="bernoulli: paper reconstruction; flip: later SHIELD implementation",
    )
    parser.add_argument(
        "--target-mode",
        choices=("zero-transition", "minority"),
        default="zero-transition",
        help="zero-transition: SHIELD-referenced fitness; minority: sampled rare value",
    )
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = arguments()
    alpha = (0.0, 0.1) if args.range == "low" else (0.1, 0.2)
    circuit_name = args.bench.stem.lower()
    circuit = Circuit.from_bench(args.bench)
    started = time.perf_counter()
    result = run_experiment(
        circuit,
        alpha_low=alpha[0],
        alpha_high=alpha[1],
        profile_seed=args.profile_seed,
        search_seed=args.search_seed,
        samples=args.samples,
        position_update=args.position_update,
        target_mode=args.target_mode,
    )
    elapsed = time.perf_counter() - started
    paper = PAPER_RESULTS.get(circuit_name, {}).get(alpha)
    report = {
        "circuit": circuit_name,
        "alpha_range": alpha,
        "position_update": args.position_update,
        "target_mode": args.target_mode,
        "profile_seed": args.profile_seed,
        "search_seed": args.search_seed,
        "rare_nets": result.rare_net_count,
        "average_coverage_percent": round(result.average_coverage, 4),
        "best_vector_coverage_percent": round(result.best_vector_coverage, 4),
        "suite_coverage_percent": round(result.suite_coverage, 4),
        "elapsed_seconds": round(elapsed, 4),
        "paper_rare_nets": paper[0] if paper else None,
        "paper_patrol_coverage_percent": paper[1] if paper else None,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for key, value in report.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
