#!/usr/bin/env python3
"""Validate PATROL preprocessing and a unique random initial population.

This is a diagnostic experiment requested for manual inspection.  It does not
replace PATROL's paper parameters: PSO still uses 50 particles and GA still
starts from two copies of gbest in the literal reproduction.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random

from patrol.core import Circuit, fitness, profile_rare_nets


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("bench", type=Path)
    parser.add_argument("--range", choices=("low", "mid"), default="low")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--profile-seed", type=int, default=37)
    parser.add_argument("--population-seed", type=int, default=42)
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--examples", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("validation"))
    return parser.parse_args()


def unique_population(
    input_count: int, size: int, rng: random.Random
) -> list[tuple[int, ...]]:
    if size > 2**input_count:
        raise ValueError(
            f"{input_count} inputs permit only {2**input_count} unique vectors, "
            f"but {size} were requested"
        )
    result: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()
    while len(result) < size:
        vector = tuple(rng.randrange(2) for _ in range(input_count))
        if vector not in seen:
            seen.add(vector)
            result.append(vector)
    assert len(result) == len(set(result)) == size
    return result


def main() -> None:
    args = arguments()
    alpha_low, alpha_high = (
        (0.0, 0.1) if args.range == "low" else (0.1, 0.2)
    )
    circuit = Circuit.from_bench(args.bench)
    profile = profile_rare_nets(
        circuit,
        samples=args.samples,
        alpha_low=alpha_low,
        alpha_high=alpha_high,
        seed=args.profile_seed,
    )
    population = unique_population(
        len(circuit.inputs),
        args.population_size,
        random.Random(args.population_seed),
    )

    out = args.output_dir / f"{args.bench.stem}_{args.range}"
    out.mkdir(parents=True, exist_ok=True)

    with (out / "net_transitions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["net", "transition_count", "alpha", "rare", "rare_target"]
        )
        for net in circuit.order:
            transition_count = round(profile.transition_rates[net] * args.samples)
            writer.writerow(
                [
                    net,
                    transition_count,
                    f"{profile.transition_rates[net]:.6f}",
                    int(net in profile.rare_nets),
                    profile.rare_values.get(net, ""),
                ]
            )

    rows: list[dict[str, object]] = []
    for index, vector in enumerate(population, start=1):
        values = circuit.simulate(vector)
        activated = [
            net
            for net in profile.rare_nets
            if values[net] == profile.rare_values[net]
        ]
        rows.append(
            {
                "individual": index,
                "vector": "".join(map(str, vector)),
                "fitness": fitness(circuit, vector, profile),
                "coverage_percent": (
                    100 * len(activated) / len(profile.rare_nets)
                    if profile.rare_nets
                    else 0
                ),
                "activated_rare_nets": " ".join(activated),
            }
        )

    with (out / "initial_population_fitness.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    ranked = sorted(rows, key=lambda row: int(row["fitness"]), reverse=True)
    with (out / "manual_examples.txt").open("w") as stream:
        stream.write(
            f"Circuit: {args.bench.stem}\n"
            f"Range: [{alpha_low}, {alpha_high})\n"
            f"Profile samples/seed: {args.samples}/{args.profile_seed}\n"
            f"Unique population size/seed: {args.population_size}/"
            f"{args.population_seed}\n"
            f"Rare nets: {len(profile.rare_nets)}\n\n"
        )
        stream.write(
            "Manual rule: simulate the vector; for every rare net compare "
            "actual value with rare_target; each equality contributes +1.\n\n"
        )
        for row in ranked[: args.examples]:
            stream.write(
                f"Individual {row['individual']}\n"
                f"  vector: {row['vector']}\n"
                f"  activated rare nets: {row['activated_rare_nets']}\n"
                f"  fitness: {row['fitness']} / {len(profile.rare_nets)}\n"
                f"  coverage: {float(row['coverage_percent']):.2f}%\n\n"
            )

    fitnesses = [int(row["fitness"]) for row in rows]
    print(f"output_dir: {out}")
    print(f"inputs: {len(circuit.inputs)}")
    print(f"profile_samples: {args.samples}")
    print(f"rare_nets: {len(profile.rare_nets)}")
    print(f"population_size: {len(population)}")
    print(f"unique_vectors: {len(set(population))}")
    print(f"duplicate_vectors: {len(population) - len(set(population))}")
    print(f"initial_fitness_min: {min(fitnesses)}")
    print(f"initial_fitness_max: {max(fitnesses)}")
    print(f"initial_fitness_mean: {sum(fitnesses) / len(fitnesses):.4f}")


if __name__ == "__main__":
    main()
