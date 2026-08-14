#!/usr/bin/env python3
"""Teacher-requested tournament + uniform-crossover validation experiment.

This is intentionally separate from the literal PATROL reproduction in
``patrol/core.py``.  It performs 10 independent runs by default.  Each run:

1. creates 100 unique random packed-bit individuals,
2. evaluates their initial fitness values,
3. repeats 1000 tournament/crossover/replacement iterations,
4. records replacements, best-fitness changes, and final best fitness.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import random
import time
from typing import Iterable, Sequence

from patrol.core import Circuit, Profile, fitness, profile_rare_nets


Packed = tuple[int, ...]
WORD_BITS = 32
WORD_MASK = (1 << WORD_BITS) - 1


def word_count(bit_count: int) -> int:
    """Eq. 3a adapted to input vectors: ceil(bit_count / 32)."""
    return (bit_count + WORD_BITS - 1) // WORD_BITS


def word_id(bit_index: int) -> int:
    """Eq. 3b: the 32-bit integer containing bit_index."""
    return bit_index >> 5


def bit_id(bit_index: int) -> int:
    """Eq. 3c: the location inside its 32-bit integer."""
    return bit_index & 31


def valid_word_mask(word_index: int, bit_count: int) -> int:
    remaining = bit_count - word_index * WORD_BITS
    return WORD_MASK if remaining >= WORD_BITS else (1 << max(remaining, 0)) - 1


def pack_bits(bits: Sequence[int]) -> Packed:
    words = [0] * word_count(len(bits))
    for index, bit in enumerate(bits):
        if bit not in (0, 1):
            raise ValueError("Bits must be 0 or 1")
        if bit:
            words[word_id(index)] |= 1 << bit_id(index)
    return tuple(words)


def unpack_bits(words: Sequence[int], bit_count: int) -> tuple[int, ...]:
    if len(words) != word_count(bit_count):
        raise ValueError("Packed word count does not match bit_count")
    return tuple((words[word_id(i)] >> bit_id(i)) & 1 for i in range(bit_count))


def packed_string(words: Sequence[int], bit_count: int) -> str:
    return "".join(map(str, unpack_bits(words, bit_count)))


def random_packed(bit_count: int, rng: random.Random) -> Packed:
    return tuple(
        rng.getrandbits(WORD_BITS) & valid_word_mask(i, bit_count)
        for i in range(word_count(bit_count))
    )


def unique_population(
    bit_count: int, size: int, rng: random.Random
) -> tuple[list[Packed], int]:
    if size > 2**bit_count:
        raise ValueError(f"Cannot create {size} unique {bit_count}-bit individuals")
    population: list[Packed] = []
    seen: set[Packed] = set()
    duplicate_rejections = 0
    while len(population) < size:
        individual = random_packed(bit_count, rng)
        if individual in seen:
            duplicate_rejections += 1
            continue
        seen.add(individual)
        population.append(individual)
    return population, duplicate_rejections


def uniform_crossover(
    parent1: Packed, parent2: Packed, bit_count: int, rng: random.Random
) -> tuple[Packed, Packed]:
    """Return (child, random mask); mask bit 1 selects parent1.

    ``getrandbits`` supplies one independent fair random bit per position and
    is the bitwise equivalent of calling ``random() < 0.5`` for every bit.
    """
    if len(parent1) != len(parent2) or len(parent1) != word_count(bit_count):
        raise ValueError("Parents have incompatible packed sizes")
    child: list[int] = []
    masks: list[int] = []
    for index, (left, right) in enumerate(zip(parent1, parent2)):
        valid = valid_word_mask(index, bit_count)
        mask = rng.getrandbits(WORD_BITS) & valid
        child_word = ((left & mask) | (right & (~mask & valid))) & valid
        masks.append(mask)
        child.append(child_word)
    return tuple(child), tuple(masks)


def activated_nets(
    circuit: Circuit, profile: Profile, individual: Packed
) -> tuple[str, ...]:
    values = circuit.simulate(unpack_bits(individual, len(circuit.inputs)))
    return tuple(
        net
        for net in profile.rare_nets
        if values[net] == profile.rare_values[net]
    )


@dataclass(frozen=True)
class RunSummary:
    run: int
    seed: int
    initial_best_fitness: int
    initial_best_vector: str
    initial_distinct_activated: int
    rare_net_count: int
    initial_suite_coverage_percent: float
    initial_duplicate_rejections: int
    replacements: int
    best_fitness_changes: int
    duplicate_children_rejected: int
    final_best_fitness: int
    final_best_vector: str
    final_distinct_activated: int
    final_suite_coverage_percent: float
    elapsed_seconds: float


def write_population(
    path: Path,
    population: Sequence[Packed],
    scores: Sequence[int],
    circuit: Circuit,
    profile: Profile,
) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["individual", "packed_words_hex", "vector", "fitness", "activated_rare_nets"]
        )
        for index, (individual, score) in enumerate(zip(population, scores), 1):
            active = activated_nets(circuit, profile, individual)
            writer.writerow(
                [
                    index,
                    " ".join(f"0x{word:08x}" for word in individual),
                    packed_string(individual, len(circuit.inputs)),
                    score,
                    " ".join(active),
                ]
            )


def suite_activated(
    circuit: Circuit, profile: Profile, population: Iterable[Packed]
) -> set[str]:
    return {
        net
        for individual in population
        for net in activated_nets(circuit, profile, individual)
    }


def run_once(
    *,
    run_number: int,
    seed: int,
    circuit: Circuit,
    profile: Profile,
    population_size: int,
    iterations: int,
    tournament_size: int,
    output_dir: Path,
) -> RunSummary:
    started = time.perf_counter()
    rng = random.Random(seed)
    bit_count = len(circuit.inputs)
    population, duplicate_rejections = unique_population(bit_count, population_size, rng)
    population_set = set(population)

    fitness_cache: dict[Packed, int] = {}

    def score(individual: Packed) -> int:
        if individual not in fitness_cache:
            fitness_cache[individual] = fitness(
                circuit, unpack_bits(individual, bit_count), profile
            )
        return fitness_cache[individual]

    scores = [score(individual) for individual in population]
    initial_best_index = max(range(population_size), key=scores.__getitem__)
    initial_best_fitness = scores[initial_best_index]
    initial_best_individual = population[initial_best_index]
    best_fitness = initial_best_fitness
    best_individual = initial_best_individual
    initial_active = suite_activated(circuit, profile, population)

    run_prefix = output_dir / f"run_{run_number:02d}"
    write_population(
        run_prefix.with_name(run_prefix.name + "_initial_population.csv"),
        population,
        scores,
        circuit,
        profile,
    )

    replacements = 0
    best_changes = 0
    duplicate_children = 0
    with run_prefix.with_name(run_prefix.name + "_iterations.csv").open(
        "w", newline=""
    ) as stream:
        fieldnames = [
            "iteration",
            "tournament_indices",
            "tournament_candidate_details",
            "parent1_index",
            "parent1_vector",
            "parent1_fitness",
            "parent1_activated_rare_nets",
            "parent2_index",
            "parent2_vector",
            "parent2_fitness",
            "parent2_activated_rare_nets",
            "bad_parent_index",
            "bad_parent_fitness",
            "crossover_bit_range",
            "crossover_mask",
            "first_5_bit_trace",
            "child_vector",
            "child_packed_hex",
            "child_fitness",
            "child_activated_rare_nets",
            "child_duplicate",
            "replaced",
            "best_changed",
            "best_fitness_after",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()

        for iteration in range(1, iterations + 1):
            tournament = rng.sample(range(population_size), tournament_size)
            tournament_candidate_details = " || ".join(
                f"idx={index + 1};fitness={scores[index]};"
                f"vector={packed_string(population[index], bit_count)};"
                f"rare={' '.join(activated_nets(circuit, profile, population[index])) or '-'}"
                for index in tournament
            )
            ranked = sorted(tournament, key=lambda index: scores[index], reverse=True)
            parent1_index, parent2_index = ranked[:2]
            parent1_fitness = scores[parent1_index]
            parent2_fitness = scores[parent2_index]

            parent1 = population[parent1_index]
            parent2 = population[parent2_index]
            child, mask = uniform_crossover(
                parent1, parent2, bit_count, rng
            )
            child_fitness = score(child)
            parent1_bits = unpack_bits(parent1, bit_count)
            parent2_bits = unpack_bits(parent2, bit_count)
            mask_bits = unpack_bits(mask, bit_count)
            child_bits = unpack_bits(child, bit_count)
            first_5_bit_trace = " | ".join(
                f"bit{i}:mask={mask_bits[i]}->{('P1' if mask_bits[i] else 'P2')}"
                f"({child_bits[i]})"
                for i in range(min(5, bit_count))
            )

            # Teacher pseudocode: on a tie, parent2 is the bad parent.
            bad_parent_index = (
                parent1_index if parent1_fitness < parent2_fitness else parent2_index
            )
            bad_parent_fitness = scores[bad_parent_index]
            child_duplicate = child in population_set and child != population[bad_parent_index]
            replaced = False
            best_changed = False

            if child_duplicate:
                duplicate_children += 1
            elif child_fitness >= bad_parent_fitness and child != population[bad_parent_index]:
                population_set.remove(population[bad_parent_index])
                population[bad_parent_index] = child
                population_set.add(child)
                scores[bad_parent_index] = child_fitness
                replacements += 1
                replaced = True
                if child_fitness > best_fitness:
                    best_fitness = child_fitness
                    best_individual = child
                    best_changes += 1
                    best_changed = True

            writer.writerow(
                {
                    "iteration": iteration,
                    "tournament_indices": " ".join(str(i + 1) for i in tournament),
                    "tournament_candidate_details": tournament_candidate_details,
                    "parent1_index": parent1_index + 1,
                    "parent1_vector": packed_string(parent1, bit_count),
                    "parent1_fitness": parent1_fitness,
                    "parent1_activated_rare_nets": " ".join(
                        activated_nets(circuit, profile, parent1)
                    ),
                    "parent2_index": parent2_index + 1,
                    "parent2_vector": packed_string(parent2, bit_count),
                    "parent2_fitness": parent2_fitness,
                    "parent2_activated_rare_nets": " ".join(
                        activated_nets(circuit, profile, parent2)
                    ),
                    "bad_parent_index": bad_parent_index + 1,
                    "bad_parent_fitness": bad_parent_fitness,
                    "crossover_bit_range": f"0-{bit_count - 1}",
                    "crossover_mask": packed_string(mask, bit_count),
                    "first_5_bit_trace": first_5_bit_trace,
                    "child_vector": packed_string(child, bit_count),
                    "child_packed_hex": " ".join(f"0x{word:08x}" for word in child),
                    "child_fitness": child_fitness,
                    "child_activated_rare_nets": " ".join(
                        activated_nets(circuit, profile, child)
                    ),
                    "child_duplicate": int(child_duplicate),
                    "replaced": int(replaced),
                    "best_changed": int(best_changed),
                    "best_fitness_after": best_fitness,
                }
            )

    write_population(
        run_prefix.with_name(run_prefix.name + "_final_population.csv"),
        population,
        scores,
        circuit,
        profile,
    )
    final_active = suite_activated(circuit, profile, population)
    denominator = len(profile.rare_nets)
    return RunSummary(
        run=run_number,
        seed=seed,
        initial_best_fitness=initial_best_fitness,
        initial_best_vector=packed_string(initial_best_individual, bit_count),
        initial_distinct_activated=len(initial_active),
        rare_net_count=denominator,
        initial_suite_coverage_percent=(100 * len(initial_active) / denominator if denominator else 0),
        initial_duplicate_rejections=duplicate_rejections,
        replacements=replacements,
        best_fitness_changes=best_changes,
        duplicate_children_rejected=duplicate_children,
        final_best_fitness=best_fitness,
        final_best_vector=packed_string(best_individual, bit_count),
        final_distinct_activated=len(final_active),
        final_suite_coverage_percent=(100 * len(final_active) / denominator if denominator else 0),
        elapsed_seconds=time.perf_counter() - started,
    )


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("bench", type=Path, nargs="?", default=Path("c1908.bench"))
    parser.add_argument("--range", choices=("low", "mid"), default="low")
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--profile-seed", type=int, default=14)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--population-size", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--tournament-size", type=int, default=6)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base seed. Omit to use int(time.time()), whose value is recorded.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("validation/tournament"))
    return parser.parse_args()


def main() -> None:
    args = arguments()
    if args.runs < 1 or args.iterations < 1:
        raise ValueError("runs and iterations must be positive")
    if not 2 <= args.tournament_size <= args.population_size:
        raise ValueError("tournament_size must be between 2 and population_size")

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
    base_seed = int(time.time()) if args.seed is None else args.seed
    output_dir = args.output_dir / f"{args.bench.stem}_{args.range}"
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = [
        run_once(
            run_number=index + 1,
            seed=base_seed + index,
            circuit=circuit,
            profile=profile,
            population_size=args.population_size,
            iterations=args.iterations,
            tournament_size=args.tournament_size,
            output_dir=output_dir,
        )
        for index in range(args.runs)
    ]

    summary_path = output_dir / "summary.csv"
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(RunSummary.__dataclass_fields__),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(summary.__dict__ for summary in summaries)

    print(f"output_dir: {output_dir}")
    print(f"base_seed: {base_seed}")
    print(f"runs: {args.runs}")
    print(f"iterations_per_run: {args.iterations}")
    print(f"population_size: {args.population_size}")
    print(f"rare_nets: {len(profile.rare_nets)}")
    for summary in summaries:
        print(
            f"run={summary.run} seed={summary.seed} "
            f"initial_best={summary.initial_best_fitness} "
            f"replacements={summary.replacements} "
            f"best_changes={summary.best_fitness_changes} "
            f"final_best={summary.final_best_fitness} "
            f"initial_suite={summary.initial_distinct_activated}/"
            f"{summary.rare_net_count}"
        )


if __name__ == "__main__":
    main()
