"""PATROL reconstruction based on the ATS 2024 paper.

The paper does not provide source code and leaves the binary PSO position
update ambiguous.  The default implemented here is the conventional binary
PSO interpretation suggested by the paper's reference to ``numpy.rand``:

    x[d] = 1 if rand() < sigmoid(v[d]) else 0

The later SHIELD implementation flips the current bit under the same
probability.  That interpretation is available as ``position_update="flip"``
for sensitivity experiments, but is never silently mixed into the default.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Iterable, Mapping, Sequence


SUPPORTED_GATES = {"AND", "OR", "NOT", "NAND", "NOR", "XOR", "XNOR", "BUFF", "BUF"}


@dataclass(frozen=True)
class Gate:
    kind: str
    inputs: tuple[str, ...]


@dataclass(frozen=True)
class Circuit:
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    gates: Mapping[str, Gate]
    order: tuple[str, ...]

    @classmethod
    def from_bench(cls, path: str | Path) -> "Circuit":
        return cls.parse(Path(path).read_text())

    @classmethod
    def parse(cls, text: str) -> "Circuit":
        primary_inputs: list[str] = []
        outputs: list[str] = []
        gates: dict[str, Gate] = {}

        for line_number, raw in enumerate(text.splitlines(), start=1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            upper = line.upper()
            if upper.startswith("INPUT(") and line.endswith(")"):
                primary_inputs.append(line[line.find("(") + 1 : -1].strip())
                continue
            if upper.startswith("OUTPUT(") and line.endswith(")"):
                outputs.append(line[line.find("(") + 1 : -1].strip())
                continue
            if "=" not in line or "(" not in line or not line.endswith(")"):
                raise ValueError(f"Invalid BENCH syntax at line {line_number}: {raw!r}")
            output, expression = (part.strip() for part in line.split("=", 1))
            kind, arguments = expression.split("(", 1)
            kind = kind.strip().upper()
            if kind == "DFF":
                raise ValueError("PATROL evaluates combinational ISCAS-85 circuits; DFF is unsupported")
            if kind not in SUPPORTED_GATES:
                raise ValueError(f"Unsupported gate {kind!r} at line {line_number}")
            inputs = tuple(item.strip() for item in arguments[:-1].split(","))
            gates[output] = Gate(kind, inputs)

        known = set(primary_inputs)
        remaining = dict(gates)
        order: list[str] = []
        while remaining:
            ready = [name for name, gate in remaining.items() if set(gate.inputs) <= known]
            if not ready:
                unresolved = ", ".join(list(remaining)[:5])
                raise ValueError(f"Circuit is cyclic or references undefined nets: {unresolved}")
            for name in ready:
                order.append(name)
                known.add(name)
                del remaining[name]

        missing_outputs = [name for name in outputs if name not in known]
        if missing_outputs:
            raise ValueError(f"Undefined primary outputs: {missing_outputs}")
        return cls(tuple(primary_inputs), tuple(outputs), gates, tuple(order))

    def simulate(self, vector: Sequence[int]) -> dict[str, int]:
        if len(vector) != len(self.inputs):
            raise ValueError(f"Expected {len(self.inputs)} input bits, got {len(vector)}")
        if any(bit not in (0, 1) for bit in vector):
            raise ValueError("A test vector must contain only integer bits 0 and 1")

        values = dict(zip(self.inputs, vector))
        for output in self.order:
            gate = self.gates[output]
            xs = [values[name] for name in gate.inputs]
            if gate.kind == "AND":
                value = int(all(xs))
            elif gate.kind == "OR":
                value = int(any(xs))
            elif gate.kind == "NOT":
                value = 1 - xs[0]
            elif gate.kind == "NAND":
                value = int(not all(xs))
            elif gate.kind == "NOR":
                value = int(not any(xs))
            elif gate.kind == "XOR":
                value = sum(xs) % 2
            elif gate.kind == "XNOR":
                value = 1 - (sum(xs) % 2)
            else:  # BUFF / BUF
                value = xs[0]
            values[output] = value
        return values


@dataclass(frozen=True)
class Profile:
    samples: int
    transition_rates: Mapping[str, float]
    one_rates: Mapping[str, float]
    rare_nets: tuple[str, ...]
    rare_values: Mapping[str, int]


def profile_rare_nets(
    circuit: Circuit,
    *,
    samples: int = 1000,
    alpha_low: float = 0.0,
    alpha_high: float = 0.1,
    seed: int = 42,
    target_mode: str = "zero-transition",
) -> Profile:
    """Estimate SWA from consecutive random vectors, as described in Eq. 1.

    PATROL describes ranges as below 0.1 and between 0.1 and 0.2.  Therefore
    the implemented intervals are [0, 0.1) and [0.1, 0.2), respectively.
    PATROL does not provide executable rare-value extraction. SHIELD's
    published fitness evaluates the transition from an all-zero input to the
    candidate vector. Accordingly, ``zero-transition`` targets the opposite
    of each rare net's all-zero baseline. ``minority`` targets the less
    frequent sampled value and is retained as a sensitivity interpretation.
    """
    if samples < 2:
        raise ValueError("At least two random vectors are required")
    if not 0 <= alpha_low < alpha_high <= 1:
        raise ValueError("Expected 0 <= alpha_low < alpha_high <= 1")
    if target_mode not in {"zero-transition", "minority"}:
        raise ValueError("target_mode must be 'zero-transition' or 'minority'")

    rng = random.Random(seed)
    transitions = {net: 0 for net in circuit.order}
    ones = {net: 0 for net in circuit.order}
    previous: dict[str, int] | None = None

    for _ in range(samples):
        vector = [rng.randrange(2) for _ in circuit.inputs]
        values = circuit.simulate(vector)
        for net in circuit.order:
            ones[net] += values[net]
            if previous is not None:
                transitions[net] += values[net] != previous[net]
        previous = values

    transition_rates = {net: count / samples for net, count in transitions.items()}
    one_rates = {net: count / samples for net, count in ones.items()}
    rare_nets = tuple(
        net for net in circuit.order if alpha_low <= transition_rates[net] < alpha_high
    )
    if target_mode == "zero-transition":
        baseline = circuit.simulate([0] * len(circuit.inputs))
        rare_values = {net: 1 - baseline[net] for net in rare_nets}  #RARE_VALUE_BELIRLEME
    else:
        rare_values = {net: int(one_rates[net] < 0.5) for net in rare_nets} #1000 RASTGELE ÖRNEKTE DAHA ÖZ GÖRÜLEN SEÇİLİR
    return Profile(samples, transition_rates, one_rates, rare_nets, rare_values)

#FITTNES_HESABI
def fitness(circuit: Circuit, vector: Sequence[int], profile: Profile) -> int:
    values = circuit.simulate(vector)
    return sum(values[net] == profile.rare_values[net] for net in profile.rare_nets)


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1 / (1 + z)
    z = math.exp(value)
    return z / (1 + z)


@dataclass(frozen=True)
class PSOResult:
    best_individuals: tuple[tuple[int, ...], ...]
    global_best: tuple[int, ...]
    global_best_fitness: int


def pso(
    circuit: Circuit,
    profile: Profile,
    *,
    seed: int,
    particles: int = 50,
    iterations: int = 100,
    inertia: float = 0.7,
    cognitive: float = 1.1,
    social: float = 1.1,
    position_update: str = "bernoulli",
) -> PSOResult:
    """Algorithm 1 with an explicit, selectable interpretation of Eq. 3-5."""
    if particles < 2 or iterations < 1:
        raise ValueError("PSO requires at least two particles and one iteration")
    if position_update not in {"bernoulli", "flip"}:
        raise ValueError("position_update must be 'bernoulli' or 'flip'")

    rng = random.Random(seed)
    dimensions = len(circuit.inputs)
    positions = [[rng.randrange(2) for _ in range(dimensions)] for _ in range(particles)]
    velocities = [[rng.uniform(-1, 1) for _ in range(dimensions)] for _ in range(particles)]
    scores = [fitness(circuit, vector, profile) for vector in positions]
    personal_positions = [vector[:] for vector in positions]
    personal_scores = scores[:]
    best_index = max(range(particles), key=personal_scores.__getitem__)
    global_position = personal_positions[best_index][:]
    global_score = personal_scores[best_index]
    best_individuals: list[tuple[int, ...]] = []

    for _ in range(iterations):
        for particle in range(particles):
            # The paper describes scalar r1 and r2 in Eq. 4.
            r1, r2 = rng.random(), rng.random()
            for dimension in range(dimensions):
                velocity = (
                    inertia * velocities[particle][dimension]
                    + cognitive
                    * r1
                    * (personal_positions[particle][dimension] - positions[particle][dimension])
                    + social
                    * r2
                    * (global_position[dimension] - positions[particle][dimension])
                )
                velocities[particle][dimension] = velocity
                selected = rng.random() < _sigmoid(velocity)
                if position_update == "bernoulli":
                    positions[particle][dimension] = int(selected)
                elif selected:
                    positions[particle][dimension] ^= 1

            score = fitness(circuit, positions[particle], profile)
            scores[particle] = score
            if score > personal_scores[particle]:
                personal_scores[particle] = score
                personal_positions[particle] = positions[particle][:]
            if score > global_score:
                global_score = score
                global_position = positions[particle][:]

        top_two = sorted(range(particles), key=scores.__getitem__, reverse=True)[:2]
        best_individuals.extend(tuple(positions[index]) for index in top_two)

    best_individuals.sort(key=lambda vector: fitness(circuit, vector, profile), reverse=True)
    return PSOResult(tuple(best_individuals), tuple(global_position), global_score)


def _crossover(
    parent1: Sequence[int], parent2: Sequence[int], rng: random.Random
) -> tuple[list[int], list[int]]:
    if len(parent1) < 2 or len(parent1) != len(parent2):
        raise ValueError("Crossover requires equal vectors of at least two bits")
    point = rng.randint(1, len(parent1) - 1)
    return (
        list(parent1[:point]) + list(parent2[point:]),
        list(parent2[:point]) + list(parent1[point:]),
    )


def _mutate(vector: Sequence[int], rate: float, rng: random.Random) -> list[int]:
    return [bit ^ int(rng.random() < rate) for bit in vector]


def ga(
    circuit: Circuit,
    profile: Profile,
    global_best: Sequence[int],
    *,
    seed: int,
    vector_count: int = 100,
    mutation_rate: float = 0.001,
) -> tuple[tuple[int, ...], ...]:
    """Literal transcription of Algorithms 2-4."""
    if vector_count < 2:
        raise ValueError("GA requires at least two test vectors")
    if not 0 <= mutation_rate <= 1:
        raise ValueError("mutation_rate must be between zero and one")
    rng = random.Random(seed)
    vectors = [list(global_best), list(global_best)]
    while len(vectors) < vector_count:
        first, second = rng.sample(range(len(vectors)), 2)
        child1, child2 = _crossover(vectors[first], vectors[second], rng)
        vectors.append(_mutate(child1, mutation_rate, rng))
        if len(vectors) < vector_count:
            vectors.append(_mutate(child2, mutation_rate, rng))
    vectors.sort(key=lambda vector: fitness(circuit, vector, profile), reverse=True)
    return tuple(tuple(vector) for vector in vectors[:vector_count])


@dataclass(frozen=True)
class ExperimentResult:
    rare_net_count: int
    average_coverage: float
    best_vector_coverage: float
    suite_coverage: float
    vectors: tuple[tuple[int, ...], ...]
    pso_best_fitness: int


def run_experiment(
    circuit: Circuit,
    *,
    alpha_low: float,
    alpha_high: float,
    profile_seed: int,
    search_seed: int,
    samples: int = 1000,
    position_update: str = "bernoulli",
    target_mode: str = "zero-transition",
) -> ExperimentResult:
    profile = profile_rare_nets(
        circuit,
        samples=samples,
        alpha_low=alpha_low,
        alpha_high=alpha_high,
        seed=profile_seed,
        target_mode=target_mode,
    )
    pso_result = pso(
        circuit,
        profile,
        seed=search_seed,
        position_update=position_update,
    )
    vectors = ga(
        circuit,
        profile,
        pso_result.global_best,
        seed=search_seed + 1,
    )
    denominator = len(profile.rare_nets)
    if denominator == 0:
        return ExperimentResult(0, 0.0, 0.0, 0.0, vectors, pso_result.global_best_fitness)
    #ORTALAMA COVERAGE HESABI, GA sonunda 100 test vektörü döndürüyor. Her birinin fitness’ı ayrı ayrı hesaplanıyor.
    scores = [fitness(circuit, vector, profile) for vector in vectors]
    activated: set[str] = set()
    for vector in vectors:
        values = circuit.simulate(vector)
        activated.update(
            net for net in profile.rare_nets if values[net] == profile.rare_values[net]
        )
    return ExperimentResult(
        rare_net_count=denominator,
        average_coverage=100 * sum(scores) / (len(scores) * denominator),
        best_vector_coverage=100 * max(scores) / denominator,
        suite_coverage=100 * len(activated) / denominator,
        vectors=vectors,
        pso_best_fitness=pso_result.global_best_fitness,
    )
