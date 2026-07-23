# Reconstruction decisions

This document separates statements in PATROL from details inferred from the
later SHIELD paper and source code.

| Component | PATROL 2024 | SHIELD evidence | Implemented decision |
|---|---|---|---|
| SWA sampling | Moderate random set, e.g. 1000 vectors | `NoItr=1000`; counts consecutive 0->1 and 1->0 transitions | 1000 consecutive random vectors |
| Rare ranges | below 0.1; between 0.1 and 0.2 | threshold 0.1/0.2 | `[0,0.1)` and `[0.1,0.2)` |
| Fitness target | rare gate output equals its rare value; number of switching activities | published code compares all-zero input with candidate | default target is opposite the all-zero baseline |
| PSO size | 50 particles, 100 iterations | later SHIELD parameters differ | literal PATROL values |
| PSO coefficients | `w=.7`, `c1=c2=1.1` | later SHIELD parameters differ | literal PATROL values |
| Binary update | sigmoid plus NumPy `rand`; prose also mentions a 0.5 threshold | active SHIELD code flips a bit when `rand < sigmoid(v)`; commented code samples a new bit | new-bit Bernoulli sampling by default; flip is a sensitivity mode |
| Velocity clamp | not present | introduced as a SHIELD improvement | not used |
| Dynamic inertia | not present | introduced as a SHIELD improvement | not used |
| GA | starts with `[gbest, copy(gbest)]`, 100 vectors, MR=.001 | not part of SHIELD | literal PATROL pseudocode |
| Reported coverage | Figure 2 explicitly says average coverage of 100 vectors | SHIELD also discusses average coverage | mean individual fitness of the returned 100 vectors |

## Baseline observation

With both seeds set to 42, 10 of the 16 Table III rows are within 6 percentage
points of PATROL. The largest discrepancies are C880 below 0.1 and C3540 below
0.1. The same run exactly reproduces C1908's low-range rare-net count and is
within 10 rare nets for most other low-range rows.

Random profiling is materially seed-sensitive. For example, C880 profile seed
37 produces exactly the paper's 48 and 28 rare-net counts, while seed 42
produces 50 and 24. Even with the exact counts, the reconstructed low-range
coverage remains much higher than the paper (66.73% versus 34.98%), showing
that the missing seed is not the only ambiguity.

The baseline is recorded in `results/baseline_seed42.csv`. It is evidence, not
a tuned result: no per-circuit seed or parameter was selected to make the table
look closer.
