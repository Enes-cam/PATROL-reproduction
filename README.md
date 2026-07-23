# PATROL 2024 reproduction

This repository reconstructs the algorithm in:

> M. Hosseini, A. Azarpeyvand, and T. Ghasempouri, "PATROL: An
> Evolutionary APproach to Automatic Test Pattern Generation for Hardware
> TROjan Detection Leveraging PSO-GA Hybrid Techniques," ATS 2024.

The original PATROL source code is not publicly available. This project
therefore distinguishes literal paper parameters from explicit reconstruction
assumptions. The later SHIELD paper and its published source code are used only
to interpret details that PATROL leaves unspecified.

## What is reproduced

- ISCAS-85 BENCH parsing and combinational simulation
- switching activity estimation with 1000 consecutive random test vectors
- rare-net ranges below 0.1 and from 0.1 to below 0.2
- Algorithm 1 parameters: 50 particles, 100 iterations, `w=0.7`,
  `c1=c2=1.1`
- Algorithms 2-4: 100 GA vectors, one-point crossover, mutation rate 0.001
- average fitness coverage across the 100 returned test vectors

## Explicit assumptions

1. The paper mentions NumPy `rand` while describing the sigmoid conversion,
   but does not give executable position-update code. The primary
   reconstruction samples each new bit with `rand < sigmoid(velocity)`.
2. SHIELD's later published code instead flips the current bit when that
   condition holds. This is available only through `--position-update flip`.
3. PATROL does not give executable rare-value extraction. SHIELD's published
   fitness compares an all-zero input with the candidate vector and counts
   transitions on rare nets. This is the default `zero-transition` target.
   The sampled less-frequent value is available as `--target-mode minority`.
4. Random seeds are not reported in the paper. Profile and search seeds are
   therefore configurable and always reported.
5. Runtime numbers are hardware- and implementation-dependent; coverage and
   rare-net counts are the primary reproducibility targets.

## Run

```bash
python3 reproduce.py c880.bench --range low
python3 reproduce.py c880.bench --range mid
python3 reproduce.py c880.bench --range low --position-update flip
python3 reproduce.py c880.bench --range low --target-mode minority
python3 reproduce_all.py --output results/latest.csv
python3 -m unittest discover -s tests -v
```

The report shows three distinct metrics:

- `average_coverage_percent`: mean fitness of all 100 test vectors; the primary
  Table III comparison.
- `best_vector_coverage_percent`: best individual vector, for diagnosis only.
- `suite_coverage_percent`: union of rare states activated by the full suite,
  for diagnosis only.

All eight PATROL circuits are included. The initially missing `c1355`, `c6288`,
and `c7552` files came from the Czech Technical University digital-design
benchmark archive. The sequential `s15850` circuit is intentionally rejected
because PATROL's reported experiments use combinational ISCAS-85 circuits.

See `RECONSTRUCTION.md` for the paper-to-code decision table and
`results/baseline_seed42.csv` for the first complete Table III comparison.
