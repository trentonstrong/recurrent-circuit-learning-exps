# R005 focused preflight: R005_preflight_attempt03

Status: **passed**.

This is a complete passing record. `R005_preflight_attempt04` is the canonical
authorization record; it additionally emits explicit gamma-zero arm, rounding
tie, and resume-contract checks with exact current implementation hashes.

This validates the frozen stochastic neutral-exploration mechanism on the six
seed-0 R002 checkpoints. It is not the formal R005 cohort, a training run, an
optimization result, or a GPU cost benchmark.

## Coverage

- Checkpoint cases: 6/6
- Representatives: 54/54
- Independent diagnostic steps: 108/108
- Passing representatives: 54/54
- Original-FP32/promoted-FP64 comparisons within the recorded tolerance: 4/6
- Maximum original-FP32/promoted-FP64 visible-output difference: 3.85596e-06

Per-representative invariance, fresh-gradient, response, and finite-step records
are in `cases.jsonl`; reconstructible arrays are stored in the corresponding
external artifact directory. The FP32 comparison is recorded separately and is
not a same-function FP64 invariance gate.
