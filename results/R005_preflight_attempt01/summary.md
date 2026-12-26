# R005 focused preflight: R005_preflight_attempt01

Status: **superseded incomplete preflight**.

This attempt passed every implemented control, but omitted the separately
required original-FP32/promoted-FP64 comparison and direct probe/source-ledger
records. Those reporting omissions were fixed and rerun as
`R005_preflight_attempt02`; do not use this attempt to authorize later phases.

This validates the frozen stochastic neutral-exploration mechanism on the six
seed-0 R002 checkpoints. It is not the formal R005 cohort, a training run, an
optimization result, or a GPU cost benchmark.

## Coverage

- Checkpoint cases: 6/6
- Representatives: 54/54
- Independent diagnostic steps: 108/108
- Passing representatives: 54/54

Per-representative invariance, fresh-gradient, response, and finite-step records
are in `cases.jsonl`; reconstructible arrays are stored in the corresponding
external artifact directory.
