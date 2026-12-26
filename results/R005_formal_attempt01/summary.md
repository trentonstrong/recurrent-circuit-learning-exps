# R005 formal cohort and analysis: R005_formal_attempt01

Status: **complete**.

All 96 checkpoint cases,
6240 representatives, and
12480 independent diagnostic steps are accounted for.

## Primary result

The fixed contrast is direction-weighted-matched minus uniform-matched
directional dispersion on additional observation inputs 2 and 3 at update 250.

- categorical_reference_decay: mean DeltaV -8.80996e-08; 95% paired bootstrap interval [-7.285952458244463e-07, 5.491985713055173e-07]; resolved seeds 16/16
- categorical_no_decay: mean DeltaV -3.43191e-06; 95% paired bootstrap interval [-9.570870115828203e-06, 3.879857095857147e-07]; resolved seeds 16/16

A positive DeltaV means greater centered directional spread under the coupled
probability-movement control. It does not establish improved training. Per-seed
values, drift, mean squared distance, exact decomposition residuals, response
magnitudes, raw-law controls, q-response metrics, Walsh moments, connected
correlators, matrix spectra, finite-step records, and artifact identities are
retained in `analysis.json` and `cases.jsonl`.

The GPU cost benchmark is separate and remains unreported by this cohort.
