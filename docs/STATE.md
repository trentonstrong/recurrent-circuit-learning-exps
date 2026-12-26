# Research state

Updated: 2026-09-13. The formal R002 sweep and follow-up reviews are complete.
The fixed R003 same-function diagnostic has also completed all 96 checkpoint
cases, 288 mixture arms, and 576 independent one-step probes. It establishes
representative-dependent local SGD response at these checkpoints and shows that
the response difference reaches the visible outputs. No improved-training,
causal circuit-size, or naturally traversed neutral-path claim is made. R004's
uniform training-budget continuation has completed all 64 trajectories through
update 2,000 and the fixed structural/runtime analysis. The published release
and independent review establish more exact solutions, a substantial relaxed-
to-hard gap, and larger extracted circuits, but the corrected paired endpoint
comparisons do not support a categorical-versus-truth winner. R005 has a fixed
stochastic neutral-exploration specification, a compiled operator with an
independent NumPy reference, and a tested R002 checkpoint adapter/reused-gradient
step. The complete focused GPU preflight and 96-checkpoint diagnostic passed;
the fixed primary contrasts do not support greater matched directional spread
from weighting. The GPU cost benchmark has not run.
R006 now specifies a continuation of all 64 R004 parents from update 2,000 to
10,000, with frozen hardening curves at five checkpoints. Its implementation,
preflight, training, and probes have not run.

## Objective

Learn short, complete descriptions of finite sequences whose generators are known
so we can compare against concrete baselines. Study description length and the
trajectory of circuit structure during search. Pi remains a motivating eventual
target; smaller generators establish what the learning machinery can do.

The score must describe a complete decoder: machine, wiring, initialization,
observer, runtime/length contract, and any exceptions. Floating-point parameter
count and entropy penalties are useful proxies, not Kolmogorov complexity or a
complete description by themselves. A compact generator plus a finite exception
stream is allowed if the codec accounts for both.

Primary experiments start from scratch. A curriculum with carried-over weights
would answer a different transfer question. A finite trace cannot by itself
establish an infinite generator; any fixed finite-state autonomous circuit is
eventually periodic. Length and storage-size generalization need separate tests.

## Active path

| Experiment | Purpose | Status |
| --- | --- | --- |
| [R000](../experiments/R000/SPEC.md) | Pinned source, standalone JAX, numerical parity | Direct notebook and cross-runtime checks passed |
| [R001](../experiments/R001/SPEC.md) | Synchronous checkerboard, canonical seed 23 | Completed; fixed 32-grid probe exact at update 500 |
| [R002](../experiments/R002/SPEC.md) | Paired gate-coordinate and weight-decay comparison | Sweep and bounded runtime profile completed; no supported coordinate or decay advantage |
| [R003](../experiments/R003/SPEC.md) | Same-function mixture interventions | Formal 96-case diagnostic completed; representative-dependent response observed |
| [R004](../experiments/R004/SPEC.md) | Continue all R002 runs from 500 to 2,000 updates | Released and independently reviewed; 64/64 accounted for, 16/64 exact at 2,000 |
| [R005](../experiments/R005/SPEC.md) | Stochastic neutral exchanges and GPU update cost | Formal diagnostic completed; cost benchmark pending |
| [R006](../experiments/R006/SPEC.md) | Continue R004 to 10,000 updates and measure frozen hardening curves | Handoff, source pins, and v1 config specified; implementation pending |

The [R003 formal result](../results/R003_formal_attempt02/summary.md) implements
the fixed [handoff](../experiments/R003/HANDOFF.md) and
[configuration](../configs/experiments/r003_same_function_v1.json). All 288 arms
passed the pre-step same-function controls. Original-to-factorized relative
matrix differences span 0.333--0.793 (median 0.544), relative induced q-response
differences span 0.00397--1.09 (median 0.330), and visible loss-input response
difference norms span 5.58e-5--8.16 (median 0.331). The eta=0.0001 audit reduced
the median and maximum output linearization residuals by about tenfold relative
to eta=0.001. Common rounding changed no gate IDs; native argmax extraction
changed 935 gate IDs across the primary contrasts. Saved Adam/RNG state was not
consumed. Deterministic release assets are prepared locally; publication is
pending because the current workstation lacks the GitHub CLI. R004's completed
longer-training continuation remains a separate intervention.

The [independent R003 record review](../reviews/R003_same_function/REVIEW.md)
verifies the committed case-derived summaries and adds response-direction
measurements. At update 250, median shared-point output-response angles between
original and factorized representatives are 24.3 degrees with decay and 68.3
degrees without decay; at update 500 they are 1.63 and 1.76 degrees. The separate
FP32/FP64 output comparison flags 30 of 96 cases at its recorded threshold;
this is distinct from the passing within-FP64 neutrality controls. The review
does not replay the external checkpoint/derived-array payloads or rerun the
reported test suite, and records remaining instrumentation gaps.

The [R004 formal result](../results/R004_formal_attempt01/summary.md) implements
the fixed [handoff](../experiments/R004/HANDOFF.md) and
[configuration](../configs/experiments/r004_training_continuation_v1.json).
All 64 R002 runs continued from their own verified update-500 parameters, Adam
state, random keys, and wiring to update 2,000. The empty failure ledger accounts
for all 96,000 additional updates and 1,920 checkpoints; every seed's four
condition-specific batch histories remain exactly paired. The final preflight
reproduces R002 updates 450--500 and validates exact interruption/resumption.

At the fixed common-hard endpoint, exact counts changed from 1 to 3 of 16 for
categorical/reference-decay, 1 to 2 for truth/reference-decay, 2 to 8 for
categorical/no-decay, and 0 to 3 for truth/no-decay. No endpoint success was lost,
although one categorical/reference-decay and one truth/no-decay run were exact at
an intermediate saved checkpoint and inexact at 2,000. The two categorical-versus-
truth McNemar comparisons have Holm-adjusted p-values 1 and 0.25. Paired bootstrap
intervals for relative hard-error change cross zero, so this cohort does not
support a coordinate-system winner at the later endpoint.

The [fixed analysis](../results/R004_formal_attempt01_analysis_attempt03/summary.md)
records 896 structural modes and 33,792 trajectories across 512 labeled runtime
modes. The mean truth-minus-categorical constructive size-gap change is 175.69
operations with reference decay (95% paired bootstrap 108.19--242.38) and 191.56
without decay (134.75--250.94). These are representation-dependent FactoredDAG
bounds, not minimum descriptions or a causal result. Runtime analysis separately
records phase dependence, explicit initialization counterexamples, per-orbit
onsets, universal certificates, persistent failures, and cap-limited outcomes.
These are longer trajectories of the same seed groups, not independent trials,
and no R003-modified checkpoint enters R004.

The measured R004 artifact payload is 976,096,916 bytes. Deterministic full and
compact-review bundles are published under the experiment-scoped
[`experiment/R004` release](https://github.com/trentonstrong/recurrent-circuit-learning-exps/releases/tag/experiment/R004).
All five published assets were downloaded and SHA-256 verified. The compact
archive fixes seed 0 across all conditions and updates 500, 1,000, 1,500, and
2,000 while referencing the complete R002 parent release.

The [independent R004 review](../reviews/R004_continuation/REVIEW.md) verifies
the released records, recomputes paired statistics, and replays seed 0 in all
four conditions at four snapshots in both hardenings (2,112 initialization
trajectories). Common-hard original-probe successes increase from 4/64 at
update 500 to 16/64 at 2,000: categorical/decay 3/16, truth/decay 2/16,
categorical/no-decay 8/16, and truth/no-decay 3/16. The no-decay paired endpoint
comparison has Holm-adjusted p = 0.25, so the observed coordinate difference
is not an established population advantage. All four original successes
return as endpoint successes, but five saved histories include a temporary
success-to-failure transition and two finish inexact.

All 64 fixed-probe soft losses improve. At least 47/64 final relaxed outputs
are provably correct under output thresholding from their summed SSE < 0.25;
32 of these still yield failed common-hard circuits. Visible-core operation
counts increase in 62/64 runs, and the mean paired truth-minus-categorical
gap grows under both decay histories. These constructive size counts are not
minimum or complete description lengths. The 8/16 categorical/no-decay primary
successes become 6/16 on all 66 declared runtime initializations at tick 20.
Longer training helps, but neither hardening nor compression follows
automatically from relaxed fitting. R005 remains a separate frozen test; R004
does not demonstrate a neutral-exploration benefit.

The [R004 release](https://github.com/trentonstrong/recurrent-circuit-learning-exps/releases/tag/experiment/R004)
pins fe14ca6 with explicit dirty-source identities. Its compact review archive
passed hash checks; the full checkpoint cohort and other seeds' circuit arrays
were not replayed here. The later final artifact preflight passes its recorded
checks, while the original pre-launch preflight referenced by the cohort
manifest is absent from the compact archive. The implementation, small results,
and original/failed preflight records are versioned with the completed R004
work. A bundled loader validates gate IDs only after uint8 conversion; its
checks should precede casting. All raw gate IDs in the replayed subset are valid.

The [R005 handoff](../experiments/R005/HANDOFF.md) and
[configuration](../configs/experiments/r005_stochastic_neutral_exploration_v1.json)
turn the [neutral-exploration proposal](proposals/neutral_exploration/PROPOSAL.md)
into a fixed checkpoint experiment. Compare identity, uniform exchanges, and
geometry-weighted stochastic exchanges on the same 96 original R002 cases as
R003. Sixteen paired draws per stochastic arm, plus coupled controls matching
per-gate probability displacement, give 6,240 representatives and 12,480
independent one-step SGD probes across eta = 0.001 and 0.0001. rho = 0.1 and
weighted gamma = 0.75 are initial fixed choices, not tuned optima.

R005's primary comparison measures directional spread of output responses on
the additional observation inputs at update 250, separately for both training
histories. Average drift and response magnitude are measured separately. The
operator has a passing [focused GPU preflight](../results/R005_preflight_attempt05/summary.md):
all six seed-0 checkpoints, 54 representatives, and 108 independent steps passed
the FP64 neutrality, recurrent-state, fresh-gradient, finite-step, RNG, and
device-transfer controls. Four of six separate original-FP32/promoted-FP64
comparisons met the recorded display tolerance; both update-500 cases were
outside it, with maximum absolute visible-output difference 3.86e-6. This is
distinct from the passing within-FP64 neutrality controls.

The [formal R005 cohort](../results/R005_formal_attempt01/summary.md) accounts for
all 96 checkpoints, 6,240 representatives, and 12,480 independent steps; every
mechanism control passed. At update 250, the mean matched weighted-minus-uniform
directional-dispersion contrast is -8.81e-8 with reference decay (95% paired
bootstrap interval -7.29e-7 to 5.49e-7) and -3.43e-6 without decay (-9.57e-6 to
3.88e-7). Both fixed intervals cross zero, so this cohort does not support
greater matched output-response spread from weighting. A reboot-interrupted
case was recomputed only after all 94 durable predecessors passed resume
identity checks. A separate FP64 cost benchmark is still required. No R005
learning improvement, circuit-size cause, stationary fiber distribution, or
GPU timing result is established. The diagnostic does not change the R004 or
R006 training trajectories.

The [R006 handoff](../experiments/R006/HANDOFF.md),
[configuration](../configs/experiments/r006_training_and_hardening_v1.json), and
[source pins](../experiments/R006/SOURCE_PINS.json) fix a longer continuation
against the completed R004 source commit c768096. Every original seed/condition
receives another 8,000 updates, ending at 10,000 with the same FP32 optimizer,
loss, fresh-input stream, and 20-tick computation. This is 512,000 added updates.
Original-probe evaluations remain every 50 updates; full checkpoints are saved
every 250 as a declared storage-cadence change. No outcome changes the budget.

At updates 2,000, 4,000, 6,000, 8,000, and 10,000, R006 evaluates the frozen
path Q-alpha = Q + alpha*(H(Q)-Q) on 33 fixed alpha values and the same 66
declared initial states. The common-rounded circuit is constant along this
path; the relaxed function changes. No interpolated model enters training.
Full curves, actual thresholded soft outputs, Q distances, per-tick state
displacement, and a small separate FP64 audit distinguish measured rounding
sensitivity from the size of the rounding perturbation. Nonmonotonic curves
and numerical disagreements are retained, not collapsed to a claimed radius.

The primary comparison is within-condition common-hard endpoint correctness
at 2,000 versus 10,000, with paired tests and Holm correction over four
conditions. Curves, baseline-failure subgroups, coordinate comparisons, and
constructive size remain secondary descriptive measurements. R004's finite
hardening gap does not establish that the learner has converged: successes
were still appearing near its cutoff, and low relaxed loss need not mean
training for correct hardening is complete. R006's implementation and GPU
validation are pending; the handoff is not a new result.

Use a known recurrent learner as a positive control before redesigning the
sequence learner. The initial reference has fixed wiring, shared recurrent
parameters, synchronous updates, and an external fixed observation schedule.
Its terminal squared-error objective is retained for reproduction. The earlier
cross-entropy, learned wiring, emit interface, noise, and description costs are
available as later named interventions.

Two-input gates have 16 categorical logits but only four effective relaxed truth
entries. Generic interior mixtures have 11 directions preserving the truth
entries, plus the constant-logit gauge. Removing this redundancy changes the
optimizer's geometry; it does not establish that learning must improve. See the
[full derivation and controls](RECURRENT_BASELINE_HANDOFF.md).

## Existing evidence and its limits

[R000](../results/R000_20260909_jax_parity/summary.md) verified the pinned
notebook checksum, exact wiring and Boolean execution, FP64 gate probes, FP32
20-tick rollouts, gradients, an AdamW update, and exact checkpoint resumption.
The modern runtime must retain `jax_threefry_partitionable=false` to reproduce
JAX 0.4.33's seeded arrays. This is implementation/runtime evidence, not a new
training result. The later direct-notebook result closes the independent source
execution and X64-disabled sampling gaps.

[R001 seed 23](../results/R001_20260909T231016Z_seed23_jaxgpu_attempt01/summary.md)
completed the frozen 500-update recipe. Its added fixed 32-grid probe first had
zero native-hard bit errors at checkpoint 250 and remained exact through the
primary update-500 checkpoint. The final soft summed squared error on that set
was 0.1815665. This establishes one working recurrent-learning example, not a
success-rate estimate or a sequence-compression result.

The [checkpoint review](../reviews/R001_checkpoints/REVIEW.md) independently
replays the released hard circuits and all saved hard probe trajectories. Exact
simplification leaves three binary operations in the full eight-channel local
rule at checkpoint 250 and four at checkpoint 500, plus routing and state.
The visible recurrent cores use two and three state channels respectively.
Some recorded gate changes preserve the complete hard update rule; others
preserve visible behavior or only the terminal result. These measurements do
not establish continuous neutral optimizer paths or complete description lengths.

The [rule walkthrough](../reviews/R001_checkpoints/RULE250.md) adds a finite
convergence certificate for checkpoint 250. Sound unknown-value propagation
establishes the target at tick 16 for every initial assignment on its 16 by 16
zero-exterior grid. Its two-channel visible subsystem reaches a fixed point by
tick 17. This is a property of the frozen hard circuit, not another training run
or a size-generalization result.

The source and dimensionality audits are recorded in the
[manifest](../references/difflogic_ca/source_manifest.json). These are completed
audits, not new recurrent-training results.

The earlier counter readout pilot, summarized in the handoff, found 0/32 correct
circuits in its short 128-update runs. Near-copy initialization kept the output
path bypassing the LUTs. That learner and budget differ from DiffLogic CA.
Legacy code and raw artifacts have not been imported into this repository; no
claim of reproducing those runs here is made.

## Current validation boundary

The [direct notebook parity result](../results/R000_20260910_direct_notebook_parity_attempt01/summary.md)
executes the vendored definition cells as an independent historical-CPU oracle
with X64 disabled. Notebook-to-extraction and notebook-array-to-modern-GPU
comparisons pass the existing tolerance policy; Boolean execution, wiring,
initialization, keys, and three successive sampled batches are exact.

The [R002 validation result](../results/R002_20260910_validation/summary.md)
records the common multilinear kernel bridge, FP64 derivative checks, export
checks, and all four two-update seed-23 preflights. Checkpoint resumption is exact
within every condition and the pairing hashes agree. A failed first kernel check
is retained: default GPU matrix-multiply precision was insufficient for `p @ T`,
so the selected kernel declares highest dot precision. That validation supported
the subsequently completed formal launch.

## Formal R002 result

The [`formal_attempt01`](../results/R002_formal_attempt01/summary.md) sweep
completed all 64 frozen trials: seeds 0--15 paired across four gate-coordinate
and decay conditions. Exact update-500 success on the fixed 32-grid probe was
1/16 for categorical/reference-decay, 1/16 for truth/reference-decay, 2/16 for
categorical/no-decay, and 0/16 for truth/no-decay. Native and common hardening
agree on every exact-success classification.

All paired success tests have two-sided exact p-values at least 0.5, and all
paired-bootstrap intervals for mean common-hard error differences cross zero.
This cohort therefore does not support a gate-coordinate or weight-decay
advantage. The sparse successes and wide intervals do not establish equivalence.
The 317 MB checkpoint, trajectory, and final-circuit collection is published in
the experiment-scoped
[`experiment/R002` GitHub release](https://github.com/trentonstrong/recurrent-circuit-learning-exps/releases/tag/experiment/R002).
All release assets were downloaded and verified after publication. The
[selected circuit review](../reviews/R002_circuits/REVIEW.md) additionally verifies
144 uploaded payloads and independently replays all 66 saved checkpoints from
six selected runs in both hardening modes. The missing shared probe was
reconstructed byte-for-byte against its recorded SHA-256.

The [independent R002 review](../reviews/R002_formal_attempt01/REVIEW.md) verifies
all 128 committed result files and recomputes the paired statistics. Direct truth
coordinates produce more common gate-change events in every paired seed under
both decay settings, without an established exact-solution advantage. All 64
trials have lower fixed-probe soft loss at update 500 than at 400. These are
trajectory observations, not evidence of neutral paths or stationary failures.
The review distinguished a possible uniform budget extension from R003's direct
same-function mechanism test. R003 has since completed; R004's separate budget
continuation is now released and reviewed above.

The selected circuit review finds that both successful seed-4 categorical runs
share a two-operation, two-channel visible core: a rotated version of R001's
checkpoint-250 generator. Sound set-valued propagation certifies the target
from tick 16 for every initial state on the fixed 16 by 16 zero-exterior grid.
The seed-13 categorical/reference-decay near miss is correct on all original
probes by tick 22 and certified for all initializations by tick 25; it remains
a failure under the frozen tick-20 criterion. Seed 15 categorical/no-decay is
certified from tick 20. The successful seed-14 direct-truth circuit instead has
an exact two-cycle on the probes, with 128 visible errors per grid in the odd
phase; an explicit initial-state witness fails the prescribed even readout.
Seed 8 direct-truth/reference-decay has a visible cell that is provably wrong
from tick 14 onward for every initialization despite its improving soft loss.

In categorical/reference-decay seed 4, 90 gate-ID differences summed between
saved checkpoints 300 through 500 preserve the entire hard local function.
This establishes equality between saved discrete snapshots, not a continuous
neutral optimizer path. Reported simplified gate counts are constructive
representation-dependent bounds, not minimum or complete description lengths.
These selected outcomes do not establish condition-wide complexity differences
or generalization across grid sizes.

The completed
[`R002_runtime_profile_v1`](../results/R002_formal_attempt01_runtime_profile_attempt01/summary.md)
diagnostic holds all update-500 circuits fixed and measures ticks 0 through 256
for common and native hardening. It accounts for 128 run/hardening modes and
8,448 trajectories from the original probes, one shared fresh probe set, and
the zero/one states. Of 120 modes that failed at tick 20, 22 are demonstrably
late generators under a declared later readout or universal certificate. Of
the eight original-success modes, the two seed-14 truth/reference modes remain
phase dependent; all eight also succeed at tick 20 on the sampled fresh and
constant initializations. Universal propagation certifies persistent failure
for 72 modes. Four modes remain unresolved by both the bounded replay and the
universal abstraction, while another two have unresolved sampled orbits but a
persistent-failure certificate. Common and native counts agree for these
headlines, so the corresponding primary common-hard counts are 11, 1, 36, and
2 circuits respectively.

The analysis verified all 256 unique source artifacts before execution, found
96 unique Boolean rules among the 128 labeled modes, and retained all source
identities while reusing 32 byte-identical profiles. Exact full-state cycles,
ten wrong-phase witnesses, every-tick error/Hamming arrays, universal traces,
figures, and a compact review bundle are recorded under the analysis manifest.
These are exploratory diagnostics on the same 16 paired training seeds, not
new training trials, basin-volume estimates, minimum circuit descriptions, or
evidence of grid-size or sequence generalization.

The [independent runtime-profile review](../reviews/R002_runtime_profile/REVIEW.md)
checks all nine committed result-file hashes and all 8,448 trajectory records,
and replays the six available source runs in both hardening modes through tick
256 (792 logical trajectories). It distinguishes 12 universally convergent
common-hard circuits, one additional circuit with correct fixed points on all
66 starts, five with mixed correct/wrong cycle phases, 36 universal persistent
failures, eight with target-free cycles on all 66 starts, and two unresolved
by both forms of analysis. At tick 64, 15 circuits pass the original probes but
14 pass all 66 starts: truth/reference-decay seed 2 has full period eight,
visible period four, and a different phase for the zero initialization.

The same review finds a complete separation in the current simplified visible
core operation counts: categorical circuits span 2–36, direct-truth circuits
44–236, with direct truth larger in every paired seed under both decay settings.
These are representation-dependent constructive counts, not proven minima.
This motivated R003's now-completed geometry diagnostic; the cause of the size
difference remains unidentified. Source replay in the
independent review covers six runs, not the other 58 or the external tick-metric
and witness payloads.

The [review of commit e94789f](../reviews/R001_e94789f/REVIEW.md) identified the
now-closed direct-notebook validation gap. Shared access to the existing R001
checkpoint bundle is provided by the experiment-scoped
[`experiment/R001` GitHub release](https://github.com/trentonstrong/recurrent-circuit-learning-exps/releases/tag/experiment/R001)
for direct circuit and trajectory analysis.

The workstation runs native Arch Linux kernel 7.1.8-arch1-3 with NVIDIA driver
610.57.04. The RTX 5090 uses an explicit modern GPU runtime adaptation, validated
against the historical CPU reference. The independent uv projects retain exact
locks and Python interpreter pins. See [workstation setup](WORKSTATION_SETUP.md).

Trajectory data should distinguish optimizer update, runtime tick, and output
position. Log effective truth tables, discretization, gradients, optimizer state,
and selected runtime states. Use both raw and connected correlators with defined
averaging. RG measurements require a declared coarse-graining map and size family;
no RG constants are being estimated in R001.
