"""Formal focused preflight for the frozen R005 stochastic mechanism."""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .r000 import sha256_file
from .r002 import (
    batch_rollout_q,
    batch_trajectory_q,
    effective_truth_tables,
    gate_ids,
)
from .r003 import (
    comparison,
    effective_q,
    git_metadata,
    runtime_metadata,
    tree_flatten_array,
)
from .r005 import (
    DIRECTIONS_NP,
    FALLBACK_ZERO_RESPONSE,
    case_key,
    direction_choice_probabilities,
    draw_uniform_arrays,
    paired_neutral_proposals,
    probabilities,
    validate_config_contract,
)
from .r005_reference import paired_neutral_proposals as reference_proposals
from .r005_runner import (
    EXPECTED_GATE_COUNT,
    PreparedSourceCase,
    flatten_gate_tree,
    full_logit_gradient,
    layout_records,
    logit_gradient_from_q_gradient,
    loss_and_q_gradient,
    prepare_source_case,
    propose_source_tree,
    q_response_from_reused_gradient,
    reused_h_sgd_step,
    validate_r003_source_protocol,
)

ARM_ORDER = (
    "identity",
    "uniform",
    "direction_weighted",
    "uniform_matched",
    "direction_weighted_matched",
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def array_sha256(value: Any) -> str:
    array = np.asarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def validate_resume_contract(expected: dict[str, Any], actual: dict[str, Any]) -> None:
    """Reject a resumed case unless every frozen identity matches exactly."""
    required = (
        "config_sha256",
        "checkpoint_sha256",
        "wiring_sha256",
        "layout_sha256",
        "case_key",
        "choice_sha256",
        "amplitude_sha256",
    )
    mismatches = {
        key: {"expected": expected.get(key), "actual": actual.get(key)}
        for key in required
        if expected.get(key) != actual.get(key)
    }
    if mismatches:
        raise ValueError(f"R005 resume contract mismatch: {mismatches}")


def scalar_metrics(value: Any) -> dict[str, float]:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    return {
        "l2": float(np.linalg.norm(array)),
        "max_abs": float(np.max(np.abs(array), initial=0)),
    }


def relative_residual(residual: Any, measured: Any, predicted: Any) -> float | None:
    residual_norm = scalar_metrics(residual)["l2"]
    denominator = max(scalar_metrics(measured)["l2"], scalar_metrics(predicted)["l2"])
    return residual_norm / denominator if denominator else None


def tree_subtract(left, right):
    return jax.tree_util.tree_map(lambda a, b: a - b, left, right)


def tree_scale(tree, scale: float):
    return jax.tree_util.tree_map(lambda value: scale * value, tree)


@jax.jit
def visible_outputs(q, wires, inputs):
    return batch_rollout_q(inputs, q, wires, False, 20)[..., 0]


@jax.jit
def output_q_jvp(q, wires, inputs, direction):
    return jax.jvp(
        lambda current: visible_outputs(current, wires, inputs),
        (q,),
        (direction,),
    )[1]


@jax.jit
def trajectory(q, wires, inputs):
    return batch_trajectory_q(inputs, q, wires, False, 20)


def trajectory_in_chunks(q, wires, inputs):
    return jnp.concatenate(
        [trajectory(q, wires, inputs[start : start + 2]) for start in (0, 2)],
        axis=1,
    )


def common_rounding_control(actual, reference, ambiguity: float) -> dict[str, Any]:
    left = tree_flatten_array(actual).astype(np.float64)
    right = tree_flatten_array(reference).astype(np.float64)
    changed = (left >= 0.5) != (right >= 0.5)
    ambiguous = np.minimum(np.abs(left - 0.5), np.abs(right - 0.5)) <= ambiguity
    return {
        "changed": int(np.count_nonzero(changed)),
        "ambiguous_changes": int(np.count_nonzero(changed & ambiguous)),
        "nonambiguous_changes": int(np.count_nonzero(changed & ~ambiguous)),
        "ok": not bool(np.any(changed & ~ambiguous)),
    }


def normalization_control(
    params, source_params, eligible, probability_tolerance: dict[str, float]
) -> dict[str, Any]:
    max_sum_error = 0.0
    minimum_eligible = math.inf
    maximum_mean_error = 0.0
    ineligible_unchanged = True
    for logits, source, mask in zip(
        jax.tree_util.tree_leaves(params),
        jax.tree_util.tree_leaves(source_params),
        jax.tree_util.tree_leaves(eligible),
    ):
        p = np.asarray(probabilities(logits))
        current_mask = np.asarray(mask, dtype=bool)
        max_sum_error = max(
            max_sum_error, float(np.max(np.abs(np.sum(p, axis=-1) - 1)))
        )
        if np.any(current_mask):
            minimum_eligible = min(minimum_eligible, float(np.min(p[current_mask])))
        maximum_mean_error = max(
            maximum_mean_error,
            float(
                np.max(
                    np.abs(
                        np.asarray(logits).mean(axis=-1)
                        - np.asarray(source).mean(axis=-1)
                    )
                )
            ),
        )
        ineligible_unchanged &= bool(
            np.array_equal(
                np.asarray(logits)[~current_mask], np.asarray(source)[~current_mask]
            )
        )
    limit = probability_tolerance["atol"]
    return {
        "max_probability_sum_error": max_sum_error,
        "minimum_eligible_probability": (
            minimum_eligible if minimum_eligible < math.inf else None
        ),
        "max_logit_mean_error": maximum_mean_error,
        "ineligible_logits_unchanged": ineligible_unchanged,
        "ok": (
            max_sum_error <= limit and minimum_eligible > 0 and ineligible_unchanged
        ),
    }


def native_gate_changes(params, source_params) -> int:
    actual = gate_ids(params, "categorical", "native")
    reference = gate_ids(source_params, "categorical", "native")
    return int(
        sum(
            np.count_nonzero(np.asarray(a) != np.asarray(b))
            for a, b in zip(
                jax.tree_util.tree_leaves(actual),
                jax.tree_util.tree_leaves(reference),
            )
        )
    )


def eligible_response_coverage(source: PreparedSourceCase) -> dict[str, Any]:
    response = q_response_from_reused_gradient(source.params, source.h)
    total = 0.0
    eligible = 0.0
    gate_count = 0
    eligible_count = 0
    for value, mask in zip(
        jax.tree_util.tree_leaves(response),
        jax.tree_util.tree_leaves(source.eligible),
    ):
        squared = np.sum(np.square(np.asarray(value, dtype=np.float64)), axis=-1)
        current = np.asarray(mask, dtype=bool)
        total += float(np.sum(squared))
        eligible += float(np.sum(squared[current]))
        gate_count += current.size
        eligible_count += int(np.count_nonzero(current))
    return {
        "gate_count": gate_count,
        "eligible_gates": eligible_count,
        "eligible_gate_fraction": eligible_count / gate_count,
        "baseline_response_squared_norm": total,
        "eligible_response_squared_norm": eligible,
        "eligible_response_fraction": eligible / total if total else None,
    }


def _representatives(
    source: PreparedSourceCase,
    repetition_ids: tuple[int, ...] | list[int],
) -> list[tuple[str, int | None, Any, Any]]:
    rows = [("identity", None, source.params, None)]
    for repetition in repetition_ids:
        proposed = propose_source_tree(source, repetition)
        rows.extend(
            (
                ("uniform", repetition, proposed.uniform, proposed.operator),
                (
                    "direction_weighted",
                    repetition,
                    proposed.direction_weighted,
                    proposed.operator,
                ),
                (
                    "uniform_matched",
                    repetition,
                    proposed.uniform_matched,
                    proposed.operator,
                ),
                (
                    "direction_weighted_matched",
                    repetition,
                    proposed.direction_weighted_matched,
                    proposed.operator,
                ),
            )
        )
    return rows


def _proposal_arrays(arm: str, operator) -> tuple[Any, Any]:
    if arm.startswith("uniform"):
        direction_ids = operator.uniform_direction_ids
    else:
        direction_ids = operator.weighted_direction_ids
    if arm == "uniform":
        deltas = operator.uniform_deltas
    elif arm == "direction_weighted":
        deltas = operator.weighted_deltas
    elif arm == "uniform_matched":
        deltas = operator.uniform_matched_deltas
    elif arm == "direction_weighted_matched":
        deltas = operator.weighted_matched_deltas
    else:
        raise ValueError(f"arm has no proposal arrays: {arm}")
    return direction_ids, deltas


def analyze_representative(
    source: PreparedSourceCase,
    arm: str,
    repetition: int | None,
    params,
    operator,
    document: dict[str, Any],
    baseline_trajectory,
    baseline_outputs,
    saved_arrays: dict[str, Any],
) -> dict[str, Any]:
    tolerances = document["numerical"]
    q = effective_q(params)
    current_trajectory = trajectory_in_chunks(q, source.wires, source.probe_inputs[:4])
    outputs = visible_outputs(q, source.wires, source.probe_inputs[:4])
    loss, fresh_h = loss_and_q_gradient(
        q, source.wires, source.probe_inputs[:2], source.probe_target[:2]
    )
    reused_gradient = logit_gradient_from_q_gradient(params, source.h)
    fresh_gradient = full_logit_gradient(
        params, source.wires, source.probe_inputs[:2], source.probe_target[:2]
    )
    response = q_response_from_reused_gradient(params, source.h)
    shared_output_response = output_q_jvp(
        source.q, source.wires, source.probe_inputs[:4], response
    )
    actual_output_response = output_q_jvp(
        q, source.wires, source.probe_inputs[:4], response
    )

    q_check = comparison(
        tree_flatten_array(q),
        tree_flatten_array(source.q),
        **tolerances["effective_table"],
    )
    state_check = comparison(
        current_trajectory,
        baseline_trajectory,
        **tolerances["recurrent_states"],
    )
    output_check = comparison(
        outputs,
        baseline_outputs,
        **tolerances["recurrent_states"],
    )
    loss_check = comparison(loss, source.loss, **tolerances["loss"])
    h_check = comparison(
        tree_flatten_array(fresh_h),
        tree_flatten_array(source.h),
        **tolerances["state_jvp_and_q_gradient"],
    )
    gradient_check = comparison(
        tree_flatten_array(reused_gradient),
        tree_flatten_array(fresh_gradient),
        **tolerances["full_chain_rule"],
    )
    normalization = normalization_control(
        params,
        source.params,
        source.eligible,
        tolerances["probability_sum"],
    )
    rounding = common_rounding_control(
        q, source.q, tolerances["common_rounding_ambiguity_distance"]
    )
    invariance_ok = all(
        (
            q_check["ok"],
            state_check["ok"],
            output_check["ok"],
            loss_check["ok"],
            h_check["ok"],
            gradient_check["ok"],
            normalization["ok"],
            rounding["ok"],
        )
    )

    label = arm if repetition is None else f"{arm}_rep{repetition:02d}"
    flat_p = flatten_gate_tree(
        jax.tree_util.tree_map(probabilities, params), source.layout, value_width=16
    )
    flat_response = flatten_gate_tree(response, source.layout, value_width=4)
    saved_arrays[f"{label}_p"] = np.asarray(flat_p)
    saved_arrays[f"{label}_q_response"] = np.asarray(flat_response)
    saved_arrays[f"{label}_output_response_shared"] = np.asarray(shared_output_response)
    saved_arrays[f"{label}_output_response_actual"] = np.asarray(actual_output_response)
    proposal = None
    if operator is not None:
        direction_ids, deltas = _proposal_arrays(arm, operator)
        saved_arrays[f"{label}_direction_ids"] = np.asarray(direction_ids)
        saved_arrays[f"{label}_deltas"] = np.asarray(deltas)
        proposal = {
            "direction_ids_sha256": array_sha256(direction_ids),
            "deltas_sha256": array_sha256(deltas),
            "nonzero_moves": int(np.count_nonzero(np.asarray(deltas))),
            "probability_displacement_l2": float(
                2 * np.linalg.norm(np.asarray(deltas, dtype=np.float64))
            ),
            "fallback_counts": np.bincount(
                np.asarray(operator.fallback_codes, dtype=np.int64), minlength=4
            ).tolist(),
        }

    steps = []
    for eta in document["diagnostic_step"]["learning_rates"]:
        step = reused_h_sgd_step(params, source.h, jnp.asarray(eta, dtype=jnp.float64))
        q_next = effective_q(step.params)
        outputs_next = visible_outputs(q_next, source.wires, source.probe_inputs[:4])
        loss_next, _ = loss_and_q_gradient(
            q_next, source.wires, source.probe_inputs[:2], source.probe_target[:2]
        )
        q_delta = tree_subtract(q_next, q)
        predicted_q_delta = tree_scale(response, eta)
        q_residual = tree_subtract(q_delta, predicted_q_delta)
        output_delta = outputs_next - outputs
        predicted_output_delta = eta * actual_output_response
        output_residual = output_delta - predicted_output_delta
        q_delta_flat = tree_flatten_array(q_delta)
        predicted_q_flat = tree_flatten_array(predicted_q_delta)
        q_residual_flat = tree_flatten_array(q_residual)
        finite = all(
            np.all(np.isfinite(value))
            for value in (
                q_delta_flat,
                predicted_q_flat,
                q_residual_flat,
                np.asarray(output_delta),
                np.asarray(predicted_output_delta),
                np.asarray(output_residual),
                np.asarray(loss_next),
            )
        )
        steps.append(
            {
                "eta": eta,
                "status": "passed" if finite else "failed_nonfinite",
                "q_delta": scalar_metrics(q_delta_flat),
                "q_prediction": scalar_metrics(predicted_q_flat),
                "q_residual": scalar_metrics(q_residual_flat),
                "q_relative_residual": relative_residual(
                    q_residual_flat, q_delta_flat, predicted_q_flat
                ),
                "output_delta": scalar_metrics(output_delta),
                "output_prediction": scalar_metrics(predicted_output_delta),
                "output_residual": scalar_metrics(output_residual),
                "output_relative_residual": relative_residual(
                    output_residual, output_delta, predicted_output_delta
                ),
                "loss_before": float(loss),
                "loss_after": float(loss_next),
            }
        )
        saved_arrays[f"{label}_eta_{eta:g}_q_delta"] = q_delta_flat
        saved_arrays[f"{label}_eta_{eta:g}_output_delta"] = np.asarray(output_delta)

    status = (
        "passed"
        if invariance_ok and all(step["status"] == "passed" for step in steps)
        else "failed"
    )
    return {
        "arm": arm,
        "repetition": repetition,
        "status": status,
        "proposal": proposal,
        "invariance": {
            "normalization": normalization,
            "effective_table": q_check,
            "trajectory": state_check,
            "visible_outputs": output_check,
            "loss": loss_check,
            "q_gradient": h_check,
            "full_chain_rule": gradient_check,
            "common_rounding": rounding,
        },
        "native_gate_changes_from_source": native_gate_changes(params, source.params),
        "q_response": scalar_metrics(flat_response),
        "output_response": {
            "shared_loss_inputs": scalar_metrics(shared_output_response[:2]),
            "shared_additional_inputs": scalar_metrics(shared_output_response[2:]),
            "actual_loss_inputs": scalar_metrics(actual_output_response[:2]),
            "actual_additional_inputs": scalar_metrics(actual_output_response[2:]),
        },
        "steps": steps,
    }


def analyze_checkpoint_case(
    source: PreparedSourceCase,
    document: dict[str, Any],
    artifact_path: Path,
    repetition_ids: tuple[int, ...] | list[int] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    baseline_trajectory = trajectory_in_chunks(
        source.q, source.wires, source.probe_inputs[:4]
    )
    baseline_outputs = visible_outputs(source.q, source.wires, source.probe_inputs[:4])
    fp32_q = effective_truth_tables(source.source["params"], "categorical")
    fp32_outputs = batch_rollout_q(
        source.probe_inputs[:4].astype(jnp.float32),
        fp32_q,
        source.wires,
        False,
        20,
    )[..., 0]
    fp32_comparison = comparison(baseline_outputs, fp32_outputs, atol=1e-6, rtol=1e-5)
    saved_arrays = {
        "h0": np.asarray(flatten_gate_tree(source.h, source.layout, value_width=4)),
        "eligible": np.asarray(
            flatten_gate_tree(source.eligible, source.layout, value_width=None)
        ),
    }
    if repetition_ids is None:
        repetition_ids = document["preflight"]["repetition_ids"]
    representative_inputs = _representatives(source, repetition_ids)
    representatives = [
        analyze_representative(
            source,
            arm,
            repetition,
            params,
            operator,
            document,
            baseline_trajectory,
            baseline_outputs,
            saved_arrays,
        )
        for arm, repetition, params, operator in representative_inputs
    ]
    paired_operators = [
        operator for arm, _, _, operator in representative_inputs if arm == "uniform"
    ]
    amplitude_matches = [
        bool(
            np.array_equal(
                np.abs(np.asarray(operator.uniform_matched_deltas)),
                np.abs(np.asarray(operator.weighted_matched_deltas)),
            )
        )
        for operator in paired_operators
    ]
    case_controls = {
        "representative_count": len(representatives),
        "matched_probability_displacement_exact": all(amplitude_matches),
        "matched_pair_count": len(amplitude_matches),
        "ok": len(representatives) == 1 + 4 * len(repetition_ids)
        and len(amplitude_matches) == len(repetition_ids)
        and all(amplitude_matches),
    }
    random_draws = []
    for repetition in repetition_ids:
        key = case_key(
            source.source["metadata"]["seed"],
            source.source["saved_state"]["update_index"],
            repetition,
        )
        choice, amplitude = draw_uniform_arrays(key, EXPECTED_GATE_COUNT)
        random_draws.append(
            {
                "repetition": repetition,
                "key": np.asarray(key).tolist(),
                "choice_sha256": array_sha256(choice),
                "amplitude_sha256": array_sha256(amplitude),
            }
        )
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(artifact_path, **saved_arrays)
    source_unchanged = {
        "checkpoint": (
            sha256_file(source.source["checkpoint_path"])
            == source.source["checkpoint"]["sha256"]
        ),
        "wiring": (
            sha256_file(source.source["wiring_path"])
            == source.source["wiring"]["sha256"]
        ),
    }
    return {
        "seed": source.source["metadata"]["seed"],
        "condition": source.source["metadata"]["condition"],
        "update": source.source["saved_state"]["update_index"],
        "status": (
            "passed"
            if all(item["status"] == "passed" for item in representatives)
            and all(source_unchanged.values())
            and case_controls["ok"]
            else "failed"
        ),
        "source": {
            "run_id": source.source["run_id"],
            "checkpoint": source.source["checkpoint"],
            "wiring": source.source["wiring"],
            "metadata": source.source["metadata"],
            "saved_state": source.source["saved_state"],
        },
        "source_artifacts_unchanged": source_unchanged,
        "fp32_source_to_promoted_fp64_outputs": fp32_comparison,
        "eligible_response_coverage": eligible_response_coverage(source),
        "random_draws": random_draws,
        "case_controls": case_controls,
        "layout": layout_records(source.layout),
        "representatives": representatives,
        "artifact": {
            "path": str(artifact_path),
            "bytes": artifact_path.stat().st_size,
            "sha256": sha256_file(artifact_path),
        },
        "wall_seconds": time.perf_counter() - started,
    }


def synthetic_controls() -> dict[str, Any]:
    truth = ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1).astype(np.int8)
    affine = np.vstack((np.ones((1, 16), dtype=np.int8), truth.T))
    logits = np.sin(np.arange(64, dtype=np.float64).reshape(4, 16) * 0.17)
    h = np.cos(np.arange(16, dtype=np.float64).reshape(4, 4) * 0.23)
    eligible = np.array([True, True, False, True])
    choice = np.array([0.0, 0.17, 0.53, np.nextafter(1.0, 0.0)])
    amplitude = np.array([0.0, 0.31, 0.79, np.nextafter(1.0, 0.0)])
    compiled = jax.jit(paired_neutral_proposals)(
        jnp.asarray(logits),
        jnp.asarray(h),
        jnp.asarray(eligible),
        jnp.asarray(choice),
        jnp.asarray(amplitude),
    )
    reference = reference_proposals(logits, h, eligible, choice, amplitude)
    agreement = all(
        np.allclose(
            np.asarray(getattr(compiled, field)),
            reference[field],
            atol=2e-14,
            rtol=2e-13,
        )
        for field in compiled._fields
    )
    zero_rho = paired_neutral_proposals(
        jnp.asarray(logits),
        jnp.asarray(h),
        jnp.asarray(eligible),
        jnp.asarray(choice),
        jnp.asarray(amplitude),
        rho=0,
    )
    zero_identity = all(
        np.array_equal(np.asarray(getattr(zero_rho, field)), logits)
        for field in (
            "uniform_logits",
            "weighted_logits",
            "uniform_matched_logits",
            "weighted_matched_logits",
        )
    )
    gamma_zero_operator = paired_neutral_proposals(
        jnp.asarray(logits),
        jnp.asarray(h),
        jnp.asarray(eligible),
        jnp.asarray(choice),
        jnp.asarray(amplitude),
        weighted_gamma=0,
    )
    gamma_zero_matches_uniform = all(
        np.array_equal(
            np.asarray(getattr(gamma_zero_operator, weighted_field)),
            np.asarray(getattr(gamma_zero_operator, uniform_field)),
        )
        for weighted_field, uniform_field in (
            ("weighted_direction_ids", "uniform_direction_ids"),
            ("weighted_deltas", "uniform_deltas"),
            ("weighted_logits", "uniform_logits"),
        )
    )
    p = jax.nn.softmax(jnp.asarray(logits), axis=-1)
    gamma_zero, _, _ = direction_choice_probabilities(p, jnp.asarray(h), 0)
    ordinary_weighted, _, ordinary_fallback = direction_choice_probabilities(
        p, jnp.asarray(h), 0.75
    )
    tiny_weighted, _, tiny_fallback = direction_choice_probabilities(
        p, jnp.asarray(h) * 1e-300, 0.75
    )
    zero_probabilities, _, zero_fallback = direction_choice_probabilities(
        p, jnp.zeros_like(jnp.asarray(h)), 0.75
    )
    detached = jax.grad(
        lambda value: jnp.sum(
            paired_neutral_proposals(
                value,
                jnp.asarray(h),
                jnp.asarray(eligible),
                jnp.asarray(choice),
                jnp.asarray(amplitude),
            ).weighted_logits
        )
    )(jnp.asarray(logits))
    source_p = np.asarray(p)
    source_q = source_p @ truth
    neutral_and_feasible = True
    for field in (
        "uniform_logits",
        "weighted_logits",
        "uniform_matched_logits",
        "weighted_matched_logits",
    ):
        moved_p = np.asarray(jax.nn.softmax(getattr(compiled, field), axis=-1))
        neutral_and_feasible &= bool(np.all(moved_p[eligible] > 0))
        neutral_and_feasible &= bool(
            np.allclose(moved_p @ truth, source_q, atol=1e-12, rtol=1e-10)
        )

    spins = 2 * truth.astype(np.float64) - 1
    example_responses = []
    for correlation in (0.5, -0.5):
        example_p = (1 + correlation * spins[:, 0] * spins[:, 1]) / 16
        q = example_p @ truth
        centered = truth - q
        jacobian = centered.T * example_p
        example_responses.append(-(jacobian @ jacobian.T) @ np.array([1.0, 0, 0, 0]))
    first, second = example_responses
    fixture_angle = float(
        np.degrees(
            np.arccos(
                np.clip(
                    np.dot(first, second)
                    / (np.linalg.norm(first) * np.linalg.norm(second)),
                    -1,
                    1,
                )
            )
        )
    )

    uniform_p = np.full(16, 1 / 16, dtype=np.float64)
    direction_h = np.array([1.0, 0, 0, 0])

    def unit_response(gate_p: np.ndarray) -> np.ndarray:
        q = gate_p @ truth
        centered = truth - q
        jacobian = centered.T * gate_p
        response = -(jacobian @ jacobian.T) @ direction_h
        return response / np.linalg.norm(response)

    epsilon = 1e-6
    derivative_norms = np.asarray(
        [
            np.sum(
                (
                    (
                        unit_response(uniform_p + epsilon * direction)
                        - unit_response(uniform_p - epsilon * direction)
                    )
                    / (2 * epsilon)
                )
                ** 2
            )
            for direction in DIRECTIONS_NP
        ]
    )
    expected_weighted = 0.25 / 24 + 0.75 * derivative_norms / derivative_norms.sum()
    actual_weighted, _, _ = direction_choice_probabilities(
        jnp.asarray(uniform_p[None, :]),
        jnp.asarray(direction_h[None, :]),
        0.75,
    )
    ambiguous_tie = common_rounding_control(
        jnp.asarray([0.5 + 5e-11]), jnp.asarray([0.5 - 5e-11]), 1e-10
    )
    nonambiguous_tie = common_rounding_control(
        jnp.asarray([0.5 + 2e-10]), jnp.asarray([0.5 - 2e-10]), 1e-10
    )
    resume_contract = {
        "config_sha256": "config",
        "checkpoint_sha256": "checkpoint",
        "wiring_sha256": "wiring",
        "layout_sha256": "layout",
        "case_key": [1, 2],
        "choice_sha256": "choice",
        "amplitude_sha256": "amplitude",
    }
    resume_mismatches_rejected = True
    validate_resume_contract(resume_contract, dict(resume_contract))
    for key in resume_contract:
        changed = dict(resume_contract)
        changed[key] = "changed"
        try:
            validate_resume_contract(resume_contract, changed)
        except ValueError:
            continue
        resume_mismatches_rejected = False
        break
    checks = {
        "direction_count": DIRECTIONS_NP.shape == (24, 16),
        "integer_kernel": bool(np.all(affine @ DIRECTIONS_NP.T == 0)),
        "direction_norm_two": bool(np.all(np.sum(DIRECTIONS_NP**2, axis=1) == 4)),
        "direction_span_rank_eleven": bool(np.linalg.matrix_rank(DIRECTIONS_NP) == 11),
        "compiled_matches_numpy": agreement,
        "moves_feasible_and_neutral": neutral_and_feasible,
        "matched_displacement_exact": bool(
            np.array_equal(
                np.abs(np.asarray(compiled.uniform_matched_deltas)),
                np.abs(np.asarray(compiled.weighted_matched_deltas)),
            )
        ),
        "rho_zero_exact_identity": zero_identity,
        "gamma_zero_uniform": bool(np.allclose(gamma_zero, 1 / 24, atol=0, rtol=0)),
        "gamma_zero_reproduces_uniform_arm": gamma_zero_matches_uniform,
        "zero_gradient_uniform_fallback": bool(
            np.all(np.asarray(zero_fallback) == FALLBACK_ZERO_RESPONSE)
            and np.allclose(zero_probabilities, 1 / 24, atol=0, rtol=0)
        ),
        "tiny_gradient_scale_stable": bool(
            np.array_equal(ordinary_fallback, tiny_fallback)
            and np.allclose(tiny_weighted, ordinary_weighted, atol=2e-15, rtol=2e-14)
        ),
        "intervention_detached": bool(np.all(np.asarray(detached) == 0)),
        "equal_norm_fixture_angle": bool(np.isclose(fixture_angle, 77.31961650818019)),
        "score_derivative_finite_difference": bool(
            np.allclose(actual_weighted[0], expected_weighted, atol=2e-11, rtol=2e-10)
        ),
        "rounding_ties_classified": bool(
            ambiguous_tie["ok"]
            and ambiguous_tie["ambiguous_changes"] == 1
            and not nonambiguous_tie["ok"]
            and nonambiguous_tie["nonambiguous_changes"] == 1
        ),
        "resume_identity_mismatches_rejected": resume_mismatches_rejected,
    }
    return {
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "equal_norm_fixture_angle_degrees": fixture_angle,
    }


def random_draw_controls(document: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for seed in document["preflight"]["seeds"]:
        for update in document["preflight"]["checkpoint_updates"]:
            for repetition in document["preflight"]["repetition_ids"]:
                key = case_key(seed, update, repetition)
                choice, amplitude = draw_uniform_arrays(key, EXPECTED_GATE_COUNT)
                rows.append(
                    {
                        "seed": seed,
                        "update": update,
                        "repetition": repetition,
                        "key": np.asarray(key).tolist(),
                        "choice_sha256": array_sha256(choice),
                        "amplitude_sha256": array_sha256(amplitude),
                    }
                )
    serialized_rows = json.loads(json.dumps(rows))
    reversed_rows = []
    for row in reversed(serialized_rows):
        key = case_key(row["seed"], row["update"], row["repetition"])
        choice, amplitude = draw_uniform_arrays(key, EXPECTED_GATE_COUNT)
        reversed_rows.append(
            row["choice_sha256"] == array_sha256(choice)
            and row["amplitude_sha256"] == array_sha256(amplitude)
        )
    unique = len(
        {(row["choice_sha256"], row["amplitude_sha256"]) for row in rows}
    ) == len(rows)
    return {
        "status": "passed" if all(reversed_rows) and unique else "failed",
        "schedule_independent": all(reversed_rows),
        "serialization_round_trip": serialized_rows == rows,
        "logical_draws_unique": unique,
        "history_not_folded_in": True,
        "draws": rows,
    }


def operator_transfer_trace(
    source: PreparedSourceCase, output_path: Path
) -> dict[str, Any]:
    flat_logits = flatten_gate_tree(source.params, source.layout, value_width=16)
    flat_h = flatten_gate_tree(source.h, source.layout, value_width=4)
    flat_mask = flatten_gate_tree(source.eligible, source.layout, value_width=None)
    choice, amplitude = draw_uniform_arrays(case_key(0, 0, 0), EXPECTED_GATE_COUNT)
    traced = jax.make_jaxpr(paired_neutral_proposals)(
        flat_logits, flat_h, flat_mask, choice, amplitude
    )
    text = str(traced)
    output_path.write_text(text)
    forbidden = ("host_callback", "io_callback", "pure_callback")
    found = [name for name in forbidden if name in text]
    return {
        "status": "passed" if not found else "failed",
        "method": "jaxpr_forbidden_host_callback_scan",
        "forbidden_primitives_found": found,
        "trace": {
            "path": str(output_path),
            "bytes": output_path.stat().st_size,
            "sha256": sha256_file(output_path),
        },
    }


def code_provenance(repository_root: Path) -> dict[str, Any]:
    result = git_metadata(repository_root)
    result["implementation_sources"] = {
        relative: {
            "bytes": (repository_root / relative).stat().st_size,
            "sha256": sha256_file(repository_root / relative),
        }
        for relative in (
            "recurrent_circuit_learning/r005.py",
            "recurrent_circuit_learning/r005_reference.py",
            "recurrent_circuit_learning/r005_runner.py",
            "recurrent_circuit_learning/r005_preflight.py",
            "recurrent_circuit_learning/r005_formal.py",
            "recurrent_circuit_learning/r005_analysis.py",
            "scripts/r005.py",
        )
        if (repository_root / relative).exists()
    }
    return result


def summary_markdown(run_id: str, status: str, cases: list[dict[str, Any]]) -> str:
    representatives = [item for case in cases for item in case["representatives"]]
    fp32_passed = sum(
        case["fp32_source_to_promoted_fp64_outputs"]["ok"] for case in cases
    )
    fp32_max_error = max(
        case["fp32_source_to_promoted_fp64_outputs"]["max_abs_error"] for case in cases
    )
    return f"""# R005 focused preflight: {run_id}

Status: **{status}**.

This validates the frozen stochastic neutral-exploration mechanism on the six
seed-0 R002 checkpoints. It is not the formal R005 cohort, a training run, an
optimization result, or a GPU cost benchmark.

## Coverage

- Checkpoint cases: {len(cases)}/6
- Representatives: {len(representatives)}/54
- Independent diagnostic steps: {sum(len(item["steps"]) for item in representatives)}/108
- Passing representatives: {sum(item["status"] == "passed" for item in representatives)}/{len(representatives)}
- Original-FP32/promoted-FP64 comparisons within the recorded tolerance: {fp32_passed}/{len(cases)}
- Maximum original-FP32/promoted-FP64 visible-output difference: {fp32_max_error:.6g}

Per-representative invariance, fresh-gradient, response, and finite-step records
are in `cases.jsonl`; reconstructible arrays are stored in the corresponding
external artifact directory. The FP32 comparison is recorded separately and is
not a same-function FP64 invariance gate.
"""


def run_preflight(
    config_path: Path,
    run_id: str,
    repository_root: Path,
    artifact_root: Path,
    results_root: Path,
    lock_path: Path,
) -> dict[str, Any]:
    if not jax.config.x64_enabled:
        raise RuntimeError("R005 requires JAX_ENABLE_X64=1 before importing JAX")
    if jax.default_backend() != "gpu":
        raise RuntimeError(f"R005 preflight requires GPU, got {jax.default_backend()}")
    if jax.config.jax_threefry_partitionable:
        raise RuntimeError(
            "repository determinism requires jax_threefry_partitionable=false"
        )
    config_bytes = config_path.read_bytes()
    document = json.loads(config_bytes)
    validate_config_contract(document)
    label = f"R005_{run_id}"
    result_directory = results_root / label
    artifact_directory = artifact_root / label
    if result_directory.exists() or artifact_directory.exists():
        raise FileExistsError(
            f"R005 result or artifact directory already exists: {label}"
        )
    result_directory.mkdir(parents=True)
    artifact_directory.mkdir(parents=True)
    manifest = {
        "schema_version": 1,
        "experiment_id": "R005",
        "protocol_id": document["protocol_id"],
        "run_id": label,
        "kind": "focused_preflight",
        "status": "running",
        "started_at": utc_now(),
        "ended_at": None,
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "code": code_provenance(repository_root),
        "environment": runtime_metadata(lock_path),
        "source_protocol": validate_r003_source_protocol(repository_root, document),
        "logical_counts": {
            "checkpoint_cases": 0,
            "representatives": 0,
            "steps": 0,
        },
        "failure_reason": None,
    }
    write_json(result_directory / "manifest.json", manifest)
    write_json(result_directory / "failure_ledger.json", [])
    started = time.perf_counter()
    cases = []
    try:
        sources = [
            prepare_source_case(
                repository_root,
                artifact_root,
                document,
                condition,
                seed,
                update,
            )
            for seed in document["preflight"]["seeds"]
            for condition in document["preflight"]["conditions"]
            for update in document["preflight"]["checkpoint_updates"]
        ]
        if len(sources) != document["preflight"]["expected_checkpoint_cases"]:
            raise ValueError("preflight checkpoint count mismatch")
        probe_path = sources[0].probe_path
        manifest["probe"] = {
            "path": str(probe_path),
            "bytes": probe_path.stat().st_size,
            "sha256": sha256_file(probe_path),
        }
        manifest["source_ledger"] = {
            "checkpoint_references": len(sources),
            "wiring_references": len({source.source["run_id"] for source in sources}),
            "cases": [
                {
                    "run_id": source.source["run_id"],
                    "update": source.source["saved_state"]["update_index"],
                    "checkpoint": source.source["checkpoint"],
                    "wiring": source.source["wiring"],
                }
                for source in sources
            ],
        }
        write_json(result_directory / "manifest.json", manifest)
        synthetic = synthetic_controls()
        randomness = random_draw_controls(document)
        transfer = operator_transfer_trace(
            sources[0], result_directory / "operator_jaxpr.txt"
        )
        cases_path = result_directory / "cases.jsonl"
        with cases_path.open("w") as handle:
            for source in sources:
                seed = source.source["metadata"]["seed"]
                condition = source.source["metadata"]["condition"]
                update = source.source["saved_state"]["update_index"]
                print(
                    f"PREFLIGHT seed={seed} condition={condition} update={update}",
                    flush=True,
                )
                case = analyze_checkpoint_case(
                    source,
                    document,
                    artifact_directory
                    / f"case_seed{seed:02d}_{condition}_update{update:03d}.npz",
                )
                cases.append(case)
                handle.write(json.dumps(case, sort_keys=True) + "\n")
                handle.flush()
        representatives = [
            representative
            for case in cases
            for representative in case["representatives"]
        ]
        steps = [step for item in representatives for step in item["steps"]]
        counts = {
            "checkpoint_cases": len(cases),
            "representatives": len(representatives),
            "steps": len(steps),
        }
        expected_counts = {
            "checkpoint_cases": document["preflight"]["expected_checkpoint_cases"],
            "representatives": document["preflight"]["expected_representative_cases"],
            "steps": document["preflight"]["expected_step_cases"],
        }
        status = (
            "passed"
            if counts == expected_counts
            and synthetic["status"] == "passed"
            and randomness["status"] == "passed"
            and transfer["status"] == "passed"
            and all(case["status"] == "passed" for case in cases)
            else "failed"
        )
        validation = {
            "schema_version": 1,
            "status": status,
            "config_sha256": manifest["config_sha256"],
            "counts": counts,
            "expected_counts": expected_counts,
            "synthetic_controls": synthetic,
            "randomness_controls": randomness,
            "device_transfer_control": transfer,
            "fp32_source_comparison": {
                "role": "separate_measurement_not_FP64_invariance_status_gate",
                "within_recorded_tolerance": sum(
                    case["fp32_source_to_promoted_fp64_outputs"]["ok"] for case in cases
                ),
                "case_count": len(cases),
                "outside_recorded_tolerance": [
                    {
                        "seed": case["seed"],
                        "condition": case["condition"],
                        "update": case["update"],
                        "max_abs_error": case["fp32_source_to_promoted_fp64_outputs"][
                            "max_abs_error"
                        ],
                    }
                    for case in cases
                    if not case["fp32_source_to_promoted_fp64_outputs"]["ok"]
                ],
            },
            "failed_cases": [
                {
                    "seed": case["seed"],
                    "condition": case["condition"],
                    "update": case["update"],
                }
                for case in cases
                if case["status"] != "passed"
            ],
        }
        write_json(result_directory / "validation.json", validation)
        analysis = {
            "schema_version": 1,
            "kind": "preflight_control_aggregate_not_scientific_analysis",
            "status": status,
            "counts": counts,
            "passing_representatives": sum(
                item["status"] == "passed" for item in representatives
            ),
            "passing_steps": sum(step["status"] == "passed" for step in steps),
            "fp32_source_comparisons_within_recorded_tolerance": sum(
                case["fp32_source_to_promoted_fp64_outputs"]["ok"] for case in cases
            ),
            "fp32_source_comparison_case_count": len(cases),
        }
        write_json(result_directory / "analysis.json", analysis)
        (result_directory / "summary.md").write_text(
            summary_markdown(label, status, cases)
        )
        manifest["status"] = status
        manifest["ended_at"] = utc_now()
        manifest["wall_seconds"] = time.perf_counter() - started
        manifest["logical_counts"] = counts
        manifest["case_artifacts"] = [case["artifact"] for case in cases]
        memory = jax.devices()[0].memory_stats() or {}
        manifest["device_memory"] = {
            key: int(value)
            for key, value in memory.items()
            if key in {"bytes_in_use", "peak_bytes_in_use", "bytes_limit"}
            and isinstance(value, (int, np.integer))
        }
        write_json(result_directory / "manifest.json", manifest)
        return {
            "status": status,
            "run_id": label,
            "result_directory": str(result_directory),
            "artifact_directory": str(artifact_directory),
        }
    except BaseException as error:
        failure = {
            "at": utc_now(),
            "error": f"{type(error).__name__}: {error}",
        }
        write_json(result_directory / "failure_ledger.json", [failure])
        manifest["status"] = "failed"
        manifest["ended_at"] = utc_now()
        manifest["wall_seconds"] = time.perf_counter() - started
        manifest["failure_reason"] = failure["error"]
        write_json(result_directory / "manifest.json", manifest)
        raise
