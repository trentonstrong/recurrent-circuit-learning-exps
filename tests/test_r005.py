from __future__ import annotations

import json
from pathlib import Path

import jax
import numpy as np
import pytest

if not jax.config.x64_enabled:
    pytest.skip(
        "R005 numerical controls require JAX_ENABLE_X64=1", allow_module_level=True
    )

import jax.numpy as jnp

from recurrent_circuit_learning.r005 import (
    DIRECTIONS_NP,
    FALLBACK_NONE,
    FALLBACK_NONFINITE,
    FALLBACK_ZERO_RESPONSE,
    case_key,
    direction_choice_probabilities,
    draw_uniform_arrays,
    effective_q,
    paired_neutral_proposals,
    validate_config_contract,
)
from recurrent_circuit_learning.r005_analysis import (
    analyze_case,
    direction_statistics,
    paired_bootstrap,
    representative_geometry,
)
from recurrent_circuit_learning.r005_preflight import (
    operator_transfer_trace,
    random_draw_controls,
    synthetic_controls,
    validate_resume_contract,
)
from recurrent_circuit_learning.r005_reference import (
    paired_neutral_proposals as reference_paired_neutral_proposals,
)
from recurrent_circuit_learning.r005_runner import (
    EXPECTED_GATE_COUNT,
    canonical_gate_layout,
    flatten_gate_tree,
    full_logit_gradient,
    layout_records,
    logit_gradient_from_q_gradient,
    prepare_source_case,
    propose_source_tree,
    reused_h_sgd_step,
    unflatten_gate_tree,
    validate_r003_source_protocol,
)

ROOT = Path(__file__).parents[1]
CONFIG_PATH = ROOT / "configs/experiments/r005_stochastic_neutral_exploration_v1.json"


def test_r005_config_is_the_frozen_v1_protocol() -> None:
    document = json.loads(CONFIG_PATH.read_text())
    validate_config_contract(document)
    changed = json.loads(CONFIG_PATH.read_text())
    changed["intervention"]["rho"] = 0.2
    with pytest.raises(ValueError, match="rho"):
        validate_config_contract(changed)


def test_direction_library_is_the_ordered_rank_eleven_kernel() -> None:
    truth_tables = ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1).astype(
        np.int8
    )
    affine_map = np.vstack((np.ones((1, 16), dtype=np.int8), truth_tables.T))
    assert DIRECTIONS_NP.shape == (24, 16)
    np.testing.assert_array_equal(affine_map @ DIRECTIONS_NP.T, 0)
    np.testing.assert_array_equal(np.sum(DIRECTIONS_NP * DIRECTIONS_NP, axis=1), 4)
    assert np.linalg.matrix_rank(DIRECTIONS_NP) == 11
    np.testing.assert_array_equal(
        DIRECTIONS_NP[0],
        [1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, 1, 0, 0, 0],
    )


def _fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    logits = np.sin(np.arange(64, dtype=np.float64).reshape(4, 16) * 0.17)
    h = np.cos(np.arange(16, dtype=np.float64).reshape(4, 4) * 0.23)
    eligible = np.array([True, True, False, True])
    choice = np.array([0.0, 0.17, 0.53, np.nextafter(1.0, 0.0)])
    amplitude = np.array([0.0, 0.31, 0.79, np.nextafter(1.0, 0.0)])
    return logits, h, eligible, choice, amplitude


def test_compiled_operator_matches_numpy_reference_and_preserves_q() -> None:
    logits, h, eligible, choice, amplitude = _fixture()
    compiled = jax.jit(paired_neutral_proposals)(
        jnp.asarray(logits),
        jnp.asarray(h),
        jnp.asarray(eligible),
        jnp.asarray(choice),
        jnp.asarray(amplitude),
    )
    reference = reference_paired_neutral_proposals(
        logits, h, eligible, choice, amplitude
    )
    for field in compiled._fields:
        np.testing.assert_allclose(
            np.asarray(getattr(compiled, field)),
            reference[field],
            atol=2e-14,
            rtol=2e-13,
        )
    source_q = np.asarray(effective_q(jnp.asarray(logits)))
    for field in (
        "uniform_logits",
        "weighted_logits",
        "uniform_matched_logits",
        "weighted_matched_logits",
    ):
        np.testing.assert_allclose(
            effective_q(getattr(compiled, field)), source_q, atol=1e-12, rtol=1e-10
        )
        np.testing.assert_array_equal(
            np.asarray(getattr(compiled, field))[2], logits[2]
        )


def test_moves_are_feasible_and_matched_probability_displacements_are_equal() -> None:
    logits, h, eligible, choice, amplitude = _fixture()
    proposals = paired_neutral_proposals(
        jnp.asarray(logits),
        jnp.asarray(h),
        jnp.asarray(eligible),
        jnp.asarray(choice),
        jnp.asarray(amplitude),
    )
    source_p = np.asarray(jax.nn.softmax(jnp.asarray(logits), axis=-1))
    for ids, deltas in (
        (proposals.uniform_direction_ids, proposals.uniform_deltas),
        (proposals.weighted_direction_ids, proposals.weighted_deltas),
    ):
        moved = source_p + np.asarray(deltas)[:, None] * DIRECTIONS_NP[np.asarray(ids)]
        assert np.all(moved[eligible] > 0)
        np.testing.assert_allclose(np.sum(moved, axis=-1), 1, atol=2e-16)
    uniform_displacement = 2 * np.abs(np.asarray(proposals.uniform_matched_deltas))
    weighted_displacement = 2 * np.abs(np.asarray(proposals.weighted_matched_deltas))
    np.testing.assert_allclose(
        uniform_displacement, weighted_displacement, atol=0, rtol=0
    )


def test_zero_rho_is_exact_identity_and_zero_response_falls_back_to_uniform() -> None:
    logits, h, eligible, choice, amplitude = _fixture()
    proposals = paired_neutral_proposals(
        jnp.asarray(logits),
        jnp.asarray(h),
        jnp.asarray(eligible),
        jnp.asarray(choice),
        jnp.asarray(amplitude),
        rho=0.0,
    )
    for field in (
        "uniform_logits",
        "weighted_logits",
        "uniform_matched_logits",
        "weighted_matched_logits",
    ):
        np.testing.assert_array_equal(np.asarray(getattr(proposals, field)), logits)

    p = jax.nn.softmax(jnp.asarray(logits), axis=-1)
    probabilities, _, fallback = direction_choice_probabilities(
        p, jnp.zeros_like(jnp.asarray(h)), 0.75
    )
    np.testing.assert_array_equal(fallback, FALLBACK_ZERO_RESPONSE)
    np.testing.assert_allclose(probabilities, 1 / 24, atol=0, rtol=0)


def test_gamma_zero_is_uniform_and_case_randomness_is_reproducible() -> None:
    logits, h, _, _, _ = _fixture()
    p = jax.nn.softmax(jnp.asarray(logits), axis=-1)
    probabilities, _, fallback = direction_choice_probabilities(p, jnp.asarray(h), 0.0)
    np.testing.assert_array_equal(fallback, FALLBACK_NONE)
    np.testing.assert_allclose(probabilities, 1 / 24, atol=0, rtol=0)

    key = case_key(7, 250, 3)
    choice_a, amplitude_a = draw_uniform_arrays(key, 3040)
    choice_b, amplitude_b = draw_uniform_arrays(case_key(7, 250, 3), 3040)
    np.testing.assert_array_equal(choice_a, choice_b)
    np.testing.assert_array_equal(amplitude_a, amplitude_b)
    assert not np.array_equal(choice_a, amplitude_a)
    assert not np.array_equal(key, case_key(7, 250, 4))


def test_weighted_scores_match_finite_differences_of_unit_response() -> None:
    p = np.full(16, 1 / 16, dtype=np.float64)
    h = np.array([1.0, 0.0, 0.0, 0.0])

    def unit_response(gate_p: np.ndarray) -> np.ndarray:
        truth_tables = ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1).astype(
            np.float64
        )
        q = gate_p @ truth_tables
        jacobian = (truth_tables - q).T * gate_p
        response = -(jacobian @ jacobian.T) @ h
        return response / np.linalg.norm(response)

    epsilon = 1e-6
    derivative_norms = np.array(
        [
            np.sum(
                (
                    (
                        unit_response(p + epsilon * direction)
                        - unit_response(p - epsilon * direction)
                    )
                    / (2 * epsilon)
                )
                ** 2
            )
            for direction in DIRECTIONS_NP
        ]
    )
    # Uniform p gives the same proposal second moment to all directions.
    expected = 0.25 / 24 + 0.75 * derivative_norms / derivative_norms.sum()
    actual, _, fallback = direction_choice_probabilities(
        jnp.asarray(p[None, :]), jnp.asarray(h[None, :]), 0.75
    )
    assert int(fallback[0]) == FALLBACK_NONE
    np.testing.assert_allclose(actual[0], expected, atol=2e-11, rtol=2e-10)


def test_tiny_gradient_is_scale_stable_and_invalid_inputs_are_masked() -> None:
    logits, h, _, _, _ = _fixture()
    p = jax.nn.softmax(jnp.asarray(logits), axis=-1)
    ordinary, _, ordinary_fallback = direction_choice_probabilities(
        p, jnp.asarray(h), 0.75
    )
    tiny, _, tiny_fallback = direction_choice_probabilities(
        p, jnp.asarray(h) * 1e-300, 0.75
    )
    np.testing.assert_array_equal(ordinary_fallback, FALLBACK_NONE)
    np.testing.assert_array_equal(tiny_fallback, FALLBACK_NONE)
    np.testing.assert_allclose(tiny, ordinary, atol=2e-15, rtol=2e-14)

    invalid_p = np.asarray(p).copy()
    invalid_p[0, 0] = np.nan
    invalid, _, invalid_fallback = direction_choice_probabilities(
        jnp.asarray(invalid_p), jnp.asarray(h), 0.75
    )
    assert int(invalid_fallback[0]) == FALLBACK_NONFINITE
    np.testing.assert_allclose(invalid[0], 1 / 24, atol=0, rtol=0)

    boundary_logits = jnp.full((1, 16), -1000.0).at[0, 0].set(0)
    boundary = paired_neutral_proposals(
        boundary_logits,
        jnp.ones((1, 4)),
        jnp.array([False]),
        jnp.array([0.5]),
        jnp.array([0.5]),
    )
    for field in (
        "uniform_logits",
        "weighted_logits",
        "uniform_matched_logits",
        "weighted_matched_logits",
    ):
        value = np.asarray(getattr(boundary, field))
        assert np.all(np.isfinite(value))
        np.testing.assert_array_equal(value, boundary_logits)


def test_intervention_is_detached_from_source_logits() -> None:
    logits, h, eligible, choice, amplitude = _fixture()

    def moved_sum(source_logits: jax.Array) -> jax.Array:
        proposals = paired_neutral_proposals(
            source_logits,
            jnp.asarray(h),
            jnp.asarray(eligible),
            jnp.asarray(choice),
            jnp.asarray(amplitude),
        )
        return jnp.sum(proposals.weighted_logits)

    np.testing.assert_array_equal(jax.grad(moved_sum)(jnp.asarray(logits)), 0)


@pytest.fixture(scope="module")
def prepared_source():
    document = json.loads(CONFIG_PATH.read_text())
    return prepare_source_case(
        ROOT,
        ROOT / "artifacts",
        document,
        "categorical_reference_decay",
        0,
        250,
    )


def test_r003_source_protocol_and_real_checkpoint_are_verified(prepared_source) -> None:
    document = json.loads(CONFIG_PATH.read_text())
    identity = validate_r003_source_protocol(ROOT, document)
    assert identity["path"] == "configs/experiments/r003_same_function_v1.json"
    assert identity["git_blob"] == "02ac8b60c67c965f35b9f821387aeed6f6809a6a"
    assert identity["reference_commit"] == ("35bea6cf9a84d2ca267bd1d83d8430b81f4f7acb")
    assert all(item["matches_pin"] for item in identity["inherited_files"].values())
    assert prepared_source.source["metadata"]["seed"] == 0
    assert prepared_source.source["metadata"]["condition"] == (
        "categorical_reference_decay"
    )
    assert prepared_source.source["saved_state"]["update_index"] == 250
    assert np.isfinite(np.asarray(prepared_source.loss))


def test_canonical_layout_round_trips_real_3040_gate_tree(prepared_source) -> None:
    layout = canonical_gate_layout(prepared_source.params)
    records = layout_records(layout)
    assert layout == prepared_source.layout
    assert records[0] == {
        "network": "perceive",
        "layer": 0,
        "path": "perceive/0",
        "gate_shape": [16, 8],
        "start": 0,
        "stop": 128,
    }
    assert records[-1]["network"] == "update"
    assert records[-1]["stop"] == EXPECTED_GATE_COUNT

    flat = flatten_gate_tree(prepared_source.params, layout, value_width=16)
    assert flat.shape == (EXPECTED_GATE_COUNT, 16)
    restored = unflatten_gate_tree(flat, layout, value_width=16)
    for actual, expected in zip(
        jax.tree_util.tree_leaves(restored),
        jax.tree_util.tree_leaves(prepared_source.params),
    ):
        np.testing.assert_array_equal(actual, expected)

    flat_h = flatten_gate_tree(prepared_source.h, layout, value_width=4)
    flat_mask = flatten_gate_tree(prepared_source.eligible, layout, value_width=None)
    assert flat_h.shape == (EXPECTED_GATE_COUNT, 4)
    assert flat_mask.shape == (EXPECTED_GATE_COUNT,)
    assert flat_mask.dtype == jnp.bool_


def test_reused_h_step_matches_fresh_autodiff_on_real_neutral_move(
    prepared_source,
) -> None:
    proposals = propose_source_tree(prepared_source, repetition_id=0)
    representative = proposals.direction_weighted

    source_q = flatten_gate_tree(
        prepared_source.q, prepared_source.layout, value_width=4
    )
    representative_q = flatten_gate_tree(
        jax.tree_util.tree_map(effective_q, representative),
        prepared_source.layout,
        value_width=4,
    )
    np.testing.assert_allclose(representative_q, source_q, atol=1e-12, rtol=1e-10)

    reused = logit_gradient_from_q_gradient(representative, prepared_source.h)
    fresh = full_logit_gradient(
        representative,
        prepared_source.wires,
        prepared_source.probe_inputs[:2],
        prepared_source.probe_target[:2],
    )
    reused_flat = flatten_gate_tree(reused, prepared_source.layout, value_width=16)
    fresh_flat = flatten_gate_tree(fresh, prepared_source.layout, value_width=16)
    np.testing.assert_allclose(reused_flat, fresh_flat, atol=1e-9, rtol=1e-6)

    large = reused_h_sgd_step(representative, prepared_source.h, jnp.asarray(0.001))
    small = reused_h_sgd_step(representative, prepared_source.h, jnp.asarray(0.0001))
    representative_flat = flatten_gate_tree(
        representative, prepared_source.layout, value_width=16
    )
    large_flat = flatten_gate_tree(large.params, prepared_source.layout, value_width=16)
    small_flat = flatten_gate_tree(small.params, prepared_source.layout, value_width=16)
    np.testing.assert_allclose(
        large_flat - representative_flat,
        -0.001 * reused_flat,
        atol=2e-15,
        rtol=2e-13,
    )
    np.testing.assert_allclose(
        small_flat - representative_flat,
        -0.0001 * reused_flat,
        atol=2e-15,
        rtol=2e-12,
    )


def test_formal_preflight_synthetic_and_random_controls() -> None:
    synthetic = synthetic_controls()
    assert synthetic["status"] == "passed"
    assert all(synthetic["checks"].values())
    document = json.loads(CONFIG_PATH.read_text())
    randomness = random_draw_controls(document)
    assert randomness["status"] == "passed"
    assert randomness["schedule_independent"]
    assert randomness["serialization_round_trip"]
    assert randomness["logical_draws_unique"]


def test_operator_transfer_trace_has_no_host_callback(
    tmp_path: Path, prepared_source
) -> None:
    report = operator_transfer_trace(prepared_source, tmp_path / "operator_jaxpr.txt")
    assert report["status"] == "passed"
    assert report["forbidden_primitives_found"] == []
    assert report["trace"]["bytes"] > 0


def test_resume_contract_rejects_every_frozen_identity_mismatch() -> None:
    contract = {
        "config_sha256": "config",
        "checkpoint_sha256": "checkpoint",
        "wiring_sha256": "wiring",
        "layout_sha256": "layout",
        "case_key": [1, 2],
        "choice_sha256": "choice",
        "amplitude_sha256": "amplitude",
    }
    validate_resume_contract(contract, dict(contract))
    for key in contract:
        changed = dict(contract)
        changed[key] = "changed"
        with pytest.raises(ValueError, match=key):
            validate_resume_contract(contract, changed)


def test_direction_statistics_separate_spread_and_drift() -> None:
    identity = np.array([1.0, 0.0, 0.0])
    responses = [
        np.array([1.0, 1.0, 0.0]),
        np.array([1.0, -1.0, 0.0]),
    ]
    result = direction_statistics(responses, identity)
    assert result["scheduled"] == 2
    assert result["resolved"] == 2
    assert result["trace_unbiased_covariance"] == pytest.approx(1.0)
    assert result["mean_drift_squared"] == pytest.approx((1 / np.sqrt(2) - 1) ** 2)
    assert result["sample_decomposition_residual"] == pytest.approx(0, abs=1e-15)


def test_direction_statistics_retains_undefined_norms() -> None:
    result = direction_statistics(
        [np.array([1.0, 0.0]), np.array([0.0, 0.0])],
        np.array([1.0, 0.0]),
    )
    assert result["resolved"] == 1
    assert result["undefined_reasons"] == {"zero_norm": 1}
    assert result["trace_unbiased_covariance"] is None


def test_paired_bootstrap_uses_training_seed_as_the_unit() -> None:
    rows = np.tile(np.arange(16, dtype=np.int64), (100_000, 1))
    values = list(np.arange(16, dtype=np.float64))
    result = paired_bootstrap(values, rows)
    assert result["status"] == "complete_16_seed_interval"
    assert result["mean"] == pytest.approx(7.5)
    np.testing.assert_allclose(result["percentile_95_interval"], [7.5, 7.5])


def test_representative_geometry_reports_all_matrix_and_walsh_coordinates() -> None:
    p = np.full((3, 16), 1 / 16, dtype=np.float64)
    q_response = np.arange(12, dtype=np.float64).reshape(3, 4) + 1
    result = representative_geometry(p, q_response, p, q_response)
    assert len(result["matrix_eigenvalues_gate_mean"]) == 4
    assert len(result["trace_normalized_matrix_eigenvalues_gate_mean"]) == 4
    assert len(result["walsh_moment_labels"]) == 11
    assert len(result["walsh_moments_gate_mean"]) == 11
    assert len(result["connected_correlator_labels"]) == 6
    assert len(result["connected_correlators_gate_mean"]) == 6
    assert result["probability_displacement_l2"] == 0
    assert result["q_response_displacement_l2"] == 0


def test_offline_case_analysis_requires_all_matched_draws(tmp_path: Path) -> None:
    arrays = {}
    representatives = []
    p = np.full((3, 16), 1 / 16, dtype=np.float64)
    q_response = np.arange(12, dtype=np.float64).reshape(3, 4) + 1
    output = np.arange(64, dtype=np.float64).reshape(4, 4, 4) + 1
    for arm in (
        "identity",
        "uniform",
        "direction_weighted",
        "uniform_matched",
        "direction_weighted_matched",
    ):
        repetitions = [None] if arm == "identity" else list(range(16))
        for repetition in repetitions:
            label = arm if repetition is None else f"{arm}_rep{repetition:02d}"
            arrays[f"{label}_p"] = p
            arrays[f"{label}_q_response"] = q_response
            arrays[f"{label}_output_response_shared"] = output
            representatives.append(
                {
                    "arm": arm,
                    "repetition": repetition,
                    "status": (
                        "failed"
                        if arm == "uniform_matched" and repetition == 15
                        else "passed"
                    ),
                }
            )
    artifact = tmp_path / "case.npz"
    np.savez_compressed(artifact, **arrays)
    result = analyze_case(
        {
            "artifact": {"path": str(artifact)},
            "representatives": representatives,
            "seed": 0,
            "condition": "categorical_reference_decay",
            "update": 250,
            "status": "failed",
            "source_artifacts_unchanged": {"checkpoint": True, "wiring": True},
            "eligible_response_coverage": {},
        }
    )
    uniform = result["arms"]["uniform_matched"]["output_additional"]
    assert uniform["scheduled"] == 16
    assert uniform["invalid"] == 1
    assert uniform["trace_unbiased_covariance"] is None
    assert result["primary_delta_v"] is None
