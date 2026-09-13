"""R005 stochastic exploration within categorical same-function fibers.

The functions in this module operate on flattened shared LUT2 gates.  Source
loading, recurrent differentiation, reporting, and the formal runner remain
outside this isolated operator.
"""

from __future__ import annotations

from itertools import combinations, product
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .r003 import T64, effective_q_from_logits, eligibility_mask, probabilities

ROOT_SEED = 20260912
DIRECTION_COUNT = 24
FALLBACK_NONE = 0
FALLBACK_ZERO_RESPONSE = 1
FALLBACK_ALL_ZERO_SCORE = 2
FALLBACK_NONFINITE = 3
FALLBACK_REASONS = {
    FALLBACK_NONE: None,
    FALLBACK_ZERO_RESPONSE: "zero_response",
    FALLBACK_ALL_ZERO_SCORE: "all_zero_score",
    FALLBACK_NONFINITE: "nonfinite",
}


def neutral_direction_library() -> np.ndarray:
    """Return the frozen 24 square-face directions in protocol order."""
    directions = []
    for varying in combinations(range(4), 2):
        fixed_positions = [position for position in range(4) if position not in varying]
        for fixed_bits in product((0, 1), repeat=2):
            direction = np.zeros(16, dtype=np.int8)
            for varying_bits in product((0, 1), repeat=2):
                truth_table = [0, 0, 0, 0]
                for position, bit in zip(fixed_positions, fixed_bits):
                    truth_table[position] = bit
                for position, bit in zip(varying, varying_bits):
                    truth_table[position] = bit
                gate_id = sum(
                    bit << (3 - position) for position, bit in enumerate(truth_table)
                )
                direction[gate_id] = 1 if varying_bits[0] == varying_bits[1] else -1
            directions.append(direction)
    return np.stack(directions)


DIRECTIONS_NP = neutral_direction_library()
DIRECTIONS = jnp.asarray(DIRECTIONS_NP, dtype=jnp.float64)


class NeutralProposals(NamedTuple):
    """Raw and amplitude-matched representatives from one paired draw."""

    uniform_logits: jax.Array
    weighted_logits: jax.Array
    uniform_matched_logits: jax.Array
    weighted_matched_logits: jax.Array
    uniform_direction_ids: jax.Array
    weighted_direction_ids: jax.Array
    uniform_deltas: jax.Array
    weighted_deltas: jax.Array
    uniform_matched_deltas: jax.Array
    weighted_matched_deltas: jax.Array
    weighted_choice_probabilities: jax.Array
    fallback_codes: jax.Array


def validate_config_contract(document: dict) -> None:
    """Reject changes to fields defining the frozen R005 v1 operator."""
    source = document.get("source", {})
    recipe = document.get("scientific_recipe", {})
    intervention = document.get("intervention", {})
    randomness = document.get("randomness", {})
    step = document.get("diagnostic_step", {})
    numerical = document.get("numerical", {})
    expected = {
        "schema_version": (document.get("schema_version"), 1),
        "kind": (
            document.get("kind"),
            "post_training_stochastic_mechanism_diagnostic",
        ),
        "experiment_id": (document.get("experiment_id"), "R005"),
        "protocol_id": (
            document.get("protocol_id"),
            "r005_stochastic_neutral_exploration_v1",
        ),
        "status": (document.get("status"), "specified_for_implementation"),
        "reference_commit": (
            source.get("reference_commit"),
            "35bea6cf9a84d2ca267bd1d83d8430b81f4f7acb",
        ),
        "parent_experiment": (source.get("parent_experiment"), "R002"),
        "parent_sweep": (source.get("parent_sweep"), "formal_attempt01"),
        "conditions": (
            source.get("conditions"),
            ["categorical_reference_decay", "categorical_no_decay"],
        ),
        "seeds": (source.get("seeds"), list(range(16))),
        "updates": (source.get("checkpoint_updates"), [0, 250, 500]),
        "checkpoint_format": (source.get("checkpoint_format_version"), 2),
        "source_resolution_protocol": (
            source.get("source_resolution_protocol"),
            "configs/experiments/r003_same_function_v1.json",
        ),
        "source_resolution_protocol_blob": (
            source.get("source_resolution_protocol_blob"),
            "02ac8b60c67c965f35b9f821387aeed6f6809a6a",
        ),
        "exclude_r003_parameters": (
            source.get("use_r003_modified_parameters"),
            False,
        ),
        "exclude_r004_parameters": (source.get("use_r004_parameters"), False),
        "gate_slots": (recipe.get("shared_gate_slots"), 3040),
        "truth_order": (recipe.get("truth_column_order"), ["00", "01", "10", "11"]),
        "direction_library": (
            intervention.get("direction_library"),
            "24_square_face_exchanges",
        ),
        "direction_order": (
            intervention.get("direction_order"),
            "lexicographic varying-position pair, then lexicographic fixed-position bits",
        ),
        "direction_norm": (intervention.get("direction_l2_norm"), 2),
        "kernel_rank": (intervention.get("expected_kernel_rank"), 11),
        "rho": (intervention.get("rho"), 0.1),
        "weighted_gamma": (intervention.get("weighted_gamma"), 0.75),
        "uniform_gamma": (intervention.get("uniform_gamma"), 0),
        "repetitions": (intervention.get("repetitions"), 16),
        "root_seed": (randomness.get("root_seed"), ROOT_SEED),
        "learning_rates": (step.get("learning_rates"), [0.001, 0.0001]),
        "dtype": (numerical.get("primary_dtype"), "float64"),
    }
    mismatches = {
        key: {"actual": actual, "expected": wanted}
        for key, (actual, wanted) in expected.items()
        if actual != wanted
    }
    if mismatches:
        raise ValueError(f"R005 config differs from frozen v1 protocol: {mismatches}")


def case_key(
    training_seed: int,
    checkpoint_update: int,
    repetition_id: int,
    *,
    root_seed: int = ROOT_SEED,
) -> jax.Array:
    """Derive a schedule- and history-independent key for a logical draw."""
    key = jax.random.PRNGKey(root_seed)
    for value in (training_seed, checkpoint_update, repetition_id):
        key = jax.random.fold_in(key, jnp.uint32(value))
    return key


def draw_uniform_arrays(key: jax.Array, gate_count: int) -> tuple[jax.Array, jax.Array]:
    """Draw independent direction-choice and interval uniforms in FP64."""
    choice_key, amplitude_key = jax.random.split(key)
    shape = (gate_count,)
    return (
        jax.random.uniform(choice_key, shape, dtype=jnp.float64),
        jax.random.uniform(amplitude_key, shape, dtype=jnp.float64),
    )


def proposal_bounds(p: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return ell and r for every direction of every gate."""
    expanded = p[..., None, :]
    infinity = jnp.asarray(jnp.inf, dtype=p.dtype)
    positive_min = jnp.min(jnp.where(DIRECTIONS > 0, expanded, infinity), axis=-1)
    negative_min = jnp.min(jnp.where(DIRECTIONS < 0, expanded, infinity), axis=-1)
    return -positive_min, negative_min


def _stable_score_weights(
    p: jax.Array, h: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return scale-free direction weights, q response, and fallback codes.

    The omitted factors are common to all 24 directions.  Scaling h, proposal
    bounds, and projected derivatives before squaring avoids false all-zero
    scores from ordinary floating-point underflow.
    """
    finite = jnp.all(jnp.isfinite(p) & (p > 0), axis=-1) & jnp.all(
        jnp.isfinite(h), axis=-1
    )
    safe_p = jnp.where(finite[..., None], p, jnp.asarray(1 / 16, dtype=p.dtype))
    safe_h = jnp.where(finite[..., None], h, jnp.zeros_like(h))
    h_scale = jnp.max(jnp.abs(safe_h), axis=-1)
    scaled_h = safe_h / jnp.where(h_scale > 0, h_scale, 1)[..., None]

    q = jnp.matmul(safe_p, T64, precision=jax.lax.Precision.HIGHEST)
    centered = T64 - q[..., None, :]
    jacobian = jnp.swapaxes(safe_p[..., :, None] * centered, -1, -2)
    matrix = jnp.matmul(
        jacobian,
        jnp.swapaxes(jacobian, -1, -2),
        precision=jax.lax.Precision.HIGHEST,
    )
    response = -jnp.einsum("...rs,...s->...r", matrix, scaled_h)
    response_scale = jnp.max(jnp.abs(response), axis=-1)
    scaled_response = (
        response / jnp.where(response_scale > 0, response_scale, 1)[..., None]
    )
    response_norm = jnp.sqrt(
        jnp.sum(scaled_response * scaled_response, axis=-1, keepdims=True)
    )
    response_unit = scaled_response / jnp.where(response_norm > 0, response_norm, 1)
    response_unit = jnp.where(
        (response_scale > 0)[..., None], response_unit, jnp.zeros_like(response_unit)
    )

    centered_h = jnp.einsum("...gr,...r->...g", centered, scaled_h)
    derivative = -2 * jnp.swapaxes(
        safe_p[..., :, None] * centered * centered_h[..., :, None], -1, -2
    )
    directional = jnp.einsum(
        "...rg,kg->...kr", derivative, DIRECTIONS, precision=jax.lax.Precision.HIGHEST
    )
    parallel = jnp.einsum("...kr,...r->...k", directional, response_unit)
    projected = directional - parallel[..., :, None] * response_unit[..., None, :]
    projected_scale = jnp.max(jnp.abs(projected), axis=(-2, -1))
    scaled_projected = (
        projected / jnp.where(projected_scale > 0, projected_scale, 1)[..., None, None]
    )
    sensitivity_weights = jnp.sum(scaled_projected * scaled_projected, axis=-1)

    ell, right = proposal_bounds(safe_p)
    bound_scale = jnp.max(jnp.maximum(jnp.abs(ell), jnp.abs(right)), axis=-1)
    safe_bound_scale = jnp.where(bound_scale > 0, bound_scale, 1)[..., None]
    scaled_ell = ell / safe_bound_scale
    scaled_right = right / safe_bound_scale
    interval_weights = (
        scaled_ell * scaled_ell
        + scaled_ell * scaled_right
        + scaled_right * scaled_right
    )
    weights = interval_weights * sensitivity_weights
    weight_sum = jnp.sum(weights, axis=-1)
    score_is_valid = jnp.all(jnp.isfinite(weights), axis=-1) & (weight_sum > 0)
    response_is_valid = (h_scale > 0) & (response_scale > 0)
    fallback = jnp.where(
        ~finite,
        FALLBACK_NONFINITE,
        jnp.where(
            ~response_is_valid,
            FALLBACK_ZERO_RESPONSE,
            jnp.where(~score_is_valid, FALLBACK_ALL_ZERO_SCORE, FALLBACK_NONE),
        ),
    )
    weights = jnp.where(
        (fallback == FALLBACK_NONE)[..., None], weights, jnp.zeros_like(weights)
    )
    return weights, response, fallback.astype(jnp.int8)


def direction_choice_probabilities(
    p: jax.Array, h: jax.Array, gamma: float
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the mixture law, scaled q response, and fallback code per gate."""
    weights, response, fallback = _stable_score_weights(p, h)
    uniform = jnp.full_like(weights, 1 / DIRECTION_COUNT)
    weight_sum = jnp.sum(weights, axis=-1, keepdims=True)
    normalized = weights / jnp.where(weight_sum > 0, weight_sum, 1)
    weighted = (1 - gamma) * uniform + gamma * normalized
    use_uniform = (fallback != FALLBACK_NONE) | (gamma == 0)
    choice = jnp.where(use_uniform[..., None], uniform, weighted)
    return choice, response, fallback


def inverse_cdf_choice(
    choice_probabilities: jax.Array, uniforms: jax.Array
) -> jax.Array:
    """Select 0--23 by counting the first 23 CDF entries not above U."""
    cdf = jnp.cumsum(choice_probabilities, axis=-1)
    return jnp.sum(uniforms[..., None] >= cdf[..., :-1], axis=-1).astype(jnp.int32)


def selected_deltas(
    p: jax.Array,
    direction_ids: jax.Array,
    amplitude_uniforms: jax.Array,
    rho: float,
) -> jax.Array:
    """Draw deltas from the selected feasible intervals."""
    ell, right = proposal_bounds(p)
    selected_ell = jnp.take_along_axis(ell, direction_ids[..., None], axis=-1)[..., 0]
    selected_right = jnp.take_along_axis(right, direction_ids[..., None], axis=-1)[
        ..., 0
    ]
    return rho * (selected_ell + amplitude_uniforms * (selected_right - selected_ell))


def encode_moves(
    logits: jax.Array,
    direction_ids: jax.Array,
    deltas: jax.Array,
    eligible: jax.Array,
) -> jax.Array:
    """Apply selected probability moves and restore the source logit gauge."""
    p = probabilities(logits)
    selected = DIRECTIONS[direction_ids]
    moved = p + deltas[..., None] * selected
    changed = eligible & (deltas != 0)
    safe_moved = jnp.where(changed[..., None], moved, jnp.asarray(1 / 16, p.dtype))
    log_moved = jnp.log(safe_moved)
    encoded = log_moved + (
        jnp.mean(logits, axis=-1, keepdims=True)
        - jnp.mean(log_moved, axis=-1, keepdims=True)
    )
    return jax.lax.stop_gradient(jnp.where(changed[..., None], encoded, logits))


def paired_neutral_proposals(
    logits: jax.Array,
    h: jax.Array,
    eligible: jax.Array,
    choice_uniforms: jax.Array,
    amplitude_uniforms: jax.Array,
    *,
    rho: float = 0.1,
    weighted_gamma: float = 0.75,
) -> NeutralProposals:
    """Construct raw and coupled-amplitude uniform/weighted representatives."""
    p = probabilities(logits)
    uniform_probabilities = jnp.full(
        p.shape[:-1] + (DIRECTION_COUNT,),
        1 / DIRECTION_COUNT,
        dtype=p.dtype,
    )
    weighted_probabilities, _, fallback = direction_choice_probabilities(
        p, h, weighted_gamma
    )
    uniform_ids = inverse_cdf_choice(uniform_probabilities, choice_uniforms)
    weighted_ids = inverse_cdf_choice(weighted_probabilities, choice_uniforms)
    uniform_delta = selected_deltas(p, uniform_ids, amplitude_uniforms, rho)
    weighted_delta = selected_deltas(p, weighted_ids, amplitude_uniforms, rho)
    uniform_delta = jnp.where(eligible, uniform_delta, 0)
    weighted_delta = jnp.where(eligible, weighted_delta, 0)
    matched_amplitude = jnp.minimum(jnp.abs(uniform_delta), jnp.abs(weighted_delta))
    uniform_matched_delta = jnp.sign(uniform_delta) * matched_amplitude
    weighted_matched_delta = jnp.sign(weighted_delta) * matched_amplitude
    return NeutralProposals(
        uniform_logits=encode_moves(logits, uniform_ids, uniform_delta, eligible),
        weighted_logits=encode_moves(logits, weighted_ids, weighted_delta, eligible),
        uniform_matched_logits=encode_moves(
            logits, uniform_ids, uniform_matched_delta, eligible
        ),
        weighted_matched_logits=encode_moves(
            logits, weighted_ids, weighted_matched_delta, eligible
        ),
        uniform_direction_ids=uniform_ids,
        weighted_direction_ids=weighted_ids,
        uniform_deltas=uniform_delta,
        weighted_deltas=weighted_delta,
        uniform_matched_deltas=uniform_matched_delta,
        weighted_matched_deltas=weighted_matched_delta,
        weighted_choice_probabilities=weighted_probabilities,
        fallback_codes=fallback,
    )


def eligible_source_gates(logits: jax.Array, q_margin: float = 1e-8) -> jax.Array:
    """Expose the inherited R003 source eligibility policy for R005 callers."""
    return eligibility_mask(logits, q_margin)


def effective_q(logits: jax.Array) -> jax.Array:
    """Convenience alias used by operator audits."""
    return effective_q_from_logits(logits)
