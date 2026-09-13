"""Transparent NumPy reference for the R005 neutral-exploration operator."""

from __future__ import annotations

import numpy as np

from .r005 import (
    DIRECTION_COUNT,
    DIRECTIONS_NP,
    FALLBACK_ALL_ZERO_SCORE,
    FALLBACK_NONE,
    FALLBACK_NONFINITE,
    FALLBACK_ZERO_RESPONSE,
)

TRUTH_TABLES = (
    (np.arange(16, dtype=np.uint8)[:, None] >> np.arange(3, -1, -1)) & 1
).astype(np.float64)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(shifted)
    return weights / np.sum(weights, axis=-1, keepdims=True)


def proposal_bounds(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    expanded = p[..., None, :]
    positive_min = np.min(np.where(DIRECTIONS_NP > 0, expanded, np.inf), axis=-1)
    negative_min = np.min(np.where(DIRECTIONS_NP < 0, expanded, np.inf), axis=-1)
    return -positive_min, negative_min


def direction_choice_probabilities(
    p: np.ndarray, h: np.ndarray, gamma: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirror the compiled scale-stable score calculation line by line."""
    p = np.asarray(p, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    output_shape = p.shape[:-1]
    probabilities = np.empty(output_shape + (DIRECTION_COUNT,), dtype=np.float64)
    responses = np.zeros(output_shape + (4,), dtype=np.float64)
    fallbacks = np.empty(output_shape, dtype=np.int8)
    for index in np.ndindex(output_shape):
        gate_p = p[index]
        gate_h = h[index]
        if not (
            np.all(np.isfinite(gate_p) & (gate_p > 0)) and np.all(np.isfinite(gate_h))
        ):
            probabilities[index] = 1 / DIRECTION_COUNT
            fallbacks[index] = FALLBACK_NONFINITE
            continue
        h_scale = np.max(np.abs(gate_h))
        if h_scale == 0:
            probabilities[index] = 1 / DIRECTION_COUNT
            fallbacks[index] = FALLBACK_ZERO_RESPONSE
            continue
        scaled_h = gate_h / h_scale
        q = gate_p @ TRUTH_TABLES
        centered = TRUTH_TABLES - q
        jacobian = centered.T * gate_p
        response = -(jacobian @ jacobian.T) @ scaled_h
        responses[index] = response
        response_scale = np.max(np.abs(response))
        if response_scale == 0:
            probabilities[index] = 1 / DIRECTION_COUNT
            fallbacks[index] = FALLBACK_ZERO_RESPONSE
            continue
        scaled_response = response / response_scale
        response_unit = scaled_response / np.linalg.norm(scaled_response)
        derivative = -2 * centered.T * (gate_p * (centered @ scaled_h))
        directional = (derivative @ DIRECTIONS_NP.T).T
        projected = directional - np.outer(directional @ response_unit, response_unit)
        projected_scale = np.max(np.abs(projected))
        if projected_scale == 0:
            probabilities[index] = 1 / DIRECTION_COUNT
            fallbacks[index] = FALLBACK_ALL_ZERO_SCORE
            continue
        sensitivity = np.sum((projected / projected_scale) ** 2, axis=-1)
        ell, right = proposal_bounds(gate_p)
        bound_scale = np.max(np.maximum(np.abs(ell), np.abs(right)))
        scaled_ell = ell / bound_scale
        scaled_right = right / bound_scale
        interval = scaled_ell**2 + scaled_ell * scaled_right + scaled_right**2
        weights = interval * sensitivity
        total = np.sum(weights)
        if not np.all(np.isfinite(weights)) or total <= 0:
            probabilities[index] = 1 / DIRECTION_COUNT
            fallbacks[index] = FALLBACK_ALL_ZERO_SCORE
            continue
        probabilities[index] = (1 - gamma) / DIRECTION_COUNT + gamma * weights / total
        fallbacks[index] = FALLBACK_NONE
    return probabilities, responses, fallbacks


def inverse_cdf_choice(probabilities: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(probabilities, axis=-1)
    return np.sum(uniforms[..., None] >= cdf[..., :-1], axis=-1).astype(np.int32)


def selected_deltas(
    p: np.ndarray,
    direction_ids: np.ndarray,
    amplitude_uniforms: np.ndarray,
    rho: float,
) -> np.ndarray:
    ell, right = proposal_bounds(p)
    selected_ell = np.take_along_axis(ell, direction_ids[..., None], axis=-1)[..., 0]
    selected_right = np.take_along_axis(right, direction_ids[..., None], axis=-1)[
        ..., 0
    ]
    return rho * (selected_ell + amplitude_uniforms * (selected_right - selected_ell))


def encode_moves(
    logits: np.ndarray,
    direction_ids: np.ndarray,
    deltas: np.ndarray,
    eligible: np.ndarray,
) -> np.ndarray:
    p = softmax(logits)
    moved = p + deltas[..., None] * DIRECTIONS_NP[direction_ids]
    changed = eligible & (deltas != 0)
    safe_moved = np.where(changed[..., None], moved, 1 / 16)
    log_moved = np.log(safe_moved)
    encoded = log_moved + (
        np.mean(logits, axis=-1, keepdims=True)
        - np.mean(log_moved, axis=-1, keepdims=True)
    )
    return np.where(changed[..., None], encoded, logits)


def paired_neutral_proposals(
    logits: np.ndarray,
    h: np.ndarray,
    eligible: np.ndarray,
    choice_uniforms: np.ndarray,
    amplitude_uniforms: np.ndarray,
    *,
    rho: float = 0.1,
    weighted_gamma: float = 0.75,
) -> dict[str, np.ndarray]:
    p = softmax(logits)
    uniform_probabilities = np.full(
        p.shape[:-1] + (DIRECTION_COUNT,), 1 / DIRECTION_COUNT
    )
    weighted_probabilities, _, fallback = direction_choice_probabilities(
        p, h, weighted_gamma
    )
    uniform_ids = inverse_cdf_choice(uniform_probabilities, choice_uniforms)
    weighted_ids = inverse_cdf_choice(weighted_probabilities, choice_uniforms)
    uniform_delta = selected_deltas(p, uniform_ids, amplitude_uniforms, rho)
    weighted_delta = selected_deltas(p, weighted_ids, amplitude_uniforms, rho)
    uniform_delta = np.where(eligible, uniform_delta, 0)
    weighted_delta = np.where(eligible, weighted_delta, 0)
    amplitude = np.minimum(np.abs(uniform_delta), np.abs(weighted_delta))
    uniform_matched_delta = np.sign(uniform_delta) * amplitude
    weighted_matched_delta = np.sign(weighted_delta) * amplitude
    return {
        "uniform_logits": encode_moves(logits, uniform_ids, uniform_delta, eligible),
        "weighted_logits": encode_moves(logits, weighted_ids, weighted_delta, eligible),
        "uniform_matched_logits": encode_moves(
            logits, uniform_ids, uniform_matched_delta, eligible
        ),
        "weighted_matched_logits": encode_moves(
            logits, weighted_ids, weighted_matched_delta, eligible
        ),
        "uniform_direction_ids": uniform_ids,
        "weighted_direction_ids": weighted_ids,
        "uniform_deltas": uniform_delta,
        "weighted_deltas": weighted_delta,
        "uniform_matched_deltas": uniform_matched_delta,
        "weighted_matched_deltas": weighted_matched_delta,
        "weighted_choice_probabilities": weighted_probabilities,
        "fallback_codes": fallback,
    }
