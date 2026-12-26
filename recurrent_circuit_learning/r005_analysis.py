"""Offline analysis for the frozen R005 formal cohort."""

from __future__ import annotations

import hashlib
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from .r000 import sha256_file
from .r003 import T64
from .r005_preflight import ARM_ORDER, utc_now, write_json


def _array_hash(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _unit(value: np.ndarray) -> tuple[np.ndarray | None, float, str | None]:
    flat = np.asarray(value, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(flat)):
        return None, math.nan, "nonfinite"
    scale = float(np.max(np.abs(flat), initial=0))
    if scale == 0:
        return None, 0.0, "zero_norm"
    scaled_norm = float(np.linalg.norm(flat / scale))
    norm = scale * scaled_norm
    if not np.isfinite(norm) or norm == 0:
        return None, norm, "unresolved_norm"
    return flat / norm, norm, None


def direction_statistics(
    responses: list[np.ndarray],
    identity: np.ndarray | None,
    *,
    scheduled: int | None = None,
) -> dict[str, Any]:
    resolved = [_unit(response) for response in responses]
    units = [unit for unit, _, _ in resolved if unit is not None]
    norms = [norm for _, norm, _ in resolved]
    reasons = [reason for _, _, reason in resolved if reason is not None]
    expected = len(responses) if scheduled is None else scheduled
    invalid = expected - len(responses)
    result: dict[str, Any] = {
        "scheduled": expected,
        "resolved": len(units),
        "invalid": invalid,
        "undefined": len(responses) - len(units),
        "undefined_reasons": {
            reason: reasons.count(reason) for reason in sorted(set(reasons))
        },
        "response_norms": norms,
        "mean_response_norm": float(np.mean(norms)) if norms else None,
        "trace_unbiased_covariance": None,
        "unnormalized_trace_unbiased_covariance": None,
        "mean_drift_squared": None,
        "mean_squared_distance_from_identity": None,
        "sample_decomposition_residual": None,
        "identity_angles_degrees": None,
    }
    if expected > 1 and invalid == 0 and len(units) == expected:
        matrix = np.stack(units)
        centered = matrix - matrix.mean(axis=0)
        dispersion = float(np.sum(centered * centered) / (expected - 1))
        raw = np.stack([np.asarray(response).reshape(-1) for response in responses])
        raw_centered = raw - raw.mean(axis=0)
        result["trace_unbiased_covariance"] = dispersion
        result["unnormalized_trace_unbiased_covariance"] = float(
            np.sum(raw_centered * raw_centered) / (expected - 1)
        )
        result["unnormalized_mean_l2"] = float(np.linalg.norm(raw.mean(axis=0)))
        identity_unit, _, identity_reason = (
            _unit(identity) if identity is not None else (None, math.nan, "missing")
        )
        result["identity_direction_status"] = identity_reason or "resolved"
        if identity_unit is not None:
            mean_unit = matrix.mean(axis=0)
            drift = float(np.sum((mean_unit - identity_unit) ** 2))
            distances = np.sum((matrix - identity_unit) ** 2, axis=1)
            mean_distance = float(np.mean(distances))
            result["mean_drift_squared"] = drift
            result["mean_squared_distance_from_identity"] = mean_distance
            result["sample_decomposition_residual"] = float(
                mean_distance - ((expected - 1) * dispersion / expected + drift)
            )
            result["identity_angles_degrees"] = np.degrees(
                np.arccos(np.clip(matrix @ identity_unit, -1, 1))
            ).tolist()
    return result


def _walsh_basis() -> tuple[list[str], np.ndarray, list[str]]:
    truth = np.asarray(T64, dtype=np.float64)
    spins = 2 * truth - 1
    labels = []
    columns = []
    for degree in (2, 3, 4):
        for subset in combinations(range(4), degree):
            labels.append("".join(str(index) for index in subset))
            columns.append(np.prod(spins[:, subset], axis=1))
    pair_labels = [
        "".join(str(index) for index in pair) for pair in combinations(range(4), 2)
    ]
    return labels, np.stack(columns, axis=1), pair_labels


WALSH_LABELS, WALSH_BASIS, PAIR_LABELS = _walsh_basis()


def representative_geometry(
    p: np.ndarray,
    q_response: np.ndarray,
    identity_p: np.ndarray,
    identity_q_response: np.ndarray,
) -> dict[str, Any]:
    p = np.asarray(p, dtype=np.float64)
    truth = np.asarray(T64, dtype=np.float64)
    q = p @ truth
    centered = truth[None, :, :] - q[:, None, :]
    jacobian = np.swapaxes(p[:, :, None] * centered, 1, 2)
    matrix = jacobian @ np.swapaxes(jacobian, 1, 2)
    eigenvalues = np.linalg.eigvalsh(matrix)
    traces = np.trace(matrix, axis1=1, axis2=2)
    normalized_eigenvalues = eigenvalues / np.where(traces > 0, traces, 1)[:, None]
    walsh = p @ WALSH_BASIS
    first = p @ (2 * truth - 1)
    connected = np.stack(
        [
            walsh[:, WALSH_LABELS.index(label)] - first[:, pair[0]] * first[:, pair[1]]
            for label, pair in zip(PAIR_LABELS, combinations(range(4), 2))
        ],
        axis=1,
    )
    base_norm_squared = np.sum(identity_q_response**2, axis=1)
    weight_sum = float(np.sum(base_norm_squared))
    dots = np.sum(identity_q_response * q_response, axis=1)
    denominators = np.linalg.norm(identity_q_response, axis=1) * np.linalg.norm(
        q_response, axis=1
    )
    valid = denominators > 0
    angles = np.zeros_like(denominators)
    angles[valid] = np.degrees(
        np.arccos(np.clip(dots[valid] / denominators[valid], -1, 1))
    )
    resolved_weight = float(np.sum(base_norm_squared[valid]))
    angular = (
        float(np.sum(base_norm_squared[valid] * angles[valid]) / resolved_weight)
        if resolved_weight > 0
        else None
    )
    return {
        "matrix_eigenvalues_gate_mean": np.mean(eigenvalues, axis=0).tolist(),
        "matrix_eigenvalues_gate_min": np.min(eigenvalues, axis=0).tolist(),
        "matrix_eigenvalues_gate_max": np.max(eigenvalues, axis=0).tolist(),
        "trace_normalized_matrix_eigenvalues_gate_mean": np.mean(
            normalized_eigenvalues, axis=0
        ).tolist(),
        "walsh_moment_labels": WALSH_LABELS,
        "walsh_moments_gate_mean": np.mean(walsh, axis=0).tolist(),
        "connected_correlator_labels": PAIR_LABELS,
        "connected_correlators_gate_mean": np.mean(connected, axis=0).tolist(),
        "baseline_response_weighted_gate_angle_degrees": angular,
        "angular_resolved_gate_count": int(np.count_nonzero(valid)),
        "angular_baseline_response_weight_coverage": (
            resolved_weight / weight_sum if weight_sum > 0 else None
        ),
        "probability_displacement_l2": float(np.linalg.norm(p - identity_p)),
        "q_response_displacement_l2": float(
            np.linalg.norm(q_response - identity_q_response)
        ),
        "effective_q_displacement_l2": float(
            np.linalg.norm(p @ truth - identity_p @ truth)
        ),
    }


def _label(arm: str, repetition: int | None) -> str:
    return arm if repetition is None else f"{arm}_rep{repetition:02d}"


def analyze_case(case: dict[str, Any]) -> dict[str, Any]:
    with np.load(case["artifact"]["path"], allow_pickle=False) as arrays:
        identity_p = arrays["identity_p"]
        identity_q = arrays["identity_q_response"]
        identity_output = arrays["identity_output_response_shared"]
        by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARM_ORDER}
        for representative in case["representatives"]:
            arm = representative["arm"]
            repetition = representative["repetition"]
            label = _label(arm, repetition)
            output = arrays[f"{label}_output_response_shared"]
            q_response = arrays[f"{label}_q_response"]
            p = arrays[f"{label}_p"]
            geometry = representative_geometry(p, q_response, identity_p, identity_q)
            q_norm = float(np.linalg.norm(q_response))
            identity_q_norm = float(np.linalg.norm(identity_q))
            speed_factor = identity_q_norm / q_norm if q_norm > 0 else None
            by_arm[arm].append(
                {
                    "repetition": repetition,
                    "status": representative["status"],
                    "geometry": geometry,
                    "output_all": output,
                    "output_loss": output[:2],
                    "output_additional": output[2:],
                    "q_response": q_response,
                    "equal_global_q_speed_output_additional_l2": (
                        float(np.linalg.norm(output[2:]) * speed_factor)
                        if speed_factor is not None
                        else None
                    ),
                }
            )

    identity_views = {
        "output_all": identity_output,
        "output_loss": identity_output[:2],
        "output_additional": identity_output[2:],
        "q_response": identity_q,
    }
    arms = {}
    for arm, rows in by_arm.items():
        arm_result: dict[str, Any] = {
            "scheduled": len(rows),
            "passing": sum(row["status"] == "passed" for row in rows),
            "repetition_ids": [row["repetition"] for row in rows],
        }
        for view, identity_view in identity_views.items():
            valid_rows = [row for row in rows if row["status"] == "passed"]
            arm_result[view] = direction_statistics(
                [row[view] for row in valid_rows], identity_view, scheduled=len(rows)
            )
        geometry_keys = (
            "matrix_eigenvalues_gate_mean",
            "trace_normalized_matrix_eigenvalues_gate_mean",
            "walsh_moments_gate_mean",
            "connected_correlators_gate_mean",
        )
        arm_result["geometry"] = {
            key: np.mean([row["geometry"][key] for row in rows], axis=0).tolist()
            for key in geometry_keys
        }
        arm_result["geometry"].update(
            {
                "walsh_moment_labels": WALSH_LABELS,
                "connected_correlator_labels": PAIR_LABELS,
                "mean_baseline_response_weighted_gate_angle_degrees": float(
                    np.mean(
                        [
                            row["geometry"][
                                "baseline_response_weighted_gate_angle_degrees"
                            ]
                            for row in rows
                            if row["geometry"][
                                "baseline_response_weighted_gate_angle_degrees"
                            ]
                            is not None
                        ]
                    )
                ),
                "mean_probability_displacement_l2": float(
                    np.mean(
                        [row["geometry"]["probability_displacement_l2"] for row in rows]
                    )
                ),
                "mean_q_response_displacement_l2": float(
                    np.mean(
                        [row["geometry"]["q_response_displacement_l2"] for row in rows]
                    )
                ),
                "max_effective_q_displacement_l2": float(
                    np.max(
                        [row["geometry"]["effective_q_displacement_l2"] for row in rows]
                    )
                ),
            }
        )
        arm_result["equal_global_q_speed_output_additional_l2"] = [
            row["equal_global_q_speed_output_additional_l2"] for row in rows
        ]
        arms[arm] = arm_result
    weighted = arms["direction_weighted_matched"]["output_additional"][
        "trace_unbiased_covariance"
    ]
    uniform = arms["uniform_matched"]["output_additional"]["trace_unbiased_covariance"]
    return {
        "seed": case["seed"],
        "condition": case["condition"],
        "update": case["update"],
        "case_status": case["status"],
        "arms": arms,
        "primary_delta_v": (
            weighted - uniform if weighted is not None and uniform is not None else None
        ),
        "source_artifacts_unchanged": case["source_artifacts_unchanged"],
        "eligible_response_coverage": case["eligible_response_coverage"],
    }


def paired_bootstrap(values: list[float], rows: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (16,):
        return {
            "status": "descriptive_incomplete",
            "seed_count": int(array.size),
            "mean": float(np.mean(array)) if array.size else None,
            "percentile_95_interval": None,
        }
    means = np.mean(array[rows], axis=1)
    return {
        "status": "complete_16_seed_interval",
        "seed_count": 16,
        "mean": float(np.mean(array)),
        "percentile_95_interval": np.percentile(means, [2.5, 97.5]).tolist(),
    }


def _scatter_svg(path: Path, series: dict[str, list[tuple[float, float]]]) -> None:
    width, height = 760, 440
    points = [point for values in series.values() for point in values]
    xs = [point[0] for point in points] or [0, 1]
    ys = [point[1] for point in points] or [0, 1]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xspan = xmax - xmin or 1
    yspan = ymax - ymin or 1
    colors = ["#2563eb", "#dc2626", "#059669", "#9333ea", "#d97706"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<line x1="60" y1="390" x2="730" y2="390" stroke="#111"/>',
        '<line x1="60" y1="20" x2="60" y2="390" stroke="#111"/>',
    ]
    for color, (name, values) in zip(colors, series.items()):
        for x, y in values:
            px = 60 + 670 * (x - xmin) / xspan
            py = 390 - 370 * (y - ymin) / yspan
            lines.append(f'<circle cx="{px:.3f}" cy="{py:.3f}" r="4" fill="{color}"/>')
        lines.append(
            f'<text x="{610}" y="{35 + 18 * len(lines) % 300}" font-size="12" fill="{color}">{name}</text>'
        )
    lines.extend(
        [
            f'<text x="360" y="430" font-size="13">x range {xmin:.4g} to {xmax:.4g}</text>',
            f'<text x="65" y="18" font-size="13">y range {ymin:.4g} to {ymax:.4g}</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def analyze_formal(
    config_path: Path,
    run_id: str,
    artifact_root: Path,
    results_root: Path,
) -> dict[str, Any]:
    document = json.loads(config_path.read_text())
    label = f"R005_{run_id}"
    result_directory = results_root / label
    artifact_directory = artifact_root / label
    manifest = json.loads((result_directory / "manifest.json").read_text())
    validation = json.loads((result_directory / "validation.json").read_text())
    cases = [
        json.loads(line)
        for line in (result_directory / "cases.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if manifest["config_sha256"] != sha256_file(config_path):
        raise ValueError("R005 analysis config SHA-256 mismatch")
    expected_cases = document["source"]["expected_logical_checkpoint_cases"]
    if len(cases) != expected_cases:
        raise ValueError(f"R005 analysis requires {expected_cases} cases")
    case_analysis = [analyze_case(case) for case in cases]

    bootstrap_config = document["analysis"]["bootstrap"]
    rng = np.random.Generator(np.random.PCG64(bootstrap_config["seed"]))
    bootstrap_rows = rng.integers(
        0,
        16,
        size=tuple(bootstrap_config["indices_shape"]),
        dtype=np.int64,
    )
    bootstrap_path = artifact_directory / "bootstrap_indices.npy"
    np.save(bootstrap_path, bootstrap_rows, allow_pickle=False)
    histories = {}
    for condition in document["source"]["conditions"]:
        primary = sorted(
            (
                item
                for item in case_analysis
                if item["condition"] == condition and item["update"] == 250
            ),
            key=lambda item: item["seed"],
        )
        available = [item for item in primary if item["primary_delta_v"] is not None]
        seed_values = [
            {"seed": item["seed"], "delta_v": item["primary_delta_v"]}
            for item in primary
        ]
        histories[condition] = {
            "seed_values": seed_values,
            "scheduled_seeds": 16,
            "resolved_seeds": len(available),
            "undefined_seeds": [
                item["seed"] for item in primary if item["primary_delta_v"] is None
            ],
            "paired_bootstrap": paired_bootstrap(
                [item["primary_delta_v"] for item in available], bootstrap_rows
            ),
        }

    figures = result_directory / "figures"
    figures.mkdir(exist_ok=True)
    primary_figure = figures / "primary_delta_v_by_seed.svg"
    _scatter_svg(
        primary_figure,
        {
            condition: [
                (row["seed"], row["delta_v"])
                for row in history["seed_values"]
                if row["delta_v"] is not None
            ]
            for condition, history in histories.items()
        },
    )
    movement_figure = figures / "movement_vs_response.svg"
    _scatter_svg(
        movement_figure,
        {
            arm: [
                (
                    item["arms"][arm]["geometry"]["mean_probability_displacement_l2"],
                    item["arms"][arm]["geometry"]["mean_q_response_displacement_l2"],
                )
                for item in case_analysis
            ]
            for arm in ARM_ORDER[1:]
        },
    )
    analysis = {
        "schema_version": 1,
        "experiment_id": "R005",
        "protocol_id": document["protocol_id"],
        "run_id": label,
        "status": "complete"
        if validation["status"] == "passed"
        else "complete_with_failed_controls",
        "created_at": utc_now(),
        "definitions": {
            "primary": document["analysis"]["primary_metric"],
            "primary_contrast": document["analysis"]["contrast_formula"],
            "normalization": document["geometry"]["normalized_response"],
            "speed_control": document["analysis"]["speed_control"],
            "matrix_note": "all four eigenvalues for every gate are reconstructible from each saved representative p array; JSON reports gate means and extrema without duplicating dense arrays",
        },
        "counts": validation["counts"],
        "primary": histories,
        "bootstrap_identity": {
            "generator": "numpy.random.Generator(PCG64)",
            "seed": bootstrap_config["seed"],
            "shape": list(bootstrap_rows.shape),
            "dtype": str(bootstrap_rows.dtype),
            "array_sha256": _array_hash(bootstrap_rows),
            "artifact": {
                "path": str(bootstrap_path),
                "bytes": bootstrap_path.stat().st_size,
                "sha256": sha256_file(bootstrap_path),
            },
        },
        "checkpoint_metrics": case_analysis,
        "figures": [
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            for path in (primary_figure, movement_figure)
        ],
        "claims": {
            "training_improvement": False,
            "circuit_size_causality": False,
            "stationary_distribution": False,
            "pooled_checkpoint_significance_test": False,
        },
    }
    write_json(result_directory / "analysis.json", analysis)
    history_lines = []
    for condition, history in histories.items():
        bootstrap = history["paired_bootstrap"]
        history_lines.append(
            f"- {condition}: mean DeltaV {bootstrap['mean']:.6g}; "
            f"95% paired bootstrap interval {bootstrap['percentile_95_interval']}; "
            f"resolved seeds {history['resolved_seeds']}/16"
        )
    (result_directory / "summary.md").write_text(
        f"""# R005 formal cohort and analysis: {label}

Status: **{analysis["status"]}**.

All {validation["counts"]["checkpoint_cases"]} checkpoint cases,
{validation["counts"]["representatives"]} representatives, and
{validation["counts"]["steps"]} independent diagnostic steps are accounted for.

## Primary result

The fixed contrast is direction-weighted-matched minus uniform-matched
directional dispersion on additional observation inputs 2 and 3 at update 250.

{chr(10).join(history_lines)}

A positive DeltaV means greater centered directional spread under the coupled
probability-movement control. It does not establish improved training. Per-seed
values, drift, mean squared distance, exact decomposition residuals, response
magnitudes, raw-law controls, q-response metrics, Walsh moments, connected
correlators, matrix spectra, finite-step records, and artifact identities are
retained in `analysis.json` and `cases.jsonl`.

The GPU cost benchmark is separate and remains unreported by this cohort.
"""
    )
    return {
        "status": analysis["status"],
        "run_id": label,
        "result_directory": str(result_directory),
        "primary": histories,
    }
