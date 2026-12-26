"""Resumable formal-cohort execution for R005."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np

from .r000 import sha256_file
from .r003 import runtime_metadata
from .r005 import case_key, draw_uniform_arrays, validate_config_contract
from .r005_preflight import (
    analyze_checkpoint_case,
    array_sha256,
    code_provenance,
    utc_now,
    validate_resume_contract,
    write_json,
)
from .r005_runner import (
    EXPECTED_GATE_COUNT,
    layout_records,
    prepare_source_case,
    validate_r003_source_protocol,
)


def _json_lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _implementation_hashes(repository_root: Path) -> dict[str, str]:
    return {
        name: record["sha256"]
        for name, record in code_provenance(repository_root)[
            "implementation_sources"
        ].items()
    }


def find_matching_preflight(
    repository_root: Path,
    results_root: Path,
    config_sha256: str,
) -> dict[str, Any]:
    """Return the newest passing preflight for the exact current implementation."""
    expected_sources = _implementation_hashes(repository_root)
    candidates = []
    for directory in results_root.glob("R005_preflight_*"):
        manifest_path = directory / "manifest.json"
        validation_path = directory / "validation.json"
        if not manifest_path.exists() or not validation_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text())
        validation = json.loads(validation_path.read_text())
        recorded_sources = {
            name: record["sha256"]
            for name, record in manifest.get("code", {})
            .get("implementation_sources", {})
            .items()
        }
        if (
            manifest.get("kind") == "focused_preflight"
            and manifest.get("status") == "passed"
            and validation.get("status") == "passed"
            and manifest.get("config_sha256") == config_sha256
            and recorded_sources == expected_sources
        ):
            candidates.append((manifest.get("ended_at", ""), directory, manifest))
    if not candidates:
        raise RuntimeError(
            "no passing R005 preflight matches the config and current implementation"
        )
    _, directory, manifest = max(candidates, key=lambda item: item[0])
    return {
        "run_id": manifest["run_id"],
        "result_directory": str(directory),
        "manifest_sha256": sha256_file(directory / "manifest.json"),
        "validation_sha256": sha256_file(directory / "validation.json"),
        "implementation_sources": expected_sources,
    }


def _layout_sha256(source) -> str:
    payload = json.dumps(layout_records(source.layout), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def case_resume_contracts(
    source,
    config_sha256: str,
    repetition_ids: list[int],
) -> list[dict[str, Any]]:
    contracts = []
    for repetition in repetition_ids:
        key = case_key(
            source.source["metadata"]["seed"],
            source.source["saved_state"]["update_index"],
            repetition,
        )
        choice, amplitude = draw_uniform_arrays(key, EXPECTED_GATE_COUNT)
        contracts.append(
            {
                "config_sha256": config_sha256,
                "checkpoint_sha256": source.source["checkpoint"]["sha256"],
                "wiring_sha256": source.source["wiring"]["sha256"],
                "layout_sha256": _layout_sha256(source),
                "case_key": np.asarray(key).tolist(),
                "choice_sha256": array_sha256(choice),
                "amplitude_sha256": array_sha256(amplitude),
            }
        )
    return contracts


def validate_completed_case(
    case: dict[str, Any],
    source,
    config_sha256: str,
    repetition_ids: list[int],
) -> None:
    expected = case_resume_contracts(source, config_sha256, repetition_ids)
    actual = case.get("resume_contracts", [])
    if len(expected) != len(actual):
        raise ValueError("R005 resume contract count mismatch")
    for expected_item, actual_item in zip(expected, actual):
        validate_resume_contract(expected_item, actual_item)
    artifact = case["artifact"]
    artifact_path = Path(artifact["path"])
    if not artifact_path.exists():
        raise ValueError(f"R005 resumed artifact is missing: {artifact_path}")
    if artifact_path.stat().st_size != artifact["bytes"]:
        raise ValueError("R005 resumed artifact byte length mismatch")
    if sha256_file(artifact_path) != artifact["sha256"]:
        raise ValueError("R005 resumed artifact SHA-256 mismatch")


def _case_id(condition: str, seed: int, update: int) -> str:
    return f"seed{seed:02d}_{condition}_update{update:03d}"


def _counts(cases: list[dict[str, Any]]) -> dict[str, int]:
    representatives = [item for case in cases for item in case["representatives"]]
    return {
        "checkpoint_cases": len(cases),
        "representatives": len(representatives),
        "steps": sum(len(item["steps"]) for item in representatives),
        "passing_checkpoint_cases": sum(case["status"] == "passed" for case in cases),
        "passing_representatives": sum(
            item["status"] == "passed" for item in representatives
        ),
    }


def _summary(run_id: str, status: str, counts: dict[str, int]) -> str:
    return f"""# R005 formal cohort: {run_id}

Status: **{status}**.

This is the fixed 96-checkpoint stochastic mechanism cohort. It is a
post-training diagnostic, not a continuation, optimizer comparison, or claim
that exploration improves training. The separate GPU cost benchmark remains
outside this run.

## Accounting

- Checkpoint cases: {counts["checkpoint_cases"]}/96
- Passing checkpoint cases: {counts["passing_checkpoint_cases"]}/{counts["checkpoint_cases"]}
- Representatives: {counts["representatives"]}/6240
- Passing representatives: {counts["passing_representatives"]}/{counts["representatives"]}
- Independent diagnostic steps: {counts["steps"]}/12480

The offline scientific contrasts are written by the `analyze` subcommand.
`cases.jsonl` retains every case and representative status; large reconstructible
arrays remain in the corresponding external artifact directory.
"""


def run_formal(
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
        raise RuntimeError(
            f"R005 formal cohort requires GPU, got {jax.default_backend()}"
        )
    if jax.config.jax_threefry_partitionable:
        raise RuntimeError(
            "repository determinism requires jax_threefry_partitionable=false"
        )
    config_bytes = config_path.read_bytes()
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    document = json.loads(config_bytes)
    validate_config_contract(document)
    preflight = find_matching_preflight(repository_root, results_root, config_sha256)

    label = f"R005_{run_id}"
    result_directory = results_root / label
    artifact_directory = artifact_root / label
    manifest_path = result_directory / "manifest.json"
    cases_path = result_directory / "cases.jsonl"
    ledger_path = result_directory / "failure_ledger.json"
    planned = [
        (condition, seed, update)
        for seed in document["source"]["seeds"]
        for condition in document["source"]["conditions"]
        for update in document["source"]["checkpoint_updates"]
    ]
    if len(planned) != document["source"]["expected_logical_checkpoint_cases"]:
        raise ValueError("R005 formal planned checkpoint count mismatch")
    repetition_ids = document["intervention"]["repetition_ids"]
    expected_counts = {
        "checkpoint_cases": document["source"]["expected_logical_checkpoint_cases"],
        "representatives": document["intervention"]["expected_representative_cases"],
        "steps": document["diagnostic_step"]["expected_logical_step_cases"],
    }
    started = time.perf_counter()

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("status") == "passed":
            raise FileExistsError(f"completed R005 formal run already exists: {label}")
        if manifest.get("config_sha256") != config_sha256:
            raise ValueError("R005 formal resume config SHA-256 mismatch")
        if manifest.get("preflight") != preflight:
            raise ValueError("R005 formal resume preflight identity mismatch")
        failures = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
        failures.append({"at": utc_now(), "kind": "restart", "status": "resuming"})
        write_json(ledger_path, failures)
    else:
        if result_directory.exists() or artifact_directory.exists():
            raise FileExistsError(
                f"R005 result or artifact directory already exists without manifest: {label}"
            )
        result_directory.mkdir(parents=True)
        artifact_directory.mkdir(parents=True)
        manifest = {
            "schema_version": 1,
            "experiment_id": "R005",
            "protocol_id": document["protocol_id"],
            "run_id": label,
            "kind": "formal_cohort",
            "status": "running",
            "started_at": utc_now(),
            "ended_at": None,
            "config_path": str(config_path),
            "config_sha256": config_sha256,
            "preflight": preflight,
            "code": code_provenance(repository_root),
            "environment": runtime_metadata(lock_path),
            "source_protocol": validate_r003_source_protocol(repository_root, document),
            "planned_case_order": [
                _case_id(condition, seed, update) for condition, seed, update in planned
            ],
            "logical_counts": _counts([]),
            "expected_counts": expected_counts,
            "failure_reason": None,
        }
        write_json(manifest_path, manifest)
        write_json(ledger_path, [])

    cases = _json_lines(cases_path)
    completed = {
        _case_id(case["condition"], case["seed"], case["update"]): case
        for case in cases
    }
    try:
        with cases_path.open("a") as handle:
            for case_number, (condition, seed, update) in enumerate(planned, start=1):
                identity = _case_id(condition, seed, update)
                source = prepare_source_case(
                    repository_root, artifact_root, document, condition, seed, update
                )
                if "probe" not in manifest:
                    manifest["probe"] = {
                        "path": str(source.probe_path),
                        "bytes": source.probe_path.stat().st_size,
                        "sha256": sha256_file(source.probe_path),
                    }
                if identity in completed:
                    validate_completed_case(
                        completed[identity], source, config_sha256, repetition_ids
                    )
                    print(
                        f"FORMAL {case_number:02d}/96 resume-verified {identity}",
                        flush=True,
                    )
                    continue
                print(f"FORMAL {case_number:02d}/96 running {identity}", flush=True)
                case = analyze_checkpoint_case(
                    source,
                    document,
                    artifact_directory / f"case_{identity}.npz",
                    repetition_ids,
                )
                case["resume_contracts"] = case_resume_contracts(
                    source, config_sha256, repetition_ids
                )
                handle.write(json.dumps(case, sort_keys=True) + "\n")
                handle.flush()
                cases.append(case)
                completed[identity] = case
                manifest["logical_counts"] = _counts(cases)
                manifest["last_completed_case"] = identity
                write_json(manifest_path, manifest)

        counts = _counts(cases)
        source_ledger = {
            "checkpoint_references": len(cases),
            "wiring_references": len({case["source"]["run_id"] for case in cases}),
            "cases": [
                {
                    "run_id": case["source"]["run_id"],
                    "update": case["source"]["saved_state"]["update_index"],
                    "checkpoint": case["source"]["checkpoint"],
                    "wiring": case["source"]["wiring"],
                }
                for case in cases
            ],
        }
        comparable_counts = {key: counts[key] for key in expected_counts}
        source_reference_counts_match = (
            source_ledger["checkpoint_references"]
            == document["source"]["expected_checkpoint_references"]
            and source_ledger["wiring_references"]
            == document["source"]["expected_wiring_references"]
        )
        status = (
            "passed"
            if comparable_counts == expected_counts
            and all(case["status"] == "passed" for case in cases)
            and source_reference_counts_match
            else "failed"
        )
        validation = {
            "schema_version": 1,
            "status": status,
            "config_sha256": config_sha256,
            "preflight": preflight,
            "counts": counts,
            "expected_counts": expected_counts,
            "failed_cases": [
                _case_id(case["condition"], case["seed"], case["update"])
                for case in cases
                if case["status"] != "passed"
            ],
            "all_source_artifacts_unchanged": all(
                all(case["source_artifacts_unchanged"].values()) for case in cases
            ),
            "all_matched_displacements_exact": all(
                case["case_controls"]["matched_probability_displacement_exact"]
                for case in cases
            ),
            "source_reference_counts_match": source_reference_counts_match,
        }
        write_json(result_directory / "validation.json", validation)
        (result_directory / "summary.md").write_text(_summary(label, status, counts))
        manifest["status"] = status
        manifest["ended_at"] = utc_now()
        manifest["wall_seconds"] = time.perf_counter() - started
        manifest["logical_counts"] = counts
        manifest["source_ledger"] = source_ledger
        manifest["case_artifact_bytes"] = sum(
            case["artifact"]["bytes"] for case in cases
        )
        write_json(manifest_path, manifest)
        return {
            "status": status,
            "run_id": label,
            "result_directory": str(result_directory),
            "artifact_directory": str(artifact_directory),
            "counts": counts,
        }
    except BaseException as error:
        failures = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
        failure = {
            "at": utc_now(),
            "kind": "execution_failure",
            "error": f"{type(error).__name__}: {error}",
            "completed_checkpoint_cases": len(cases),
        }
        failures.append(failure)
        write_json(ledger_path, failures)
        manifest["status"] = "interrupted"
        manifest["ended_at"] = utc_now()
        manifest["wall_seconds"] = time.perf_counter() - started
        manifest["logical_counts"] = _counts(cases)
        manifest["failure_reason"] = failure["error"]
        write_json(manifest_path, manifest)
        raise
