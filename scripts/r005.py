#!/usr/bin/env python3
"""R005 stochastic neutral-exploration commands."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# These settings are part of the frozen R005 GPU and random contract.
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("XLA_FLAGS", " --xla_gpu_deterministic_ops=true")

from recurrent_circuit_learning.r005_analysis import analyze_formal
from recurrent_circuit_learning.r005_formal import run_formal
from recurrent_circuit_learning.r005_preflight import run_preflight


def add_common_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("--config", type=Path, required=True)
    command.add_argument("--run-id", required=True)
    command.add_argument("--repository-root", type=Path, default=Path.cwd())
    command.add_argument("--artifact-root", type=Path, default=Path("artifacts"))
    command.add_argument("--results-root", type=Path, default=Path("results"))
    command.add_argument("--gpu-lock", type=Path, default=Path("envs/jax-gpu/uv.lock"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser("preflight")
    add_common_arguments(preflight)
    run = subparsers.add_parser("run")
    add_common_arguments(run)
    analyze = subparsers.add_parser("analyze")
    add_common_arguments(analyze)
    args = parser.parse_args()
    if args.command == "preflight":
        report = run_preflight(
            args.config.resolve(),
            args.run_id,
            args.repository_root.resolve(),
            args.artifact_root.resolve(),
            args.results_root.resolve(),
            args.gpu_lock.resolve(),
        )
    elif args.command == "run":
        report = run_formal(
            args.config.resolve(),
            args.run_id,
            args.repository_root.resolve(),
            args.artifact_root.resolve(),
            args.results_root.resolve(),
            args.gpu_lock.resolve(),
        )
    else:
        report = analyze_formal(
            args.config.resolve(),
            args.run_id,
            args.artifact_root.resolve(),
            args.results_root.resolve(),
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] not in {"passed", "complete"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
