"""Checkpoint adapter and diagnostic-step primitives for R005.

R003 remains the authority for resolving and validating immutable R002 source
artifacts.  This module adds the R005 gate layout, recurrent q-gradient, neutral
proposal materialization, and detached one-step SGD operation.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from .difflogic_ca import Params, Wires
from .r002 import batch_rollout_q
from .r003 import (
    EXPECTED_PARAMETER_SHAPES,
    T64,
    effective_q,
    eligibility_mask,
    load_probe,
    load_source_case,
)
from .r003 import validate_config_contract as validate_r003_config_contract
from .r005 import (
    NeutralProposals,
    case_key,
    draw_uniform_arrays,
    paired_neutral_proposals,
    probabilities,
    validate_config_contract,
)

NETWORK_ORDER = ("perceive", "update")
EXPECTED_GATE_COUNT = 3040
INHERITED_SOURCE_FILES = (
    "recurrent_circuit_learning/r003.py",
    "recurrent_circuit_learning/r002.py",
    "recurrent_circuit_learning/difflogic_ca.py",
)


@dataclass(frozen=True)
class GateLayoutEntry:
    network: str
    layer: int
    gate_shape: tuple[int, ...]
    start: int
    stop: int

    def record(self) -> dict[str, Any]:
        return {
            "network": self.network,
            "layer": self.layer,
            "path": f"{self.network}/{self.layer}",
            "gate_shape": list(self.gate_shape),
            "start": self.start,
            "stop": self.stop,
        }


@dataclass(frozen=True)
class PreparedSourceCase:
    source: dict[str, Any]
    probe_path: Path
    probe_inputs: jax.Array
    probe_target: jax.Array
    params: Params
    wires: Wires
    q: Params
    loss: jax.Array
    h: Params
    eligible: Params
    layout: tuple[GateLayoutEntry, ...]


class TreeNeutralProposals(NamedTuple):
    uniform: Params
    direction_weighted: Params
    uniform_matched: Params
    direction_weighted_matched: Params
    operator: NeutralProposals


class DiagnosticStep(NamedTuple):
    params: Params
    gradient: Params
    q_response: Params


def git_blob_sha1(path: Path) -> str:
    """Compute Git's blob identity without invoking Git or changing the index."""
    payload = path.read_bytes()
    header = f"blob {len(payload)}\0".encode()
    return hashlib.sha1(header + payload).hexdigest()


def validate_r003_source_protocol(
    repository_root: Path, document: dict[str, Any]
) -> dict[str, Any]:
    """Validate the inherited R003 source resolver named by the R005 config."""
    source = document["source"]
    relative_path = Path(source["source_resolution_protocol"])
    path = repository_root / relative_path
    blob = git_blob_sha1(path)
    if blob != source["source_resolution_protocol_blob"]:
        raise ValueError("R003 source-resolution protocol blob mismatch")
    r003_document = json.loads(path.read_text())
    validate_r003_config_contract(r003_document)
    reference_commit = source["reference_commit"]
    inherited_files = {}
    for relative_source in INHERITED_SOURCE_FILES:
        current_blob = git_blob_sha1(repository_root / relative_source)
        pinned_blob = subprocess.check_output(
            ["git", "rev-parse", f"{reference_commit}:{relative_source}"],
            cwd=repository_root,
            text=True,
        ).strip()
        inherited_files[relative_source] = {
            "current_git_blob": current_blob,
            "pinned_git_blob": pinned_blob,
            "matches_pin": current_blob == pinned_blob,
        }
    mismatched = [
        name
        for name, identity in inherited_files.items()
        if not identity["matches_pin"]
    ]
    if mismatched:
        raise ValueError(f"inherited source differs from R005 pin: {mismatched}")
    return {
        "path": str(relative_path),
        "git_blob": blob,
        "reference_commit": reference_commit,
        "inherited_files": inherited_files,
    }


def canonical_gate_layout(params: Params) -> tuple[GateLayoutEntry, ...]:
    """Validate and describe the frozen perceive/update C-order layout."""
    if set(params) != set(NETWORK_ORDER):
        raise ValueError(f"unexpected parameter networks: {sorted(params)}")
    entries = []
    offset = 0
    for network in NETWORK_ORDER:
        expected_shapes = EXPECTED_PARAMETER_SHAPES[network]
        if len(params[network]) != len(expected_shapes):
            raise ValueError(f"unexpected {network} leaf count")
        for layer, (value, expected_shape) in enumerate(
            zip(params[network], expected_shapes)
        ):
            if tuple(value.shape) != tuple(expected_shape):
                raise ValueError(
                    f"unexpected {network}/{layer} shape: {tuple(value.shape)}"
                )
            gate_shape = tuple(expected_shape[:-1])
            count = int(value.size // expected_shape[-1])
            entries.append(
                GateLayoutEntry(network, layer, gate_shape, offset, offset + count)
            )
            offset += count
    if offset != EXPECTED_GATE_COUNT:
        raise ValueError(f"unexpected shared gate count: {offset}")
    return tuple(entries)


def layout_records(layout: tuple[GateLayoutEntry, ...]) -> list[dict[str, Any]]:
    return [entry.record() for entry in layout]


def flatten_gate_tree(
    tree: Params,
    layout: tuple[GateLayoutEntry, ...],
    *,
    value_width: int | None,
) -> jax.Array:
    """Flatten a gate-aligned tree in the frozen leaf and C order."""
    flattened = []
    for entry in layout:
        value = tree[entry.network][entry.layer]
        expected = entry.gate_shape
        if value_width is not None:
            expected += (value_width,)
        if tuple(value.shape) != expected:
            raise ValueError(
                f"unexpected {entry.network}/{entry.layer} aligned shape: "
                f"{tuple(value.shape)} != {expected}"
            )
        output_shape = (-1,) if value_width is None else (-1, value_width)
        flattened.append(jnp.reshape(value, output_shape))
    return jnp.concatenate(flattened, axis=0)


def unflatten_gate_tree(
    flat: jax.Array,
    layout: tuple[GateLayoutEntry, ...],
    *,
    value_width: int | None,
) -> Params:
    """Restore a frozen-layout flat array to the canonical parameter tree."""
    expected_shape = (EXPECTED_GATE_COUNT,)
    if value_width is not None:
        expected_shape += (value_width,)
    if tuple(flat.shape) != expected_shape:
        raise ValueError(f"unexpected flat gate shape: {tuple(flat.shape)}")
    restored: Params = {network: [] for network in NETWORK_ORDER}
    for entry in layout:
        shape = entry.gate_shape
        if value_width is not None:
            shape += (value_width,)
        restored[entry.network].append(
            jnp.reshape(flat[entry.start : entry.stop], shape)
        )
    return restored


@jax.jit
def loss_and_q_gradient(
    q: Params, wires: Wires, inputs: jax.Array, target: jax.Array
) -> tuple[jax.Array, Params]:
    """Return the frozen two-input terminal loss and its q-gradient."""

    def objective(current: Params) -> jax.Array:
        predicted = batch_rollout_q(inputs, current, wires, False, 20)
        return jnp.square(predicted[..., 0] - target[..., 0]).sum()

    return jax.value_and_grad(objective)(q)


@jax.jit
def full_logit_gradient(
    params: Params, wires: Wires, inputs: jax.Array, target: jax.Array
) -> Params:
    """Differentiate freshly through logits, q, and the recurrence."""

    def objective(current: Params) -> jax.Array:
        predicted = batch_rollout_q(inputs, effective_q(current), wires, False, 20)
        return jnp.square(predicted[..., 0] - target[..., 0]).sum()

    return jax.grad(objective)(params)


def logit_gradient_from_q_gradient(params: Params, h: Params) -> Params:
    """Map a reused q-gradient through each representative's actual softmax."""

    def one_gate(logits: jax.Array, q_gradient: jax.Array) -> jax.Array:
        p = probabilities(logits)
        truth = T64.astype(logits.dtype)
        q = jnp.matmul(p, truth, precision=jax.lax.Precision.HIGHEST)
        centered = truth - q[..., None, :]
        return p * jnp.einsum(
            "...gr,...r->...g",
            centered,
            q_gradient,
            precision=jax.lax.Precision.HIGHEST,
        )

    return jax.tree_util.tree_map(one_gate, params, h)


def q_response_from_reused_gradient(params: Params, h: Params) -> Params:
    """Return -J J^T h at the supplied representative."""

    def one_gate(logits: jax.Array, q_gradient: jax.Array) -> jax.Array:
        p = probabilities(logits)
        truth = T64.astype(logits.dtype)
        q = jnp.matmul(p, truth, precision=jax.lax.Precision.HIGHEST)
        jacobian = jnp.swapaxes(p[..., :, None] * (truth - q[..., None, :]), -1, -2)
        matrix = jnp.matmul(
            jacobian,
            jnp.swapaxes(jacobian, -1, -2),
            precision=jax.lax.Precision.HIGHEST,
        )
        return -jnp.einsum(
            "...rs,...s->...r",
            matrix,
            q_gradient,
            precision=jax.lax.Precision.HIGHEST,
        )

    return jax.tree_util.tree_map(one_gate, params, h)


@jax.jit
def reused_h_sgd_step(params: Params, h: Params, eta: jax.Array) -> DiagnosticStep:
    """Take one detached Euclidean-logit SGD step using the supplied h."""
    gradient = logit_gradient_from_q_gradient(params, h)
    stepped = jax.tree_util.tree_map(lambda z, g: z - eta * g, params, gradient)
    response = q_response_from_reused_gradient(params, h)
    return DiagnosticStep(stepped, gradient, response)


def prepare_source_case(
    repository_root: Path,
    artifact_root: Path,
    document: dict[str, Any],
    condition: str,
    seed: int,
    update: int,
) -> PreparedSourceCase:
    """Load, verify, promote, and differentiate one immutable R002 checkpoint."""
    validate_config_contract(document)
    validate_r003_source_protocol(repository_root, document)
    if document["numerical"]["jax_enable_x64"] and not jax.config.x64_enabled:
        raise RuntimeError("R005 requires JAX_ENABLE_X64=1")
    source_config = document["source"]
    if condition not in source_config["conditions"]:
        raise ValueError(f"condition is outside the R005 cohort: {condition}")
    if seed not in source_config["seeds"]:
        raise ValueError(f"seed is outside the R005 cohort: {seed}")
    if update not in source_config["checkpoint_updates"]:
        raise ValueError(f"update is outside the R005 cohort: {update}")
    source = load_source_case(repository_root, artifact_root, condition, seed, update)
    probe = load_probe(repository_root, document)
    params = jax.tree_util.tree_map(
        lambda value: value.astype(jnp.float64), source["params"]
    )
    inputs = jnp.asarray(probe["inputs"], dtype=jnp.float64)
    target = jnp.asarray(probe["target"], dtype=jnp.float64)
    q = effective_q(params)
    loss, h = loss_and_q_gradient(q, source["wires"], inputs[:2], target[:2])
    q_margin = document["intervention"]["eligibility"]["q_margin"]
    eligible = jax.tree_util.tree_map(
        lambda value: eligibility_mask(value, q_margin), params
    )
    return PreparedSourceCase(
        source=source,
        probe_path=probe["path"],
        probe_inputs=inputs,
        probe_target=target,
        params=params,
        wires=source["wires"],
        q=q,
        loss=loss,
        h=h,
        eligible=eligible,
        layout=canonical_gate_layout(params),
    )


def propose_source_tree(
    source: PreparedSourceCase,
    repetition_id: int,
    *,
    rho: float = 0.1,
    weighted_gamma: float = 0.75,
) -> TreeNeutralProposals:
    """Materialize all four stochastic arms from an untouched source case."""
    flat_logits = flatten_gate_tree(source.params, source.layout, value_width=16)
    flat_h = flatten_gate_tree(source.h, source.layout, value_width=4)
    flat_eligible = flatten_gate_tree(source.eligible, source.layout, value_width=None)
    key = case_key(
        source.source["metadata"]["seed"],
        source.source["saved_state"]["update_index"],
        repetition_id,
    )
    choice, amplitude = draw_uniform_arrays(key, EXPECTED_GATE_COUNT)
    operator = paired_neutral_proposals(
        flat_logits,
        flat_h,
        flat_eligible,
        choice,
        amplitude,
        rho=rho,
        weighted_gamma=weighted_gamma,
    )
    return TreeNeutralProposals(
        uniform=unflatten_gate_tree(
            operator.uniform_logits, source.layout, value_width=16
        ),
        direction_weighted=unflatten_gate_tree(
            operator.weighted_logits, source.layout, value_width=16
        ),
        uniform_matched=unflatten_gate_tree(
            operator.uniform_matched_logits, source.layout, value_width=16
        ),
        direction_weighted_matched=unflatten_gate_tree(
            operator.weighted_matched_logits, source.layout, value_width=16
        ),
        operator=operator,
    )
