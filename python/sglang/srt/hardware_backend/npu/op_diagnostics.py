"""Opt-in argument snapshots for WeLM FlashAttn and Ascend GMM diagnostics.

These logs synchronize device metadata with the host and are NOT suitable for
timing runs. Full NPU graphs capture independent copies at each operator site;
their values are read only after replay, never while capturing. Copies remain
in a captured graph even after its logging quota is exhausted: restart with
diagnostics disabled before measuring performance.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import torch

logger = logging.getLogger(__name__)
_PREFIX = "SGLANG_NPU_WELM_OP_DIAGNOSTICS"
OP_DIAGNOSTICS_ENABLED = os.getenv(_PREFIX, "0").lower() in ("1", "true")
_trace = ContextVar("welm_operator_trace", default=None)
_suppressed = ContextVar("welm_operator_diagnostics_suppressed", default=False)
_counts = {}
_warned_capture = False


def _selection(value, name):
    if value.strip().lower() == "all":
        return None
    try:
        selected = frozenset(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise ValueError(f"{name} must be 'all' or comma-separated integers") from error
    if not selected or min(selected) < 0:
        raise ValueError(f"{name} must contain nonnegative integers")
    return selected


@lru_cache(maxsize=1)
def _config():
    limit = int(os.getenv(f"{_PREFIX}_MAX_CALLS", "4"))
    if limit < 0:
        raise ValueError(f"{_PREFIX}_MAX_CALLS must be nonnegative (0 = unlimited)")
    return (
        _selection(os.getenv(f"{_PREFIX}_RANKS", "0"), f"{_PREFIX}_RANKS"),
        _selection(os.getenv(f"{_PREFIX}_LAYERS", "all"), f"{_PREFIX}_LAYERS"),
        limit,
    )


def _identity():
    # Called only with diagnostics enabled, after distributed initialization.
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    return dict(
        rank=parallel.world_rank,
        tp_rank=parallel.tp_rank,
        dp_rank=parallel.attn_dp_rank,
        ep_rank=parallel.moe_ep_rank,
        pid=os.getpid(),
    )


def _capture_active():
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

    if get_is_capture_mode():
        return True
    npu = getattr(torch, "npu", None)
    return npu is not None and npu.is_current_stream_capturing()


def _selected(identity, layer_id=None, *, check_layer=True):
    ranks, layers, _ = _config()
    return (ranks is None or identity["rank"] in ranks) and (
        not check_layer or layers is None or layer_id in layers
    )


def _snapshot(value):
    # In particular, do not retain a view of group_list: later layers may reuse
    # the dispatcher's storage. Clone on the producer's current stream.
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    return copy.deepcopy(value)


def _serialize(value):
    if isinstance(value, torch.Tensor):
        return dict(
            shape=list(value.shape),
            dtype=str(value.dtype),
            device=str(value.device),
            values=value.detach().cpu().tolist(),
        )
    return value


def _emit(record, identity, phase, **context):
    op, layer_id, stage, tensors, attributes = record
    key = (phase, op, layer_id, stage)
    count = _counts.get(key, 0)
    limit = _config()[2]
    if limit and count >= limit:
        return
    _counts[key] = count + 1
    payload = dict(
        **identity,
        phase=phase,
        op=op,
        layer_id=layer_id,
        stage=stage,
        call_index=count + 1,
        monotonic_ns=time.monotonic_ns(),
        **context,
        attributes=attributes,
        tensor_sources={
            name: (
                "call_argument"
                if phase == "eager"
                else (
                    "graph_device_snapshot"
                    if isinstance(value, torch.Tensor) and value.device.type != "cpu"
                    else "capture_static"
                )
            )
            for name, value in tensors.items()
        },
        tensors={key: _serialize(value) for key, value in tensors.items()},
    )
    logger.info("[WELM_OP_DIAG] %s", json.dumps(payload, allow_nan=False))


class GraphOperatorTrace:
    """Owned by the graph backend for exactly as long as its captured graph."""

    def __init__(self, shape_key, identity):
        self.shape_key = str(shape_key)
        self.identity = identity
        self.records = []
        self.replay_index = 0

    def record(self, op, layer_id, stage, tensors, attributes):
        self.records.append(
            (
                op,
                layer_id,
                stage,
                {name: _snapshot(value) for name, value in tensors.items()},
                copy.deepcopy(attributes),
            )
        )

    def emit(self):
        if _suppressed.get() or _capture_active():
            return
        self.replay_index += 1
        for index, record in enumerate(self.records):
            _emit(
                record,
                self.identity,
                "graph_replay",
                graph_shape=self.shape_key,
                replay_index=self.replay_index,
                operator_index=index,
            )


@contextmanager
def suppress_operator_diagnostics():
    token = _suppressed.set(True)
    try:
        yield
    finally:
        _suppressed.reset(token)


@contextmanager
def capture_operator_diagnostics(shape_key):
    # Enter BEFORE torch.npu.graph so rank lookup/config parsing stays outside
    # capture. The caller keeps this object alive alongside the captured graph.
    trace = None
    if OP_DIAGNOSTICS_ENABLED and not _suppressed.get():
        identity = _identity()
        if _selected(identity, check_layer=False):
            trace = GraphOperatorTrace(shape_key, identity)
    token = _trace.set(trace)
    try:
        yield trace
    finally:
        _trace.reset(token)


def log_operator(op, *, layer_id=None, stage=None, tensors, attributes):
    if not OP_DIAGNOSTICS_ENABLED or _suppressed.get():
        return
    trace = _trace.get()
    identity = trace.identity if trace is not None else _identity()
    if not _selected(identity, layer_id):
        return
    if trace is not None:
        trace.record(op, layer_id, stage, tensors, attributes)
        return
    if _capture_active():
        # No host reads in warmup, breakable/piecewise or unmanaged capture.
        # In particular, do not report their dummy capture inputs as inference.
        global _warned_capture
        if not _warned_capture:
            logger.warning(
                "[WELM_OP_DIAG] Skipping warmup/unmanaged graph capture or "
                "breakable graph. Runtime argument logging supports eager and "
                "the NPU full decode graph backend; use eager prefill for logs."
            )
            _warned_capture = True
        return
    _emit((op, layer_id, stage, tensors, attributes), identity, "eager")
