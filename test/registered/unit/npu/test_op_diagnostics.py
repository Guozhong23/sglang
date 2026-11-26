"""CPU contracts for diagnostic filtering and captured metadata lifetimes.

These tests load the helper directly and simulate capture/replay with CPU
tensors. They do not validate NPU graph execution or device synchronization.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


_SOURCE = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/srt/hardware_backend/npu/op_diagnostics.py"
)
_ENV = "SGLANG_NPU_WELM_OP_DIAGNOSTICS"


@pytest.fixture
def diagnostics_factory(monkeypatch):
    def load(*, enabled=True, ranks="all", layers="all", max_calls=4, rank=0):
        monkeypatch.setenv(_ENV, "1" if enabled else "0")
        monkeypatch.setenv(f"{_ENV}_RANKS", ranks)
        monkeypatch.setenv(f"{_ENV}_LAYERS", layers)
        monkeypatch.setenv(f"{_ENV}_MAX_CALLS", str(max_calls))
        name = "_welm_op_diagnostics_cpu_contract"
        spec = importlib.util.spec_from_file_location(name, _SOURCE)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        monkeypatch.setattr(
            module,
            "_identity",
            lambda: {"rank": rank, "pid": 1234, "tp_rank": rank, "ep_rank": rank},
        )
        monkeypatch.setattr(module, "_capture_active", lambda: False)
        records = []

        def collect(message, payload):
            assert message == "[WELM_OP_DIAG] %s"
            records.append(json.loads(payload))

        monkeypatch.setattr(module.logger, "info", collect)
        return SimpleNamespace(module=module, records=records)

    return load


def _forbidden(*args, **kwargs):
    raise AssertionError("filtered diagnostics must not inspect tensor values")


def _log(module, tensor, *, op="npu_grouped_matmul", layer_id=2, stage="w2"):
    module.log_operator(
        op,
        layer_id=layer_id,
        stage=stage,
        tensors={"group_list": tensor},
        attributes={"group_list_type": 1},
    )


def test_disabled_does_no_identity_capture_clone_or_serialization(
    diagnostics_factory, monkeypatch
):
    diagnostics = diagnostics_factory(enabled=False)
    module = diagnostics.module
    tensor = torch.tensor([3, 0, 2], dtype=torch.int64)
    monkeypatch.setattr(module, "_identity", _forbidden)
    monkeypatch.setattr(module, "_capture_active", _forbidden)
    monkeypatch.setattr(torch.Tensor, "clone", _forbidden)
    monkeypatch.setattr(torch.Tensor, "cpu", _forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", _forbidden)
    monkeypatch.setattr(module.json, "dumps", _forbidden)

    _log(module, tensor)
    with module.capture_operator_diagnostics((8, 1)) as trace:
        assert trace is None
        _log(module, tensor)
    assert diagnostics.records == []


def test_rank_filter_precedes_tensor_reads(diagnostics_factory, monkeypatch):
    diagnostics = diagnostics_factory(ranks="1,3", rank=0)
    tensor = torch.tensor([3, 0, 2], dtype=torch.int64)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "clone", _forbidden)
        patch.setattr(torch.Tensor, "cpu", _forbidden)
        patch.setattr(torch.Tensor, "tolist", _forbidden)
        _log(diagnostics.module, tensor)
    assert diagnostics.records == []

    monkeypatch.setattr(
        diagnostics.module, "_identity", lambda: {"rank": 3, "pid": 1234}
    )
    _log(diagnostics.module, tensor)
    assert len(diagnostics.records) == 1


@pytest.mark.parametrize(
    ("ranks", "rank", "expected_count"),
    [("0", 0, 1), ("0", 1, 0), ("all", 15, 1)],
)
def test_single_rank_and_all_selection(
    diagnostics_factory, ranks, rank, expected_count
):
    diagnostics = diagnostics_factory(ranks=ranks, rank=rank)
    _log(diagnostics.module, torch.tensor([1], dtype=torch.int64))
    assert len(diagnostics.records) == expected_count


def test_layer_filter_precedes_reads_and_rejects_unknown_layer(
    diagnostics_factory, monkeypatch
):
    diagnostics = diagnostics_factory(layers="2,7")
    tensor = torch.tensor([3, 0, 2], dtype=torch.int64)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "clone", _forbidden)
        patch.setattr(torch.Tensor, "cpu", _forbidden)
        patch.setattr(torch.Tensor, "tolist", _forbidden)
        _log(diagnostics.module, tensor, layer_id=3)
        _log(diagnostics.module, tensor, layer_id=None)
    assert diagnostics.records == []

    _log(diagnostics.module, tensor, layer_id=2)
    _log(diagnostics.module, tensor, layer_id=7)
    assert [record["layer_id"] for record in diagnostics.records] == [2, 7]


def test_eager_json_preserves_none_lengths_and_exact_group_list(
    diagnostics_factory,
):
    diagnostics = diagnostics_factory()
    diagnostics.module.log_operator(
        "flash_attention_with_group_metadata",
        layer_id=7,
        stage="prefill",
        tensors={
            "group_list": torch.tensor([3, 0, 2], dtype=torch.int64),
            "actual_seq_lengths_q": torch.tensor([4, 9], dtype=torch.int32),
            "actual_seq_lengths_kv": [5, 11],
            "optional_lengths": None,
        },
        attributes={"group_list_type": 1, "input_shape": (9, 128)},
    )
    (record,) = diagnostics.records
    assert record["rank"] == 0
    assert record["pid"] == 1234
    assert record["phase"] == "eager"
    assert record["op"] == "flash_attention_with_group_metadata"
    assert record["layer_id"] == 7
    assert record["stage"] == "prefill"
    assert record["call_index"] == 1
    assert record["attributes"] == {"group_list_type": 1, "input_shape": [9, 128]}
    assert record["tensors"]["group_list"] == {
        "shape": [3],
        "dtype": "torch.int64",
        "device": "cpu",
        "values": [3, 0, 2],
    }
    assert record["tensors"]["actual_seq_lengths_q"]["values"] == [4, 9]
    assert record["tensors"]["actual_seq_lengths_kv"] == [5, 11]
    assert record["tensors"]["optional_lengths"] is None


def test_budget_is_per_operator_layer_stage_and_checked_before_reads(
    diagnostics_factory, monkeypatch
):
    diagnostics = diagnostics_factory(max_calls=2)
    module = diagnostics.module
    tensor = torch.tensor([3, 0, 2], dtype=torch.int64)
    _log(module, tensor)
    _log(module, tensor)
    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "cpu", _forbidden)
        patch.setattr(torch.Tensor, "tolist", _forbidden)
        patch.setattr(module.json, "dumps", _forbidden)
        _log(module, tensor)

    _log(module, tensor, stage="w13")
    _log(module, tensor, layer_id=7)
    _log(module, tensor, op="npu_grouped_matmul_swiglu_quant_v2")
    assert [record["call_index"] for record in diagnostics.records] == [1, 2, 1, 1, 1]


def test_zero_budget_means_unlimited(diagnostics_factory):
    diagnostics = diagnostics_factory(max_calls=0)
    tensor = torch.tensor([1], dtype=torch.int64)
    for _ in range(9):
        _log(diagnostics.module, tensor)
    assert [record["call_index"] for record in diagnostics.records] == list(range(1, 10))


def test_warmup_suppression_is_nested_and_restored_after_exception(
    diagnostics_factory, monkeypatch
):
    diagnostics = diagnostics_factory()
    module = diagnostics.module
    tensor = torch.tensor([1, 2], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="warmup failed"):
        with module.suppress_operator_diagnostics():
            with monkeypatch.context() as patch:
                patch.setattr(module, "_identity", _forbidden)
                patch.setattr(torch.Tensor, "clone", _forbidden)
                patch.setattr(torch.Tensor, "cpu", _forbidden)
                patch.setattr(torch.Tensor, "tolist", _forbidden)
                _log(module, tensor)
                with module.suppress_operator_diagnostics():
                    _log(module, tensor)
                _log(module, tensor)
                raise RuntimeError("warmup failed")
    assert diagnostics.records == []
    assert module._counts == {}

    _log(module, tensor)
    assert len(diagnostics.records) == 1


def test_capture_without_trace_does_not_read_or_clone_values(
    diagnostics_factory, monkeypatch
):
    diagnostics = diagnostics_factory()
    module = diagnostics.module
    tensor = torch.tensor([1, 2], dtype=torch.int64)
    monkeypatch.setattr(module, "_capture_active", lambda: True)
    monkeypatch.setattr(torch.Tensor, "clone", _forbidden)
    monkeypatch.setattr(torch.Tensor, "cpu", _forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", _forbidden)
    _log(module, tensor)
    assert diagnostics.records == []
    assert module._counts == {}


def test_capture_snapshots_survive_source_reuse_and_emit_reads_current_snapshot(
    diagnostics_factory, monkeypatch
):
    diagnostics = diagnostics_factory()
    module = diagnostics.module
    source = torch.tensor([3, 0, 2], dtype=torch.int64)
    lengths = [4, 9]
    attributes = {"group_list_type": 1, "metadata": {"layout": "count"}}
    shape_key = (8, 1)

    with module.capture_operator_diagnostics(shape_key) as trace:
        with monkeypatch.context() as patch:
            patch.setattr(module, "_capture_active", lambda: True)
            patch.setattr(module, "_serialize", _forbidden)
            patch.setattr(torch.Tensor, "cpu", _forbidden)
            patch.setattr(torch.Tensor, "tolist", _forbidden)
            module.log_operator(
                "npu_grouped_matmul",
                layer_id=2,
                stage="w2",
                tensors={"group_list": source, "lengths": lengths, "optional": None},
                attributes=attributes,
            )
        assert diagnostics.records == []
        assert module._counts == {}

    assert trace is not None
    assert len(trace.records) == 1
    snapshot = trace.records[0][3]["group_list"]
    assert snapshot.data_ptr() != source.data_ptr()
    source.fill_(99)
    lengths[:] = [99]
    attributes["metadata"]["layout"] = "changed"

    trace.emit()
    first = diagnostics.records[0]
    assert first["phase"] == "graph_replay"
    assert first["graph_shape"] == str(shape_key)
    assert first["replay_index"] == 1
    assert first["operator_index"] == 0
    assert first["tensors"]["group_list"]["values"] == [3, 0, 2]
    assert first["tensors"]["lengths"] == [4, 9]
    assert first["tensors"]["optional"] is None
    assert first["attributes"]["metadata"]["layout"] == "count"

    # Simulate replay writing fresh values into the captured snapshot tensor.
    snapshot.copy_(torch.tensor([1, 4, 0], dtype=torch.int64))
    trace.emit()
    second = diagnostics.records[1]
    assert second["replay_index"] == 2
    assert second["call_index"] == 2
    assert second["tensors"]["group_list"]["values"] == [1, 4, 0]


def test_graph_trace_owns_separate_snapshots_for_reused_dispatch_storage(
    diagnostics_factory,
):
    diagnostics = diagnostics_factory()
    source = torch.tensor([3, 0, 2], dtype=torch.int64)
    with diagnostics.module.capture_operator_diagnostics(8) as trace:
        _log(diagnostics.module, source, layer_id=2)
        source.copy_(torch.tensor([0, 1, 4], dtype=torch.int64))
        _log(diagnostics.module, source, layer_id=3)
    source.zero_()
    trace.emit()

    assert [record["operator_index"] for record in diagnostics.records] == [0, 1]
    assert [
        record["tensors"]["group_list"]["values"] for record in diagnostics.records
    ] == [[3, 0, 2], [0, 1, 4]]


def test_replay_budget_is_separate_from_eager_and_shared_across_graph_shapes(
    diagnostics_factory, monkeypatch
):
    diagnostics = diagnostics_factory(max_calls=1)
    module = diagnostics.module
    tensor = torch.tensor([2, 1], dtype=torch.int64)
    _log(module, tensor)
    with module.capture_operator_diagnostics(8) as first_trace:
        _log(module, tensor)
    with module.capture_operator_diagnostics(16) as second_trace:
        _log(module, tensor)

    assert len(first_trace.records) == len(second_trace.records) == 1
    first_trace.emit()
    with monkeypatch.context() as patch:
        patch.setattr(module, "_serialize", _forbidden)
        second_trace.emit()
        first_trace.emit()
    assert [record["phase"] for record in diagnostics.records] == [
        "eager",
        "graph_replay",
    ]
    assert [record["call_index"] for record in diagnostics.records] == [1, 1]


def test_trace_emit_is_suppressed_during_capture_and_warmup(
    diagnostics_factory, monkeypatch
):
    diagnostics = diagnostics_factory()
    module = diagnostics.module
    with module.capture_operator_diagnostics(8) as trace:
        _log(module, torch.tensor([1], dtype=torch.int64))

    with monkeypatch.context() as patch:
        patch.setattr(module, "_serialize", _forbidden)
        patch.setattr(module, "_capture_active", lambda: True)
        trace.emit()
        patch.setattr(module, "_capture_active", lambda: False)
        with module.suppress_operator_diagnostics():
            trace.emit()
    assert diagnostics.records == []
    assert trace.replay_index == 0
    assert module._counts == {}
    trace.emit()
    assert diagnostics.records[0]["replay_index"] == 1


def test_capture_scope_restores_outer_trace_after_exception(diagnostics_factory):
    diagnostics = diagnostics_factory()
    module = diagnostics.module
    tensor = torch.tensor([1], dtype=torch.int64)
    with module.capture_operator_diagnostics("outer") as outer_trace:
        with pytest.raises(RuntimeError, match="capture failed"):
            with module.capture_operator_diagnostics("inner") as inner_trace:
                _log(module, tensor, layer_id=2)
                raise RuntimeError("capture failed")
        _log(module, tensor, layer_id=3)
    _log(module, tensor, layer_id=4)

    assert inner_trace.records[0][1] == 2
    assert outer_trace.records[0][1] == 3
    assert len(diagnostics.records) == 1
    assert diagnostics.records[0]["layer_id"] == 4
    assert diagnostics.records[0]["phase"] == "eager"
