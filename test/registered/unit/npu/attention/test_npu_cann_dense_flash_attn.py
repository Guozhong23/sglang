"""CPU contract tests for the optional CANN dense sink-attention routes.

Native operators are replaced with recording stubs. Numerical correctness is
not established here: these tests exercise routing and the metadata ABI, not
native NPU capture/replay, padding semantics, or attention accuracy.
"""

import __future__

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.hardware_backend.npu.attention import cann_dense_flash_attn as mod
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


@pytest.fixture(scope="module")
def compressed_mask():
    return torch.ones(2048, 2048, dtype=torch.int8).triu(1)


@pytest.fixture
def case(monkeypatch, compressed_mask):
    schedules = []

    def metadata(*args, **kwargs):
        schedule = torch.tensor([len(schedules)], dtype=torch.int32)
        schedules.append(schedule)
        return schedule

    def attention(q, k, v, **kwargs):
        return q + 1, torch.empty(0, dtype=torch.float32)

    metadata_op = Mock(side_effect=metadata)
    attention_op = Mock(side_effect=attention)
    discovery = Mock(return_value=(metadata_op, attention_op))
    monkeypatch.setattr(mod, "discover_dense_ops", discovery)
    monkeypatch.setattr(mod, "get_compressed_mask", lambda device: compressed_mask)
    monkeypatch.setattr(mod, "_is_npu_tensor", lambda tensor: True)
    monkeypatch.setattr(mod, "is_device_stream_capturing", lambda device: False)
    monkeypatch.setattr(mod, "is_in_prefill_graph_scope", lambda: False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    batch = SimpleNamespace(
        batch_size=2,
        forward_mode=ForwardMode.EXTEND,
        seq_lens_cpu=torch.tensor([128, 65], dtype=torch.int64),
        extend_seq_lens_cpu=[8, 2],
        extend_prefix_lens_cpu=[120, 63],
        spec_info=None,
        custom_mask=None,
        cross_attention_custom_mask=None,
        encoder_lens=None,
        encoder_lens_cpu=None,
        attn_cp_metadata=None,
        full_prefill_cuda_graph_capture=False,
        attn_tp_sequence_sharded=False,
        _original_batch_size=None,
        _original_num_tokens=None,
        global_num_token_non_padded_cpu=10,
        max_seq_len_override=None,
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=16,
        tp_k_head_num=2,
        tp_v_head_num=2,
        qk_head_dim=64,
        v_head_dim=64,
        scaling=0.125,
        sliding_window_size=-1,
        is_cross_attention=False,
        logit_cap=0.0,
        attn_type=SimpleNamespace(value="decoder"),
        pos_encoding_mode="NONE",
        quant_method=None,
        k_scale=None,
        v_scale=None,
        window_anchor_at_start=False,
        use_irope=False,
    )
    return SimpleNamespace(
        runner=mod.CannDenseFlashAttention("cpu"),
        q=torch.zeros(10, 16, 64, dtype=torch.bfloat16),
        k=torch.zeros(8, 64, 2, 64, dtype=torch.bfloat16),
        v=torch.zeros(8, 64, 2, 64, dtype=torch.bfloat16),
        sinks=torch.arange(16, dtype=torch.bfloat16),
        table=torch.tensor([[7, 4], [2, 6]], dtype=torch.int32),
        layer=layer,
        batch=batch,
        forward_metadata=SimpleNamespace(),
        metadata_op=metadata_op,
        attention_op=attention_op,
        discovery=discovery,
        schedules=schedules,
        mask=compressed_mask,
    )


def forward(case, **overrides):
    args = dict(
        q=case.q,
        k_cache=case.k,
        v_cache=case.v,
        sinks=case.sinks,
        block_tables=case.table,
        layer=case.layer,
        forward_batch=case.batch,
        forward_metadata=case.forward_metadata,
        page_size=64,
    )
    args.update(overrides)
    return case.runner.forward(**args)


def assert_fallback(case, **overrides):
    assert forward(case, **overrides) is None
    case.metadata_op.assert_not_called()
    case.attention_op.assert_not_called()


@pytest.mark.parametrize(
    "window,mask_mode,left,right", [(-1, 3, -1, -1), (127, 4, 127, 0)]
)
def test_prefix_lengths_and_matching_metadata_contract(
    case, window, mask_mode, left, right
):
    case.layer.sliding_window_size = window
    output = forward(case)

    assert output.shape == (10, 16 * 64)
    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, (case.q + 1).reshape(10, -1))
    case.metadata_op.assert_called_once()
    case.attention_op.assert_called_once()
    meta = case.metadata_op.call_args
    attn = case.attention_op.call_args
    assert meta.args == (16, 2, 64)
    assert meta.kwargs["head_dim_v"] == 64
    assert meta.kwargs["batch_size"] == 2
    assert meta.kwargs.get("is_grad_enabled", False) is False
    assert attn.args[0].shape == (10, 16, 64)
    assert attn.args[1].shape == (8, 64, 2, 64)
    assert attn.args[2].shape == (8, 64, 2, 64)
    assert attn.args[1].data_ptr() == case.k.data_ptr()
    assert attn.args[2].data_ptr() == case.v.data_ptr()
    assert attn.kwargs["block_table"] is case.table
    assert attn.kwargs["metadata"] is case.schedules[0]
    assert attn.kwargs["attn_mask"] is case.mask
    assert attn.kwargs["softmax_scale"] == case.layer.scaling
    assert attn.kwargs["return_softmax_lse"] is False
    for name, expected in (
        ("mask_mode", mask_mode),
        ("win_left", left),
        ("win_right", right),
        ("max_seqlen_q", 8),
        ("max_seqlen_kv", 128),
        ("layout_q", "TND"),
        ("layout_kv", "PA_BBND"),
        ("layout_out", "TND"),
    ):
        assert meta.kwargs[name] == expected
        assert attn.kwargs[name] == expected
    for name, expected in (
        ("cu_seqlens_q", [0, 8, 10]),
        ("seqused_q", [8, 2]),
        ("seqused_kv", [128, 65]),
    ):
        assert meta.kwargs[name].dtype == torch.int32
        assert meta.kwargs[name].tolist() == expected
        assert attn.kwargs[name] is meta.kwargs[name]
    assert meta.kwargs["cu_seqlens_kv"] is None
    assert attn.kwargs["cu_seqlens_kv"] is None
    assert attn.kwargs["sinks"].shape == (16,)
    assert attn.kwargs["sinks"].dtype == torch.float32
    torch.testing.assert_close(attn.kwargs["sinks"], case.sinks.float())


def test_decode_uses_one_query_per_request_and_actual_maximum(case):
    case.batch.forward_mode = ForwardMode.DECODE
    case.batch.extend_seq_lens_cpu = None
    case.batch.extend_prefix_lens_cpu = None
    case.batch.global_num_token_non_padded_cpu = 2
    case.q = case.q[:2]
    assert forward(case).shape == (2, 1024)
    kwargs = case.attention_op.call_args.kwargs
    assert kwargs["cu_seqlens_q"].tolist() == [0, 1, 2]
    assert kwargs["seqused_q"].tolist() == [1, 1]
    assert kwargs["seqused_kv"].tolist() == [128, 65]
    assert kwargs["max_seqlen_q"] == 1
    assert kwargs["max_seqlen_kv"] == 128


def test_mirrorless_extend_uses_host_prefix_and_query_lengths(case):
    case.batch.seq_lens_cpu = None
    with patch.object(
        torch.Tensor, "cpu", side_effect=AssertionError("unexpected D2H")
    ):
        assert forward(case) is not None
    assert case.attention_op.call_args.kwargs["seqused_kv"].tolist() == [128, 65]


def test_lengths_and_schedule_are_reused_within_one_forward(case):
    with (
        patch.object(mod, "_host_lengths", wraps=mod._host_lengths) as host_lengths,
        patch.object(torch.Tensor, "cpu", side_effect=AssertionError("unexpected D2H")),
    ):
        forward(case)
        first_host_calls = host_lengths.call_count
        first_call = case.attention_op.call_args
        case.layer.layer_id = 1
        forward(case)
        assert host_lengths.call_count == first_host_calls
    case.metadata_op.assert_called_once()
    assert case.attention_op.call_count == 2
    second_call = case.attention_op.call_args
    for name in ("cu_seqlens_q", "seqused_q", "seqused_kv", "metadata"):
        assert first_call.kwargs[name] is second_call.kwargs[name]
    case.discovery.assert_called_once()


def test_full_and_swa_schedules_are_distinct_but_reusable(case):
    forward(case)
    full_schedule = case.attention_op.call_args.kwargs["metadata"]
    case.layer.sliding_window_size = 127
    forward(case)
    swa_schedule = case.attention_op.call_args.kwargs["metadata"]
    assert swa_schedule is not full_schedule
    assert case.metadata_op.call_count == 2
    forward(case)
    assert case.attention_op.call_args.kwargs["metadata"] is swa_schedule
    case.layer.sliding_window_size = -1
    forward(case)
    assert case.attention_op.call_args.kwargs["metadata"] is full_schedule
    assert case.metadata_op.call_count == 2


def test_replacing_forward_metadata_invalidates_schedule_and_lengths(case):
    forward(case)
    old = case.attention_op.call_args.kwargs
    case.forward_metadata = SimpleNamespace()
    case.batch.seq_lens_cpu = torch.tensor([127, 64])
    case.batch.extend_prefix_lens_cpu = [119, 62]
    forward(case)
    new = case.attention_op.call_args.kwargs
    assert case.metadata_op.call_count == 2
    assert new["metadata"] is not old["metadata"]
    assert new["seqused_kv"].tolist() == [127, 64]
    assert new["max_seqlen_kv"] == 127
    assert old["seqused_kv"].tolist() == [128, 65]


def test_new_batch_with_same_lengths_still_builds_new_schedule(case):
    forward(case)
    first_schedule = case.attention_op.call_args.kwargs["metadata"]
    case.forward_metadata = SimpleNamespace()
    forward(case)
    assert case.metadata_op.call_count == 2
    assert case.attention_op.call_args.kwargs["metadata"] is not first_schedule


@pytest.mark.parametrize("heads,kv_heads", [(16, 2), (64, 8)])
def test_supported_local_head_geometries(case, heads, kv_heads):
    case.layer.tp_q_head_num = heads
    case.layer.tp_k_head_num = case.layer.tp_v_head_num = kv_heads
    case.q = torch.zeros(10, heads, 64, dtype=torch.bfloat16)
    case.k = torch.zeros(8, 64, kv_heads, 64, dtype=torch.bfloat16)
    case.v = torch.zeros_like(case.k)
    case.sinks = torch.arange(heads, dtype=torch.bfloat16)
    assert forward(case).shape == (10, heads * 64)
    assert case.metadata_op.call_args.args == (heads, kv_heads, 64)


def test_selected_physical_pool_and_page_table_are_passed_unchanged(case):
    full_k, full_v, full_table = case.k, case.v, case.table
    swa_k = torch.full_like(full_k, 2)
    swa_v = torch.full_like(full_v, 3)
    swa_table = torch.tensor([[1, 5], [3, 0]], dtype=torch.int32)
    forward(case)
    full_call = case.attention_op.call_args
    case.layer.sliding_window_size = 127
    forward(case, k_cache=swa_k, v_cache=swa_v, block_tables=swa_table)
    swa_call = case.attention_op.call_args
    assert full_call.args[1].data_ptr() == full_k.data_ptr()
    assert full_call.args[2].data_ptr() == full_v.data_ptr()
    assert full_call.kwargs["block_table"] is full_table
    assert swa_call.args[1].data_ptr() == swa_k.data_ptr()
    assert swa_call.args[2].data_ptr() == swa_v.data_ptr()
    assert swa_call.kwargs["block_table"] is swa_table
    assert swa_call.kwargs["seqused_kv"].tolist() == [128, 65]


def test_sink_updates_and_replacements_are_observed_without_head_reslicing(case):
    forward(case)
    before = case.attention_op.call_args.kwargs["sinks"].clone()
    case.sinks.add_(1)
    forward(case)
    after_mutation = case.attention_op.call_args.kwargs["sinks"]
    torch.testing.assert_close(after_mutation, before + 1)
    case.sinks = torch.full((16,), -3, dtype=torch.bfloat16)
    forward(case)
    torch.testing.assert_close(
        case.attention_op.call_args.kwargs["sinks"], torch.full((16,), -3.0)
    )
    case.metadata_op.assert_called_once()


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("window", [-1, 127])
def test_default_routes_full_and_swa_when_available(
    case, monkeypatch, available, window
):
    monkeypatch.delenv("SGLANG_NPU_DENSE_FLASH_ATTN_SINKS", raising=False)
    case.discovery.reset_mock()
    if not available:
        case.discovery.return_value = None
    case.runner = mod.CannDenseFlashAttention("cpu")
    case.layer.sliding_window_size = window
    assert (forward(case) is not None) is available
    assert case.attention_op.call_count == int(available)
    assert case.metadata_op.call_count == int(available)
    case.discovery.assert_called_once_with(torch.device("cpu"))


@pytest.mark.parametrize("legacy_value", ["off", "invalid"])
def test_legacy_environment_does_not_gate_default_selection(
    case, monkeypatch, legacy_value
):
    monkeypatch.setenv("SGLANG_NPU_DENSE_FLASH_ATTN_SINKS", legacy_value)
    case.runner = mod.CannDenseFlashAttention("cpu")
    case.layer.sliding_window_size = 127
    assert forward(case) is not None
    case.attention_op.assert_called_once()


def test_disabled_backend_does_not_discover_optional_wheel(case):
    case.discovery.reset_mock()
    case.runner = mod.CannDenseFlashAttention("cpu", enabled=False)
    assert_fallback(case)
    case.discovery.assert_not_called()


def test_old_or_explicitly_unsupported_wheel_falls_back(case):
    case.discovery.return_value = None
    case.runner = mod.CannDenseFlashAttention("cpu")
    assert_fallback(case)


@pytest.mark.parametrize("which", ["discovery", "metadata", "attention"])
def test_selected_cann_errors_are_not_swallowed(case, which):
    failure = RuntimeError("native ABI or ACLNN execution failure")
    if which == "discovery":
        case.discovery.side_effect = failure
        with pytest.raises(RuntimeError) as error:
            mod.CannDenseFlashAttention("cpu")
    else:
        getattr(case, f"{which}_op").side_effect = failure
        with pytest.raises(RuntimeError) as error:
            forward(case)
    assert error.value is failure


@pytest.mark.parametrize(
    "mode",
    [
        ForwardMode.MIXED,
        ForwardMode.IDLE,
        ForwardMode.TARGET_VERIFY,
        ForwardMode.DRAFT_EXTEND_V2,
        ForwardMode.PREBUILT,
        ForwardMode.DLLM_EXTEND,
    ],
)
def test_nonordinary_forward_modes_fall_back(case, mode):
    case.batch.forward_mode = mode
    assert_fallback(case)


@pytest.mark.parametrize(
    "field,value",
    [
        ("spec_info", object()),
        ("custom_mask", object()),
        ("cross_attention_custom_mask", object()),
        ("encoder_lens", [8, 2]),
        ("full_prefill_cuda_graph_capture", True),
        ("attn_tp_sequence_sharded", True),
        ("_original_batch_size", 1),
        ("global_num_token_non_padded_cpu", 9),
    ],
)
def test_spec_masks_encoder_and_padding_fall_back(case, field, value):
    setattr(case.batch, field, value)
    assert_fallback(case)


@pytest.mark.parametrize(
    "field,value",
    [
        ("is_cross_attention", True),
        ("logit_cap", 1.0),
        ("qk_head_dim", 128),
        ("v_head_dim", 128),
        ("tp_q_head_num", 32),
        ("tp_k_head_num", 4),
        ("tp_v_head_num", 4),
    ],
)
def test_unsupported_layer_contract_falls_back(case, field, value):
    setattr(case.layer, field, value)
    assert_fallback(case)


@pytest.mark.parametrize(
    "override",
    [
        {"graph_mode": True},
        {"special": True},
        {"sinks": None},
        {"block_tables": None},
        {"page_size": 128},
    ],
)
def test_explicit_fallback_arguments(case, override):
    assert_fallback(case, **override)


def test_stream_capture_falls_back(case, monkeypatch):
    monkeypatch.setattr(mod, "is_device_stream_capturing", lambda device: True)
    assert_fallback(case)


def test_torch_compile_falls_back(case, monkeypatch):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert_fallback(case)


def test_prefill_graph_capture_and_replay_scope_falls_back(case, monkeypatch):
    monkeypatch.setattr(mod, "is_in_prefill_graph_scope", lambda: True)
    assert_fallback(case)


@pytest.mark.parametrize(
    "field,value",
    [
        ("pos_encoding_mode", "ALIBI"),
        ("window_anchor_at_start", True),
        ("use_irope", True),
        ("attn_type", SimpleNamespace(name="ENCODER_ONLY")),
    ],
)
def test_special_attention_layers_fall_back(case, field, value):
    setattr(case.layer, field, value)
    assert_fallback(case)


def test_active_speculative_algorithm_falls_back_without_spec_input(case):
    case.batch.spec_algorithm = SimpleNamespace(is_none=lambda: False)
    assert_fallback(case)


def test_rewritten_forward_mode_falls_back(case):
    case.batch._original_forward_mode = ForwardMode.TARGET_VERIFY
    assert_fallback(case)


def test_non_npu_input_falls_back(case, monkeypatch):
    monkeypatch.setattr(mod, "_is_npu_tensor", lambda tensor: False)
    assert_fallback(case)


@pytest.mark.parametrize("target", ["q", "k_cache", "v_cache"])
def test_non_bf16_inputs_fall_back(case, target):
    value = {"q": case.q, "k_cache": case.k, "v_cache": case.v}[target]
    assert_fallback(case, **{target: value.float()})


@pytest.mark.parametrize("target", ["q", "k_cache", "v_cache"])
def test_noncontiguous_input_does_not_copy_entire_cache(case, target):
    value = {"q": case.q, "k_cache": case.k, "v_cache": case.v}[target]
    expanded = torch.empty(*value.shape[:-1], 128, dtype=torch.bfloat16)
    assert_fallback(case, **{target: expanded[..., ::2]})


@pytest.mark.parametrize("sinks_shape", [(32,), (1, 16)])
def test_sinks_must_already_have_local_head_shape(case, sinks_shape):
    assert_fallback(case, sinks=torch.zeros(sinks_shape, dtype=torch.bfloat16))


@pytest.mark.parametrize(
    "query_lens,kv_lens",
    [
        ([0, 2], [120, 65]),
        ([8, 2], [0, 65]),
        ([8, 2], [7, 65]),
        ([8], [128, 65]),
    ],
)
def test_zero_invalid_and_mismatched_lengths_fall_back(case, query_lens, kv_lens):
    case.batch.extend_seq_lens_cpu = query_lens
    case.batch.seq_lens_cpu = torch.tensor(kv_lens)
    assert_fallback(case)


def test_padded_query_rows_fall_back(case):
    assert_fallback(case, q=torch.zeros(11, 16, 64, dtype=torch.bfloat16))


def test_decode_without_cpu_lengths_falls_back_without_sync(case):
    case.batch.forward_mode = ForwardMode.DECODE
    case.batch.seq_lens_cpu = None
    case.batch.global_num_token_non_padded_cpu = 2
    case.q = case.q[:2]
    with patch.object(
        torch.Tensor, "cpu", side_effect=AssertionError("unexpected D2H")
    ):
        assert_fallback(case)


def make_decode_graph_case(case, batch_size=4):
    case.batch.batch_size = batch_size
    case.batch.forward_mode = ForwardMode.DECODE
    case.batch.seq_lens_cpu = None
    case.batch.extend_seq_lens_cpu = None
    case.batch.extend_prefix_lens_cpu = None
    case.batch.global_num_token_non_padded_cpu = batch_size
    case.q = torch.zeros(batch_size, 16, 64, dtype=torch.bfloat16)
    case.table = (torch.arange(batch_size * 3) % 8).int().view(batch_size, 3)
    case.graph_context = case.runner.create_decode_graph_context(batch_size)
    return case


def graph_forward(case, **overrides):
    args = dict(
        q=case.q,
        k_cache=case.k,
        v_cache=case.v,
        sinks=case.sinks,
        block_tables=case.table,
        layer=case.layer,
        forward_batch=case.batch,
        context=case.graph_context,
        page_size=64,
    )
    args.update(overrides)
    return case.runner.forward_decode_graph(**args)


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("window", [-1, 127])
def test_graph_uses_device_lengths_and_capture_safe_metadata_abi(
    case, monkeypatch, batch_size, window
):
    make_decode_graph_case(case, batch_size)
    case.layer.sliding_window_size = window
    lengths = torch.tensor([65] if batch_size == 1 else [63, 65, 128, 0])
    real_size = int((lengths > 0).sum())
    case.batch._original_batch_size = real_size
    case.batch._original_num_tokens = real_size
    case.batch.global_num_token_non_padded_cpu = real_size
    monkeypatch.setattr(mod, "is_device_stream_capturing", lambda device: True)
    # The graph entry must not fall through the eager path or inspect device
    # values on the host. Assertions about values run after restoring methods.
    with (
        patch.object(torch.Tensor, "cpu", side_effect=AssertionError("D2H")),
        patch.object(torch.Tensor, "item", side_effect=AssertionError("scalar D2H")),
        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("list D2H")),
        patch.object(case.runner, "forward", side_effect=AssertionError("eager")),
    ):
        case.runner.prepare_decode_graph(case.graph_context, lengths)
        output = graph_forward(case)
    assert output.shape == (batch_size, 1024)
    assert output.dtype == torch.bfloat16
    meta = case.metadata_op.call_args
    attn = case.attention_op.call_args
    assert meta.args == (16, 2, 64)
    assert meta.kwargs["batch_size"] == batch_size
    assert meta.kwargs["head_dim_v"] == 64
    assert meta.kwargs["is_grad_enabled"] is False
    assert meta.kwargs["cu_seqlens_kv"] is None
    assert attn.kwargs["cu_seqlens_kv"] is None
    for name, expected in (
        ("max_seqlen_q", 1),
        ("max_seqlen_kv", -1),
        ("mask_mode", 3 if window == -1 else 4),
        ("win_left", window),
        ("win_right", -1 if window == -1 else 0),
        ("layout_q", "TND"),
        ("layout_kv", "PA_BBND"),
        ("layout_out", "TND"),
    ):
        assert meta.kwargs[name] == expected
        assert attn.kwargs[name] == expected
    for name, expected in (
        ("cu_seqlens_q", list(range(batch_size + 1))),
        ("seqused_q", [1] if batch_size == 1 else [1, 1, 1, 0]),
        ("seqused_kv", lengths.tolist()),
    ):
        tensor = getattr(case.graph_context, name)
        assert tensor.dtype == torch.int32
        assert tensor.tolist() == expected
        assert meta.kwargs[name] is tensor
        assert attn.kwargs[name] is tensor
    assert attn.kwargs["metadata"] is case.schedules[0]
    assert attn.kwargs["block_table"] is case.table
    assert attn.args[1].data_ptr() == case.k.data_ptr()
    assert attn.args[2].data_ptr() == case.v.data_ptr()


@pytest.mark.parametrize(
    "lengths_by_update",
    [
        [[63], [64], [65], [127], [128], [129], [3], [0], [1]],
        [
            [63, 127, 64, 0], [64, 128, 65, 0], [65, 129, 128, 0],
            [3, 1, 0, 0], [0, 0, 0, 0], [65, 0, 0, 0],
        ],
    ],
)
def test_graph_length_updates_keep_addresses_and_clear_stale_padding(
    case, lengths_by_update
):
    make_decode_graph_case(case, len(lengths_by_update[0]))
    context = case.graph_context
    tensors = {
        name: getattr(context, name)
        for name in ("cu_seqlens_q", "seqused_q", "seqused_kv")
    }
    pointers = {name: tensor.data_ptr() for name, tensor in tensors.items()}
    source = torch.empty(context.batch_size, dtype=torch.int32)
    # Changing the request's page mapping must not require a new graph buffer.
    table_pointer = case.table.data_ptr()
    for update, lengths in enumerate(lengths_by_update):
        source.copy_(torch.tensor(lengths, dtype=torch.int32))
        case.table.fill_(update % 8)
        case.runner.prepare_decode_graph(context, source)
        for name, tensor in tensors.items():
            assert getattr(context, name) is tensor
            assert tensor.data_ptr() == pointers[name]
        assert context.seqused_kv.data_ptr() != source.data_ptr()
        assert context.seqused_q.tolist() == [int(n > 0) for n in lengths]
        assert context.seqused_kv.tolist() == lengths
        assert context.cu_seqlens_q.tolist() == list(range(len(lengths) + 1))
        assert context.max_seqlen_kv == -1
        graph_forward(case)
        assert case.attention_op.call_args.kwargs["block_table"] is case.table
        assert case.table.data_ptr() == table_pointer
    # A recorder stub cannot validate numerical results of an NPU replay.
    assert case.metadata_op.call_count == len(lengths_by_update)


@pytest.mark.parametrize("mode", [ForwardMode.DECODE, ForwardMode.IDLE])
def test_graph_all_padding_is_forwarded_with_zero_used_lengths(case, mode):
    make_decode_graph_case(case)
    case.batch.forward_mode = mode
    case.batch._original_batch_size = 0
    case.batch._original_num_tokens = 0
    case.batch.global_num_token_non_padded_cpu = 0
    case.runner.prepare_decode_graph(
        case.graph_context, torch.zeros(4, dtype=torch.int32)
    )
    assert graph_forward(case).shape == (4, 1024)
    kwargs = case.attention_op.call_args.kwargs
    assert kwargs["cu_seqlens_q"].tolist() == [0, 1, 2, 3, 4]
    assert kwargs["seqused_q"].tolist() == [0, 0, 0, 0]
    assert kwargs["seqused_kv"].tolist() == [0, 0, 0, 0]


def test_graph_metadata_producer_is_reissued_after_each_preparation(case):
    make_decode_graph_case(case)
    context = case.graph_context
    producers = []
    # Two warmups followed by capture: a warmup-produced schedule must never
    # suppress the metadata producer from the actual captured forward.
    for _phase in ("warmup1", "warmup2", "capture"):
        case.runner.prepare_decode_graph(context, torch.tensor([64, 65, 128, 0]))
        assert context.schedules == {}
        for layer_id, window in ((0, -1), (1, 127), (2, -1), (3, 127)):
            case.layer.layer_id = layer_id
            case.layer.sliding_window_size = window
            graph_forward(case)
        calls = case.attention_op.call_args_list[-4:]
        full, swa = (calls[i].kwargs["metadata"] for i in (0, 1))
        assert full is calls[2].kwargs["metadata"]
        assert swa is calls[3].kwargs["metadata"]
        assert full is not swa
        assert all(full is not old and swa is not old for old in producers)
        producers.extend((full, swa))
    assert case.metadata_op.call_count == 6
    assert case.attention_op.call_count == 12


def test_graph_bucket_contexts_and_eager_metadata_do_not_alias(case):
    forward(case)
    eager = case.attention_op.call_args.kwargs
    make_decode_graph_case(case, 1)
    first = case.graph_context
    second = case.runner.create_decode_graph_context(4)
    for name in ("cu_seqlens_q", "seqused_q", "seqused_kv"):
        assert getattr(first, name).data_ptr() != getattr(second, name).data_ptr()
        assert getattr(first, name).data_ptr() != eager[name].data_ptr()
    case.runner.prepare_decode_graph(first, torch.tensor([65]))
    graph_forward(case)
    schedule = case.attention_op.call_args.kwargs["metadata"]
    case.runner.prepare_decode_graph(second, torch.tensor([1, 2, 0, 0]))
    graph_forward(case)
    assert case.attention_op.call_args.kwargs["metadata"] is schedule
    assert eager["seqused_kv"].tolist() == [128, 65]


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("window", [-1, 127])
def test_graph_routes_full_and_swa_when_available(case, available, window):
    if not available:
        case.discovery.return_value = None
    case.runner = mod.CannDenseFlashAttention("cpu")
    make_decode_graph_case(case, 1)
    case.layer.sliding_window_size = window
    if case.graph_context is not None:
        case.runner.prepare_decode_graph(case.graph_context, torch.tensor([65]))
    assert (graph_forward(case) is not None) is available
    assert case.attention_op.call_count == int(available)
    assert case.metadata_op.call_count == int(available)


def test_missing_capability_does_not_allocate_graph_context(case, monkeypatch):
    monkeypatch.delenv("SGLANG_NPU_DENSE_FLASH_ATTN_SINKS", raising=False)
    case.discovery.reset_mock()
    case.discovery.return_value = None
    case.runner = mod.CannDenseFlashAttention("cpu")
    assert case.runner.create_decode_graph_context(4) is None
    case.discovery.assert_called_once_with(torch.device("cpu"))


@pytest.mark.parametrize("batch_size", [0, -1, 2**31])
def test_graph_rejects_invalid_physical_bucket_size(case, batch_size):
    with pytest.raises(ValueError):
        case.runner.create_decode_graph_context(batch_size)


@pytest.mark.parametrize(
    "lengths",
    [
        torch.ones(3, dtype=torch.int32), torch.ones(4, 1, dtype=torch.int32),
        torch.ones(4, dtype=torch.float32), torch.ones(4, dtype=torch.bool),
    ],
)
def test_graph_rejects_bad_static_length_contract(case, lengths):
    make_decode_graph_case(case)
    with pytest.raises((TypeError, ValueError)):
        case.runner.prepare_decode_graph(case.graph_context, lengths)
    case.metadata_op.assert_not_called()
    case.attention_op.assert_not_called()


def test_graph_prepare_rejects_length_buffer_on_another_device(case):
    make_decode_graph_case(case)
    with pytest.raises(ValueError):
        case.runner.prepare_decode_graph(
            case.graph_context, torch.empty(4, dtype=torch.int32, device="meta")
        )


@pytest.mark.parametrize("mismatch", ["query", "batch", "table"])
def test_graph_physical_bucket_shape_mismatch_falls_back(case, mismatch):
    make_decode_graph_case(case)
    case.runner.prepare_decode_graph(case.graph_context, torch.tensor([1, 2, 3, 0]))
    if mismatch == "query":
        case.q = case.q[:3]
    elif mismatch == "batch":
        case.batch.batch_size = 3
    else:
        case.table = case.table[:3]
    assert graph_forward(case) is None
    case.metadata_op.assert_not_called()
    case.attention_op.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("forward_mode", ForwardMode.EXTEND),
        ("forward_mode", ForwardMode.TARGET_VERIFY),
        ("spec_info", object()),
        ("spec_algorithm", SimpleNamespace(is_none=lambda: False)),
        ("_original_forward_mode", ForwardMode.TARGET_VERIFY),
        ("custom_mask", object()), ("cross_attention_custom_mask", object()),
        ("encoder_lens", [1]), ("attn_tp_sequence_sharded", True),
        ("full_prefill_cuda_graph_capture", True),
        ("is_draft_worker", True), ("is_extend_in_batch", True),
    ],
)
def test_graph_unsupported_batches_do_not_invoke_native_ops(case, field, value):
    make_decode_graph_case(case)
    case.runner.prepare_decode_graph(case.graph_context, torch.tensor([1, 2, 3, 0]))
    setattr(case.batch, field, value)
    assert graph_forward(case) is None
    case.metadata_op.assert_not_called()
    case.attention_op.assert_not_called()


@pytest.mark.parametrize("which", ["metadata", "attention"])
def test_graph_native_errors_propagate_without_eager_retry(case, which):
    make_decode_graph_case(case)
    case.runner.prepare_decode_graph(case.graph_context, torch.tensor([1, 2, 3, 0]))
    failure = RuntimeError("native graph operator failed")
    getattr(case, f"{which}_op").side_effect = failure
    with (
        patch.object(case.runner, "forward", side_effect=AssertionError("eager retry")),
        pytest.raises(RuntimeError) as error,
    ):
        graph_forward(case)
    assert error.value is failure


@pytest.mark.parametrize("guard", ["compile", "prefill"])
def test_decode_graph_does_not_enter_compile_or_prefill_graph(case, monkeypatch, guard):
    make_decode_graph_case(case)
    if guard == "compile":
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    else:
        monkeypatch.setattr(mod, "is_in_prefill_graph_scope", lambda: True)
    assert graph_forward(case) is None
    case.metadata_op.assert_not_called()
    case.attention_op.assert_not_called()


@pytest.fixture
def discovery_api(monkeypatch):
    mod.discover_dense_ops.cache_clear()
    api = SimpleNamespace(
        supports_dense_flash_attn_sinks=Mock(return_value=True),
        flash_attn_metadata=Mock(),
        flash_attn=Mock(),
    )
    importer = Mock(return_value=api)
    context = Mock(side_effect=lambda device: nullcontext())
    monkeypatch.setattr(mod.importlib, "import_module", importer)
    monkeypatch.setattr(
        torch, "get_device_module", lambda device: SimpleNamespace(device=context)
    )
    yield SimpleNamespace(api=api, importer=importer, context=context)
    mod.discover_dense_ops.cache_clear()


@pytest.mark.parametrize(
    "missing_module",
    [
        "sgl_kernel_npu",
        "sgl_kernel_npu.operators",
        "sgl_kernel_npu.operators.attention",
    ],
)
def test_discovery_accepts_missing_public_module(discovery_api, missing_module):
    discovery_api.importer.side_effect = ModuleNotFoundError(
        "optional public module is absent", name=missing_module
    )
    device = torch.device("cpu")
    assert mod.discover_dense_ops(device) is None
    assert mod.discover_dense_ops(device) is None
    discovery_api.importer.assert_called_once_with(
        "sgl_kernel_npu.operators.attention"
    )
    discovery_api.api.supports_dense_flash_attn_sinks.assert_not_called()
    discovery_api.context.assert_not_called()


@pytest.mark.parametrize(
    "missing", ["supports_dense_flash_attn_sinks", "flash_attn_metadata", "flash_attn"]
)
def test_discovery_accepts_old_wheel_without_optional_api(discovery_api, missing):
    capability = discovery_api.api.supports_dense_flash_attn_sinks
    delattr(discovery_api.api, missing)
    assert mod.discover_dense_ops(torch.device("cpu")) is None
    capability.assert_not_called()
    discovery_api.context.assert_not_called()


@pytest.mark.parametrize(
    "invalid", ["supports_dense_flash_attn_sinks", "flash_attn_metadata", "flash_attn"]
)
def test_discovery_rejects_noncallable_public_api(discovery_api, invalid):
    setattr(discovery_api.api, invalid, object())
    with pytest.raises(TypeError, match="Invalid sgl_kernel_npu"):
        mod.discover_dense_ops(torch.device("cpu"))
    discovery_api.context.assert_not_called()


def test_discovery_caches_explicitly_unsupported_device(discovery_api):
    discovery_api.api.supports_dense_flash_attn_sinks.return_value = False
    device = torch.device("cpu")
    assert mod.discover_dense_ops(device) is None
    assert mod.discover_dense_ops(device) is None
    discovery_api.api.supports_dense_flash_attn_sinks.assert_called_once()
    discovery_api.context.assert_called_once_with(device)


def test_discovery_is_cached_per_device(discovery_api):
    first, second = torch.device("cpu:0"), torch.device("cpu:1")
    expected = (discovery_api.api.flash_attn_metadata, discovery_api.api.flash_attn)
    assert mod.discover_dense_ops(first) == expected
    assert mod.discover_dense_ops(first) == expected
    assert mod.discover_dense_ops(second) == expected
    assert discovery_api.api.supports_dense_flash_attn_sinks.call_count == 2
    assert discovery_api.context.call_count == 2
    assert discovery_api.context.call_args_list[0].args == (first,)
    assert discovery_api.context.call_args_list[1].args == (second,)


@pytest.mark.parametrize(
    "error_type", [ModuleNotFoundError, ImportError, OSError, RuntimeError]
)
def test_declared_wheel_import_abi_and_native_errors_propagate(
    discovery_api, error_type
):
    failure = error_type("declared optional native bridge is broken")
    discovery_api.api.supports_dense_flash_attn_sinks.side_effect = failure
    with pytest.raises(error_type) as error:
        mod.discover_dense_ops(torch.device("cpu"))
    assert error.value is failure


def test_capability_missing_module_error_is_not_optional_absence(discovery_api):
    # Capability checks run only after the public API was successfully imported.
    failure = ModuleNotFoundError(
        "declared native bridge is broken", name="sgl_kernel_npu.operators.attention"
    )
    discovery_api.api.supports_dense_flash_attn_sinks.side_effect = failure
    with pytest.raises(ModuleNotFoundError) as error:
        mod.discover_dense_ops(torch.device("cpu"))
    assert error.value is failure


@pytest.mark.parametrize("error_type", [ImportError, OSError, RuntimeError])
def test_public_module_initialization_errors_are_not_optional_absence(
    discovery_api, error_type
):
    failure = error_type("sgl_kernel_npu public module failed to initialize")
    discovery_api.importer.side_effect = failure
    with pytest.raises(error_type) as error:
        mod.discover_dense_ops(torch.device("cpu"))
    assert error.value is failure


@pytest.mark.parametrize(
    "missing_dependency",
    [
        None,
        "torch_npu",
        "sgl_kernel_npu._third_party.sgl_ops_transformer.ops",
        "sgl_kernel_npu.operators.attention.flash_attn",
    ],
)
def test_public_module_nested_missing_dependency_propagates(
    discovery_api, missing_dependency
):
    failure = ModuleNotFoundError(
        "installed public module has a missing dependency", name=missing_dependency
    )
    discovery_api.importer.side_effect = failure
    with pytest.raises(ModuleNotFoundError) as error:
        mod.discover_dense_ops(torch.device("cpu"))
    assert error.value is failure
    discovery_api.api.supports_dense_flash_attn_sinks.assert_not_called()
    discovery_api.context.assert_not_called()


def test_compressed_mask_has_fixed_abi_shape_and_is_cached():
    device = torch.device("cpu")
    mask = mod.get_compressed_mask(device)
    assert mask is mod.get_compressed_mask(device)
    assert mask.shape == (2048, 2048)
    assert mask.dtype == torch.int8
    assert mask[0, 0].item() == mask[-1, -1].item() == mask[-1, 0].item() == 0
    assert mask[0, -1].item() == 1


def backend_ast():
    source = Path(mod.__file__).with_name("ascend_backend.py")
    tree = ast.parse(source.read_text())
    backend = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AscendAttnBackend"
    )
    return source, backend


def backend_method(name, namespace):
    """Exercise real orchestration without importing device-only backend workers."""
    source = Path(mod.__file__).with_name("ascend_backend.py")
    return isolated_class_method(source, "AscendAttnBackend", name, namespace)


def isolated_class_method(source, class_name, name, namespace):
    tree = ast.parse(source.read_text())
    backend = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    method = next(
        node
        for node in backend.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    method.decorator_list = []
    exec(
        compile(
            ast.Module(body=[method], type_ignores=[]),
            str(source),
            "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    return namespace[name]


def npu_graph_runner_method(name, namespace):
    source = (
        Path(mod.__file__).parents[1]
        / "graph_runner"
        / "npu_cudagraph_backend.py"
    )
    return isolated_class_method(source, "NPUCudaGraphBackend", name, namespace)


@pytest.mark.parametrize("batch_size,raw_bs", [(1, 1), (4, 4), (4, 3), (4, 0), (1, 0)])
@pytest.mark.parametrize("selected", [False, True])
def test_npu_replay_skips_host_rebinding_only_for_selected_dense_bucket(
    batch_size, raw_bs, selected
):
    # Isolate optional imports inside replay(); no device backend is loaded.
    draft_class = type("DraftRunner", (), {})
    extend_class = type("DraftExtendRunner", (), {})
    multi_layer = SimpleNamespace(
        MultiLayerEagleDraftExtendCudaGraphRunner=type("MultiLayerRunner", (), {})
    )
    imports = {
        "sglang.srt.speculative": SimpleNamespace(
            multi_layer_eagle_draft_extend_cuda_graph_runner=multi_layer
        ),
        "sglang.srt.speculative.eagle_draft_cuda_graph_runner": SimpleNamespace(
            EAGLEDraftCudaGraphRunner=draft_class
        ),
        "sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner": SimpleNamespace(
            EAGLEDraftExtendCudaGraphRunner=extend_class
        ),
    }
    selector = Mock(return_value=selected)
    attention = SimpleNamespace(
        needs_cpu_seq_lens=True,
        use_quant_flash_attn=False,
        uses_cann_dense_decode_graph=selector,
    )
    graph = Mock()
    runner = SimpleNamespace(
        bs=batch_size,
        attn_backend=attention,
        model_runner=SimpleNamespace(model_config=SimpleNamespace(hf_config=object())),
    )
    state = SimpleNamespace(
        _decode_runner=runner,
        _graphs={batch_size: graph},
        _outputs={batch_size: "captured output"},
        _decode_update_lengths=Mock(return_value=[65] * batch_size),
        get_update_attr_name=Mock(return_value="actual_seq_lengths_kv"),
        replay_with_input_update=Mock(return_value="legacy output"),
    )
    batch = SimpleNamespace(batch_size=raw_bs, seq_lens_cpu=None)
    replay = npu_graph_runner_method(
        "replay",
        dict(is_deepseek_dsa=lambda cfg: False, is_deepseek_v4=lambda cfg: False),
    )
    with patch.dict("sys.modules", imports):
        output = replay(state, batch_size, batch)
    selector.assert_called_once_with(batch_size)
    if selected:
        assert output == "captured output"
        state._decode_update_lengths.assert_not_called()
        state.replay_with_input_update.assert_not_called()
        graph.replay.assert_called_once_with()
    else:
        assert output == "legacy output"
        state._decode_update_lengths.assert_called_once_with(batch)
        state.replay_with_input_update.assert_called_once_with(
            batch_size,
            seq_lens=[65] * batch_size,
            attr_name="actual_seq_lengths_kv",
            attr_type=[],
        )
        graph.replay.assert_not_called()


@pytest.fixture
def backend_case(case):
    swa_k, swa_v = torch.full_like(case.k, 2), torch.full_like(case.v, 3)
    swa_table = torch.tensor([[1, 5], [3, 0]], dtype=torch.int32)
    case.forward_metadata = SimpleNamespace(
        block_tables=case.table,
        block_tables_swa=swa_table,
        seq_lens=case.batch.seq_lens_cpu.int(),
        seq_lens_cpu_int=case.batch.seq_lens_cpu.int(),
        extend_seq_lens=torch.tensor([8, 2], dtype=torch.int32),
        extend_seq_lens_cpu_int=torch.tensor([8, 2], dtype=torch.int32),
        swa_out_cache_loc=torch.arange(10),
        cann_dense_decode=None,
    )
    case.batch.seq_lens = case.batch.seq_lens_cpu
    case.batch.out_cache_loc = torch.arange(10)
    case.batch.encoder_out_cache_loc = None
    pool = SimpleNamespace(
        get_key_buffer=Mock(
            side_effect=lambda layer_id: case.k if layer_id == 0 else swa_k
        ),
        get_value_buffer=Mock(
            side_effect=lambda layer_id: case.v if layer_id == 0 else swa_v
        ),
        set_kv_buffer=Mock(),
    )
    backend = SimpleNamespace(
        use_mla=False,
        use_fia=False,
        use_fa=False,
        use_alibi=False,
        use_quant_flash_attn=False,
        is_dllm_model=False,
        graph_mode=False,
        enable_torch_compile=False,
        dense_mla_dcp_target=False,
        attn_cp_size=1,
        is_hybrid_swa=True,
        runner_ids=None,
        page_size=64,
        token_to_kv_pool=pool,
        forward_metadata=case.forward_metadata,
        cann_dense_sinks=case.runner,
        fia_mask=case.mask,
        mask=case.mask,
        _can_use_tnd=lambda layer: False,
        forward_decode_graph=Mock(return_value=object()),
    )
    swa_selector = backend_method("_is_swa_layer", {})
    backend._is_swa_layer = lambda layer: swa_selector(backend, layer)
    old = Mock(side_effect=lambda q, *args: q.reshape(q.shape[0], -1) - 1)

    def fia(*args, **kwargs):
        query = args[0] if args else kwargs["query"]
        return query + 2, None

    native = Mock(side_effect=lambda **kwargs: kwargs["out"].zero_())
    npu = SimpleNamespace(
        npu_fused_infer_attention_score_v2=Mock(side_effect=fia),
        _npu_flash_attention_qlens=native,
        _npu_paged_attention=native,
    )
    namespace = dict(
        torch=torch,
        torch_npu=npu,
        is_mla_preprocess_enabled=lambda: False,
        window_write_locs=lambda runner_ids, locs: locs,
        KVWriteLoc=lambda locs, **kwargs: (locs, kwargs),
        AttentionType=SimpleNamespace(ENCODER_ONLY=object()),
        attention_sinks_prefill=old,
        attention_sinks=old,
    )
    return SimpleNamespace(
        case=case,
        backend=backend,
        pool=pool,
        old=old,
        npu=npu,
        native=native,
        namespace=namespace,
        swa_k=swa_k,
        swa_v=swa_v,
        swa_table=swa_table,
    )


def run_backend(state, stage):
    case, backend = state.case, state.backend
    if stage == "decode":
        case.batch.forward_mode = ForwardMode.DECODE
        case.q = case.q[:2]
        case.batch.global_num_token_non_padded_cpu = 2
        case.batch.out_cache_loc = case.batch.out_cache_loc[:2]
    method = backend_method(f"forward_{stage}", state.namespace)
    return method(
        backend,
        case.q,
        case.q[:, :2],
        case.q[:, :2],
        case.layer,
        case.batch,
        sinks=case.sinks,
    )


@pytest.mark.parametrize("stage", ["extend", "decode"])
@pytest.mark.parametrize("swa", [False, True])
@pytest.mark.parametrize("supported", [False, True])
def test_backend_keeps_pool_page_table_pair_and_writes_kv_once(
    backend_case, stage, swa, supported
):
    state, case = backend_case, backend_case.case
    case.layer.layer_id = int(swa)
    case.layer.sliding_window_size = 127 if swa else -1
    if not supported:
        case.runner.ops = None
    events = Mock()
    events.attach_mock(state.pool.set_kv_buffer, "write")
    events.attach_mock(case.metadata_op, "metadata")
    events.attach_mock(case.attention_op, "cann")
    events.attach_mock(state.old, "triton")
    output = run_backend(state, stage)
    assert output.shape == (case.q.shape[0], 1024)
    state.pool.set_kv_buffer.assert_called_once()
    assert events.mock_calls[0][0] == "write"
    state.pool.get_key_buffer.assert_called_once_with(case.layer.layer_id)
    state.pool.get_value_buffer.assert_called_once_with(case.layer.layer_id)
    expected_k = state.swa_k if swa else case.k
    expected_v = state.swa_v if swa else case.v
    expected_table = state.swa_table if swa else case.table
    if supported:
        state.old.assert_not_called()
        case.attention_op.assert_called_once()
        call = case.attention_op.call_args
        assert call.kwargs["block_table"] is expected_table
    else:
        case.attention_op.assert_not_called()
        state.old.assert_called_once()
        call = state.old.call_args
        table_index = 5 if stage == "extend" else 4
        assert call.args[table_index] is expected_table
    assert call.args[1].data_ptr() == expected_k.data_ptr()
    assert call.args[2].data_ptr() == expected_v.data_ptr()


@pytest.mark.parametrize("stage", ["extend", "decode"])
def test_explicit_fia_bypasses_cann_even_when_available(backend_case, stage):
    backend_case.backend.use_fia = True
    run_backend(backend_case, stage)
    backend_case.case.metadata_op.assert_not_called()
    backend_case.case.attention_op.assert_not_called()
    backend_case.old.assert_not_called()
    assert backend_case.npu.npu_fused_infer_attention_score_v2.called


@pytest.mark.parametrize("stage", ["extend", "decode"])
def test_backend_without_sinks_keeps_existing_native_path(backend_case, stage):
    backend_case.case.sinks = None
    run_backend(backend_case, stage)
    backend_case.case.metadata_op.assert_not_called()
    backend_case.case.attention_op.assert_not_called()
    backend_case.old.assert_not_called()
    backend_case.native.assert_called_once()


def test_backend_graph_decode_delegates_to_dedicated_graph_entry(backend_case):
    backend_case.backend.graph_mode = True
    result = run_backend(backend_case, "decode")
    assert result is backend_case.backend.forward_decode_graph.return_value
    backend_case.backend.forward_decode_graph.assert_called_once()
    backend_case.case.metadata_op.assert_not_called()
    backend_case.case.attention_op.assert_not_called()
    backend_case.old.assert_not_called()


@pytest.mark.parametrize("stage", ["extend", "decode"])
def test_backend_cann_execution_error_does_not_retry_triton(backend_case, stage):
    failure = RuntimeError("selected CANN operator execution failed")
    backend_case.case.attention_op.side_effect = failure
    with pytest.raises(RuntimeError) as error:
        run_backend(backend_case, stage)
    assert error.value is failure
    backend_case.old.assert_not_called()
    backend_case.pool.set_kv_buffer.assert_called_once()


@pytest.mark.parametrize(
    "disabled_field,disabled_value",
    [
        (None, None),
        ("has_attention_sinks", False),
        ("use_fia", True),
        ("use_mla", True),
        ("use_quant_flash_attn", True),
        ("is_draft_worker", True),
        ("enable_torch_compile", True),
        ("is_dllm_model", True),
        ("attn_cp_size", 2),
        ("dcp_size", 2),
        ("kv_cache_dtype", torch.int8),
        ("spec_algorithm", SimpleNamespace(is_none=lambda: False)),
    ],
)
def test_backend_initialization_discovers_only_supported_sink_models(
    case, monkeypatch, disabled_field, disabled_value
):
    monkeypatch.delenv("SGLANG_NPU_DENSE_FLASH_ATTN_SINKS", raising=False)
    backend = SimpleNamespace(
        device="cpu",
        use_fia=False,
        use_mla=False,
        use_quant_flash_attn=False,
        is_draft_worker=False,
        enable_torch_compile=False,
        is_dllm_model=False,
        attn_cp_size=1,
        dcp_size=1,
        kv_cache_dtype=torch.bfloat16,
    )
    runner = SimpleNamespace(
        spec_algorithm=SimpleNamespace(is_none=lambda: True),
        model_config=SimpleNamespace(has_attention_sinks=True),
    )
    if disabled_field == "spec_algorithm":
        runner.spec_algorithm = disabled_value
    elif disabled_field == "has_attention_sinks":
        runner.model_config.has_attention_sinks = disabled_value
    elif disabled_field is not None:
        setattr(backend, disabled_field, disabled_value)
    source, cls = backend_ast()
    init = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    assignment = next(
        node
        for node in ast.walk(init)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "CannDenseFlashAttention"
    )
    namespace = dict(
        self=backend,
        model_runner=runner,
        torch=torch,
        CannDenseFlashAttention=mod.CannDenseFlashAttention,
    )
    case.discovery.reset_mock()
    exec(
        compile(ast.Module(body=[assignment], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    if disabled_field is None:
        assert backend.cann_dense_sinks.ops == (case.metadata_op, case.attention_op)
        case.discovery.assert_called_once_with(torch.device("cpu"))
    else:
        assert backend.cann_dense_sinks.ops is None
        case.discovery.assert_not_called()


@pytest.mark.parametrize(
    "unsupported",
    [None, "unavailable", "model", "dtype", "page_size", "head_dim", "heads", "offload"],
)
def test_graph_eligibility_is_limited_to_supported_gpt_oss_configuration(unsupported):
    hf_config = SimpleNamespace(model_type="gpt_oss", head_dim=64)
    config = SimpleNamespace(
        hf_config=hf_config,
        get_num_attention_heads=lambda tp: 16,
        get_num_kv_heads=lambda tp: 2,
    )
    backend = SimpleNamespace(
        cann_dense_sinks=SimpleNamespace(ops=(object(), object())),
        model_dtype=torch.bfloat16,
        page_size=64,
        enable_sparsity_driven_kv_offload=False,
    )
    if unsupported == "unavailable":
        backend.cann_dense_sinks.ops = None
    elif unsupported == "model":
        hf_config.model_type = "qwen3"
    elif unsupported == "dtype":
        backend.model_dtype = torch.float32
    elif unsupported == "page_size":
        backend.page_size = 128
    elif unsupported == "head_dim":
        hf_config.head_dim = 128
    elif unsupported == "heads":
        config.get_num_attention_heads = lambda tp: 32
    elif unsupported == "offload":
        backend.enable_sparsity_driven_kv_offload = True
    source, cls = backend_ast()
    init = next(node for node in cls.body if getattr(node, "name", None) == "__init__")
    assignment = next(
        node
        for node in ast.walk(init)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute)
            and target.attr == "use_cann_dense_decode_graph"
            for target in node.targets
        )
    )
    exec(
        compile(ast.Module(body=[assignment], type_ignores=[]), str(source), "exec"),
        dict(
            self=backend, config=config, torch=torch,
            get_parallel=lambda: SimpleNamespace(attn_tp_size=4),
        ),
    )
    assert backend.use_cann_dense_decode_graph is (unsupported is None)


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("swa", [False, True])
def test_backend_graph_route_keeps_selected_pool_and_fallback(
    backend_case, available, swa
):
    state, case = backend_case, backend_case.case
    if not available:
        case.discovery.return_value = None
    case.runner = mod.CannDenseFlashAttention("cpu")
    state.backend.cann_dense_sinks = case.runner
    state.backend.graph_mode = True
    case.layer.layer_id = int(swa)
    case.layer.sliding_window_size = 127 if swa else -1
    context = case.runner.create_decode_graph_context(2)
    state.backend.forward_metadata.cann_dense_decode = context
    if context is not None:
        case.runner.prepare_decode_graph(context, torch.tensor([128, 65]))
    state.backend.forward_decode_graph = backend_method(
        "forward_decode_graph", state.namespace
    ).__get__(state.backend)
    events = Mock()
    events.attach_mock(state.pool.set_kv_buffer, "write")
    events.attach_mock(case.metadata_op, "metadata")
    events.attach_mock(case.attention_op, "cann")
    events.attach_mock(state.old, "triton")
    with patch.object(case.runner, "forward", side_effect=AssertionError("eager")):
        assert run_backend(state, "decode").shape == (2, 1024)
    state.pool.set_kv_buffer.assert_called_once()
    assert events.mock_calls[0][0] == "write"
    if available:
        state.old.assert_not_called()
        case.attention_op.assert_called_once()
        call = case.attention_op.call_args
        table = call.kwargs["block_table"]
    else:
        case.attention_op.assert_not_called()
        state.old.assert_called_once()
        call = state.old.call_args
        table = call.args[4]
    assert table is (state.swa_table if swa else case.table)
    assert call.args[1].data_ptr() == (state.swa_k if swa else case.k).data_ptr()
    assert call.args[2].data_ptr() == (state.swa_v if swa else case.v).data_ptr()


@pytest.fixture
def graph_metadata_case(case):
    make_decode_graph_case(case)
    case.batch.seq_lens = torch.tensor([65, 129, 0, 0], dtype=torch.int64)
    case.batch.req_pool_indices = torch.tensor([1, 2, 9999, -9999])
    case.batch.out_cache_loc = torch.tensor([10, 20, 9999, -9999])
    request_pool = torch.full((3, 129), -777, dtype=torch.int64)
    request_pool[:, [0, 64, 128]] = torch.tensor(
        [[0, 64, 128], [64, 128, 192], [256, 320, 384]]
    )
    backend = SimpleNamespace(
        use_cann_dense_decode_graph=True,
        graph_mode=False,
        is_hybrid_swa=True,
        use_sliding_window_kv_pool=True,
        needs_cpu_seq_lens=True,
        page_size=64,
        max_kv_len=129,
        cann_dense_sinks=case.runner,
        req_to_token=request_pool,
        full_to_swa_index_mapping=torch.arange(512) + 64,
        cuda_graph_swa_out_cache_loc=torch.full((4,), -1, dtype=torch.int64),
        graph_metadata={
            "block_tables": torch.full((4, 3), -1, dtype=torch.int32),
            "block_tables_swa": torch.full((4, 3), -1, dtype=torch.int32),
            "cann_dense_page_starts": torch.tensor([0, 64, 128]),
        },
        token_to_kv_pool=SimpleNamespace(
            translate_loc_from_full_to_swa=Mock(side_effect=lambda locs: locs + 64)
        ),
        _create_forward_metadata=lambda: SimpleNamespace(
            cann_dense_decode=None, swa_out_cache_loc=None
        ),
        _init_cuda_graph_metadata=Mock(),
        _apply_cuda_graph_metadata=Mock(),
    )
    for name in (
        "_can_capture_cann_dense_decode", "uses_cann_dense_decode_graph",
        "_init_cann_dense_decode_graph_metadata", "init_forward_metadata_out_graph",
        "init_forward_metadata_in_graph",
    ):
        setattr(backend, name, backend_method(name, dict(torch=torch)).__get__(backend))
    backend.init_forward_metadata_out_graph(case.batch, in_capture=True)
    case.graph_context = backend.forward_metadata.cann_dense_decode
    return SimpleNamespace(case=case, backend=backend)


@pytest.mark.parametrize("raw_bs", [4, 3, 0])
def test_graph_outside_replay_binds_bucket_without_reading_raw_lengths(
    graph_metadata_case, raw_bs
):
    state = graph_metadata_case
    backend, case = state.backend, state.case
    metadata = backend.forward_metadata
    # The replay view has padded batch_size but still carries live write slots.
    case.batch.out_cache_loc = torch.empty(raw_bs, dtype=torch.int64)
    case.batch.seq_lens_cpu = None
    if raw_bs == 0:
        case.batch.forward_mode = ForwardMode.IDLE
    with (
        patch.object(torch.Tensor, "cpu", side_effect=AssertionError("D2H")),
        patch.object(case.runner, "prepare_decode_graph") as prepare,
    ):
        backend.init_forward_metadata_out_graph(case.batch, in_capture=False)
    assert backend.forward_metadata is metadata
    assert backend.graph_mode is True
    prepare.assert_not_called()
    backend._init_cuda_graph_metadata.assert_not_called()
    backend._apply_cuda_graph_metadata.assert_not_called()
    case.metadata_op.assert_not_called()


def test_graph_prologue_refreshes_page_mappings_and_masks_invalid_padding(
    graph_metadata_case,
):
    state = graph_metadata_case
    backend, case = state.backend, state.case
    metadata = backend.forward_metadata
    buffers = [
        metadata.block_tables, metadata.block_tables_swa, metadata.swa_out_cache_loc,
        case.graph_context.seqused_q, case.graph_context.seqused_kv,
    ]
    pointers = [tensor.data_ptr() for tensor in buffers]
    updates = [
        ([65, 129, 0, 0], [1, 2, 9999, -9999], [10, 20, 9999, -9999],
         [[1, 2, 0], [4, 5, 6], [0, 0, 0], [0, 0, 0]],
         [[2, 3, 0], [5, 6, 7], [0, 0, 0], [0, 0, 0]], [74, 84, 0, 0]),
        ([64, 128, 0, 0], [2, 1, -9999, 9999], [30, 40, -9999, 9999],
         [[4, 0, 0], [1, 2, 0], [0, 0, 0], [0, 0, 0]],
         [[5, 0, 0], [2, 3, 0], [0, 0, 0], [0, 0, 0]], [94, 104, 0, 0]),
        ([0, 0, 0, 0], [-9999, 9999, 9999, -9999], [9999, -9999, -9999, 9999],
         [[0, 0, 0]] * 4, [[0, 0, 0]] * 4, [0, 0, 0, 0]),
    ]
    for lengths, requests, writes, full, swa, swa_writes in updates:
        case.batch.seq_lens.copy_(torch.tensor(lengths))
        case.batch.req_pool_indices.copy_(torch.tensor(requests))
        case.batch.out_cache_loc.copy_(torch.tensor(writes))
        with (
            patch.object(torch.Tensor, "cpu", side_effect=AssertionError("D2H")),
            patch.object(torch.Tensor, "item", side_effect=AssertionError("D2H")),
            patch.object(torch.Tensor, "tolist", side_effect=AssertionError("D2H")),
        ):
            backend.init_forward_metadata_in_graph(case.batch)
        current_buffers = [
            metadata.block_tables, metadata.block_tables_swa,
            metadata.swa_out_cache_loc, case.graph_context.seqused_q,
            case.graph_context.seqused_kv,
        ]
        assert [tensor.data_ptr() for tensor in current_buffers] == pointers
        assert metadata.seq_lens is case.graph_context.seqused_kv
        assert metadata.seq_lens.tolist() == lengths
        assert metadata.block_tables.tolist() == full
        assert metadata.block_tables_swa.tolist() == swa
        assert metadata.swa_out_cache_loc.tolist() == swa_writes
    backend._apply_cuda_graph_metadata.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("forward_mode", ForwardMode.TARGET_VERIFY),
        ("forward_mode", ForwardMode.EXTEND),
        ("spec_info", object()),
        ("spec_algorithm", SimpleNamespace(is_none=lambda: False)),
        ("_original_forward_mode", ForwardMode.TARGET_VERIFY),
        ("is_extend_in_batch", True),
        ("full_prefill_cuda_graph_capture", True),
    ],
)
def test_backend_graph_qualification_rejects_nonordinary_batches(
    graph_metadata_case, field, value
):
    state = graph_metadata_case
    setattr(state.case.batch, field, value)
    assert not state.backend._can_capture_cann_dense_decode(state.case.batch)


def test_npu_warmups_and_capture_each_record_fresh_metadata_producers(
    graph_metadata_case,
):
    state = graph_metadata_case
    case, attention = state.case, state.backend
    capture_active = False
    producer_phases = []
    create_metadata = case.metadata_op.side_effect

    def metadata(*args, **kwargs):
        producer_phases.append(capture_active)
        return create_metadata(*args, **kwargs)

    case.metadata_op.side_effect = metadata
    shared_source = (
        Path(mod.__file__).parents[3]
        / "model_executor" / "runner" / "decode_cuda_graph_runner.py"
    )
    shared_prep = isolated_class_method(
        shared_source, "DecodeCudaGraphRunner", "_run_in_graph_metadata_prep", {}
    )
    shared_runner = SimpleNamespace(
        _metadata_prep_fork_resolved=True,
        _metadata_prep_fork=None,
        _record_in_graph_metadata_prep_done=Mock(),
    )

    def forward_fn():
        shared_prep(shared_runner, attention, case.batch)
        for layer_id, window in ((0, -1), (1, 127), (2, -1), (3, 127)):
            case.layer.layer_id = layer_id
            case.layer.sliding_window_size = window
            output = graph_forward(case)
        return output

    class CaptureScope:
        def __enter__(self):
            nonlocal capture_active
            capture_active = True

        def __exit__(self, *exc):
            nonlocal capture_active
            capture_active = False

    graph = Mock()
    fake_npu = SimpleNamespace(
        NPUGraph=Mock(return_value=graph),
        graph=Mock(side_effect=lambda *args, **kwargs: CaptureScope()),
    )
    backend = SimpleNamespace(
        _device_module=SimpleNamespace(synchronize=Mock()),
        _tp_group=SimpleNamespace(barrier=Mock()),
        _memory_saver_adapter=None,
        _pool=object(),
        _capture_stream=object(),
        _graphs={},
        _outputs={},
    )
    capture = npu_graph_runner_method(
        "_capture_one", dict(torch=SimpleNamespace(npu=fake_npu))
    )
    with patch.dict("sys.modules", {"torch_npu": SimpleNamespace()}):
        capture(backend, "bs4", forward_fn)
    assert producer_phases == [False, False, False, False, True, True]
    assert case.metadata_op.call_count == 6
    assert case.attention_op.call_count == 12
    assert shared_runner._record_in_graph_metadata_prep_done.call_count == 3
    assert backend._graphs["bs4"] is graph
    assert backend._outputs["bs4"].shape == (4, 1024)
    assert backend._device_module.synchronize.call_count == 2
    assert backend._tp_group.barrier.call_count == 2
