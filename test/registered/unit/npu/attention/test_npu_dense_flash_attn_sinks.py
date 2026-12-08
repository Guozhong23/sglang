"""CPU contract coverage; no backend import, NPU execution, or native numerics."""

import ast
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class Mode(Enum):
    EXTEND = auto()
    MIXED = auto()
    DECODE = auto()
    IDLE = auto()
    TARGET_VERIFY = auto()

    def is_decode_or_idle(self):
        return self in (self.DECODE, self.IDLE)


@pytest.fixture(scope="module")
def source_tree():
    root = Path(__file__).resolve().parents[5]
    path = root / "python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py"
    return ast.parse(path.read_text())


@pytest.fixture(scope="module")
def source(source_tree):
    return next(
        node
        for node in source_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AscendAttnBackend"
    )


@pytest.fixture
def harness(source, source_tree):
    """Extract the adapter, metadata owner, graph hook and capability init tail."""
    methods = {
        node.name: node for node in source.body if isinstance(node, ast.FunctionDef)
    }
    init_body = methods["__init__"].body
    start = next(
        i
        for i, node in enumerate(init_body)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "supports_dense_flash_attn"
            for target in node.targets
        )
    )
    init = ast.parse("def initialize(self, model_runner): pass").body[0]
    init.body = init_body[start:]
    schedules = []

    def metadata(*args, **kwargs):
        schedules.append(torch.empty(1, dtype=torch.int32))
        return schedules[-1]

    api = SimpleNamespace(
        supports_dense_flash_attn_sinks=Mock(return_value=True),
        flash_attn_metadata=Mock(side_effect=metadata),
    )
    api.flash_attn = Mock(
        side_effect=lambda q, k, v, **kw: (
            q.new_ones((q.shape[0], q.shape[1], v.shape[-1])),
            torch.empty(0),
        )
    )
    namespace = dict(
        __name__=__name__,
        dataclass=dataclass,
        field=field,
        torch=torch,
        npu_attention=api,
        ForwardMode=Mode,
        is_in_prefill_graph_scope=Mock(return_value=False),
        logger=Mock(),
    )
    metadata_class = next(
        node
        for node in source_tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ForwardMetadata"
    )
    module = ast.Module(
        body=[
            *ast.parse("from __future__ import annotations").body,
            metadata_class,
            init,
            methods["_forward_dense_flash_attn"],
            methods["init_forward_metadata_in_graph"],
        ],
        type_ignores=[],
    )
    code = compile(ast.fix_missing_locations(module), "<dense-adapter>", "exec")
    exec(code, namespace)
    return SimpleNamespace(api=api, namespace=namespace, schedules=schedules)


def make_case(
    harness,
    *,
    mode=Mode.EXTEND,
    heads=32,
    kv_heads=4,
    dims=(64, 64),
    page=64,
    dtype=torch.bfloat16,
):
    qdim, vdim = dims
    lengths = torch.tensor([128, 65], dtype=torch.int64)
    backend = SimpleNamespace(
        use_dense_flash_attn=True,
        page_size=page,
        dense_flash_attn_mask=torch.ones(2048, 2048, dtype=torch.int8).triu(1),
        forward_metadata=harness.namespace["ForwardMetadata"](
            seq_lens=lengths,
            extend_seq_lens=torch.tensor([8, 2], dtype=torch.int64),
        ),
    )
    backend._forward_dense_flash_attn = MethodType(
        harness.namespace["_forward_dense_flash_attn"], backend
    )
    backend.init_forward_metadata_in_graph = MethodType(
        harness.namespace["init_forward_metadata_in_graph"], backend
    )
    tokens = 2 if mode.is_decode_or_idle() else 10
    case = SimpleNamespace(
        backend=backend,
        q=torch.zeros(tokens, heads * qdim, dtype=dtype),
        k=torch.zeros(16, page, kv_heads, qdim, dtype=dtype),
        v=torch.zeros(16, page, kv_heads, vdim, dtype=dtype),
        sinks=torch.zeros(heads, dtype=dtype),
        table=torch.zeros(2, (128 + page - 1) // page, dtype=torch.int32),
        layer=SimpleNamespace(
            tp_q_head_num=heads,
            tp_k_head_num=kv_heads,
            tp_v_head_num=kv_heads,
            qk_head_dim=qdim,
            v_head_dim=vdim,
            scaling=0.125,
            sliding_window_size=-1,
        ),
        batch=SimpleNamespace(
            forward_mode=mode,
            spec_info=None,
            full_prefill_cuda_graph_capture=False,
            extend_seq_lens_cpu=[8, 2],
            seq_lens_cpu=None,
        ),
    )
    case.args = lambda: (
        case.q,
        case.k,
        case.v,
        case.sinks,
        case.table,
        case.layer,
        case.batch,
    )
    return case


def invoke(case):
    # The adapter must use device lengths, without a new D2H or scalar read.
    with (
        patch.object(torch.Tensor, "cpu", side_effect=AssertionError("D2H")),
        patch.object(torch.Tensor, "item", side_effect=AssertionError("scalar read")),
        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("host list")),
    ):
        return case.backend._forward_dense_flash_attn(*case.args())


@pytest.mark.parametrize("mode", [Mode.EXTEND, Mode.MIXED, Mode.DECODE])
@pytest.mark.parametrize(
    "window,mask,left,right",
    [(-1, 3, -1, -1), (None, 3, -1, -1), (127, 4, 127, 0)],
)
def test_lengths_prefix_and_shared_metadata_arguments(
    harness, mode, window, mask, left, right
):
    case = make_case(harness, mode=mode)
    case.layer.sliding_window_size = window
    output = invoke(case)
    meta = harness.api.flash_attn_metadata.call_args
    attn = harness.api.flash_attn.call_args
    assert meta.args == (32, 4, 64)
    assert meta.kwargs["batch_size"] == 2
    assert meta.kwargs["head_dim_v"] == 64
    assert meta.kwargs["is_grad_enabled"] is False
    common = {
        k: v
        for k, v in meta.kwargs.items()
        if k not in ("batch_size", "head_dim_v", "is_grad_enabled")
    }
    for name, value in common.items():
        if isinstance(value, torch.Tensor):
            assert attn.kwargs[name] is value
            assert value.dtype == torch.int32
        else:
            assert attn.kwargs[name] == value
    assert common["cu_seqlens_q"].tolist() == (
        [0, 1, 2] if mode == Mode.DECODE else [0, 8, 10]
    )
    assert common["seqused_q"].tolist() == ([1, 1] if mode == Mode.DECODE else [8, 2])
    assert common["seqused_kv"].tolist() == [128, 65]  # Prefix lengths are [120, 63].
    assert common["cu_seqlens_kv"] is None
    assert common["max_seqlen_q"] == (1 if mode == Mode.DECODE else 8)
    assert common["max_seqlen_kv"] == -1
    assert tuple(common[k] for k in ("mask_mode", "win_left", "win_right")) == (
        mask,
        left,
        right,
    )
    assert tuple(common[k] for k in ("layout_q", "layout_kv", "layout_out")) == (
        "TND",
        "PA_BBND",
        "TND",
    )
    assert attn.kwargs["metadata"] is harness.schedules[-1]
    assert attn.kwargs["block_table"] is case.table
    assert attn.kwargs["attn_mask"] is case.backend.dense_flash_attn_mask
    assert attn.kwargs["sinks"].dtype == torch.float32
    assert attn.kwargs["softmax_scale"] == case.layer.scaling
    assert attn.kwargs["return_softmax_lse"] is False
    assert output.shape == (case.q.shape[0], 32 * 64)
    assert output.dtype == case.q.dtype


@pytest.mark.parametrize(
    "dims,heads,kv_heads,page,dtype",
    [
        ((64, 64), 32, 4, 16, torch.float16),
        ((72, 72), 3, 1, 64, torch.bfloat16),
        ((128, 128), 3, 3, 128, torch.float16),
        ((256, 256), 8, 1, 1024, torch.bfloat16),
        ((192, 128), 8, 1, 128, torch.float16),
    ],
)
def test_native_geometry_without_model_allowlist(
    harness, dims, heads, kv_heads, page, dtype
):
    case = make_case(
        harness, dims=dims, heads=heads, kv_heads=kv_heads, page=page, dtype=dtype
    )
    case.q = case.q.t().contiguous().t()
    output = invoke(case)
    meta = harness.api.flash_attn_metadata.call_args
    attn = harness.api.flash_attn.call_args
    assert meta.args == (heads, kv_heads, dims[0])
    assert meta.kwargs["head_dim_v"] == dims[1]
    assert [tuple(t.shape) for t in attn.args] == [
        (10, heads, dims[0]),
        (16, page, kv_heads, dims[0]),
        (16, page, kv_heads, dims[1]),
    ]
    assert attn.args[0].is_contiguous()
    assert output.shape == (10, heads * dims[1])


@pytest.mark.parametrize(
    "mode,lengths,used",
    [
        (Mode.DECODE, [128, 65], [1, 1]),
        (Mode.DECODE, [129, 0], [1, 0]),
        (Mode.IDLE, [0, 0], [0, 0]),
    ],
)
def test_decode_padding_and_fresh_schedule_each_forward(harness, mode, lengths, used):
    case = make_case(harness, mode=mode)
    invoke(case)  # A warmup result must not prevent recording the next producer.
    first = harness.api.flash_attn.call_args.kwargs["metadata"]
    storage = case.backend.forward_metadata.seq_lens
    storage.copy_(torch.tensor(lengths))
    case.backend.init_forward_metadata_in_graph(case.batch)
    invoke(case)
    assert case.backend.forward_metadata.seq_lens is storage
    assert harness.api.flash_attn_metadata.call_count == 2
    assert harness.api.flash_attn.call_args.kwargs["metadata"] is not first
    kwargs = harness.api.flash_attn_metadata.call_args.kwargs
    assert kwargs["seqused_kv"].tolist() == lengths
    assert kwargs["seqused_q"].tolist() == used
    assert kwargs["cu_seqlens_q"].tolist() == [0, 1, 2]


@pytest.mark.parametrize("mode", [Mode.DECODE, Mode.EXTEND])
def test_36_layers_reuse_two_plans_and_their_length_tensors(harness, mode):
    case = make_case(harness, mode=mode)
    plans = {}
    with (
        patch.object(torch, "arange", wraps=torch.arange) as arange,
        patch.object(torch, "cumsum", wraps=torch.cumsum) as cumsum,
    ):
        for layer_id in range(36):
            window = -1 if layer_id % 2 == 0 else 127
            case.layer.layer_id = layer_id
            case.layer.sliding_window_size = window
            case.layer.scaling = 1.0 / (layer_id + 1)
            case.sinks = torch.full_like(case.sinks, layer_id / 8)
            case.table = torch.full_like(case.table, layer_id % 16)
            if window in plans:
                with patch.object(
                    torch.Tensor,
                    "int",
                    side_effect=AssertionError("repeated length conversion"),
                ):
                    invoke(case)
            else:
                invoke(case)
            kwargs = harness.api.flash_attn.call_args.kwargs
            if window in plans:
                first = plans[window]
                for name in (
                    "metadata",
                    "cu_seqlens_q",
                    "seqused_q",
                    "seqused_kv",
                ):
                    assert kwargs[name] is first[name]
            else:
                plans[window] = kwargs
            assert kwargs["block_table"] is case.table
            assert kwargs["softmax_scale"] == case.layer.scaling
            torch.testing.assert_close(kwargs["sinks"], case.sinks.float())

    assert harness.api.flash_attn.call_count == 36
    assert harness.api.flash_attn_metadata.call_count == 2
    assert len(case.backend.forward_metadata.dense_flash_attn_metadata) == 2
    assert plans[-1]["metadata"] is not plans[127]["metadata"]
    assert arange.call_count == (2 if mode == Mode.DECODE else 0)
    assert cumsum.call_count == (0 if mode == Mode.DECODE else 2)
    case.backend.init_forward_metadata_in_graph(case.batch)
    assert case.backend.forward_metadata.dense_flash_attn_metadata == {}


@pytest.mark.parametrize(
    "geometry,window",
    [
        ({"heads": 16, "dims": (128, 128)}, 127),
        ({"kv_heads": 8, "dims": (128, 128)}, 127),
        ({"dims": (192, 128)}, 127),
        ({"dims": (256, 256)}, 127),
        ({"dims": (128, 128)}, 255),
    ],
)
def test_distinct_head_geometry_and_swa_windows_get_distinct_plans(
    harness, geometry, window
):
    case = make_case(harness, dims=(128, 128))
    case.layer.sliding_window_size = 127
    invoke(case)
    first = harness.api.flash_attn.call_args.kwargs["metadata"]

    other = make_case(harness, **geometry)
    other.backend.forward_metadata = case.backend.forward_metadata
    other.layer.sliding_window_size = window
    invoke(other)
    second = harness.api.flash_attn.call_args.kwargs["metadata"]
    meta = harness.api.flash_attn_metadata.call_args
    assert second is not first
    assert meta.args == (
        other.layer.tp_q_head_num,
        other.layer.tp_k_head_num,
        other.layer.qk_head_dim,
    )
    assert meta.kwargs["head_dim_v"] == other.layer.v_head_dim
    assert meta.kwargs["win_left"] == window

    invoke(case)
    assert harness.api.flash_attn.call_args.kwargs["metadata"] is first
    assert harness.api.flash_attn_metadata.call_count == 2


def test_decode_and_prefill_families_do_not_share_a_plan(harness):
    case = make_case(harness, mode=Mode.DECODE)
    case.backend.forward_metadata.extend_seq_lens = torch.tensor([1, 1])
    case.batch.extend_seq_lens_cpu = [1, 1]
    plans = {}
    for mode in (Mode.DECODE, Mode.EXTEND, Mode.MIXED, Mode.IDLE):
        case.batch.forward_mode = mode
        invoke(case)
        schedule = harness.api.flash_attn.call_args.kwargs["metadata"]
        family = mode.is_decode_or_idle()
        if family in plans:
            assert schedule is plans[family]
        else:
            plans[family] = schedule
    assert plans[True] is not plans[False]
    assert harness.api.flash_attn_metadata.call_count == 2


@pytest.mark.parametrize("query_lengths", [[8, 1], [7, 3]])
def test_prefill_row_count_and_maximum_separate_plans(harness, query_lengths):
    case = make_case(harness)
    invoke(case)
    first = harness.api.flash_attn.call_args.kwargs["metadata"]
    case.batch.extend_seq_lens_cpu = query_lengths
    case.backend.forward_metadata.extend_seq_lens = torch.tensor(query_lengths)
    case.q = case.q.new_zeros((sum(query_lengths), case.q.shape[1]))
    invoke(case)
    kwargs = harness.api.flash_attn.call_args.kwargs
    assert kwargs["metadata"] is not first
    assert kwargs["max_seqlen_q"] == max(query_lengths)
    assert kwargs["seqused_q"].tolist() == query_lengths
    assert harness.api.flash_attn_metadata.call_count == 2


def test_eager_forward_metadata_instances_own_separate_caches(harness):
    case = make_case(harness, mode=Mode.DECODE)
    first_metadata = case.backend.forward_metadata
    invoke(case)
    first_schedule = harness.api.flash_attn.call_args.kwargs["metadata"]
    second_metadata = harness.namespace["ForwardMetadata"](
        seq_lens=first_metadata.seq_lens,
        extend_seq_lens=first_metadata.extend_seq_lens,
    )
    assert second_metadata.dense_flash_attn_metadata == {}
    assert (
        second_metadata.dense_flash_attn_metadata
        is not first_metadata.dense_flash_attn_metadata
    )
    case.backend.forward_metadata = second_metadata
    invoke(case)
    assert harness.api.flash_attn.call_args.kwargs["metadata"] is not first_schedule
    assert len(first_metadata.dense_flash_attn_metadata) == 1
    assert len(second_metadata.dense_flash_attn_metadata) == 1
    assert harness.api.flash_attn_metadata.call_count == 2


def test_graph_hook_refreshes_warmup_capture_and_recapture(harness):
    """Check Python recording boundaries, not device graph replay numerics."""
    case = make_case(harness, mode=Mode.DECODE)
    metadata = case.backend.forward_metadata
    cache = metadata.dense_flash_attn_metadata
    storage = metadata.seq_lens
    schedules = []
    for step, lengths in enumerate(([128, 65], [129, 0], [0, 0], [7, 3]), 1):
        storage.copy_(torch.tensor(lengths))
        case.backend.init_forward_metadata_in_graph(case.batch)
        assert case.backend.forward_metadata is metadata
        assert metadata.seq_lens is storage
        assert metadata.dense_flash_attn_metadata is cache
        assert cache == {}
        invoke(case)
        kwargs = harness.api.flash_attn.call_args.kwargs
        schedule = kwargs["metadata"]
        assert all(schedule is not previous for previous in schedules)
        schedules.append(schedule)
        assert kwargs["seqused_kv"].tolist() == lengths
        assert kwargs["seqused_q"].tolist() == [int(length > 0) for length in lengths]
        assert kwargs["cu_seqlens_q"].tolist() == [0, 1, 2]
        invoke(case)
        assert harness.api.flash_attn.call_args.kwargs["metadata"] is schedule
        assert harness.api.flash_attn_metadata.call_count == step


def test_graph_batch_buckets_own_independent_caches(harness):
    case = make_case(harness, mode=Mode.DECODE)
    small = case.backend.forward_metadata
    invoke(case)
    small_schedule = harness.api.flash_attn.call_args.kwargs["metadata"]

    large = harness.namespace["ForwardMetadata"](seq_lens=torch.tensor([16, 8, 0, 0]))
    case.backend.forward_metadata = large
    case.q = case.q[:1].expand(4, -1)
    case.table = case.table[:1].expand(4, -1)
    case.backend.init_forward_metadata_in_graph(case.batch)
    invoke(case)
    large_kwargs = harness.api.flash_attn.call_args.kwargs
    assert large_kwargs["metadata"] is not small_schedule
    assert large_kwargs["cu_seqlens_q"].tolist() == [0, 1, 2, 3, 4]
    assert large_kwargs["seqused_q"].tolist() == [1, 1, 0, 0]
    assert len(small.dense_flash_attn_metadata) == 1
    assert len(large.dense_flash_attn_metadata) == 1

    case.backend.init_forward_metadata_in_graph(case.batch)
    assert large.dense_flash_attn_metadata == {}
    assert len(small.dense_flash_attn_metadata) == 1
    case.backend.forward_metadata = small
    case.q = case.q[:2]
    case.table = case.table[:2]
    invoke(case)
    assert harness.api.flash_attn.call_args.kwargs["metadata"] is small_schedule
    assert harness.api.flash_attn_metadata.call_count == 2


def test_disabled_graph_hook_does_not_touch_dense_metadata(harness):
    case = make_case(harness, mode=Mode.DECODE)
    invoke(case)
    cache = case.backend.forward_metadata.dense_flash_attn_metadata
    case.backend.use_dense_flash_attn = False
    case.backend.init_forward_metadata_in_graph(case.batch)
    assert len(cache) == 1
    assert invoke(case) is None
    assert harness.api.flash_attn_metadata.call_count == 1


@pytest.mark.parametrize("batch_size", [1, 4])
def test_decode_request_counts(harness, batch_size):
    case = make_case(harness, mode=Mode.DECODE)
    case.q = case.q[:1].expand(batch_size, -1)
    case.table = case.table[:1].expand(batch_size, -1)
    case.backend.forward_metadata.seq_lens = torch.arange(16, 16 + batch_size)
    assert invoke(case).shape == (batch_size, 32 * 64)
    kwargs = harness.api.flash_attn_metadata.call_args.kwargs
    assert kwargs["batch_size"] == batch_size
    assert kwargs["cu_seqlens_q"].tolist() == list(range(batch_size + 1))
    assert kwargs["seqused_q"].tolist() == [1] * batch_size


def test_prefill_maximum_reaches_native_template_selection(harness):
    case = make_case(harness)
    case.batch.extend_seq_lens_cpu = [256, 2]
    case.backend.forward_metadata.extend_seq_lens = torch.tensor([256, 2])
    case.backend.forward_metadata.seq_lens = torch.tensor([384, 65])
    case.q = case.q.new_zeros((258, case.q.shape[1]))
    case.table = torch.zeros(2, 6, dtype=torch.int32)
    invoke(case)
    for op in (harness.api.flash_attn_metadata, harness.api.flash_attn):
        assert op.call_args.kwargs["max_seqlen_q"] == 256
        assert op.call_args.kwargs["cu_seqlens_q"].tolist() == [0, 256, 258]


@pytest.mark.parametrize(
    "unsupported",
    [
        "disabled",
        "no_sinks",
        "verify",
        "spec",
        "prefill_scope",
        "capture",
        "dtype",
        "kv_dtype",
        "dimensions",
        "page",
        "query_padding",
        "decode_padding",
        "missing_query_lengths",
        "query_length_shape",
        "table_rows",
        "empty",
        "large_batch",
    ],
)
def test_unsupported_inputs_leave_triton_available(harness, unsupported):
    case = make_case(harness)
    if unsupported == "disabled":
        case.backend.use_dense_flash_attn = False
    elif unsupported == "no_sinks":
        case.sinks = None
    elif unsupported == "verify":
        case.batch.forward_mode = Mode.TARGET_VERIFY
    elif unsupported == "spec":
        case.batch.spec_info = object()
    elif unsupported == "prefill_scope":
        harness.namespace["is_in_prefill_graph_scope"].return_value = True
    elif unsupported == "capture":
        case.batch.full_prefill_cuda_graph_capture = True
    elif unsupported == "dtype":
        case.q = case.q.float()
    elif unsupported == "kv_dtype":
        case.v = case.v.half()
    elif unsupported == "dimensions":
        case.layer.qk_head_dim = 96
    elif unsupported == "page":
        case.backend.page_size = 24
    elif unsupported == "query_padding":
        case.q = torch.cat((case.q, case.q[:1]))
    elif unsupported == "decode_padding":
        case.batch.forward_mode = Mode.DECODE
    elif unsupported == "missing_query_lengths":
        case.batch.extend_seq_lens_cpu = None
    elif unsupported == "query_length_shape":
        case.backend.forward_metadata.extend_seq_lens = torch.tensor([10])
    elif unsupported == "table_rows":
        case.table = case.table[:1]
    else:
        # Isolate the batch bound: all other row counts still agree.
        batch_size = 0 if unsupported == "empty" else 65536
        case.batch.forward_mode = Mode.DECODE
        case.q = case.q[:1].expand(batch_size, -1)
        case.table = case.table[:1].expand(batch_size, -1)
        case.backend.forward_metadata.seq_lens = torch.empty(
            batch_size, dtype=torch.int64
        )
    assert invoke(case) is None
    harness.api.flash_attn_metadata.assert_not_called()
    harness.api.flash_attn.assert_not_called()


def init_case(harness, *, speculative=False, **overrides):
    backend = SimpleNamespace(
        use_fia=False,
        use_mla=False,
        use_quant_flash_attn=False,
        is_draft_worker=False,
        is_dllm_model=False,
        enable_torch_compile=False,
        attn_cp_size=1,
        dcp_size=1,
        fia_mask=torch.ones(2, 2, dtype=torch.bool).triu(1),
    )
    vars(backend).update(overrides)
    runner = SimpleNamespace(
        spec_algorithm=SimpleNamespace(is_none=lambda: not speculative)
    )
    harness.namespace["initialize"](backend, runner)
    return backend


@pytest.mark.parametrize("available", [True, False, None])
def test_automatic_activation_and_old_wheel_fallback(harness, available):
    if available is None:
        del harness.api.supports_dense_flash_attn_sinks
    else:
        harness.api.supports_dense_flash_attn_sinks.return_value = available
    backend = init_case(harness)
    assert backend.use_dense_flash_attn is (available is True)
    if available:
        assert backend.dense_flash_attn_mask.dtype == torch.int8
        assert backend.dense_flash_attn_mask.tolist() == [[0, 1], [0, 0]]


@pytest.mark.parametrize(
    "name,value",
    [
        ("use_fia", True),
        ("use_mla", True),
        ("use_quant_flash_attn", True),
        ("is_draft_worker", True),
        ("is_dllm_model", True),
        ("enable_torch_compile", True),
        ("attn_cp_size", 2),
        ("dcp_size", 2),
        ("speculative", True),
    ],
)
def test_init_guards_skip_optional_native_discovery(harness, name, value):
    assert init_case(harness, **{name: value}).use_dense_flash_attn is False
    harness.api.supports_dense_flash_attn_sinks.assert_not_called()


@pytest.mark.parametrize("where", ["capability", "metadata", "attention"])
@pytest.mark.parametrize("error", [ImportError, ModuleNotFoundError, RuntimeError])
def test_native_load_and_execution_errors_propagate(harness, where, error):
    op = {
        "capability": "supports_dense_flash_attn_sinks",
        "metadata": "flash_attn_metadata",
        "attention": "flash_attn",
    }[where]
    getattr(harness.api, op).side_effect = error("broken native ABI")
    with pytest.raises(error, match="broken native ABI"):
        init_case(harness) if where == "capability" else invoke(make_case(harness))


@pytest.mark.parametrize("available", [False, True])
def test_all_three_real_call_sites_keep_original_fallback(source, available):
    routes = []
    for node in ast.walk(source):
        for _, statements in ast.iter_fields(node):
            if not isinstance(statements, list):
                continue
            for i, statement in enumerate(statements):
                if (
                    isinstance(statement, ast.Assign)
                    and isinstance(statement.value, ast.Call)
                    and isinstance(statement.value.func, ast.Name)
                    and statement.value.func.id
                    in (
                        "attention_sinks",
                        "attention_sinks_prefill",
                    )
                ):
                    routes.append((statement.value.func.id, statements[i - 2 : i + 1]))
    assert sorted(name for name, _ in routes) == [
        "attention_sinks",
        "attention_sinks",
        "attention_sinks_prefill",
    ]
    for name, statements in routes:
        fn = ast.parse(
            "def route(self, q, k_cache, v_cache, sinks, block_tables, "
            "layer, forward_batch): pass"
        ).body[0]
        fn.body = statements + [
            ast.Return(value=ast.Name(id="attn_out", ctx=ast.Load()))
        ]
        fallback_result, dense_result = object(), object()
        fallback = Mock(return_value=fallback_result)
        namespace = {name: fallback}
        module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
        exec(compile(module, "<actual-route>", "exec"), namespace)
        backend = SimpleNamespace(
            _forward_dense_flash_attn=Mock(
                return_value=dense_result if available else None
            ),
            forward_metadata=SimpleNamespace(
                seq_lens=object(), extend_seq_lens=object()
            ),
        )
        layer = SimpleNamespace(
            scaling=0.125,
            sliding_window_size=-1,
            tp_q_head_num=8,
            tp_k_head_num=1,
        )
        args = tuple(object() for _ in range(5)) + (layer, object())
        result = namespace["route"](backend, *args)
        backend._forward_dense_flash_attn.assert_called_once_with(*args)
        assert result is (dense_result if available else fallback_result)
        if available:
            fallback.assert_not_called()
        else:
            fallback.assert_called_once()
            fallback_args = fallback.call_args.args
            metadata = backend.forward_metadata
            assert fallback_args[:4] == args[:4]
            offset = 1 if name == "attention_sinks_prefill" else 0
            assert fallback_args[4 + offset] is args[4]
            assert fallback_args[5 + offset] is metadata.seq_lens
            if offset:
                assert fallback_args[4] is metadata.extend_seq_lens
            assert fallback_args[6 + offset :] == (0.125, -1, 8, 1)
