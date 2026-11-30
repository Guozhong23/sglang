"""CPU contracts for the opt-in WeLM Full Decode no-mask path.

Execute production methods extracted by AST, without importing SGLang or NPU
libraries. Operator doubles check dispatch/ABI, not device math or graph replay.
"""

import ast
import copy
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


SOURCE = Path(__file__).resolve().parents[5] / (
    "python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py"
)
ENV = "WELM_NPU_FLASH_ATTN_FULL_DECODE_NO_MASK"


class Mode(Enum):
    DECODE = auto()
    IDLE = auto()
    EXTEND = auto()
    TARGET_VERIFY = auto()
    DRAFT_EXTEND_V2 = auto()

    def is_decode_or_idle(self):
        return self in (Mode.DECODE, Mode.IDLE)

    def is_target_verify(self):
        return self == Mode.TARGET_VERIFY

    def is_draft_extend_v2(self):
        return self == Mode.DRAFT_EXTEND_V2

    def is_dllm_extend(self):
        return False


@pytest.fixture
def contract(monkeypatch):
    tree = ast.parse(SOURCE.read_text())
    names = {
        "_init_welm_full_decode_no_mask", "_prepare_welm_flash_metadata_inputs",
        "_init_cuda_graph_metadata", "init_forward_metadata_out_graph",
        "_prepare_welm_decode_metadata_device",
        "_prepare_welm_graph_page_tables_device", "_forward_welm_flash_attention",
    }
    metadata = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.ClassDef)
                                  and n.name == "ForwardMetadata"))
    backend = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.ClassDef)
                                 and n.name == "AscendAttnBackend"))
    backend.bases = []
    backend.body = [n for n in backend.body if isinstance(n, ast.FunctionDef)
                    and n.name in names]
    assert {n.name for n in backend.body} == names
    device_name = Mock(return_value="Ascend950DT")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=device_name),
                        raising=False)
    env = Mock(side_effect=lambda name, default: default.lower() == "true")
    namespace = dict(__name__=__name__, torch=torch, dataclass=dataclass, field=field,
                     ForwardMode=Mode, get_bool_env_var=env, logger=Mock(),
                     OP_DIAGNOSTICS_ENABLED=False)
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")],
                           level=0), metadata, backend]
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    exec(compile(module, str(SOURCE), "exec"), namespace)
    obj = namespace["AscendAttnBackend"]()
    obj.device = "cpu"
    obj.use_welm_flash_attn = obj.is_welm_v4 = True
    obj.is_dllm_model = obj.use_mla = obj.is_hybrid_swa = False
    obj.use_sliding_window_kv_pool = obj.use_welm_static_decode_qkv = False
    obj.model_dtype = torch.bfloat16
    obj.attn_cp_size = 1
    obj.page_size = 64
    obj.q_head_num_padding = None
    obj.speculative_num_draft_tokens = 3
    obj.graph_mode = False
    obj.use_welm_flash_full_decode_no_mask = True
    obj.forward_metadata = namespace["ForwardMetadata"]()
    obj.graph_metadata = {"block_tables": torch.zeros(4, 4, dtype=torch.int32)}
    obj.welm_flash_attn_mask = torch.ones(8, 8, dtype=torch.int8).triu(1)
    obj._is_swa_layer = lambda layer: layer.sliding_window_size >= 0
    obj._has_layerwise_sliding_window = obj._is_swa_layer
    obj._welm_flash_attn_metadata = Mock(side_effect=lambda *a, **kw: object())
    obj._welm_flash_attn = Mock(side_effect=lambda q, *a, **kw: (q.clone(), None))
    runner = SimpleNamespace(
        spec_algorithm=SimpleNamespace(is_none=lambda: True), is_draft_worker=False,
        model_config=SimpleNamespace(hf_config=SimpleNamespace(
            architectures=["WeLMV4MoeForCausalLM"])),
    )
    return SimpleNamespace(backend=obj, runner=runner, env=env, device_name=device_name,
                           Metadata=namespace["ForwardMetadata"])


def _batch(lengths, mode=Mode.DECODE, *, spec=None, extend=False):
    return SimpleNamespace(
        batch_size=len(lengths), seq_lens=torch.tensor(lengths, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(lengths, dtype=torch.int32), forward_mode=mode,
        spec_info=spec, is_extend_in_batch=extend, out_cache_loc=None,
        req_pool_indices=torch.arange(len(lengths)),
    )


def _prepare(contract, lengths, mode=Mode.DECODE, **kwargs):
    backend = contract.backend
    backend.forward_metadata = contract.Metadata(
        seq_lens=torch.tensor(lengths, dtype=torch.int32),
        extend_seq_lens_cpu_int=torch.ones(len(lengths), dtype=torch.int32),
        block_tables=torch.zeros(len(lengths), 4, dtype=torch.int32),
        block_tables_swa=torch.zeros(len(lengths), 4, dtype=torch.int32),
    )
    backend._prepare_welm_flash_metadata_inputs(_batch(lengths, mode, **kwargs))
    return backend.forward_metadata


def _forward(contract, bs, *, swa=False, mirror=False):
    layer = SimpleNamespace(tp_q_head_num=4, tp_k_head_num=2, tp_v_head_num=2,
                            qk_head_dim=4, v_head_dim=4,
                            sliding_window_size=127 if swa else -1, scaling=0.5)
    q = torch.ones(bs, 4, 4)
    cache = torch.zeros(8, 64, 2, 4)
    return contract.backend._forward_welm_flash_attention(
        q, cache, cache, layer, torch.arange(4, dtype=torch.float32),
        mirror_prefill=mirror,
    )


def test_switch_defaults_off_without_device_query(contract):
    contract.backend._init_welm_full_decode_no_mask(contract.runner)
    contract.env.assert_called_once_with(ENV, "False")
    assert not contract.backend.use_welm_flash_full_decode_no_mask
    contract.device_name.assert_not_called()
    assert not contract.Metadata().welm_flash_ordinary_decode


@pytest.mark.parametrize("disabled", [None, "native", "spec", "draft", "nextn",
                                     "dllm", "mla", "dtype", "cp", "device"])
def test_backend_policy_excludes_rewritten_draft_and_other_backends(contract, disabled):
    b, r = contract.backend, contract.runner
    contract.env.side_effect = lambda *args: True
    if disabled == "native":
        b.use_welm_flash_attn = False
    elif disabled == "spec":
        r.spec_algorithm.is_none = lambda: False
    elif disabled == "draft":
        r.is_draft_worker = True
    elif disabled == "nextn":
        r.model_config.hf_config.architectures = ["WeLMV4MoeForCausalLMNextN"]
    elif disabled in ("dllm", "mla"):
        setattr(b, "is_dllm_model" if disabled == "dllm" else "use_mla", True)
    elif disabled == "dtype":
        b.model_dtype = torch.float16
    elif disabled == "cp":
        b.attn_cp_size = 2
    elif disabled == "device":
        contract.device_name.return_value = "Ascend950PR"
    b._init_welm_full_decode_no_mask(r)
    assert b.use_welm_flash_full_decode_no_mask == (disabled is None)
    assert contract.device_name.call_count == int(disabled in (None, "device"))


@pytest.mark.parametrize("bs", [1, 4])
def test_ordinary_full_decode_uses_same_metadata_and_attention_arguments(contract, bs):
    state = _prepare(contract, [127 + i for i in range(bs)])
    assert state.welm_flash_ordinary_decode
    output = _forward(contract, bs)
    b = contract.backend
    metadata_args = b._welm_flash_attn_metadata.call_args.kwargs
    attention_args = b._welm_flash_attn.call_args.kwargs
    assert output.shape == (bs, 16)
    assert metadata_args["mask_mode"] == 0
    assert metadata_args["win_left"] == metadata_args["win_right"] == -1
    assert attention_args["attn_mask"] is None
    for name, value in metadata_args.items():
        assert attention_args[name] is value or attention_args[name] == value
    assert attention_args["metadata"] is state.welm_flash_schedules[next(iter(state.welm_flash_schedules))]
    assert attention_args["softmax_scale"] == 0.5
    assert attention_args["sinks"].dtype == torch.float32


@pytest.mark.parametrize("mode,swa,mirror,spec,extend,expected", [
    (Mode.DECODE, True, False, None, False, 4),
    (Mode.EXTEND, False, False, None, False, 3),
    (Mode.EXTEND, False, True, None, False, 3),
    (Mode.TARGET_VERIFY, False, False, None, False, 3),
    (Mode.DRAFT_EXTEND_V2, False, False, None, False, 3),
    (Mode.DECODE, False, False, SimpleNamespace(welmv4_mtp_frozen_kv=True), False, 3),
    (Mode.DECODE, False, False, None, True, 3),
])
def test_nonordinary_calls_keep_existing_masks(contract, mode, swa, mirror, spec, extend, expected):
    _prepare(contract, [7], mode, spec=spec, extend=extend)
    _forward(contract, 3 if mode == Mode.TARGET_VERIFY else 1, swa=swa, mirror=mirror)
    args = contract.backend._welm_flash_attn.call_args.kwargs
    assert args["mask_mode"] == expected
    assert args["attn_mask"] is contract.backend.welm_flash_attn_mask
    assert (args["win_left"], args["win_right"]) == ((127, 0) if swa else (-1, -1))


def test_mode_zero_and_three_never_share_schedule(contract):
    state = _prepare(contract, [128])
    for enabled in (False, True, False, True):
        contract.backend.use_welm_flash_full_decode_no_mask = enabled
        _forward(contract, 1)
    assert contract.backend._welm_flash_attn_metadata.call_count == 2
    assert len(state.welm_flash_schedules) == 2
    assert [call.kwargs["mask_mode"] for call in contract.backend._welm_flash_attn.call_args_list] == [3, 0, 3, 0]


@pytest.mark.parametrize("spec,extend", [(object(), False), (None, True)])
def test_capture_context_cannot_mark_speculative_or_mixed_as_ordinary(contract, spec, extend):
    b = contract.backend
    b.capture_welm_decode_metadata = True
    b._apply_cuda_graph_metadata = Mock()
    b.init_forward_metadata_out_graph(_batch([8], spec=spec, extend=extend), in_capture=True)
    assert not b.graph_metadata[1].welm_flash_ordinary_decode


@pytest.mark.parametrize("lengths", [[127, 0, 129, 0], [0, 0, 0, 0]])
def test_graph_padding_producer_preserves_zero_lengths_and_fixed_mode(contract, lengths, monkeypatch):
    b = contract.backend
    b.req_to_token = torch.arange(5 * 256).reshape(5, 256)
    page_starts = torch.arange(4) * 64
    b.graph_metadata.update(welm_decode_page_starts=page_starts,
                            welm_decode_page_in_bounds=page_starts < 256)
    state = b._init_cuda_graph_metadata(4, Mode.DECODE, torch.tensor(lengths),
                                       welm_decode_metadata_in_graph=True)
    b.forward_metadata, b.graph_mode = state, True
    batch = _batch(lengths)
    # Invalid padding IDs prove masking occurs BEFORE page-table lookup.
    batch.req_pool_indices = torch.tensor([i + 1 if n else 99999 for i, n in enumerate(lengths)])
    b._prepare_welm_decode_metadata_device(batch)
    batch.actual_forward_mode = Mode.IDLE if not any(lengths) else Mode.DECODE
    b.init_forward_metadata_out_graph(batch)
    assert b.forward_metadata is state
    assert state.welm_flash_ordinary_decode
    assert state.welm_flash_seqused_q.tolist() == [int(n > 0) for n in lengths]
    assert state.welm_flash_seqused_kv.tolist() == lengths
    assert state.welm_flash_cu_seqlens_q.tolist() == [0, 1, 2, 3, 4]
    assert torch.count_nonzero(state.block_tables[torch.tensor(lengths) == 0]) == 0
    # Capture selection is fixed; graph attention must not inspect CPU lengths
    # or materialize a device scalar during Python recording.
    state.extend_seq_lens_cpu_int = None
    monkeypatch.setattr(torch.Tensor, "item", Mock(side_effect=AssertionError("D2H scalar")))
    monkeypatch.setattr(torch.Tensor, "cpu", Mock(side_effect=AssertionError("D2H copy")))
    _forward(contract, 4)
    assert b._welm_flash_attn.call_args.kwargs["mask_mode"] == 0
