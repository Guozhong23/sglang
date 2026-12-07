"""Opt-in dense sink attention for eager and ordinary decode graphs.

SGLANG_NPU_DENSE_FLASH_ATTN_SINKS=off/full/all selects the experiment.
This adapter never changes the public attention_sinks auto implementation.
"""

import importlib
import logging
import os
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import accumulate

import torch

from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.utils.device import is_device_stream_capturing

logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def discover_dense_ops(device):
    """Discover once per device. Missing APIs are optional; broken ones are not."""
    api = importlib.import_module("sgl_kernel_npu.operators.attention")
    names = ("supports_dense_flash_attn_sinks", "flash_attn_metadata", "flash_attn")
    entries = tuple(getattr(api, name, None) for name in names)
    if any(entry is None for entry in entries):
        return None  # An older wheel is a supported configuration.
    if not all(callable(entry) for entry in entries):
        raise TypeError("Invalid sgl_kernel_npu dense FlashAttn public API")
    with torch.get_device_module(device).device(device):
        if not entries[0]():
            return None
    return entries[1:]


@lru_cache(maxsize=None)
def get_compressed_mask(device):
    # The pinned CANN mask_mode=3/4 ABI uses this compressed causal mask even
    # when the logical KV length exceeds 2048. Do not allocate a KV-sized mask.
    return torch.ones((2048, 2048), dtype=torch.int8).triu_(1).to(device)


def _is_npu_tensor(tensor):
    return tensor.device.type == "npu"


def _host_lengths(value):
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu" or value.ndim != 1:
            return None  # Never add a device-to-host synchronization here.
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or not all(
        isinstance(item, int) for item in value
    ):
        return None
    return tuple(value)


@dataclass
class DenseFlashDecodeGraphContext:
    """One capture bucket's fixed length buffers and captured schedules."""

    batch_size: int
    cu_seqlens_q: torch.Tensor
    seqused_q: torch.Tensor
    seqused_kv: torch.Tensor
    max_seqlen_q: int = 1
    max_seqlen_kv: int = -1
    schedules: dict = field(default_factory=dict)


class CannDenseFlashAttention:
    def __init__(self, device, *, enabled=True, mode=None):
        self.mode = (
            os.environ.get("SGLANG_NPU_DENSE_FLASH_ATTN_SINKS", "off")
            if mode is None
            else mode
        )
        if self.mode not in ("off", "full", "all"):
            raise ValueError("SGLANG_NPU_DENSE_FLASH_ATTN_SINKS must be off/full/all")
        self.device = torch.device(device)
        if self.device.index is None and self.device.type != "cpu":
            self.device = torch.device(
                self.device.type, torch.get_device_module(self.device).current_device()
            )
        self.ops = (
            discover_dense_ops(self.device) if enabled and self.mode != "off" else None
        )
        self.mask = get_compressed_mask(self.device) if self.ops is not None else None
        self._metadata = None
        self._context = None
        self._reported = set()
        logger.debug(
            "CANN dense sinks mode=%s available=%s", self.mode, self.ops is not None
        )

    def _length_context(self, batch, metadata):
        if metadata is self._metadata:
            return self._context
        # Ascend init_forward_metadata creates a fresh object for each eager
        # batch. Keep this separate from quantized attention's fa_metadata.
        self._metadata, self._context = metadata, None
        bs = batch.batch_size
        decode = batch.forward_mode.name == "DECODE"
        used_q = (1,) * bs if decode else _host_lengths(batch.extend_seq_lens_cpu)
        used_kv = _host_lengths(getattr(batch, "seq_lens_cpu", None))
        if used_kv is None and not decode and used_q is not None:
            prefix = _host_lengths(getattr(batch, "extend_prefix_lens_cpu", None))
            if prefix is not None and len(prefix) == len(used_q):
                used_kv = tuple(p + q for p, q in zip(prefix, used_q))
        if (
            bs <= 0
            or used_q is None
            or used_kv is None
            or len(used_q) != bs
            or len(used_kv) != bs
            or any(not 0 < q <= kv < 2**31 for q, kv in zip(used_q, used_kv))
            or sum(used_q) >= 2**31
        ):
            return None
        # Construct once per batch, not once per layer. No device values govern
        # routing or maxima; the scheduler's CPU mirrors are authoritative.
        self._context = dict(
            total_q=sum(used_q),
            cu_seqlens_q=torch.tensor(
                [0, *accumulate(used_q)], dtype=torch.int32, device=self.device
            ),
            seqused_q=torch.tensor(used_q, dtype=torch.int32, device=self.device),
            seqused_kv=torch.tensor(used_kv, dtype=torch.int32, device=self.device),
            max_seqlen_q=max(used_q),
            max_seqlen_kv=max(used_kv),
            schedules={},
        )
        return self._context

    def forward(
        self,
        q,
        k_cache,
        v_cache,
        sinks,
        block_tables,
        layer,
        forward_batch,
        forward_metadata,
        *,
        page_size,
        graph_mode=False,
        special=False,
    ):
        batch = forward_batch
        if (
            self.ops is None
            or sinks is None
            or graph_mode
            or special
            or torch.compiler.is_compiling()
            or is_in_prefill_graph_scope()
            or getattr(batch, "full_prefill_cuda_graph_capture", False)
            or getattr(batch.forward_mode, "name", None) not in ("EXTEND", "DECODE")
            or getattr(batch, "spec_info", None) is not None
            or getattr(batch, "attn_tp_sequence_sharded", False)
            or getattr(layer, "is_cross_attention", False)
            or getattr(layer, "logit_cap", 0) != 0
            or getattr(layer, "pos_encoding_mode", "NONE") != "NONE"
            or getattr(layer, "window_anchor_at_start", False)
            or getattr(layer, "use_irope", False)
            or getattr(getattr(layer, "attn_type", None), "name", "DECODER")
            != "DECODER"
            or any(
                getattr(batch, name, None) is not None
                for name in (
                    "custom_mask", "cross_attention_custom_mask", "encoder_lens"
                )
            )
        ):
            return None
        spec = getattr(batch, "spec_algorithm", None)
        if spec is not None and not spec.is_none():
            return None
        original_mode = getattr(batch, "_original_forward_mode", None)
        if original_mode is not None and original_mode != batch.forward_mode:
            return None
        if is_device_stream_capturing(q.device):
            return None
        heads, kv_heads = layer.tp_q_head_num, layer.tp_k_head_num
        window = layer.sliding_window_size
        window = -1 if window is None else window
        if window < -1 or (window != -1 and self.mode != "all"):
            return None
        if (
            page_size != 64
            or layer.qk_head_dim != 64
            or layer.v_head_dim != 64
            or layer.tp_v_head_num != kv_heads
            or (heads, kv_heads) not in ((16, 2), (64, 8))
            or block_tables is None
            or block_tables.dtype != torch.int32
            or block_tables.ndim != 2
            or not block_tables.is_contiguous()
            or block_tables.shape[0] != batch.batch_size
            or sinks.shape != (heads,)
            or not sinks.is_floating_point()
            or sinks.device != q.device
            or q.device != self.device
            or block_tables.device != q.device
            or any(
                not _is_npu_tensor(t)
                or t.dtype != torch.bfloat16
                or not t.is_contiguous()
                or t.device != q.device
                for t in (q, k_cache, v_cache)
            )
            or q.ndim not in (2, 3)
            or q.shape[1:] not in ((heads * 64,), (heads, 64))
        ):
            return None
        # Validate layout before using view: never copy/repack an entire pool.
        for cache in (k_cache, v_cache):
            if not (
                (
                    cache.ndim == 3
                    and cache.shape[1:] == (kv_heads, 64)
                    and cache.shape[0] % page_size == 0
                )
                or (
                    cache.ndim == 4
                    and cache.shape[1:] == (page_size, kv_heads, 64)
                )
            ):
                return None
        if k_cache.shape != v_cache.shape:
            return None
        for name, actual in (
            ("_original_batch_size", batch.batch_size),
            ("_original_num_tokens", q.shape[0]),
            ("global_num_token_non_padded_cpu", q.shape[0]),
        ):
            original = getattr(batch, name, None)
            if original is not None and original != actual:
                return None
        context = self._length_context(batch, forward_metadata)
        if (
            context is None
            or context["total_q"] != q.shape[0]
            or block_tables.shape[1] * page_size < context["max_seqlen_kv"]
        ):
            return None
        mode, left, right = (3, -1, -1) if window == -1 else (4, window, 0)
        common = dict(
            cu_seqlens_q=context["cu_seqlens_q"],
            cu_seqlens_kv=None,
            seqused_q=context["seqused_q"],
            seqused_kv=context["seqused_kv"],
            max_seqlen_q=context["max_seqlen_q"],
            max_seqlen_kv=context["max_seqlen_kv"],
            mask_mode=mode,
            win_left=left,
            win_right=right,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_out="TND",
        )
        metadata_op, attention_op = self.ops
        key = (heads, kv_heads, 64, page_size, mode, left, right)
        if key not in context["schedules"]:
            context["schedules"][key] = metadata_op(
                heads,
                kv_heads,
                64,
                head_dim_v=64,
                batch_size=batch.batch_size,
                is_grad_enabled=False,
                **common,
            )
        output, _ = attention_op(
            q.view(-1, heads, 64),
            k_cache.view(-1, page_size, kv_heads, 64),
            v_cache.view(-1, page_size, kv_heads, 64),
            block_table=block_tables,
            # Read the current loaded TP-local tensor each time. No stale
            # converted-weight cache after online replacement/reloading.
            sinks=sinks.to(dtype=torch.float32).contiguous(),
            attn_mask=self.mask,
            metadata=context["schedules"][key],
            softmax_scale=layer.scaling,
            return_softmax_lse=False,
            **common,
        )
        route = (batch.forward_mode.name, mode)
        if route not in self._reported:
            logger.debug(
                "CANN dense sinks dispatched: stage=%s mask_mode=%s window=(%s,%s)",
                route[0],
                mode,
                left,
                right,
            )
            self._reported.add(route)
        return output.view(-1, heads * 64)

    def create_decode_graph_context(self, bs):
        """Allocate physical one-Q-per-request lengths before graph capture."""
        if self.ops is None:
            return None
        if not isinstance(bs, int) or not 0 < bs < 2**31:
            raise ValueError(
                "Dense FlashAttn decode graph requires 0 < batch_size < 2**31"
            )
        return DenseFlashDecodeGraphContext(
            batch_size=bs,
            cu_seqlens_q=torch.arange(bs + 1, dtype=torch.int32, device=self.device),
            seqused_q=torch.zeros(bs, dtype=torch.int32, device=self.device),
            seqused_kv=torch.zeros(bs, dtype=torch.int32, device=self.device),
        )

    def prepare_decode_graph(self, context, seq_lens):
        """Capture device length updates before each warmup/model capture.

        The caller supplies the fixed registry input, including padding rows.
        Replay runs these captured copies and the captured metadata producers;
        it does not re-enter Python or replace any of these buffers.
        """
        if (
            seq_lens.ndim != 1
            or seq_lens.shape[0] != context.batch_size
            or seq_lens.dtype not in (torch.int32, torch.int64)
            or seq_lens.device != self.device
        ):
            raise ValueError(
                "Dense FlashAttn decode graph requires fixed integer sequence lengths"
            )
        active = seq_lens > 0
        context.seqused_q.copy_(active)
        context.seqused_kv.copy_(torch.where(active, seq_lens, 0))
        # Never let warmup results hide metadata producers from actual capture.
        # Their outputs are shared across compatible layers within one forward.
        context.schedules.clear()

    def forward_decode_graph(
        self,
        q,
        k_cache,
        v_cache,
        *,
        sinks,
        block_tables,
        layer,
        forward_batch,
        context,
        page_size,
        special=False,
    ):
        """Run the preselected ordinary decode graph route, or retain upstream.

        Backend capture eligibility excludes draft/speculation and owns fixed
        Full/SWA page tables with capacity for the configured context length.
        This entry checks static contracts only: neither routing nor scheduling
        reads tensor values on the host. Physical Q rows include all padding.
        """
        batch = forward_batch
        if (
            self.ops is None
            or context is None
            or sinks is None
            or special
            or torch.compiler.is_compiling()
            or is_in_prefill_graph_scope()
            or getattr(batch, "full_prefill_cuda_graph_capture", False)
            or getattr(batch.forward_mode, "name", None) not in ("DECODE", "IDLE")
            or getattr(batch, "spec_info", None) is not None
            or getattr(batch, "is_draft_worker", False)
            or getattr(batch, "is_extend_in_batch", False)
            or getattr(batch, "attn_tp_sequence_sharded", False)
            or getattr(layer, "is_cross_attention", False)
            or getattr(layer, "logit_cap", 0) != 0
            or getattr(layer, "pos_encoding_mode", "NONE") != "NONE"
            or getattr(layer, "window_anchor_at_start", False)
            or getattr(layer, "use_irope", False)
            or getattr(getattr(layer, "attn_type", None), "name", "DECODER")
            != "DECODER"
            or any(
                getattr(batch, name, None) is not None
                for name in (
                    "custom_mask", "cross_attention_custom_mask", "encoder_lens"
                )
            )
        ):
            return None
        spec = getattr(batch, "spec_algorithm", None)
        if spec is not None and not spec.is_none():
            return None
        original_mode = getattr(batch, "_original_forward_mode", None)
        if original_mode is not None and original_mode != batch.forward_mode:
            return None
        heads, kv_heads = layer.tp_q_head_num, layer.tp_k_head_num
        window = layer.sliding_window_size
        window = -1 if window is None else window
        if window < -1 or (window != -1 and self.mode != "all"):
            return None
        if (
            page_size != 64
            or layer.qk_head_dim != 64
            or layer.v_head_dim != 64
            or layer.tp_v_head_num != kv_heads
            or (heads, kv_heads) not in ((16, 2), (64, 8))
            or context.batch_size != batch.batch_size
            or context.max_seqlen_q != 1
            or context.max_seqlen_kv != -1
            or block_tables is None
            or block_tables.dtype != torch.int32
            or block_tables.ndim != 2
            or not block_tables.is_contiguous()
            or block_tables.shape[0] != context.batch_size
            or block_tables.shape[1] == 0
            or sinks.shape != (heads,)
            or not sinks.is_floating_point()
            or sinks.device != q.device
            or q.device != self.device
            or block_tables.device != q.device
            or any(
                not _is_npu_tensor(t)
                or t.dtype != torch.bfloat16
                or not t.is_contiguous()
                or t.device != q.device
                for t in (q, k_cache, v_cache)
            )
            or q.ndim not in (2, 3)
            or q.shape[0] != context.batch_size
            or q.shape[1:] not in ((heads * 64,), (heads, 64))
            or any(
                t.dtype != torch.int32
                or t.device != q.device
                or t.shape != (size,)
                or not t.is_contiguous()
                for t, size in (
                    (context.cu_seqlens_q, context.batch_size + 1),
                    (context.seqused_q, context.batch_size),
                    (context.seqused_kv, context.batch_size),
                )
            )
        ):
            return None
        # Only views of the selected physical pool; never repack the KV cache.
        for cache in (k_cache, v_cache):
            if not (
                (
                    cache.ndim == 3
                    and cache.shape[1:] == (kv_heads, 64)
                    and cache.shape[0] % page_size == 0
                )
                or (
                    cache.ndim == 4
                    and cache.shape[1:] == (page_size, kv_heads, 64)
                )
            ):
                return None
        if k_cache.shape != v_cache.shape or k_cache.numel() == 0:
            return None
        mode, left, right = (3, -1, -1) if window == -1 else (4, window, 0)
        common = dict(
            cu_seqlens_q=context.cu_seqlens_q,
            cu_seqlens_kv=None,
            seqused_q=context.seqused_q,
            seqused_kv=context.seqused_kv,
            max_seqlen_q=context.max_seqlen_q,
            max_seqlen_kv=context.max_seqlen_kv,
            mask_mode=mode,
            win_left=left,
            win_right=right,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_out="TND",
        )
        # Batch/device belong to this context. Layer/cache addresses and sinks
        # do not affect scheduling; Full and each SWA window need separate keys.
        key = (
            heads,
            kv_heads,
            64,
            64,
            page_size,
            mode,
            left,
            right,
            common["layout_q"],
            common["layout_kv"],
            common["layout_out"],
            context.max_seqlen_q,
            context.max_seqlen_kv,
        )
        metadata_op, attention_op = self.ops
        if key not in context.schedules:
            # The wrapper owns opaque output capacity, which depends on B and
            # geometry rather than live lengths. Capture retains this storage.
            context.schedules[key] = metadata_op(
                heads,
                kv_heads,
                64,
                head_dim_v=64,
                batch_size=context.batch_size,
                is_grad_enabled=False,
                **common,
            )
        output, _ = attention_op(
            q.view(context.batch_size, heads, 64),
            k_cache.view(-1, page_size, kv_heads, 64),
            v_cache.view(-1, page_size, kv_heads, 64),
            block_table=block_tables,
            # Capture this conversion so replay observes in-place sink updates.
            # Replacing model parameter storage requires graph recapture.
            sinks=sinks.to(dtype=torch.float32).contiguous(),
            attn_mask=self.mask,
            metadata=context.schedules[key],
            softmax_scale=layer.scaling,
            return_softmax_lse=False,
            **common,
        )
        return output.view(context.batch_size, heads * 64)
