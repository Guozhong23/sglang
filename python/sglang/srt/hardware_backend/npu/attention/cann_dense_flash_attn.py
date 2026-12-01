"""Opt-in eager dense sink attention; graph and unsupported inputs stay upstream.

SGLANG_NPU_DENSE_FLASH_ATTN_SINKS=off/full/all selects the experiment.
This adapter never changes the public attention_sinks auto implementation.
"""

import importlib
import logging
import os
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
