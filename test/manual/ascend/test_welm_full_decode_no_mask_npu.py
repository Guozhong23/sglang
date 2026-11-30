"""Manual native Full Decode FlashAttn graph replay checks on 950DT.

Run on the server only:
  python -m pytest -q test/manual/ascend/test_welm_full_decode_no_mask_npu.py

The graph captures actual FlashAttnMetadata -> FlashAttn calls. Zero-length
rows must remain exactly zero after previously active replays; no fallback or
output masking is used. This does not validate a complete TP/DP/EP service.
"""

import math

import pytest
import torch


def _reference(q, logical_k, logical_v, lengths, sinks):
    """FP32 CPU reference from logical KV, independently of physical pages."""
    result = torch.zeros_like(q, dtype=torch.float32)
    hq, dim = q.shape[1:]
    hkv = logical_k.shape[2]
    for row, length in enumerate(lengths):
        if not length:
            continue
        for head in range(hq):
            kv_head = head // (hq // hkv)
            score = logical_k[row, :length, kv_head].float() @ q[row, head].float()
            score *= dim ** -0.5
            prob = torch.cat((score, sinks[head:head + 1])).softmax(0)[:-1]
            result[row, head] = prob @ logical_v[row, :length, kv_head].float()
    return result


@pytest.mark.parametrize("mode", [0, 3])
@pytest.mark.parametrize("bs", [1, 4])
def test_full_decode_graph_partial_and_all_padding(mode, bs):
    import torch_npu  # noqa: F401
    import cann_ops_transformer

    assert torch.npu.is_available(), "This manual test requires an NPU"
    device = torch.device("npu", torch.npu.current_device())
    assert "950DT" in torch.npu.get_device_name(device)
    generator = torch.Generator().manual_seed(20261130)
    hq, hkv, dim, page, context = 24, 2, 256, 128, 129
    q_cpu = (torch.randn(bs, hq, dim, generator=generator) * 0.2).bfloat16()
    logical_k = (torch.randn(bs, context, hkv, dim, generator=generator) * 0.2).bfloat16()
    logical_v = torch.randn(bs, context, hkv, dim, generator=generator).bfloat16()
    sinks_cpu = torch.linspace(-1.0, 1.0, hq)
    pages_per_row = math.ceil(context / page)
    pages = bs * pages_per_row
    # Page 0 is the production padding page. Page 1 contains NaNs and is used
    # as an in-bounds read sentinel. Active rows use shuffled pages >= 2.
    table_cpu = torch.randperm(pages, generator=generator).reshape(bs, pages_per_row) + 2
    key_cpu = torch.zeros(pages + 2, page, hkv, dim, dtype=torch.bfloat16)
    value_cpu = torch.zeros_like(key_cpu)
    key_cpu[1].fill_(float("nan"))
    value_cpu[1].fill_(float("nan"))
    for row in range(bs):
        for token in range(context):
            phys = table_cpu[row, token // page]
            key_cpu[phys, token % page] = logical_k[row, token]
            value_cpu[phys, token % page] = logical_v[row, token]
    q, key, value = [t.to(device) for t in (q_cpu, key_cpu, value_cpu)]
    sinks = sinks_cpu.to(device)
    cu_q = torch.arange(bs + 1, dtype=torch.int32, device=device)
    used_q = torch.ones(bs, dtype=torch.int32, device=device)
    used_kv = torch.full((bs,), context, dtype=torch.int32, device=device)
    table = table_cpu.to(device=device, dtype=torch.int32)
    mask = None if mode == 0 else torch.ones(2048, 2048, dtype=torch.int8, device=device).triu_(1)
    common = dict(cu_seqlens_q=cu_q, cu_seqlens_kv=None, seqused_q=used_q,
                  seqused_kv=used_kv, max_seqlen_q=1, max_seqlen_kv=-1,
                  mask_mode=mode, win_left=-1, win_right=-1,
                  layout_q="TND", layout_kv="PA_BBND", layout_out="TND")

    def body():
        metadata = cann_ops_transformer.flash_attn_metadata(hq, hkv, dim, **common)
        output, _ = cann_ops_transformer.flash_attn(
            q, key, value, block_table=table, sinks=sinks, attn_mask=mask,
            metadata=metadata, softmax_scale=dim ** -0.5,
            return_softmax_lse=False, **common,
        )
        return output

    # Match NPUCudaGraphBackend's native full-graph capture; metadata is an
    # actual captured producer, not a schedule computed once outside the graph.
    original_stream = torch.npu.current_stream(device)
    capture_stream = torch.npu.Stream(device=device)
    capture_stream.wait_stream(original_stream)
    graph = torch.npu.NPUGraph()
    pool = torch.npu.graph_pool_handle()
    with torch.npu.stream(capture_stream):
        for _ in range(2):
            torch.npu.synchronize()
            body()
        torch.npu.synchronize()
        with torch.npu.graph(graph, pool=pool, stream=capture_stream,
                             auto_dispatch_capture=True):
            output = body()
    original_stream.wait_stream(capture_stream)

    cases = [([129] * bs, 0), ([127] + [0] * (bs - 1), 0),
             ([128] + [0] * (bs - 1), 1), ([0] * bs, 0),
             ([0] * bs, 1), ([129] * bs, 0)]
    for lengths, padding_page in cases:
        host_table = table_cpu.to(torch.int32).clone()
        for row, length in enumerate(lengths):
            if not length:
                host_table[row].fill_(padding_page)
        table.copy_(host_table)
        used_q.copy_(torch.tensor([int(n > 0) for n in lengths], dtype=torch.int32))
        used_kv.copy_(torch.tensor(lengths, dtype=torch.int32))
        # Detect an unwritten graph output, including an all-padding replay.
        output.fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        actual = output.cpu()
        expected = _reference(q_cpu, logical_k, logical_v, lengths, sinks_cpu)
        assert actual.shape == (bs, hq, dim) and actual.dtype == torch.bfloat16
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.02)
        for row, length in enumerate(lengths):
            if not length:
                assert torch.count_nonzero(actual[row]) == 0
        live = torch.tensor(lengths) > 0
        if live.any():
            rel_l2 = (actual[live].float() - expected[live]).norm() / expected[live].norm().clamp_min(1e-12)
            assert rel_l2 < 0.008
