"""Standalone Ascend 950 acceptance for fused WeLM decode/verify metadata.

Uses the SGLang Triton implementation; no new wheel or service/model is used.
Run from the repository root:

    python test/manual/ascend/check_welmv4_decode_metadata.py --mode decode --graph
    python test/manual/ascend/check_welmv4_decode_metadata.py --mode verify --graph
    python test/manual/ascend/check_welmv4_decode_metadata.py --mode verify --short-slots
    python test/manual/ascend/check_welmv4_decode_metadata.py --full-only --int32

Checks independent CPU indexing, -1/0 sentinels, padding, page/tile tails,
shrinking lengths, stable graph buffers, and unchanged pre-verify L. This is
operator acceptance, not a distributed/model-accuracy or performance claim.
"""

import argparse
import math
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from sglang.srt.hardware_backend.npu.attention.welm_decode_metadata import (
    prepare_welm_decode_metadata,
)


def reference(req_table, req_ids, lengths, slots, swa_map, pages, page_size, width, delta):
    batch = lengths.numel()
    full_pages = torch.zeros(batch, pages, dtype=torch.int32)
    swa_pages = torch.zeros_like(full_pages) if swa_map is not None else None
    full_slots = torch.zeros(batch * width, dtype=torch.int64)
    full_slots[: slots.numel()] = slots.long()
    swa_slots = torch.zeros_like(full_slots) if swa_map is not None else None
    for row in range(batch):
        length, req = int(lengths[row]), int(req_ids[row])
        if length > 0:
            for page in range(pages):
                column = page * page_size
                if column >= length + delta or column >= req_table.shape[1]:
                    continue
                loc = int(req_table[req, column])
                full_pages[row, page] = loc // page_size
                if swa_map is not None:
                    swa_pages[row, page] = int(swa_map[loc]) // page_size
        if swa_map is not None:
            for token in range(row * width, (row + 1) * width):
                if token < slots.numel() and (delta > 0 or length > 0):
                    swa_slots[token] = swa_map[int(slots[token])]
    used_q = torch.where(lengths > 0, width, 0).int()
    used_kv = torch.where(lengths > 0, lengths + delta, 0).int()
    return (full_pages, swa_pages, full_slots, swa_slots, used_q, used_kv,
            lengths + delta if delta else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--mode", choices=("decode", "verify"), default="decode")
    parser.add_argument("--verify-width", type=int, default=3)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--short-slots", action="store_true")
    parser.add_argument("--full-only", action="store_true")
    parser.add_argument("--int32", action="store_true", help="Use INT32 req/length/slot inputs")
    parser.add_argument("--page-size", type=int, default=128)
    parser.add_argument("--context", type=int, default=70 * 128 - 13)
    parser.add_argument("--bench", action="store_true", help="Compare warmed graph device time")
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    width = args.verify_width if args.mode == "verify" else 1
    if not 1 <= width <= 16:
        raise ValueError("This acceptance fixture supports verify widths 1..16")
    delta = width if args.mode == "verify" else 0
    dtype = torch.int32 if args.int32 else torch.int64
    page_size, context = args.page_size, args.context
    if page_size <= 0 or context <= max(256, 2 * page_size):
        raise ValueError("Use a positive page size and context > max(256, 2*page_size)")
    batch, pages = 4, math.ceil(context / page_size) + 3
    # Non-aligned row/page tails exercise masked output stores.
    req_table = torch.arange(6 * context, dtype=torch.int32).view(6, context)
    req_table[0].zero_()
    req_table[1, 0] = -1
    req_table[2, page_size] = -1
    swa_map = torch.arange(6 * context + 1, dtype=torch.int64) % (32 * page_size)
    swa_map[-1] = -1  # SWAKVPool's appended negative-index sentinel.
    swa_map[511] = -1
    if args.full_only:
        swa_map = None
    ids = torch.tensor([1, 2, 0, 4], dtype=dtype)
    lengths = torch.tensor([130, 256, 0, context - 1], dtype=dtype)
    count = (batch - int(args.short_slots)) * width
    slots = torch.arange(510, 510 + count, dtype=dtype)
    slots[0] = -1
    slots[1] = 0
    req_gpu, ids_gpu, lengths_gpu, slots_gpu = (
        value.to(args.device) for value in (req_table, ids, lengths, slots)
    )
    swa_gpu = swa_map.to(args.device) if swa_map is not None else None
    guards = []

    def output(shape, output_dtype):
        size = math.prod(shape)
        backing = torch.full((size + 16,), -777, dtype=output_dtype, device=args.device)
        guards.append(backing)
        return backing[8 : size + 8].view(shape)

    full_pages = output((batch, pages), torch.int32)
    swa_pages = output((batch, pages), torch.int32) if swa_map is not None else None
    full_slots = output((batch * width,), torch.int64)
    swa_slots = output((batch * width,), torch.int64) if swa_map is not None else None
    used_q, used_kv = output((batch,), torch.int32), output((batch,), torch.int32)
    attention_lengths = output((batch,), dtype) if delta else None
    outputs = (full_pages, swa_pages, full_slots, swa_slots, used_q, used_kv, attention_lengths)
    pointers = [value.data_ptr() for value in outputs if value is not None]
    metadata = SimpleNamespace(
        block_tables=full_pages, block_tables_swa=swa_pages,
        full_out_cache_loc_int64=full_slots, swa_out_cache_loc=swa_slots,
        welm_flash_seqused_q=used_q, welm_flash_seqused_kv=used_kv,
    )

    def launch():
        prepare_welm_decode_metadata(
            req_to_token=req_gpu, req_ids=ids_gpu, seq_lens=lengths_gpu,
            write_locs=slots_gpu, swa_map=swa_gpu, metadata=metadata,
            page_size=page_size, query_width=width, length_delta=delta,
            attention_lens=attention_lengths,
        )

    launch()
    graph = None
    if args.graph:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            launch()

    cases = [
        (ids, lengths),
        # Invalid request ids on padding rows must never be dereferenced.
        (torch.tensor([5, 999999, 999999, 1], dtype=dtype),
         torch.tensor([1, 0, 0, 129], dtype=dtype)),
        (torch.full((batch,), 999999, dtype=dtype), torch.zeros(batch, dtype=dtype)),
    ]
    for iteration, (live_ids, live_lengths) in enumerate(cases):
        live_slots = slots.clone()
        if iteration:
            live_slots[0] = 511  # Replayed slot values must not be warmup constants.
        ids_gpu.copy_(live_ids)
        lengths_gpu.copy_(live_lengths)
        slots_gpu.copy_(live_slots)
        if graph is not None:
            graph.replay()
        else:
            launch()
        expected = reference(req_table, live_ids, live_lengths, live_slots,
                             swa_map, pages, page_size, width, delta)
        for name, actual, wanted in zip(
            ("Full pages", "SWA pages", "Full slots", "SWA slots", "used Q", "used KV", "attention L"),
            outputs, expected,
        ):
            if actual is not None:
                torch.testing.assert_close(actual.cpu(), wanted, rtol=0, atol=0, msg=name)
        torch.testing.assert_close(lengths_gpu.cpu(), live_lengths, rtol=0, atol=0)
        torch.testing.assert_close(req_gpu.cpu(), req_table, rtol=0, atol=0)
        for backing in guards:
            assert bool((backing[:8].cpu() == -777).all())
            assert bool((backing[-8:].cpu() == -777).all())
        assert pointers == [value.data_ptr() for value in outputs if value is not None]
    print(f"PASS: {args.mode}, dtype={dtype}, graph={args.graph}, full_only={args.full_only}, "
          f"short_slots={args.short_slots}; sentinel/padding/shrink/input-L checks")
    if args.bench:
        from test_welmv4_step_ops import benchmark_graph_us

        ids_gpu.copy_(ids)
        lengths_gpu.copy_(lengths)
        slots_gpu.copy_(slots)
        starts = torch.arange(pages, device=args.device) * page_size
        token_rows = torch.arange(batch * width, device=args.device) // width

        def native():
            valid_rows = lengths_gpu > 0
            valid = (valid_rows[:, None] & (starts[None, :] < lengths_gpu[:, None] + delta)
                     & (starts[None, :] < context))
            request = torch.where(valid, ids_gpu[:, None], 0)
            column = torch.where(valid, starts[None, :], 0)
            loc = torch.where(valid, req_gpu[request, column], 0)
            full_pages.copy_(loc // page_size)
            full_slots[:count].copy_(slots_gpu)
            if count < batch * width:
                full_slots[count:].zero_()
            if swa_gpu is not None:
                swa_pages.copy_(torch.where(valid, swa_gpu[loc.long()], 0) // page_size)
                valid_slots = (token_rows < batch - int(args.short_slots))
                if not delta:
                    valid_slots = valid_slots & valid_rows[token_rows]
                swa_slots.copy_(torch.where(valid_slots, swa_gpu[full_slots], 0))
            used_q.copy_(torch.where(valid_rows, width, 0))
            used_kv.copy_(torch.where(valid_rows, lengths_gpu + delta, 0))
            if attention_lengths is not None:
                attention_lengths.copy_(lengths_gpu + delta)

        native()
        expected = reference(req_table, ids, lengths, slots, swa_map, pages, page_size, width, delta)
        for actual, wanted in zip(outputs, expected):
            if actual is not None:
                torch.testing.assert_close(actual.cpu(), wanted, rtol=0, atol=0)
        print(f"metadata B={batch}, D={width}, pages={pages}, page_size={page_size}: "
              f"native={benchmark_graph_us(native):.3f} us, "
              f"triton={benchmark_graph_us(launch):.3f} us (no FlashAttnMetadata)")


if __name__ == "__main__":
    main()
