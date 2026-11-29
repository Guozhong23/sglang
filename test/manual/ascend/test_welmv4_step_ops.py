"""Standalone device acceptance for WeLM step operators and helpers.

No model checkpoint, service, process group, or new sgl-kernel-npu wheel is needed.
Run each operator independently with the existing Triton Ascend environment:

    python test/manual/ascend/test_welmv4_step_ops.py --op lookup
    python test/manual/ascend/test_welmv4_step_ops.py --op final_norm
    python test/manual/ascend/test_welmv4_step_ops.py --op oe_hash
    python test/manual/ascend/test_welmv4_step_ops.py --op hash_lookup --graph --bench

Add --graph to check changed inputs replayed through one captured graph.
These checks cover the local operators, not distributed reduction or model accuracy.
"""

import argparse
import statistics
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401


def check(actual, expected):
    torch.testing.assert_close(
        actual.cpu(), expected.cpu(), rtol=0, atol=0, equal_nan=True
    )


def graph_call(fn):
    fn()  # Initialize the operator before capture.
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = fn()
    return graph, result


def benchmark_graph_us(fn, repeats=100):
    """Median of five device-event intervals; compile/capture are excluded."""
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(repeats):
            fn()
    for _ in range(3):
        graph.replay()
    torch.npu.synchronize()
    samples = []
    for _ in range(5):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / repeats)
    return statistics.median(samples)


def lookup_reference(ids, tables, shards):
    # Same original-vocab / added-vocab mapping as VocabParallelEmbedding.
    outputs = []
    for branch, table in enumerate(tables):
        start, end, padding, added_start, added_end = shards[branch]
        index = ids[branch].long()
        original = (index >= start) & (index < end)
        added = (index >= added_start) & (index < added_end)
        valid = original | added
        added_offset = added_start - (end - start) - padding
        offset = start * original + added_offset * added
        index = valid * (index - offset)
        value = F.embedding(index, table)
        outputs.append(value.masked_fill(~valid[:, None], 0))
    return torch.cat(outputs, dim=-1)


def verify_lookup(device, use_graph):
    from sglang.srt.layers.welmv4_oe_lookup import welm_oe_lookup_npu

    # Include local shard misses, the padded original-vocab gap, empty original
    # and empty added ranges. Negative IDs here test the raw op's local miss
    # contract; the model's optional global OOB diagnostics run separately.
    shards = [(10, 15, 3, 100, 102), (30, 30, 4, 200, 203),
              (0, 8, 0, 8, 8), (64, 67, 1, 120, 122)]
    generator = torch.Generator().manual_seed(21)
    tables = [
        torch.randn(e - s + p + z - a, 512, generator=generator)
        .bfloat16().to(device)
        for s, e, p, a, z in shards
    ]
    for dtype in (torch.int32, torch.int64):
        for rows in (0, 1, 4, 17, 128):
            ids_cpu = torch.empty((4, rows), dtype=dtype)
            for branch, (s, e, p, a, z) in enumerate(shards):
                choices = torch.tensor([-1, s - 1, s, e - 1, e, a - 1, a, z - 1, z])
                ids_cpu[branch] = choices.repeat((rows + 8) // 9)[:rows]
            ids = ids_cpu.to(device)
            # The op owns only the contiguous middle slice, not the sentinels.
            storage = torch.full((rows * 2048 + 64,), -321,
                                 dtype=torch.bfloat16, device=device)
            output = storage[32:-32].view(rows, 2048)

            def run():
                welm_oe_lookup_npu(ids, tables, shards, output)
                return output

            check(run(), lookup_reference(ids, tables, shards))
            if use_graph and rows:
                graph, captured = graph_call(run)
                for shifted in (ids_cpu.roll(1, dims=1), ids_cpu + 1):
                    ids.copy_(shifted)
                    graph.replay()
                    check(captured, lookup_reference(ids, tables, shards))
            check(storage[:32], torch.full_like(storage[:32], -321))
            check(storage[-32:], torch.full_like(storage[-32:], -321))
    print("lookup: exact local-shard mapping and output guards passed")


def verify_final_norm(device, use_graph):
    from sglang.srt.layers.welmv4_step_ops import welm_final_norm

    generator = torch.Generator().manual_seed(31)
    weight = (1 + 0.1 * torch.randn(2048, generator=generator)).bfloat16().to(device)
    norm = SimpleNamespace(weight=weight, eps=1e-6, num_sms=8 * 32)

    def verify(output, hidden, residual):
        if output is None:
            raise RuntimeError("Test inputs do not satisfy the fused final norm contract")
        normalized, pre_norm = output
        expected_pre_norm = (hidden.float() + residual.float()).bfloat16()
        check(pre_norm, expected_pre_norm)  # MTP captured tensor: exact BF16.
        expected = F.rms_norm(expected_pre_norm, weight.shape, weight, eps=norm.eps)
        # A different reduction implementation can round the normalized output
        # differently. This tolerance is a local acceptance gate, not a model
        # accuracy claim; the captured pre-norm tensor above has no tolerance.
        torch.testing.assert_close(
            normalized.cpu(), expected.cpu(), rtol=1e-2, atol=1e-2
        )

    # Exercise the existing one-, two-, and four-row Triton implementations.
    for rows in (1, 4, 41, 225):
        hidden_cpu = torch.randn(rows, 2048, generator=generator).bfloat16()
        residual_cpu = torch.randn(rows, 2048, generator=generator)
        hidden_cpu[:, :4] = torch.tensor([1, 1.0078125, -1, 0])
        residual_cpu[:, :4] = torch.tensor([2**-8, 2**-8, 1, 2**-133])
        hidden = hidden_cpu.to(device)
        residual = residual_cpu.to(device)
        verify(welm_final_norm(norm, hidden, residual), hidden, residual)
        if use_graph:
            graph, output = graph_call(lambda: welm_final_norm(norm, hidden, residual))
            residual.mul_(0.5)
            graph.replay()
            verify(output, hidden, residual)
    assert welm_final_norm(
        norm,
        torch.empty((0, 2048), dtype=torch.bfloat16, device=device),
        torch.empty((0, 2048), dtype=torch.float32, device=device),
    ) is None
    print("final_norm: exact BF16 pre-norm and normalized rtol=atol=0.01 passed")


def verify_oe_hash(device, use_graph):
    from sglang.srt.layers.welmv4_npu_op import (
        welmv4_oe_hash_decode_4way_npu,
        welmv4_oe_hash_prefill_4way_npu,
    )

    # Keep the existing hash math, including its uint32 overflow semantics.
    # Only compare the old int32 output storage with new int64 storage.
    generator = torch.Generator().manual_seed(41)
    kwargs = dict(vocab_size=128256, oe_vocab_sizes=(65537, 65539, 65543, 65551))

    def compare_pair(run, input_ids):
        def pair():
            return run(torch.int32), run(torch.int64)

        out32, out64 = pair()
        check(out64, out32.long())
        if use_graph and input_ids.numel():
            graph, outputs = graph_call(pair)
            input_ids.copy_((input_ids + 1) % kwargs["vocab_size"])
            graph.replay()
            expected32 = run(torch.int32)
            check(outputs[0], expected32)
            check(outputs[1], expected32.long())

    for rows in (0, 1, 4, 128):
        table = torch.randint(
            kwargs["vocab_size"], (max(rows, 1), 64), generator=generator
        ).int().to(device)
        input_ids = torch.randint(
            kwargs["vocab_size"], (rows,), generator=generator
        ).long().to(device)
        requests = torch.arange(rows, dtype=torch.int32, device=device)
        columns = torch.tensor([-1, 0, 1, 63], dtype=torch.int32).repeat(
            (rows + 3) // 4
        )[:rows].to(device)

        def decode(dtype):
            return welmv4_oe_hash_decode_4way_npu(
                input_ids, table, requests, columns, output_dtype=dtype, **kwargs
            )

        compare_pair(decode, input_ids)

    # The fixed-width three-token layout also exercises target verify's use of
    # the prefill hash helper, without changing ordinary prefill dispatch.
    for request_count in (0, 4):
        table = torch.randint(
            kwargs["vocab_size"], (max(request_count, 1), 64), generator=generator
        ).int().to(device)
        input_ids = torch.randint(
            kwargs["vocab_size"], (request_count * 3,), generator=generator
        ).long().to(device)
        requests = torch.arange(request_count, dtype=torch.int32, device=device)
        offsets = requests * 3
        lengths = torch.full_like(requests, 3)
        columns = torch.tensor([0, 1, 3, 24], dtype=torch.int32)[:request_count].to(device)

        def prefill(dtype):
            return welmv4_oe_hash_prefill_4way_npu(
                input_ids, table, requests, offsets, lengths, columns,
                max_req_len=3, output_dtype=dtype, **kwargs
            )

        compare_pair(prefill, input_ids)
    print("oe_hash: int32/int64 outputs exactly match for decode and verify layouts")


def hash_reference(tokens, history, requests, columns, width, vocab, sizes, offsets=None):
    """CPU integer oracle: explicit wraparound, including verify group boundaries."""
    ids = torch.empty((4, tokens.numel()), dtype=torch.int64)
    for request, history_row in enumerate(requests.tolist()):
        first = request * width if offsets is None else int(offsets[request])
        for offset in range(width):
            row = first + offset
            position = int(columns[request]) + offset
            previous = []
            for distance in (1, 2):
                value = (int(tokens[row - distance]) if offset >= distance else
                         int(history[history_row, position - distance])
                         if position >= distance else 0)
                previous.append(value)
            packed2 = int(tokens[row]) + previous[0] * vocab
            packed3 = packed2 + previous[1] * vocab * vocab
            for branch, size in enumerate(sizes):
                packed = packed2 if branch < 2 else packed3
                ids[branch, row] = ((packed * 2654435761) & 0xFFFFFFFF) % size
    return ids


def verify_hash_lookup(device, use_graph):
    from sglang.srt.layers.welmv4_oe_lookup import welm_oe_hash_lookup_npu

    generator = torch.Generator().manual_seed(51)
    vocab, sizes = 128256, (101, 103, 107, 109)
    # TP is simulated locally: compare every rank's local output, then sum.
    # Real process-group ordering/collectives still require the full service.
    cases = [(0, 1, 1), (1, 1, 1), (17, 1, 1), (128, 1, 1)]
    cases += [(4, width, tp) for tp in (1, 2, 4) for width in (1, 3)]
    for batch, width, tp in cases:
        history_cpu = torch.randint(vocab, (max(batch, 1), 64), generator=generator).int()
        tokens_cpu = torch.randint(vocab, (batch * width,), generator=generator).long()
        requests_cpu = torch.arange(batch, dtype=torch.int64).flip(0)
        columns_cpu = torch.tensor([0, 1, 2, 63], dtype=torch.int64).repeat(
            (batch + 3) // 4
        )[:batch]
        # Reverse whole verify groups: the kernel must honor supplied offsets,
        # not silently replace a non-None offsets buffer with request*D.
        offsets_cpu = requests_cpu * width if width > 1 else None
        tokens, history, requests, columns = [v.to(device) for v in
                                               (tokens_cpu, history_cpu, requests_cpu, columns_cpu)]
        offsets = None if offsets_cpu is None else offsets_cpu.to(device)
        global_tables = [torch.randn(size, 512, generator=generator).bfloat16() for size in sizes]
        ids = hash_reference(tokens_cpu, history_cpu, requests_cpu, columns_cpu,
                             width, vocab, sizes, offsets_cpu)
        summed = torch.zeros((batch * width, 2048), dtype=torch.bfloat16)
        for rank in range(tp):
            shards, tables_cpu = [], []
            for size, table in zip(sizes, global_tables):
                original_size = size - 8
                org_cap, added_cap = (original_size + tp - 1) // tp, (8 + tp - 1) // tp
                start, end = rank * org_cap, min((rank + 1) * org_cap, original_size)
                a, z = original_size + rank * added_cap, min(original_size + (rank + 1) * added_cap, size)
                padding = org_cap - (end - start)
                shards.append((start, end, padding, a, z))
                tables_cpu.append(torch.cat((table[start:end], torch.zeros(padding, 512, dtype=table.dtype), table[a:z])))
            tables = [table.to(device) for table in tables_cpu]
            storage = torch.full((batch * width * 2048 + 64,), -321, dtype=torch.bfloat16, device=device)
            output = storage[32:-32].view(batch * width, 2048)

            def run(block_rows=None):
                return welm_oe_hash_lookup_npu(
                    tokens, history, requests, columns, tables, shards, output,
                    vocab_size=vocab, oe_vocab_sizes=sizes, width=width,
                    token_offsets=offsets, block_rows=block_rows,
                )

            tokens.copy_(tokens_cpu)
            wanted = lookup_reference(ids, tables_cpu, shards)
            check(run(), wanted)
            summed += output.cpu()
            if width > 1:
                saved_offsets = offsets
                offsets = None
                implicit_ids = hash_reference(tokens_cpu, history_cpu, requests_cpu, columns_cpu,
                                              width, vocab, sizes)
                check(run(), lookup_reference(implicit_ids, tables_cpu, shards))
                offsets = saved_offsets
            if use_graph and batch:
                graph, captured = graph_call(run)
                changed = (tokens_cpu + 1) % vocab
                tokens.copy_(changed)
                graph.replay()
                changed_ids = hash_reference(changed, history_cpu, requests_cpu, columns_cpu,
                                             width, vocab, sizes, offsets_cpu)
                check(captured, lookup_reference(changed_ids, tables_cpu, shards))
                # Request mappings/history are live graph inputs as well.
                live_requests = requests_cpu.flip(0)
                live_columns = torch.full_like(columns_cpu, 5)
                live_history = (history_cpu + 7) % vocab
                requests.copy_(live_requests)
                columns.copy_(live_columns)
                history.copy_(live_history)
                if offsets is not None:
                    live_offsets = offsets_cpu.flip(0)
                    offsets.copy_(live_offsets)
                else:
                    live_offsets = None
                graph.replay()
                changed_ids = hash_reference(changed, live_history, live_requests, live_columns,
                                             width, vocab, sizes, live_offsets)
                check(captured, lookup_reference(changed_ids, tables_cpu, shards))
                tokens.copy_(tokens_cpu)
                requests.copy_(requests_cpu)
                columns.copy_(columns_cpu)
                history.copy_(history_cpu)
                if offsets is not None:
                    offsets.copy_(offsets_cpu)
            # Check the same algorithm at both ends of its tiling range.
            if batch == 17:
                for block_rows in (1, 8):
                    check(run(block_rows), wanted)
            check(storage[:32], torch.full_like(storage[:32], -321))
            check(storage[-32:], torch.full_like(storage[-32:], -321))
        expected = torch.cat([F.embedding(ids[i], table) for i, table in enumerate(global_tables)], -1)
        check(summed, expected)
    print("hash_lookup: exact CPU hash/lookup, TP1/2/4 local shards, verify boundaries and guards passed")


def benchmark_hash_lookup(device, batch, width):
    from sglang.srt.layers.welmv4_npu_op import (
        welmv4_oe_hash_decode_4way_npu, welmv4_oe_hash_prefill_4way_npu,
    )
    from sglang.srt.layers.welmv4_oe_lookup import welm_oe_hash_lookup_npu, welm_oe_lookup_npu

    vocab, sizes = 128256, (65537, 65539, 65543, 65551)
    tokens = torch.randint(vocab, (batch * width,), device=device, dtype=torch.int64)
    history = torch.randint(vocab, (batch, 64), device=device, dtype=torch.int32)
    requests = torch.arange(batch, device=device, dtype=torch.int32)
    columns = torch.full((batch,), 32, dtype=torch.int32, device=device)
    offsets = requests * width
    lengths = torch.full_like(requests, width)
    tables = [torch.randn(size, 512, device=device).bfloat16() for size in sizes]
    shards = [(0, size, 0, size, size) for size in sizes]
    output = torch.empty((batch * width, 2048), dtype=torch.bfloat16, device=device)
    kwargs = dict(vocab_size=vocab, oe_vocab_sizes=sizes)

    def hash_only():
        if width == 1:
            return welmv4_oe_hash_decode_4way_npu(tokens, history, requests, columns,
                                                output_dtype=torch.int64, **kwargs)
        return welmv4_oe_hash_prefill_4way_npu(tokens, history, requests, offsets, lengths, columns,
                                             max_req_len=width, output_dtype=torch.int64, **kwargs)

    def separate():
        return welm_oe_lookup_npu(hash_only(), tables, shards, output)

    def native():
        ids = hash_only()
        return torch.cat([F.embedding(ids[i], table) for i, table in enumerate(tables)], -1)

    def fused(block_rows=None):
        return welm_oe_hash_lookup_npu(tokens, history, requests, columns, tables, shards, output,
                                       width=width, block_rows=block_rows, **kwargs)

    ids = hash_only()
    expected = torch.cat([F.embedding(ids[i], table) for i, table in enumerate(tables)], -1)
    check(separate(), expected)
    check(fused(), expected)
    check(native(), expected)
    print(f"synthetic OE B={batch}, D={width}, device-resident tables, no TP collective:")
    print(f"  hash + 4 native lookups + concat (TP1): {benchmark_graph_us(native):.3f} us")
    print(f"  hash + Triton lookup: {benchmark_graph_us(separate):.3f} us")
    print(f"  fused (default tile): {benchmark_graph_us(fused):.3f} us")
    for block_rows in (1, 2, 4, 8):
        def candidate():
            return fused(block_rows)

        check(candidate(), expected)
        print(f"  fused (rows/tile={block_rows}): {benchmark_graph_us(candidate):.3f} us")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--op",
        choices=("lookup", "final_norm", "oe_hash", "hash_lookup", "all"),
        default="all",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--bench-batch", type=int, default=4)
    parser.add_argument("--bench-width", type=int, default=1)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    device = torch.device(f"npu:{args.device}")
    cases = {"lookup": verify_lookup, "final_norm": verify_final_norm,
             "oe_hash": verify_oe_hash, "hash_lookup": verify_hash_lookup}
    for name, verify in cases.items():
        if args.op in ("all", name):
            verify(device, args.graph)
    if args.bench:
        if args.bench_batch <= 0 or args.bench_width <= 0:
            raise ValueError("Benchmark batch and width must be positive")
        benchmark_hash_lookup(device, args.bench_batch, args.bench_width)


if __name__ == "__main__":
    main()
