"""Single-NPU acceptance check for BF16 mirror-consumer Q/KV fusion.

No server/checkpoint/distributed launch is needed. From the repository root:
  PYTHONPATH=python python test/manual/ascend/check_welmv4_fused_mirror_qkv.py
  PYTHONPATH=python python test/manual/ascend/check_welmv4_fused_mirror_qkv.py \
      --tp 1 2 4 --tokens 4 20 --layout packed split

M=4 represents decode; M=20 covers a fixed-width verify window and a partial
16-row tile. Each case checks eager and two graph replays with changed values,
positions, slots and padding. The dimensions match WeLM (H=2048, D=256).
Optional --inputs accepts a torch.save dictionary of CPU tensors named hidden,
weight, gamma, positions, cos_sin, slots, mirror_k, mirror_v (one --tp only).
Raw K/V row strides are preserved. --eps must match the saved layer.

Requires the deployed CANNBotDSL 0.8.0 SDK and supported NPU/toolchain. This
checks operator values/cache writes, not full model accuracy or end-to-end
latency. Timings are NPU-event averages, not a claim that the 2x target is met.
"""

import argparse
import itertools

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

from cannbotdsl.ops.info import get_platform_info

from sglang.srt.layers.welmv4_static_decode_qkv_kernel import compile_qkv


def random_inputs(tp, tokens, layout, device):
    qw, kvw = (24 // tp) * 256, max(1, 2 // tp) * 256
    hidden = torch.randn((tokens, 2048), device=device).bfloat16()
    weight = (torch.randn((qw, 2048), device=device) * 0.02).bfloat16()
    gamma = (1 + 0.1 * torch.randn((1, 256), device=device)).bfloat16()
    # Match source-layer split views, including a nonzero storage offset.
    source = torch.randn((tokens, qw + 4 * kvw), device=device).bfloat16()
    mirror_k = source[:, qw + 2 * kvw : qw + 3 * kvw]
    mirror_v = source[:, qw + 3 * kvw :]
    if layout == "packed":
        mirror_k, mirror_v = mirror_k.contiguous(), mirror_v.contiguous()
    rows = torch.arange(tokens, dtype=torch.int64, device=device)
    positions = ((rows // 4) * 37 + rows % 4 + 17) % 8192
    slots = rows * 3 + 1
    if tokens > 2:
        slots[-2], slots[-1] = 0, -1
    angles = torch.arange(8192, device=device, dtype=torch.float32)[:, None]
    angles = angles * torch.linspace(0.001, 0.1, 32, device=device)[None, :]
    cos_sin = torch.cat((angles.cos(), angles.sin()), dim=1).contiguous()
    return dict(
        hidden=hidden, weight=weight, gamma=gamma, positions=positions,
        cos_sin=cos_sin, slots=slots, mirror_k=mirror_k, mirror_v=mirror_v,
    )


def load_inputs(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    result = {}
    for name in (
        "hidden", "weight", "gamma", "positions", "cos_sin", "slots",
        "mirror_k", "mirror_v",
    ):
        tensor = saved[name]
        if name in ("mirror_k", "mirror_v"):
            if tensor.dim() != 2 or tensor.stride(1) != 1:
                raise ValueError(f"{name} must be a row-major [M,KVW] tensor")
            backing = torch.empty(
                (tensor.shape[0], tensor.stride(0)), dtype=tensor.dtype, device=device
            )
            result[name] = backing[:, : tensor.shape[1]]
            result[name].copy_(tensor.to(device))
        else:
            result[name] = tensor.to(device).contiguous()
    return result


def reference(inputs, eps):
    q = F.linear(inputs["hidden"], inputs["weight"])
    k = inputs["mirror_k"].view(q.shape[0], -1, 256).float()
    k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + eps)
    k = (k * inputs["gamma"].float()).bfloat16()
    cs = inputs["cos_sin"][inputs["positions"]]
    cos, sin = cs[:, None, :32], cs[:, None, 32:]

    def rope(tensor):
        heads = tensor.reshape(q.shape[0], -1, 256)
        out = heads.clone()
        lo, hi = heads[..., 192:224].float(), heads[..., 224:256].float()
        out[..., 192:224] = (lo * cos - hi * sin).bfloat16()
        out[..., 224:256] = (lo * sin + hi * cos).bfloat16()
        return out.reshape(q.shape[0], -1)

    return rope(q), rope(k), inputs["mirror_v"]


def check_case(tp, inputs, args):
    m = inputs["hidden"].shape[0]
    qw, kvw = (24 // tp) * 256, max(1, 2 // tp) * 256
    if inputs["weight"].shape != (qw, 2048):
        raise ValueError("--tp does not match the Q weight shape")
    if any(inputs[n].shape != (m, kvw) for n in ("mirror_k", "mirror_v")):
        raise ValueError("mirror K/V shape does not match M and attention TP")
    max_slot = int(inputs["slots"].max().item())
    cache_rows = max(max_slot + 2 * m + 64, 128)
    program = compile_qkv(
        cache_rows, inputs["cos_sin"].shape[0], tp_size=tp, has_mirror=False,
        static_m=m, max_blocks=args.max_blocks, mirror_consumer=True,
        mirror_k_stride=tuple(inputs["mirror_k"].stride()),
        mirror_v_stride=tuple(inputs["mirror_v"].stride()),
    )
    options = dict(device=args.device, dtype=torch.bfloat16)
    outputs = [torch.empty((m, width), **options) for width in (qw, kvw, kvw)]
    caches = [torch.empty((cache_rows, kvw), **options) for _ in range(2)]
    call_args = (
        inputs["hidden"], inputs["weight"], inputs["gamma"], inputs["positions"],
        inputs["cos_sin"], inputs["slots"], *outputs,
        inputs["mirror_k"], inputs["mirror_v"], *caches, args.eps,
    )

    def reset_outputs():
        for tensor in outputs:
            tensor.fill_(float("nan"))
        for tensor in caches:
            tensor.fill_(-7)

    def validate(run, label):
        reset_outputs()
        raw_before = [inputs[n].cpu().clone() for n in ("mirror_k", "mirror_v")]
        expected = [t.cpu() for t in reference(inputs, args.eps)]
        run()
        torch.npu.synchronize()
        actual = [t.cpu() for t in outputs]
        for name, out, ref in zip(("Q", "K", "V"), actual, expected):
            torch.testing.assert_close(
                out, ref, rtol=0 if name == "V" else args.rtol,
                atol=0 if name == "V" else args.atol, msg=f"{label} {name}",
            )
        slots = inputs["slots"].cpu()
        positive = slots > 0
        for dense, cache in zip(actual[1:], caches):
            cached = cache.cpu()
            torch.testing.assert_close(
                cached[slots[positive]], dense[positive], rtol=0, atol=0
            )
            untouched = torch.ones(cache_rows, dtype=torch.bool)
            untouched[slots[positive]] = False
            assert (cached[untouched] == -7).all(), "dummy/unaddressed cache changed"
        for name, original in zip(("mirror_k", "mirror_v"), raw_before):
            torch.testing.assert_close(inputs[name].cpu(), original, rtol=0, atol=0)
        errors = [(out.float() - ref.float()).abs().max().item()
                  for out, ref in zip(actual[:2], expected[:2])]
        print(f"{label}: PASS, max abs Q/K = {errors}", flush=True)

    launch = lambda: program(*call_args)
    validate(launch, "eager")
    # Warmup precedes capture and all subsequent launches use stable addresses.
    launch()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        launch()
    validate(graph.replay, "graph replay 1")

    # Change values and metadata in place. Previously padded rows now write;
    # a different row becomes padding. No captured pointer may be replaced.
    inputs["hidden"].mul_(0.75)
    inputs["mirror_k"].mul_(-0.5)
    inputs["mirror_v"].add_(0.25)
    inputs["positions"].add_(7).remainder_(inputs["cos_sin"].shape[0])
    new_slots = torch.arange(m, device=args.device, dtype=torch.int64) * 2 + 3
    if m > 1:
        new_slots[0] = 0
    inputs["slots"].copy_(new_slots)
    validate(graph.replay, "graph replay 2 (changed padding/slots)")
    for _ in range(5):
        graph.replay()
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(args.iters):
        graph.replay()
    end.record()
    end.synchronize()
    latency_us = start.elapsed_time(end) * 1000 / args.iters
    print(f"graph replay NPU-event mean: {latency_us:.3f} us", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--tp", type=int, nargs="+", choices=(1, 2, 4), default=[1])
    parser.add_argument("--tokens", type=int, nargs="+", default=[4])
    parser.add_argument(
        "--layout", nargs="+", choices=("packed", "split"),
        default=["packed", "split"],
    )
    parser.add_argument("--inputs", help="optional torch.save input dictionary")
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--iters", type=int, default=100)
    args = parser.parse_args()
    if args.iters < 1 or any(m < 1 for m in args.tokens):
        parser.error("tokens and iters must be positive")
    if args.inputs and len(args.tp) != 1:
        parser.error("--inputs requires exactly one --tp")
    torch.npu.set_device(args.device)
    torch.manual_seed(1234)
    info = get_platform_info(stream=torch.npu.current_stream())
    if not info.available or info.cube_core_num < 1:
        raise RuntimeError("CANNBotDSL could not obtain the NPU core budget")
    args.max_blocks = int(info.cube_core_num)
    if args.inputs:
        check_case(args.tp[0], load_inputs(args.inputs, args.device), args)
    else:
        for tp, tokens, layout in itertools.product(args.tp, args.tokens, args.layout):
            print(f"TP={tp}, M={tokens}, layout={layout}", flush=True)
            check_case(tp, random_inputs(tp, tokens, layout, args.device), args)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
