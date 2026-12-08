#!/usr/bin/env python3
"""User-run GPT-OSS service A/B capture; never starts or modifies a server.

Run from the SGLang repository root. Capture baseline using the original Triton
code or a wheel without the optional dense operators, then capture candidate
using the automatic dense path with --reference baseline.json. Use the SAME
framework release, server configuration and --execution eager|decode-graph
(default: eager); switch code revisions or kernel wheels between captures.
Legacy full/all labels remain accepted for existing captures.
Both executions require eager prefill; decode-graph requires the full decode
graph backend. The script never changes server configuration.
--label describes the operator's routing setup; it does not prove kernel hits.
--checkpoint-id must identify immutable weights, not a moving model alias.
Teacher forcing measures eager extend; greedy output scores measure actual
decode only while the two generated histories agree (token 0 is prefill).
Server configuration and response metadata are saved as evidence, but cannot
prove graph replay or FlashAttn dispatch. A profiler trace covering the tested
decode requests must establish both; numerical agreement alone can also occur
with the old sinks fallback. Compare's exit code reports numerical checks only.
An SWA boundary discrepancy needs an independent model reference, not a looser
tolerance. No validation is implied until the operator runs these checks.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import urllib.error
import urllib.request
import uuid


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def normalized_config(config):
    # Existing schema-1 captures required both graph phases to be disabled.
    return dict(config, execution=config.get("execution", "eager"))


def check_execution(server, execution):
    require(execution in ("eager", "decode-graph"), "Unknown execution mode")
    graphs = server.get("cuda_graph_config") or {}
    require(graphs.get("prefill", {}).get("backend") == "disabled",
            "Prefill graph backend must be explicitly disabled in /server_info")
    expected_decode = "disabled" if execution == "eager" else "full"
    require(graphs.get("decode", {}).get("backend") == expected_decode,
            f"--execution {execution} requires decode graph backend {expected_decode!r} "
            "in /server_info; configuration does not prove request replay")
    require(server.get("enable_torch_compile") is False, "torch.compile must be disabled")
    require(not server.get("speculative_algorithm"), "Speculative decoding must be disabled")


def route_evidence(execution):
    return {
        "route_verified": False,
        "decode_graph_replay_verified": False if execution == "decode-graph" else None,
        "reason": "Labels and server configuration do not identify the executed attention "
                  "kernel. Response metadata is retained without inferring dispatch. "
                  "Correlate a profiler trace with these requests to establish FlashAttn "
                  "dispatch and, for decode-graph, dispatch inside actual decode replays.",
    }


def http(args, endpoint, payload=None):
    request = urllib.request.Request(
        args.base_url.rstrip("/") + endpoint,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            require(response.status == 200, f"HTTP status {response.status}")
            result = json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read().decode()}") from error
    require(isinstance(result, dict) and not result.get("error"), str(result))
    return result


def score_rows(rows, count, top_k=None, expected_ids=None):
    require(isinstance(rows, list) and len(rows) == count, "Missing/truncated scores")
    require(expected_ids is None or len(expected_ids) == count, "Token ID count differs from scores")
    for index, row in enumerate(rows):
        entries = [row] if top_k is None else row
        require(isinstance(entries, list), "Missing top-k row")
        require(len(entries) == (1 if top_k is None else top_k), "Wrong top-k count")
        ids = []
        for entry in entries:
            require(isinstance(entry, list) and len(entry) >= 2, "Invalid score tuple")
            value, token = entry[:2]
            require(type(value) in (int, float) and math.isfinite(value), "Nonfinite score")
            require(type(token) is int and token >= 0, "Invalid token ID")
            ids.append(token)
        require(len(set(ids)) == len(ids), "Duplicate top-k token ID")
        if expected_ids is not None:
            require(ids == [expected_ids[index]], "Scored token differs from fixed input")


def generate(args, ids, salt, count, start=-1, require_hit=False):
    result = http(args, "/generate", {
        "input_ids": ids, "cache_salt": salt,
        "sampling_params": {"temperature": 0, "max_new_tokens": count, "ignore_eos": True},
        "return_logprob": True, "logprob_start_len": start,
        "top_logprobs_num": args.top_k, "return_text_in_logprobs": False,
    })
    meta = result.get("meta_info", {})
    require(meta.get("finish_reason", {}).get("type") == "length", f"Request failed: {meta}")
    require(meta.get("prompt_tokens") == len(ids), "Server changed prompt token count")
    require(meta.get("completion_tokens") == count, "Server truncated generation")
    cached = meta.get("cached_tokens")
    require(type(cached) is int and 0 <= cached < len(ids), "Missing/invalid cache evidence")
    require(not require_hit or cached > 0, "Prefix cache hit UNVERIFIED: cached_tokens == 0")
    score_rows(meta.get("output_token_logprobs"), count)
    score_rows(meta.get("output_top_logprobs"), count, args.top_k)
    output_ids = [row[1] for row in meta["output_token_logprobs"]]
    if "output_ids" in result:
        require(result["output_ids"] == output_ids, "Output IDs disagree with logprob IDs")
    scores = {"ids": output_ids, "logprobs": meta["output_token_logprobs"],
              "topk": meta["output_top_logprobs"], "cached_tokens": cached}
    # Keep request IDs, timings and any server-provided graph information for
    # trace correlation. These fields are observations, not dispatch assertions.
    score_keys = {"output_token_logprobs", "output_top_logprobs",
                  "input_token_logprobs", "input_top_logprobs"}
    scores["response_metadata"] = {key: value for key, value in meta.items()
                                   if key not in score_keys}
    if start >= 0:
        rows, top = meta.get("input_token_logprobs"), meta.get("input_top_logprobs")
        require(isinstance(rows, list) and len(rows) == len(ids) - start, "Input scores truncated")
        require(rows[0][:2] == [None, ids[start]], "Unexpected first input score sentinel")
        require(isinstance(top, list) and len(top) == len(rows) and top[0] is None,
                "Unexpected input top-k sentinel/length")
        score_rows(rows[1:], len(ids) - start - 1, expected_ids=ids[start + 1:])
        score_rows(top[1:], len(rows) - 1, args.top_k)
        scores.update(input_logprobs=rows[1:], input_topk=top[1:])
    return scores


def capture(args):
    # Offline comparison uses only the standard library; loading is capture-only.
    from transformers import AutoTokenizer

    require(args.output_len >= 2 and args.top_k > 0, "Need multi-step output and top-k")
    require(not Path(args.output).exists(), "Output already exists; choose a new capture file")
    require(len(set(args.input_lens)) == len(args.input_lens), "Duplicate input lengths")
    require(all(length >= 2 for length in args.input_lens), "Input lengths must be >= 2")
    require((args.label == "baseline") == (args.reference is None),
            "baseline must create a fixture; candidate/full/all require --reference baseline.json")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    require(tokenizer.is_fast, "A fast tokenizer is required for a complete fingerprint")
    fingerprint = digest({"backend": tokenizer.backend_tokenizer.to_str(),
                          "special_tokens": str(tokenizer.special_tokens_map)})
    server = http(args, "/server_info")
    expected = {"tp_size": args.tp_size, "page_size": args.page_size,
                "dtype": args.dtype, "kv_cache_dtype": args.kv_cache_dtype}
    for key, value in expected.items():
        require(server.get(key) == value, f"Server {key}={server.get(key)!r}, expected {value!r}")
    check_execution(server, args.execution)
    keys = ("model_path", "tokenizer_path", "revision", "tokenizer_revision", "load_format",
            "quantization", "attention_backend", "prefill_attention_backend",
            "decode_attention_backend", "context_length", "chunked_prefill_size",
            "random_seed", "enable_deterministic_inference", "pp_size", "dp_size",
            "enable_dp_attention", "cuda_graph_config", "enable_torch_compile", "version")
    config = dict(expected, execution=args.execution,
                  checkpoint_id=args.checkpoint_id, tokenizer_sha256=fingerprint,
                  input_lens=args.input_lens, output_len=args.output_len, top_k=args.top_k,
                  server={key: server.get(key) for key in keys})
    reference = read(args.reference) if args.reference else None
    if reference:
        require(reference["schema"] == 1 and reference["label"] == "baseline", "Invalid fixture")
        require(normalized_config(reference["config"]) == config,
                "Reference/candidate configuration differs; use the same --execution")
        require(len(reference["cases"]) == len(args.input_lens), "Incomplete fixture")
    seed = tokenizer.encode("Track the numbers carefully: 1, 2, 3. Explain the next step. ",
                            add_special_tokens=False)
    require(seed, "Tokenizer produced no input IDs")
    cases = []
    for index, length in enumerate(args.input_lens):
        fixture = reference["cases"][index] if reference else None
        ids = fixture["input_ids"] if fixture else (seed * (length // len(seed) + 1))[:length]
        require(len(ids) == length and all(type(i) is int and i >= 0 for i in ids), "Invalid input fixture")
        salt = "cann-dense-accuracy-" + uuid.uuid4().hex
        cold = generate(args, ids, salt, args.output_len)
        require(cold["cached_tokens"] == 0, "Fresh cache salt did not isolate cold prefill")
        warm = generate(args, ids, salt, args.output_len, require_hit=True)
        continuation = fixture["continuation"] if fixture else cold["ids"]
        require(len(continuation) == args.output_len, "Continuation fixture truncated")
        require(all(type(i) is int and i >= 0 for i in continuation), "Invalid continuation IDs")
        # SGLang prepends a null row at start; starting at L-1 scores ALL suffix
        # tokens and limits cache matching before that suffix, preserving extend.
        forced = generate(args, ids + continuation, salt, 1, length - 1, require_hit=True)
        cases.append({"input_ids": ids, "continuation": continuation,
                      "cold": cold, "prefix_hit": warm, "teacher_forced": forced})
        print(f"captured input={length}, prefix_cached={warm['cached_tokens']}", flush=True)
    server_after = http(args, "/server_info")
    check_execution(server_after, args.execution)
    require(all(server_after.get(key) == server.get(key) for key in (*expected, *keys)),
            "Server configuration changed during capture")
    result = {"schema": 1, "label": args.label, "config": config, "cases": cases,
              "server_info_before": server, "server_info_after": server_after,
              "route_evidence": route_evidence(args.execution),
              "notes": "Route label is operator supplied. Teacher forcing is eager extend. "
                       "A graph-enabled server can still execute the old sinks fallback; "
                       "this capture does not establish FlashAttn or graph replay."}
    with Path(args.output).open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    print("capture saved; FlashAttn route UNVERIFIED, profiler evidence required", flush=True)


def compare(args):
    baseline, candidate = read(args.baseline), read(args.candidate)
    require(baseline["schema"] == candidate["schema"] == 1, "Unknown schema")
    require(baseline["label"] == "baseline" and candidate["label"] in ("candidate", "full", "all"), "Invalid labels")
    config = normalized_config(baseline["config"])
    require(config == normalized_config(candidate["config"]),
            "Configuration identity mismatch (including version and execution); compare "
            "baseline/candidate with the same framework release and eager or decode-graph configuration")
    check_execution(config["server"], config["execution"])
    require(all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)), "Invalid tolerance")
    require(0 <= args.min_topk_overlap <= 1 and args.min_common_decode_steps >= 1, "Invalid coverage threshold")
    require(len(baseline["cases"]) == len(candidate["cases"]) == len(config["input_lens"]), "Missing cases")
    failures, reports = [], []

    def check_rows(left, right, name, top=False):
        count = len(left)
        score_rows(left, count, config["top_k"] if top else None)
        score_rows(right, count, config["top_k"] if top else None)
        worst, overlap = 0.0, 1.0
        for a, b in zip(left, right):
            a = {entry[1]: entry[0] for entry in a} if top else {a[1]: a[0]}
            b = {entry[1]: entry[0] for entry in b} if top else {b[1]: b[0]}
            shared = a.keys() & b.keys()
            overlap = min(overlap, len(shared) / len(a))
            if (not top and a.keys() != b.keys()) or (top and len(shared) / len(a) < args.min_topk_overlap):
                failures.append(f"{name}: token/top-k membership differs")
            for token in shared:
                error = abs(a[token] - b[token])
                worst = max(worst, error)
                if error > args.atol + args.rtol * abs(a[token]):
                    failures.append(f"{name}: logprob outside tolerance")
        return {"rows": count, "max_abs_error": worst, "min_topk_overlap": overlap}

    for index, (left, right) in enumerate(zip(baseline["cases"], candidate["cases"])):
        length = config["input_lens"][index]
        require(len(left["input_ids"]) == length, "Input length mismatch")
        for key in ("input_ids", "continuation"):
            require(left[key] == right[key], f"{key} differs; capture with --reference")
        require(len(left["continuation"]) == config["output_len"], "Missing continuation")
        report = {"input_len": length}
        for stage in ("cold", "prefix_hit"):
            a, b = left[stage], right[stage]
            for sample in (a, b):
                score_rows(sample["logprobs"], config["output_len"], expected_ids=sample["ids"])
                score_rows(sample["topk"], config["output_len"], config["top_k"])
                require(len(sample["ids"]) == config["output_len"], "Decode truncated")
                require(sample["cached_tokens"] > 0 if stage == "prefix_hit" else sample["cached_tokens"] == 0,
                        f"{stage}: cache condition unverified")
            common = 0
            while common < config["output_len"] and a["ids"][common] == b["ids"][common]:
                common += 1
            if max(0, common - 1) < args.min_common_decode_steps:
                failures.append(f"L={length}/{stage}: insufficient common-history decode steps")
            name = f"L={length}/{stage}"
            report[stage] = {"common_tokens": common, "decode_steps": max(0, common - 1),
                             "diverged": common < config["output_len"],
                             "scores": check_rows(a["logprobs"][:common], b["logprobs"][:common], name),
                             "topk": check_rows(a["topk"][:common], b["topk"][:common], name, True)}
        a, b = left["teacher_forced"], right["teacher_forced"]
        for sample in (a, b):
            require(sample["cached_tokens"] > 0, "Teacher-forced prefix hit unverified")
            score_rows(sample["input_logprobs"], config["output_len"], expected_ids=left["continuation"])
            score_rows(sample["input_topk"], config["output_len"], config["top_k"])
        report["teacher_forced_extend"] = {
            "scores": check_rows(a["input_logprobs"], b["input_logprobs"], f"L={length}/fixed"),
            "topk": check_rows(a["input_topk"], b["input_topk"], f"L={length}/fixed-topk", True)}
        reports.append(report)
    print(json.dumps({"numerical_passed": not failures,
                      "acceptance_status": "numerical_failed" if failures else "route_unverified",
                      "execution": config["execution"],
                      **route_evidence(config["execution"]),
                      "exit_code_scope": "Numerical checks only; route acceptance requires profiler evidence.",
                      "atol": args.atol, "rtol": args.rtol,
                      "cases": reports, "failures": sorted(set(failures))}, indent=2))
    raise SystemExit(1 if failures else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    for name in ("base-url", "tokenizer-path", "checkpoint-id", "output"):
        cap.add_argument("--" + name, required=True)
    cap.add_argument("--label", choices=("baseline", "candidate", "full", "all"), required=True,
                     help="Operator-supplied label: baseline uses original Triton code or a kernel "
                          "wheel without dense operators; candidate uses automatic dense selection. "
                          "Legacy full/all labels are accepted. Labels do not prove kernel dispatch.")
    cap.add_argument("--execution", choices=("eager", "decode-graph"), default="eager",
                     help="Expected server execution: eager disables both graph phases; decode-graph "
                          "requires full decode graph and disabled prefill graph. Use the same value "
                          "for baseline and candidate; this checks configuration, not actual replay.")
    cap.add_argument("--reference")
    cap.add_argument("--input-lens", type=int, nargs="+", default=[127, 128, 129, 2049, 16384])
    for name, default in (("output-len", 16), ("top-k", 5), ("tp-size", 4), ("page-size", 64)):
        cap.add_argument("--" + name, type=int, default=default)
    cap.add_argument("--dtype", default="bfloat16")
    cap.add_argument("--kv-cache-dtype", default="auto")
    cap.add_argument("--timeout", type=float, default=1800)
    comp = sub.add_parser("compare")
    for name in ("baseline", "candidate"):
        comp.add_argument("--" + name, required=True)
    for name in ("atol", "rtol"):
        comp.add_argument("--" + name, type=float, required=True)
    comp.add_argument("--min-topk-overlap", type=float, default=1.0)
    comp.add_argument("--min-common-decode-steps", type=int, default=1)
    args = parser.parse_args()
    (capture if args.command == "capture" else compare)(args)


if __name__ == "__main__":
    main()
