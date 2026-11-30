"""Capture/compare deterministic /generate results for Full Decode mask mode A/B.

Run capture once against the baseline service and once against the candidate
with identical tokenizer, seed and case arguments, then compare the JSON files.
This client does not start services or change server settings. Concurrent client
requests do not guarantee a particular scheduler/graph batch size; verify that
separately on the server. No NPU dependency is required by this client.
"""

import argparse
import hashlib
import json
import math
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path


SCHEMA_VERSION = 1
PROMPT = (
    "Read the following notes and continue their explanation in clear sentences. "
    "A measuring instrument records temperature, pressure and time. "
    "Repeated observations help distinguish a stable pattern from noise. "
)


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def _positive_integer(value):
    return type(value) is int and value > 0


def validate_config(config):
    for name in ("dp_size", "output_len"):
        if not _positive_integer(config.get(name)):
            raise ValueError(f"Invalid {name}")
    if type(config.get("seed")) is not int:
        raise ValueError("Invalid seed")
    for name in ("bs", "input_lens"):
        values = config.get(name)
        if (
            not isinstance(values, list)
            or not values
            or not all(_positive_integer(v) for v in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"{name} must contain distinct positive integers")


def case_specs(config):
    validate_config(config)
    for bs in config["bs"]:
        for input_len in config["input_lens"]:
            for rank in range(config["dp_size"]):
                for slot in range(bs):
                    yield dict(
                        request_id=f"bs{bs}/len{input_len}/rank{rank}/slot{slot}",
                        bs=bs,
                        input_len=input_len,
                        expected_dp_rank=rank,
                        slot=slot,
                    )


def make_input_ids(tokenizer, spec, seed):
    text = f"Trial {seed}; case {spec['request_id']}. " + PROMPT
    special = set(tokenizer.all_special_ids)
    # Tokenize on the client, then repeat/truncate IDs, never a text-length guess.
    block = [
        int(token)
        for token in tokenizer.encode(text, add_special_tokens=False)
        if token not in special
    ]
    if not block or min(block) < 0:
        raise ValueError("Tokenizer produced no usable non-special prompt tokens")
    length = spec["input_len"]
    return (block * ((length + len(block) - 1) // len(block)))[:length]


def request_payload(input_ids, rank, output_len):
    return dict(
        input_ids=input_ids,
        routed_dp_rank=rank,
        sampling_params=dict(temperature=0, ignore_eos=True, max_new_tokens=output_len),
        return_logprob=True,
        logprob_start_len=-1,
        return_text_in_logprobs=False,
        stream=False,
    )


def parse_response(response, spec, input_ids, output_len):
    if not isinstance(response, dict) or response.get("error"):
        raise ValueError(f"Invalid /generate response: {response!r}")
    meta = response.get("meta_info")
    if not isinstance(meta, dict):
        raise ValueError("Missing meta_info")
    rank = meta.get("dp_rank")
    if type(rank) is not int or rank != spec["expected_dp_rank"]:
        raise ValueError(
            f"Actual DP rank {rank!r} != requested {spec['expected_dp_rank']}; "
            "the response must expose meta_info.dp_rank"
        )
    output_ids = response.get("output_ids")
    if (
        not isinstance(output_ids, list)
        or len(output_ids) != output_len
        or not all(type(token) is int and token >= 0 for token in output_ids)
    ):
        raise ValueError(f"Expected {output_len} output_ids, got {output_ids!r}")
    if meta.get("prompt_tokens") != len(input_ids):
        raise ValueError("Server prompt_tokens does not match exact input length")
    if meta.get("completion_tokens") != output_len:
        raise ValueError("Server completion_tokens does not match output length")
    finish = meta.get("finish_reason")
    if not isinstance(finish, dict) or finish.get("type") != "length":
        raise ValueError(f"Expected max_new_tokens completion, got {finish!r}")
    rows = meta.get("output_token_logprobs")
    if not isinstance(rows, list) or len(rows) != output_len:
        raise ValueError("Missing or incomplete per-token output logprobs")
    logprobs = []
    for index, (row, token) in enumerate(zip(rows, output_ids)):
        if (
            not isinstance(row, (list, tuple))
            or len(row) < 2
            or type(row[1]) is not int
            or row[1] != token
            or type(row[0]) not in (float, int)
            or not math.isfinite(row[0])
        ):
            raise ValueError(f"Invalid/misaligned output logprob at token {index}")
        logprobs.append(float(row[0]))
    return dict(
        **spec,
        input_ids=input_ids,
        input_fingerprint=fingerprint(input_ids),
        actual_dp_rank=rank,
        output_ids=output_ids,
        output_logprobs=logprobs,
        prompt_tokens=meta["prompt_tokens"],
        completion_tokens=meta["completion_tokens"],
        finish_reason=finish,
    )


def validate_capture(data):
    if data.get("schema_version") != SCHEMA_VERSION or data.get("status") != "complete":
        raise ValueError("Unsupported or incomplete capture")
    config = data["config"]
    specs = list(case_specs(config))
    records = data.get("requests")
    if not isinstance(records, list) or len(records) != len(specs):
        raise ValueError(f"Expected {len(specs)} request records")
    for spec, record in zip(specs, records):
        if any(record.get(key) != value for key, value in spec.items()):
            raise ValueError(
                f"Request order/assignment mismatch at {spec['request_id']}"
            )
        ids = record.get("input_ids")
        if (
            not isinstance(ids, list)
            or len(ids) != spec["input_len"]
            or not all(type(token) is int and token >= 0 for token in ids)
            or record.get("input_fingerprint") != fingerprint(ids)
        ):
            raise ValueError(f"Invalid input/fingerprint at {spec['request_id']}")
        output_ids, logprobs = record.get("output_ids"), record.get("output_logprobs")
        if not isinstance(output_ids, list) or not isinstance(logprobs, list):
            raise ValueError(
                f"Missing generated tokens/logprobs at {spec['request_id']}"
            )
        if len(output_ids) != len(logprobs):
            raise ValueError(f"Token/logprob lengths differ at {spec['request_id']}")
        # Recheck the same strict response contract for files read by compare.
        parse_response(
            dict(
                output_ids=output_ids,
                meta_info=dict(
                    dp_rank=record.get("actual_dp_rank"),
                    prompt_tokens=record.get("prompt_tokens"),
                    completion_tokens=record.get("completion_tokens"),
                    finish_reason=record.get("finish_reason"),
                    output_token_logprobs=list(zip(logprobs, output_ids)),
                ),
            ),
            spec,
            ids,
            config["output_len"],
        )
    return records


def compare_captures(baseline, candidate, logprob_atol=1e-3):
    if not math.isfinite(logprob_atol) or logprob_atol < 0:
        raise ValueError("logprob_atol must be finite and nonnegative")
    left, right = validate_capture(baseline), validate_capture(candidate)
    if baseline["config"] != candidate["config"]:
        raise ValueError("Baseline/candidate case configurations differ")
    # Validate ALL request inputs/ranks/counts/lengths before any accuracy metric.
    for old, new in zip(left, right):
        if old["input_fingerprint"] != new["input_fingerprint"]:
            raise ValueError(f"Different input at {old['request_id']}")
    matches = total = prefix_count = 0
    error_sum = error_max = 0.0
    details = []
    first_difference = None
    for old, new in zip(left, right):
        old_ids, new_ids = old["output_ids"], new["output_ids"]
        equal = [a == b for a, b in zip(old_ids, new_ids)]
        prefix = next((i for i, same in enumerate(equal) if not same), len(equal))
        difference = None
        if prefix < len(equal):
            difference = dict(
                token_index=prefix,
                baseline_token=old_ids[prefix],
                candidate_token=new_ids[prefix],
            )
            if first_difference is None:
                first_difference = dict(request_id=old["request_id"], **difference)
        errors = [
            abs(a - b)
            for a, b in zip(
                old["output_logprobs"][:prefix], new["output_logprobs"][:prefix]
            )
        ]
        matches += sum(equal)
        total += len(equal)
        prefix_count += prefix
        error_sum += sum(errors)
        error_max = max(error_max, max(errors, default=0.0))
        details.append(
            dict(
                request_id=old["request_id"],
                matching_tokens=sum(equal),
                first_difference=difference,
                common_prefix_tokens=prefix,
                prefix_logprob_max_abs=max(errors) if errors else None,
            )
        )
    return dict(
        passed=matches == total and error_max <= logprob_atol,
        request_count=len(left),
        matching_tokens=matches,
        total_tokens=total,
        token_agreement=matches / total,
        first_difference=first_difference,
        common_prefix_tokens=prefix_count,
        prefix_logprob_max_abs=error_max if prefix_count else None,
        prefix_logprob_mean_abs=error_sum / prefix_count if prefix_count else None,
        logprob_atol=logprob_atol,
        requests=details,
    )


def _write_capture(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def capture(args):
    from transformers import AutoTokenizer

    if args.output.exists():
        raise ValueError(f"Refusing to overwrite {args.output}")
    config = dict(
        dp_size=args.dp_size,
        bs=args.bs,
        input_lens=args.input_lens,
        output_len=args.output_len,
        seed=args.seed,
    )
    specs = list(case_specs(config))
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer_path),
        local_files_only=True,
        trust_remote_code=args.trust_remote_code,
    )
    data = dict(
        schema_version=SCHEMA_VERSION,
        status="running",
        config=config,
        base_url=args.base_url,
        tokenizer_path=str(args.tokenizer_path.resolve()),
        captured_at=datetime.now(timezone.utc).isoformat(),
        requests=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_capture(args.output, data)
    try:
        for bs in args.bs:
            for input_len in args.input_lens:
                wave = [
                    s for s in specs if s["bs"] == bs and s["input_len"] == input_len
                ]
                inputs = [make_input_ids(tokenizer, spec, args.seed) for spec in wave]
                # Release all requests in this wave together after tokenization.
                ready = threading.Barrier(len(wave) + 1, timeout=args.timeout)

                def submit(spec, ids):
                    payload = request_payload(
                        ids, spec["expected_dp_rank"], args.output_len
                    )
                    request = urllib.request.Request(
                        args.base_url.rstrip("/") + "/generate",
                        data=json.dumps(payload).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    ready.wait()
                    with urllib.request.urlopen(
                        request, timeout=args.timeout
                    ) as result:
                        response = json.load(result)
                    return parse_response(response, spec, ids, args.output_len)

                with ThreadPoolExecutor(max_workers=len(wave)) as executor:
                    futures = [
                        executor.submit(submit, s, ids) for s, ids in zip(wave, inputs)
                    ]
                    ready.wait()
                    # Preserve manifest order regardless of HTTP completion order.
                    records = [future.result() for future in futures]
                data["requests"].extend(records)
                _write_capture(args.output, data)
                print(
                    f"Captured BS per DP={bs}, input_len={input_len}: "
                    f"{len(records)} requests",
                    flush=True,
                )
        data["status"] = "complete"
        validate_capture(data)
    except Exception as error:
        data["status"] = "failed"
        data["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        _write_capture(args.output, data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    grab = commands.add_parser("capture")
    grab.add_argument("--base-url", required=True)
    grab.add_argument("--tokenizer-path", type=Path, required=True)
    grab.add_argument("--dp-size", type=int, default=16)
    grab.add_argument(
        "--bs", type=int, nargs="+", default=[1, 4],
        help="Concurrent requests per DP rank",
    )
    grab.add_argument(
        "--input-lens", type=int, nargs="+", default=[127, 128, 129, 16500, 26000]
    )
    grab.add_argument("--output-len", type=int, default=20)
    grab.add_argument("--seed", type=int, default=20261130)
    grab.add_argument("--timeout", type=float, default=600)
    grab.add_argument("--trust-remote-code", action="store_true")
    grab.add_argument("--output", type=Path, required=True)
    check = commands.add_parser("compare")
    check.add_argument("--baseline", type=Path, required=True)
    check.add_argument("--candidate", type=Path, required=True)
    check.add_argument("--logprob-atol", type=float, default=1e-3)
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            if not math.isfinite(args.timeout) or args.timeout <= 0:
                raise ValueError("timeout must be finite and positive")
            capture(args)
            return 0
        result = compare_captures(
            json.loads(args.baseline.read_text()),
            json.loads(args.candidate.read_text()),
            args.logprob_atol,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["passed"] else 1
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f"{type(error).__name__}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
