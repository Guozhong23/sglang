"""CPU-only validation of the manual Full Decode mask A/B client."""

import copy
import importlib.util
import io
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest


_PATH = (
    Path(__file__).resolve().parents[5]
    / "test/manual/ascend/check_welm_full_decode_mask_mode.py"
)
_SPEC = importlib.util.spec_from_file_location("welm_mask_service_check", _PATH)
CHECK = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(CHECK)


def _capture(dp_size=2, bs=(1, 4), input_lens=(127, 128, 129), output_len=3):
    config = dict(
        dp_size=dp_size, bs=list(bs), input_lens=list(input_lens),
        output_len=output_len, seed=17,
    )
    records = []
    for spec in CHECK.case_specs(config):
        ids = [10 + spec["slot"]] * spec["input_len"]
        response = dict(
            output_ids=[21, 22, 23][:output_len],
            meta_info=dict(
                dp_rank=spec["expected_dp_rank"],
                prompt_tokens=len(ids), completion_tokens=output_len,
                finish_reason={"type": "length", "length": output_len},
                output_token_logprobs=[
                    [-0.1, 21, None], [-0.2, 22, None], [-0.3, 23, None]
                ][:output_len],
            ),
        )
        records.append(CHECK.parse_response(response, spec, ids, output_len))
    return dict(schema_version=1, status="complete", config=config, requests=records)


def test_case_specs_exact_request_count_order_and_dp_assignment():
    data = _capture()
    records = CHECK.validate_capture(data)
    assert len(records) == 2 * (1 + 4) * 3
    assert records[0]["request_id"] == "bs1/len127/rank0/slot0"
    assert records[-1]["request_id"] == "bs4/len129/rank1/slot3"
    assert all(r["actual_dp_rank"] == r["expected_dp_rank"] for r in records)


def test_input_generation_is_exact_reproducible_and_filters_special_ids():
    def encode(text, add_special_tokens):
        assert not add_special_tokens
        return [0] + list(text.encode()) + [999]

    tokenizer = SimpleNamespace(all_special_ids=[0, 999], encode=encode)
    for length in (127, 128, 129, 16500, 26000):
        spec = dict(request_id="bs4/len129/rank2/slot3", input_len=length)
        first = CHECK.make_input_ids(tokenizer, spec, 5)
        second = CHECK.make_input_ids(tokenizer, spec, 5)
        assert first == second and len(first) == length
        assert not (set(first) & {0, 999})
        assert CHECK.fingerprint(first) == CHECK.fingerprint(second)


def test_payload_requests_greedy_fixed_length_and_routed_rank():
    payload = CHECK.request_payload([10, 11], 7, 20)
    assert payload["routed_dp_rank"] == 7
    assert payload["input_ids"] == [10, 11]
    assert payload["sampling_params"] == dict(
        temperature=0, ignore_eos=True, max_new_tokens=20
    )
    assert payload["return_logprob"] and not payload["stream"]
    assert payload["logprob_start_len"] == -1


@pytest.mark.parametrize(
    "change,match",
    [
        (lambda d: d.update(status="failed"), "incomplete"),
        (lambda d: d["requests"].pop(), "request records"),
        (lambda d: d["requests"].reverse(), "order/assignment"),
        (lambda d: d["requests"][0].update(input_fingerprint="wrong"), "fingerprint"),
        (lambda d: d["requests"][0].update(actual_dp_rank=None), "Actual DP rank"),
        (lambda d: d["requests"][0].update(actual_dp_rank=1), "Actual DP rank"),
        (lambda d: d["requests"][0]["output_ids"].pop(), "lengths differ"),
        (lambda d: d["requests"][0].update(completion_tokens=1), "completion_tokens"),
        (lambda d: d["requests"][0].update(prompt_tokens=1), "prompt_tokens"),
        (
            lambda d: d["requests"][0].update(finish_reason={"type": "abort"}),
            "completion",
        ),
        (
            lambda d: d["requests"][0]["output_logprobs"].__setitem__(0, float("nan")),
            "logprob",
        ),
    ],
)
def test_compare_validates_all_records_before_reporting_metrics(change, match):
    baseline = _capture()
    candidate = copy.deepcopy(baseline)
    change(candidate)
    with pytest.raises(ValueError, match=match):
        CHECK.compare_captures(baseline, candidate)


def test_compare_rejects_changed_input_even_with_valid_updated_fingerprint():
    baseline = _capture()
    candidate = copy.deepcopy(baseline)
    record = candidate["requests"][-1]
    record["input_ids"][0] += 1
    record["input_fingerprint"] = CHECK.fingerprint(record["input_ids"])
    with pytest.raises(ValueError, match="Different input"):
        CHECK.compare_captures(baseline, candidate)


def test_compare_never_compares_logprob_after_sequence_diverges():
    baseline = _capture(dp_size=1, bs=(1,), input_lens=(127,))
    candidate = copy.deepcopy(baseline)
    candidate["requests"][0]["output_ids"][1] = 99
    candidate["requests"][0]["output_logprobs"] = [-0.1002, -100.0, -1000.0]
    result = CHECK.compare_captures(baseline, candidate)
    assert not result["passed"]
    assert result["token_agreement"] == pytest.approx(2 / 3)
    assert result["first_difference"]["token_index"] == 1
    assert result["common_prefix_tokens"] == 1
    assert result["prefix_logprob_max_abs"] == pytest.approx(0.0002)
    assert result["prefix_logprob_mean_abs"] == pytest.approx(0.0002)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_compare_equal_tokens_still_fails_out_of_tolerance_logprobs():
    baseline = _capture(dp_size=1, bs=(1,), input_lens=(127,))
    candidate = copy.deepcopy(baseline)
    assert CHECK.compare_captures(baseline, candidate)["passed"]
    candidate["requests"][0]["output_logprobs"][2] -= 0.02
    result = CHECK.compare_captures(baseline, candidate)
    assert result["token_agreement"] == 1
    assert result["first_difference"] is None
    assert result["common_prefix_tokens"] == 3
    assert not result["passed"]


def test_compare_no_common_prefix_reports_no_logprob_statistic():
    baseline = _capture(dp_size=1, bs=(1,), input_lens=(127,))
    candidate = copy.deepcopy(baseline)
    candidate["requests"][0]["output_ids"][0] = 9
    result = CHECK.compare_captures(baseline, candidate)
    assert not result["passed"]
    assert result["common_prefix_tokens"] == 0
    assert result["prefix_logprob_max_abs"] is None
    assert result["prefix_logprob_mean_abs"] is None


def test_http_success_without_ids_rank_or_matching_logprobs_is_not_success():
    spec = next(CHECK.case_specs(_capture()["config"]))
    with pytest.raises(ValueError, match="meta_info"):
        CHECK.parse_response({"text": "HTTP 200"}, spec, [1] * 127, 3)
    response = dict(
        output_ids=[21, 22, 23],
        meta_info=dict(
            dp_rank=0, prompt_tokens=127, completion_tokens=3,
            finish_reason={"type": "length"},
            output_token_logprobs=[[-0.1, 99], [-0.2, 22], [-0.3, 23]],
        ),
    )
    with pytest.raises(ValueError, match="misaligned"):
        CHECK.parse_response(response, spec, [1] * 127, 3)


def test_capture_submits_full_dp_wave_concurrently_and_repeats_same_inputs(
    tmp_path, monkeypatch
):
    tokenizer = SimpleNamespace(
        all_special_ids=[],
        encode=lambda text, add_special_tokens: list(text.encode()),
    )
    monkeypatch.setitem(
        sys.modules, "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)
        ),
    )
    wave = threading.Barrier(4, timeout=5)
    sent = []

    def send(request, timeout):
        payload = json.loads(request.data)
        sent.append(payload)
        # A sequential client would time out; no network is used by this test.
        wave.wait()
        return io.StringIO(json.dumps(dict(
            output_ids=[21, 22, 23],
            meta_info=dict(
                dp_rank=payload["routed_dp_rank"],
                prompt_tokens=len(payload["input_ids"]), completion_tokens=3,
                finish_reason={"type": "length"},
                output_token_logprobs=[[-0.1, 21], [-0.2, 22], [-0.3, 23]],
            ),
        )))

    monkeypatch.setattr(CHECK.urllib.request, "urlopen", send)
    args = SimpleNamespace(
        dp_size=2, bs=[2], input_lens=[128], output_len=3, seed=17,
        base_url="http://unused.invalid", tokenizer_path=tmp_path,
        trust_remote_code=False, timeout=5, output=tmp_path / "baseline.json",
    )
    CHECK.capture(args)
    baseline = json.loads(args.output.read_text())
    args.output = tmp_path / "candidate.json"
    CHECK.capture(args)
    candidate = json.loads(args.output.read_text())
    assert CHECK.compare_captures(baseline, candidate)["passed"]
    assert sorted(map(CHECK.fingerprint, sent[:4])) == sorted(
        map(CHECK.fingerprint, sent[4:])
    )
    assert len(sent) == 8
