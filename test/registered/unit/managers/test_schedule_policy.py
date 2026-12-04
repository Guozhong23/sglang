import unittest
from array import array
from unittest.mock import Mock, call, patch

from sglang.srt.managers.prefill_prefix_wait import PrefillPrefixWait
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import CacheAwarePolicy, SchedulePolicy
from sglang.srt.managers.scheduler_components import batch_result_processor
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_req(rid, origin_input_text, origin_input_ids, sampling_params=None, **kwargs):
    if sampling_params is None:
        sampling_params = SamplingParams()
    return Req(
        rid,
        origin_input_text,
        array("q", origin_input_ids),
        sampling_params,
        **kwargs,
    )


class TestPrefillPrefixWait(CustomTestCase):
    def make_req(self, rid, tokens, hit=0, end=None, namespace=None):
        req = _make_req(rid, "", tokens, extra_key=namespace)
        req._refresh_fill_ids()
        req.prefix_indices = req.prefix_indices.new_empty((hit,))
        req.set_extend_range(hit, len(tokens) if end is None else end)
        return req

    def test_only_new_pages_within_committed_chunk_count(self):
        tracker = PrefillPrefixWait(min_pages=2, page_size=128, is_bigram=False)
        tracker.begin_pass()
        leader = self.make_req("leader", range(1000), hit=256, end=640)
        follower = self.make_req("follower", [*range(800), 9999], hit=384)
        follower.prefix_cache_stats = {}
        tracker.admit(leader)

        # A legal limit of 639 leaves only one reusable page beyond the hit.
        self.assertFalse(tracker.should_defer(follower, raw_limit=639))
        self.assertTrue(tracker.should_defer(follower, raw_limit=800))
        self.assertEqual(
            follower.prefix_cache_stats["prefix_wait"]["predicted_hit_tokens"], 640
        )
        tracker.checkpoint(leader, tracker.pass_id)
        self.assertFalse(tracker.should_defer(follower, raw_limit=800))

    def test_bigram_boundary_and_namespace(self):
        tracker = PrefillPrefixWait(min_pages=1, page_size=4, is_bigram=True)
        tracker.begin_pass()
        tracker.admit(self.make_req("leader", range(12), namespace="a"))
        follower = self.make_req("follower", range(12), hit=4, namespace="a")
        other = self.make_req("other", range(12), hit=4, namespace="b")
        self.assertFalse(tracker.should_defer(other, raw_limit=9))
        self.assertFalse(tracker.should_defer(follower, raw_limit=8))
        self.assertTrue(tracker.should_defer(follower, raw_limit=9))

    def test_expiry_cannot_restart_wait_on_a_new_segment(self):
        tracker = PrefillPrefixWait(min_pages=1, page_size=4, is_bigram=False)
        tracker.begin_pass()
        leader = self.make_req("leader", range(16), end=8)
        follower = self.make_req("follower", range(16))
        tracker.admit(leader)
        self.assertTrue(tracker.should_defer(follower, raw_limit=15))
        tracker.begin_pass()
        self.assertTrue(tracker.should_defer(follower, raw_limit=15))
        tracker.begin_pass()
        leader.set_extend_range(8, 16)
        tracker.admit(leader)
        self.assertFalse(tracker.should_defer(follower, raw_limit=15))
        fresh = self.make_req("fresh", range(16))
        self.assertTrue(tracker.should_defer(fresh, raw_limit=15))
        tracker.forget(leader)
        self.assertFalse(tracker.should_defer(fresh, raw_limit=15))

    def test_late_overlap_result_only_releases_its_own_chunk(self):
        tracker = PrefillPrefixWait(min_pages=1, page_size=4, is_bigram=False)
        tracker.begin_pass()
        leader = self.make_req("leader", range(17), end=8)
        tracker.admit(leader)
        previous_batch = ScheduleBatch(
            reqs=[leader], prefill_prefix_wait_pass=tracker.pass_id
        ).copy()

        tracker.begin_pass()
        leader.set_extend_range(8, 16)
        tracker.admit(leader)
        followers = [self.make_req(name, range(17), hit=8) for name in ("b", "c")]
        for req in followers:
            self.assertTrue(tracker.should_defer(req, raw_limit=16))
        tracker.checkpoint(leader, previous_batch.prefill_prefix_wait_pass)
        for req in followers:
            self.assertTrue(tracker.is_waiting(req))
        tracker.checkpoint(leader, tracker.pass_id)
        for req in followers:
            self.assertFalse(tracker.should_defer(req, raw_limit=16))

    def test_unified_mixed_batch_checkpoints_only_published_prefills(self):
        live, finished, middle, decode = (
            self.make_req(name, range(17))
            for name in ("live", "finished", "middle", "decode")
        )
        rows = [live, finished, middle, decode]
        for req in rows:
            req.vocab_size = 64
            req.sampling_params.normalize(None)
        finished.sampling_params.max_new_tokens = 1
        middle.inflight_middle_chunks = 1
        decode.sampling_params.max_new_tokens = 2
        decode.output_ids.append(1)
        batch = ScheduleBatch(
            reqs=rows, decoding_reqs=[decode], prefill_prefix_wait_pass=7
        ).copy()
        processor = Mock(is_generation=True)
        result = Mock(
            copy_done=None, routed_experts_output=None, indexer_topk_output=None
        )
        result.next_token_ids.tolist.return_value = [2] * len(rows)
        events = Mock()
        processor.on_prefill_cache_publish = events.checkpoint

        with (
            patch.object(
                batch_result_processor, "maybe_cache_unfinished_req", events.cache
            ),
            patch.object(batch_result_processor, "release_kv_cache", events.release),
            patch.object(batch_result_processor, "get_memory") as memory,
        ):
            memory.return_value.enable_hisparse = False
            SchedulerBatchResultProcessor.process_batch_result_prefill(
                processor, batch, result
            )
        self.assertEqual(
            events.mock_calls,
            [
                call.cache(live, processor.tree_cache),
                call.checkpoint(live, 7),
                call.release(finished, processor.tree_cache),
                call.checkpoint(finished, 7),
                call.release(decode, processor.tree_cache),
            ],
        )
        self.assertEqual(middle.inflight_middle_chunks, 0)


class TestSchedulePolicyHRRN(CustomTestCase):
    def test_calc_priority_hrrn(self):
        """HRRN sorts by response ratio (waited_tokens / uncached_tokens).

        With three fresh reqs (waited_tokens = 0 for all), the ratio is 0 / uncached for each,
        and stable sort keeps original order among equal keys -- effectively pure SUF via the
        rid tie-breaker is avoided, so we set a non-zero arrival snapshot on some reqs to exercise
        the aging half of the formula.
        """
        tree_cache = RadixCache.create_simulated()

        # r_short: small uncached, just arrived (waited=0)
        # r_long:  large uncached, just arrived (waited=0)
        # r_aged:  medium uncached, arrived long ago (waited>>0)
        r_short = _make_req("short", "a", [1])
        r_long = _make_req("long", "a" * 10, list(range(10)))
        r_aged = _make_req("aged", "a" * 3, [1, 2, 3])

        # Fresh reqs arrived with the counter still at 0.
        r_short.arrival_processed_tokens = 0
        r_long.arrival_processed_tokens = 0
        r_aged.arrival_processed_tokens = 0

        waiting_queue = [r_long, r_aged, r_short]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=1000 -> waited_tokens is 1000 for every req here.
        # Ratios: short = 1000/1 = 1000; aged = 1000/3 ~= 333; long = 1000/10 = 100.
        # Highest ratio first -> short, aged, long.
        policy.calc_priority(waiting_queue, processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "short")
        self.assertEqual(waiting_queue[1].rid, "aged")
        self.assertEqual(waiting_queue[2].rid, "long")

    def test_calc_priority_hrrn_aging_overtakes_short(self):
        """A long request that has waited enough should overtake a
        just-arrived short request."""
        tree_cache = RadixCache.create_simulated()

        r_long_old = _make_req("long_old", "a" * 100, list(range(100)))
        r_short_new = _make_req("short_new", "a", [1])

        # long_old arrived at counter=0 and has been waiting; short_new
        # just arrived (its snapshot equals the current counter).
        r_long_old.arrival_processed_tokens = 0
        r_short_new.arrival_processed_tokens = 100000

        waiting_queue = [r_short_new, r_long_old]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=100000 -> long_old.waited = 100000, ratio = 100000/100 = 1000.
        #                            short_new.waited = 0, ratio = 0.
        # long_old should now be first.
        policy.calc_priority(waiting_queue, processed_tokens=100000)

        self.assertEqual(waiting_queue[0].rid, "long_old")
        self.assertEqual(waiting_queue[1].rid, "short_new")

    def test_calc_priority_hrrn_cached_length_affects_order(self):
        """Cached prefix length shortens uncached, so reqs with the same input
        length can sort differently by HRRN. Also verifies rid tie-break for
        equal-ratio reqs.

        Uses _sort_by_hrrn directly to bypass the prefix-match pass inside
        calc_priority, which would overwrite num_matched_prefix_tokens.
        """
        r_more_cached = _make_req("a", "x" * 100, list(range(100)))
        r_less_cached = _make_req("b", "x" * 100, list(range(100)))
        r_tie = _make_req("c", "x" * 100, list(range(100)))

        # r_more_cached: 90 cached -> uncached = 10 -> ratio = 1000 / 10 = 100.
        # r_less_cached:  0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10.
        # r_tie:          0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10 (ties with r_less_cached; rid "b" < "c").
        r_more_cached.num_matched_prefix_tokens = 90
        r_less_cached.num_matched_prefix_tokens = 0
        r_tie.num_matched_prefix_tokens = 0
        r_more_cached.arrival_processed_tokens = 0
        r_less_cached.arrival_processed_tokens = 0
        r_tie.arrival_processed_tokens = 0

        waiting_queue = [r_tie, r_less_cached, r_more_cached]
        SchedulePolicy._sort_by_hrrn(waiting_queue, set(), processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "a")
        self.assertEqual(waiting_queue[1].rid, "b")
        self.assertEqual(waiting_queue[2].rid, "c")


class TestShortestPrefillFirst(CustomTestCase):
    def setUp(self):
        self.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def make_req(self, rid, uncached, *, cached=0, arrived=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_indices = list(range(cached))
        req.time_stats.wait_queue_entry_time = arrived
        return req

    def test_calc_priority_uses_uncached_work(self):
        cached = self.make_req("cached", 16, cached=4096)
        short = self.make_req("short", 32)
        long = self.make_req("long", 1024)
        queue = [long, short, cached]
        with patch.object(self.policy, "_compute_prefix_matches", return_value=set()):
            self.policy.calc_priority(queue)
        self.assertEqual([req.rid for req in queue], ["cached", "short", "long"])

    def test_equal_work_uses_arrival_time(self):
        older = self.make_req("z", 32, arrived=1)
        newer = self.make_req("a", 32, arrived=2)
        queue = [newer, older]
        self.policy._sort_by_shortest_prefill(queue, set())
        self.assertEqual(queue, [older, newer])

    def test_duplicate_prefix_is_deprioritized(self):
        duplicate = self.make_req("duplicate", 1)
        other = self.make_req("other", 1024)
        queue = [duplicate, other]
        with patch.object(
            self.policy, "_compute_prefix_matches", return_value={duplicate.rid}
        ):
            self.policy.calc_priority(queue)
        self.assertEqual(queue, [other, duplicate])

    def test_retracted_output_is_part_of_uncached_work(self):
        replay = self.make_req("replay", 16, cached=1024)
        replay.output_ids.extend([0] * 64)
        short = self.make_req("short", 32)
        queue = [replay, short]
        self.policy._sort_by_shortest_prefill(queue, set())
        self.assertEqual(queue, [short, replay])

    def test_chunk_limit_reserves_complete_short_prefills(self):
        continuation = self.make_req("continuation", 16384)
        waiting = [self.make_req("a", 512), self.make_req("b", 1024)]
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(continuation, waiting, 4096, 256),
            2560,
        )

    def test_reservation_rounds_to_pages_and_keeps_continuation_progress(self):
        continuation = self.make_req("continuation", 16384)
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, [self.make_req("short", 257)], 4096, 256
            ),
            3584,
        )
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, [self.make_req("short", 3840)], 4096, 256
            ),
            256,
        )

    def test_no_reservation_when_request_cannot_fit_or_is_not_shorter(self):
        continuation = self.make_req("continuation", 8192)
        for waiting, budget in [
            ([], 4096),
            ([self.make_req("same", 8192)], 4096),
            ([self.make_req("too-large", 4096)], 4096),
            ([self.make_req("short", 1)], 256),
        ]:
            with self.subTest(budget=budget, waiting=[req.rid for req in waiting]):
                self.assertIsNone(
                    self.policy.shortest_prefill_chunk_limit(
                        continuation, waiting, budget, 256
                    )
                )

    def test_other_policy_keeps_normal_chunk_limit(self):
        self.policy.policy = CacheAwarePolicy.HRRN
        self.assertIsNone(
            self.policy.shortest_prefill_chunk_limit(
                self.make_req("continuation", 8192),
                [self.make_req("short", 512)],
                4096,
                256,
            )
        )


if __name__ == "__main__":
    unittest.main()
