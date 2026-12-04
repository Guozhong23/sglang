from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional
from weakref import WeakKeyDictionary

from sglang.srt.mem_cache.radix_cache import RadixKey

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


@dataclass
class _Segment:
    # Followers retain only this status, never the producer's prompt or KV.
    pass_id: int
    room: Optional[int]
    release_pass: Optional[int] = None
    release_reason: Optional[str] = None


@dataclass
class _Wait:
    segment: _Segment
    hit_before: int
    stats: Optional[dict] = None
    release_observed: bool = False


class PrefillPrefixWait:
    """Defer first admission for one already scheduled, locally publishable segment."""

    _MAX_PRODUCERS = 8
    _MAX_COMPARISONS = 32

    def __init__(
        self,
        min_pages: int,
        page_size: int,
        is_bigram: bool,
        *,
        collect_wait_stats: bool = False,
    ):
        self._min_gain = min_pages * page_size
        self._page_size = page_size
        self._is_bigram = is_bigram
        self._collect_wait_stats = collect_wait_stats
        self.pass_id = 0
        self.pass_stats = None
        self._comparisons = 0
        self._producers: dict[tuple[Req, int], tuple[RadixKey, _Segment]] = {}
        # Keep the spent wait budget until this attempt is admitted or forgotten,
        # without keeping cancelled requests alive.
        self._followers: WeakKeyDictionary[Req, _Wait] = WeakKeyDictionary()

    def begin_pass(self, *, sample_stats: bool = False) -> None:
        self.pass_id += 1
        self._comparisons = 0
        self.pass_stats = (
            dict(
                comparisons=0,
                waits_started=0,
                waits_expired=0,
                admitted_without_gain=0,
                comparison_budget_exhausted=0,
                remaining_chunk_tokens=None,
            )
            if sample_stats
            else None
        )
        while self._producers:
            oldest = next(iter(self._producers))
            if oldest[1] + 2 > self.pass_id:
                break
            self._retire(oldest, "expired")

    @staticmethod
    def _eligible(req: Req) -> bool:
        return (
            not req.pending_bootstrap
            and req.prefill_attempt_count == 0
            and not req.retracted_stain
            and not req.skip_radix_cache_insert
            and req.session is None
            and req.session_id is None
            and req.multimodal_inputs is None
            and req.input_embeds is None
            and req.positional_embed_overrides is None
            and req.token_type_ids is None
            and req.multi_item_delimiter_indices is None
            and req.finished_reason is None
            and req.to_finish is None
            and not req.output_ids
            and not req.is_dllm()
        )

    def _retire(self, identity: tuple[Req, int], reason: str) -> None:
        _, segment = self._producers.pop(identity)
        segment.release_pass = self.pass_id
        segment.release_reason = reason

    def admit(self, req: Req) -> None:
        """Snapshot the extent after the adder actually committed this request."""
        waiting = self._followers.pop(req, None)
        if waiting is not None:
            self._record_release(req, waiting, admitted=True)

        if not self._min_gain or not self._eligible(req):
            return
        raw_end = min(req.extend_range.end, len(req.origin_input_ids))
        if (
            raw_end <= req.extend_range.start
            or raw_end < self._min_gain + self._is_bigram
        ):
            return
        identity = (req, self.pass_id)
        if identity in self._producers:
            return
        if len(self._producers) == self._MAX_PRODUCERS:
            self._retire(next(iter(self._producers)), "evicted")
        key = RadixKey(
            req.full_untruncated_fill_ids, req.extra_key, self._is_bigram, raw_end
        )
        self._producers[identity] = (key, _Segment(self.pass_id, req.bootstrap_room))

    def checkpoint(self, req: Req, pass_id: int) -> None:
        identity = (req, pass_id)
        if identity in self._producers:
            self._retire(identity, "checkpoint")

    def is_waiting(self, req: Req) -> bool:
        """A read-only query for SPF's short-request budget reservation."""
        waiting = self._followers.get(req)
        return waiting is not None and waiting.segment.release_pass is None

    def should_defer(self, req: Req, raw_limit: Optional[int]) -> bool:
        waiting = self._followers.get(req)
        if waiting is not None:
            if waiting.segment.release_pass is None:
                return True
            self._record_release(req, waiting)
            return False
        if (
            not self._producers
            or self._comparisons >= self._MAX_COMPARISONS
            or req.extend_batch_idx
            or not self._eligible(req)
        ):
            return False

        hit = len(req.prefix_indices)
        key = RadixKey(
            req.full_untruncated_fill_ids, req.extra_key, self._is_bigram, raw_limit
        )
        # The first qualifying segment wins ties in admission order.
        best_end = hit + self._min_gain - 1
        best = None
        for (producer, _), (other, segment) in self._producers.items():
            if producer is req or key.extra_key != other.extra_key:
                continue
            upper = min(len(other), len(key))
            upper -= upper % self._page_size
            if upper <= best_end:
                continue
            self._comparisons += 1
            shared = key.match(
                other, self._page_size, max_raw_tokens=upper + self._is_bigram
            )
            if shared > best_end:
                best, best_end = segment, shared
                best_producer = producer
            if self._comparisons == self._MAX_COMPARISONS:
                break

        if self.pass_stats is not None:
            self.pass_stats["comparisons"] = self._comparisons
            self.pass_stats["comparison_budget_exhausted"] = int(
                self._comparisons == self._MAX_COMPARISONS
            )
        if best is None:
            return False
        stats = req.prefix_cache_stats
        if stats is None and self._collect_wait_stats:
            # Unified servers collect only actual waits, without radix pool counters.
            stats = req.unified_prefix_wait_stats = {}
        self._followers[req] = _Wait(best, hit, stats)
        if self.pass_stats is not None:
            self.pass_stats["waits_started"] += 1
        if stats is not None:
            stats["prefix_wait"] = dict(
                producer_room=best.room,
                segment_pass=best.pass_id,
                start_pass=self.pass_id,
                release_pass=None,
                release_reason=None,
                hit_before_tokens=hit,
                predicted_hit_tokens=best_end,
                admitted_hit_tokens=None,
            )
            if self._collect_wait_stats:
                stats["prefix_wait"]["producer_rid"] = best_producer.rid
        return True

    def _record_release(
        self, req: Req, waiting: _Wait, *, admitted: bool = False
    ) -> None:
        if waiting.release_observed and not admitted:
            return
        segment = waiting.segment
        if self.pass_stats is not None:
            if not waiting.release_observed and segment.release_reason == "expired":
                self.pass_stats["waits_expired"] += 1
            if (
                admitted
                and segment.release_reason == "checkpoint"
                and len(req.prefix_indices) <= waiting.hit_before
            ):
                self.pass_stats["admitted_without_gain"] += 1
        waiting.release_observed = True
        if waiting.stats is None:
            return
        # The diagnostic writer takes shallow snapshots. Replace this nested
        # dictionary so an enqueued snapshot never observes later mutations.
        waiting.stats["prefix_wait"] = dict(
            waiting.stats["prefix_wait"],
            release_pass=(
                segment.release_pass
                if segment.release_pass is not None
                else self.pass_id
            ),
            release_reason=segment.release_reason
            or ("admitted" if admitted else "cancelled"),
            admitted_hit_tokens=len(req.prefix_indices) if admitted else None,
        )

    def forget(self, req: Req) -> None:
        """Cancel an aborted or requeued request on either side of a wait."""
        for identity in tuple(self._producers):
            if identity[0] is req:
                self._retire(identity, "cancelled")
        waiting = self._followers.pop(req, None)
        if waiting is not None:
            self._record_release(req, waiting)

    def reset(self) -> None:
        for identity in tuple(self._producers):
            self._retire(identity, "reset")
        for req, waiting in self._followers.items():
            self._record_release(req, waiting)
        self._followers.clear()
        # Preserve monotonic segment identities across late overlap callbacks.
        self.begin_pass()
