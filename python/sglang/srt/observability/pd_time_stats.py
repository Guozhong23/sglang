"""Opt-in CPU-only request and PD transfer timing on the ReqTimeStats log channel.

No device reads, synchronization, or transport protocol changes belong here.
Monotonic timestamps can only be compared on the same host. MF call durations
include library-side waiting; they are not measurements of wire latency.
"""

from __future__ import annotations

import atexit
import contextvars
import functools
import json
import logging
import os
import queue
import socket
import threading
import time

# Reuse the module selected by existing SGLANG_LOGGING_CONFIG_PATH configs.
_logger = logging.getLogger("sglang.srt.managers.schedule_batch")
_context = contextvars.ContextVar("pd_transfer_timing", default=None)
_writer_lock = threading.Lock()
_writer = None
_gc_diagnostics = None

# Additional NPU PD diagnostics reuse the ordinary writer and sampling keys.
LIGHT_PREPARE_NS = 10_000_000
LIGHT_WORK_NS = 100_000_000
LIGHT_SAMPLE_MASK = 127
_PREPARE_DETAIL_KEYS = (
    "prepare_thread_cpu_begin_ns",
    "prepare_thread_cpu_end_ns",
    "metadata_begin_ns",
    "metadata_end_ns",
    "state_begin_ns",
    "state_end_ns",
    "kv_indices_begin_ns",
    "kv_indices_end_ns",
    "sender_begin_ns",
    "current_forward_iter",
    "war_mode",
    "war_forward_iter",
    "event_record_begin_ns",
    "event_record_end_ns",
    "event_before_forward_iter",
    "event_previous_forward_iter",
)


def light_timing_enabled(server_args):
    # Evaluated during initialization, not for every phase or scheduler poll.
    # Batch boundaries below cover the normal/overlap single-stage PD loops.
    return (
        server_args.device == "npu"
        and server_args.pp_size == 1
        and server_args.enable_request_time_stats_logging
        and _logger.isEnabledFor(logging.INFO)
    )


class PrefillHostTiming:
    """One reusable scalar scratchpad; no Req, batch, tensor or Event ownership."""

    def __init__(self, **fields):
        self.fields = dict(fields, native_tid=threading.get_native_id())
        self.events = {}
        self.active = False
        self.prepare_seq = 0
        self.prefix_wait_seq = 0
        self.forward_iter = self.previous_forward_iter = None
        self.war_forward_iter = None
        self.war_mode = "none"

    def begin_batch(self):
        self.events.clear()
        self.prepare_seq += 1
        self.active = True
        begin = time.perf_counter_ns()
        cpu_begin = time.thread_time_ns()
        self.events["prepare_begin_ns"] = begin
        self.events["prepare_thread_cpu_begin_ns"] = cpu_begin

    def mark(self, name):
        if self.active:
            self.events[name] = time.perf_counter_ns()

    def end_prepare(self):
        if self.active:
            self.events["prepare_end_ns"] = time.perf_counter_ns()
            self.events["prepare_thread_cpu_end_ns"] = time.thread_time_ns()

    def finish_batch(self, batch):
        if not self.active:
            return
        end = time.perf_counter_ns()
        self.events["batch_end_ns"] = end
        # Filter before constructing a record or copying the scratchpad.
        if (
            self.events.get("prepare_end_ns", end)
            - self.events["prepare_begin_ns"]
            >= LIGHT_WORK_NS
            or end - self.events.get("run_batch_begin_ns", end) >= 1_000_000_000
            or not (self.prepare_seq & LIGHT_SAMPLE_MASK)
        ):
            emit(
                "PDSchedulerStats ",
                identity(
                    "prefill",
                    None,
                    record="batch_host",
                    **self.fields,
                    prepare_seq=self.prepare_seq,
                    forward_iter=batch.forward_iter if batch is not None else None,
                    previous_forward_iter=self.previous_forward_iter,
                    batch_size=len(batch.reqs) if batch is not None else 0,
                    war_mode=self.war_mode,
                    war_forward_iter=self.war_forward_iter,
                    events_ns={
                        name: value
                        for name, value in self.events.items()
                        if "thread_cpu" not in name
                    },
                    prepare_thread_cpu_begin_ns=self.events.get(
                        "prepare_thread_cpu_begin_ns"
                    ),
                    prepare_thread_cpu_end_ns=self.events.get(
                        "prepare_thread_cpu_end_ns"
                    ),
                    prepare_thread_cpu_ms=interval_ms(
                        self.events.get("prepare_thread_cpu_begin_ns"),
                        self.events.get("prepare_thread_cpu_end_ns"),
                    ),
                ),
            )
        self.active = False
        self.events.clear()

    def sample_prefix_wait_pass(self):
        # A planning pass with waiting work can end without calling begin_batch().
        self.prefix_wait_seq += 1
        return not (self.prefix_wait_seq & LIGHT_SAMPLE_MASK)

    def record_prefix_wait_pass(
        self, pass_id, stats, batch_size, plan_begin_ns, plan_cpu_begin_ns
    ):
        plan_wall_ns = time.perf_counter_ns() - plan_begin_ns
        plan_thread_cpu_ns = time.thread_time_ns() - plan_cpu_begin_ns
        emit(
            "PDSchedulerStats ",
            identity(
                "prefill",
                None,
                record="prefix_wait_pass",
                **self.fields,
                pass_id=pass_id,
                batch_size=batch_size,
                empty_plan=batch_size == 0,
                plan_wall_ns=plan_wall_ns,
                plan_thread_cpu_ns=plan_thread_cpu_ns,
                **stats,
            ),
        )

    def record_copy_done(self, forward_iter, begin_ns, end_ns):
        if end_ns - begin_ns >= LIGHT_WORK_NS or not (
            (forward_iter or 0) & LIGHT_SAMPLE_MASK
        ):
            emit(
                "PDSchedulerStats ",
                identity(
                    "prefill",
                    None,
                    record="copy_done",
                    **self.fields,
                    forward_iter=forward_iter,
                    current_forward_iter=self.forward_iter,
                    begin_ns=begin_ns,
                    end_ns=end_ns,
                ),
            )


def _drain_at_exit():
    # Best effort only: abnormal termination can lose the last queued records.
    writer = _writer
    if writer is not None and writer.pid == os.getpid():
        if _gc_diagnostics is not None:
            _gc_diagnostics.uninstall()
            writer.put(None, None)  # Wake the writer to flush GC/status at exit.
        deadline = time.monotonic() + 1.0
        with writer.queue.all_tasks_done:
            while writer.queue.unfinished_tasks:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                writer.queue.all_tasks_done.wait(remaining)


atexit.register(_drain_at_exit)


class _LogWriter:
    def __init__(self):
        self.pid = os.getpid()
        self.queue = queue.Queue(maxsize=4096)
        self.dropped = 0
        self.gc_status_time = 0.0
        threading.Thread(
            target=self._run, name="pd-time-stats-log", daemon=True
        ).start()

    def _run(self):
        while True:
            try:
                item = self.queue.get(timeout=0.25 if _gc_diagnostics else None)
            except queue.Empty:
                self._flush_gc()
                continue
            try:
                prefix, record = item
                if prefix is not None:
                    # Preserve the ordinary writer path when GC is disabled.
                    if isinstance(record, dict):
                        message = json.dumps(
                            dict(record, dropped_records_total=self.dropped),
                            separators=(",", ":"),
                        )
                    else:
                        message = record
                    _logger.info("%s%s", prefix, message)
                if _gc_diagnostics is not None:
                    self._flush_gc(force=prefix is None)
            except Exception:
                # Diagnostics must not terminate model/transfer workers.
                self.dropped += 1
            finally:
                self.queue.task_done()

    def _write(self, prefix, record):
        if isinstance(record, dict):
            message = json.dumps(
                dict(record, dropped_records_total=self.dropped),
                separators=(",", ":"),
            )
        else:
            message = record
        _logger.info("%s%s", prefix, message)

    def _flush_gc(self, force=False):
        diag = _gc_diagnostics
        if diag is None or diag.pid != self.pid:
            return
        try:
            for record in diag.drain(limit=2048 if force else 128):
                self._write("PDGCStats ", record)
            now = time.monotonic()
            if force or now - self.gc_status_time >= 1.0:
                self._write("PDGCStats ", diag.status())
                self.gc_status_time = now
        except Exception:
            self.dropped += 1

    def put(self, prefix, record):
        try:
            self.queue.put_nowait((prefix, record))
        except queue.Full:
            self.dropped += 1


def _ensure_writer():
    global _writer
    if _writer is None or _writer.pid != os.getpid():
        with _writer_lock:
            if _writer is None or _writer.pid != os.getpid():
                _writer = _LogWriter()
    return _writer


def enable_gc_diagnostics(fields):
    """Initialize the shared PD writer before registering GC at process startup."""
    global _gc_diagnostics
    from sglang.srt.observability.pd_gc_diagnostics import PDGCDiagnostics

    if not _logger.isEnabledFor(logging.INFO):
        raise ValueError(
            "PD GC diagnostics requires INFO for sglang.srt.managers.schedule_batch "
            "in SGLANG_LOGGING_CONFIG_PATH (global INFO is not required)"
        )
    writer = _ensure_writer()
    if _gc_diagnostics is None or _gc_diagnostics.pid != os.getpid():
        _gc_diagnostics = PDGCDiagnostics(fields)
    writer.put("PDGCStats ", _gc_diagnostics.status(record="gc_enabled"))
    _gc_diagnostics.install()
    return _gc_diagnostics.callback


def emit(prefix, record):
    """Bounded asynchronous output; a full diagnostic queue never blocks inference."""
    if not _logger.isEnabledFor(logging.INFO):
        return
    # Keep the ordinary statistics path inline; enabling GC must not add a
    # helper call to every record when the diagnostic switch is off.
    global _writer
    if _writer is None or _writer.pid != os.getpid():
        with _writer_lock:
            if _writer is None or _writer.pid != os.getpid():
                _writer = _LogWriter()
    _writer.put(prefix, record)


def identity(role, room, **fields):
    mono_ns = time.perf_counter_ns()
    return dict(
        schema=1,
        host=socket.gethostname(),
        pid=os.getpid(),
        role=role,
        bootstrap_room=room,
        anchor_mono_ns=mono_ns,
        anchor_wall_ns=time.time_ns(),
        **fields,
    )


def interval_ms(start, end):
    return (end - start) / 1e6 if start is not None and end is not None else None


def tokenizer_record(stats, role, room, *, event, rid, **fields):
    # These stamps belong to the API process, including when metrics are off.
    return identity(
        role,
        room,
        event=event,
        rid=rid,
        api_received_ns=int(stats.created_time * 1e9) or None,
        tokenize_finish_ns=int(stats.tokenize_finish_time * 1e9) or None,
        api_server_dispatch_ns=int(stats.api_server_dispatch_time * 1e9) or None,
        api_server_dispatch_finish_ns=(
            int(stats.api_server_dispatch_finish_time * 1e9) or None
        ),
        first_output_ns=int(stats.first_token_time * 1e9) or None,
        **fields,
    )


def emit_output_timing(payload, stage, begin_ns, send_begin_ns, end_ns):
    """D output hops: first-token batches and host work taking at least 10 ms.

    Call only under enable_request_time_stats_logging. Inspect CPU metadata,
    never token payloads/tensors. No per-RID history or IPC fields are needed.
    completion_tokens == 1 identifies the normal PD prebuilt first output;
    tokenizer_first_output remains authoritative for other streaming policies.
    """
    counts = getattr(payload, "completion_tokens", None)
    if counts is None:
        return
    if 1 not in counts and end_ns - begin_ns < 10_000_000:
        return
    rows = [i for i, count in enumerate(counts) if count == 1]
    first_output_batch = bool(rows)
    if not rows:
        rows = range(min(len(counts), 16))
    emit(
        "PDOutputStats ",
        identity(
            "decode",
            None,
            stage=stage,
            begin_ns=begin_ns,
            send_begin_ns=send_begin_ns,
            end_ns=end_ns,
            work_ms=interval_ms(begin_ns, send_begin_ns),
            send_ms=interval_ms(send_begin_ns, end_ns),
            total_ms=interval_ms(begin_ns, end_ns),
            batch_size=len(counts),
            first_output_batch=first_output_batch,
            # Copy only identifiers/counts; do not retain mutable IPC payloads.
            rids=[payload.rids[i] for i in rows],
            completion_tokens=[counts[i] for i in rows],
        ),
    )


class RequestTiming:
    """Small per-room state shared by scheduler and notification threads."""

    def __init__(self, role, room, *, light=False, **fields):
        self.fields = identity(role, room, **fields)
        self.light = light
        self.light_sampled = light and not (int(room) & LIGHT_SAMPLE_MASK)
        self.forward_iter = None
        self.events = {}
        self.notices = {}
        self.prepare = {}
        self.chunk_seq = 0
        self.lock = threading.Lock()

    def mark(self, name, **fields):
        if name in self.events:
            return
        with self.lock:
            if name not in self.events:
                self.events[name] = time.perf_counter_ns()
                self.fields.update(fields)

    def notice(self, sender, expected):
        with self.lock:
            self.notices.setdefault(str(sender), time.perf_counter_ns())
            self.fields["expected_senders"] = expected

    def new_chunk(self, **fields):
        with self.lock:
            seq = self.chunk_seq
            self.chunk_seq += 1
            prepare = self.prepare.copy()
        chunk = ChunkTiming(
            self.fields,
            seq,
            prepare,
            light=self.light,
            light_sampled=self.light_sampled,
            **fields,
        )
        if self.light:
            # Scheduler-owned original, not the immutable worker snapshot.
            self.prepare["enqueued_ns"] = chunk.events["enqueued"]
        return chunk

    def finish(self, status):
        with self.lock:
            record = dict(
                self.fields,
                record="receiver" if self.fields["role"] == "decode" else "sender",
                status=status,
                events_ns=self.events.copy(),
                notices_ns=self.notices.copy(),
            )
        events = record["events_ns"]
        record["durations_ms"] = {
            name: interval_ms(events.get(start), events.get(end))
            for name, start, end in (
                ("metadata_send", "metadata_send_begin", "metadata_sent"),
                (
                    "metadata_sent_to_all_notices",
                    "metadata_sent",
                    "all_notices_received",
                ),
                (
                    "notice_to_scheduler_poll",
                    "all_notices_received",
                    "local_transfer_success_observed",
                ),
                (
                    "metadata_gate_observed_wait",
                    "metadata_wait_observed",
                    "metadata_gate_pass",
                ),
                ("local_ready_to_tp_ready", "local_ready", "tp_consensus_ready"),
                ("tp_ready_to_commit", "tp_consensus_ready", "commit_begin"),
                ("commit_metadata", "commit_begin", "commit_metadata_done"),
            )
        }
        emit("PDTransferStats ", record)


class ChunkTiming:
    def __init__(
        self,
        parent_fields,
        sequence,
        prepare,
        *,
        light=False,
        light_sampled=False,
        **fields,
    ):
        self.fields = dict(
            parent_fields, record="chunk", chunk_seq=sequence, **prepare, **fields
        )
        enqueued = time.perf_counter_ns()
        if light and "prepare_thread_cpu_begin_ns" in prepare:
            # Both endpoints are read by the scheduler, before queue publication.
            prepare["prepare_thread_cpu_end_ns"] = time.thread_time_ns()
        self.events = {"enqueued": enqueued}
        self.light = light
        self.light_sampled = light_sampled
        # Reuse the copy already made by RequestTiming.new_chunk.
        self.host_prepare = prepare if light else None
        if light:
            for name in _PREPARE_DETAIL_KEYS:
                self.fields.pop(name, None)
        self.components = {}
        self.lock = threading.Lock()

    def mark(self, name):
        with self.lock:
            self.events.setdefault(name, time.perf_counter_ns())

    def add_interval(self, component, kind, start, end, **values):
        with self.lock:
            data = self.components.setdefault(component, {})
            group = data.setdefault(kind, {"count": 0, "sum_ms": 0.0, "max_ms": 0.0})
            duration = (end - start) / 1e6
            group["count"] += 1
            group["sum_ms"] += duration
            group["max_ms"] = max(group["max_ms"], duration)
            group["first_start_ns"] = min(group.get("first_start_ns", start), start)
            group["last_end_ns"] = max(group.get("last_end_ns", end), end)
            for key, value in values.items():
                group[key] = group.get(key, 0) + value

    def add_gc_preparation(self, record):
        with self.lock:
            if not hasattr(self, "gc_preparations"):
                self.gc_preparations = []
            self.gc_preparations.append(record)

    def finish(self, error=None):
        self.mark("worker_end")
        with self.lock:
            # Futures may finish after a failed/cancelled sibling. Snapshot under
            # the lock, rather than letting the async logger observe mutations.
            components = {
                key: {name: values.copy() for name, values in groups.items()}
                for key, groups in self.components.items()
            }
            record = dict(
                self.fields,
                events_ns=self.events.copy(),
                components=components,
                error=error,
            )
            if _gc_diagnostics is not None and hasattr(self, "gc_preparations"):
                record["gc_preparations"] = self.gc_preparations.copy()
                record["gc_diagnostic_id"] = _gc_diagnostics.identity["diagnostic_id"]
        events = record["events_ns"]
        record["queue_wait_ms"] = interval_ms(
            events.get("enqueued"), events.get("worker_begin")
        )
        record["send_prepare_ms"] = interval_ms(
            record.get("prepare_begin_ns"), events.get("enqueued")
        )
        record["worker_ms"] = interval_ms(
            events.get("worker_begin"), events.get("worker_end")
        )
        if self.light:
            prepare = self.host_prepare
            record["event_wait_ms"] = interval_ms(
                events.get("event_wait_begin"), events.get("event_wait_end")
            )
            record["device_bind_ms"] = interval_ms(
                events.get("device_bind_begin"), events.get("device_bind_end")
            )
            record["prepare_thread_cpu_ms"] = interval_ms(
                prepare.get("prepare_thread_cpu_begin_ns"),
                prepare.get("prepare_thread_cpu_end_ns"),
            )
            if (
                self.light_sampled
                or error is not None
                or (record["send_prepare_ms"] or 0) >= LIGHT_PREPARE_NS / 1e6
                or (record["worker_ms"] or 0) >= LIGHT_WORK_NS / 1e6
            ):
                record["host_prepare"] = {
                    name: prepare[name]
                    for name in _PREPARE_DETAIL_KEYS
                    if name in prepare
                }
            else:
                for name in (
                    "device_bind_begin",
                    "device_bind_end",
                    "event_wait_begin",
                    "event_wait_end",
                ):
                    events.pop(name, None)
        for groups in components.values():
            for group in groups.values():
                group["span_ms"] = interval_ms(
                    group["first_start_ns"], group["last_end_ns"]
                )
        emit("PDTransferStats ", record)


def begin_chunk(timing):
    if timing is None:
        return None
    timing.mark("worker_begin")
    return _context.set((timing, "worker"))


def end_chunk(token, timing, error=None, *, deferred=False):
    if token is not None:
        _context.reset(token)
        # A staging retry reuses the chunk; aggregate until it leaves the queue.
        if not deferred:
            timing.finish(error)


def timed_component(name):
    def decorate(fn):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            active = _context.get()
            if active is None:
                return fn(*args, **kwargs)
            timing, _ = active
            token = _context.set((timing, name))
            diag = _gc_diagnostics if name == "kv" else None
            scope = diag.enter(timing.fields) if diag is not None else None
            start = time.perf_counter_ns()
            if scope is not None:
                scope.start(start)
            failed = 0
            try:
                result = fn(*args, **kwargs)
                failed = int(isinstance(result, int) and result != 0)
                return result
            except BaseException:
                failed = 1
                raise
            finally:
                end = time.perf_counter_ns()
                if scope is not None:
                    diag.leave(scope)
                    timing.add_gc_preparation(scope.record())
                _context.reset(token)
                timing.add_interval(name, "host", start, end, failures=failed)

        return wrapped

    return decorate


def timed_transfer_call(fn):
    @functools.wraps(fn)
    def wrapped(self, session_id, buffers, peer_buffer_addresses, lengths):
        active = _context.get()
        if active is None:
            return fn(self, session_id, buffers, peer_buffer_addresses, lengths)
        timing, component = active
        # lengths already lives on the CPU. Count outside the measured call.
        nbytes, segments = int(sum(lengths)), len(lengths)
        start = time.perf_counter_ns()
        scope = _gc_diagnostics.scope() if _gc_diagnostics is not None else None
        if scope is not None:
            scope.enter_engine(start)
        failed = 0
        try:
            result = fn(self, session_id, buffers, peer_buffer_addresses, lengths)
            failed = int(result != 0)
            return result
        except BaseException:
            failed = 1
            raise
        finally:
            end = time.perf_counter_ns()
            if scope is not None:
                scope.phase = "post_engine"
            timing.add_interval(
                component,
                "engine",
                start,
                end,
                bytes=nbytes,
                segments=segments,
                failures=failed,
            )

    return wrapped


class TimingExecutor:
    """Explicit context propagation to per-layer transfer tasks."""

    def __init__(self, executor):
        self.executor = executor

    def submit(self, fn, *args, **kwargs):
        active = _context.get()
        if active is None:
            return self.executor.submit(fn, *args, **kwargs)
        timing, component = active
        submitted = time.perf_counter_ns()

        def run():
            timing.add_interval(
                component, "executor_wait", submitted, time.perf_counter_ns()
            )
            # Propagate only our timing context; leave tracing and other
            # executor-local ContextVars with their original behavior.
            token = _context.set(active)
            try:
                return fn(*args, **kwargs)
            finally:
                _context.reset(token)

        return self.executor.submit(run)

    def __getattr__(self, name):
        return getattr(self.executor, name)


def mark_poll(pollers, polls, event, success):
    for poller, status in zip(pollers, polls):
        timing = getattr(poller, "pd_timing", None)
        if timing is not None and status == success:
            timing.mark(event)


def timed_send_prepare(fn):
    @functools.wraps(fn)
    def wrapped(self, req, last_chunk=False, end_idx=None):
        timing = getattr(req.disagg_kv_sender, "pd_timing", None)
        if timing is not None:
            prepare_begin_ns = time.perf_counter_ns()
            if timing.light and last_chunk:
                prepare_cpu_begin_ns = time.thread_time_ns()
            # Captured by new_chunk before putting work on the transfer queue.
            timing.prepare = dict(
                prepare_begin_ns=prepare_begin_ns,
                rid=req.rid,
                attempt=req.prefill_attempt_count,
                input_tokens=len(req.origin_input_ids),
                cached_tokens=req.cached_tokens,
                prefill_start_ns=int(req.time_stats.forward_entry_time * 1e9) or None,
                prefill_result_ready_ns=(
                    int(req.time_stats.prefill_finished_time * 1e9) or None
                ),
                chunk_kind=(
                    "final"
                    if last_chunk
                    else "cached_prefix" if end_idx is not None else "middle"
                ),
            )
        if timing is None or not timing.light:
            return fn(self, req, last_chunk=last_chunk, end_idx=end_idx)
        prepare = timing.prepare
        if last_chunk:
            prepare["prepare_thread_cpu_begin_ns"] = prepare_cpu_begin_ns
        host = self.pd_host_timing
        prepare["forward_iter"] = timing.forward_iter
        prepare["current_forward_iter"] = host.forward_iter if host else None
        prepare["war_mode"] = host.war_mode if host else "unknown"
        prepare["war_forward_iter"] = host.war_forward_iter if host else None
        error = None
        try:
            return fn(self, req, last_chunk=last_chunk, end_idx=end_idx)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            end = time.perf_counter_ns()
            enqueued = prepare.get("enqueued_ns")
            if last_chunk and enqueued is None:
                prepare["prepare_thread_cpu_end_ns"] = time.thread_time_ns()
            # No normal extra row. Keep slow skipped calls and post-enqueue tails,
            # which cannot be added to a chunk already visible to its worker.
            if (
                error is not None
                or (
                    enqueued is None
                    and (
                        timing.light_sampled
                        or end - prepare["prepare_begin_ns"] >= LIGHT_PREPARE_NS
                    )
                )
                or (enqueued is not None and end - enqueued >= LIGHT_WORK_NS)
            ):
                emit(
                    "PDTransferStats ",
                    dict(
                        timing.fields,
                        record="prepare_return",
                        **prepare,
                        call_end_ns=end,
                        enqueued=enqueued is not None,
                        error=error,
                    ),
                )

    return wrapped


def record_prefix_cache_match(req, counters, match_limit, result):
    """Keep the latest candidate match until its first actual admission.

    No hash, token copy, tree walk, or device value read. Scheduler probes may
    overwrite these scalars, but only admission makes them a cache-hit sample.
    """
    details = req.prefix_cache_stats
    if details is None:
        details = req.prefix_cache_stats = dict(
            admitted=False,
            input_tokens=len(req.origin_input_ids),
            first_admission_attempt=None,
            first_admission_retractions=None,
            admit_ns=None,
            usable_hit_tokens=None,
            already_computed_tokens=None,
            admission_count=0,
            prefill_batches=0,
            scheduled_extend_tokens=0,
            publish_calls=0,
            chunk_publish_calls=0,
            first_publish_ns=None,
            last_publish_ns=None,
            last_publish_tokens=None,
            max_publish_tokens=0,
        )
        req.prefix_cache_pool_stats = counters
    if not details["admitted"]:
        details["match_cache_epoch"] = counters["cache_epoch"]
        details["match_limit_tokens"] = match_limit
        details["full_kv_hit_length"] = result.full_kv_hit_length
        details["matched_device_tokens"] = len(result.device_indices)
        details["matched_host_tokens"] = result.host_hit_length


def record_prefix_cache_admission(req, prefix_len, extend_len):
    # Prepared work, including retries; no claim that a cancelled batch ran.
    # Freeze the first admission's hit sample so later chunks cannot count the
    # request's own computed prefix as an external cache hit.
    details = req.prefix_cache_stats
    details["prefill_batches"] += 1
    details["scheduled_extend_tokens"] += extend_len
    if req.extend_batch_idx == 1:
        details["admission_count"] += 1
    if not details["admitted"]:
        details["admitted"] = True
        details["first_admission_attempt"] = req.prefill_attempt_count
        details["first_admission_retractions"] = req.retraction_count
        details["admit_ns"] = int(req.time_stats.forward_entry_time * 1e9) or None
        details["usable_hit_tokens"] = prefix_len
        details["already_computed_tokens"] = req.already_computed


def record_prefix_cache_publish(req, counters, prefix_len, *, chunked):
    """Time a completed insert, not unique new KV or a transfer completion.

    Prefix lengths may overlap between chunks and the final release. They must
    not be summed as newly published tokens. Keep only first/last timestamps and
    scalar counts, rather than allocating a per-chunk event list.
    """
    now = time.perf_counter_ns()
    counters["publish_calls_total"] += 1
    counters["last_publish_ns"] = now
    details = req.prefix_cache_stats
    if details is not None:
        details["publish_calls"] += 1
        details["chunk_publish_calls"] += int(chunked)
        if details["first_publish_ns"] is None:
            details["first_publish_ns"] = now
        details["last_publish_ns"] = now
        details["last_publish_tokens"] = prefix_len
        details["max_publish_tokens"] = max(details["max_publish_tokens"], prefix_len)


def request_record(req, event, **fields):
    stats = req.time_stats
    role = stats.disagg_mode_str()
    output_tokens = len(req.output_ids)
    if role == "unified":
        names = (
            "scheduler_recv_time",
            "wait_queue_entry_time",
            "forward_entry_time",
            "prefill_finished_time",
            "completion_time",
        )
        # Match output_ids_through_stop without copying the output token array.
        if req.finished_len is not None:
            output_tokens = min(output_tokens, req.finished_len)
    else:
        names = (
            "scheduler_recv_time",
            "prefill_bootstrap_queue_entry_time",
            "bootstrap_done_time",
            "wait_queue_entry_time",
            "forward_entry_time",
            "prefill_finished_time",
            "prefill_transfer_queue_entry_time",
            "prefill_kv_transfer_finish_time",
            "decode_prealloc_queue_entry_time",
            "decode_transfer_queue_entry_time",
            "decode_prebuilt_finish_time",
            "completion_time",
        )
    timestamps = {name: int(getattr(stats, name) * 1e9) or None for name in names}
    record = identity(
        role,
        req.bootstrap_room,
        event=event,
        rid=req.rid,
        attempt=req.prefill_attempt_count,
        input_tokens=len(req.origin_input_ids),
        cached_tokens=req.cached_tokens,
        output_tokens=output_tokens,
        timestamps_ns=timestamps,
        **fields,
    )
    if role == "prefill":
        # Only scalars are retained. Snapshot before enqueueing: the writer must
        # never observe mutations after this record's anchor_mono_ns. Pool totals
        # are process-local snapshots, not evictions attributable to this request.
        details = req.prefix_cache_stats
        record["prefix_cache"] = details.copy() if details is not None else None
        if req.prefix_cache_pool_stats is not None:
            record["prefix_cache_pool"] = req.prefix_cache_pool_stats.copy()
    elif role == "unified":
        wait_stats = getattr(req, "unified_prefix_wait_stats", None)
        if wait_stats is not None:
            record["prefix_cache"] = wait_stats.copy()
    return record
