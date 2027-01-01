"""Out-of-tree event-level scheduler instrumentation for H20 Stage 6 A/B/D diagnostics & Stage 0B smoke (v4).

IMPORTANT: Never used in the zero-overhead main performance matrix. Loaded ONLY when
explicitly requested via `scheduler_cls="h20_diag_scheduler.InstrumentedAsyncScheduler"`.

Closes Astra R33 P0-2, P0-8, P1-12, P1-13:
  - Binds each diag output via attempt_id, mode, trace_sha256, diag_script_sha256, and wall timestamps.
  - Distinguishes planned H2D tokens vs COMPLETED H2D tokens (credited only on successful
    finished_recving / sync completion without failed_recving, failed_sync_recving, or
    invalid_block_ids recovery).
  - Fixes T10 closure under async scheduling: uses `out_toks_at_resume` (not `out_toks_before`)
    and inspects actual emitted tokens from `update_from_output()` return value; separates
    finished/aborted/repreempted episodes without post-resume tokens (never counts them as T10).
  - Never folds incomplete reload episodes into `reload_delay_ms` as `0.0ms` (records None + count).
  - Clearly labels `kv_ready_ns` as scheduler-visible load completion (not GPU DMA end time).
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler

DEFER_PREEMPTION_STORE = "PREEMPTION_STORE_PENDING"
DEFER_OTHER_STORE = "OTHER_STORE_PENDING"
DEFER_LOAD = "LOAD_PENDING"
DEFER_OTHER_LOOKUP = "OTHER_LOOKUP_DEFER"
CONFIRMED_DEFER_CAUSES = (
    DEFER_PREEMPTION_STORE,
    DEFER_OTHER_STORE,
    DEFER_LOAD,
    DEFER_OTHER_LOOKUP,
)


def _script_sha256() -> str:
    p = Path(__file__).resolve()
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _pctl_linear(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return float(s[0])
    pos = (p / 100.0) * (len(s) - 1)
    lo = int(pos)
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _summarize(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "count": len(vals),
        "mean": round(statistics.mean(vals), 3),
        "p50": round(_pctl_linear(vals, 50), 3),
        "p95": round(_pctl_linear(vals, 95), 3),
        "max": round(max(vals), 3),
    }


def _classify_pending_jobs(
    pending_jobs: list[dict[str, Any]], preempt_spill_jids: set[int]
) -> tuple[str, tuple[str, ...]]:
    """Return (primary_cause, sorted_blocker_set) for a None lookup."""
    blockers: set[str] = set()
    for job in pending_jobs:
        jid = job["job_id"]
        is_store = job.get("is_store")
        trig = job.get("trigger")
        if is_store is False:
            blockers.add(DEFER_LOAD)
        elif trig == "on_preemption" or jid in preempt_spill_jids:
            blockers.add(DEFER_PREEMPTION_STORE)
        else:
            blockers.add(DEFER_OTHER_STORE)
    if not blockers:
        return DEFER_OTHER_LOOKUP, (DEFER_OTHER_LOOKUP,)
    ordered = tuple(sorted(blockers))
    if DEFER_PREEMPTION_STORE in blockers:
        return DEFER_PREEMPTION_STORE, ordered
    if DEFER_OTHER_STORE in blockers:
        return DEFER_OTHER_STORE, ordered
    return DEFER_LOAD, ordered


class _H20DiagMixin:
    def _init_diag(self) -> None:
        self._diag_out = os.environ.get("H20_DIAG_OUT", "")
        self._diag_run_id = os.environ.get("H20_DIAG_RUN_ID", "")
        self._diag_attempt_id = os.environ.get("H20_DIAG_ATTEMPT_ID", "")
        self._diag_mode = os.environ.get("H20_DIAG_MODE", "")
        self._diag_trace_sha256 = os.environ.get("H20_DIAG_TRACE_SHA256", "")
        self._diag_script_sha256 = os.environ.get("H20_DIAG_SCRIPT_SHA256", "") or _script_sha256()
        self._diag_active = False
        self._diag_reset_state()
        self._install_hooks()
        atexit.register(lambda: self._flush_diag(final=True, flush_phase="atexit"))

    def _diag_reset_state(self) -> None:
        self._diag_bench_start_ns = time.monotonic_ns()
        self._diag_wall_start_unix = time.time()
        self._diag_steps = 0
        self._diag_mutation_seq = 0
        self._diag_last_flushed_sig: tuple[int, int, str] = (-1, -1, "")
        self._diag_finished_req_ids: set[str] = set()
        self._diag_emitted_output_tokens = 0
        self._diag_sum_running = 0
        self._diag_sum_waiting = 0
        self._diag_sum_kv_transfer = 0
        self._diag_sum_deferred_loads = 0
        self._diag_total_scheduled_tokens = 0
        self._diag_ctx_scheduled_tokens = 0
        self._diag_gen_scheduled_tokens = 0
        self._diag_reexecuted_tokens = 0
        self._diag_reexecuted_prompt_tokens = 0
        self._diag_reexecuted_decode_tokens = 0
        self._diag_max_pos_computed: dict[str, int] = {}

        self._diag_defer_calls: Counter[str] = Counter()
        self._diag_defer_steps: dict[str, set[int]] = {
            c: set() for c in CONFIRMED_DEFER_CAUSES
        }
        self._diag_blocker_combo_calls: Counter[str] = Counter()
        self._diag_stale_output_pending_steps = 0
        self._diag_exact_alloc_fail_calls = 0

        self._diag_line_jump_pairs_by_cause: Counter[str] = Counter()
        self._diag_line_jump_pair_blocks_by_cause: Counter[str] = Counter()
        self._diag_deduped_jump_allocs_by_cause: dict[
            str, dict[tuple[int, str], int]
        ] = {c: {} for c in CONFIRMED_DEFER_CAUSES}
        self._diag_deduped_jump_allocs_all: dict[tuple[int, str], int] = {}
        self._diag_zero_block_jump_events = 0

        self._diag_episodes: list[dict[str, Any]] = []
        self._diag_open_ep: dict[str, dict[str, Any]] = {}
        self._diag_last_closed_ep: dict[str, dict[str, Any]] = {}
        self._diag_prev_kv_transfer_ids: set[str] = set()
        self._diag_chunk_load_counts: Counter[tuple[str, int]] = Counter()

        # Planned vs actually completed H2D token counters (P0-2)
        self._diag_decode_h2d_tokens_total = 0
        self._diag_prompt_h2d_tokens_total = 0
        self._diag_completed_decode_h2d_tokens_total = 0
        self._diag_completed_prompt_h2d_tokens_total = 0
        self._diag_pending_h2d_by_req: dict[str, list[dict[str, Any]]] = {}
        self._diag_last_lookup_async_by_req: dict[str, bool] = {}
        self._diag_failed_load_events = 0
        self._diag_invalid_block_events = 0
        self._diag_failed_worker_jobs = 0
        self._diag_failed_worker_job_ids: set[int] = set()
        self._diag_fatal_worker_job_ids: set[int] = set()

        self._diag_job_timeline: dict[int, dict[str, Any]] = {}
        self._step_waiting_rank: dict[str, int] = {}
        self._step_deferred_victims: dict[
            str, tuple[dict[str, Any], str, tuple[str, ...]]
        ] = {}

    def reset_prefix_cache(self, *args, **kwargs):
        res = super().reset_prefix_cache(*args, **kwargs)
        self._diag_reset_state()
        self._diag_active = True
        if self._diag_out:
            out_p = Path(self._diag_out)
            if out_p.exists():
                out_p.unlink()
        return res

    def _is_truly_idle(self) -> bool:
        """Check ALL real vLLM V1 request & KV-transfer queues before idle flush (Astra R36 P0-1)."""
        if hasattr(self, "get_request_counts"):
            n_run, n_wait = self.get_request_counts()
            if n_run > 0 or n_wait > 0:
                return False
        else:
            if len(getattr(self, "running", ())) > 0 or len(getattr(self, "waiting", ())) > 0:
                return False
            for qname in ("kv_holding_waiting", "async_kv_waiting"):
                q = getattr(self, qname, None)
                if q is not None and len(q) > 0:
                    return False
        if len(getattr(self, "requests", ())) > 0:
            return False
        for attr in ("_kv_transfer_req_ids", "deferred_loads", "waiting_for_remote_kvs"):
            q = getattr(self, attr, None)
            if q is not None and len(q) > 0:
                return False
        if self._diag_pending_h2d_by_req:
            return False
        conn = getattr(self, "connector", None)
        if conn is not None and hasattr(conn, "has_pending_push_work"):
            if conn.has_pending_push_work():
                return False
        ec_conn = getattr(self, "ec_connector", None)
        if ec_conn is not None and hasattr(ec_conn, "has_pending_push_work"):
            if ec_conn.has_pending_push_work():
                return False
        return True

    def _maybe_flush_on_idle(self, *, phase: str) -> None:
        """Atomically persist .diag.json whenever the scheduler is truly idle.

        Zero overhead during active serving. Uses (steps, mutation_seq, phase)
        deduplication so a post_output update (H2D completion / T7 / T10) on the
        same step N is NEVER skipped after a post_schedule snapshot.
        """
        if not self._diag_out or not self._diag_active or self._diag_steps <= 0:
            return
        if not self._is_truly_idle():
            return
        sig = (self._diag_steps, self._diag_mutation_seq, phase)
        if self._diag_last_flushed_sig == sig:
            return
        self._flush_diag(final=False, flush_phase=f"idle_{phase}")
        self._diag_last_flushed_sig = sig

    def _get_req_transfer_jobs_info(self, rid: str) -> list[dict[str, Any]]:
        conn = getattr(self, "connector", None)
        cs = getattr(conn, "connector_scheduler", None) if conn is not None else None
        if cs is None:
            return []
        st = getattr(cs, "_req_status", {}).get(rid)
        if st is None or not st.transfer_jobs:
            return []
        jmap = getattr(cs, "_job_statuses", {})
        out: list[dict[str, Any]] = []
        for jid in sorted(st.transfer_jobs):
            js = jmap.get(jid)
            out.append(
                {
                    "job_id": int(jid),
                    "is_store": bool(getattr(js, "is_store", False)) if js else None,
                    "is_sync_load": (
                        bool(getattr(js, "is_sync_load", False)) if js else None
                    ),
                    "trigger": (
                        str(getattr(getattr(js, "trigger", None), "value", None))
                        if js
                        else None
                    ),
                    "num_keys": len(getattr(js, "keys", ())) if js else 0,
                }
            )
        return out

    def _diag_free_blocks(self) -> int:
        return int(self.kv_cache_manager.block_pool.get_num_free_blocks())

    def _append_ep_event(self, ep: dict[str, Any], event: str, **fields: Any) -> None:
        self._diag_mutation_seq += 1
        if len(ep["events"]) < 32:
            rec = {
                "step": self._diag_steps,
                "t_ms": round((time.monotonic_ns() - ep["T0_preempt_ns"]) / 1e6, 3),
                "event": event,
            }
            rec.update(fields)
            ep["events"].append(rec)
        else:
            ep["events_truncated"] = True

    def _record_store_visibility(self, now_ns: int, where: str) -> None:
        for rid, ep in self._diag_open_ep.items():
            if not ep["preempt_spill_job_ids"]:
                continue
            cur_jobs = {j["job_id"] for j in self._get_req_transfer_jobs_info(rid)}
            for jid in ep["preempt_spill_job_ids"]:
                jt = self._diag_job_timeline.get(jid)
                if (
                    jt is not None
                    and jt["T7_sched_visible_ns"] is None
                    and jid not in cur_jobs
                ):
                    jt["T7_sched_visible_ns"] = now_ns
                    jt["T7_step"] = self._diag_steps
                    jt["T7_where"] = where
                    jt["failed"] = (
                        jid in self._diag_failed_worker_job_ids
                        or jid in self._diag_fatal_worker_job_ids
                    )
                    self._diag_mutation_seq += 1
            if ep["T7_store_visible_ns"] is None and not (
                cur_jobs & set(ep["preempt_spill_job_ids"])
            ):
                ep["T7_store_visible_ns"] = now_ns
                ep["T7_store_visible_step"] = self._diag_steps
                self._append_ep_event(
                    ep,
                    f"spill_completion_visible_{where}",
                    spill_jids=ep["preempt_spill_job_ids"],
                )

    def _install_hooks(self) -> None:
        sched = self

        kcm = getattr(self, "kv_cache_manager", None)
        if kcm is not None and not getattr(kcm, "_h20_diag_hooked", False):
            orig_alloc = kcm.allocate_slots

            def wrapped_alloc(request, num_new_tokens, *args, **kwargs):
                if not sched._diag_active:
                    return orig_alloc(request, num_new_tokens, *args, **kwargs)
                rid = request.request_id
                free_before = sched._diag_free_blocks()
                res = orig_alloc(request, num_new_tokens, *args, **kwargs)
                free_after = sched._diag_free_blocks()
                consumed = max(0, free_before - free_after)
                now_ns = time.monotonic_ns()

                ep = sched._diag_open_ep.get(rid)
                if res is None:
                    if ep is not None and ep["T9_alloc_succeed_ns"] is None:
                        sched._diag_exact_alloc_fail_calls += 1
                        ep["exact_alloc_failures"] += 1
                        if ep["first_alloc_fail_step"] is None:
                            ep["first_alloc_fail_step"] = sched._diag_steps
                            ep["first_alloc_fail_avail_blocks"] = free_before
                            sched._append_ep_event(
                                ep,
                                "alloc_failed",
                                avail_blocks=free_before,
                                num_new_tokens=int(num_new_tokens),
                            )
                else:
                    if ep is not None and ep["T9_alloc_succeed_ns"] is None:
                        ep["T9_alloc_succeed_ns"] = now_ns
                        ep["alloc_succeed_step"] = sched._diag_steps
                        ep["alloc_blocks_consumed"] = consumed
                        ep["alloc_free_before"] = free_before
                        sched._append_ep_event(
                            ep,
                            "alloc_succeeded",
                            consumed_blocks=consumed,
                            free_before=free_before,
                            free_after=free_after,
                            load_async=bool(kwargs.get("delay_cache_blocks", False)),
                        )
                    if sched._step_deferred_victims:
                        s_rank = sched._step_waiting_rank.get(rid)
                        if s_rank is not None:
                            jump_key = (sched._diag_steps, rid)
                            matched_causes: set[str] = set()
                            for v_rid, (
                                v_ep,
                                cause,
                                blockers,
                            ) in sched._step_deferred_victims.items():
                                if v_rid == rid:
                                    continue
                                v_rank = sched._step_waiting_rank.get(v_rid)
                                if v_rank is None or s_rank <= v_rank:
                                    continue
                                if consumed <= 0:
                                    sched._diag_zero_block_jump_events += 1
                                    continue
                                v_ep["line_jumps_by_cause"][cause] = (
                                    v_ep["line_jumps_by_cause"].get(cause, 0) + 1
                                )
                                v_ep["line_jump_blocks_by_cause"][cause] = (
                                    v_ep["line_jump_blocks_by_cause"].get(cause, 0)
                                    + consumed
                                )
                                sched._diag_line_jump_pairs_by_cause[cause] += 1
                                sched._diag_line_jump_pair_blocks_by_cause[cause] += (
                                    consumed
                                )
                                matched_causes.add(cause)
                                sched._append_ep_event(
                                    v_ep,
                                    "line_jump_admitted",
                                    cause=cause,
                                    blockers=list(blockers),
                                    jumper_req=rid,
                                    jumper_rank=s_rank,
                                    victim_rank=v_rank,
                                    consumed_blocks=consumed,
                                    free_after=free_after,
                                )
                            if matched_causes and consumed > 0:
                                sched._diag_deduped_jump_allocs_all[jump_key] = (
                                    sched._diag_deduped_jump_allocs_all.get(jump_key, 0)
                                    + consumed
                                )
                                for cause in matched_causes:
                                    dmap = sched._diag_deduped_jump_allocs_by_cause[
                                        cause
                                    ]
                                    dmap[jump_key] = dmap.get(jump_key, 0) + consumed
                return res

            kcm.allocate_slots = wrapped_alloc
            kcm._h20_diag_hooked = True

        conn = getattr(self, "connector", None)
        if conn is not None and not getattr(conn, "_h20_diag_hooked", False):
            orig_get_matched = conn.get_num_new_matched_tokens
            orig_update_alloc = conn.update_state_after_alloc

            def wrapped_get_matched(request, num_computed_tokens, *args, **kwargs):
                if not sched._diag_active:
                    return orig_get_matched(
                        request, num_computed_tokens, *args, **kwargs
                    )
                rid = request.request_id
                ep = sched._diag_open_ep.get(rid)
                pending_jobs = sched._get_req_transfer_jobs_info(rid)
                ret = orig_get_matched(request, num_computed_tokens, *args, **kwargs)
                now_ns = time.monotonic_ns()

                if ret[0] is None:
                    preempt_jids = (
                        set(ep["preempt_spill_job_ids"]) if ep is not None else set()
                    )
                    cause, blockers = _classify_pending_jobs(pending_jobs, preempt_jids)
                    combo_key = "+".join(blockers)
                    sched._diag_defer_calls[cause] += 1
                    sched._diag_defer_steps[cause].add(sched._diag_steps)
                    sched._diag_blocker_combo_calls[combo_key] += 1
                    if ep is not None:
                        ep["defer_calls_by_cause"][cause] = (
                            ep["defer_calls_by_cause"].get(cause, 0) + 1
                        )
                        ep["defer_blocker_combos"][combo_key] = (
                            ep["defer_blocker_combos"].get(combo_key, 0) + 1
                        )
                        if ep["first_defer_step"] is None:
                            ep["first_defer_step"] = sched._diag_steps
                            ep["first_defer_cause"] = cause
                            ep["first_defer_blockers"] = list(blockers)
                            ep["blocking_jobs_sample"] = pending_jobs
                            sched._append_ep_event(
                                ep,
                                "lookup_deferred",
                                cause=cause,
                                blockers=list(blockers),
                                pending_jobs=pending_jobs,
                            )
                        sched._step_deferred_victims[rid] = (ep, cause, blockers)
                else:
                    sched._diag_last_lookup_async_by_req[rid] = bool(ret[1])
                    if ep is not None and ep["T8_lookup_eligible_ns"] is None:
                        ep["T8_lookup_eligible_ns"] = now_ns
                        ep["lookup_eligible_step"] = sched._diag_steps
                        ep["lookup_local_hit"] = int(num_computed_tokens)
                        ep["lookup_ext_hit"] = int(ret[0])
                        ep["lookup_load_async"] = bool(ret[1])
                        sched._append_ep_event(
                            ep,
                            "lookup_ready",
                            local_hit=int(num_computed_tokens),
                            ext_hit=int(ret[0]),
                            load_async=bool(ret[1]),
                            free_blocks=sched._diag_free_blocks(),
                        )
                return ret

            def wrapped_update_alloc(
                request, blocks, num_external_computed_tokens, *args, **kwargs
            ):
                if sched._diag_active and num_external_computed_tokens > 0:
                    rid = request.request_id
                    now_ns = time.monotonic_ns()
                    local_toks = int(request.num_computed_tokens)
                    cs = getattr(conn, "connector_scheduler", None)
                    if cs is not None and rid in getattr(cs, "_req_status", {}):
                        local_toks = int(
                            cs._req_status[rid].num_locally_computed_tokens
                        )
                    start_tok = local_toks
                    end_tok = start_tok + int(num_external_computed_tokens)
                    p_len = int(request.num_prompt_tokens)
                    p_ov = max(0, min(end_tok, p_len) - start_tok)
                    d_ov = max(0, end_tok - max(start_tok, p_len))
                    sched._diag_prompt_h2d_tokens_total += p_ov
                    sched._diag_decode_h2d_tokens_total += d_ov
                    is_async = sched._diag_last_lookup_async_by_req.get(rid, True)
                    sched._diag_pending_h2d_by_req.setdefault(rid, []).append(
                        {
                            "prompt_toks": p_ov,
                            "decode_toks": d_ov,
                            "is_async": is_async,
                            "planned_step": sched._diag_steps,
                        }
                    )
                    blk_sz = int(getattr(sched.cache_config, "block_size", 64) or 64)
                    for c_idx in range(start_tok // blk_sz, (end_tok + blk_sz - 1) // blk_sz):
                        sched._diag_chunk_load_counts[(rid, c_idx)] += 1

                    ep = sched._diag_open_ep.get(rid)
                    if ep is not None and ep["load_planned_ns"] is None:
                        ep["load_planned_ns"] = now_ns
                        ep["load_planned_step"] = sched._diag_steps
                        ep["load_start_tok"] = start_tok
                        ep["load_ext_tokens"] = int(num_external_computed_tokens)
                        ep["load_decode_tokens"] = d_ov
                        ep["load_is_async"] = is_async
                        sched._append_ep_event(
                            ep,
                            "load_planned",
                            start_tok=start_tok,
                            ext_tokens=int(num_external_computed_tokens),
                            decode_tokens=d_ov,
                            is_async=is_async,
                        )
                return orig_update_alloc(
                    request, blocks, num_external_computed_tokens, *args, **kwargs
                )

            conn.get_num_new_matched_tokens = wrapped_get_matched
            conn.update_state_after_alloc = wrapped_update_alloc
            conn._h20_diag_hooked = True

    def _preempt_request(self, request, *args, **kwargs) -> None:
        if self._diag_active and not request.request_id.startswith("__warmup"):
            now_ns = time.monotonic_ns()
            rid = request.request_id
            pre_existing_jids = {
                j["job_id"] for j in self._get_req_transfer_jobs_info(rid)
            }
            prev_ep = self._diag_last_closed_ep.get(rid)
            toks_since_resume = None
            steps_since_resume = None
            if prev_ep is not None and prev_ep.get("resume_sched_step") is not None:
                steps_since_resume = self._diag_steps - prev_ep["resume_sched_step"]
                toks_since_resume = max(
                    0,
                    int(request.num_output_tokens)
                    - int(prev_ep.get("out_toks_at_resume", 0)),
                )
            ep: dict[str, Any] = {
                "req_id": rid,
                "preempt_idx": int(request.num_preemptions) + 1,
                "preempt_step": self._diag_steps,
                "T0_preempt_ns": now_ns,
                "prompt_len": int(request.num_prompt_tokens),
                "C_before": int(request.num_computed_tokens),
                "num_tokens_before": int(request.num_tokens),
                "out_toks_before": int(request.num_output_tokens),
                "pre_existing_job_ids": sorted(pre_existing_jids),
                "spill_jobs_at_preempt": [],
                "preempt_spill_job_ids": [],
                "T7_store_visible_ns": None,
                "T7_store_visible_step": None,
                "defer_calls_by_cause": {},
                "defer_blocker_combos": {},
                "stale_output_pending_steps": 0,
                "first_defer_step": None,
                "first_defer_cause": None,
                "first_defer_blockers": None,
                "blocking_jobs_sample": None,
                "line_jumps_by_cause": {},
                "line_jump_blocks_by_cause": {},
                "T8_lookup_eligible_ns": None,
                "lookup_eligible_step": None,
                "lookup_local_hit": None,
                "lookup_ext_hit": None,
                "lookup_load_async": None,
                "exact_alloc_failures": 0,
                "first_alloc_fail_step": None,
                "first_alloc_fail_avail_blocks": None,
                "T9_alloc_succeed_ns": None,
                "alloc_succeed_step": None,
                "alloc_blocks_consumed": None,
                "alloc_free_before": None,
                "load_planned_ns": None,
                "load_planned_step": None,
                "load_start_tok": None,
                "load_ext_tokens": 0,
                "load_decode_tokens": 0,
                "load_completed_decode_tokens": 0,
                "load_failed": False,
                "load_is_async": None,
                "kv_ready_ns": None,
                "kv_ready_step": None,
                "resume_sched_ns": None,
                "resume_sched_step": None,
                "H_resume": None,
                "R_total": None,
                "R_prompt": None,
                "R_decode": None,
                "out_toks_at_resume": None,
                "T10_first_valid_tok_ns": None,
                "first_valid_tok_step": None,
                "close_reason": None,
                "steps_since_prev_resume": steps_since_resume,
                "toks_since_prev_resume": toks_since_resume,
                "aborted_by_repreempt": False,
                "events_truncated": False,
                "events": [],
            }
            if rid in self._diag_open_ep:
                self._diag_open_ep[rid]["aborted_by_repreempt"] = True
                self._diag_open_ep[rid]["close_reason"] = "aborted_by_repreempt"
                self._append_ep_event(self._diag_open_ep[rid], "aborted_by_repreempt")
            self._append_ep_event(
                ep,
                "preempted",
                C_before=ep["C_before"],
                out_toks=ep["out_toks_before"],
                free_blocks=self._diag_free_blocks(),
            )
            self._diag_episodes.append(ep)
            self._diag_open_ep[rid] = ep
        super()._preempt_request(request, *args, **kwargs)

    def schedule(self, *args, **kwargs) -> SchedulerOutput:
        if not self._diag_active:
            return super().schedule(*args, **kwargs)

        self._diag_steps += 1
        now_pre_ns = time.monotonic_ns()

        self._step_waiting_rank = {
            r.request_id: idx for idx, r in enumerate(self.waiting)
        }
        self._step_deferred_victims = {}
        self._record_store_visibility(now_pre_ns, "pre_schedule")

        for rid, ep in self._diag_open_ep.items():
            req_obj = self.requests.get(rid)
            if (
                req_obj is not None
                and ep["T8_lookup_eligible_ns"] is None
                and getattr(req_obj, "num_stale_output_tokens", 0) > 0
                and not getattr(req_obj, "drop_stale_output", False)
            ):
                self._diag_stale_output_pending_steps += 1
                ep["stale_output_pending_steps"] += 1

        pre_comp = {
            rid: int(req.num_computed_tokens) for rid, req in self.requests.items()
        }
        pre_prompt = {
            rid: int(req.num_prompt_tokens) for rid, req in self.requests.items()
        }
        pre_num_toks = {rid: int(req.num_tokens) for rid, req in self.requests.items()}

        out = super().schedule(*args, **kwargs)
        now_post_ns = time.monotonic_ns()

        for rid, ep in self._diag_open_ep.items():
            if ep["preempt_step"] == self._diag_steps and not ep["spill_jobs_at_preempt"]:
                jobs_now = self._get_req_transfer_jobs_info(rid)
                pre_existing = set(ep["pre_existing_job_ids"])
                preempt_jobs = [
                    j
                    for j in jobs_now
                    if (
                        j.get("trigger") == "on_preemption"
                        or (j["job_id"] not in pre_existing and j.get("is_store"))
                    )
                ]
                if jobs_now:
                    ep["spill_jobs_at_preempt"] = jobs_now
                if preempt_jobs:
                    ep["preempt_spill_job_ids"] = [j["job_id"] for j in preempt_jobs]
                    for j in preempt_jobs:
                        self._diag_job_timeline[j["job_id"]] = {
                            "job_id": j["job_id"],
                            "req_id": rid,
                            "preempt_idx": ep["preempt_idx"],
                            "trigger": j.get("trigger"),
                            "num_keys": j.get("num_keys", 0),
                            "preempt_step": self._diag_steps,
                            "T0_preempt_ns": ep["T0_preempt_ns"],
                            "T7_sched_visible_ns": None,
                            "T7_step": None,
                            "T7_where": None,
                        }
                    self._append_ep_event(ep, "spill_jobs_created", jobs=preempt_jobs)

        cur_kv_ids = set(getattr(self, "_kv_transfer_req_ids", ()))
        for rid in self._diag_prev_kv_transfer_ids - cur_kv_ids:
            ep = self._diag_open_ep.get(rid)
            if ep is not None and ep["kv_ready_ns"] is None:
                ep["kv_ready_ns"] = now_pre_ns
                ep["kv_ready_step"] = self._diag_steps
                self._append_ep_event(ep, "scheduler_visible_load_completion")
        self._diag_prev_kv_transfer_ids = cur_kv_ids

        self._diag_sum_running += len(self.running)
        self._diag_sum_waiting += len(self.waiting)
        self._diag_sum_kv_transfer += len(cur_kv_ids)
        self._diag_sum_deferred_loads += len(getattr(self, "deferred_loads", ()))

        new_req_map = {nr.req_id: nr for nr in out.scheduled_new_reqs}
        for rid, nr in new_req_map.items():
            ep = self._diag_open_ep.get(rid)
            if ep is not None and ep["resume_sched_ns"] is None:
                H = int(nr.num_computed_tokens)
                C = ep["C_before"]
                P = ep["prompt_len"]
                ep["resume_sched_ns"] = now_post_ns
                ep["resume_sched_step"] = self._diag_steps
                ep["H_resume"] = H
                ep["R_total"] = max(0, C - H)
                ep["R_prompt"] = max(0, min(P, C) - H)
                ep["R_decode"] = max(0, C - max(P, H))
                req_obj = self.requests.get(rid)
                ep["out_toks_at_resume"] = (
                    int(req_obj.num_output_tokens) if req_obj else ep["out_toks_before"]
                )
                self._append_ep_event(
                    ep,
                    "resumed_into_running",
                    H=H,
                    R_total=ep["R_total"],
                    R_decode=ep["R_decode"],
                    out_toks_at_resume=ep["out_toks_at_resume"],
                )

        for rid, n_sched in out.num_scheduled_tokens.items():
            if rid.startswith("__warmup"):
                continue
            n_sched_i = int(n_sched)
            self._diag_total_scheduled_tokens += n_sched_i
            start = (
                int(new_req_map[rid].num_computed_tokens)
                if rid in new_req_map
                else pre_comp.get(rid, 0)
            )
            end = start + n_sched_i
            p_len = pre_prompt.get(rid, 0)
            nt = pre_num_toks.get(rid, end)
            if end < nt or n_sched_i > 1:
                self._diag_ctx_scheduled_tokens += n_sched_i
            else:
                self._diag_gen_scheduled_tokens += n_sched_i

            prev_max = self._diag_max_pos_computed.get(rid, 0)
            if start < prev_max:
                re_end = min(end, prev_max)
                re_tot = max(0, re_end - start)
                self._diag_reexecuted_tokens += re_tot
                self._diag_reexecuted_prompt_tokens += max(
                    0, min(re_end, p_len) - start
                )
                self._diag_reexecuted_decode_tokens += max(
                    0, re_end - max(start, p_len)
                )
            if end > prev_max:
                self._diag_max_pos_computed[rid] = end

        self._diag_mutation_seq += 1
        self._maybe_flush_on_idle(phase="post_schedule")
        return out

    def update_from_output(self, *args, **kwargs):
        sched_out = args[0] if len(args) >= 1 else kwargs.get("scheduler_output")
        runner_out = args[1] if len(args) >= 2 else kwargs.get("model_runner_output")

        # Capture kv_connector_output signals BEFORE super().update_from_output mutates/drains them
        finished_recving: set[str] = set()
        failed_recving: set[str] = set()
        failed_sync_recving: set[str] = set()
        invalid_blocks: set[int] = set()
        step_failed_jids: set[int] = set()
        step_fatal_jids: set[int] = set()
        if self._diag_active and runner_out is not None:
            kco = getattr(runner_out, "kv_connector_output", None)
            if kco is not None:
                finished_recving = set(getattr(kco, "finished_recving", None) or ())
                failed_recving = set(getattr(kco, "failed_recving", None) or ())
                failed_sync_recving = set(getattr(kco, "failed_sync_recving", None) or ())
                invalid_blocks = set(getattr(kco, "invalid_block_ids", None) or ())
                wm = getattr(kco, "kv_connector_worker_meta", None)
                if wm is not None:
                    # Astra R36 P0-3: offloading/common.py uses failed_jobs/fatal_jobs sets of int job IDs
                    for jid in getattr(wm, "failed_jobs", None) or ():
                        step_failed_jids.add(int(jid))
                    for jid in getattr(wm, "fatal_jobs", None) or ():
                        step_fatal_jids.add(int(jid))
                    # Backward compat for object-based completed_jobs mocks
                    cj_raw = getattr(wm, "completed_jobs", None)
                    if isinstance(cj_raw, (list, tuple, set)):
                        for cj in cj_raw:
                            if hasattr(cj, "success") and not cj.success:
                                step_failed_jids.add(int(getattr(cj, "job_id", -1)))

        res = super().update_from_output(*args, **kwargs)
        if not self._diag_active:
            return res

        now_ns = time.monotonic_ns()
        if step_failed_jids:
            self._diag_failed_worker_job_ids.update(step_failed_jids)
            self._diag_failed_worker_jobs = len(self._diag_failed_worker_job_ids)
            self._diag_mutation_seq += 1
        if step_fatal_jids:
            self._diag_fatal_worker_job_ids.update(step_fatal_jids)
            self._diag_mutation_seq += 1
        self._record_store_visibility(now_ns, "post_output")

        if invalid_blocks:
            self._diag_invalid_block_events += 1
            self._diag_mutation_seq += 1

        # Credit completed H2D loads ONLY when cleanly finished with zero load errors / invalid blocks
        for rid in finished_recving:
            pend = self._diag_pending_h2d_by_req.get(rid)
            if not pend:
                continue
            item = pend.pop(0)
            if not pend:
                self._diag_pending_h2d_by_req.pop(rid, None)
            self._diag_mutation_seq += 1
            if rid in failed_recving or invalid_blocks:
                self._diag_failed_load_events += 1
                ep = self._diag_open_ep.get(rid)
                if ep is not None:
                    ep["load_failed"] = True
                    self._append_ep_event(ep, "load_failed_or_invalid_blocks")
            else:
                self._diag_completed_prompt_h2d_tokens_total += item["prompt_toks"]
                self._diag_completed_decode_h2d_tokens_total += item["decode_toks"]
                ep = self._diag_open_ep.get(rid)
                if ep is not None:
                    ep["load_completed_decode_tokens"] += item["decode_toks"]
                    if ep["kv_ready_ns"] is None:
                        ep["kv_ready_ns"] = now_ns
                        ep["kv_ready_step"] = self._diag_steps

        # Sync loads complete on the scheduled step rather than via finished_recving
        sched_toks_map = getattr(sched_out, "num_scheduled_tokens", None) or {}
        for rid in list(self._diag_pending_h2d_by_req.keys()):
            if rid not in sched_toks_map:
                continue
            pend = self._diag_pending_h2d_by_req[rid]
            remaining = []
            for item in pend:
                if item["is_async"]:
                    remaining.append(item)
                    continue
                self._diag_mutation_seq += 1
                if rid in failed_sync_recving or invalid_blocks:
                    self._diag_failed_load_events += 1
                    ep = self._diag_open_ep.get(rid)
                    if ep is not None:
                        ep["load_failed"] = True
                else:
                    self._diag_completed_prompt_h2d_tokens_total += item["prompt_toks"]
                    self._diag_completed_decode_h2d_tokens_total += item["decode_toks"]
                    ep = self._diag_open_ep.get(rid)
                    if ep is not None:
                        ep["load_completed_decode_tokens"] += item["decode_toks"]
            if remaining:
                self._diag_pending_h2d_by_req[rid] = remaining
            else:
                self._diag_pending_h2d_by_req.pop(rid, None)

        # Extract actually emitted tokens & finish reasons from EngineCoreOutputs return value (P1-12)
        emitted_new_toks: dict[str, int] = {}
        emitted_finish: dict[str, Any] = {}
        has_structured_outputs = False
        if isinstance(res, dict):
            for eco in res.values():
                outs = getattr(eco, "outputs", None)
                if outs is None:
                    continue
                has_structured_outputs = True
                for o in outs:
                    o_rid = getattr(o, "request_id", None)
                    if o_rid is None:
                        continue
                    nt = len(getattr(o, "new_token_ids", None) or ())
                    if nt > 0:
                        emitted_new_toks[o_rid] = emitted_new_toks.get(o_rid, 0) + nt
                        if not str(o_rid).startswith("__warmup"):
                            self._diag_emitted_output_tokens += nt
                            self._diag_mutation_seq += 1
                    fr = getattr(o, "finish_reason", None)
                    if fr is not None:
                        emitted_finish[o_rid] = str(fr)
                        if not str(o_rid).startswith("__warmup"):
                            self._diag_finished_req_ids.add(str(o_rid))
                            self._diag_mutation_seq += 1

        for rid, ep in list(self._diag_open_ep.items()):
            if (
                ep["resume_sched_ns"] is not None
                and ep["T10_first_valid_tok_ns"] is None
            ):
                req_obj = self.requests.get(rid)
                cur_out = int(req_obj.num_output_tokens) if req_obj is not None else None
                base_out = (
                    int(ep["out_toks_at_resume"])
                    if ep["out_toks_at_resume"] is not None
                    else int(ep["out_toks_before"])
                )
                step_emitted = emitted_new_toks.get(rid, 0)
                if has_structured_outputs:
                    produced_post_resume_tok = (step_emitted > 0) and (
                        cur_out is None or cur_out > base_out
                    )
                else:
                    produced_post_resume_tok = cur_out is not None and cur_out > base_out

                if produced_post_resume_tok:
                    ep["T10_first_valid_tok_ns"] = now_ns
                    ep["first_valid_tok_step"] = self._diag_steps
                    ep["close_reason"] = "first_valid_token_emitted"
                    self._append_ep_event(
                        ep,
                        "first_valid_token_emitted",
                        new_out_toks=cur_out,
                        emitted_this_step=step_emitted,
                    )
                    self._diag_last_closed_ep[rid] = ep
                    self._diag_open_ep.pop(rid, None)
                elif rid in emitted_finish or req_obj is None or (
                    hasattr(req_obj, "is_finished") and req_obj.is_finished()
                ):
                    reason = emitted_finish.get(rid, "disappeared_or_finished")
                    ep["close_reason"] = f"closed_without_post_resume_token:{reason}"
                    self._append_ep_event(
                        ep, "closed_without_post_resume_token", reason=reason
                    )
                    self._diag_last_closed_ep[rid] = ep
                    self._diag_open_ep.pop(rid, None)
        self._maybe_flush_on_idle(phase="post_output")
        return res

    def _flush_diag(self, *, final: bool = True, flush_phase: str = "shutdown") -> None:
        if not self._diag_out or not self._diag_active:
            return

        d_store_vis: list[float] = []
        d_admission: list[float] = []
        d_reload: list[float] = []
        d_resume_tok: list[float] = []
        d_total: list[float] = []
        ep_summaries: list[dict[str, Any]] = []

        r_tot_sum = 0
        r_prompt_sum = 0
        r_decode_sum = 0
        preempt_store_blocked_eps = 0
        preempt_store_jumped_eps = 0
        any_jumped_eps = 0
        alloc_fail_eps = 0
        h2d_eps = 0
        decode_h2d_eps = 0
        incomplete_reload_eps = 0
        closed_t10_eps = 0
        incomplete_t10_eps = 0

        for ep in self._diag_episodes:
            t0 = ep["T0_preempt_ns"]
            t7 = ep["T7_store_visible_ns"]
            t8 = ep["T8_lookup_eligible_ns"]
            t9 = ep["T9_alloc_succeed_ns"]
            t_ready = ep["kv_ready_ns"]
            t_res = ep["resume_sched_ns"]
            t10 = ep["T10_first_valid_tok_ns"]

            m_vis = (t7 - t0) / 1e6 if t7 is not None else None
            t_adm_start = t8 if t8 is not None else t7
            m_adm = (
                (t9 - t_adm_start) / 1e6
                if (t_adm_start is not None and t9 is not None and t9 >= t_adm_start)
                else None
            )
            has_h2d = ep["load_planned_ns"] is not None
            t_h2d_end = t_ready if t_ready is not None else t_res
            m_rel: float | None
            if has_h2d:
                h2d_eps += 1
                if t9 is not None and t_h2d_end is not None and t_h2d_end >= t9:
                    m_rel = (t_h2d_end - t9) / 1e6
                    d_reload.append(m_rel)
                else:
                    m_rel = None
                    incomplete_reload_eps += 1
            else:
                m_rel = 0.0

            t_res_start = t_ready if (has_h2d and t_ready is not None) else (t_res or t9)
            m_tok = (
                (t10 - t_res_start) / 1e6
                if (t_res_start is not None and t10 is not None and t10 >= t_res_start)
                else None
            )
            m_tot = (t10 - t0) / 1e6 if t10 is not None else None

            if m_vis is not None:
                d_store_vis.append(m_vis)
            if m_adm is not None:
                d_admission.append(m_adm)
            if ep["load_decode_tokens"] > 0:
                decode_h2d_eps += 1
            if m_tok is not None:
                d_resume_tok.append(m_tok)
            if m_tot is not None:
                d_total.append(m_tot)
                closed_t10_eps += 1
            else:
                incomplete_t10_eps += 1

            ps_blocked = ep["defer_calls_by_cause"].get(DEFER_PREEMPTION_STORE, 0)
            ps_jumps = ep["line_jumps_by_cause"].get(DEFER_PREEMPTION_STORE, 0)
            tot_jumps = sum(ep["line_jumps_by_cause"].values())
            if ps_blocked > 0:
                preempt_store_blocked_eps += 1
            if ps_jumps > 0:
                preempt_store_jumped_eps += 1
            if tot_jumps > 0:
                any_jumped_eps += 1
            if ep["exact_alloc_failures"] > 0:
                alloc_fail_eps += 1
            if ep["R_total"] is not None:
                r_tot_sum += ep["R_total"]
                r_prompt_sum += ep["R_prompt"]
                r_decode_sum += ep["R_decode"]

            ep_summaries.append(
                {
                    "req_id": ep["req_id"],
                    "preempt_idx": ep["preempt_idx"],
                    "preempt_step": ep["preempt_step"],
                    "T0_preempt_ns": t0,
                    "T7_store_visible_ns": t7,
                    "T8_lookup_eligible_ns": t8,
                    "T9_alloc_succeed_ns": t9,
                    "kv_ready_scheduler_visible_ns": t_ready,
                    "T10_first_valid_tok_ns": t10,
                    "close_reason": ep["close_reason"] or "open_at_shutdown",
                    "prompt_len": ep["prompt_len"],
                    "C_before": ep["C_before"],
                    "H_resume": ep["H_resume"],
                    "R_total": ep["R_total"],
                    "R_prompt": ep["R_prompt"],
                    "R_decode": ep["R_decode"],
                    "preempt_spill_job_ids": ep["preempt_spill_job_ids"],
                    "defer_calls_by_cause": ep["defer_calls_by_cause"],
                    "defer_blocker_combos": ep["defer_blocker_combos"],
                    "stale_output_pending_steps": ep["stale_output_pending_steps"],
                    "line_jumps_by_cause": ep["line_jumps_by_cause"],
                    "line_jump_blocks_by_cause": ep["line_jump_blocks_by_cause"],
                    "exact_alloc_failures": ep["exact_alloc_failures"],
                    "first_alloc_fail_avail_blocks": ep["first_alloc_fail_avail_blocks"],
                    "load_planned_ns": ep["load_planned_ns"],
                    "load_is_async": ep["load_is_async"],
                    "resume_sched_ns": ep["resume_sched_ns"],
                    "load_ext_tokens": ep["load_ext_tokens"],
                    "load_decode_tokens": ep["load_decode_tokens"],
                    "load_completed_decode_tokens": ep["load_completed_decode_tokens"],
                    "load_failed": ep["load_failed"],
                    "aborted_by_repreempt": ep["aborted_by_repreempt"],
                    "events_truncated": bool(ep.get("events_truncated", False)),
                    "store_visibility_ms": round(m_vis, 3) if m_vis is not None else None,
                    "admission_delay_ms": round(m_adm, 3) if m_adm is not None else None,
                    "reload_delay_ms": round(m_rel, 3) if m_rel is not None else None,
                    "resume_to_first_tok_ms": round(m_tok, 3) if m_tok is not None else None,
                    "total_recovery_ms": round(m_tot, 3) if m_tot is not None else None,
                    "events": ep["events"],
                }
            )

        sched_policy = getattr(getattr(self, "scheduler_config", None), "policy", None)
        events_trunc_cnt = sum(1 for e in ep_summaries if e.get("events_truncated"))
        payload = {
            "run_id": self._diag_run_id,
            "attempt_id": self._diag_attempt_id,
            "mode": self._diag_mode,
            "trace_sha256": self._diag_trace_sha256,
            "diag_script_sha256": self._diag_script_sha256,
            "scheduler_cls": type(self).__name__,
            "scheduling_policy": str(sched_policy),
            "flush_phase": flush_phase,
            "diag_complete_idle": self._is_truly_idle(),
            "finished_reqs_observed": len(self._diag_finished_req_ids),
            "emitted_output_tokens_observed": self._diag_emitted_output_tokens,
            "open_episodes_at_flush": len(self._diag_open_ep),
            "events_truncated_episodes": events_trunc_cnt,
            "wall_start_unix": round(self._diag_wall_start_unix, 3),
            "wall_end_unix": round(time.time(), 3),
            "bench_start_ns": self._diag_bench_start_ns,
            "bench_end_ns": time.monotonic_ns(),
            "steps": self._diag_steps,
            "timing_semantics_note": (
                "kv_ready_scheduler_visible_ns measures scheduler-visible load completion on the "
                "subsequent step, not exact GPU DMA kernel completion; R_total=C_before-H_resume "
                "is estimated recompute span on resume; reexecuted_tokens_interval is high-watermark "
                "re-scheduled token span; line_jumps reflect observable waiting-queue admissions; "
                "job_timeline covers preemption-associated spill jobs only."
            ),
            "avg_running_reqs": round(
                self._diag_sum_running / max(1, self._diag_steps), 2
            ),
            "avg_waiting_reqs": round(
                self._diag_sum_waiting / max(1, self._diag_steps), 2
            ),
            "avg_waiting_for_remote_kvs": round(
                self._diag_sum_kv_transfer / max(1, self._diag_steps), 3
            ),
            "avg_deferred_loads": round(
                self._diag_sum_deferred_loads / max(1, self._diag_steps), 3
            ),
            "total_scheduled_tokens": self._diag_total_scheduled_tokens,
            "ctx_scheduled_tokens": self._diag_ctx_scheduled_tokens,
            "gen_scheduled_tokens": self._diag_gen_scheduled_tokens,
            "prompt_h2d_tokens_total": self._diag_prompt_h2d_tokens_total,
            "decode_h2d_tokens_total": self._diag_decode_h2d_tokens_total,
            "completed_prompt_h2d_tokens_total": self._diag_completed_prompt_h2d_tokens_total,
            "completed_decode_h2d_tokens_total": self._diag_completed_decode_h2d_tokens_total,
            "failed_load_events": self._diag_failed_load_events,
            "invalid_block_events": self._diag_invalid_block_events,
            "failed_worker_jobs": len(self._diag_failed_worker_job_ids),
            "fatal_worker_jobs": len(self._diag_fatal_worker_job_ids),
            "failed_worker_job_ids": sorted(self._diag_failed_worker_job_ids),
            "fatal_worker_job_ids": sorted(self._diag_fatal_worker_job_ids),
            "reexecuted_tokens_interval": {
                "total": self._diag_reexecuted_tokens,
                "prompt": self._diag_reexecuted_prompt_tokens,
                "decode": self._diag_reexecuted_decode_tokens,
            },
            "episode_recompute_tokens": {
                "episodes": len(self._diag_episodes),
                "closed_t10_episodes": closed_t10_eps,
                "incomplete_t10_episodes": incomplete_t10_eps,
                "incomplete_reload_episodes": incomplete_reload_eps,
                "preemption_store_blocked_episodes": preempt_store_blocked_eps,
                "preemption_store_line_jumped_episodes": preempt_store_jumped_eps,
                "any_line_jumped_episodes": any_jumped_eps,
                "alloc_fail_episodes": alloc_fail_eps,
                "h2d_episodes": h2d_eps,
                "decode_h2d_episodes": decode_h2d_eps,
                "R_total": r_tot_sum,
                "R_prompt": r_prompt_sum,
                "R_decode": r_decode_sum,
            },
            "forensic_totals": {
                "defer_calls_by_cause": {
                    c: int(self._diag_defer_calls.get(c, 0))
                    for c in CONFIRMED_DEFER_CAUSES
                },
                "defer_steps_by_cause": {
                    c: len(self._diag_defer_steps[c]) for c in CONFIRMED_DEFER_CAUSES
                },
                "defer_blocker_combos": dict(
                    sorted(self._diag_blocker_combo_calls.items())
                ),
                "stale_output_pending_steps_sampled": self._diag_stale_output_pending_steps,
                "exact_alloc_fail_calls": self._diag_exact_alloc_fail_calls,
                "line_jump_pair_events_by_cause": {
                    c: int(self._diag_line_jump_pairs_by_cause.get(c, 0))
                    for c in CONFIRMED_DEFER_CAUSES
                },
                "line_jump_pair_blocks_by_cause": {
                    c: int(self._diag_line_jump_pair_blocks_by_cause.get(c, 0))
                    for c in CONFIRMED_DEFER_CAUSES
                },
                "deduped_line_jump_allocations_all": len(
                    self._diag_deduped_jump_allocs_all
                ),
                "deduped_line_jump_blocks_all": sum(
                    self._diag_deduped_jump_allocs_all.values()
                ),
                "deduped_line_jump_allocations_by_cause": {
                    c: len(self._diag_deduped_jump_allocs_by_cause[c])
                    for c in CONFIRMED_DEFER_CAUSES
                },
                "deduped_line_jump_blocks_by_cause": {
                    c: sum(self._diag_deduped_jump_allocs_by_cause[c].values())
                    for c in CONFIRMED_DEFER_CAUSES
                },
                "zero_block_jump_events_excluded": self._diag_zero_block_jump_events,
            },
            "recovery_stages_ms": {
                "store_visibility_ms": _summarize(d_store_vis),
                "admission_delay_ms": _summarize(d_admission),
                "reload_delay_ms": _summarize(d_reload),
                "resume_to_first_tok_ms": _summarize(d_resume_tok),
                "total_recovery_ms": _summarize(d_total),
            },
            "job_timeline": sorted(
                self._diag_job_timeline.values(), key=lambda x: x["job_id"]
            ),
            "episodes": ep_summaries,
        }
        out_p = Path(self._diag_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out_p)
        if final:
            self._diag_active = False

    def shutdown(self) -> None:
        try:
            self._flush_diag(final=True, flush_phase="shutdown")
        finally:
            super().shutdown()


class InstrumentedScheduler(_H20DiagMixin, Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_diag()


class InstrumentedAsyncScheduler(_H20DiagMixin, AsyncScheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_diag()
