"""Out-of-tree instrumented vLLM V1 schedulers for forensic preemption-recovery diagnosis.

any scheduling decision or adding CUDA synchronization:
1. Exact pending-job inspection inside get_num_new_matched_tokens(): records job IDs,
   is_store/is_sync_load, and trigger (on_compute vs on_preemption), separating true
   spill-blocked deferrals from async-lookup deferrals.
2. Exact store-completion visibility timestamp (when the preemption spill job ID
   leaves req_status.transfer_jobs) vs load planning (update_state_after_alloc) vs
   load completion (exit WAITING_FOR_REMOTE_KVS).
3. Exact queue-order + allocate_slots() instrumentation: snapshots waiting queue order
   before each step, wraps kv_cache_manager.allocate_slots() to record free blocks
   before/after, exact allocation failures (with required vs available blocks), and
   TRUE line-jumps (only requests S strictly BEHIND deferred victim R in waiting that
   succeeded in allocate_slots() on a step where R was deferred).
4. Direct observation of allocate_slots() returning None for R (no heuristic inference).
5. Direct observation inside update_from_output() of the first real valid new output
   token emitted after resume (when request.num_output_tokens increases past
   out_toks_before), plus full chronological step-by-step event log per episode!
"""

from __future__ import annotations

import atexit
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


def _pctl(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _summarize(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "count": len(vals),
        "mean": round(statistics.mean(vals), 2),
        "p50": round(_pctl(vals, 50), 2),
        "p95": round(_pctl(vals, 95), 2),
        "max": round(max(vals), 2),
    }


class _DiagMixin:
    def _init_diag(self) -> None:
        self._diag_out = os.environ.get("STAGE2_DIAG_OUT", "")
        self._diag_active = False
        self._diag_reset_state()
        self._install_hooks()
        atexit.register(self._flush_diag)

    def _diag_reset_state(self) -> None:
        self._diag_steps = 0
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

        # Forensic counters
        self._diag_spill_blocked_calls = 0
        self._diag_spill_blocked_steps_set: set[int] = set()
        self._diag_other_none_lookup_calls = 0
        self._diag_exact_alloc_fail_calls = 0
        self._diag_true_line_jump_events = 0
        self._diag_true_line_jump_blocks_consumed = 0

        self._diag_episodes: list[dict[str, Any]] = []
        self._diag_open_ep: dict[str, dict[str, Any]] = {}
        self._diag_last_closed_ep: dict[str, dict[str, Any]] = {}
        self._diag_prev_kv_transfer_ids: set[str] = set()
        self._diag_chunk_load_counts: Counter[tuple[str, int]] = Counter()
        self._diag_decode_h2d_tokens_total = 0
        self._diag_prompt_h2d_tokens_total = 0

        # Per-step transient state (reset at start of every schedule())
        self._step_waiting_rank: dict[str, int] = {}
        self._step_deferred_victims: dict[str, dict[str, Any]] = {}

    def reset_prefix_cache(self, *args, **kwargs):
        res = super().reset_prefix_cache(*args, **kwargs)
        self._diag_reset_state()
        self._diag_active = True
        return res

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
                    "is_sync_load": bool(getattr(js, "is_sync_load", False)) if js else None,
                    "trigger": str(getattr(getattr(js, "trigger", None), "value", None)) if js else None,
                    "num_keys": len(getattr(js, "keys", ())) if js else 0,
                }
            )
        return out

    def _diag_free_blocks(self) -> int:
        return int(self.kv_cache_manager.block_pool.get_num_free_blocks())

    def _append_ep_event(self, ep: dict[str, Any], event: str, **fields: Any) -> None:
        if len(ep["events"]) < 24:
            rec = {"step": self._diag_steps, "t_ms": round((time.perf_counter() - ep["preempt_ts"]) * 1000.0, 2), "event": event}
            rec.update(fields)
            ep["events"].append(rec)

    def _install_hooks(self) -> None:
        sched = self

        # 1. Wrap kv_cache_manager.allocate_slots to observe exact failures & true line-jumps
        kcm = getattr(self, "kv_cache_manager", None)
        if kcm is not None and not getattr(kcm, "_stage2_diag_hooked", False):
            orig_alloc = kcm.allocate_slots

            def wrapped_alloc(request, num_new_tokens, *args, **kwargs):
                if not sched._diag_active:
                    return orig_alloc(request, num_new_tokens, *args, **kwargs)
                rid = request.request_id
                free_before = sched._diag_free_blocks()
                res = orig_alloc(request, num_new_tokens, *args, **kwargs)
                free_after = sched._diag_free_blocks()
                consumed = max(0, free_before - free_after)

                ep = sched._diag_open_ep.get(rid)
                if res is None:
                    if ep is not None and ep["alloc_succeed_ts"] is None:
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
                                num_ext_tokens=int(kwargs.get("num_external_computed_tokens", 0)),
                                reserved_blocks=int(kwargs.get("reserved_blocks", 0)),
                                full_seq_must_fit=bool(kwargs.get("full_sequence_must_fit", False)),
                            )
                else:
                    if ep is not None and ep["alloc_succeed_ts"] is None:
                        ep["alloc_succeed_ts"] = time.perf_counter()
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
                    # Check if this allocation is a TRUE line-jump behind a victim deferred in THIS step!
                    if sched._step_deferred_victims:
                        s_rank = sched._step_waiting_rank.get(rid)
                        if s_rank is not None:
                            for v_rid, v_ep in sched._step_deferred_victims.items():
                                if v_rid == rid:
                                    continue
                                v_rank = sched._step_waiting_rank.get(v_rid)
                                if v_rank is not None and s_rank > v_rank:
                                    v_ep["true_line_jumps"] += 1
                                    v_ep["true_line_jump_blocks"] += consumed
                                    sched._diag_true_line_jump_events += 1
                                    sched._diag_true_line_jump_blocks_consumed += consumed
                                    sched._append_ep_event(
                                        v_ep,
                                        "line_jump_admitted",
                                        jumper_req=rid,
                                        jumper_rank=s_rank,
                                        victim_rank=v_rank,
                                        consumed_blocks=consumed,
                                        free_after=free_after,
                                    )
                return res

            kcm.allocate_slots = wrapped_alloc
            kcm._stage2_diag_hooked = True

        # 2. Wrap connector hooks
        conn = getattr(self, "connector", None)
        if conn is not None and not getattr(conn, "_stage2_diag_hooked", False):
            orig_get_matched = conn.get_num_new_matched_tokens
            orig_update_alloc = conn.update_state_after_alloc

            def wrapped_get_matched(request, num_computed_tokens, *args, **kwargs):
                if not sched._diag_active:
                    return orig_get_matched(request, num_computed_tokens, *args, **kwargs)
                rid = request.request_id
                ep = sched._diag_open_ep.get(rid)
                pending_jobs = sched._get_req_transfer_jobs_info(rid)
                ret = orig_get_matched(request, num_computed_tokens, *args, **kwargs)
                now = time.perf_counter()

                if ret[0] is None:
                    if pending_jobs:
                        sched._diag_spill_blocked_calls += 1
                        sched._diag_spill_blocked_steps_set.add(sched._diag_steps)
                        if ep is not None:
                            ep["spill_blocked_calls"] += 1
                            if ep["first_spill_blocked_step"] is None:
                                ep["first_spill_blocked_step"] = sched._diag_steps
                                ep["blocking_jobs_sample"] = pending_jobs
                                sched._append_ep_event(
                                    ep, "lookup_deferred_spill", pending_jobs=pending_jobs
                                )
                            sched._step_deferred_victims[rid] = ep
                    else:
                        sched._diag_other_none_lookup_calls += 1
                        if ep is not None:
                            ep["other_lookup_none_calls"] += 1
                            sched._step_deferred_victims[rid] = ep
                else:
                    if ep is not None and ep["lookup_eligible_ts"] is None:
                        ep["lookup_eligible_ts"] = now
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

            def wrapped_update_alloc(request, blocks, num_external_computed_tokens, *args, **kwargs):
                if sched._diag_active and num_external_computed_tokens > 0:
                    rid = request.request_id
                    now = time.perf_counter()
                    local_toks = int(request.num_computed_tokens)
                    cs = getattr(conn, "connector_scheduler", None)
                    if cs is not None and rid in getattr(cs, "_req_status", {}):
                        local_toks = int(cs._req_status[rid].num_locally_computed_tokens)
                    start_tok = local_toks
                    end_tok = start_tok + int(num_external_computed_tokens)
                    p_len = int(request.num_prompt_tokens)
                    p_ov = max(0, min(end_tok, p_len) - start_tok)
                    d_ov = max(0, end_tok - max(start_tok, p_len))
                    sched._diag_prompt_h2d_tokens_total += p_ov
                    sched._diag_decode_h2d_tokens_total += d_ov
                    for c_idx in range(start_tok // 64, (end_tok + 63) // 64):
                        sched._diag_chunk_load_counts[(rid, c_idx)] += 1

                    ep = sched._diag_open_ep.get(rid)
                    if ep is not None and ep["load_planned_ts"] is None:
                        ep["load_planned_ts"] = now
                        ep["load_planned_step"] = sched._diag_steps
                        ep["load_start_tok"] = start_tok
                        ep["load_ext_tokens"] = int(num_external_computed_tokens)
                        ep["load_decode_tokens"] = d_ov
                        sched._append_ep_event(
                            ep,
                            "load_planned",
                            start_tok=start_tok,
                            ext_tokens=int(num_external_computed_tokens),
                            decode_tokens=d_ov,
                        )
                return orig_update_alloc(request, blocks, num_external_computed_tokens, *args, **kwargs)

            conn.get_num_new_matched_tokens = wrapped_get_matched
            conn.update_state_after_alloc = wrapped_update_alloc
            conn._stage2_diag_hooked = True

    def _preempt_request(self, request, *args, **kwargs) -> None:
        if self._diag_active and not request.request_id.startswith("__warmup"):
            now = time.perf_counter()
            rid = request.request_id
            prev_ep = self._diag_last_closed_ep.get(rid)
            toks_since_resume = None
            steps_since_resume = None
            if prev_ep is not None and prev_ep.get("resume_sched_step") is not None:
                steps_since_resume = self._diag_steps - prev_ep["resume_sched_step"]
                toks_since_resume = max(
                    0, int(request.num_output_tokens) - int(prev_ep.get("out_toks_at_resume", 0))
                )
            ep = {
                "req_id": rid,
                "preempt_idx": int(request.num_preemptions) + 1,
                "preempt_step": self._diag_steps,
                "preempt_ts": now,
                "prompt_len": int(request.num_prompt_tokens),
                "C_before": int(request.num_computed_tokens),
                "num_tokens_before": int(request.num_tokens),
                "out_toks_before": int(request.num_output_tokens),
                "in_flight_before": int(request.num_in_flight_tokens),
                "placeholders_before": int(request.num_output_placeholders),
                "steps_since_prev_resume": steps_since_resume,
                "toks_since_prev_resume": toks_since_resume,
                "spill_jobs_at_preempt": [],
                "store_visible_ts": None,
                "store_visible_step": None,
                "spill_blocked_calls": 0,
                "other_lookup_none_calls": 0,
                "first_spill_blocked_step": None,
                "blocking_jobs_sample": None,
                "stale_output_skip_steps": 0,
                "true_line_jumps": 0,
                "true_line_jump_blocks": 0,
                "lookup_eligible_ts": None,
                "lookup_eligible_step": None,
                "lookup_local_hit": None,
                "lookup_ext_hit": None,
                "lookup_load_async": None,
                "exact_alloc_failures": 0,
                "first_alloc_fail_step": None,
                "first_alloc_fail_avail_blocks": None,
                "alloc_succeed_ts": None,
                "alloc_succeed_step": None,
                "alloc_blocks_consumed": None,
                "alloc_free_before": None,
                "load_planned_ts": None,
                "load_planned_step": None,
                "load_start_tok": None,
                "load_ext_tokens": 0,
                "load_decode_tokens": 0,
                "kv_ready_ts": None,
                "kv_ready_step": None,
                "resume_sched_ts": None,
                "resume_sched_step": None,
                "H_resume": None,
                "R_total": None,
                "R_prompt": None,
                "R_decode": None,
                "out_toks_at_resume": None,
                "first_valid_tok_ts": None,
                "first_valid_tok_step": None,
                "aborted_by_repreempt": False,
                "events": [],
            }
            if rid in self._diag_open_ep:
                self._diag_open_ep[rid]["aborted_by_repreempt"] = True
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
        now_pre = time.perf_counter()

        # Snapshot waiting queue order BEFORE schedule() for true line-jump detection
        self._step_waiting_rank = {
            r.request_id: idx for idx, r in enumerate(self.waiting)
        }
        self._step_deferred_victims = {}

        # Check store completion visibility on open episodes before scheduling
        for rid, ep in self._diag_open_ep.items():
            if ep["spill_jobs_at_preempt"] and ep["store_visible_ts"] is None:
                cur_jobs = {j["job_id"] for j in self._get_req_transfer_jobs_info(rid)}
                preempt_jids = {j["job_id"] for j in ep["spill_jobs_at_preempt"]}
                if not (cur_jobs & preempt_jids):
                    ep["store_visible_ts"] = now_pre
                    ep["store_visible_step"] = self._diag_steps
                    self._append_ep_event(ep, "spill_completion_visible", spill_jids=sorted(preempt_jids))

            req_obj = self.requests.get(rid)
            if (
                req_obj is not None
                and ep["lookup_eligible_ts"] is None
                and getattr(req_obj, "num_stale_output_tokens", 0) > 0
                and not getattr(req_obj, "drop_stale_output", False)
            ):
                ep["stale_output_skip_steps"] += 1
                self._step_deferred_victims[rid] = ep

        pre_comp: dict[str, int] = {
            rid: int(req.num_computed_tokens) for rid, req in self.requests.items()
        }
        pre_prompt: dict[str, int] = {
            rid: int(req.num_prompt_tokens) for rid, req in self.requests.items()
        }
        pre_num_toks: dict[str, int] = {
            rid: int(req.num_tokens) for rid, req in self.requests.items()
        }

        out = super().schedule(*args, **kwargs)
        now_post = time.perf_counter()

        # Record preemption spill jobs created during this step's build_connector_meta
        for rid, ep in self._diag_open_ep.items():
            if ep["preempt_step"] == self._diag_steps and not ep["spill_jobs_at_preempt"]:
                jobs_now = self._get_req_transfer_jobs_info(rid)
                if jobs_now:
                    ep["spill_jobs_at_preempt"] = jobs_now
                    self._append_ep_event(ep, "spill_jobs_created", jobs=jobs_now)

        # Track KV transfer completion (exit WAITING_FOR_REMOTE_KVS)
        cur_kv_ids = set(getattr(self, "_kv_transfer_req_ids", ()))
        finished_kv_ids = self._diag_prev_kv_transfer_ids - cur_kv_ids
        for rid in finished_kv_ids:
            ep = self._diag_open_ep.get(rid)
            if ep is not None and ep["kv_ready_ts"] is None:
                ep["kv_ready_ts"] = now_pre
                ep["kv_ready_step"] = self._diag_steps
                self._append_ep_event(ep, "load_completion_visible")
        self._diag_prev_kv_transfer_ids = cur_kv_ids

        self._diag_sum_running += len(self.running)
        self._diag_sum_waiting += len(self.waiting)
        self._diag_sum_kv_transfer += len(cur_kv_ids)
        self._diag_sum_deferred_loads += len(getattr(self, "deferred_loads", ()))

        new_req_map = {nr.req_id: nr for nr in out.scheduled_new_reqs}
        for rid, nr in new_req_map.items():
            ep = self._diag_open_ep.get(rid)
            if ep is not None and ep["resume_sched_ts"] is None:
                H = int(nr.num_computed_tokens)
                C = ep["C_before"]
                P = ep["prompt_len"]
                ep["resume_sched_ts"] = now_post
                ep["resume_sched_step"] = self._diag_steps
                ep["H_resume"] = H
                ep["R_total"] = max(0, C - H)
                ep["R_prompt"] = max(0, min(P, C) - H)
                ep["R_decode"] = max(0, C - max(P, H))
                req_obj = self.requests.get(rid)
                ep["out_toks_at_resume"] = int(req_obj.num_output_tokens) if req_obj else 0
                self._append_ep_event(
                    ep, "resumed_into_running", H=H, R_total=ep["R_total"], R_decode=ep["R_decode"]
                )

        # Exact interval re-execution accounting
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
                re_p = max(0, min(re_end, p_len) - start)
                re_d = max(0, re_end - max(start, p_len))
                self._diag_reexecuted_tokens += re_tot
                self._diag_reexecuted_prompt_tokens += re_p
                self._diag_reexecuted_decode_tokens += re_d
            if end > prev_max:
                self._diag_max_pos_computed[rid] = end

        return out

    def update_from_output(self, *args, **kwargs):
        res = super().update_from_output(*args, **kwargs)
        if not self._diag_active:
            return res
        now = time.perf_counter()
        # Check store completion visibility immediately after update_from_output too!
        for rid, ep in list(self._diag_open_ep.items()):
            if ep["spill_jobs_at_preempt"] and ep["store_visible_ts"] is None:
                cur_jobs = {j["job_id"] for j in self._get_req_transfer_jobs_info(rid)}
                preempt_jids = {j["job_id"] for j in ep["spill_jobs_at_preempt"]}
                if not (cur_jobs & preempt_jids):
                    ep["store_visible_ts"] = now
                    ep["store_visible_step"] = self._diag_steps
                    self._append_ep_event(
                        ep, "spill_completion_visible_post_output", spill_jids=sorted(preempt_jids)
                    )
            # First real valid new output token after resume!
            if ep["resume_sched_ts"] is not None and ep["first_valid_tok_ts"] is None:
                req_obj = self.requests.get(rid)
                cur_out = int(req_obj.num_output_tokens) if req_obj is not None else None
                # Also handle request finished on its very first post-resume token (popped from self.requests)
                emitted = (cur_out is None) or (cur_out > ep["out_toks_before"])
                if emitted:
                    ep["first_valid_tok_ts"] = now
                    ep["first_valid_tok_step"] = self._diag_steps
                    self._append_ep_event(ep, "first_valid_token_emitted", new_out_toks=cur_out)
                    self._diag_last_closed_ep[rid] = ep
                    self._diag_open_ep.pop(rid, None)
        return res

    def _flush_diag(self) -> None:
        if not self._diag_out or not self._diag_active:
            return
        self._diag_active = False

        d_store_vis: list[float] = []
        d_admission: list[float] = []
        d_reload: list[float] = []
        d_resume_tok: list[float] = []
        d_total: list[float] = []
        ep_summaries: list[dict[str, Any]] = []

        r_tot_sum = 0
        r_prompt_sum = 0
        r_decode_sum = 0
        spill_blocked_eps = 0
        line_jumped_eps = 0
        alloc_fail_eps = 0
        h2d_eps = 0
        decode_h2d_eps = 0

        for ep in self._diag_episodes:
            t0 = ep["preempt_ts"]
            t_vis = ep["store_visible_ts"]
            t_elig = ep["lookup_eligible_ts"]
            t_alloc = ep["alloc_succeed_ts"]
            t_ready = ep["kv_ready_ts"]
            t_res = ep["resume_sched_ts"]
            t_tok = ep["first_valid_tok_ts"]

            # 1. Store completion visibility (preempt -> spill completion observed)
            m_vis = (t_vis - t0) * 1000.0 if t_vis is not None else None
            # 2. Admission delay (store ready / lookup eligible -> allocate_slots succeeded)
            t_adm_start = t_elig if t_elig is not None else t_vis
            m_adm = (
                (t_alloc - t_adm_start) * 1000.0
                if (t_adm_start is not None and t_alloc is not None and t_alloc >= t_adm_start)
                else None
            )
            # 3. Reload delay (alloc_succeed -> load completion visible; only when async H2D occurred)
            has_h2d = ep["load_planned_ts"] is not None
            t_h2d_end = t_ready if t_ready is not None else t_res
            m_rel = (
                (t_h2d_end - t_alloc) * 1000.0
                if (has_h2d and t_alloc is not None and t_h2d_end is not None and t_h2d_end >= t_alloc)
                else 0.0
            )
            # 4. Resume delay (load ready or alloc_succeed -> first real valid token in update_from_output)
            t_res_start = t_ready if (has_h2d and t_ready is not None) else (t_res or t_alloc)
            m_tok = (
                (t_tok - t_res_start) * 1000.0
                if (t_res_start is not None and t_tok is not None and t_tok >= t_res_start)
                else None
            )
            m_tot = (t_tok - t0) * 1000.0 if t_tok is not None else None

            if m_vis is not None:
                d_store_vis.append(m_vis)
            if m_adm is not None:
                d_admission.append(m_adm)
            if has_h2d:
                d_reload.append(m_rel)
                h2d_eps += 1
            if ep["load_decode_tokens"] > 0:
                decode_h2d_eps += 1
            if m_tok is not None:
                d_resume_tok.append(m_tok)
            if m_tot is not None:
                d_total.append(m_tot)
            if ep["spill_blocked_calls"] > 0:
                spill_blocked_eps += 1
            if ep["true_line_jumps"] > 0:
                line_jumped_eps += 1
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
                    "prompt_len": ep["prompt_len"],
                    "C_before": ep["C_before"],
                    "H_resume": ep["H_resume"],
                    "R_total": ep["R_total"],
                    "R_prompt": ep["R_prompt"],
                    "R_decode": ep["R_decode"],
                    "spill_jobs_count": len(ep["spill_jobs_at_preempt"]),
                    "spill_blocked_calls": ep["spill_blocked_calls"],
                    "stale_output_skip_steps": ep["stale_output_skip_steps"],
                    "true_line_jumps": ep["true_line_jumps"],
                    "true_line_jump_blocks": ep["true_line_jump_blocks"],
                    "exact_alloc_failures": ep["exact_alloc_failures"],
                    "first_alloc_fail_avail_blocks": ep["first_alloc_fail_avail_blocks"],
                    "load_ext_tokens": ep["load_ext_tokens"],
                    "load_decode_tokens": ep["load_decode_tokens"],
                    "steps_since_prev_resume": ep["steps_since_prev_resume"],
                    "toks_since_prev_resume": ep["toks_since_prev_resume"],
                    "aborted_by_repreempt": ep["aborted_by_repreempt"],
                    "store_visibility_ms": round(m_vis, 2) if m_vis is not None else None,
                    "admission_delay_ms": round(m_adm, 2) if m_adm is not None else None,
                    "reload_delay_ms": round(m_rel, 2) if has_h2d else 0.0,
                    "resume_to_first_tok_ms": round(m_tok, 2) if m_tok is not None else None,
                    "total_recovery_ms": round(m_tot, 2) if m_tot is not None else None,
                    "events": ep["events"],
                }
            )

        mult_hist = Counter(self._diag_chunk_load_counts.values())
        repeated_chunks = sum(1 for c in self._diag_chunk_load_counts.values() if c >= 2)
        extra_reload_chunks = sum(c - 1 for c in self._diag_chunk_load_counts.values() if c >= 2)

        payload = {
            "steps": self._diag_steps,
            "avg_running_reqs": round(self._diag_sum_running / max(1, self._diag_steps), 2),
            "avg_waiting_reqs": round(self._diag_sum_waiting / max(1, self._diag_steps), 2),
            "avg_waiting_for_remote_kvs": round(
                self._diag_sum_kv_transfer / max(1, self._diag_steps), 3
            ),
            "avg_deferred_loads": round(
                self._diag_sum_deferred_loads / max(1, self._diag_steps), 3
            ),
            "total_scheduled_tokens": self._diag_total_scheduled_tokens,
            "ctx_scheduled_tokens": self._diag_ctx_scheduled_tokens,
            "gen_scheduled_tokens": self._diag_gen_scheduled_tokens,
            "reexecuted_tokens_interval": {
                "total": self._diag_reexecuted_tokens,
                "prompt": self._diag_reexecuted_prompt_tokens,
                "decode": self._diag_reexecuted_decode_tokens,
            },
            "episode_recompute_tokens": {
                "episodes": len(self._diag_episodes),
                "spill_blocked_episodes": spill_blocked_eps,
                "line_jumped_episodes": line_jumped_eps,
                "alloc_fail_episodes": alloc_fail_eps,
                "h2d_episodes": h2d_eps,
                "decode_h2d_episodes": decode_h2d_eps,
                "R_total": r_tot_sum,
                "R_prompt": r_prompt_sum,
                "R_decode": r_decode_sum,
            },
            "forensic_totals": {
                "spill_blocked_calls": self._diag_spill_blocked_calls,
                "spill_blocked_steps": len(self._diag_spill_blocked_steps_set),
                "other_none_lookup_calls": self._diag_other_none_lookup_calls,
                "exact_alloc_fail_calls": self._diag_exact_alloc_fail_calls,
                "true_line_jump_events": self._diag_true_line_jump_events,
                "true_line_jump_blocks_consumed": self._diag_true_line_jump_blocks_consumed,
                "stale_output_skip_steps_total": sum(
                    ep["stale_output_skip_steps"] for ep in self._diag_episodes
                ),
            },
            "h2d_chunk_multiplicity": {
                "unique_req_chunks_loaded": len(self._diag_chunk_load_counts),
                "total_req_chunk_loads": sum(self._diag_chunk_load_counts.values()),
                "repeated_chunks_ge2": repeated_chunks,
                "extra_repeat_chunk_loads": extra_reload_chunks,
                "prompt_h2d_tokens": self._diag_prompt_h2d_tokens_total,
                "decode_h2d_tokens": self._diag_decode_h2d_tokens_total,
                "histogram": {str(k): v for k, v in sorted(mult_hist.items())},
            },
            "recovery_stages_ms": {
                "store_visibility_ms": _summarize(d_store_vis),
                "admission_delay_ms": _summarize(d_admission),
                "reload_delay_ms": _summarize(d_reload),
                "resume_to_first_tok_ms": _summarize(d_resume_tok),
                "total_recovery_ms": _summarize(d_total),
            },
            "episodes": ep_summaries,
        }
        out_p = Path(self._diag_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2))

    def shutdown(self) -> None:
        try:
            self._flush_diag()
        finally:
            super().shutdown()


class InstrumentedScheduler(_DiagMixin, Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_diag()


class InstrumentedAsyncScheduler(_DiagMixin, AsyncScheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_diag()
