#!/usr/bin/env python3
"""Stage 6: Standalone Event-Level 3-Mode (A/B/D) Preemption Diagnostic on H20-96GB (v4.1).

Closes Astra R33 P0-8 and Astra R36 P0-4, P0-5, P0-6, P1-5.4:
  - Injects VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=30 so 48 GiB pinned CPU teardown finishes
    gracefully alongside idle-flush persistence in h20_diag_scheduler.py.
  - Invalidates any prior stage6_diag_summary.json before starting a new run (never leaves a
    stale verified=true summary on failure).
  - Enforces strict end-to-end reconciliation before setting verified=True:
      * All 3 modes (prompt_only, eager_all, dual_d) exist, pass run integrity & pinning checks,
        and share consistent env_fingerprint, model_revision, num_gpu_blocks, cpu_bytes,
        runner_sha256, diag_script_sha256, and trace_sha256.
      * Valid diag schema (no crashes on null/missing subfields), len(episodes) == ep_count ==
        run["preemptions_total"], zero unexplained open_at_shutdown episodes.
      * Completed H2D tokens == planned H2D tokens AND exact token/byte reconciliation against
        run["resume_stat_logger"] and run["prom_delta"]["vllm:kv_offload_load_bytes"].
      * Zero failed_load_events, invalid_block_events, failed_worker_jobs, and fatal_worker_jobs.
      * Every spill job in job_timeline has T7_sched_visible_ns recorded and failed != True.
      * Reports extra_scheduled_tokens cross-check alongside R_total and reexecuted_tokens_interval.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from run_h20_closed_loop import validate_diag_file
from verify_and_apply_pr79003 import SUITE_VERSION, atomic_write_json, file_sha256

EXPECTED_DIAG_MODES = ("prompt_only", "eager_all", "dual_d")


def _fmt_stage(st: Any) -> str:
    if not isinstance(st, dict):
        return "N/A"
    cnt = st.get("count")
    if not isinstance(cnt, int) or cnt <= 0:
        return "N/A"
    p50 = st.get("p50")
    p95 = st.get("p95")
    mx = st.get("max")
    if not all(isinstance(v, (int, float)) for v in (p50, p95, mx)):
        return f"n={cnt} (incomplete percentiles)"
    return f"n={cnt} p50={p50:.1f}ms p95={p95:.1f}ms max={mx:.1f}ms"


def _validate_recovery_stages(rec_ms: Any, mode: str, errs: list[str]) -> None:
    if not isinstance(rec_ms, dict):
        errs.append(f"{mode}: recovery_stages_ms missing or not dict")
        return
    for k in (
        "store_visibility_ms",
        "admission_delay_ms",
        "reload_delay_ms",
        "resume_to_first_tok_ms",
        "total_recovery_ms",
    ):
        st = rec_ms.get(k)
        if not isinstance(st, dict):
            errs.append(f"{mode}: recovery_stages_ms.{k} missing or not dict")
            continue
        cnt = st.get("count")
        if not isinstance(cnt, int) or cnt < 0:
            errs.append(f"{mode}: recovery_stages_ms.{k}.count invalid ({cnt!r})")
        elif cnt > 0:
            for pk in ("mean", "p50", "p95", "max"):
                if not isinstance(st.get(pk), (int, float)):
                    errs.append(f"{mode}: recovery_stages_ms.{k}.{pk} missing/invalid when count={cnt}")


def summarize_diag_triplet(
    out_dir: Path,
    slot_tag: str,
    trace_path: Path,
    cpu_gib: int,
    *,
    expected_gpu_blocks: int = 0,
    strict: bool = True,
) -> dict[str, Any]:
    trace_stem = trace_path.stem
    errors: list[str] = []
    warnings: list[str] = []

    if not trace_path.is_file():
        errors.append(f"Trace file does not exist: {trace_path}")
        expected_trace_sha = ""
    else:
        expected_trace_sha = file_sha256(trace_path)
    expected_diag_script_sha = file_sha256(SUITE_DIR / "h20_diag_scheduler.py")

    summary: dict[str, Any] = {
        "suite_version": SUITE_VERSION,
        "slot_tag": slot_tag,
        "trace": trace_stem,
        "trace_sha256": expected_trace_sha,
        "diag_script_sha256": expected_diag_script_sha,
        "cpu_gib": cpu_gib,
        "attempt_ids": {},
        "artifact_sha256": {},
        "modes": {},
        "cross_mode_comparisons": {},
        "errors": errors,
        "warnings": warnings,
        "verified": False,
    }
    print("\n============== STAGE 6 EVENT-LEVEL A / B / D DIAGNOSTIC ==============", flush=True)

    ref_sig: dict[str, Any] | None = None

    for mode in EXPECTED_DIAG_MODES:
        run_p = out_dir / f"{slot_tag}_{trace_stem}_c{cpu_gib}G_{mode}.json"
        diag_p = out_dir / f"{slot_tag}_{trace_stem}_c{cpu_gib}G_{mode}.diag.json"
        if not run_p.exists() or not diag_p.exists():
            msg = f"Missing files for {mode}: run={run_p.exists()} ({run_p.name}), diag={diag_p.exists()} ({diag_p.name})"
            print(f"  [MISSING] {msg}", flush=True)
            errors.append(msg)
            continue

        try:
            run_d = json.loads(run_p.read_text(encoding="utf-8"))
            diag_d = json.loads(diag_p.read_text(encoding="utf-8"))
        except Exception as e:
            msg = f"{mode}: JSON parse failure ({e})"
            print(f"  [INVALID] {msg}", flush=True)
            errors.append(msg)
            continue

        if not isinstance(run_d, dict) or not isinstance(diag_d, dict):
            errors.append(f"{mode}: run or diag JSON root is not a dict")
            continue

        summary["artifact_sha256"][f"{mode}_run"] = file_sha256(run_p)
        summary["artifact_sha256"][f"{mode}_diag"] = file_sha256(diag_p)

        integ = run_d.get("integrity")
        if not isinstance(integ, dict) or integ.get("passed") is not True:
            errors.append(f"{mode}: run integrity.passed != True")
            continue
        if integ.get("pinning_warnings_checked_by_parent") is not True or integ.get("pinning_warnings"):
            errors.append(f"{mode}: run pinning verification missing or failed")
            continue

        prov = run_d.get("provenance") if isinstance(run_d.get("provenance"), dict) else {}
        att_id = str(run_d.get("attempt_id") or prov.get("attempt_id") or "")
        summary["attempt_ids"][mode] = att_id
        run_trace_sha = str(prov.get("trace_sha256") or "")
        if expected_trace_sha and run_trace_sha != expected_trace_sha:
            errors.append(f"{mode}: run trace_sha256 != {trace_path.name}")
            continue
        check_trace_sha = expected_trace_sha or run_trace_sha

        actual_blks = prov.get("actual_gpu_blocks")
        if actual_blks is None:
            actual_blks = run_d.get("num_gpu_blocks")
        mode_sig = {
            "env_fingerprint": prov.get("env_fingerprint"),
            "model_revision": run_d.get("model_revision") or prov.get("model_revision"),
            "num_gpu_blocks": actual_blks,
            "cpu_bytes": run_d.get("cpu_bytes"),
            "runner_sha256": (run_d.get("experiment_fingerprint_fields") or {}).get("runner_sha256"),
            "diag_script_sha256": (run_d.get("experiment_fingerprint_fields") or {}).get("diag_script_sha256"),
            "trace_sha256": run_trace_sha,
        }
        if expected_gpu_blocks > 0 and mode_sig["num_gpu_blocks"] != expected_gpu_blocks:
            errors.append(
                f"{mode}: num_gpu_blocks={mode_sig['num_gpu_blocks']} != expected {expected_gpu_blocks}"
            )
        if ref_sig is None:
            ref_sig = mode_sig
        else:
            for k, rv in ref_sig.items():
                if mode_sig.get(k) != rv:
                    errors.append(f"{mode}: cross-mode mismatch on {k}: {mode_sig.get(k)!r} != {rv!r}")

        d_errs = validate_diag_file(
            diag_p,
            expected_attempt_id=att_id,
            expected_mode=mode,
            expected_trace_sha=check_trace_sha,
            expected_diag_script_sha=expected_diag_script_sha,
            run_wall_start_unix=run_d.get("wall_start_unix"),
            run_wall_end_unix=run_d.get("wall_end_unix"),
        )
        if d_errs:
            for de in d_errs:
                errors.append(f"{mode}: {de}")
            print(f"  [INVALID DIAG] {mode}: {'; '.join(d_errs)}", flush=True)
            continue

        # Strict structural & reconciliation checks (Astra R36 P0-4 & P0-5)
        mode_errs: list[str] = []
        ep_rec = diag_d.get("episode_recompute_tokens")
        reex = diag_d.get("reexecuted_tokens_interval")
        for_tot = diag_d.get("forensic_totals")
        rec_ms = diag_d.get("recovery_stages_ms")
        episodes = diag_d.get("episodes")
        job_timeline = diag_d.get("job_timeline")

        if not isinstance(ep_rec, dict):
            mode_errs.append(f"{mode}: episode_recompute_tokens missing or not dict")
            ep_rec = {}
        if not isinstance(reex, dict):
            mode_errs.append(f"{mode}: reexecuted_tokens_interval missing or not dict")
            reex = {}
        if not isinstance(for_tot, dict):
            mode_errs.append(f"{mode}: forensic_totals missing or not dict")
            for_tot = {}
        if not isinstance(episodes, list):
            mode_errs.append(f"{mode}: episodes missing or not list")
            episodes = []
        if not isinstance(job_timeline, list):
            mode_errs.append(f"{mode}: job_timeline missing or not list")
            job_timeline = []
        _validate_recovery_stages(rec_ms, mode, mode_errs)
        if not isinstance(rec_ms, dict):
            rec_ms = {}

        run_preempts = run_d.get("preemptions_total")
        ep_count = ep_rec.get("episodes")
        if ep_count != run_preempts or len(episodes) != run_preempts:
            mode_errs.append(
                f"{mode}: episode count mismatch: len(episodes)={len(episodes)}, "
                f"ep_rec.episodes={ep_count}, run.preemptions_total={run_preempts}"
            )

        # Verify request completion & token observations when present in v4.1+ diag schema
        fin_obs = diag_d.get("finished_reqs_observed")
        exp_fin = integ.get("finished_reqs")
        if fin_obs is not None and exp_fin is not None and fin_obs != exp_fin:
            mode_errs.append(f"{mode}: diag finished_reqs_observed={fin_obs} != run finished_reqs={exp_fin}")
        out_obs = diag_d.get("emitted_output_tokens_observed")
        exp_out = run_d.get("total_output_tokens")
        if out_obs is not None and exp_out is not None and out_obs != exp_out:
            mode_errs.append(
                f"{mode}: diag emitted_output_tokens_observed={out_obs} != run total_output_tokens={exp_out}"
            )
        if diag_d.get("diag_complete_idle") is False:
            mode_errs.append(f"{mode}: diag_complete_idle=False (flushed before engine drained)")

        # Episode terminal-state classification (allow aborted_by_repreempt & closed_without_post_resume_token)
        close_counts: dict[str, int] = {}
        unexplained_open = 0
        for ep in episodes:
            if not isinstance(ep, dict):
                mode_errs.append(f"{mode}: non-dict episode entry")
                continue
            cr = str(ep.get("close_reason") or "open_at_shutdown")
            close_counts[cr] = close_counts.get(cr, 0) + 1
            if cr == "open_at_shutdown":
                unexplained_open += 1
        if unexplained_open > 0:
            mode_errs.append(f"{mode}: {unexplained_open} unexplained open_at_shutdown episodes")

        # H2D planned == completed AND exact reconciliation with run resume_stat_logger & prom_delta
        p_plan = diag_d.get("prompt_h2d_tokens_total")
        d_plan = diag_d.get("decode_h2d_tokens_total")
        p_comp = diag_d.get("completed_prompt_h2d_tokens_total")
        d_comp = diag_d.get("completed_decode_h2d_tokens_total")
        if not all(isinstance(v, int) and v >= 0 for v in (p_plan, d_plan, p_comp, d_comp)):
            mode_errs.append(
                f"{mode}: H2D token counters missing/invalid: plan=({p_plan},{d_plan}) comp=({p_comp},{d_comp})"
            )
        else:
            if p_comp != p_plan or d_comp != d_plan:
                mode_errs.append(
                    f"{mode}: H2D planned != completed: prompt={p_plan}/{p_comp}, decode={d_plan}/{d_comp}"
                )
            tot_diag_h2d_toks = p_comp + d_comp
            rsl = run_d.get("resume_stat_logger") if isinstance(run_d.get("resume_stat_logger"), dict) else {}
            prom_d = run_d.get("prom_delta") if isinstance(run_d.get("prom_delta"), dict) else {}
            ext_new_hits = rsl.get("ext_new_hits")
            ext_pre_hits = rsl.get("ext_preempted_hits")
            prom_load_bytes = prom_d.get("vllm:kv_offload_load_bytes")
            if isinstance(ext_new_hits, int) and isinstance(ext_pre_hits, int):
                stat_h2d_toks = ext_new_hits + ext_pre_hits
                if tot_diag_h2d_toks != stat_h2d_toks:
                    mode_errs.append(
                        f"{mode}: diag completed H2D tokens ({tot_diag_h2d_toks}) != "
                        f"stat_logger ext hits ({stat_h2d_toks} = {ext_new_hits}+{ext_pre_hits})"
                    )
                if isinstance(prom_load_bytes, (int, float)) and stat_h2d_toks > 0:
                    bpt = prom_load_bytes / stat_h2d_toks
                    if abs(bpt - round(bpt)) > 1e-6:
                        mode_errs.append(
                            f"{mode}: non-integer bytes/tok ({bpt}) from prom_load_bytes={prom_load_bytes} / {stat_h2d_toks}"
                        )
                    elif int(round(prom_load_bytes)) != tot_diag_h2d_toks * int(round(bpt)):
                        mode_errs.append(
                            f"{mode}: diag H2D bytes != prom_load_bytes ({prom_load_bytes})"
                        )

        # Zero error/failure counters
        f_load = diag_d.get("failed_load_events")
        inv_blk = diag_d.get("invalid_block_events")
        f_wjob = diag_d.get("failed_worker_jobs")
        fat_wjob = diag_d.get("fatal_worker_jobs", 0)
        for cname, cval in (
            ("failed_load_events", f_load),
            ("invalid_block_events", inv_blk),
            ("failed_worker_jobs", f_wjob),
            ("fatal_worker_jobs", fat_wjob),
        ):
            if not isinstance(cval, int) or cval != 0:
                mode_errs.append(f"{mode}: {cname}={cval!r} (expected 0)")

        # Spill job visibility check
        missing_t7_jobs = 0
        failed_t7_jobs = 0
        for jt in job_timeline:
            if not isinstance(jt, dict):
                continue
            if jt.get("T7_sched_visible_ns") is None:
                missing_t7_jobs += 1
            if jt.get("failed") is True:
                failed_t7_jobs += 1
        if missing_t7_jobs > 0:
            mode_errs.append(f"{mode}: {missing_t7_jobs} spill job(s) missing T7_sched_visible_ns")
        if failed_t7_jobs > 0:
            mode_errs.append(f"{mode}: {failed_t7_jobs} spill job(s) marked failed")

        # 3rd recompute cross-check (Astra R36 P1-5.3)
        tot_sched = diag_d.get("total_scheduled_tokens")
        tot_prompt = run_d.get("total_prompt_tokens")
        tot_output = run_d.get("total_output_tokens")
        init_cached = run_d.get("all_actual_cached_tok")
        extra_sched_toks: int | None = None
        if all(isinstance(v, int) for v in (tot_sched, tot_prompt, tot_output, exp_fin, init_cached)):
            base_needed = tot_prompt + tot_output - exp_fin - init_cached
            extra_sched_toks = tot_sched - base_needed

        errors.extend(mode_errs)

        entry = {
            "attempt_id": att_id,
            "flush_phase": diag_d.get("flush_phase"),
            "diag_complete_idle": diag_d.get("diag_complete_idle"),
            "output_tok_per_s": run_d.get("output_tok_per_s"),
            "user_wall_s": run_d.get("user_wall_s"),
            "preemptions_total": run_preempts,
            "repeated_preempt_reqs": run_d.get("repeated_preempt_reqs"),
            "prompt_reuse_capture_pct": run_d.get("prompt_reuse_capture_pct", run_d.get("reuse_capture_pct")),
            "output_reuse_capture_pct": run_d.get("output_reuse_capture_pct"),
            "cpu_chunk_evictions": run_d.get("cpu_chunk_evictions"),
            "d2h_gib": run_d.get("d2h_gib"),
            "h2d_gib": run_d.get("h2d_gib"),
            "steps": diag_d.get("steps"),
            "finished_reqs_observed": fin_obs,
            "emitted_output_tokens_observed": out_obs,
            "total_scheduled_tokens": tot_sched,
            "extra_scheduled_tokens_crosscheck": extra_sched_toks,
            "prompt_h2d_tokens_planned": p_plan,
            "decode_h2d_tokens_planned": d_plan,
            "prompt_h2d_tokens_completed": p_comp,
            "decode_h2d_tokens_completed": d_comp,
            "failed_load_events": f_load,
            "invalid_block_events": inv_blk,
            "failed_worker_jobs": f_wjob,
            "fatal_worker_jobs": fat_wjob,
            "episode_close_reasons": close_counts,
            "events_truncated_episodes": diag_d.get("events_truncated_episodes"),
            "spill_jobs_tracked": len(job_timeline),
            "reexecuted_tokens": reex,
            "episode_recompute_tokens": ep_rec,
            "defer_calls_by_cause": for_tot.get("defer_calls_by_cause"),
            "deduped_line_jump_allocations_by_cause": for_tot.get(
                "deduped_line_jump_allocations_by_cause"
            ),
            "deduped_line_jump_blocks_by_cause": for_tot.get(
                "deduped_line_jump_blocks_by_cause"
            ),
            "exact_alloc_fail_calls": for_tot.get("exact_alloc_fail_calls"),
            "stale_output_pending_steps_sampled": for_tot.get("stale_output_pending_steps_sampled"),
            "recovery_stages_ms": rec_ms,
        }
        summary["modes"][mode] = entry
        out_tps = entry["output_tok_per_s"] if isinstance(entry["output_tok_per_s"], (int, float)) else 0.0
        uwall = entry["user_wall_s"] if isinstance(entry["user_wall_s"], (int, float)) else 0.0
        print(f"\n--- {mode} ({trace_stem} @ {cpu_gib}G, attempt={att_id[:20]}, flush={entry['flush_phase']}) ---", flush=True)
        print(
            f"  out={out_tps:.1f} tok/s | wall={uwall:.1f}s | "
            f"preempts={entry['preemptions_total']} (episodes={ep_rec.get('episodes')}, "
            f"closed_t10={ep_rec.get('closed_t10_episodes')}, inc_t10={ep_rec.get('incomplete_t10_episodes')}, "
            f"inc_rel={ep_rec.get('incomplete_reload_episodes')}, close={close_counts}) | "
            f"rep_reqs={entry['repeated_preempt_reqs']} | evicts={entry['cpu_chunk_evictions']}",
            flush=True,
        )
        print(
            f"  reexecuted_tok: total={reex.get('total')} (prompt={reex.get('prompt')}, decode={reex.get('decode')}) | "
            f"episode R_total={ep_rec.get('R_total')} (R_prompt={ep_rec.get('R_prompt')}, R_decode={ep_rec.get('R_decode')}) | "
            f"extra_sched_crosscheck={extra_sched_toks}",
            flush=True,
        )
        print(
            f"  H2D tokens (planned/completed): prompt={p_plan}/{p_comp} decode={d_plan}/{d_comp} | "
            f"failed_loads={f_load} invalid_blks={inv_blk} failed_wjobs={f_wjob} fatal_wjobs={fat_wjob}",
            flush=True,
        )
        print(f"  defer_calls_by_cause: {entry['defer_calls_by_cause']}", flush=True)
        print(
            f"  deduped_line_jumps: allocs={entry['deduped_line_jump_allocations_by_cause']} "
            f"blocks={entry['deduped_line_jump_blocks_by_cause']} alloc_fails={entry['exact_alloc_fail_calls']}",
            flush=True,
        )
        print(f"  store_vis  : {_fmt_stage(rec_ms.get('store_visibility_ms'))}", flush=True)
        print(f"  admission  : {_fmt_stage(rec_ms.get('admission_delay_ms'))}", flush=True)
        print(f"  reload     : {_fmt_stage(rec_ms.get('reload_delay_ms'))}", flush=True)
        print(f"  resume->tok: {_fmt_stage(rec_ms.get('resume_to_first_tok_ms'))}", flush=True)
        print(f"  total_recov: {_fmt_stage(rec_ms.get('total_recovery_ms'))}", flush=True)

    # Cross-mode recompute reduction comparison (for Tier 2 confirmation)
    if "prompt_only" in summary["modes"] and "dual_d" in summary["modes"]:
        ma = summary["modes"]["prompt_only"]
        md = summary["modes"]["dual_d"]
        a_rtot = (ma.get("episode_recompute_tokens") or {}).get("R_total")
        d_rtot = (md.get("episode_recompute_tokens") or {}).get("R_total")
        a_reex = (ma.get("reexecuted_tokens") or {}).get("total")
        d_reex = (md.get("reexecuted_tokens") or {}).get("total")
        a_ex = ma.get("extra_scheduled_tokens_crosscheck")
        d_ex = md.get("extra_scheduled_tokens_crosscheck")
        cmp: dict[str, Any] = {}
        if isinstance(a_rtot, int) and a_rtot > 0 and isinstance(d_rtot, int):
            cmp["episode_R_total_d_vs_a_pct"] = round((d_rtot - a_rtot) / a_rtot * 100.0, 2)
        if isinstance(a_reex, int) and a_reex > 0 and isinstance(d_reex, int):
            cmp["reexecuted_total_d_vs_a_pct"] = round((d_reex - a_reex) / a_reex * 100.0, 2)
        if isinstance(a_ex, int) and a_ex > 0 and isinstance(d_ex, int):
            cmp["extra_scheduled_d_vs_a_pct"] = round((d_ex - a_ex) / a_ex * 100.0, 2)
        summary["cross_mode_comparisons"] = cmp
        if cmp:
            print(f"\n  [D vs A Recompute Cross-Check] {cmp}", flush=True)

    summary["verified"] = (len(errors) == 0) and (len(summary["modes"]) == len(EXPECTED_DIAG_MODES))
    sum_p = out_dir / "stage6_diag_summary.json"
    atomic_write_json(sum_p, summary)
    print(f"\nSaved Stage 6 diagnostic summary to {sum_p} (verified={summary['verified']})", flush=True)

    if strict and not summary["verified"]:
        print("FATAL: Stage 6 diagnostic verification FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        raise SystemExit(1)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen3-32B")
    ap.add_argument("--model-revision", default="")
    ap.add_argument("--trace", required=True)
    ap.add_argument("--cpu-bytes", type=int, default=48 * (1 << 30))
    ap.add_argument("--expected-gpu-blocks", type=int, default=0)
    ap.add_argument("--distributed-executor-backend", default="mp", choices=["mp", "uni"])
    ap.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--strict-python", action="store_true")
    ap.add_argument("--slot-tag", default="diag_w4")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_p = Path(args.trace)
    cpu_g = args.cpu_bytes // (1 << 30)

    if not args.summarize_only:
        # Astra R36 P1-5.4: invalidate any stale verified=True summary before launching a new run
        sum_p = out_dir / "stage6_diag_summary.json"
        atomic_write_json(
            sum_p,
            {
                "suite_version": SUITE_VERSION,
                "slot_tag": args.slot_tag,
                "trace": trace_p.stem,
                "cpu_gib": cpu_g,
                "status": "running",
                "verified": False,
                "errors": ["Stage 6 run in progress"],
            },
        )
        cmd = [
            sys.executable,
            str(SUITE_DIR / "run_h20_closed_loop.py"),
            "--model", args.model,
            "--trace", str(trace_p),
            "--mode-order", "prompt_only,eager_all,dual_d",
            "--slot-tag", args.slot_tag,
            "--cpu-bytes", str(args.cpu_bytes),
            "--expected-gpu-blocks", str(args.expected_gpu_blocks),
            "--distributed-executor-backend", args.distributed_executor_backend,
            "--async-scheduling" if args.async_scheduling else "--no-async-scheduling",
            "--stream-interval", "1",
            "--num-gpu-blocks", "0",
            "--gpu-memory-utilization", "0.90",
            "--block-size", "64",
            "--blocks-per-chunk", "1",
            "--max-model-len", "16384",
            "--max-num-seqs", "128",
            "--max-num-batched-tokens", "8192",
            "--diag-out", "AUTO",
            "--skip-existing",
            "--out-dir", str(out_dir),
        ]
        if args.model_revision:
            cmd.extend(["--model-revision", args.model_revision])
        if args.strict_python:
            cmd.append("--strict-python")
        # Astra R36 P0-6: give 48 GiB pinned CPU teardown 30s grace before force kill
        env = os.environ.copy()
        env.setdefault("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS", "30")
        try:
            subprocess.run(cmd, check=True, env=env)
        except subprocess.CalledProcessError as e:
            atomic_write_json(
                sum_p,
                {
                    "suite_version": SUITE_VERSION,
                    "slot_tag": args.slot_tag,
                    "trace": trace_p.stem,
                    "cpu_gib": cpu_g,
                    "status": "runner_failed",
                    "returncode": e.returncode,
                    "verified": False,
                    "errors": [f"Stage 6 runner exited with code {e.returncode}"],
                },
            )
            raise

    summarize_diag_triplet(
        out_dir,
        args.slot_tag,
        trace_p,
        cpu_g,
        expected_gpu_blocks=args.expected_gpu_blocks,
        strict=True,
    )


if __name__ == "__main__":
    main()
