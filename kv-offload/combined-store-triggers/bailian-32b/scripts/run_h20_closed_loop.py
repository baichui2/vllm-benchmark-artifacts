#!/usr/bin/env python3
"""H20-96GB Real-GPU Closed-Loop Trace Replay Runner for PR #79003 (Plan B — Bailian Thinking, v4).

Closes all Astra R33 P0 & P1 findings (P0-4, P0-5, P0-6, P0-8, P1-4, P1-9, P1-10, P1-11, P1-14, P1-16):
  - P0-4: Worker writes ONLY to a temp path (`*.worker_tmp.json`). Parent verifies exit code,
    scans live log for CUDA pinning warnings, validates integrity + fingerprints + optional
    Stage 6 diag binding, and atomically publishes the final JSON. `--skip-existing` refuses
    to skip unless `integrity.passed is True`, `pinning_warnings_checked_by_parent is True`,
    `pinning_warnings == []`, `experiment_fingerprint == expected_fp`, and bound `.diag.json`
    is valid when `--diag-out` is enabled.
  - P0-5: Immediate post-init check against `--expected-gpu-blocks` (from Stage 0C) aborts in
    seconds if GPU KV capacity drifted across cold boots.
  - P0-6: Separates prefix capture per request into:
      * `prompt_reuse_capture_pct` (C_prompt = sum(min(H_i, P_i)) / sum(P_i))
      * `output_reuse_capture_pct` (C_output = sum(min(max(H_i - P_i, 0), O_i)) / sum(O_i), None if sum(O_i)==0)
      * `excess_cached_tokens`     (H_excess = sum(max(H_i - P_i - O_i, 0)))
    while retaining raw `all_actual_cached_tok` and per-request `num_cached_tokens`.
  - P1-4: Records per-request `planned_arrival_ms`, `causal_eligible_ms`, `actual_submit_ms`,
    `causal_delay_ms`, `submission_jitter_ms`, `finish_from_planned_arrival_ms`, plus aggregate
    causal gate stats and makespan.
  - P1-9: Tracks Prometheus family registration state (`present_with_samples`,
    `registered_zero_events` -> valid 0, or `missing` -> None) so lazy-labeled
    `vllm:kv_offload_cpu_chunk_evictions` never reports None when 0 evictions occurred.
  - P1-10: Adds strict prompt-token & admission-cache conservation checks plus explicit
    `prom_stable` gating from `_wait_prom_stable()`.
  - P1-11: Separates `user_wall_s`, `engine_pause_wait_ms`, `prometheus_settle_ms`, and
    `post_completion_wall_ms` so 500ms settle polling is never mistaken for pure DMA drain.
  - P1-14 / P1-16: Uses unified `run_managed_child()` (live streaming log, signal forwarding,
    GPU clear check) and binds `env_fingerprint`, `diag_script_sha256`, `expected_gpu_blocks`,
    and unique `attempt_id`.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from verify_and_apply_pr79003 import (
    SUITE_VERSION,
    atomic_write_json,
    check_host_environment,
    compute_env_fingerprint,
    file_sha256,
    run_managed_child,
    scan_pinning_warnings,
    verify_installed_pr79003,
)


def pctl_linear(vals: list[float], p: float) -> float:
    return float(np.percentile(vals, p)) if vals else 0.0


def pctl_nearest(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def summarize_dist(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {
            "count": 0,
            "mean": 0.0,
            "p50": 0.0,
            "p95": 0.0,
            "p95_nearest": 0.0,
            "p99": 0.0,
            "max": 0.0,
        }
    return {
        "count": len(vals),
        "mean": round(float(np.mean(vals)), 2),
        "p50": round(pctl_linear(vals, 50), 2),
        "p95": round(pctl_linear(vals, 95), 2),
        "p95_nearest": round(pctl_nearest(vals, 95), 2),
        "p99": round(pctl_linear(vals, 99), 2),
        "max": round(float(max(vals)), 2),
    }


def _cmd(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "N/A"


def _gpu_telemetry() -> dict[str, str]:
    """Capture GPU clock/temp/power telemetry without emitting identifying GPU UUID."""
    return {
        "status": _cmd(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,pcie.link.gen.current,pcie.link.width.current,temperature.gpu,power.draw,clocks.current.sm,clocks.current.mem",
                "--format=csv,noheader",
            ]
        ),
        "compute_apps": _cmd(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ]
        ),
    }


def _resolve_model_revision(model: str, explicit_rev: str) -> str:
    if explicit_rev:
        return explicit_rev
    mp = Path(model)
    if mp.exists() and mp.is_dir():
        idx = mp / "model.safetensors.index.json"
        cfg = mp / "config.json"
        if idx.exists() and cfg.exists():
            h = hashlib.sha256()
            h.update(cfg.read_bytes())
            h.update(idx.read_bytes())
            return f"local_cfg_idx_sha16:{h.hexdigest()[:16]}"
        if cfg.exists():
            return f"local_cfg_sha16:{file_sha256(cfg)[:16]}"
        return "local_dir"
    return "hub_default"


def compute_experiment_fingerprint(
    *,
    runner_sha256: str,
    prod_files_digest: str,
    env_fingerprint: str,
    vllm_version: str,
    model: str,
    model_revision: str,
    trace_sha256: str,
    mode: str,
    slot_tag: str,
    cpu_bytes: int,
    cache_policy: str,
    distributed_executor_backend: str,
    async_scheduling: bool,
    stream_interval: int,
    num_gpu_blocks: int,
    expected_gpu_blocks: int,
    block_size: int,
    blocks_per_chunk: int,
    gpu_memory_utilization: float,
    max_model_len: int,
    max_num_seqs: int,
    max_num_batched_tokens: int,
    diag_enabled: bool,
    diag_script_sha256: str = "",
) -> tuple[str, dict[str, Any]]:
    payload = {
        "suite_version": SUITE_VERSION,
        "runner_sha256": runner_sha256,
        "prod_files_digest": prod_files_digest,
        "env_fingerprint": env_fingerprint,
        "vllm_version": vllm_version,
        "model": model,
        "model_revision": model_revision,
        "trace_sha256": trace_sha256,
        "mode": mode,
        "slot_tag": slot_tag,
        "cpu_bytes": int(cpu_bytes),
        "cache_policy": cache_policy,
        "distributed_executor_backend": distributed_executor_backend,
        "async_scheduling": bool(async_scheduling),
        "stream_interval": int(stream_interval),
        "num_gpu_blocks": int(num_gpu_blocks),
        "expected_gpu_blocks": int(expected_gpu_blocks),
        "block_size": int(block_size),
        "blocks_per_chunk": int(blocks_per_chunk),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "max_model_len": int(max_model_len),
        "max_num_seqs": int(max_num_seqs),
        "max_num_batched_tokens": int(max_num_batched_tokens),
        "diag_enabled": bool(diag_enabled),
        "diag_script_sha256": diag_script_sha256 if diag_enabled else "",
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), payload


def _parse_prom_families(
    prom_text: str,
) -> tuple[dict[str, float], dict[str, list[dict[str, str]]], set[str]]:
    from prometheus_client.parser import text_string_to_metric_families

    counters_or_gauges: dict[str, float] = {}
    info_labels: dict[str, list[dict[str, str]]] = {}
    registered_families: set[str] = set()

    wanted_info = {"vllm:cache_config_info", "vllm:kv_offload_config_info"}
    wanted_scalars = {
        "vllm:num_preemptions",
        "vllm:prompt_tokens",
        "vllm:prompt_tokens_cached",
        "vllm:generation_tokens",
        "vllm:prefix_cache_queries",
        "vllm:prefix_cache_hits",
        "vllm:external_prefix_cache_queries",
        "vllm:external_prefix_cache_hits",
        "vllm:kv_offload_store_bytes",
        "vllm:kv_offload_load_bytes",
        "vllm:kv_offload_store_time",
        "vllm:kv_offload_load_time",
        "vllm:kv_offload_allocation_failure",
        "vllm:kv_offload_dropped_chunks",
        "vllm:kv_offload_cpu_chunk_evictions",
        "vllm:request_success",
    }

    for fam in text_string_to_metric_families(prom_text):
        registered_families.add(fam.name)
        if fam.name in wanted_info:
            info_labels[fam.name] = [dict(s.labels) for s in fam.samples]
            continue
        if fam.name in ("vllm:prompt_tokens_by_source", "vllm:prompt_tokens_cached_by_source"):
            for s in fam.samples:
                if s.name.endswith("_created"):
                    continue
                src = s.labels.get("source", "unknown")
                key = f"{fam.name}[{src}]"
                counters_or_gauges[key] = counters_or_gauges.get(key, 0.0) + float(s.value)
            continue
        if fam.name == "vllm:request_success":
            total = 0.0
            seen = False
            for s in fam.samples:
                if s.name.endswith("_created"):
                    continue
                reason = s.labels.get("finished_reason", "unknown")
                rkey = f"vllm:request_success[{reason}]"
                counters_or_gauges[rkey] = counters_or_gauges.get(rkey, 0.0) + float(s.value)
                total += float(s.value)
                seen = True
            if seen:
                counters_or_gauges["vllm:request_success"] = total
            continue
        if fam.name not in wanted_scalars:
            continue
        total = 0.0
        seen = False
        for s in fam.samples:
            if s.name.endswith("_created") or fam.type == "histogram":
                continue
            total += float(s.value)
            seen = True
        if seen:
            counters_or_gauges[fam.name] = total

    return counters_or_gauges, info_labels, registered_families


def _diff_prom(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    return {k: round(after[k] - before.get(k, 0.0), 6) for k in sorted(after)}


def _build_engine_args(args: argparse.Namespace):
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs

    kv_cfg = None
    if args.mode != "gpu_only":
        extra: dict[str, Any] = {
            "cpu_bytes_to_use": args.cpu_bytes,
            "eviction_policy": args.cache_policy,
            "blocks_per_chunk": args.blocks_per_chunk,
        }
        if args.mode == "prompt_only":
            extra["store_trigger"] = "on_compute"
            extra["offload_prompt_only"] = True
        elif args.mode == "eager_all":
            extra["store_trigger"] = "on_compute"
            extra["offload_prompt_only"] = False
        elif args.mode == "preempt_only":
            extra["store_trigger"] = "on_preemption"
        elif args.mode == "dual_d":
            extra["store_trigger"] = ["on_compute", "on_preemption"]
            extra["offload_prompt_only"] = True
        else:
            raise ValueError(f"Unknown mode: {args.mode}")

        kv_cfg = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config=extra,
        )

    kwargs: dict[str, Any] = dict(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        distributed_executor_backend=args.distributed_executor_backend,
        max_model_len=args.max_model_len,
        block_size=args.block_size,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        async_scheduling=args.async_scheduling,
        stream_interval=args.stream_interval,
        enable_trace_replay=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_transfer_config=kv_cfg,
        disable_log_stats=False,
    )
    if args.num_gpu_blocks > 0:
        kwargs["num_gpu_blocks_override"] = args.num_gpu_blocks
    if args.diag_out:
        os.environ["H20_DIAG_OUT"] = args.diag_out
        os.environ["H20_DIAG_RUN_ID"] = f"{args.slot_tag}_{args.mode}"
        os.environ["H20_DIAG_ATTEMPT_ID"] = args.attempt_id
        os.environ["H20_DIAG_MODE"] = args.mode
        os.environ["H20_DIAG_TRACE_SHA256"] = file_sha256(Path(args.trace))
        diag_script = SUITE_DIR / "h20_diag_scheduler.py"
        os.environ["H20_DIAG_SCRIPT_SHA256"] = file_sha256(diag_script)
        kwargs["scheduler_cls"] = (
            "h20_diag_scheduler.InstrumentedAsyncScheduler"
            if args.async_scheduling
            else "h20_diag_scheduler.InstrumentedScheduler"
        )
    return AsyncEngineArgs(**kwargs)


def _provenance_meta(
    *,
    trace_path: Path,
    info_labels: dict[str, list[dict[str, str]]],
    slot_tag: str,
    model_revision: str,
    patch_rep: dict[str, Any],
    env_fp: str,
    env_fp_fields: dict[str, Any],
    vllm_config: Any,
    gpu_before: dict[str, str],
    gpu_after: dict[str, str],
    attempt_id: str,
    diag_script_sha: str,
) -> dict[str, Any]:
    import torch
    import vllm

    actual_gpu_blocks = getattr(vllm_config.cache_config, "num_gpu_blocks", None)
    actual_block_size = getattr(vllm_config.cache_config, "block_size", None)
    kv_cache_size_tokens = getattr(vllm_config.cache_config, "kv_cache_size_tokens", None)
    extensible_kv = getattr(vllm_config.cache_config, "enable_extensible_kv_cache", None)
    for lbl in info_labels.get("vllm:cache_config_info", ()):
        if actual_gpu_blocks is None and "num_gpu_blocks" in lbl:
            actual_gpu_blocks = int(lbl["num_gpu_blocks"])
        if actual_block_size is None and "block_size" in lbl:
            actual_block_size = int(lbl["block_size"])
        if kv_cache_size_tokens is None and "kv_cache_size_tokens" in lbl and lbl["kv_cache_size_tokens"] != "None":
            kv_cache_size_tokens = int(lbl["kv_cache_size_tokens"])
        if extensible_kv is None and "enable_extensible_kv_cache" in lbl:
            extensible_kv = lbl["enable_extensible_kv_cache"]

    actual_cpu_chunks = None
    cpu_bpc = None
    cpu_kv_bytes = None
    cpu_kv_tokens = None
    for lbl in info_labels.get("vllm:kv_offload_config_info", ()):
        if "cpu_num_chunks" in lbl and lbl["cpu_num_chunks"] not in ("", "None"):
            actual_cpu_chunks = int(lbl["cpu_num_chunks"])
        if "cpu_blocks_per_chunk" in lbl and lbl["cpu_blocks_per_chunk"] not in ("", "None"):
            cpu_bpc = int(lbl["cpu_blocks_per_chunk"])
        if "cpu_kv_cache_size_bytes" in lbl and lbl["cpu_kv_cache_size_bytes"] not in ("", "None"):
            cpu_kv_bytes = int(lbl["cpu_kv_cache_size_bytes"])
        if "cpu_kv_cache_size_tokens" in lbl and lbl["cpu_kv_cache_size_tokens"] not in ("", "None"):
            cpu_kv_tokens = int(lbl["cpu_kv_cache_size_tokens"])

    comp_cfg = getattr(vllm_config, "compilation_config", None)
    return {
        "suite_version": SUITE_VERSION,
        "slot_tag": slot_tag,
        "attempt_id": attempt_id,
        "env_fingerprint": env_fp,
        "env_fingerprint_fields": env_fp_fields,
        "model_revision": model_revision,
        "vllm_version": importlib.metadata.version("vllm"),
        "vllm_source_path": os.path.realpath(vllm.__file__),
        "pr79003_all_8_prod_files_verified": patch_rep["all_patched"],
        "pr79003_prod_files_digest": patch_rep["actual_prod_files_digest"],
        "pr79003_prod_files_sha16": {
            rel: info["actual_sha256"][:16] for rel, info in sorted(patch_rep["files"].items())
        },
        "runner_sha256": file_sha256(Path(__file__).resolve()),
        "diag_script_sha256": diag_script_sha,
        "resolved_distributed_executor_backend": str(
            vllm_config.parallel_config.distributed_executor_backend
        ),
        "resolved_async_scheduling": bool(vllm_config.scheduler_config.async_scheduling),
        "resolved_stream_interval": int(vllm_config.scheduler_config.stream_interval),
        "resolved_compilation_mode": str(getattr(comp_cfg, "mode", None)),
        "resolved_cudagraph_mode": str(getattr(comp_cfg, "cudagraph_mode", None)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gpu_telemetry_before": gpu_before,
        "gpu_telemetry_after": gpu_after,
        "trace_sha256": file_sha256(trace_path),
        "actual_gpu_blocks": actual_gpu_blocks,
        "actual_block_size": actual_block_size,
        "kv_cache_size_tokens": kv_cache_size_tokens,
        "enable_extensible_kv_cache": extensible_kv,
        "actual_cpu_chunks": actual_cpu_chunks,
        "actual_cpu_blocks_per_chunk": cpu_bpc,
        "actual_cpu_kv_cache_size_bytes": cpu_kv_bytes,
        "actual_cpu_kv_cache_size_tokens": cpu_kv_tokens,
    }


def _make_resume_stat_logger():
    from vllm.v1.metrics.loggers import StatLoggerBase

    state: dict[str, Any] = {
        "active": False,
        "gpu_new_reqs": 0,
        "gpu_new_queries": 0,
        "gpu_new_hits": 0,
        "gpu_preempted_reqs": 0,
        "gpu_preempted_queries": 0,
        "gpu_preempted_hits": 0,
        "ext_new_reqs": 0,
        "ext_new_queries": 0,
        "ext_new_hits": 0,
        "ext_preempted_reqs": 0,
        "ext_preempted_queries": 0,
        "ext_preempted_hits": 0,
        "num_skipped_waiting_steps": 0,
        "sum_skipped_waiting_reqs": 0,
        "stat_records": 0,
    }

    class _H20ResumeStatLogger(StatLoggerBase):
        def __init__(self, vllm_config, engine_index: int = 0):
            self.vllm_config = vllm_config
            self.engine_index = engine_index

        def log_engine_initialized(self):
            pass

        def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx: int = 0):
            if not state["active"] or scheduler_stats is None:
                return
            state["stat_records"] += 1
            if getattr(scheduler_stats, "num_skipped_waiting_reqs", 0) > 0:
                state["num_skipped_waiting_steps"] += 1
                state["sum_skipped_waiting_reqs"] += int(scheduler_stats.num_skipped_waiting_reqs)
            gpu = getattr(scheduler_stats, "prefix_cache_stats", None)
            if gpu is not None:
                state["gpu_new_reqs"] += int(gpu.requests)
                state["gpu_new_queries"] += int(gpu.queries)
                state["gpu_new_hits"] += int(gpu.hits)
                state["gpu_preempted_reqs"] += int(gpu.preempted_requests)
                state["gpu_preempted_queries"] += int(gpu.preempted_queries)
                state["gpu_preempted_hits"] += int(gpu.preempted_hits)
            ext = getattr(scheduler_stats, "connector_prefix_cache_stats", None)
            if ext is not None:
                state["ext_new_reqs"] += int(ext.requests)
                state["ext_new_queries"] += int(ext.queries)
                state["ext_new_hits"] += int(ext.hits)
                state["ext_preempted_reqs"] += int(ext.preempted_requests)
                state["ext_preempted_queries"] += int(ext.preempted_queries)
                state["ext_preempted_hits"] += int(ext.preempted_hits)

    return _H20ResumeStatLogger, state


async def _wait_prom_stable(
    reg, *, min_polls: int = 2, interval_s: float = 0.25, timeout_s: float = 15.0
) -> tuple[dict[str, float], dict[str, list[dict[str, str]]], set[str], bool]:
    from prometheus_client import generate_latest

    watch_keys = (
        "vllm:request_success",
        "vllm:prompt_tokens",
        "vllm:generation_tokens",
        "vllm:kv_offload_store_bytes",
        "vllm:kv_offload_load_bytes",
        "vllm:kv_offload_cpu_chunk_evictions",
        "vllm:num_preemptions",
    )
    prev_sig = None
    stable_count = 0
    t0 = time.perf_counter()
    prom_cur: dict[str, float] = {}
    info_cur: dict[str, list[dict[str, str]]] = {}
    reg_fams: set[str] = set()
    while True:
        prom_cur, info_cur, reg_fams = _parse_prom_families(
            generate_latest(reg).decode("utf-8", errors="replace")
        )
        sig = tuple(prom_cur.get(k) for k in watch_keys)
        if sig == prev_sig:
            stable_count += 1
            if stable_count >= min_polls:
                return prom_cur, info_cur, reg_fams, True
        else:
            stable_count = 0
            prev_sig = sig
        if time.perf_counter() - t0 >= timeout_s:
            return prom_cur, info_cur, reg_fams, False
        await asyncio.sleep(interval_s)


def _compute_capture_metrics(req_records: list[dict[str, Any]]) -> dict[str, Any]:
    """P0-6: Properly separated prompt-only capture, upper-bound output capture, and excess hits."""
    sum_p = 0
    sum_o = 0
    sum_hit_p = 0
    sum_hit_o = 0
    sum_excess = 0
    sum_raw_cached = 0
    for r in req_records:
        p_i = int(r["expected_reusable_prefix_tok"])
        o_i = int(r["expected_reusable_output_prefix_tok"])
        h_i = int(r["num_cached_tokens"])
        sum_p += p_i
        sum_o += o_i
        sum_raw_cached += h_i
        hit_p = min(h_i, p_i)
        rem_after_p = max(0, h_i - p_i)
        hit_o = min(rem_after_p, o_i)
        excess = max(0, h_i - p_i - o_i)
        sum_hit_p += hit_p
        sum_hit_o += hit_o
        sum_excess += excess

    c_prompt = round(100.0 * sum_hit_p / sum_p, 2) if sum_p > 0 else None
    c_output = round(100.0 * sum_hit_o / sum_o, 2) if sum_o > 0 else None
    return {
        "reusable_expected_prompt_tok": sum_p,
        "reusable_expected_output_tok": sum_o,
        "captured_prompt_reuse_tok": sum_hit_p,
        "captured_output_reuse_tok_pos_bound": sum_hit_o,
        "excess_cached_tokens": sum_excess,
        "all_actual_cached_tok": sum_raw_cached,
        "prompt_reuse_capture_pct": c_prompt,
        "output_reuse_capture_pct_pos_bound": c_output,
        "capture_attribution_note": (
            "prompt_reuse_capture_pct=sum(min(H_i,P_i))/sum(P_i); "
            "output_reuse_capture_pct_pos_bound=sum(min(max(H_i-P_i,0),O_i))/sum(O_i) "
            "(positional upper-bound estimate; None when sum(O_i)==0)."
        ),
    }


def validate_diag_file(
    diag_path: Path,
    *,
    expected_attempt_id: str,
    expected_mode: str,
    expected_trace_sha: str,
    expected_diag_script_sha: str,
    run_wall_start_unix: float | None = None,
    run_wall_end_unix: float | None = None,
) -> list[str]:
    """Validate Stage 6 `.diag.json` presence, binding, steps, and time window (P0-8)."""
    errs: list[str] = []
    if not diag_path.exists():
        return [f"diag file missing: {diag_path}"]
    try:
        d = json.loads(diag_path.read_text(encoding="utf-8"))
    except Exception as e:
        return [f"diag JSON parse error: {e}"]
    if not isinstance(d, dict):
        return ["diag JSON root is not an object"]
    if d.get("attempt_id") != expected_attempt_id:
        errs.append(f"diag attempt_id={d.get('attempt_id')!r} != expected {expected_attempt_id!r}")
    if d.get("mode") != expected_mode:
        errs.append(f"diag mode={d.get('mode')!r} != expected {expected_mode!r}")
    if d.get("trace_sha256") != expected_trace_sha:
        errs.append("diag trace_sha256 mismatch")
    if d.get("diag_script_sha256") != expected_diag_script_sha:
        errs.append("diag_script_sha256 mismatch")
    steps = d.get("steps")
    if not isinstance(steps, int) or steps <= 0:
        errs.append(f"diag steps={steps} <= 0")
    ws = d.get("wall_start_unix")
    we = d.get("wall_end_unix")
    if not isinstance(ws, (int, float)) or not isinstance(we, (int, float)) or we < ws:
        errs.append(f"invalid diag timestamps start={ws} end={we}")
    elif run_wall_start_unix is not None and run_wall_end_unix is not None:
        if we < run_wall_start_unix - 10.0 or ws > run_wall_end_unix + 10.0:
            errs.append(
                f"diag timestamps [{ws}, {we}] do not overlap run window [{run_wall_start_unix}, {run_wall_end_unix}]"
            )
    return errs


def can_skip_existing_run(
    run_file: Path,
    *,
    expected_fp: str,
    diag_file: Path | None = None,
    expected_mode: str = "",
    expected_trace_sha: str = "",
    expected_diag_script_sha: str = "",
) -> tuple[str, str]:
    """Strict `--skip-existing` gate (P0-4 & P0-8).

    Returns (action, reason) where action in {"skip", "rerun_quarantine", "mismatch_abort", "run"}.
    """
    if not run_file.exists():
        return "run", "missing"
    try:
        existing = json.loads(run_file.read_text(encoding="utf-8"))
    except Exception as e:
        return "rerun_quarantine", f"corrupt JSON ({e})"
    if not isinstance(existing, dict):
        return "rerun_quarantine", "non-object JSON"

    integ = existing.get("integrity")
    if not isinstance(integ, dict):
        return "rerun_quarantine", "missing integrity dict"

    passed = integ.get("passed") is True
    parent_checked = integ.get("pinning_warnings_checked_by_parent") is True
    pin_warns = integ.get("pinning_warnings")
    no_pin_warns = isinstance(pin_warns, list) and len(pin_warns) == 0
    ex_fp = existing.get("experiment_fingerprint")

    if not (passed and parent_checked and no_pin_warns):
        return (
            "rerun_quarantine",
            f"unverified/failed existing result (passed={passed}, parent_checked={parent_checked}, pin_warns={pin_warns})",
        )
    if ex_fp != expected_fp:
        return (
            "mismatch_abort",
            f"fingerprint mismatch: existing={str(ex_fp)[:12]} != expected={expected_fp[:12]}",
        )
    if diag_file is not None:
        att_id = str(existing.get("attempt_id") or existing.get("provenance", {}).get("attempt_id") or "")
        diag_errs = validate_diag_file(
            diag_file,
            expected_attempt_id=att_id,
            expected_mode=expected_mode,
            expected_trace_sha=expected_trace_sha,
            expected_diag_script_sha=expected_diag_script_sha,
            run_wall_start_unix=existing.get("wall_start_unix"),
            run_wall_end_unix=existing.get("wall_end_unix"),
        )
        if diag_errs:
            return "rerun_quarantine", f"diag missing/stale/invalid: {'; '.join(diag_errs)}"
    return "skip", f"verified fp={expected_fp[:12]}"


async def _run_single_worker(args: argparse.Namespace) -> dict[str, Any]:
    from prometheus_client import generate_latest
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.prometheus import get_prometheus_registry

    patch_rep = verify_installed_pr79003(require_patched=True)
    env_rep = check_host_environment(min_shm_gib=64.0, disk_path=Path(args.out_dir).parent)
    if args.strict_python and not env_rep.get("python_recommended_ok", False):
        raise RuntimeError(
            f"Python {env_rep['python_version']} fails formal vLLM benchmark gate (requires 3.13.13+ or 3.14.4+)"
        )
    model_rev = _resolve_model_revision(args.model, args.model_revision)
    env_fp, env_fp_fields = compute_env_fingerprint(
        env_rep, patch_rep, model_revision=model_rev
    )

    trace_path = Path(args.trace)
    reqs = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    max_req_tot = max(len(r["prompt_token_ids"]) + len(r["output_token_ids"]) for r in reqs)
    if max_req_tot > args.max_model_len:
        raise ValueError(f"Trace max_seq ({max_req_tot}) > max_model_len ({args.max_model_len})")

    diag_script_sha = file_sha256(SUITE_DIR / "h20_diag_scheduler.py") if args.diag_out else ""
    exp_fp, exp_fp_fields = compute_experiment_fingerprint(
        runner_sha256=file_sha256(Path(__file__).resolve()),
        prod_files_digest=patch_rep["actual_prod_files_digest"],
        env_fingerprint=env_fp,
        vllm_version=importlib.metadata.version("vllm"),
        model=args.model,
        model_revision=model_rev,
        trace_sha256=file_sha256(trace_path),
        mode=args.mode,
        slot_tag=args.slot_tag,
        cpu_bytes=args.cpu_bytes,
        cache_policy=args.cache_policy,
        distributed_executor_backend=args.distributed_executor_backend,
        async_scheduling=args.async_scheduling,
        stream_interval=args.stream_interval,
        num_gpu_blocks=args.num_gpu_blocks,
        expected_gpu_blocks=args.expected_gpu_blocks,
        block_size=args.block_size,
        blocks_per_chunk=args.blocks_per_chunk,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        diag_enabled=bool(args.diag_out),
        diag_script_sha256=diag_script_sha,
    )

    wall_start_unix = time.time()
    gpu_before = _gpu_telemetry()
    resume_logger_cls, resume_stats = _make_resume_stat_logger()
    engine_args = _build_engine_args(args)
    t_init0 = time.perf_counter()
    engine = AsyncLLM.from_engine_args(engine_args, stat_loggers=[resume_logger_cls])
    init_s = time.perf_counter() - t_init0

    try:
        vcfg = engine.vllm_config
        resolved_backend = str(vcfg.parallel_config.distributed_executor_backend)
        resolved_async = bool(vcfg.scheduler_config.async_scheduling)
        resolved_stream = int(vcfg.scheduler_config.stream_interval)
        resolved_blocks = getattr(vcfg.cache_config, "num_gpu_blocks", None)
        if resolved_backend != args.distributed_executor_backend:
            raise RuntimeError(
                f"Executor backend mismatch: requested={args.distributed_executor_backend} resolved={resolved_backend}"
            )
        if resolved_async != args.async_scheduling:
            raise RuntimeError(
                f"async_scheduling mismatch: requested={args.async_scheduling} resolved={resolved_async}"
            )
        if resolved_stream != args.stream_interval:
            raise RuntimeError(
                f"stream_interval mismatch: requested={args.stream_interval} resolved={resolved_stream}"
            )
        # P0-5: Immediate post-init check against Stage 0C natural GPU blocks (abort in seconds on drift!)
        if args.expected_gpu_blocks > 0 and resolved_blocks is not None:
            if int(resolved_blocks) != int(args.expected_gpu_blocks):
                raise RuntimeError(
                    f"GPU blocks drifted across cold boots! actual={resolved_blocks} != "
                    f"Stage 0C calibrated expected_gpu_blocks={args.expected_gpu_blocks}"
                )

        reg = get_prometheus_registry()

        # Real warmup: 9,216-token chunked prefill (> 8192 MBT) -> drain store ->
        # GPU-only reset -> H2D replay verify -> full reset -> Prometheus stabilization
        warm_prompt = [1500 + (i % 700) for i in range(9216)]
        sp_w1 = SamplingParams(
            trace_decode_token_ids=[2100 + i for i in range(32)],
            max_tokens=32,
            temperature=0.0,
            ignore_eos=True,
        )
        warm_h2d_verified = False
        warm_h2d_cached_toks = 0
        warm_h2d_load_bytes = 0.0
        warm_h2d_ext_hits = 0.0

        async for _ in engine.generate(
            TokensPrompt(prompt_token_ids=warm_prompt), sp_w1, request_id="__warmup_chunked_store"
        ):
            pass
        await asyncio.wait_for(engine.pause_generation(mode="wait", clear_cache=False), timeout=90.0)
        await engine.resume_generation()

        if args.mode in ("prompt_only", "eager_all", "dual_d"):
            if not await engine.reset_prefix_cache(reset_connector=False):
                raise RuntimeError("GPU-only reset_prefix_cache returned False during warmup")
            p_w0, _, _ = _parse_prom_families(generate_latest(reg).decode("utf-8", errors="replace"))
            sp_w2 = SamplingParams(
                trace_decode_token_ids=[2200 + i for i in range(16)],
                max_tokens=16,
                temperature=0.0,
                ignore_eos=True,
            )
            w_final = None
            async for ch in engine.generate(
                TokensPrompt(prompt_token_ids=warm_prompt), sp_w2, request_id="__warmup_h2d_replay"
            ):
                w_final = ch
            await asyncio.wait_for(engine.pause_generation(mode="wait", clear_cache=False), timeout=90.0)
            await engine.resume_generation()
            p_w1, _, _, _ = await _wait_prom_stable(reg, min_polls=2, interval_s=0.2, timeout_s=10.0)
            warm_h2d_cached_toks = int(getattr(w_final, "num_cached_tokens", 0) or 0)
            warm_h2d_load_bytes = p_w1.get("vllm:kv_offload_load_bytes", 0.0) - p_w0.get("vllm:kv_offload_load_bytes", 0.0)
            warm_h2d_ext_hits = p_w1.get("vllm:external_prefix_cache_hits", 0.0) - p_w0.get("vllm:external_prefix_cache_hits", 0.0)
            if warm_h2d_cached_toks <= 0 or warm_h2d_load_bytes <= 0 or warm_h2d_ext_hits <= 0:
                raise RuntimeError(
                    f"Warmup H2D verification failed for mode={args.mode}: "
                    f"cached={warm_h2d_cached_toks}, load_bytes={warm_h2d_load_bytes}, ext_hits={warm_h2d_ext_hits}"
                )
            warm_h2d_verified = True

        # Full clean reset before timed benchmark
        if not await engine.reset_prefix_cache(reset_connector=(args.mode != "gpu_only")):
            raise RuntimeError("Full reset_prefix_cache returned False before benchmark run")
        prom_before, _, _, _ = await _wait_prom_stable(reg, min_polls=2, interval_s=0.25, timeout_s=10.0)
        resume_stats["active"] = True

        done_events: dict[str, asyncio.Event] = {r["req_id"]: asyncio.Event() for r in reqs}
        dep_finish_time: dict[str, float] = {}
        raw_results: list[dict[str, Any]] = []
        t_bench_start = time.perf_counter()

        async def run_req(r: dict[str, Any]) -> None:
            rid = r["req_id"]
            planned_arr_ms = float(r.get("arrival_ms", 0.0))
            arr_target = t_bench_start + (planned_arr_ms / 1000.0)
            dep = r.get("dep_req_id")
            if dep and dep in done_events:
                await done_events[dep].wait()
                causal_target = dep_finish_time[dep] + (float(r.get("think_gap_ms", 0.0)) / 1000.0)
                causal_eligible_ms = (causal_target - t_bench_start) * 1000.0
                target = max(arr_target, causal_target)
            else:
                causal_eligible_ms = planned_arr_ms
                target = arr_target
            now = time.perf_counter()
            if target > now:
                await asyncio.sleep(target - now)

            prompt_ids = r["prompt_token_ids"]
            out_ids = r["output_token_ids"]
            sp = SamplingParams(
                trace_decode_token_ids=out_ids,
                max_tokens=len(out_ids),
                temperature=0.0,
                ignore_eos=True,
            )
            t_submit = time.perf_counter()
            chunks: list[tuple[float, int]] = []
            prev_len = 0
            final = None

            async for chunk in engine.generate(
                TokensPrompt(prompt_token_ids=prompt_ids), sp, request_id=rid
            ):
                now = time.perf_counter()
                final = chunk
                cur_len = len(chunk.outputs[0].token_ids)
                if cur_len > prev_len:
                    chunks.append((now, cur_len - prev_len))
                    prev_len = cur_len

            t_end = time.perf_counter()
            dep_finish_time[rid] = t_end
            done_events[rid].set()

            if final is None or not final.finished:
                raise RuntimeError(f"{rid} did not finish")
            actual_ids = list(final.outputs[0].token_ids)
            if actual_ids != out_ids:
                raise RuntimeError(
                    f"{rid}: trace token sequence mismatch (got {len(actual_ids)}, expected {len(out_ids)})"
                )

            metrics = getattr(final, "metrics", None)
            num_preemptions = (
                int(metrics.num_preemptions)
                if metrics is not None and metrics.num_preemptions is not None
                else None
            )
            is_corrupted = bool(getattr(metrics, "is_corrupted", False)) if metrics else False
            if is_corrupted:
                raise RuntimeError(f"{rid}: engine reported is_corrupted=True")
            num_cached_tokens = int(getattr(final, "num_cached_tokens", 0) or 0)

            actual_submit_ms = (t_submit - t_bench_start) * 1000.0
            target_ms = (target - t_bench_start) * 1000.0
            causal_delay_ms = max(0.0, causal_eligible_ms - planned_arr_ms)
            submission_jitter_ms = actual_submit_ms - target_ms
            finish_from_planned_ms = ((t_end - t_bench_start) * 1000.0) - planned_arr_ms

            raw_results.append(
                {
                    "req_id": rid,
                    "session_id": r["session_id"],
                    "turn_idx": r["turn_idx"],
                    "dep_req_id": dep,
                    "prompt_len": len(prompt_ids),
                    "output_len": len(out_ids),
                    "expected_reusable_prefix_tok": int(r.get("expected_reusable_prefix_tok", 0)),
                    "expected_reusable_output_prefix_tok": int(
                        r.get("expected_reusable_output_prefix_tok", 0)
                    ),
                    "planned_arrival_ms": round(planned_arr_ms, 2),
                    "causal_eligible_ms": round(causal_eligible_ms, 2),
                    "actual_submit_ms": round(actual_submit_ms, 2),
                    "causal_delay_ms": round(causal_delay_ms, 2),
                    "submission_jitter_ms": round(submission_jitter_ms, 2),
                    "finish_from_planned_arrival_ms": round(finish_from_planned_ms, 2),
                    "t_submit": t_submit,
                    "t_end": t_end,
                    "chunks": chunks,
                    "num_preemptions": num_preemptions,
                    "num_cached_tokens": num_cached_tokens,
                }
            )

        await asyncio.gather(*(run_req(r) for r in reqs))
        t_user_done = time.perf_counter()
        user_wall_s = t_user_done - t_bench_start

        # P1-11: Split engine_pause_wait_ms vs prometheus_settle_ms vs post_completion_wall_ms
        t_pause0 = time.perf_counter()
        await asyncio.wait_for(
            engine.pause_generation(mode="wait", clear_cache=False), timeout=120.0
        )
        t_pause1 = time.perf_counter()
        engine_pause_wait_ms = round((t_pause1 - t_pause0) * 1000.0, 2)

        expected_total_out = sum(len(r["output_token_ids"]) for r in reqs)
        expected_total_prompt = sum(len(r["prompt_token_ids"]) for r in reqs)

        t_settle0 = time.perf_counter()
        while time.perf_counter() - t_settle0 < 15.0:
            cur_p, _, _ = _parse_prom_families(generate_latest(reg).decode("utf-8", errors="replace"))
            req_ok = cur_p.get("vllm:request_success", 0.0) - prom_before.get("vllm:request_success", 0.0)
            gen_ok = cur_p.get("vllm:generation_tokens", 0.0) - prom_before.get("vllm:generation_tokens", 0.0)
            if req_ok >= len(reqs) and gen_ok >= expected_total_out:
                break
            await asyncio.sleep(0.15)
        prom_after, info_labels, registered_fams, prom_stable = await _wait_prom_stable(
            reg, min_polls=2, interval_s=0.25, timeout_s=10.0
        )
        t_settle1 = time.perf_counter()
        prometheus_settle_ms = round((t_settle1 - t_settle0) * 1000.0, 2)
        drain_wall_s = t_settle1 - t_bench_start
        post_completion_wall_ms = round((t_settle1 - t_user_done) * 1000.0, 2)

        prom_delta = _diff_prom(prom_before, prom_after)
        resume_stats["active"] = False
        gpu_after = _gpu_telemetry()
        prov = _provenance_meta(
            trace_path=trace_path,
            info_labels=info_labels,
            slot_tag=args.slot_tag,
            model_revision=model_rev,
            patch_rep=patch_rep,
            env_fp=env_fp,
            env_fp_fields=env_fp_fields,
            vllm_config=vcfg,
            gpu_before=gpu_before,
            gpu_after=gpu_after,
            attempt_id=args.attempt_id,
            diag_script_sha=diag_script_sha,
        )

        # Post-processing strictly OUTSIDE asyncio loop
        req_records: list[dict[str, Any]] = []
        all_single_itls: list[float] = []
        tot_stall_per_req_s: list[float] = []

        tot_output_chunks = 0
        tot_multi_token_chunks = 0
        max_tokens_per_chunk = 0
        tot_tokens_in_merged_chunks = 0

        for raw in sorted(raw_results, key=lambda x: x["req_id"]):
            chunks = raw["chunks"]
            t_submit, t_end = raw["t_submit"], raw["t_end"]
            ttft_ms = (chunks[0][0] - t_submit) * 1000.0
            e2e_ms = (t_end - t_submit) * 1000.0

            n_ch = len(chunks)
            n_multi = sum(1 for _, c in chunks if c > 1)
            mx_ch = max((c for _, c in chunks), default=0)
            merged_toks = sum(c for _, c in chunks if c > 1)
            tot_output_chunks += n_ch
            tot_multi_token_chunks += n_multi
            max_tokens_per_chunk = max(max_tokens_per_chunk, mx_ch)
            tot_tokens_in_merged_chunks += merged_toks

            single_itls: list[float] = []
            chunk_gaps: list[float] = []
            req_stall_ms = 0.0
            for idx in range(1, len(chunks)):
                dt_ms = (chunks[idx][0] - chunks[idx - 1][0]) * 1000.0
                chunk_gaps.append(dt_ms)
                if dt_ms > 1000.0:
                    req_stall_ms += dt_ms
                if chunks[idx][1] == 1:
                    single_itls.append(dt_ms)

            all_single_itls.extend(single_itls)
            tot_stall_per_req_s.append(req_stall_ms / 1000.0)
            max_gap_ms = max(chunk_gaps) if chunk_gaps else 0.0
            req_records.append(
                {
                    "req_id": raw["req_id"],
                    "session_id": raw["session_id"],
                    "turn_idx": raw["turn_idx"],
                    "dep_req_id": raw["dep_req_id"],
                    "prompt_len": raw["prompt_len"],
                    "output_len": raw["output_len"],
                    "expected_reusable_prefix_tok": raw["expected_reusable_prefix_tok"],
                    "expected_reusable_output_prefix_tok": raw["expected_reusable_output_prefix_tok"],
                    "planned_arrival_ms": raw["planned_arrival_ms"],
                    "causal_eligible_ms": raw["causal_eligible_ms"],
                    "actual_submit_ms": raw["actual_submit_ms"],
                    "causal_delay_ms": raw["causal_delay_ms"],
                    "submission_jitter_ms": raw["submission_jitter_ms"],
                    "finish_from_planned_arrival_ms": raw["finish_from_planned_arrival_ms"],
                    "submit_offset_s": round(t_submit - t_bench_start, 3),
                    "finish_offset_s": round(t_end - t_bench_start, 3),
                    "ttft_ms": round(ttft_ms, 2),
                    "e2e_ms": round(e2e_ms, 2),
                    "max_observed_gap_ms": round(max_gap_ms, 2),
                    "tot_stall_s": round(req_stall_ms / 1000.0, 2),
                    "num_output_chunks": n_ch,
                    "num_multi_token_chunks": n_multi,
                    "max_tokens_per_chunk": mx_ch,
                    "num_preemptions": raw["num_preemptions"],
                    "num_cached_tokens": raw["num_cached_tokens"],
                }
            )

        n_req = len(req_records)
        total_prompt = sum(r["prompt_len"] for r in req_records)
        total_out = sum(r["output_len"] for r in req_records)
        reusable_reqs = [r for r in req_records if r["expected_reusable_prefix_tok"] > 0]
        t_later = [r for r in req_records if r["turn_idx"] > 0]
        victims = [r for r in req_records if (r["num_preemptions"] or 0) > 0]
        dep_reqs = [r for r in req_records if r["dep_req_id"] is not None]
        causal_delayed_reqs = [r for r in req_records if r["causal_delay_ms"] > 0.5]

        capture = _compute_capture_metrics(req_records)

        def _get_m(name: str) -> float | None:
            return prom_delta.get(name, None)

        def _get_lazy_counter(name: str) -> tuple[int | None, str]:
            """P1-9: Distinguish present_with_samples vs registered_zero_events vs missing."""
            if name in prom_delta:
                return int(round(prom_delta[name])), "present_with_samples"
            if name in registered_fams:
                return 0, "registered_zero_events"
            return None, "missing"

        preemptions = _get_m("vllm:num_preemptions")
        prom_req_success = _get_m("vllm:request_success")
        prom_gen_tokens = _get_m("vllm:generation_tokens")
        prom_prompt_tokens = _get_m("vllm:prompt_tokens")
        finished_reasons = {
            k[len("vllm:request_success[") : -1]: int(round(v))
            for k, v in prom_delta.items()
            if k.startswith("vllm:request_success[") and k.endswith("]") and v > 0
        }
        abort_count = sum(
            cnt for rsn, cnt in finished_reasons.items() if "abort" in rsn.lower() or "error" in rsn.lower()
        )
        length_success_count = finished_reasons.get("length", 0)

        # Prompt source conservation check (P1-10)
        p_src_keys = [
            "vllm:prompt_tokens_by_source[local_compute]",
            "vllm:prompt_tokens_by_source[local_cache_hit]",
            "vllm:prompt_tokens_by_source[external_kv_transfer]",
        ]
        p_src_sum = (
            sum(prom_delta.get(k, 0.0) for k in p_src_keys)
            if any(k in prom_delta for k in p_src_keys)
            else None
        )
        cached_by_src_vals = [
            v
            for k, v in prom_delta.items()
            if k.startswith("vllm:prompt_tokens_cached_by_source[") and k.endswith("]")
        ]
        cached_by_src_sum = sum(cached_by_src_vals) if cached_by_src_vals else None
        prom_local_hits = _get_m("vllm:prefix_cache_hits")
        prom_ext_hits = _get_m("vllm:external_prefix_cache_hits")

        d2h_bytes = _get_m("vllm:kv_offload_store_bytes")
        h2d_bytes = _get_m("vllm:kv_offload_load_bytes")
        d2h_time_s = _get_m("vllm:kv_offload_store_time")
        h2d_time_s = _get_m("vllm:kv_offload_load_time")
        cpu_evicts, cpu_evicts_status = _get_lazy_counter("vllm:kv_offload_cpu_chunk_evictions")

        d2h_gib = round(d2h_bytes / (1 << 30), 3) if d2h_bytes is not None else None
        h2d_gib = round(h2d_bytes / (1 << 30), 3) if h2d_bytes is not None else None
        tot_pcie_gib = (
            round((d2h_bytes + h2d_bytes) / (1 << 30), 3)
            if (d2h_bytes is not None and h2d_bytes is not None)
            else None
        )
        eff_d2h_gbps = (
            round((d2h_bytes / 1e9) / d2h_time_s, 2)
            if (d2h_bytes is not None and d2h_time_s is not None and d2h_time_s > 0)
            else None
        )
        eff_h2d_gbps = (
            round((h2d_bytes / 1e9) / h2d_time_s, 2)
            if (h2d_bytes is not None and h2d_time_s is not None and h2d_time_s > 0)
            else None
        )

        # Strict run integrity verification (P0-6, P1-9, P1-10)
        integrity_errors: list[str] = []
        if not prom_stable:
            integrity_errors.append("Prometheus counters did not stabilize before final snapshot")
        if n_req != len(reqs):
            integrity_errors.append(f"finished_reqs={n_req} != expected={len(reqs)}")
        if total_prompt != expected_total_prompt:
            integrity_errors.append(f"total_prompt={total_prompt} != expected={expected_total_prompt}")
        if total_out != expected_total_out:
            integrity_errors.append(f"total_out={total_out} != expected={expected_total_out}")
        if prom_req_success is None or int(round(prom_req_success)) != len(reqs):
            integrity_errors.append(f"prom request_success_delta={prom_req_success} != {len(reqs)}")
        if length_success_count != len(reqs):
            integrity_errors.append(f"prom request_success[length]={length_success_count} != {len(reqs)} (reasons={finished_reasons})")
        if abort_count != 0:
            integrity_errors.append(f"prom abort/error finished_reasons={finished_reasons}")
        if prom_gen_tokens is None or int(round(prom_gen_tokens)) != expected_total_out:
            integrity_errors.append(f"prom generation_tokens_delta={prom_gen_tokens} != {expected_total_out}")
        if prom_prompt_tokens is None or int(round(prom_prompt_tokens)) != expected_total_prompt:
            integrity_errors.append(f"prom prompt_tokens_delta={prom_prompt_tokens} != {expected_total_prompt}")
        if p_src_sum is not None and prom_prompt_tokens is not None:
            if int(round(p_src_sum)) != int(round(prom_prompt_tokens)):
                integrity_errors.append(
                    f"sum(prompt_tokens_by_source)={int(round(p_src_sum))} != prompt_tokens={int(round(prom_prompt_tokens))}"
                )
        if cached_by_src_sum is not None and prom_local_hits is not None and prom_ext_hits is not None:
            if int(round(cached_by_src_sum)) != int(round(prom_local_hits + prom_ext_hits)):
                integrity_errors.append(
                    f"sum(prompt_tokens_cached_by_source)={int(round(cached_by_src_sum))} != "
                    f"prefix_cache_hits+ext={int(round(prom_local_hits + prom_ext_hits))}"
                )
        if all(r["num_preemptions"] is not None for r in req_records):
            sum_req_preempts = sum(int(r["num_preemptions"]) for r in req_records)
            if preemptions is None or int(round(preemptions)) != sum_req_preempts:
                integrity_errors.append(
                    f"sum(req.num_preemptions)={sum_req_preempts} != prom num_preemptions={preemptions}"
                )
        else:
            sum_req_preempts = None
            integrity_errors.append("Missing per-request metrics.num_preemptions on one or more requests")
        if resume_stats["stat_records"] <= 0:
            integrity_errors.append("StatLogger recorded 0 scheduler steps")
        if prov["actual_gpu_blocks"] is None or prov["actual_gpu_blocks"] <= 0:
            integrity_errors.append(f"Missing actual_gpu_blocks={prov['actual_gpu_blocks']}")
        if args.expected_gpu_blocks > 0 and prov["actual_gpu_blocks"] != args.expected_gpu_blocks:
            integrity_errors.append(
                f"actual_gpu_blocks={prov['actual_gpu_blocks']} != expected_gpu_blocks={args.expected_gpu_blocks}"
            )
        if args.mode != "gpu_only":
            if prov["actual_cpu_chunks"] is None or prov["actual_cpu_chunks"] <= 0:
                integrity_errors.append(f"Missing actual_cpu_chunks={prov['actual_cpu_chunks']}")
            if prov["actual_cpu_kv_cache_size_bytes"] is None or prov["actual_cpu_kv_cache_size_bytes"] < int(
                args.cpu_bytes * 0.95
            ):
                integrity_errors.append(
                    f"actual_cpu_kv_cache_size_bytes={prov['actual_cpu_kv_cache_size_bytes']} < 95% of {args.cpu_bytes}"
                )
            if cpu_evicts_status == "missing":
                integrity_errors.append("vllm:kv_offload_cpu_chunk_evictions metric family not registered")
            if args.mode in ("prompt_only", "eager_all", "dual_d"):
                if d2h_gib is None or d2h_gib <= 0:
                    integrity_errors.append(f"Expected d2h_gib > 0 for mode={args.mode}, got {d2h_gib}")
                if h2d_gib is None:
                    integrity_errors.append(f"Missing h2d_gib (None) for mode={args.mode}")
                if not warm_h2d_verified:
                    integrity_errors.append("Warmup H2D verification did not pass")

        integrity = {
            "passed": len(integrity_errors) == 0,
            "errors": integrity_errors,
            "prom_stable": prom_stable,
            "finished_reqs": n_req,
            "expected_reqs": len(reqs),
            "prom_request_success_delta": int(round(prom_req_success)) if prom_req_success is not None else None,
            "prom_request_success_length": length_success_count,
            "prom_finished_reasons": finished_reasons,
            "prom_prompt_tokens_delta": int(round(prom_prompt_tokens)) if prom_prompt_tokens is not None else None,
            "expected_prompt_tokens": expected_total_prompt,
            "prom_prompt_tokens_by_source_sum": int(round(p_src_sum)) if p_src_sum is not None else None,
            "prom_cached_by_source_sum": int(round(cached_by_src_sum)) if cached_by_src_sum is not None else None,
            "prom_generation_tokens_delta": int(round(prom_gen_tokens)) if prom_gen_tokens is not None else None,
            "expected_output_tokens": expected_total_out,
            "sum_req_preemptions": sum_req_preempts,
            "prom_preemptions_delta": int(round(preemptions)) if preemptions is not None else None,
            "stat_logger_records": resume_stats["stat_records"],
            "warmup_h2d_verified": warm_h2d_verified,
            "warmup_h2d_cached_toks": warm_h2d_cached_toks,
            "pinning_warnings_checked_by_parent": False,
            "pinning_warnings": [],
        }

        gaps_ms = [r["max_observed_gap_ms"] for r in req_records]
        wall_end_unix = time.time()
        return {
            "suite_version": SUITE_VERSION,
            "attempt_id": args.attempt_id,
            "wall_start_unix": round(wall_start_unix, 3),
            "wall_end_unix": round(wall_end_unix, 3),
            "experiment_fingerprint": exp_fp,
            "experiment_fingerprint_fields": exp_fp_fields,
            "trace": trace_path.stem,
            "model": args.model,
            "model_revision": model_rev,
            "mode": args.mode,
            "slot_tag": args.slot_tag,
            "cpu_gib": round(args.cpu_bytes / (1 << 30), 1),
            "cpu_bytes": args.cpu_bytes,
            "cache_policy": args.cache_policy,
            "distributed_executor_backend": args.distributed_executor_backend,
            "async_scheduling": args.async_scheduling,
            "stream_interval": args.stream_interval,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "block_size": args.block_size,
            "blocks_per_chunk": args.blocks_per_chunk,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "num_gpu_blocks": args.num_gpu_blocks,
            "expected_gpu_blocks": args.expected_gpu_blocks,
            "diag_enabled": bool(args.diag_out),
            "provenance": prov,
            "integrity": integrity,
            "resume_stat_logger": {k: v for k, v in resume_stats.items() if k != "active"},
            "init_s": round(init_s, 2),
            "user_wall_s": round(user_wall_s, 3),
            "wall_s": round(user_wall_s, 3),
            "drain_wall_s": round(drain_wall_s, 3),
            "engine_pause_wait_ms": engine_pause_wait_ms,
            "prometheus_settle_ms": prometheus_settle_ms,
            "post_completion_wall_ms": post_completion_wall_ms,
            "tail_drain_ms": post_completion_wall_ms,
            "num_reqs": n_req,
            "total_prompt_tokens": total_prompt,
            "total_output_tokens": total_out,
            "output_tok_per_s": round(total_out / user_wall_s, 2),
            "preemptions_total": int(round(preemptions)) if preemptions is not None else None,
            "victim_req_count": len(victims),
            "repeated_preempt_reqs": sum(1 for r in victims if (r["num_preemptions"] or 0) >= 2),
            "reusable_reqs_count": len(reusable_reqs),
            # P0-6: Separated capture metrics + backward-safe alias pointing to prompt-only capture!
            "capture_metrics": capture,
            "reusable_expected_prompt_tok": capture["reusable_expected_prompt_tok"],
            "reusable_expected_output_tok": capture["reusable_expected_output_tok"],
            "all_actual_cached_tok": capture["all_actual_cached_tok"],
            "prompt_reuse_capture_pct": capture["prompt_reuse_capture_pct"],
            "output_reuse_capture_pct": capture["output_reuse_capture_pct_pos_bound"],
            "excess_cached_tokens": capture["excess_cached_tokens"],
            "reuse_capture_pct": capture["prompt_reuse_capture_pct"],
            "causal_gate_stats": {
                "in_window_dep_reqs": len(dep_reqs),
                "causal_delayed_reqs": len(causal_delayed_reqs),
                "causal_delay_ms": summarize_dist([r["causal_delay_ms"] for r in dep_reqs]),
                "submission_jitter_ms": summarize_dist([r["submission_jitter_ms"] for r in req_records]),
                "finish_from_planned_arrival_ms": summarize_dist(
                    [r["finish_from_planned_arrival_ms"] for r in req_records]
                ),
                "dep_chain_finish_from_planned_ms": summarize_dist(
                    [r["finish_from_planned_arrival_ms"] for r in dep_reqs]
                ),
                "makespan_s": round(user_wall_s, 3),
            },
            "cpu_chunk_evictions": cpu_evicts,
            "cpu_chunk_evictions_status": cpu_evicts_status,
            "cpu_chunk_evictions_metric_present": cpu_evicts_status != "missing",
            "d2h_gib": d2h_gib,
            "h2d_gib": h2d_gib,
            "tot_pcie_gib": tot_pcie_gib,
            "eff_d2h_gbps": eff_d2h_gbps,
            "eff_h2d_gbps": eff_h2d_gbps,
            "output_delivery_stats": {
                "num_output_chunks": tot_output_chunks,
                "num_multi_token_chunks": tot_multi_token_chunks,
                "max_tokens_per_chunk": max_tokens_per_chunk,
                "fraction_tokens_in_merged_chunks": round(
                    tot_tokens_in_merged_chunks / max(1, total_out), 4
                ),
            },
            "all_reqs": {
                "ttft_ms": summarize_dist([r["ttft_ms"] for r in req_records]),
                "reusable_reqs_ttft_ms": summarize_dist([r["ttft_ms"] for r in reusable_reqs]),
                "multi_turn_ttft_ms": summarize_dist([r["ttft_ms"] for r in t_later]),
                "e2e_ms": summarize_dist([r["e2e_ms"] for r in req_records]),
                "single_tok_itl_ms": summarize_dist(all_single_itls),
                "max_observed_gap_ms": summarize_dist(gaps_ms),
                "pct_gap_gt_1s": round(100.0 * sum(1 for g in gaps_ms if g > 1000.0) / n_req, 1),
                "pct_gap_gt_5s": round(100.0 * sum(1 for g in gaps_ms if g > 5000.0) / n_req, 1),
                "pct_gap_gt_15s": round(100.0 * sum(1 for g in gaps_ms if g > 15000.0) / n_req, 1),
                "pct_gap_gt_30s": round(100.0 * sum(1 for g in gaps_ms if g > 30000.0) / n_req, 1),
                "pct_gap_gt_60s": round(100.0 * sum(1 for g in gaps_ms if g > 60000.0) / n_req, 1),
                "mean_tot_stall_s": round(float(np.mean(tot_stall_per_req_s)), 2),
            },
            "victim_reqs": {
                "count": len(victims),
                "e2e_ms": summarize_dist([r["e2e_ms"] for r in victims]),
                "max_observed_gap_ms": summarize_dist([r["max_observed_gap_ms"] for r in victims]),
            },
            "prom_delta": prom_delta,
            "requests": req_records,
        }
    finally:
        engine.shutdown()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--attempt-id", default="")
    p.add_argument("--model", default="/root/autodl-tmp/models/Qwen3-32B")
    p.add_argument("--model-revision", default="")
    p.add_argument("--trace", required=True)
    p.add_argument("--mode-order", default="prompt_only,eager_all,dual_d")
    p.add_argument("--mode", default="dual_d")
    p.add_argument("--slot-tag", default="main")
    p.add_argument("--cache-policy", default="lru")
    p.add_argument("--distributed-executor-backend", default="mp", choices=["mp", "uni"])
    p.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--stream-interval", type=int, default=1)
    p.add_argument("--num-gpu-blocks", type=int, default=0)  # 0 = natural GPU KV!
    p.add_argument("--expected-gpu-blocks", type=int, default=0)  # >0 = abort if drifted from Stage 0C
    p.add_argument("--block-size", type=int, default=64)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    p.add_argument("--cpu-bytes", type=int, default=48 * (1 << 30))
    p.add_argument("--blocks-per-chunk", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--max-num-batched-tokens", type=int, default=8192)
    p.add_argument("--diag-out", default="")  # ONLY for Stage 6 standalone diagnostics!
    p.add_argument("--strict-python", action="store_true")
    p.add_argument("--timeout-s", type=int, default=2400)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    if args.worker:
        if not args.attempt_id:
            args.attempt_id = f"att_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        res = asyncio.run(_run_single_worker(args))
        # P0-4: Worker NEVER writes directly to final formal path; writes ONLY to --out-dir (temp path)
        worker_tmp = Path(args.out_dir)
        atomic_write_json(worker_tmp, res)
        if not res["integrity"]["passed"]:
            print(
                f"[INTEGRITY FAILED] {res['slot_tag']} mode={res['mode']}: {res['integrity']['errors']}",
                file=sys.stderr,
                flush=True,
            )
            raise SystemExit(3)
        return

    # Parent orchestrator
    out_dir = Path(args.out_dir)
    log_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    patch_rep = verify_installed_pr79003(require_patched=True)
    env_rep = check_host_environment(min_shm_gib=64.0, disk_path=out_dir)
    if args.strict_python and not env_rep.get("python_recommended_ok", False):
        raise SystemExit(
            f"FATAL: Python {env_rep['python_version']} fails formal vLLM benchmark gate (requires 3.13.13+ or 3.14.4+)"
        )
    model_rev = _resolve_model_revision(args.model, args.model_revision)
    env_fp, _ = compute_env_fingerprint(env_rep, patch_rep, model_revision=model_rev)

    modes = [m.strip() for m in args.mode_order.split(",") if m.strip()]
    script_path = Path(__file__).resolve()
    runner_sha = file_sha256(script_path)
    trace_path = Path(args.trace)
    trace_sha = file_sha256(trace_path)
    trace_stem = trace_path.stem
    cpu_g = args.cpu_bytes // (1 << 30)
    vllm_ver = importlib.metadata.version("vllm")
    diag_script_sha = file_sha256(SUITE_DIR / "h20_diag_scheduler.py")

    print(
        f"\n=== [{args.slot_tag}] trace={trace_stem} cpu={cpu_g}G "
        f"exec={args.distributed_executor_backend} async={args.async_scheduling} "
        f"exp_blocks={args.expected_gpu_blocks} order={modes} ===",
        flush=True,
    )

    for idx, mode in enumerate(modes):
        pos_slot = f"{args.slot_tag}_pos{idx}"
        run_file = out_dir / f"{args.slot_tag}_{trace_stem}_c{cpu_g}G_{mode}.json"
        worker_tmp = out_dir / f".{args.slot_tag}_{trace_stem}_c{cpu_g}G_{mode}.worker_tmp.json"
        slot_log = log_dir / f"{args.slot_tag}_{trace_stem}_c{cpu_g}G_{mode}.log"
        diag_file_str = (
            str(out_dir / f"{args.slot_tag}_{trace_stem}_c{cpu_g}G_{mode}.diag.json")
            if args.diag_out == "AUTO"
            else args.diag_out
        )
        diag_path = Path(diag_file_str) if diag_file_str else None

        expected_fp, _ = compute_experiment_fingerprint(
            runner_sha256=runner_sha,
            prod_files_digest=patch_rep["actual_prod_files_digest"],
            env_fingerprint=env_fp,
            vllm_version=vllm_ver,
            model=args.model,
            model_revision=model_rev,
            trace_sha256=trace_sha,
            mode=mode,
            slot_tag=pos_slot,
            cpu_bytes=args.cpu_bytes,
            cache_policy=args.cache_policy,
            distributed_executor_backend=args.distributed_executor_backend,
            async_scheduling=args.async_scheduling,
            stream_interval=args.stream_interval,
            num_gpu_blocks=args.num_gpu_blocks,
            expected_gpu_blocks=args.expected_gpu_blocks,
            block_size=args.block_size,
            blocks_per_chunk=args.blocks_per_chunk,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
            diag_enabled=bool(diag_path),
            diag_script_sha256=diag_script_sha if diag_path else "",
        )

        if args.skip_existing and run_file.exists():
            action, reason = can_skip_existing_run(
                run_file,
                expected_fp=expected_fp,
                diag_file=diag_path,
                expected_mode=mode,
                expected_trace_sha=trace_sha,
                expected_diag_script_sha=diag_script_sha,
            )
            if action == "skip":
                print(f"[SKIP verified] {run_file.name} ({reason})", flush=True)
                continue
            elif action == "rerun_quarantine":
                bad = run_file.with_suffix(".quarantined.json")
                os.replace(run_file, bad)
                print(f"[QUARANTINED -> {bad.name}; re-running: {reason}]", flush=True)
            elif action == "mismatch_abort":
                raise RuntimeError(
                    f"Refusing to mix mismatched config in {out_dir}! {run_file.name}: {reason}. "
                    "Use a fresh --out-dir for a new experiment version, host, or environment."
                )

        # Clean any stale worker temp / stale diag file before launching fresh attempt
        worker_tmp.unlink(missing_ok=True)
        if diag_path is not None:
            diag_path.unlink(missing_ok=True)

        attempt_id = f"{pos_slot}_{mode}_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        cmd = [
            sys.executable,
            str(script_path),
            "--worker",
            "--attempt-id", attempt_id,
            "--model", args.model,
            "--model-revision", model_rev,
            "--trace", str(trace_path),
            "--mode", mode,
            "--slot-tag", pos_slot,
            "--cache-policy", args.cache_policy,
            "--distributed-executor-backend", args.distributed_executor_backend,
            "--async-scheduling" if args.async_scheduling else "--no-async-scheduling",
            "--stream-interval", str(args.stream_interval),
            "--num-gpu-blocks", str(args.num_gpu_blocks),
            "--expected-gpu-blocks", str(args.expected_gpu_blocks),
            "--block-size", str(args.block_size),
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
            "--cpu-bytes", str(args.cpu_bytes),
            "--blocks-per-chunk", str(args.blocks_per_chunk),
            "--max-model-len", str(args.max_model_len),
            "--max-num-seqs", str(args.max_num_seqs),
            "--max-num-batched-tokens", str(args.max_num_batched_tokens),
            "--out-dir", str(worker_tmp),
        ]
        if args.strict_python:
            cmd.append("--strict-python")
        if diag_path is not None:
            cmd.extend(["--diag-out", str(diag_path)])

        child_env = os.environ.copy()
        child_env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        child_env.pop("PROMETHEUS_MULTIPROC_DIR", None)
        child_env["PYTHONPATH"] = str(SUITE_DIR) + (
            ":" + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else ""
        )

        rc, log_out = run_managed_child(
            cmd,
            slot_log,
            child_env,
            timeout_s=args.timeout_s,
            apply_numa_prefix=True,
            strict_gpu_clear=True,
        )

        if rc != 0:
            if worker_tmp.exists():
                fail_p = run_file.with_suffix(".failed.json")
                os.replace(worker_tmp, fail_p)
            tail = "\n".join(log_out.splitlines()[-40:])
            raise RuntimeError(
                f"Slot {pos_slot} ({mode}) failed (rc={rc}); log={slot_log}\n--- TAIL ---\n{tail}"
            )
        if not worker_tmp.exists():
            raise RuntimeError(f"Worker exited 0 but did not write {worker_tmp}; log={slot_log}")

        # P0-4 & P0-8: Parent validates pinning warnings, fingerprint, integrity, and diag BEFORE atomic publish!
        res = json.loads(worker_tmp.read_text(encoding="utf-8"))
        pin_warns = scan_pinning_warnings(log_out)
        res["integrity"]["pinning_warnings_checked_by_parent"] = True
        res["integrity"]["pinning_warnings"] = pin_warns
        res["slot_log_file"] = str(slot_log.name)

        publish_errors: list[str] = []
        if res.get("experiment_fingerprint") != expected_fp:
            publish_errors.append(
                f"worker fingerprint {str(res.get('experiment_fingerprint'))[:12]} != parent {expected_fp[:12]}"
            )
        if res.get("attempt_id") != attempt_id:
            publish_errors.append(f"worker attempt_id={res.get('attempt_id')} != {attempt_id}")
        if pin_warns:
            publish_errors.append(f"Detected {len(pin_warns)} CUDA host-pinning warning(s)")
        if res["integrity"].get("passed") is not True:
            publish_errors.append(f"worker integrity failed: {res['integrity'].get('errors')}")
        if diag_path is not None:
            d_errs = validate_diag_file(
                diag_path,
                expected_attempt_id=attempt_id,
                expected_mode=mode,
                expected_trace_sha=trace_sha,
                expected_diag_script_sha=diag_script_sha,
                run_wall_start_unix=res.get("wall_start_unix"),
                run_wall_end_unix=res.get("wall_end_unix"),
            )
            if d_errs:
                publish_errors.extend(d_errs)

        if publish_errors:
            res["integrity"]["passed"] = False
            res["integrity"]["errors"].extend(publish_errors)
            fail_p = run_file.with_suffix(".failed.json")
            atomic_write_json(fail_p, res)
            worker_tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"Slot {pos_slot} ({mode}) failed parent verification -> {fail_p}:\n  "
                + "\n  ".join(publish_errors)
            )

        # Atomic final publication ONLY after full parent verification succeeds!
        atomic_write_json(run_file, res)
        worker_tmp.unlink(missing_ok=True)

        a = res["all_reqs"]
        d2h_s = f"{res['d2h_gib']:.1f}G" if res["d2h_gib"] is not None else "N/A"
        h2d_s = f"{res['h2d_gib']:.1f}G" if res["h2d_gib"] is not None else "N/A"
        cp_s = f"{res['prompt_reuse_capture_pct']:.1f}%" if res["prompt_reuse_capture_pct"] is not None else "N/A"
        print(
            f"[DONE] {res['slot_tag']} {res['trace']} mode={res['mode']:11s} cpu={res['cpu_gib']:4.0f}G | "
            f"out={res['output_tok_per_s']:6.1f} tok/s wall={res['user_wall_s']:5.1f}s "
            f"pause={res['engine_pause_wait_ms']:4.0f}ms settle={res['prometheus_settle_ms']:4.0f}ms | "
            f"E2E95={a['e2e_ms']['p95']/1000:5.1f}s G95={a['max_observed_gap_ms']['p95']/1000:5.1f}s "
            f">5s={a['pct_gap_gt_5s']:4.1f}% Stl={a['mean_tot_stall_s']:4.1f}s | "
            f"Pre={res['preemptions_total']} Rep={res['repeated_preempt_reqs']} C_p={cp_s} "
            f"Evict={res['cpu_chunk_evictions']}({res['cpu_chunk_evictions_status'][:3]}) "
            f"D2H={d2h_s} H2D={h2d_s}",
            flush=True,
        )


if __name__ == "__main__":
    main()
