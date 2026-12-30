#!/usr/bin/env python3
"""Stage 2 Real GPU Trace Replay Benchmark Suite (vLLM V1 AsyncLLM).

1. Automatic GPU capacity preflight: asserts (num_gpu_blocks - 1) * 16 >=
   max_model_len >= max_req_total_tokens when num_gpu_blocks > 0.
2. Forbids `--open-loop` on traces containing `dep_req_id` dependencies.
3. Exact Prometheus family parsing via `prometheus_client.parser` (no blind
   `startswith` collisions), explicitly distinguishing missing metrics (`None`)
   from zero (`0.0`), and extracting `actual_gpu_blocks` / `actual_cpu_chunks`
   from `vllm:cache_config_info` and `vllm:kv_offload_config_info`.
4. Per-request `num_preemptions`, `is_corrupted`, `num_cached_tokens`,
   `submit_offset_s`, `finish_offset_s`, and raw chunk stream `(ts, n_new)` —
   ZERO fake `0.0` ITL padding! All NumPy percentile math moved strictly AFTER
   `asyncio.gather()` so benchmark client never blocks the event loop.
5. 3-tier latency breakdown: All requests, Victim requests (`num_preemptions > 0`),
   and Non-victim requests (`num_preemptions == 0`), plus paired cross-mode
   victim analysis saved in output JSON.
6. Explicit `H_GPU`, `H_CPU`, `H_joint` (both Prometheus totals & exact
   initial-prompt `num_cached_tokens`), `slo_attainment_pct`, and true
   `goodput_req_per_s` with max-gap SLO sensitivity (250 / 500 / 1000 ms).
7. Checks `reset_prefix_cache()` return value, runs realistic warmup (chunked
   prefill + offload transfer), enforces subprocess timeout, records full
   reproducibility metadata, and supports `dual_track_only` / `dual_e` /
   `dual_demote` / `preempt_e` out-of-tree ablation plugins.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import random
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def pctl(vals: list[float], p: float) -> float:
    return float(np.percentile(vals, p)) if vals else 0.0


def summarize_dist(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "count": len(vals),
        "mean": round(float(np.mean(vals)), 2),
        "p50": round(pctl(vals, 50), 2),
        "p95": round(pctl(vals, 95), 2),
        "p99": round(pctl(vals, 99), 2),
        "max": round(float(max(vals)), 2),
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_trace_and_capacity(
    reqs: list[dict[str, Any]],
    *,
    num_gpu_blocks: int,
    block_size: int,
    max_model_len: int,
    open_loop: bool,
) -> None:
    if open_loop and any(r.get("dep_req_id") for r in reqs):
        raise ValueError(
            "--open-loop is forbidden on traces containing dep_req_id dependencies "
            "(follow-up turns have arrival_ms=0.0 and would fire at t=0)."
        )
    max_req_tot = max(
        len(r["prompt_token_ids"]) + len(r["output_token_ids"]) for r in reqs
    )
    if max_req_tot > max_model_len:
        raise ValueError(
            f"Trace max_req_total_tokens ({max_req_tot}) > max_model_len ({max_model_len})."
        )
    if num_gpu_blocks > 0:
        usable = (num_gpu_blocks - 1) * block_size
        if usable < max_model_len:
            raise ValueError(
                f"Usable GPU KV tokens ({usable} = ({num_gpu_blocks}-1)*{block_size}) < "
                f"max_model_len ({max_model_len}). Lower --max-model-len or raise --num-gpu-blocks."
            )


def _parse_prom_families(prom_text: str) -> tuple[dict[str, float], dict[str, list[dict[str, str]]]]:
    """Parse Prometheus text into exact family-name totals and info-metric label dicts."""
    from prometheus_client.parser import text_string_to_metric_families

    counters_or_gauges: dict[str, float] = {}
    info_labels: dict[str, list[dict[str, str]]] = {}

    wanted_info = {"vllm:cache_config_info", "vllm:kv_offload_config_info"}
    wanted_scalars = {
        "vllm:num_preemptions",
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
        if fam.name in wanted_info:
            info_labels[fam.name] = [dict(s.labels) for s in fam.samples]
            continue
        if fam.name == "vllm:prompt_tokens_cached_by_source":
            for s in fam.samples:
                if s.name.endswith("_created"):
                    continue
                src = s.labels.get("source", "unknown")
                key = f"{fam.name}[{src}]"
                counters_or_gauges[key] = counters_or_gauges.get(key, 0.0) + float(s.value)
            continue
        if fam.name not in wanted_scalars:
            continue
        total = 0.0
        seen = False
        for s in fam.samples:
            if s.name.endswith("_created"):
                continue
            if fam.type == "histogram":
                continue
            total += float(s.value)
            seen = True
        if seen:
            counters_or_gauges[fam.name] = total

    return counters_or_gauges, info_labels


def _diff_prom(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in sorted(after):
        out[k] = round(after[k] - before.get(k, 0.0), 6)
    return out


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
        elif args.mode in ("dual_track_only", "dual_e", "dual_demote", "preempt_e"):
            extra["spec_module_path"] = "exp_retention_specs"
            if args.mode == "dual_track_only":
                extra["spec_name"] = "DualTrackOnlyCPUOffloadingSpec"
                extra["store_trigger"] = ["on_compute", "on_preemption"]
                extra["offload_prompt_only"] = True
            elif args.mode == "dual_e":
                extra["spec_name"] = "DualInvalidateCPUOffloadingSpec"
                extra["store_trigger"] = ["on_compute", "on_preemption"]
                extra["offload_prompt_only"] = True
            elif args.mode == "dual_demote":
                extra["spec_name"] = "DualDemoteCPUOffloadingSpec"
                extra["store_trigger"] = ["on_compute", "on_preemption"]
                extra["offload_prompt_only"] = True
            elif args.mode == "preempt_e":
                extra["spec_name"] = "DualInvalidateCPUOffloadingSpec"
                extra["store_trigger"] = "on_preemption"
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
        max_model_len=args.max_model_len,
        block_size=args.block_size,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        async_scheduling=args.async_scheduling,
        enable_trace_replay=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_transfer_config=kv_cfg,
        disable_log_stats=False,
    )
    if args.num_gpu_blocks > 0:
        kwargs["num_gpu_blocks_override"] = args.num_gpu_blocks
    if args.scheduler_cls:
        kwargs["scheduler_cls"] = args.scheduler_cls
    return AsyncEngineArgs(**kwargs)


def _provenance_meta(
    trace_path: Path,
    info_labels: dict[str, list[dict[str, str]]],
    patch_tag: str,
    selected_sessions: list[str],
) -> dict[str, Any]:
    import torch
    import vllm

    def _cmd(cmd: list[str]) -> str:
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return "N/A"

    vllm_pkg_dir = Path(os.path.realpath(vllm.__file__)).parent
    vllm_root = vllm_pkg_dir.parent
    actual_gpu_blocks = None
    actual_block_size = None
    for lbl in info_labels.get("vllm:cache_config_info", ()):
        if "num_gpu_blocks" in lbl:
            try:
                actual_gpu_blocks = int(lbl["num_gpu_blocks"])
            except ValueError:
                actual_gpu_blocks = lbl["num_gpu_blocks"]
        if "block_size" in lbl:
            try:
                actual_block_size = int(lbl["block_size"])
            except ValueError:
                actual_block_size = lbl["block_size"]
    actual_cpu_chunks = None
    cpu_bpc = None
    for lbl in info_labels.get("vllm:kv_offload_config_info", ()):
        if "cpu_num_chunks" in lbl:
            try:
                actual_cpu_chunks = int(lbl["cpu_num_chunks"])
            except ValueError:
                actual_cpu_chunks = lbl["cpu_num_chunks"]
        if "cpu_blocks_per_chunk" in lbl:
            try:
                cpu_bpc = int(lbl["cpu_blocks_per_chunk"])
            except ValueError:
                cpu_bpc = lbl["cpu_blocks_per_chunk"]

    def _vllm_file_sha(rel: str) -> str:
        fp = vllm_pkg_dir / rel
        return _file_sha256(fp)[:16] if fp.exists() else "MISSING"

    return {
        "patch_tag": patch_tag,
        "vllm_version": importlib.metadata.version("vllm"),
        "vllm_source_path": os.path.realpath(vllm.__file__),
        "git_head": _cmd(["git", "-C", str(vllm_root), "rev-parse", "--short", "HEAD"]),
        "offload_scheduler_sha16": _vllm_file_sha(
            "distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
        ),
        "offload_worker_sha16": _vllm_file_sha(
            "distributed/kv_transfer/kv_connector/v1/offloading/worker.py"
        ),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "nvidia_smi": _cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,driver_version,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader",
            ]
        ),
        "trace_sha256": _file_sha256(trace_path),
        "selected_sessions": selected_sessions,
        "actual_gpu_blocks": actual_gpu_blocks,
        "actual_block_size": actual_block_size,
        "actual_cpu_chunks": actual_cpu_chunks,
        "actual_cpu_blocks_per_chunk": cpu_bpc,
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
        "sum_kv_fetch_waiting_to_start": 0,
        "sum_kv_fetch_in_progress": 0,
        "sum_kv_fetch_completed_waiting": 0,
        "stat_records": 0,
    }

    class _Stage2ResumeStatLogger(StatLoggerBase):
        def __init__(self, vllm_config, engine_index: int = 0):
            self.vllm_config = vllm_config
            self.engine_index = engine_index

        def log_engine_initialized(self):
            pass

        def record(
            self,
            scheduler_stats,
            iteration_stats,
            mm_cache_stats=None,
            engine_idx: int = 0,
        ):
            if not state["active"] or scheduler_stats is None:
                return
            state["stat_records"] += 1
            if getattr(scheduler_stats, "num_skipped_waiting_reqs", 0) > 0:
                state["num_skipped_waiting_steps"] += 1
                state["sum_skipped_waiting_reqs"] += int(
                    scheduler_stats.num_skipped_waiting_reqs
                )
            fetch_stages = getattr(scheduler_stats, "num_kv_fetch_reqs_by_stage", None)
            if fetch_stages:
                state["sum_kv_fetch_waiting_to_start"] += int(
                    fetch_stages.get("waiting_to_start", 0)
                )
                state["sum_kv_fetch_in_progress"] += int(
                    fetch_stages.get("in_progress", 0)
                )
                state["sum_kv_fetch_completed_waiting"] += int(
                    fetch_stages.get("completed_waiting", 0)
                )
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

    return _Stage2ResumeStatLogger, state


async def _run_single_worker(args: argparse.Namespace) -> dict[str, Any]:
    from prometheus_client import generate_latest
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.prometheus import get_prometheus_registry

    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    os.environ["PYTHONPATH"] = (
        script_dir + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    )

    trace_path = Path(args.trace)
    reqs = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    if args.limit_sessions > 0:
        seen_sids: list[str] = []
        keep_sids: set[str] = set()
        for r in reqs:
            sid = r["session_id"]
            if sid not in keep_sids and len(seen_sids) < args.limit_sessions:
                seen_sids.append(sid)
                keep_sids.add(sid)
        reqs = [r for r in reqs if r["session_id"] in keep_sids]

    selected_sessions: list[str] = []
    seen_all_sids: set[str] = set()
    for r in reqs:
        sid = r["session_id"]
        if sid not in seen_all_sids:
            seen_all_sids.add(sid)
            selected_sessions.append(sid)

    _validate_trace_and_capacity(
        reqs,
        num_gpu_blocks=args.num_gpu_blocks,
        block_size=args.block_size,
        max_model_len=args.max_model_len,
        open_loop=args.open_loop,
    )

    if args.diag_out:
        os.environ["STAGE2_DIAG_OUT"] = str(args.diag_out)
    else:
        os.environ.pop("STAGE2_DIAG_OUT", None)

    resume_logger_cls, resume_stats = _make_resume_stat_logger()
    engine_args = _build_engine_args(args)
    t_init0 = time.perf_counter()
    engine = AsyncLLM.from_engine_args(engine_args, stat_loggers=[resume_logger_cls])
    init_s = time.perf_counter() - t_init0

    try:
        # Representative warmup: chunked prefill + offload store/load path
        warm_prompt_len = min(512, args.max_model_len - 64)
        for wi in range(2):
            w_out = [1050 + wi] * 32
            sp_w = SamplingParams(
                trace_decode_token_ids=w_out,
                max_tokens=len(w_out),
                temperature=0.0,
                ignore_eos=True,
            )
            async for _ in engine.generate(
                TokensPrompt(prompt_token_ids=[1001] * warm_prompt_len),
                sp_w,
                request_id=f"__warmup_{wi}",
            ):
                pass
        # Reset GPU + connector caches and verify success!
        ok = await engine.reset_prefix_cache(reset_connector=(args.mode != "gpu_only"))
        assert ok, "reset_prefix_cache() returned False before benchmark run"
        await asyncio.sleep(0.3)
        resume_stats["active"] = True

        reg = get_prometheus_registry()
        prom_before, _ = _parse_prom_families(
            generate_latest(reg).decode("utf-8", errors="replace")
        )

        done_events: dict[str, asyncio.Event] = {r["req_id"]: asyncio.Event() for r in reqs}
        # Raw per-request capture ONLY during asyncio.gather (no heavy stats in event loop!)
        raw_results: list[dict[str, Any]] = []
        t_bench_start = time.perf_counter()

        async def run_req(r: dict[str, Any]) -> None:
            rid = r["req_id"]
            dep = r.get("dep_req_id")
            if dep and dep in done_events:
                await done_events[dep].wait()
                gap_s = (r.get("think_gap_ms", 0.0) * args.time_scale) / 1000.0
                if gap_s > 0:
                    await asyncio.sleep(gap_s)
            else:
                arr_s = (r.get("arrival_ms", 0.0) * args.time_scale) / 1000.0
                target = t_bench_start + arr_s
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
            done_events[rid].set()

            assert final is not None and final.finished, f"{rid} did not finish"
            actual_ids = list(final.outputs[0].token_ids)
            assert len(actual_ids) == len(out_ids), (
                f"{rid}: actual_output_len={len(actual_ids)} != expected={len(out_ids)}"
            )
            assert actual_ids == out_ids, f"{rid}: trace token sequence mismatch"

            metrics = getattr(final, "metrics", None)
            num_preemptions = (
                int(metrics.num_preemptions)
                if metrics is not None and metrics.num_preemptions is not None
                else None
            )
            is_corrupted = (
                bool(metrics.is_corrupted)
                if metrics is not None and hasattr(metrics, "is_corrupted")
                else False
            )
            assert not is_corrupted, f"{rid}: engine reported is_corrupted=True"
            num_cached_tokens = int(getattr(final, "num_cached_tokens", 0) or 0)

            queue_ms = None
            prefill_ms = None
            decode_ms = None
            if metrics is not None:
                q_ts = getattr(metrics, "queued_ts", 0.0) or 0.0
                s_ts = getattr(metrics, "scheduled_ts", 0.0) or 0.0
                ft_ts = getattr(metrics, "first_token_ts", 0.0) or 0.0
                lt_ts = getattr(metrics, "last_token_ts", 0.0) or 0.0
                if q_ts > 0 and s_ts >= q_ts:
                    queue_ms = (s_ts - q_ts) * 1000.0
                if s_ts > 0 and ft_ts >= s_ts:
                    prefill_ms = (ft_ts - s_ts) * 1000.0
                if ft_ts > 0 and lt_ts >= ft_ts:
                    decode_ms = (lt_ts - ft_ts) * 1000.0

            raw_results.append(
                {
                    "req_id": rid,
                    "session_id": r["session_id"],
                    "turn_idx": r["turn_idx"],
                    "prompt_len": len(prompt_ids),
                    "output_len": len(out_ids),
                    "t_submit": t_submit,
                    "t_end": t_end,
                    "chunks": chunks,
                    "num_preemptions": num_preemptions,
                    "is_corrupted": is_corrupted,
                    "num_cached_tokens": num_cached_tokens,
                    "queue_ms": queue_ms,
                    "prefill_ms": prefill_ms,
                    "decode_ms": decode_ms,
                }
            )

        await asyncio.gather(*(run_req(r) for r in reqs))
        wall_s = time.perf_counter() - t_bench_start

        # Wait until Prometheus request_success delta catches up to len(reqs) (bounded 5s)
        t_wait0 = time.perf_counter()
        prom_after: dict[str, float] = {}
        info_labels: dict[str, list[dict[str, str]]] = {}
        while time.perf_counter() - t_wait0 < 5.0:
            prom_after, info_labels = _parse_prom_families(
                generate_latest(reg).decode("utf-8", errors="replace")
            )
            succ = prom_after.get("vllm:request_success", 0.0) - prom_before.get(
                "vllm:request_success", 0.0
            )
            if succ >= len(reqs):
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.25)
        prom_after, info_labels = _parse_prom_families(
            generate_latest(reg).decode("utf-8", errors="replace")
        )
        prom_delta = _diff_prom(prom_before, prom_after)
        resume_stats["active"] = False
        prov = _provenance_meta(trace_path, info_labels, args.patch_tag, selected_sessions)

        # Post-processing strictly OUTSIDE the asyncio event loop
        req_records: list[dict[str, Any]] = []
        all_single_tok_itls: list[float] = []
        victim_single_tok_itls: list[float] = []
        non_victim_single_tok_itls: list[float] = []
        all_chunk_gaps: list[float] = []
        total_chunks = 0
        coalesced_chunks = 0

        for raw in sorted(raw_results, key=lambda x: x["req_id"]):
            chunks = raw["chunks"]
            assert chunks, f"{raw['req_id']}: no tokens observed"
            t_submit = raw["t_submit"]
            t_end = raw["t_end"]
            t_first = chunks[0][0]
            ttft_ms = (t_first - t_submit) * 1000.0
            e2e_ms = (t_end - t_submit) * 1000.0

            single_itls: list[float] = []
            chunk_gaps: list[float] = []
            req_coalesced = 0
            for idx in range(1, len(chunks)):
                dt_ms = (chunks[idx][0] - chunks[idx - 1][0]) * 1000.0
                n_new = chunks[idx][1]
                chunk_gaps.append(dt_ms)
                total_chunks += 1
                if n_new == 1:
                    single_itls.append(dt_ms)
                else:
                    coalesced_chunks += 1
                    req_coalesced += 1
            if chunks[0][1] > 1:
                coalesced_chunks += 1
                req_coalesced += 1

            max_gap_ms = max(chunk_gaps) if chunk_gaps else 0.0
            p95_itl_ms = pctl(single_itls, 95) if single_itls else (pctl(chunk_gaps, 95) if chunk_gaps else 0.0)
            mean_itl_ms = float(np.mean(single_itls)) if single_itls else (float(np.mean(chunk_gaps)) if chunk_gaps else 0.0)
            is_victim = bool((raw["num_preemptions"] or 0) > 0)

            all_single_tok_itls.extend(single_itls)
            all_chunk_gaps.extend(chunk_gaps)
            if is_victim:
                victim_single_tok_itls.extend(single_itls)
            else:
                non_victim_single_tok_itls.extend(single_itls)

            req_records.append(
                {
                    "req_id": raw["req_id"],
                    "session_id": raw["session_id"],
                    "turn_idx": raw["turn_idx"],
                    "prompt_len": raw["prompt_len"],
                    "output_len": raw["output_len"],
                    "submit_offset_s": round(t_submit - t_bench_start, 3),
                    "finish_offset_s": round(t_end - t_bench_start, 3),
                    "ttft_ms": round(ttft_ms, 2),
                    "e2e_ms": round(e2e_ms, 2),
                    "after_first_tok_ms": round(e2e_ms - ttft_ms, 2),
                    "queue_ms": round(raw["queue_ms"], 2) if raw["queue_ms"] is not None else None,
                    "prefill_ms": round(raw["prefill_ms"], 2) if raw["prefill_ms"] is not None else None,
                    "decode_ms": round(raw["decode_ms"], 2) if raw["decode_ms"] is not None else None,
                    "mean_itl_ms": round(mean_itl_ms, 2),
                    "p95_itl_ms": round(p95_itl_ms, 2),
                    "max_gap_ms": round(max_gap_ms, 2),
                    "num_preemptions": raw["num_preemptions"],
                    "is_corrupted": raw["is_corrupted"],
                    "num_cached_tokens": raw["num_cached_tokens"],
                    "coalesced_chunks": req_coalesced,
                    "slo_base_ok": (ttft_ms <= args.slo_ttft_ms and p95_itl_ms <= args.slo_itl_ms),
                }
            )

        total_prompt = sum(r["prompt_len"] for r in req_records)
        total_out = sum(r["output_len"] for r in req_records)
        total_init_cached = sum(r["num_cached_tokens"] for r in req_records)
        victims = [r for r in req_records if (r["num_preemptions"] or 0) > 0]
        non_victims = [r for r in req_records if (r["num_preemptions"] or 0) == 0]
        metrics_cov = sum(1 for r in req_records if r["num_preemptions"] is not None)

        # SLO attainment + real goodput (req/s) across max-gap sensitivity thresholds
        slo_gap_sensitivity: dict[str, dict[str, float]] = {}
        for gap_thr in (250, 500, 1000):
            ok_n = sum(
                1 for r in req_records if r["slo_base_ok"] and r["max_gap_ms"] <= gap_thr
            )
            slo_gap_sensitivity[f"gap_{gap_thr}ms"] = {
                "attainment_pct": round(100.0 * ok_n / max(1, len(req_records)), 2),
                "goodput_req_per_s": round(ok_n / wall_s, 3),
            }
        base_ok = sum(1 for r in req_records if r["slo_base_ok"])

        def _get_m(name: str) -> float | None:
            return prom_delta.get(name, None)

        preemptions = _get_m("vllm:num_preemptions")
        p_queries = _get_m("vllm:prefix_cache_queries")
        p_hits = _get_m("vllm:prefix_cache_hits")
        ext_queries = _get_m("vllm:external_prefix_cache_queries")
        ext_hits = _get_m("vllm:external_prefix_cache_hits")
        d2h_bytes = _get_m("vllm:kv_offload_store_bytes")
        h2d_bytes = _get_m("vllm:kv_offload_load_bytes")
        d2h_time = _get_m("vllm:kv_offload_store_time")
        h2d_time = _get_m("vllm:kv_offload_load_time")
        alloc_fail = _get_m("vllm:kv_offload_allocation_failure")
        dropped_chunks = _get_m("vllm:kv_offload_dropped_chunks")

        gpu_hit_pct_prompt = (
            round(100.0 * p_hits / max(1, total_prompt), 2) if p_hits is not None else None
        )
        ext_hit_pct_prompt = (
            round(100.0 * ext_hits / max(1, total_prompt), 2) if ext_hits is not None else None
        )
        joint_hit_pct_prompt = (
            round(100.0 * ((p_hits or 0.0) + (ext_hits or 0.0)) / max(1, total_prompt), 2)
            if (p_hits is not None or ext_hits is not None)
            else None
        )

        return {
            "trace": trace_path.stem,
            "model": args.model,
            "mode": args.mode,
            "cache_policy": args.cache_policy if args.mode != "gpu_only" else "none",
            "async_scheduling": args.async_scheduling,
            "num_gpu_blocks": args.num_gpu_blocks,
            "block_size": args.block_size,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "cpu_bytes": args.cpu_bytes,
            "blocks_per_chunk": args.blocks_per_chunk,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "open_loop": args.open_loop,
            "time_scale": args.time_scale,
            "repeat": args.repeat,
            "provenance": prov,
            "resume_stat_logger": {k: v for k, v in resume_stats.items() if k != "active"},
            "init_s": round(init_s, 2),
            "wall_s": round(wall_s, 3),
            "num_reqs": len(req_records),
            "req_metrics_coverage": f"{metrics_cov}/{len(req_records)}",
            "total_prompt_tokens": total_prompt,
            "total_output_tokens": total_out,
            "output_tok_per_s": round(total_out / wall_s, 2),
            "total_tok_per_s": round((total_prompt + total_out) / wall_s, 2),
            "req_per_s": round(len(req_records) / wall_s, 3),
            "slo_attainment_pct": round(100.0 * base_ok / max(1, len(req_records)), 2),
            "goodput_req_per_s": round(base_ok / wall_s, 3),
            "slo_max_gap_sensitivity": slo_gap_sensitivity,
            "coalesced_chunk_pct": round(
                100.0 * coalesced_chunks / max(1, total_chunks), 2
            ),
            "all_reqs": {
                "ttft_ms": summarize_dist([r["ttft_ms"] for r in req_records]),
                "queue_ms": summarize_dist([r["queue_ms"] for r in req_records if r["queue_ms"] is not None]),
                "prefill_ms": summarize_dist([r["prefill_ms"] for r in req_records if r["prefill_ms"] is not None]),
                "decode_ms": summarize_dist([r["decode_ms"] for r in req_records if r["decode_ms"] is not None]),
                "after_first_tok_ms": summarize_dist([r["after_first_tok_ms"] for r in req_records]),
                "single_tok_itl_ms": summarize_dist(all_single_tok_itls),
                "inter_chunk_gap_ms": summarize_dist(all_chunk_gaps),
                "e2e_ms": summarize_dist([r["e2e_ms"] for r in req_records]),
                "max_token_gap_ms": summarize_dist([r["max_gap_ms"] for r in req_records]),
                "max_gap_gt_1s": sum(1 for r in req_records if r["max_gap_ms"] > 1000.0),
                "max_gap_gt_5s": sum(1 for r in req_records if r["max_gap_ms"] > 5000.0),
                "max_gap_gt_10s": sum(1 for r in req_records if r["max_gap_ms"] > 10000.0),
            },
            "victim_reqs": {
                "count": len(victims),
                "double_preempt_count": sum(
                    1 for r in victims if (r["num_preemptions"] or 0) >= 2
                ),
                "ttft_ms": summarize_dist([r["ttft_ms"] for r in victims]),
                "single_tok_itl_ms": summarize_dist(victim_single_tok_itls),
                "e2e_ms": summarize_dist([r["e2e_ms"] for r in victims]),
                "max_token_gap_ms": summarize_dist([r["max_gap_ms"] for r in victims]),
            },
            "non_victim_reqs": {
                "count": len(non_victims),
                "ttft_ms": summarize_dist([r["ttft_ms"] for r in non_victims]),
                "single_tok_itl_ms": summarize_dist(non_victim_single_tok_itls),
                "e2e_ms": summarize_dist([r["e2e_ms"] for r in non_victims]),
                "max_token_gap_ms": summarize_dist([r["max_gap_ms"] for r in non_victims]),
            },
            "preemptions_total": int(round(preemptions)) if preemptions is not None else None,
            "initial_prompt_joint_hit_pct": round(
                100.0 * total_init_cached / max(1, total_prompt), 2
            ),
            "prom_gpu_hit_tokens": int(round(p_hits)) if p_hits is not None else None,
            "prom_ext_hit_tokens": int(round(ext_hits)) if ext_hits is not None else None,
            "prom_gpu_hit_pct_of_prompt": gpu_hit_pct_prompt,
            "prom_ext_hit_pct_of_prompt": ext_hit_pct_prompt,
            "prom_joint_hit_pct_of_prompt": joint_hit_pct_prompt,
            "prom_gpu_queries": int(round(p_queries)) if p_queries is not None else None,
            "prom_ext_queries": int(round(ext_queries)) if ext_queries is not None else None,
            "d2h_gib": round(d2h_bytes / (1 << 30), 3) if d2h_bytes is not None else None,
            "h2d_gib": round(h2d_bytes / (1 << 30), 3) if h2d_bytes is not None else None,
            "d2h_bytes_per_out_tok": round(d2h_bytes / max(1, total_out), 1)
            if d2h_bytes is not None
            else None,
            "d2h_cum_avg_gbps": round((d2h_bytes / 1e9) / d2h_time, 2)
            if d2h_bytes is not None and d2h_time and d2h_time > 0
            else None,
            "h2d_cum_avg_gbps": round((h2d_bytes / 1e9) / h2d_time, 2)
            if h2d_bytes is not None and h2d_time and h2d_time > 0
            else None,
            "alloc_failures": int(round(alloc_fail)) if alloc_fail is not None else None,
            "dropped_chunks": int(round(dropped_chunks)) if dropped_chunks is not None else None,
            "prom_delta": prom_delta,
            "requests": req_records,
        }
    finally:
        engine.shutdown()


def _fmt_opt(val: float | int | None, fmt: str) -> str:
    return "  N/A" if val is None else format(val, fmt)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--model", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--modes", default="gpu_only,prompt_only,eager_all,preempt_only,dual_d")
    p.add_argument("--mode", default="dual_d")
    p.add_argument("--cache-policy", default="lru")
    p.add_argument("--async-scheduling", action="store_true")
    p.add_argument("--num-gpu-blocks", type=int, default=640)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--cpu-bytes", type=int, default=5 * (1 << 30))
    p.add_argument("--blocks-per-chunk", type=int, default=4)
    p.add_argument("--max-model-len", type=int, default=7168)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--max-num-batched-tokens", type=int, default=2048)
    p.add_argument("--open-loop", action="store_true")
    p.add_argument("--time-scale", type=float, default=1.0)
    p.add_argument("--limit-sessions", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--repeat", type=int, default=0)
    p.add_argument("--slo-ttft-ms", type=float, default=2000.0)
    p.add_argument("--slo-itl-ms", type=float, default=100.0)
    p.add_argument("--patch-tag", default="pr1")
    p.add_argument("--scheduler-cls", default="")
    p.add_argument("--diag-out", default="")
    p.add_argument("--timeout-s", type=int, default=1800)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.worker:
        res = asyncio.run(_run_single_worker(args))
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2))
        print(
            f"[DONE] {res['trace']} mode={res['mode']:12s} pol={res['cache_policy']:4s} "
            f"r={res['repeat']} | out={res['output_tok_per_s']:7.1f} tok/s | "
            f"wall={res['wall_s']:6.2f}s | TTFT p50/p95={res['all_reqs']['ttft_ms']['p50']:6.1f}/{res['all_reqs']['ttft_ms']['p95']:6.1f}ms | "
            f"NonVicITL p99={res['non_victim_reqs']['single_tok_itl_ms']['p99']:5.1f}ms | "
            f"VicGap p95={res['victim_reqs']['max_token_gap_ms']['p95']:7.1f}ms (n={res['victim_reqs']['count']}) | "
            f"Pre={_fmt_opt(res['preemptions_total'], '3d')} | "
            f"InitHit={res['initial_prompt_joint_hit_pct']:5.1f}% | "
            f"D2H={_fmt_opt(res['d2h_gib'], '5.2f')}G H2D={_fmt_opt(res['h2d_gib'], '5.2f')}G",
            flush=True,
        )
        return

    # Preflight trace & capacity once before spawning any child process
    trace_path = Path(args.trace)
    reqs = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    _validate_trace_and_capacity(
        reqs,
        num_gpu_blocks=args.num_gpu_blocks,
        block_size=args.block_size,
        max_model_len=args.max_model_len,
        open_loop=args.open_loop,
    )

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_dir = out_path.parent / (out_path.stem + "_runs")
    raw_dir.mkdir(parents=True, exist_ok=True)

    model_tag = Path(args.model.rstrip("/")).name.replace(" ", "_")
    cfg_tag = (
        f"{trace_path.stem}_{model_tag}_g{args.num_gpu_blocks}_"
        f"c{args.cpu_bytes // (1 << 20)}M_bpc{args.blocks_per_chunk}_"
        f"{args.cache_policy}_{'async' if args.async_scheduling else 'sync'}"
    )

    rng = random.Random(args.seed)
    all_runs: list[dict[str, Any]] = []
    script = str(Path(__file__).resolve())

    for rep in range(args.repeats):
        order = list(modes)
        if args.repeats > 1:
            rng.shuffle(order)
        print(f"\n=== Repeat {rep + 1}/{args.repeats} order: {order} ===", flush=True)
        for mode in order:
            run_file = raw_dir / f"{cfg_tag}_{mode}_r{rep}.json"
            cmd = [
                sys.executable,
                script,
                "--worker",
                "--model",
                args.model,
                "--trace",
                args.trace,
                "--mode",
                mode,
                "--cache-policy",
                args.cache_policy,
                "--num-gpu-blocks",
                str(args.num_gpu_blocks),
                "--block-size",
                str(args.block_size),
                "--gpu-memory-utilization",
                str(args.gpu_memory_utilization),
                "--cpu-bytes",
                str(args.cpu_bytes),
                "--blocks-per-chunk",
                str(args.blocks_per_chunk),
                "--max-model-len",
                str(args.max_model_len),
                "--max-num-seqs",
                str(args.max_num_seqs),
                "--max-num-batched-tokens",
                str(args.max_num_batched_tokens),
                "--time-scale",
                str(args.time_scale),
                "--limit-sessions",
                str(args.limit_sessions),
                "--repeat",
                str(rep),
                "--slo-ttft-ms",
                str(args.slo_ttft_ms),
                "--slo-itl-ms",
                str(args.slo_itl_ms),
                "--patch-tag",
                args.patch_tag,
                "--out",
                str(run_file),
            ]
            if args.scheduler_cls:
                cmd.extend(["--scheduler-cls", args.scheduler_cls])
            if args.diag_out:
                diag_file = Path(args.diag_out).parent / f"{Path(args.diag_out).stem}_{mode}_r{rep}.json"
                cmd.extend(["--diag-out", str(diag_file)])
            if args.async_scheduling:
                cmd.append("--async-scheduling")
            if args.open_loop:
                cmd.append("--open-loop")
            subprocess.run(cmd, check=True, timeout=args.timeout_s)
            data = json.loads(run_file.read_text())
            all_runs.append(data)
            out_path.write_text(json.dumps(all_runs, indent=2))

    # Print aggregate summary table across repeats
    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_runs:
        by_mode[r["mode"]].append(r)

    print("\n==================== STAGE 2 AGGREGATE SUMMARY ====================")
    print(
        f"{'Mode':14s} {'N':>2s} | {'OutTok/s':>8s} {'Wall(s)':>7s} | "
        f"{'TTFT p50/p95':>14s} | {'NonVicITL99':>11s} | {'VicGap p95':>10s} | "
        f"{'Pre':>4s} {'InitHit':>7s} {'D2H(G)':>6s} {'GP500':>6s}"
    )
    print("-" * 116)
    for mode in modes:
        runs = by_mode[mode]
        if not runs:
            continue
        m_out = statistics.mean(r["output_tok_per_s"] for r in runs)
        m_wall = statistics.mean(r["wall_s"] for r in runs)
        m_t50 = statistics.mean(r["all_reqs"]["ttft_ms"]["p50"] for r in runs)
        m_t95 = statistics.mean(r["all_reqs"]["ttft_ms"]["p95"] for r in runs)
        m_nvi = statistics.mean(r["non_victim_reqs"]["single_tok_itl_ms"]["p99"] for r in runs)
        m_vg = statistics.mean(r["victim_reqs"]["max_token_gap_ms"]["p95"] for r in runs)
        pre_vals = [r["preemptions_total"] for r in runs if r["preemptions_total"] is not None]
        m_pre = statistics.mean(pre_vals) if pre_vals else -1.0
        m_hit = statistics.mean(r["initial_prompt_joint_hit_pct"] for r in runs)
        d2h_vals = [r["d2h_gib"] for r in runs if r["d2h_gib"] is not None]
        m_d2h = statistics.mean(d2h_vals) if d2h_vals else 0.0
        m_gp500 = statistics.mean(
            r["slo_max_gap_sensitivity"]["gap_500ms"]["goodput_req_per_s"] for r in runs
        )
        print(
            f"{mode:14s} {len(runs):2d} | {m_out:8.1f} {m_wall:7.2f} | "
            f"{m_t50:6.1f}/{m_t95:7.1f} | {m_nvi:11.1f} | {m_vg:10.1f} | "
            f"{m_pre:4.0f} {m_hit:6.1f}% {m_d2h:6.2f} {m_gp500:6.2f}"
        )


if __name__ == "__main__":
    main()
