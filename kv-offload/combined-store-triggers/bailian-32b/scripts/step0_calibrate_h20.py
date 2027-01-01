#!/usr/bin/env python3
"""Stage 0C: H20-96GB Hardware, Isolated PCIe, and Mode-A (48 GiB CPU) Natural KV Calibration (v4).

Closes Astra R33 P0-5, P1-14, P1-15, P1-16, P2:
  1. Verifies exact wheel version + all 8 PR #79003 prod file SHA256s + Python >= 3.13.13 (--strict-python).
  2. Runs PCIe 16 MiB benchmark in an isolated managed subprocess (`--pcie-only`) so zero CUDA
     context leaks into the vLLM natural-capacity measurement. Explicitly labels bidir throughput
     as synchronized-start queued-stream bandwidth (not concurrent with live model execution).
  3. Runs Mode-A (`OffloadingConnector`, `store_trigger="on_compute"`, `offload_prompt_only=True`,
     `cpu_bytes=48 GiB`, natural GPU KV) inside a managed subprocess (`--vllm-only`) with live
     streaming log, NUMA consistency (`NUMACTL_PREFIX`), watchdog timeout, and pinning warning scan.
  4. Enforces unified `pause_generation(mode="wait") -> resume_generation() -> reset_prefix_cache`
     between probes, explicitly marks over-budget `ctx6144_bs16` as `expected_skip_above_kv_budget`,
     and requires ALL mandatory probes + 95% CPU allocation + zero pinning warnings + natural KV in
     `[14.0, 26.0] GiB` for `calibration_status == "OK"`.
  5. Records `env_fingerprint`, `model_revision`, `vllm_version`, and `pr79003_prod_files_digest`
     (no broken `git rev-parse` on wheel installs).
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import statistics
import subprocess
import sys
import time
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
    run_managed_child,
    scan_pinning_warnings,
    verify_installed_pr79003,
)

REQUIRED_PREFILL_PROBES = ("2048", "4096", "8192")
REQUIRED_DECODE_PROBES = ("ctx2048_bs1", "ctx2048_bs8", "ctx2048_bs16", "ctx6144_bs8")

HW_PROFILES: dict[str, dict[str, Any]] = {
    "h20_96g": {
        "kv_gib_min": 14.0,
        "kv_gib_max": 26.0,
        "required_decode_probes": ("ctx2048_bs1", "ctx2048_bs8", "ctx2048_bs16", "ctx6144_bs8"),
        "probe_grid": [(2048, 1), (2048, 8), (2048, 16), (2048, 24), (6144, 8), (6144, 12), (6144, 16)],
        "mixed_decode_bs": 16,
    },
    "gpu_80g": {
        "kv_gib_min": 6.0,
        "kv_gib_max": 11.0,
        "required_decode_probes": ("ctx2048_bs1", "ctx2048_bs8", "ctx6144_bs3"),
        "probe_grid": [(2048, 1), (2048, 8), (2048, 16), (6144, 3), (6144, 4), (6144, 8)],
        "mixed_decode_bs": 8,
    },
}


def _cmd(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception as e:
        return f"ERR: {e}"


def bench_pcie_16mib() -> dict[str, Any]:
    """Measure single-16 MiB CUDA event latency, 4/16/64 burst curves, and queued-stream bidir BW."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for PCIe calibration")

    chunk_bytes = 16 * 1024 * 1024
    max_chunks = 64
    cpu_d2h = torch.empty((max_chunks, chunk_bytes // 2), dtype=torch.bfloat16, pin_memory=True)
    gpu_d2h = torch.empty((max_chunks, chunk_bytes // 2), dtype=torch.bfloat16, device="cuda")
    cpu_h2d = torch.empty((max_chunks, chunk_bytes // 2), dtype=torch.bfloat16, pin_memory=True)
    gpu_h2d = torch.empty((max_chunks, chunk_bytes // 2), dtype=torch.bfloat16, device="cuda")
    s1 = torch.cuda.Stream()
    s2 = torch.cuda.Stream()

    def _single_chunk_latency_ms(direction: str, warmup: int = 5, iters: int = 50) -> dict[str, float]:
        stream = s1 if direction == "d2h" else s2
        ms_list: list[float] = []
        for idx in range(warmup + iters):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream):
                ev0.record(stream)
                if direction == "d2h":
                    cpu_d2h[0].copy_(gpu_d2h[0], non_blocking=True)
                else:
                    gpu_h2d[0].copy_(cpu_h2d[0], non_blocking=True)
                ev1.record(stream)
            stream.synchronize()
            if idx >= warmup:
                ms_list.append(float(ev0.elapsed_time(ev1)))
        med_ms = float(np.median(ms_list))
        p95_ms = float(np.percentile(ms_list, 95))
        return {
            "median_ms": round(med_ms, 4),
            "p95_ms": round(p95_ms, 4),
            "median_eff_gbps": round((chunk_bytes / 1e9) / (med_ms / 1000.0), 2),
        }

    single_d2h = _single_chunk_latency_ms("d2h")
    single_h2d = _single_chunk_latency_ms("h2d")

    burst_curves: dict[str, Any] = {}
    for n_chunks in (4, 16, 64):
        total_bytes = n_chunks * chunk_bytes

        def _time_burst(kind: str, warmup: int = 3, iters: int = 10) -> dict[str, float]:
            gbps_vals: list[float] = []
            for idx in range(warmup + iters):
                torch.cuda.synchronize()
                if kind == "d2h":
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(s1):
                        ev0.record(s1)
                        for i in range(n_chunks):
                            cpu_d2h[i].copy_(gpu_d2h[i], non_blocking=True)
                        ev1.record(s1)
                    s1.synchronize()
                    dt_s = float(ev0.elapsed_time(ev1)) / 1000.0
                    mult = 1
                elif kind == "h2d":
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(s2):
                        ev0.record(s2)
                        for i in range(n_chunks):
                            gpu_h2d[i].copy_(cpu_h2d[i], non_blocking=True)
                        ev1.record(s2)
                    s2.synchronize()
                    dt_s = float(ev0.elapsed_time(ev1)) / 1000.0
                    mult = 1
                else:
                    start_ev = torch.cuda.Event(enable_timing=True)
                    end1 = torch.cuda.Event(enable_timing=True)
                    end2 = torch.cuda.Event(enable_timing=True)
                    start_ev.record(torch.cuda.current_stream())
                    s1.wait_event(start_ev)
                    s2.wait_event(start_ev)
                    with torch.cuda.stream(s1):
                        for i in range(n_chunks):
                            cpu_d2h[i].copy_(gpu_d2h[i], non_blocking=True)
                        end1.record(s1)
                    with torch.cuda.stream(s2):
                        for i in range(n_chunks):
                            gpu_h2d[i].copy_(cpu_h2d[i], non_blocking=True)
                        end2.record(s2)
                    s1.synchronize()
                    s2.synchronize()
                    dt_s = max(
                        float(start_ev.elapsed_time(end1)),
                        float(start_ev.elapsed_time(end2)),
                    ) / 1000.0
                    mult = 2

                if idx >= warmup:
                    gbps_vals.append((total_bytes * mult / 1e9) / max(1e-9, dt_s))

            return {
                "median_gbps": round(float(np.median(gbps_vals)), 2),
                "p95_gbps": round(float(np.percentile(gbps_vals, 95)), 2),
                "p05_gbps": round(float(np.percentile(gbps_vals, 5)), 2),
            }

        u_d2h = _time_burst("d2h")
        u_h2d = _time_burst("h2d")
        bi = _time_burst("bidir")
        amortized_per_dir = round(bi["median_gbps"] / 2.0, 2)
        burst_curves[f"{n_chunks}_chunks"] = {
            "n_chunks": n_chunks,
            "burst_mib": n_chunks * 16,
            "uni_d2h": u_d2h,
            "uni_h2d": u_h2d,
            "queued_stream_bidir_agg": bi,
            "queued_stream_bidir_amortized_per_dir_gbps": amortized_per_dir,
            "queued_stream_bidir_ratio_vs_d2h": round(
                amortized_per_dir / max(0.01, u_d2h["median_gbps"]), 3
            ),
        }

    del cpu_d2h, gpu_d2h, cpu_h2d, gpu_h2d
    torch.cuda.empty_cache()
    b64 = burst_curves["64_chunks"]
    return {
        "chunk_mib": 16,
        "measurement_note": "Isolated queued-stream CUDA memcpy microbenchmark (not overlapped with live inference kernels)",
        "single_16mib_d2h": single_d2h,
        "single_16mib_h2d": single_h2d,
        "burst_curves": burst_curves,
        "summary_64chunks_uni_d2h_gbps": b64["uni_d2h"]["median_gbps"],
        "summary_64chunks_uni_h2d_gbps": b64["uni_h2d"]["median_gbps"],
        "summary_64chunks_queued_bidir_agg_gbps": b64["queued_stream_bidir_agg"]["median_gbps"],
        "summary_64chunks_queued_bidir_amortized_per_dir_gbps": b64["queued_stream_bidir_amortized_per_dir_gbps"],
    }


def _read_prom_info_and_preemptions() -> tuple[dict[str, list[dict[str, str]]], float]:
    from prometheus_client import generate_latest
    from prometheus_client.parser import text_string_to_metric_families
    from vllm.v1.metrics.prometheus import get_prometheus_registry

    prom_text = generate_latest(get_prometheus_registry()).decode("utf-8", errors="replace")
    info_labels: dict[str, list[dict[str, str]]] = {}
    preemptions = 0.0
    for fam in text_string_to_metric_families(prom_text):
        if fam.name in {"vllm:cache_config_info", "vllm:kv_offload_config_info"}:
            info_labels[fam.name] = [dict(s.labels) for s in fam.samples]
        elif fam.name == "vllm:num_preemptions":
            for s in fam.samples:
                if not s.name.endswith("_created"):
                    preemptions += float(s.value)
    return info_labels, preemptions


async def _drain_and_reset(engine, *, reset_connector: bool = True) -> None:
    await asyncio.wait_for(engine.pause_generation(mode="wait", clear_cache=False), timeout=90.0)
    await engine.resume_generation()
    if not await engine.reset_prefix_cache(reset_connector=reset_connector):
        raise RuntimeError(f"reset_prefix_cache(reset_connector={reset_connector}) returned False")


async def bench_vllm_engine(args: argparse.Namespace) -> dict[str, Any]:
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM

    kv_cfg = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": args.cpu_bytes,
            "eviction_policy": "lru",
            "blocks_per_chunk": 1,
            "store_trigger": "on_compute",
            "offload_prompt_only": True,
        },
    )

    engine_args = AsyncEngineArgs(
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
        stream_interval=1,
        enable_trace_replay=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_transfer_config=kv_cfg,
        disable_log_stats=False,
    )
    t0 = time.perf_counter()
    engine = AsyncLLM.from_engine_args(engine_args)
    init_s = round(time.perf_counter() - t0, 2)

    try:
        vcfg = engine.vllm_config
        resolved_backend = str(vcfg.parallel_config.distributed_executor_backend)
        resolved_async = bool(vcfg.scheduler_config.async_scheduling)
        resolved_stream_interval = int(vcfg.scheduler_config.stream_interval)
        if resolved_backend != args.distributed_executor_backend:
            raise RuntimeError(f"Executor mismatch: {resolved_backend} != {args.distributed_executor_backend}")
        if resolved_async != args.async_scheduling:
            raise RuntimeError(f"async_scheduling mismatch: {resolved_async} != {args.async_scheduling}")
        if resolved_stream_interval != 1:
            raise RuntimeError(f"stream_interval mismatch: {resolved_stream_interval} != 1")

        # Warmup: 9216-token chunked prefill -> drain store -> GPU-only reset -> H2D replay -> full reset
        warm_prompt = [1200 + (i % 700) for i in range(9216)]
        sp_w1 = SamplingParams(
            trace_decode_token_ids=[2050] * 16,
            max_tokens=16,
            temperature=0.0,
            ignore_eos=True,
        )
        async for _ in engine.generate(
            TokensPrompt(prompt_token_ids=warm_prompt), sp_w1, request_id="__cal_warm_store"
        ):
            pass
        await _drain_and_reset(engine, reset_connector=False)
        warm_final = None
        async for ch in engine.generate(
            TokensPrompt(prompt_token_ids=warm_prompt), sp_w1, request_id="__cal_warm_h2d"
        ):
            warm_final = ch
        warm_cached = int(getattr(warm_final, "num_cached_tokens", 0) or 0)
        if warm_cached <= 0:
            raise RuntimeError(f"Calibration H2D warmup failed: num_cached_tokens={warm_cached}")
        await _drain_and_reset(engine, reset_connector=True)
        await asyncio.sleep(0.5)

        info_labels, _ = _read_prom_info_and_preemptions()
        natural_blocks = vcfg.cache_config.num_gpu_blocks
        actual_bs = vcfg.cache_config.block_size
        kv_size_tokens = getattr(vcfg.cache_config, "kv_cache_size_tokens", None)
        extensible_kv = getattr(vcfg.cache_config, "enable_extensible_kv_cache", None)
        for lbl in info_labels.get("vllm:cache_config_info", ()):
            if natural_blocks is None and "num_gpu_blocks" in lbl:
                natural_blocks = int(lbl["num_gpu_blocks"])
            if actual_bs is None and "block_size" in lbl:
                actual_bs = int(lbl["block_size"])
            if kv_size_tokens is None and "kv_cache_size_tokens" in lbl and lbl["kv_cache_size_tokens"] != "None":
                kv_size_tokens = int(lbl["kv_cache_size_tokens"])
            if extensible_kv is None and "enable_extensible_kv_cache" in lbl:
                extensible_kv = lbl["enable_extensible_kv_cache"]

        cpu_num_chunks = None
        cpu_bpc = None
        cpu_kv_bytes = None
        cpu_kv_tokens = None
        for lbl in info_labels.get("vllm:kv_offload_config_info", ()):
            if "cpu_num_chunks" in lbl and lbl["cpu_num_chunks"] not in ("", "None"):
                cpu_num_chunks = int(lbl["cpu_num_chunks"])
            if "cpu_blocks_per_chunk" in lbl and lbl["cpu_blocks_per_chunk"] not in ("", "None"):
                cpu_bpc = int(lbl["cpu_blocks_per_chunk"])
            if "cpu_kv_cache_size_bytes" in lbl and lbl["cpu_kv_cache_size_bytes"] not in ("", "None"):
                cpu_kv_bytes = int(lbl["cpu_kv_cache_size_bytes"])
            if "cpu_kv_cache_size_tokens" in lbl and lbl["cpu_kv_cache_size_tokens"] not in ("", "None"):
                cpu_kv_tokens = int(lbl["cpu_kv_cache_size_tokens"])

        natural_kv_tokens = (
            kv_size_tokens
            if kv_size_tokens is not None
            else ((natural_blocks * actual_bs) if (natural_blocks and actual_bs) else None)
        )
        # Qwen3-32B BF16 KV = 256 KiB/tok
        natural_kv_gib = (
            round((natural_kv_tokens * 256 * 1024) / (1 << 30), 2)
            if natural_kv_tokens
            else None
        )

        # 1. Uncached Prefill probes at 2048, 4096, 8192 (unified drain + reset)
        prefill_probes: dict[str, Any] = {}
        for idx, plen in enumerate([2048, 4096, 8192]):
            await _drain_and_reset(engine, reset_connector=True)
            toks = [3000 + idx * 1000 + (i % 500) for i in range(plen)]
            sp = SamplingParams(
                trace_decode_token_ids=[5001], max_tokens=1, temperature=0.0, ignore_eos=True
            )
            ts0 = time.perf_counter()
            final = None
            async for ch in engine.generate(
                TokensPrompt(prompt_token_ids=toks), sp, request_id=f"pref_{plen}"
            ):
                final = ch
            ttft_ms = (time.perf_counter() - ts0) * 1000.0
            cached = int(getattr(final, "num_cached_tokens", 0) or 0)
            if cached != 0:
                raise RuntimeError(f"Prefill probe {plen} had unexpected cached_tokens={cached}")
            prefill_probes[str(plen)] = {
                "ttft_ms": round(ttft_ms, 2),
                "tok_per_s": round(plen / (ttft_ms / 1000.0), 1),
                "cached_tokens": cached,
            }

        # 2. Steady-state common-window decode probes
        prof = HW_PROFILES[args.hw_profile]
        decode_probes: dict[str, Any] = {}
        probe_grid = list(prof["probe_grid"])
        n_dec = 80
        win_lo_tok = 8
        win_hi_tok = 68

        for ctx_len, bs in probe_grid:
            key = f"ctx{ctx_len}_bs{bs}"
            needed_toks = bs * (ctx_len + n_dec + 128)
            if natural_kv_tokens and needed_toks > natural_kv_tokens * 0.85:
                decode_probes[key] = {
                    "context_len": ctx_len,
                    "batch_size": bs,
                    "status": "expected_skip_above_kv_budget",
                    "needed_tokens": needed_toks,
                    "budget_tokens_85pct": int(natural_kv_tokens * 0.85),
                    "common_window_valid": None,
                }
                continue
            await _drain_and_reset(engine, reset_connector=True)
            _, pre_before = _read_prom_info_and_preemptions()

            async def _one_dec(i: int, ctx: int, bsz: int) -> list[tuple[float, int]]:
                toks = [7000 + ctx // 64 + bsz * 100 + i] + [8000 + ((j + i) % 900) for j in range(ctx - 1)]
                sp = SamplingParams(
                    trace_decode_token_ids=[9000 + j for j in range(n_dec)],
                    max_tokens=n_dec,
                    temperature=0.0,
                    ignore_eos=True,
                )
                series: list[tuple[float, int]] = []
                prev = 0
                async for ch in engine.generate(
                    TokensPrompt(prompt_token_ids=toks),
                    sp,
                    request_id=f"dec_c{ctx}_bs{bsz}_{i}",
                ):
                    now = time.perf_counter()
                    cur = len(ch.outputs[0].token_ids)
                    if cur > prev:
                        series.append((now, cur))
                        prev = cur
                return series

            all_series = await asyncio.gather(*(_one_dec(i, ctx_len, bs) for i in range(bs)))
            await asyncio.wait_for(engine.pause_generation(mode="wait", clear_cache=False), timeout=60.0)
            await engine.resume_generation()
            _, pre_after = _read_prom_info_and_preemptions()
            pre_delta = int(round(pre_after - pre_before))

            def _tok_time(ser: list[tuple[float, int]], target_k: int) -> float:
                for ts, cnt in ser:
                    if cnt >= target_k:
                        return ts
                return ser[-1][0]

            t_win_start = max(_tok_time(ser, win_lo_tok) for ser in all_series)
            t_win_end = min(_tok_time(ser, win_hi_tok) for ser in all_series)
            valid_window = (t_win_end > t_win_start) and (pre_delta == 0)

            toks_in_window = 0
            if valid_window:
                for ser in all_series:
                    cnt_start = 0
                    cnt_end = 0
                    for ts, cnt in ser:
                        if ts <= t_win_start:
                            cnt_start = cnt
                        if ts <= t_win_end:
                            cnt_end = cnt
                    toks_in_window += max(0, cnt_end - cnt_start)
                win_s = t_win_end - t_win_start
                agg_tok_s = toks_in_window / win_s
                mean_step_ms = (bs * 1000.0) / agg_tok_s if agg_tok_s > 0 else None
            else:
                win_s = round(t_win_end - t_win_start, 4)
                agg_tok_s = None
                mean_step_ms = None

            decode_probes[key] = {
                "context_len": ctx_len,
                "batch_size": bs,
                "status": "ran",
                "common_window_valid": valid_window,
                "preemptions_delta": pre_delta,
                "common_window_s": round(win_s, 4),
                "tokens_in_common_window": toks_in_window,
                "agg_decode_tok_per_s": round(agg_tok_s, 1) if agg_tok_s is not None else None,
                "mean_step_ms": round(mean_step_ms, 2) if mean_step_ms is not None else None,
            }

        # 3. Mixed-batch probe: steady-state 2048-ctx decode + 1x 2048 uncached prefill mid-decode
        mixed_decode_bs = int(prof["mixed_decode_bs"])
        mixed_probe: dict[str, Any] = {"status": "expected_skip_above_kv_budget", "skipped": True, "decode_bs": mixed_decode_bs}
        if natural_kv_tokens is None or (mixed_decode_bs * 2200 + 2048) <= natural_kv_tokens * 0.85:
            await _drain_and_reset(engine, reset_connector=True)
            _, pre_before = _read_prom_info_and_preemptions()
            ready_events = [asyncio.Event() for _ in range(mixed_decode_bs)]
            dec_series: list[list[tuple[float, int]]] = [[] for _ in range(mixed_decode_bs)]

            async def _mix_dec(i: int) -> None:
                toks = [12000 + i] + [13000 + ((j + i) % 800) for j in range(2047)]
                sp = SamplingParams(
                    trace_decode_token_ids=[14000 + j for j in range(96)],
                    max_tokens=96,
                    temperature=0.0,
                    ignore_eos=True,
                )
                prev = 0
                async for ch in engine.generate(
                    TokensPrompt(prompt_token_ids=toks), sp, request_id=f"mix_dec_{i}"
                ):
                    now = time.perf_counter()
                    cur = len(ch.outputs[0].token_ids)
                    if cur > prev:
                        dec_series[i].append((now, cur))
                        prev = cur
                        if cur >= 12 and not ready_events[i].is_set():
                            ready_events[i].set()

            async def _mix_prefill() -> dict[str, Any]:
                await asyncio.wait_for(
                    asyncio.gather(*(ev.wait() for ev in ready_events)), timeout=120.0
                )
                toks = [18000 + (j % 900) for j in range(2048)]
                sp = SamplingParams(
                    trace_decode_token_ids=[19001], max_tokens=1, temperature=0.0, ignore_eos=True
                )
                t_sub = time.perf_counter()
                final = None
                async for ch in engine.generate(
                    TokensPrompt(prompt_token_ids=toks), sp, request_id="mix_pref_2048"
                ):
                    final = ch
                t_done = time.perf_counter()
                cached = int(getattr(final, "num_cached_tokens", 0) or 0)
                if cached != 0:
                    raise RuntimeError(f"Mixed prefill probe had unexpected cached={cached}")
                return {
                    "t_sub": t_sub,
                    "t_done": t_done,
                    "prefill_ttft_ms": round((t_done - t_sub) * 1000.0, 2),
                    "cached_tokens": cached,
                }

            dec_tasks = [asyncio.create_task(_mix_dec(i)) for i in range(mixed_decode_bs)]
            pref_res = await _mix_prefill()
            await asyncio.gather(*dec_tasks)
            await asyncio.wait_for(engine.pause_generation(mode="wait", clear_cache=False), timeout=60.0)
            await engine.resume_generation()
            _, pre_after = _read_prom_info_and_preemptions()

            overlap_gaps_ms: list[float] = []
            quiet_gaps_ms: list[float] = []
            t_sub, t_done = pref_res["t_sub"], pref_res["t_done"]
            for ser in dec_series:
                for idx in range(1, len(ser)):
                    t_prev, t_cur = ser[idx - 1][0], ser[idx][0]
                    dt_ms = (t_cur - t_prev) * 1000.0
                    if t_cur >= t_sub and t_prev <= t_done:
                        overlap_gaps_ms.append(dt_ms)
                    elif ser[idx][1] >= 12 and (t_cur < t_sub or t_prev > t_done + 0.1):
                        quiet_gaps_ms.append(dt_ms)

            mixed_probe = {
                "status": "ran",
                "skipped": False,
                "decode_bs": mixed_decode_bs,
                "decode_ctx_len": 2048,
                "injected_prefill_len": 2048,
                "preemptions_delta": int(round(pre_after - pre_before)),
                "injected_prefill_ttft_ms": pref_res["prefill_ttft_ms"],
                "quiet_decode_step_median_ms": round(statistics.median(quiet_gaps_ms), 2) if quiet_gaps_ms else None,
                "overlap_decode_step_max_ms": round(max(overlap_gaps_ms), 2) if overlap_gaps_ms else None,
                "overlap_decode_step_p95_ms": round(float(np.percentile(overlap_gaps_ms, 95)), 2) if overlap_gaps_ms else None,
            }

        # 4. Strict Stage 0C gate evaluation (P1-15 & Astra R36 80GB profile support)
        cal_errors: list[str] = []
        kv_lo, kv_hi = float(prof["kv_gib_min"]), float(prof["kv_gib_max"])
        if natural_kv_gib is None or natural_kv_gib < kv_lo or natural_kv_gib > kv_hi:
            cal_errors.append(f"natural_kv_gib={natural_kv_gib} outside [{kv_lo}, {kv_hi}] GiB for profile={args.hw_profile}")
        if natural_blocks is None or natural_blocks <= 0:
            cal_errors.append(f"missing natural_gpu_blocks={natural_blocks}")
        if actual_bs != args.block_size:
            cal_errors.append(f"actual_block_size={actual_bs} != requested {args.block_size}")
        if cpu_kv_bytes is None or cpu_kv_bytes < int(args.cpu_bytes * 0.95):
            cal_errors.append(f"cpu_kv_cache_size_bytes={cpu_kv_bytes} < 95% of requested {args.cpu_bytes}")
        for pk in REQUIRED_PREFILL_PROBES:
            if pk not in prefill_probes or prefill_probes[pk].get("cached_tokens") != 0:
                cal_errors.append(f"required prefill probe {pk} missing or invalid")
        for dk in prof["required_decode_probes"]:
            dp = decode_probes.get(dk)
            if not dp or dp.get("status") != "ran" or dp.get("common_window_valid") is not True:
                cal_errors.append(f"required decode probe {dk} failed/invalid: {dp}")
        if not mixed_probe.get("skipped", True) and mixed_probe.get("preemptions_delta", 0) != 0:
            cal_errors.append(f"mixed_batch_probe had preemptions_delta={mixed_probe.get('preemptions_delta')} != 0")

        cal_status = "OK" if not cal_errors else "FAILED"
        comp_cfg = getattr(vcfg, "compilation_config", None)
        return {
            "init_s": init_s,
            "hw_profile": args.hw_profile,
            "calibration_mode": "prompt_only_with_offloading_connector",
            "resolved_config": {
                "distributed_executor_backend": resolved_backend,
                "async_scheduling": resolved_async,
                "stream_interval": resolved_stream_interval,
                "block_size": actual_bs,
                "compilation_mode": str(getattr(comp_cfg, "mode", None)),
                "cudagraph_mode": str(getattr(comp_cfg, "cudagraph_mode", None)),
            },
            "natural_gpu_blocks": natural_blocks,
            "actual_block_size": actual_bs,
            "kv_cache_size_tokens": natural_kv_tokens,
            "natural_kv_gib_est_256k": natural_kv_gib,
            "enable_extensible_kv_cache": extensible_kv,
            "cpu_num_chunks": cpu_num_chunks,
            "cpu_blocks_per_chunk": cpu_bpc,
            "cpu_kv_cache_size_bytes": cpu_kv_bytes,
            "cpu_kv_cache_size_tokens": cpu_kv_tokens,
            "warmup_h2d_cached_tokens": warm_cached,
            "prefill_probes": prefill_probes,
            "decode_probes": decode_probes,
            "mixed_batch_probe": mixed_probe,
            "calibration_errors": cal_errors,
            "calibration_status": cal_status,
            "recommended_trace_suite": "bailian_thinking_5win" if cal_status == "OK" else None,
            "recommended_cpu_main_gib": 48 if cal_status == "OK" else None,
        }
    finally:
        engine.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcie-only", action="store_true", help="Run isolated PCIe benchmark and write --worker-out")
    ap.add_argument("--vllm-only", action="store_true", help="Run isolated vLLM calibration and write --worker-out")
    ap.add_argument("--worker-out", default="")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen3-32B")
    ap.add_argument("--model-revision", default="")
    ap.add_argument("--distributed-executor-backend", default="mp", choices=["mp", "uni"])
    ap.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--cpu-bytes", type=int, default=48 * (1 << 30))
    ap.add_argument("--block-size", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=8192)
    ap.add_argument("--hw-profile", default="h20_96g", choices=sorted(HW_PROFILES.keys()))
    ap.add_argument("--strict-python", action="store_true")
    ap.add_argument("--out", default="results_v3_bailian/step0_calibration.json")
    args = ap.parse_args()

    if args.pcie_only:
        res = bench_pcie_16mib()
        if args.worker_out:
            atomic_write_json(Path(args.worker_out), res)
        else:
            print(json.dumps(res))
        return

    if args.vllm_only:
        res = asyncio.run(bench_vllm_engine(args))
        atomic_write_json(Path(args.worker_out), res)
        return

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out_p.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    patch_rep = verify_installed_pr79003(require_patched=True)
    env_rep = check_host_environment(min_shm_gib=64.0, disk_path=out_p.parent)
    if args.strict_python and not env_rep.get("python_recommended_ok", False):
        raise SystemExit(
            f"FATAL: Python {env_rep['python_version']} fails formal vLLM benchmark gate (requires 3.13.13+ or 3.14.4+)"
        )
    env_fp, env_fp_fields = compute_env_fingerprint(
        env_rep, patch_rep, model_revision=args.model_revision
    )

    script = str(Path(__file__).resolve())
    base_env = os.environ.copy()
    base_env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    base_env.pop("PROMETHEUS_MULTIPROC_DIR", None)
    base_env["PYTHONPATH"] = str(SUITE_DIR) + (
        ":" + base_env["PYTHONPATH"] if base_env.get("PYTHONPATH") else ""
    )

    # 1. Isolated PCIe subprocess
    print("=== [Stage 0C.1] Isolated Subprocess PCIe 16 MiB Calibration ===", flush=True)
    pcie_out = out_p.parent / "_tmp_stage0c_pcie.json"
    pcie_log = log_dir / "stage0c_pcie.log"
    rc_p, log_p = run_managed_child(
        [sys.executable, script, "--pcie-only", "--worker-out", str(pcie_out)],
        pcie_log,
        base_env,
        timeout_s=300,
        strict_gpu_clear=True,
    )
    if rc_p != 0:
        raise RuntimeError(f"Stage 0C.1 PCIe failed (rc={rc_p}); log={pcie_log}\n" + "\n".join(log_p.splitlines()[-30:]))
    pcie_res = json.loads(pcie_out.read_text(encoding="utf-8"))
    pcie_out.unlink(missing_ok=True)
    print(json.dumps(pcie_res, indent=2), flush=True)

    # 2. Isolated Mode-A vLLM calibration subprocess with watchdog + pinning scan
    print("\n=== [Stage 0C.2] Mode-A Natural GPU KV, Steady-State Decode & Mixed-Batch Calibration ===", flush=True)
    vllm_out = out_p.parent / "_tmp_stage0c_vllm.json"
    vllm_log = log_dir / "stage0c_vllm.log"
    cmd_v = [
        sys.executable,
        script,
        "--vllm-only",
        "--model", args.model,
        "--distributed-executor-backend", args.distributed_executor_backend,
        "--async-scheduling" if args.async_scheduling else "--no-async-scheduling",
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--cpu-bytes", str(args.cpu_bytes),
        "--block-size", str(args.block_size),
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", str(args.max_num_seqs),
        "--max-num-batched-tokens", str(args.max_num_batched_tokens),
        "--hw-profile", args.hw_profile,
        "--worker-out", str(vllm_out),
    ]
    rc_v, log_v = run_managed_child(cmd_v, vllm_log, base_env, timeout_s=1200, strict_gpu_clear=True)
    if rc_v != 0:
        raise RuntimeError(f"Stage 0C.2 vLLM calibration failed (rc={rc_v}); log={vllm_log}\n" + "\n".join(log_v.splitlines()[-40:]))
    vllm_res = json.loads(vllm_out.read_text(encoding="utf-8"))
    vllm_out.unlink(missing_ok=True)

    pin_warns = scan_pinning_warnings(log_v)
    vllm_res["pinning_warnings"] = pin_warns
    if pin_warns:
        vllm_res["calibration_errors"].append(f"Detected {len(pin_warns)} CUDA host-pinning warning(s)")
        vllm_res["calibration_status"] = "FAILED"
    print(json.dumps(vllm_res, indent=2), flush=True)

    import torch
    import vllm

    report: dict[str, Any] = {
        "suite_version": SUITE_VERSION,
        "hw_profile": args.hw_profile,
        "env_fingerprint": env_fp,
        "env_fingerprint_fields": env_fp_fields,
        "model": args.model,
        "model_revision": args.model_revision,
        "system": {
            "host_env": env_rep,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "nvidia_smi": _cmd(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,power.limit,clocks.max.sm,clocks.max.mem,driver_version,pcie.link.gen.current,pcie.link.width.current",
                    "--format=csv,noheader",
                ]
            ),
            "cpu_model": _cmd(["bash", "-lc", "lscpu | grep 'Model name' | head -n1"]),
            "vllm_version": importlib.metadata.version("vllm"),
            "vllm_source": os.path.realpath(vllm.__file__),
            "pr79003_prod_files_verified": patch_rep["all_patched"],
            "pr79003_prod_files_digest": patch_rep["actual_prod_files_digest"],
        },
        "pcie_16mib": pcie_res,
        "vllm_engine": vllm_res,
    }

    atomic_write_json(out_p, report)
    print(f"\nSaved calibration report to {out_p} (status={vllm_res['calibration_status']})", flush=True)

    if vllm_res["calibration_status"] != "OK":
        print(
            f"\nFATAL: Stage 0C calibration failed: {vllm_res['calibration_errors']}",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
