#!/usr/bin/env python3
"""Stage 0B: Strict H20-96GB Pre-Flight Smoke Test (48 GiB CPU Pinning + Decode-Spill Correctness).

Closes Astra R33 P0-2, P1-14, P1-15, P2:
  1. Verifies host readiness (/dev/shm >= 64 GiB, Python >= 3.13.13 when --strict-python,
     cgroup v2 RAM) and exact wheel + all 8 PR #79003 production SHA256s.
  2. Boots Qwen3-32B with `mode=dual_d`, `cpu_bytes=48 GiB`, `distributed_executor_backend=mp`,
     `async_scheduling=True`, `stream_interval=1` in a managed subprocess with live log streaming,
     verifying:
       - resolved executor, async_scheduling, stream_interval == 1
       - cpu_kv_cache_size_bytes >= 0.95 * cpu_bytes
       - D2H bytes > 0, H2D bytes > 0, external prefix hits > 0
       - ZERO unpinned/pageable host registration warnings
  3. Runs non-replay post-prompt decode-spill correctness smoke (MANDATORY for overall_passed=True):
     6 concurrent greedy requests (512 prompt + 384 output, VLLM_BATCH_INVARIANT=1,
     tight num_gpu_blocks_override=68 ONLY inside this isolated correctness smoke) on `gpu_only`
     and `dual_d`, verifying:
       - skipped is False (passing --skip-decode-spill-smoke ALWAYS sets overall_passed=False!)
       - All 6 requests complete with exact 384 tokens and finite top-2 logprobs at every position
       - 6/6 exact greedy token parity (ANY divergence, even low-margin, fails overall_passed!)
       - dual_d_preemptions > 0
       - dual_d_decode_h2d_tokens_completed >= 192 AND dual_d_decode_h2d_tokens_planned >= 192
       - positive Prometheus vllm:kv_offload_load_bytes delta and 0 failed-load / invalid-block events
       - ZERO pinning warnings across ALL THREE child logs (48G, gpu_only, dual_d)
       - Preserves Stage 0B diagnostic JSONs in logs/ for full auditability.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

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

MIN_DECODE_H2D_TOKENS = 192
EXPECTED_CORR_REQS = 6
EXPECTED_CORR_OUT_LEN = 384


def _parse_prom_scalars(prom_text: str) -> tuple[dict[str, float], dict[str, list[dict[str, str]]]]:
    from prometheus_client.parser import text_string_to_metric_families

    vals: dict[str, float] = {}
    infos: dict[str, list[dict[str, str]]] = {}
    wanted = {
        "vllm:kv_offload_store_bytes",
        "vllm:kv_offload_load_bytes",
        "vllm:external_prefix_cache_hits",
        "vllm:num_preemptions",
    }
    for fam in text_string_to_metric_families(prom_text):
        if fam.name in {"vllm:cache_config_info", "vllm:kv_offload_config_info"}:
            infos[fam.name] = [dict(s.labels) for s in fam.samples]
        elif fam.name in wanted:
            tot = 0.0
            seen = False
            for s in fam.samples:
                if s.name.endswith("_created") or fam.type == "histogram":
                    continue
                tot += float(s.value)
                seen = True
            if seen:
                vals[fam.name] = tot
    return vals, infos


async def _wait_prom_stable_smoke(reg, *, min_polls: int = 2, interval_s: float = 0.25, timeout_s: float = 10.0):
    from prometheus_client import generate_latest

    watch = (
        "vllm:kv_offload_store_bytes",
        "vllm:kv_offload_load_bytes",
        "vllm:external_prefix_cache_hits",
        "vllm:num_preemptions",
    )
    prev_sig = None
    stable = 0
    t0 = time.perf_counter()
    vals: dict[str, float] = {}
    infos: dict[str, list[dict[str, str]]] = {}
    while True:
        vals, infos = _parse_prom_scalars(generate_latest(reg).decode("utf-8", errors="replace"))
        sig = tuple(vals.get(k) for k in watch)
        if sig == prev_sig:
            stable += 1
            if stable >= min_polls:
                return vals, infos, True
        else:
            stable = 0
            prev_sig = sig
        if time.perf_counter() - t0 >= timeout_s:
            return vals, infos, False
        await asyncio.sleep(interval_s)


async def _run_48g_smoke_worker(args: argparse.Namespace) -> dict[str, Any]:
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.prometheus import get_prometheus_registry

    kv_cfg = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": args.cpu_bytes,
            "eviction_policy": "lru",
            "blocks_per_chunk": 1,
            "store_trigger": ["on_compute", "on_preemption"],
            "offload_prompt_only": True,
        },
    )
    engine_args = AsyncEngineArgs(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        distributed_executor_backend=args.distributed_executor_backend,
        max_model_len=16384,
        block_size=64,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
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
        resolved_stream = int(vcfg.scheduler_config.stream_interval)
        if resolved_backend != args.distributed_executor_backend:
            raise RuntimeError(f"Executor mismatch: {resolved_backend} != {args.distributed_executor_backend}")
        if resolved_async != args.async_scheduling:
            raise RuntimeError(f"async_scheduling mismatch: {resolved_async} != {args.async_scheduling}")
        if resolved_stream != 1:
            raise RuntimeError(f"stream_interval mismatch: {resolved_stream} != 1")

        reg = get_prometheus_registry()
        before, _, _ = await _wait_prom_stable_smoke(reg, min_polls=1, interval_s=0.1, timeout_s=3.0)

        prompt = [2100 + (i % 900) for i in range(9216)]
        sp = SamplingParams(
            trace_decode_token_ids=[3001 + i for i in range(32)],
            max_tokens=32,
            temperature=0.0,
            ignore_eos=True,
        )
        async for _ in engine.generate(TokensPrompt(prompt_token_ids=prompt), sp, request_id="smoke_store"):
            pass
        await asyncio.wait_for(engine.pause_generation(mode="wait", clear_cache=False), timeout=90.0)
        await engine.resume_generation()

        if not await engine.reset_prefix_cache(reset_connector=False):
            raise RuntimeError("GPU-only reset_prefix_cache returned False")

        final = None
        async for ch in engine.generate(TokensPrompt(prompt_token_ids=prompt), sp, request_id="smoke_load"):
            final = ch
        await asyncio.wait_for(engine.pause_generation(mode="wait", clear_cache=False), timeout=90.0)
        after, infos, prom_stable = await _wait_prom_stable_smoke(reg)

        d2h_bytes = after.get("vllm:kv_offload_store_bytes", 0.0) - before.get("vllm:kv_offload_store_bytes", 0.0)
        h2d_bytes = after.get("vllm:kv_offload_load_bytes", 0.0) - before.get("vllm:kv_offload_load_bytes", 0.0)
        ext_hits = after.get("vllm:external_prefix_cache_hits", 0.0) - before.get("vllm:external_prefix_cache_hits", 0.0)
        cached_toks = int(getattr(final, "num_cached_tokens", 0) or 0)

        cpu_num_chunks = None
        cpu_kv_bytes = None
        for lbl in infos.get("vllm:kv_offload_config_info", ()):
            if "cpu_num_chunks" in lbl and lbl["cpu_num_chunks"] not in ("", "None"):
                cpu_num_chunks = int(lbl["cpu_num_chunks"])
            if "cpu_kv_cache_size_bytes" in lbl and lbl["cpu_kv_cache_size_bytes"] not in ("", "None"):
                cpu_kv_bytes = int(lbl["cpu_kv_cache_size_bytes"])

        errors: list[str] = []
        if not prom_stable:
            errors.append("Prometheus counters did not stabilize during 48G smoke")
        if d2h_bytes <= 0:
            errors.append(f"d2h_bytes={d2h_bytes} <= 0")
        if h2d_bytes <= 0:
            errors.append(f"h2d_bytes={h2d_bytes} <= 0")
        if ext_hits <= 0 or cached_toks <= 0:
            errors.append(f"ext_hits={ext_hits}, cached_toks={cached_toks} expected > 0")
        # Strict 95% threshold matching Checklist
        if cpu_kv_bytes is None or cpu_kv_bytes < int(args.cpu_bytes * 0.95):
            errors.append(f"cpu_kv_cache_size_bytes={cpu_kv_bytes} < 95% of requested {args.cpu_bytes}")

        return {
            "passed": len(errors) == 0,
            "errors": errors,
            "init_s": init_s,
            "prom_stable": prom_stable,
            "resolved_distributed_executor_backend": resolved_backend,
            "resolved_async_scheduling": resolved_async,
            "resolved_stream_interval": resolved_stream,
            "requested_cpu_bytes": args.cpu_bytes,
            "cpu_num_chunks": cpu_num_chunks,
            "cpu_kv_cache_size_bytes": cpu_kv_bytes,
            "cpu_kv_cache_size_gib": round(cpu_kv_bytes / (1 << 30), 2) if cpu_kv_bytes else None,
            "d2h_mib": round(d2h_bytes / (1 << 20), 2),
            "h2d_mib": round(h2d_bytes / (1 << 20), 2),
            "ext_prefix_hits": int(round(ext_hits)),
            "replay_num_cached_tokens": cached_toks,
        }
    finally:
        engine.shutdown()


async def _run_decode_spill_worker(args: argparse.Namespace) -> dict[str, Any]:
    """Non-replay VLLM_BATCH_INVARIANT=1 greedy smoke verifying post-prompt decode spill/reload."""
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.prometheus import get_prometheus_registry

    kv_cfg = None
    if args.smoke_mode == "dual_d":
        kv_cfg = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "cpu_bytes_to_use": 4 * (1 << 30),
                "eviction_policy": "lru",
                "blocks_per_chunk": 1,
                "store_trigger": ["on_compute", "on_preemption"],
                "offload_prompt_only": True,
            },
        )

    diag_path = Path(args.diag_out)
    os.environ["H20_DIAG_OUT"] = str(diag_path)
    os.environ["H20_DIAG_RUN_ID"] = f"smoke_{args.smoke_mode}"

    # Tight block cap ONLY inside this isolated correctness smoke to exercise deep
    # post-prompt decode spill + H2D decode reload under VLLM_BATCH_INVARIANT=1.
    engine_args = AsyncEngineArgs(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        distributed_executor_backend=args.distributed_executor_backend,
        max_model_len=4096,
        block_size=64,
        num_gpu_blocks_override=68,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_seqs=8,
        max_num_batched_tokens=2048,
        async_scheduling=args.async_scheduling,
        stream_interval=1,
        kv_transfer_config=kv_cfg,
        scheduler_cls=(
            "h20_diag_scheduler.InstrumentedAsyncScheduler"
            if args.async_scheduling
            else "h20_diag_scheduler.InstrumentedScheduler"
        ),
        disable_log_stats=False,
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    try:
        vcfg = engine.vllm_config
        if str(vcfg.parallel_config.distributed_executor_backend) != args.distributed_executor_backend:
            raise RuntimeError("Executor mismatch in decode-spill correctness smoke")
        if bool(vcfg.scheduler_config.async_scheduling) != args.async_scheduling:
            raise RuntimeError("async_scheduling mismatch in decode-spill correctness smoke")

        sp_w = SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True)
        async for _ in engine.generate(TokensPrompt(prompt_token_ids=[1001] * 128), sp_w, request_id="__warmup_corr"):
            pass
        await asyncio.wait_for(engine.pause_generation(mode="wait", clear_cache=False), timeout=60.0)
        await engine.resume_generation()
        if not await engine.reset_prefix_cache(reset_connector=(args.smoke_mode != "gpu_only")):
            raise RuntimeError("reset_prefix_cache failed before decode spill smoke")

        reg = get_prometheus_registry()
        before, _, _ = await _wait_prom_stable_smoke(reg, min_polls=2, interval_s=0.2, timeout_s=8.0)

        async def _one(i: int) -> tuple[str, dict[str, Any]]:
            if i > 0:
                await asyncio.sleep(i * 0.05)
            prompt = [2000 + i * 1000 + ((j * 37 + i * 13) % 900) for j in range(512)]
            sp = SamplingParams(
                max_tokens=EXPECTED_CORR_OUT_LEN, temperature=0.0, logprobs=2, ignore_eos=True
            )
            final = None
            async for ch in engine.generate(
                TokensPrompt(prompt_token_ids=prompt), sp, request_id=f"corr_r{i}"
            ):
                final = ch
            if final is None or not final.finished:
                raise RuntimeError(f"corr_r{i} did not finish")
            metrics = getattr(final, "metrics", None)
            if metrics and getattr(metrics, "is_corrupted", False):
                raise RuntimeError(f"corr_r{i} reported is_corrupted=True")
            comp = final.outputs[0]
            toks = list(comp.token_ids)
            if len(toks) != EXPECTED_CORR_OUT_LEN:
                raise RuntimeError(f"corr_r{i}: output len {len(toks)} != {EXPECTED_CORR_OUT_LEN}")
            lps = comp.logprobs
            if lps is None or len(lps) != EXPECTED_CORR_OUT_LEN:
                raise RuntimeError(
                    f"corr_r{i}: missing/incomplete logprobs (len={None if lps is None else len(lps)})"
                )
            margins: list[float] = []
            for pos, lp_d in enumerate(lps):
                if not lp_d or len(lp_d) < 2:
                    raise RuntimeError(f"corr_r{i} pos {pos}: expected >=2 top logprobs, got {len(lp_d) if lp_d else 0}")
                items = sorted(lp_d.items(), key=lambda kv: -float(kv[1].logprob))
                for _, obj in items:
                    v = float(obj.logprob)
                    if not math.isfinite(v):
                        raise RuntimeError(f"corr_r{i} pos {pos}: non-finite logprob {v}")
                margins.append(round(float(items[0][1].logprob - items[1][1].logprob), 5))
            if metrics is None or metrics.num_preemptions is None:
                raise RuntimeError(f"corr_r{i}: missing metrics.num_preemptions")
            return f"corr_r{i}", {
                "token_ids": toks,
                "top2_margins": margins,
                "num_preemptions": int(metrics.num_preemptions),
            }

        pairs = await asyncio.gather(*(_one(i) for i in range(EXPECTED_CORR_REQS)))
        await asyncio.wait_for(engine.pause_generation(mode="wait", clear_cache=False), timeout=90.0)
        after, _, prom_stable = await _wait_prom_stable_smoke(reg)
        preempts = int(round(after.get("vllm:num_preemptions", 0.0) - before.get("vllm:num_preemptions", 0.0)))
        d2h_bytes = after.get("vllm:kv_offload_store_bytes", 0.0) - before.get("vllm:kv_offload_store_bytes", 0.0)
        h2d_bytes = after.get("vllm:kv_offload_load_bytes", 0.0) - before.get("vllm:kv_offload_load_bytes", 0.0)
    finally:
        engine.shutdown()

    if not diag_path.exists():
        raise RuntimeError(f"Stage 0B decode-spill diag JSON not written: {diag_path}")
    diag_data = json.loads(diag_path.read_text(encoding="utf-8"))
    planned_dec_h2d = int(diag_data.get("decode_h2d_tokens_total", 0))
    completed_dec_h2d = int(diag_data.get("completed_decode_h2d_tokens_total", 0))
    failed_loads = int(diag_data.get("failed_load_events", 0))
    invalid_blk_events = int(diag_data.get("invalid_block_events", 0))
    return {
        "mode": args.smoke_mode,
        "prom_stable": prom_stable,
        "preemptions": preempts,
        "d2h_bytes_delta": round(d2h_bytes, 2),
        "h2d_bytes_delta": round(h2d_bytes, 2),
        "diag_file": str(diag_path),
        "diag_steps": int(diag_data.get("steps", 0)),
        "decode_h2d_tokens_planned": planned_dec_h2d,
        "decode_h2d_tokens_completed": completed_dec_h2d,
        "decode_h2d_tokens_total": completed_dec_h2d,
        "prompt_h2d_tokens_planned": int(diag_data.get("prompt_h2d_tokens_total", 0)),
        "prompt_h2d_tokens_completed": int(diag_data.get("completed_prompt_h2d_tokens_total", 0)),
        "failed_load_events": failed_loads,
        "invalid_block_events": invalid_blk_events,
        "episode_recompute_tokens": diag_data.get("episode_recompute_tokens", {}),
        "requests": dict(pairs),
    }


def evaluate_decode_spill_results(
    gpu_only_res: dict[str, Any],
    dual_d_res: dict[str, Any],
    *,
    pinning_warnings_gpu: list[str],
    pinning_warnings_dual: list[str],
    min_decode_h2d_tokens: int = MIN_DECODE_H2D_TOKENS,
) -> dict[str, Any]:
    """Pure evaluation function (unit-tested against injected failure modes — P0-2)."""
    ref_reqs = gpu_only_res.get("requests") or {}
    dut_reqs = dual_d_res.get("requests") or {}
    c_errors: list[str] = []
    divergences: list[dict[str, Any]] = []
    exact_matches = 0

    expected_ids = [f"corr_r{i}" for i in range(EXPECTED_CORR_REQS)]
    if sorted(ref_reqs.keys()) != expected_ids:
        c_errors.append(f"gpu_only missing requests: got {sorted(ref_reqs.keys())}")
    if sorted(dut_reqs.keys()) != expected_ids:
        c_errors.append(f"dual_d missing requests: got {sorted(dut_reqs.keys())}")

    for rid in expected_ids:
        if rid not in ref_reqs or rid not in dut_reqs:
            continue
        r_toks = ref_reqs[rid].get("token_ids") or []
        d_toks = dut_reqs[rid].get("token_ids") or []
        r_margins = ref_reqs[rid].get("top2_margins") or []
        d_margins = dut_reqs[rid].get("top2_margins") or []
        if len(r_toks) != EXPECTED_CORR_OUT_LEN or len(d_toks) != EXPECTED_CORR_OUT_LEN:
            c_errors.append(
                f"{rid}: unexpected output lengths ref={len(r_toks)} dual_d={len(d_toks)} (expected {EXPECTED_CORR_OUT_LEN})"
            )
            continue
        if len(r_margins) != EXPECTED_CORR_OUT_LEN or len(d_margins) != EXPECTED_CORR_OUT_LEN:
            c_errors.append(f"{rid}: incomplete top-2 logprob margins")
            continue
        if not all(math.isfinite(float(m)) for m in r_margins + d_margins):
            c_errors.append(f"{rid}: non-finite top-2 logprob margin detected")
            continue
        if r_toks == d_toks:
            exact_matches += 1
        else:
            first_idx = next(i for i, (a, b) in enumerate(zip(r_toks, d_toks)) if a != b)
            margin = float(r_margins[first_idx])
            divergences.append(
                {
                    "req_id": rid,
                    "first_diff_pos": first_idx,
                    "ref_tok": r_toks[first_idx],
                    "dual_d_tok": d_toks[first_idx],
                    "ref_top2_margin": margin,
                    "low_margin_needs_investigation": margin <= 0.15,
                }
            )

    if divergences:
        c_errors.append(
            f"Greedy parity FAILED ({exact_matches}/{EXPECTED_CORR_REQS} exact matches; "
            "even low-margin divergence must be investigated and cannot auto-pass)"
        )
    if exact_matches != EXPECTED_CORR_REQS and not divergences:
        c_errors.append(f"exact_matches={exact_matches} != {EXPECTED_CORR_REQS}")

    preempts_d = int(dual_d_res.get("preemptions", 0) or 0)
    dec_h2d_completed = int(dual_d_res.get("decode_h2d_tokens_completed", 0) or 0)
    dec_h2d_planned = int(dual_d_res.get("decode_h2d_tokens_planned", 0) or 0)
    h2d_bytes = float(dual_d_res.get("h2d_bytes_delta", 0.0) or 0.0)
    failed_loads = int(dual_d_res.get("failed_load_events", 0) or 0)
    invalid_blks = int(dual_d_res.get("invalid_block_events", 0) or 0)
    diag_steps = int(dual_d_res.get("diag_steps", 0) or 0)

    if not gpu_only_res.get("prom_stable", False) or not dual_d_res.get("prom_stable", False):
        c_errors.append("Prometheus counters did not stabilize in decode-spill smoke")
    if diag_steps <= 0:
        c_errors.append(f"dual_d diagnostic recorded {diag_steps} steps <= 0")
    if preempts_d <= 0:
        c_errors.append("dual_d smoke did not trigger any preemption")
    if dec_h2d_planned < min_decode_h2d_tokens:
        c_errors.append(
            f"dual_d decode_h2d_tokens_planned={dec_h2d_planned} < required {min_decode_h2d_tokens}"
        )
    if dec_h2d_completed < min_decode_h2d_tokens:
        c_errors.append(
            f"dual_d decode_h2d_tokens_completed={dec_h2d_completed} < required {min_decode_h2d_tokens}"
        )
    if h2d_bytes <= 0:
        c_errors.append(f"dual_d Prometheus load_bytes_delta={h2d_bytes} <= 0")
    if failed_loads != 0:
        c_errors.append(f"dual_d reported {failed_loads} failed load event(s)")
    if invalid_blks != 0:
        c_errors.append(f"dual_d reported {invalid_blks} invalid block recovery event(s)")
    if pinning_warnings_gpu:
        c_errors.append(f"gpu_only smoke log had {len(pinning_warnings_gpu)} pinning warning(s)")
    if pinning_warnings_dual:
        c_errors.append(f"dual_d smoke log had {len(pinning_warnings_dual)} pinning warning(s)")

    return {
        "skipped": False,
        "passed": len(c_errors) == 0,
        "errors": c_errors,
        "exact_greedy_matches": f"{exact_matches}/{EXPECTED_CORR_REQS}",
        "exact_greedy_matches_count": exact_matches,
        "expected_reqs": EXPECTED_CORR_REQS,
        "divergences": divergences,
        "gpu_only_preemptions": int(gpu_only_res.get("preemptions", 0) or 0),
        "dual_d_preemptions": preempts_d,
        "dual_d_decode_h2d_tokens_planned": dec_h2d_planned,
        "dual_d_decode_h2d_tokens_completed": dec_h2d_completed,
        "dual_d_decode_h2d_tokens_total": dec_h2d_completed,
        "dual_d_prompt_h2d_tokens_completed": int(dual_d_res.get("prompt_h2d_tokens_completed", 0) or 0),
        "dual_d_h2d_bytes_delta": h2d_bytes,
        "dual_d_d2h_bytes_delta": float(dual_d_res.get("d2h_bytes_delta", 0.0) or 0.0),
        "dual_d_failed_load_events": failed_loads,
        "dual_d_invalid_block_events": invalid_blks,
        "gpu_only_diag_file": gpu_only_res.get("diag_file"),
        "dual_d_diag_file": dual_d_res.get("diag_file"),
        "pinning_warnings_gpu_only": pinning_warnings_gpu,
        "pinning_warnings_dual_d": pinning_warnings_dual,
    }


def evaluate_stage0b_overall(
    smoke_48: dict[str, Any],
    corr_report: dict[str, Any],
) -> bool:
    """Formal Stage 0B pass predicate: BOTH 48G pinning smoke AND non-skipped decode-spill smoke must pass."""
    return bool(
        smoke_48.get("passed") is True
        and not smoke_48.get("pinning_warnings")
        and corr_report.get("skipped") is False
        and corr_report.get("passed") is True
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-48g-worker", action="store_true")
    ap.add_argument("--smoke-decode-spill-worker", action="store_true")
    ap.add_argument("--smoke-mode", default="dual_d", choices=["gpu_only", "dual_d"])
    ap.add_argument("--worker-out", default="")
    ap.add_argument("--diag-out", default="")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen3-32B")
    ap.add_argument("--model-revision", default="")
    ap.add_argument("--distributed-executor-backend", default="mp", choices=["mp", "uni"])
    ap.add_argument("--async-scheduling", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--cpu-bytes", type=int, default=48 * (1 << 30))
    ap.add_argument(
        "--skip-decode-spill-smoke",
        action="store_true",
        help="DEBUG ONLY: skips decode-spill smoke, which forces overall_passed=False and non-zero exit!",
    )
    ap.add_argument("--strict-shm", action="store_true")
    ap.add_argument("--strict-python", action="store_true")
    ap.add_argument("--out", default="results_v3_bailian/stage0b_preflight_smoke.json")
    args = ap.parse_args()

    if args.smoke_48g_worker:
        res = asyncio.run(_run_48g_smoke_worker(args))
        atomic_write_json(Path(args.worker_out), res)
        return

    if args.smoke_decode_spill_worker:
        res = asyncio.run(_run_decode_spill_worker(args))
        atomic_write_json(Path(args.worker_out), res)
        return

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    log_dir = out_p.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print("=== [Stage 0B.1] Host Environment & Exact 8-File PR #79003 Verification ===", flush=True)
    env_rep = check_host_environment(min_shm_gib=64.0, disk_path=out_p.parent)
    patch_rep = verify_installed_pr79003(require_patched=True)
    env_fp, env_fp_fields = compute_env_fingerprint(
        env_rep, patch_rep, model_revision=args.model_revision
    )
    print(json.dumps(env_rep, indent=2), flush=True)
    if args.strict_shm and not env_rep["shm"].get("meets_min_gib", False):
        raise SystemExit(f"FATAL: /dev/shm free={env_rep['shm'].get('free_gib')} GiB < 64 GiB")
    if args.strict_python and not env_rep.get("python_recommended_ok", False):
        raise SystemExit(
            f"FATAL: Python {env_rep['python_version']} fails formal vLLM benchmark gate (requires 3.13.13+ or 3.14.4+)"
        )

    script = str(Path(__file__).resolve())
    base_env = os.environ.copy()
    base_env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    base_env.pop("PROMETHEUS_MULTIPROC_DIR", None)
    base_env["PYTHONPATH"] = str(SUITE_DIR) + (
        ":" + base_env["PYTHONPATH"] if base_env.get("PYTHONPATH") else ""
    )

    # 1. 48 GiB CPU offload pinning + D2H/H2D smoke
    print("\n=== [Stage 0B.2] 48 GiB CPU Offload Init, Pinning & D2H/H2D Smoke ===", flush=True)
    w48_out = out_p.parent / "_tmp_smoke_48g.json"
    w48_log = log_dir / "stage0b_48g_smoke.log"
    cmd_48 = [
        sys.executable,
        script,
        "--smoke-48g-worker",
        "--model", args.model,
        "--distributed-executor-backend", args.distributed_executor_backend,
        "--async-scheduling" if args.async_scheduling else "--no-async-scheduling",
        "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        "--cpu-bytes", str(args.cpu_bytes),
        "--worker-out", str(w48_out),
    ]
    rc_48, log_48 = run_managed_child(cmd_48, w48_log, base_env, timeout_s=900, strict_gpu_clear=True)
    if rc_48 != 0:
        tail = "\n".join(log_48.splitlines()[-40:])
        raise RuntimeError(f"Stage 0B.2 48G smoke failed (rc={rc_48}); log={w48_log}\n--- TAIL ---\n{tail}")
    pin_warns_48 = scan_pinning_warnings(log_48)
    smoke_48 = json.loads(w48_out.read_text(encoding="utf-8"))
    w48_out.unlink(missing_ok=True)
    smoke_48["pinning_warnings"] = pin_warns_48
    if pin_warns_48:
        smoke_48["passed"] = False
        smoke_48["errors"].append(f"Detected {len(pin_warns_48)} CUDA host-pinning warning(s)!")
    print(json.dumps(smoke_48, indent=2), flush=True)

    # 2. Mandatory non-replay post-prompt decode-spill correctness smoke
    if args.skip_decode_spill_smoke:
        corr_report: dict[str, Any] = {
            "skipped": True,
            "passed": False,
            "errors": [
                "--skip-decode-spill-smoke was set; formal Stage 0B requires full 6-req decode-spill verification"
            ],
        }
    else:
        print("\n=== [Stage 0B.3] Non-Replay Post-Prompt Decode-Spill Correctness Smoke ===", flush=True)
        inv_env = base_env.copy()
        inv_env["VLLM_BATCH_INVARIANT"] = "1"
        mode_res: dict[str, Any] = {}
        mode_pin_warns: dict[str, list[str]] = {}
        for smode in ("gpu_only", "dual_d"):
            w_out = out_p.parent / f"_tmp_corr_{smode}.json"
            w_diag = log_dir / f"stage0b_corr_{smode}.diag.json"
            w_log = log_dir / f"stage0b_corr_{smode}.log"
            w_diag.unlink(missing_ok=True)
            cmd_c = [
                sys.executable,
                script,
                "--smoke-decode-spill-worker",
                "--smoke-mode", smode,
                "--model", args.model,
                "--distributed-executor-backend", args.distributed_executor_backend,
                "--async-scheduling" if args.async_scheduling else "--no-async-scheduling",
                "--worker-out", str(w_out),
                "--diag-out", str(w_diag),
            ]
            rc_c, log_c = run_managed_child(cmd_c, w_log, inv_env, timeout_s=900, strict_gpu_clear=True)
            if rc_c != 0:
                tail = "\n".join(log_c.splitlines()[-40:])
                raise RuntimeError(f"Stage 0B.3 {smode} failed (rc={rc_c}); log={w_log}\n--- TAIL ---\n{tail}")
            mode_pin_warns[smode] = scan_pinning_warnings(log_c)
            mode_res[smode] = json.loads(w_out.read_text(encoding="utf-8"))
            w_out.unlink(missing_ok=True)

        corr_report = evaluate_decode_spill_results(
            mode_res["gpu_only"],
            mode_res["dual_d"],
            pinning_warnings_gpu=mode_pin_warns["gpu_only"],
            pinning_warnings_dual=mode_pin_warns["dual_d"],
        )
        print(json.dumps(corr_report, indent=2), flush=True)

    overall_ok = evaluate_stage0b_overall(smoke_48, corr_report)
    final_report = {
        "suite_version": SUITE_VERSION,
        "overall_passed": overall_ok,
        "env_fingerprint": env_fp,
        "env_fingerprint_fields": env_fp_fields,
        "model": args.model,
        "model_revision": args.model_revision,
        "host_env": env_rep,
        "pr79003_prod_files_verified": patch_rep["all_patched"],
        "pr79003_prod_files_digest": patch_rep["actual_prod_files_digest"],
        "smoke_48g_pinning": smoke_48,
        "smoke_decode_spill_correctness": corr_report,
    }
    atomic_write_json(out_p, final_report)
    print(f"\nSaved Stage 0B report to {out_p} (overall_passed={overall_ok})", flush=True)

    if not overall_ok:
        print("FATAL: Stage 0B pre-flight smoke FAILED! Resolve before running main matrix.", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
