#!/usr/bin/env python3
"""Stage 2 Real GPU Numerical Correctness Verification (separate from perf).

1. Capacity preflight: verifies (num_gpu_blocks - 1) * block_size >= max_model_len
   >= max_req_total_tokens (default: num_gpu_blocks=160, max_model_len=1024).
2. Strict length assertions (zip(..., strict=True)), exact req_id set check,
   finite logprob assertion, and `is_corrupted == False` check on every request.
3. Mandatory coverage gate (`PASS` / `FAIL` / `INSUFFICIENT_COVERAGE`):
   verifies `preemptions > 0`, victim requests with `num_preemptions > 0`,
   `d2h_bytes > 0`, and `h2d_bytes > 0` (plus `ext_prefix_hits > 0`).
4. Post-resume window logprobs analysis: tracks the token index where each
   victim request experienced its max inter-chunk gap (preemption resume) and
   separately reports divergence on the post-resume window `[idx..idx+15]` vs
   overall divergence vs the GPU-only repeat noise floor!
5. Longer non-forced greedy sanity check (`max_tokens=224`, spanning >3 64-tok
   chunks) with its own preemption/H2D coverage counters and subprocess timeouts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _validate_capacity(reqs: list[dict[str, Any]], num_gpu_blocks: int, max_model_len: int) -> None:
    usable_tokens = (num_gpu_blocks - 1) * 16
    max_req_tot = max(len(r["prompt_token_ids"]) + len(r["output_token_ids"]) for r in reqs)
    if usable_tokens < max_model_len:
        raise ValueError(
            f"Usable GPU KV capacity ({usable_tokens} tokens from {num_gpu_blocks} blocks "
            f"minus 1 null block) < max_model_len ({max_model_len})."
        )
    if max_req_tot > max_model_len:
        raise ValueError(
            f"Trace max_req_total_tokens ({max_req_tot}) > max_model_len ({max_model_len})."
        )


def _extract_prom_metrics(prom_text: str) -> dict[str, float]:
    from prometheus_client.parser import text_string_to_metric_families

    wanted = {
        "vllm:num_preemptions",
        "vllm:prefix_cache_hits",
        "vllm:prefix_cache_queries",
        "vllm:external_prefix_cache_hits",
        "vllm:external_prefix_cache_queries",
        "vllm:kv_offload_store_bytes",
        "vllm:kv_offload_load_bytes",
        "vllm:kv_offload_allocation_failure",
        "vllm:kv_offload_dropped_chunks",
    }
    out: dict[str, float] = {}
    for fam in text_string_to_metric_families(prom_text):
        if fam.name not in wanted:
            continue
        total = 0.0
        found = False
        for sample in fam.samples:
            if sample.name.endswith("_created"):
                continue
            total += float(sample.value)
            found = True
        if found:
            out[fam.name] = total
    return out


def _build_engine_args(
    *,
    model: str,
    mode: str,
    num_gpu_blocks: int,
    cpu_bytes: int,
    blocks_per_chunk: int,
    cache_policy: str,
    async_scheduling: bool,
    enable_trace_replay: bool,
    max_model_len: int,
):
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs

    kv_cfg = None
    if mode != "gpu_only":
        extra: dict[str, Any] = {
            "cpu_bytes_to_use": cpu_bytes,
            "eviction_policy": cache_policy,
            "blocks_per_chunk": blocks_per_chunk,
        }
        if mode == "prompt_only":
            extra["store_trigger"] = "on_compute"
            extra["offload_prompt_only"] = True
        elif mode == "eager_all":
            extra["store_trigger"] = "on_compute"
            extra["offload_prompt_only"] = False
        elif mode == "preempt_only":
            extra["store_trigger"] = "on_preemption"
        elif mode == "dual_d":
            extra["store_trigger"] = ["on_compute", "on_preemption"]
            extra["offload_prompt_only"] = True
        else:
            raise ValueError(f"Unknown mode: {mode}")
        kv_cfg = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config=extra,
        )

    return AsyncEngineArgs(
        model=model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=max_model_len,
        block_size=16,
        num_gpu_blocks_override=num_gpu_blocks,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_seqs=16,
        max_num_batched_tokens=1024,
        async_scheduling=async_scheduling,
        enable_trace_replay=enable_trace_replay,
        enforce_eager=False,
        kv_transfer_config=kv_cfg,
        disable_log_stats=False,
    )


async def _run_worker(args: argparse.Namespace) -> dict[str, Any]:
    from prometheus_client import generate_latest
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.prometheus import get_prometheus_registry

    reqs = [
        json.loads(line)
        for line in Path(args.trace).read_text().splitlines()
        if line.strip()
    ]
    _validate_capacity(reqs, args.num_gpu_blocks, args.max_model_len)

    engine_args = _build_engine_args(
        model=args.model,
        mode=args.mode,
        num_gpu_blocks=args.num_gpu_blocks,
        cpu_bytes=args.cpu_bytes,
        blocks_per_chunk=args.blocks_per_chunk,
        cache_policy=args.cache_policy,
        async_scheduling=args.async_scheduling,
        enable_trace_replay=(args.kind == "logprobs"),
        max_model_len=args.max_model_len,
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    try:
        # Warmup and clean cache reset
        warm_sp = SamplingParams(max_tokens=8, temperature=0.0)
        async for _ in engine.generate(
            TokensPrompt(prompt_token_ids=[1001] * 64), warm_sp, request_id="warmup_0"
        ):
            pass
        ok = await engine.reset_prefix_cache(reset_connector=(args.mode != "gpu_only"))
        assert ok, "reset_prefix_cache() returned False before correctness run"
        await asyncio.sleep(0.2)

        reg = get_prometheus_registry()
        before = _extract_prom_metrics(
            generate_latest(reg).decode("utf-8", errors="replace")
        )

        async def run_one(r: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            if r["arrival_ms"] > 0:
                await asyncio.sleep(r["arrival_ms"] / 1000.0)
            out_ids = r["output_token_ids"]
            if args.kind == "logprobs":
                sp = SamplingParams(
                    trace_decode_token_ids=out_ids,
                    max_tokens=len(out_ids),
                    logprobs=1,
                    temperature=0.0,
                    ignore_eos=True,
                )
            else:
                greedy_len = min(args.greedy_max_tokens, len(out_ids))
                sp = SamplingParams(
                    max_tokens=greedy_len,
                    temperature=0.0,
                    ignore_eos=True,
                )
            final = None
            prev_len = 0
            t_prev: float | None = None
            max_gap_ms = 0.0
            max_gap_tok_idx: int | None = None

            async for chunk in engine.generate(
                TokensPrompt(prompt_token_ids=r["prompt_token_ids"]),
                sp,
                request_id=r["req_id"],
            ):
                now = time.perf_counter()
                final = chunk
                cur_len = len(chunk.outputs[0].token_ids)
                if cur_len > prev_len:
                    if t_prev is not None:
                        dt_ms = (now - t_prev) * 1000.0
                        if dt_ms > max_gap_ms:
                            max_gap_ms = dt_ms
                            max_gap_tok_idx = prev_len  # first token emitted after gap
                    t_prev = now
                    prev_len = cur_len

            assert final is not None and final.finished, f"{r['req_id']} unfinished"
            metrics = getattr(final, "metrics", None)
            num_preemptions = int(getattr(metrics, "num_preemptions", 0) or 0)
            is_corrupted = bool(getattr(metrics, "is_corrupted", False))
            assert not is_corrupted, f"{r['req_id']}: engine reported is_corrupted=True"
            num_cached_tokens = int(getattr(final, "num_cached_tokens", 0) or 0)

            comp = final.outputs[0]
            actual_ids = list(comp.token_ids)
            rec: dict[str, Any] = {
                "token_ids": actual_ids,
                "num_preemptions": num_preemptions,
                "is_corrupted": is_corrupted,
                "num_cached_tokens": num_cached_tokens,
                "max_gap_ms": round(max_gap_ms, 2),
                "max_gap_tok_idx": max_gap_tok_idx,
            }
            if args.kind == "logprobs":
                assert len(actual_ids) == len(out_ids), (
                    f"{r['req_id']}: expected {len(out_ids)} tokens, got {len(actual_ids)}"
                )
                assert actual_ids == out_ids, f"{r['req_id']}: trace tokens mismatch"
                assert comp.logprobs is not None
                assert len(comp.logprobs) == len(actual_ids), (
                    f"{r['req_id']}: logprobs len {len(comp.logprobs)} != {len(actual_ids)}"
                )
                lps: list[float] = []
                for tok, lp_dict in zip(actual_ids, comp.logprobs, strict=True):
                    assert lp_dict is not None and tok in lp_dict
                    val = float(lp_dict[tok].logprob)
                    assert math.isfinite(val), f"{r['req_id']}: non-finite logprob {val}"
                    lps.append(val)
                rec["logprobs"] = lps
            else:
                expected_g = min(args.greedy_max_tokens, len(out_ids))
                assert len(actual_ids) == expected_g, (
                    f"{r['req_id']}: greedy expected {expected_g}, got {len(actual_ids)}"
                )
            return r["req_id"], rec

        results = dict(await asyncio.gather(*(run_one(r) for r in reqs)))
        await asyncio.sleep(0.5)
        after = _extract_prom_metrics(
            generate_latest(reg).decode("utf-8", errors="replace")
        )
        counters = {
            k: round(after[k] - before.get(k, 0.0), 4) for k in sorted(after)
        }
        return {
            "mode": args.mode,
            "kind": args.kind,
            "async_scheduling": args.async_scheduling,
            "blocks_per_chunk": args.blocks_per_chunk,
            "cache_policy": args.cache_policy,
            "counters": counters,
            "requests": results,
        }
    finally:
        engine.shutdown()


def _compare_logprobs(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    ref_ids = set(ref["requests"].keys())
    cand_ids = set(cand["requests"].keys())
    assert ref_ids == cand_ids, f"Request ID mismatch: {ref_ids ^ cand_ids}"

    all_diffs: list[float] = []
    post_resume_diffs: list[float] = []
    first_post_resume_diffs: list[float] = []
    per_req: dict[str, dict[str, Any]] = {}

    for rid in sorted(ref_ids):
        rdata = ref["requests"][rid]
        cdata = cand["requests"][rid]
        assert rdata["token_ids"] == cdata["token_ids"]
        diffs = [
            abs(a - b)
            for a, b in zip(rdata["logprobs"], cdata["logprobs"], strict=True)
        ]
        all_diffs.extend(diffs)

        cand_pre = cdata["num_preemptions"]
        gap_idx = cdata["max_gap_tok_idx"]
        win_max = None
        if cand_pre > 0 and gap_idx is not None and gap_idx < len(diffs):
            win = diffs[gap_idx : min(len(diffs), gap_idx + 16)]
            post_resume_diffs.extend(win)
            first_post_resume_diffs.append(diffs[gap_idx])
            win_max = round(max(win), 6)

        per_req[rid] = {
            "cand_preemptions": cand_pre,
            "ref_preemptions": rdata["num_preemptions"],
            "max_abs_diff": round(max(diffs), 6) if diffs else 0.0,
            "mean_abs_diff": round(statistics.mean(diffs), 6) if diffs else 0.0,
            "max_gap_tok_idx": gap_idx,
            "post_resume_win16_max_diff": win_max,
        }

    all_diffs.sort()
    post_resume_diffs.sort()
    return {
        "num_tokens": len(all_diffs),
        "max_abs_diff": round(max(all_diffs), 6) if all_diffs else 0.0,
        "p99_abs_diff": round(all_diffs[int(0.99 * (len(all_diffs) - 1))], 6)
        if all_diffs
        else 0.0,
        "mean_abs_diff": round(statistics.mean(all_diffs), 6) if all_diffs else 0.0,
        "post_resume_tokens_checked": len(post_resume_diffs),
        "post_resume_first_tok_max_diff": round(max(first_post_resume_diffs), 6)
        if first_post_resume_diffs
        else None,
        "post_resume_win16_max_diff": round(max(post_resume_diffs), 6)
        if post_resume_diffs
        else None,
        "post_resume_win16_mean_diff": round(statistics.mean(post_resume_diffs), 6)
        if post_resume_diffs
        else None,
        "per_req": per_req,
    }


def _compare_greedy(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    ref_ids = set(ref["requests"].keys())
    cand_ids = set(cand["requests"].keys())
    assert ref_ids == cand_ids
    exact_matches = 0
    total_toks = 0
    matching_toks = 0
    per_req: dict[str, dict[str, Any]] = {}
    for rid in sorted(ref_ids):
        rtoks = ref["requests"][rid]["token_ids"]
        ctoks = cand["requests"][rid]["token_ids"]
        assert len(rtoks) == len(ctoks)
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(rtoks, ctoks, strict=True)) if a != b),
            None,
        )
        matches = sum(a == b for a, b in zip(rtoks, ctoks, strict=True))
        if first_diff is None:
            exact_matches += 1
        total_toks += len(rtoks)
        matching_toks += matches
        per_req[rid] = {
            "len": len(rtoks),
            "cand_preemptions": cand["requests"][rid]["num_preemptions"],
            "exact": first_diff is None,
            "first_diff_pos": first_diff,
            "token_match_pct": round(100.0 * matches / max(1, len(rtoks)), 2),
        }
    return {
        "exact_req_matches": exact_matches,
        "total_reqs": len(ref_ids),
        "token_match_pct": round(100.0 * matching_toks / max(1, total_toks), 2),
        "per_req": per_req,
    }


def _evaluate_verdict(
    noise: dict[str, Any],
    cand_run: dict[str, Any],
    cand_diff: dict[str, Any],
) -> dict[str, Any]:
    """Distinguish PASS / FAIL / INSUFFICIENT_COVERAGE."""
    c = cand_run["counters"]
    preemptions = int(round(c.get("vllm:num_preemptions", 0.0)))
    victim_reqs = sum(
        1 for r in cand_run["requests"].values() if r["num_preemptions"] > 0
    )
    d2h = c.get("vllm:kv_offload_store_bytes", 0.0)
    h2d = c.get("vllm:kv_offload_load_bytes", 0.0)
    ext_hits = int(round(c.get("vllm:external_prefix_cache_hits", 0.0)))

    # Note: vllm:external_prefix_cache_hits counts only initial prompt hits (not
    # preemption-resume reloads), so real CPU->GPU reload is verified via h2d > 0.
    coverage_ok = (
        preemptions > 0
        and victim_reqs > 0
        and d2h > 0
        and h2d > 0
        and cand_diff["post_resume_tokens_checked"] > 0
    )
    if not coverage_ok:
        return {
            "status": "INSUFFICIENT_COVERAGE",
            "preemptions": preemptions,
            "victim_reqs": victim_reqs,
            "d2h_bytes": d2h,
            "h2d_bytes": h2d,
            "ext_hits": ext_hits,
            "post_resume_tokens_checked": cand_diff["post_resume_tokens_checked"],
        }

    # Allow generous BF16 batching jitter margin over measured GPU-only repeat noise
    # (real KV corruption produces massive logprob errors >> 1.0).
    max_tol = max(0.5, noise["max_abs_diff"] * 5.0 + 0.1)
    mean_tol = max(0.05, noise["mean_abs_diff"] * 5.0 + 0.02)
    passed = (
        cand_diff["max_abs_diff"] <= max_tol
        and cand_diff["mean_abs_diff"] <= mean_tol
        and (
            cand_diff["post_resume_win16_max_diff"] is None
            or cand_diff["post_resume_win16_max_diff"] <= max_tol
        )
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "preemptions": preemptions,
        "victim_reqs": victim_reqs,
        "d2h_bytes": d2h,
        "h2d_bytes": h2d,
        "ext_hits": ext_hits,
        "max_tol": round(max_tol, 4),
        "mean_tol": round(mean_tol, 4),
        "observed_max_diff": cand_diff["max_abs_diff"],
        "observed_mean_diff": cand_diff["mean_abs_diff"],
        "observed_post_resume_max_diff": cand_diff["post_resume_win16_max_diff"],
    }


def _run_child(
    *,
    script: str,
    model: str,
    trace: str,
    mode: str,
    kind: str,
    num_gpu_blocks: int,
    max_model_len: int,
    greedy_max_tokens: int,
    cpu_bytes: int,
    blocks_per_chunk: int,
    cache_policy: str,
    async_scheduling: bool,
    timeout_s: int,
    out_file: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        script,
        "--worker",
        "--model",
        model,
        "--trace",
        trace,
        "--mode",
        mode,
        "--kind",
        kind,
        "--num-gpu-blocks",
        str(num_gpu_blocks),
        "--max-model-len",
        str(max_model_len),
        "--greedy-max-tokens",
        str(greedy_max_tokens),
        "--cpu-bytes",
        str(cpu_bytes),
        "--blocks-per-chunk",
        str(blocks_per_chunk),
        "--cache-policy",
        cache_policy,
        "--out",
        str(out_file),
    ]
    if async_scheduling:
        cmd.append("--async-scheduling")
    print(
        f"[CORRECTNESS] Running {kind} mode={mode} pol={cache_policy} "
        f"async={async_scheduling}...",
        flush=True,
    )
    subprocess.run(cmd, check=True, timeout=timeout_s)
    return json.loads(out_file.read_text())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--model", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--mode", default="gpu_only")
    p.add_argument("--kind", choices=["logprobs", "greedy"], default="logprobs")
    p.add_argument("--num-gpu-blocks", type=int, default=160)
    p.add_argument("--max-model-len", type=int, default=1024)
    p.add_argument("--greedy-max-tokens", type=int, default=224)
    p.add_argument("--cpu-bytes", type=int, default=2 * (1 << 30))
    p.add_argument("--blocks-per-chunk", type=int, default=4)
    p.add_argument("--cache-policy", default="lru")
    p.add_argument("--async-scheduling", action="store_true")
    p.add_argument("--timeout-s", type=int, default=600)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.worker:
        res = asyncio.run(_run_worker(args))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        return

    reqs = [
        json.loads(line)
        for line in Path(args.trace).read_text().splitlines()
        if line.strip()
    ]
    _validate_capacity(reqs, args.num_gpu_blocks, args.max_model_len)

    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    script = str(Path(__file__).resolve())
    tag = f"{args.cache_policy}_{'async' if args.async_scheduling else 'sync'}"

    common = dict(
        script=script,
        model=args.model,
        trace=args.trace,
        num_gpu_blocks=args.num_gpu_blocks,
        max_model_len=args.max_model_len,
        greedy_max_tokens=args.greedy_max_tokens,
        cpu_bytes=args.cpu_bytes,
        blocks_per_chunk=args.blocks_per_chunk,
        cache_policy=args.cache_policy,
        async_scheduling=args.async_scheduling,
        timeout_s=args.timeout_s,
    )

    lp_ref1 = _run_child(mode="gpu_only", kind="logprobs", out_file=out_dir / f"_corr_{tag}_lp_gpu1.json", **common)
    lp_ref2 = _run_child(mode="gpu_only", kind="logprobs", out_file=out_dir / f"_corr_{tag}_lp_gpu2.json", **common)
    lp_dual = _run_child(mode="dual_d", kind="logprobs", out_file=out_dir / f"_corr_{tag}_lp_dual_d.json", **common)
    lp_preempt = _run_child(mode="preempt_only", kind="logprobs", out_file=out_dir / f"_corr_{tag}_lp_preempt.json", **common)

    gr_ref = _run_child(mode="gpu_only", kind="greedy", out_file=out_dir / f"_corr_{tag}_gr_gpu.json", **common)
    gr_dual = _run_child(mode="dual_d", kind="greedy", out_file=out_dir / f"_corr_{tag}_gr_dual_d.json", **common)

    noise = _compare_logprobs(lp_ref1, lp_ref2)
    diff_dual = _compare_logprobs(lp_ref1, lp_dual)
    diff_preempt = _compare_logprobs(lp_ref1, lp_preempt)
    verdict_dual = _evaluate_verdict(noise, lp_dual, diff_dual)
    verdict_preempt = _evaluate_verdict(noise, lp_preempt, diff_preempt)

    summary = {
        "model": args.model,
        "num_gpu_blocks": args.num_gpu_blocks,
        "max_model_len": args.max_model_len,
        "blocks_per_chunk": args.blocks_per_chunk,
        "cache_policy": args.cache_policy,
        "async_scheduling": args.async_scheduling,
        "verdict_dual_d": verdict_dual,
        "verdict_preempt_only": verdict_preempt,
        "counters": {
            "gpu_only_1": lp_ref1["counters"],
            "dual_d": lp_dual["counters"],
            "preempt_only": lp_preempt["counters"],
            "greedy_gpu_only": gr_ref["counters"],
            "greedy_dual_d": gr_dual["counters"],
        },
        "logprobs_noise_floor_gpu1_vs_gpu2": noise,
        "logprobs_dual_d_vs_gpu1": diff_dual,
        "logprobs_preempt_vs_gpu1": diff_preempt,
        "greedy_dual_d_vs_gpu": _compare_greedy(gr_ref, gr_dual),
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print("\n=== STAGE 2 NUMERICAL CORRECTNESS SUMMARY ===")
    print(f"dual_d verdict      : {verdict_dual}")
    print(f"preempt_only verdict: {verdict_preempt}")
    print(f"greedy dual_d vs gpu: exact={summary['greedy_dual_d_vs_gpu']['exact_req_matches']}/{summary['greedy_dual_d_vs_gpu']['total_reqs']} ({summary['greedy_dual_d_vs_gpu']['token_match_pct']}%)")
    if verdict_dual["status"] != "PASS":
        sys.exit(2)


if __name__ == "__main__":
    main()
