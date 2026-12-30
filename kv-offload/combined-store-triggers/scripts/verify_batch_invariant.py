#!/usr/bin/env python3
"""Targeted VLLM_BATCH_INVARIANT=1 greedy divergence audit for corr_6 & Phase 1.

1. Run gpu_only greedy twice under VLLM_BATCH_INVARIANT=1 to confirm bit-exact
   self-reproducibility.
2. Run prompt_only (A), dual_d (D), and preempt_only (C) under VLLM_BATCH_INVARIANT=1
   with logprobs=2 to capture top-2 logprob margin at any divergence token and verify
   preemption/H2D/post-prompt decode chunk reload coverage.
3. Produce an explicit structured verdict covering self-reproducibility, coverage,
   corr_6 preemption status, and decode-chunk reload verification.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


async def _run_worker(args: argparse.Namespace) -> dict[str, Any]:
    from prometheus_client import generate_latest
    from vllm import SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.metrics.prometheus import get_prometheus_registry

    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    os.environ["PYTHONPATH"] = (
        script_dir + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    )
    from verify_stage2_correctness import _extract_prom_metrics

    reqs = [
        json.loads(l) for l in Path(args.trace).read_text().splitlines() if l.strip()
    ]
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
        elif args.mode == "dual_d":
            extra["store_trigger"] = ["on_compute", "on_preemption"]
            extra["offload_prompt_only"] = True
        elif args.mode == "preempt_only":
            extra["store_trigger"] = "on_preemption"
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
        kv_cfg = KVTransferConfig(
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config=extra,
        )

    # Use InstrumentedScheduler/InstrumentedAsyncScheduler to verify exact decode-chunk H2D overlap!
    diag_tmp = str(Path(args.out).with_suffix(".diag.json"))
    os.environ["STAGE2_DIAG_OUT"] = diag_tmp
    sched_cls = (
        "exp_scheduler_diag.InstrumentedAsyncScheduler"
        if args.async_scheduling
        else "exp_scheduler_diag.InstrumentedScheduler"
    )

    engine_args = AsyncEngineArgs(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        block_size=16,
        num_gpu_blocks_override=args.num_gpu_blocks,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_seqs=16,
        max_num_batched_tokens=1024,
        async_scheduling=args.async_scheduling,
        enforce_eager=False,
        kv_transfer_config=kv_cfg,
        scheduler_cls=sched_cls,
        disable_log_stats=False,
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    try:
        warm_sp = SamplingParams(max_tokens=8, temperature=0.0)
        async for _ in engine.generate(
            TokensPrompt(prompt_token_ids=[1001] * 64), warm_sp, request_id="warmup_0"
        ):
            pass
        ok = await engine.reset_prefix_cache(reset_connector=(args.mode != "gpu_only"))
        assert ok
        await asyncio.sleep(0.2)

        reg = get_prometheus_registry()
        before = _extract_prom_metrics(
            generate_latest(reg).decode("utf-8", errors="replace")
        )

        async def run_one(r: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            if r["arrival_ms"] > 0:
                await asyncio.sleep(r["arrival_ms"] / 1000.0)
            greedy_len = min(args.greedy_max_tokens, len(r["output_token_ids"]))
            sp = SamplingParams(
                max_tokens=greedy_len,
                temperature=0.0,
                logprobs=2,
                ignore_eos=True,
            )
            final = None
            async for chunk in engine.generate(
                TokensPrompt(prompt_token_ids=r["prompt_token_ids"]),
                sp,
                request_id=r["req_id"],
            ):
                final = chunk
            assert final is not None and final.finished
            metrics = getattr(final, "metrics", None)
            is_corrupted = bool(getattr(metrics, "is_corrupted", False))
            assert not is_corrupted, f"{r['req_id']} is_corrupted=True"
            comp = final.outputs[0]
            toks = list(comp.token_ids)
            assert len(toks) == greedy_len, f"{r['req_id']}: len {len(toks)} != {greedy_len}"
            assert comp.logprobs is not None and len(comp.logprobs) == greedy_len

            top2_margins: list[float] = []
            top2_pairs: list[list[Any]] = []
            for lp_d in comp.logprobs:
                items = sorted(lp_d.items(), key=lambda kv: -kv[1].logprob)
                for _, obj in items:
                    assert math.isfinite(float(obj.logprob)), f"{r['req_id']} non-finite logprob"
                if len(items) >= 2:
                    margin = float(items[0][1].logprob - items[1][1].logprob)
                    top2_margins.append(round(margin, 5))
                    top2_pairs.append(
                        [
                            [int(items[0][0]), round(float(items[0][1].logprob), 5)],
                            [int(items[1][0]), round(float(items[1][1].logprob), 5)],
                        ]
                    )
                elif len(items) == 1:
                    top2_margins.append(999.0)
                    top2_pairs.append([[int(items[0][0]), round(float(items[0][1].logprob), 5)]])
            return r["req_id"], {
                "prompt_len": len(r["prompt_token_ids"]),
                "token_ids": toks,
                "num_preemptions": int(getattr(metrics, "num_preemptions", 0) or 0),
                "is_corrupted": is_corrupted,
                "top2_margins": top2_margins,
                "top2_pairs": top2_pairs,
            }

        pairs = await asyncio.gather(*(run_one(r) for r in reqs))
        await asyncio.sleep(0.25)
        after = _extract_prom_metrics(
            generate_latest(reg).decode("utf-8", errors="replace")
        )
        prom = {k: round(after[k] - before.get(k, 0.0), 6) for k in sorted(after)}
    finally:
        engine.shutdown()

    diag = json.loads(Path(diag_tmp).read_text()) if Path(diag_tmp).exists() else {}
    return {
        "mode": args.mode,
        "vllm_batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT"),
        "prom": prom,
        "decode_h2d_tokens": diag.get("h2d_chunk_multiplicity", {}).get("decode_h2d_tokens", 0),
        "decode_h2d_episodes": diag.get("episode_recompute_tokens", {}).get("decode_h2d_episodes", 0),
        "episodes_brief": [
            {
                "req_id": e["req_id"],
                "C_before": e["C_before"],
                "H_resume": e["H_resume"],
                "load_ext_tokens": e["load_ext_tokens"],
                "load_decode_tokens": e["load_decode_tokens"],
            }
            for e in diag.get("episodes", [])
        ],
        "reqs": dict(pairs),
    }


def _compare(ref: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    exact = 0
    matched_toks = 0
    total_toks = 0
    per_req: dict[str, Any] = {}
    for rid in sorted(ref["reqs"]):
        r1 = ref["reqs"][rid]
        r2 = cand["reqs"][rid]
        t1, t2 = r1["token_ids"], r2["token_ids"]
        assert len(t1) == len(t2)
        total_toks += len(t1)
        m = sum(1 for a, b in zip(t1, t2) if a == b)
        matched_toks += m
        first_div = next((i for i, (a, b) in enumerate(zip(t1, t2)) if a != b), None)
        if first_div is None:
            exact += 1
        div_info = None
        if first_div is not None:
            div_info = {
                "pos": first_div,
                "ref_tok": t1[first_div],
                "cand_tok": t2[first_div],
                "ref_top2_margin": r1["top2_margins"][first_div],
                "cand_top2_margin": r2["top2_margins"][first_div],
                "ref_top2": r1["top2_pairs"][first_div],
                "cand_top2": r2["top2_pairs"][first_div],
            }
        per_req[rid] = {
            "exact": first_div is None,
            "matched_toks": m,
            "total_toks": len(t1),
            "ref_preemptions": r1["num_preemptions"],
            "cand_preemptions": r2["num_preemptions"],
            "first_div": div_info,
        }
    return {
        "exact_reqs": exact,
        "total_reqs": len(ref["reqs"]),
        "token_match_pct": round(100.0 * matched_toks / max(1, total_toks), 2),
        "per_req": per_req,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--model", required=True)
    p.add_argument("--trace", required=True)
    p.add_argument("--mode", default="gpu_only")
    p.add_argument("--modes", default="gpu1,gpu2,prompt_only,dual_d,preempt_only")
    p.add_argument("--num-gpu-blocks", type=int, default=160)
    p.add_argument("--max-model-len", type=int, default=1024)
    p.add_argument("--greedy-max-tokens", type=int, default=224)
    p.add_argument("--cpu-bytes", type=int, default=2 * (1 << 30))
    p.add_argument("--blocks-per-chunk", type=int, default=4)
    p.add_argument("--cache-policy", default="lru")
    p.add_argument("--async-scheduling", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    if args.worker:
        res = asyncio.run(_run_worker(args))
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(
            f"[BI-WORKER] mode={args.mode:12s} pre={res['prom'].get('vllm:num_preemptions')} "
            f"d2h={res['prom'].get('vllm:kv_offload_store_bytes', 0)/1e6:.1f}MB "
            f"h2d={res['prom'].get('vllm:kv_offload_load_bytes', 0)/1e6:.1f}MB "
            f"decode_h2d_toks={res['decode_h2d_tokens']} (eps={res['decode_h2d_episodes']})",
            flush=True,
        )
        return

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["VLLM_BATCH_INVARIANT"] = "1"
    script = str(Path(__file__).resolve())

    tag_to_mode = {
        "gpu1": "gpu_only",
        "gpu2": "gpu_only",
        "prompt_only": "prompt_only",
        "dual_d": "dual_d",
        "preempt_only": "preempt_only",
    }
    tags = [t.strip() for t in args.modes.split(",") if t.strip()]
    runs: dict[str, dict[str, Any]] = {}
    for tag in tags:
        mode = tag_to_mode[tag]
        sub = out_p.parent / f"_{out_p.stem}_{tag}.json"
        cmd = [
            sys.executable, script, "--worker",
            "--model", args.model, "--trace", args.trace, "--mode", mode,
            "--num-gpu-blocks", str(args.num_gpu_blocks),
            "--max-model-len", str(args.max_model_len),
            "--greedy-max-tokens", str(args.greedy_max_tokens),
            "--cpu-bytes", str(args.cpu_bytes),
            "--blocks-per-chunk", str(args.blocks_per_chunk),
            "--cache-policy", args.cache_policy,
            "--out", str(sub),
        ]
        if args.async_scheduling:
            cmd.append("--async-scheduling")
        subprocess.run(cmd, check=True, env=env, timeout=600)
        runs[tag] = json.loads(sub.read_text())

    comparisons = {
        f"{tag}_vs_gpu1": _compare(runs["gpu1"], runs[tag])
        for tag in tags if tag != "gpu1"
    }
    d_run = runs.get("dual_d", {})
    g1_g2 = comparisons.get("gpu2_vs_gpu1", {})
    d_g1 = comparisons.get("dual_d_vs_gpu1", {})

    verdict = {
        "gpu_self_exact": g1_g2.get("exact_reqs") == g1_g2.get("total_reqs"),
        "dual_d_exact_vs_gpu1": d_g1.get("exact_reqs") == d_g1.get("total_reqs"),
        "dual_d_preemptions": d_run.get("prom", {}).get("vllm:num_preemptions", 0),
        "dual_d_h2d_bytes": d_run.get("prom", {}).get("vllm:kv_offload_load_bytes", 0),
        "dual_d_decode_h2d_tokens": d_run.get("decode_h2d_tokens", 0),
        "dual_d_decode_h2d_episodes": d_run.get("decode_h2d_episodes", 0),
        "corr_6_preempted_in_dual_d": d_run.get("reqs", {}).get("corr_6", {}).get("num_preemptions", 0),
        "coverage_sufficient": bool(
            (d_run.get("prom", {}).get("vllm:num_preemptions", 0) or 0) > 0
            and (d_run.get("prom", {}).get("vllm:kv_offload_load_bytes", 0) or 0) > 0
            and (d_run.get("decode_h2d_tokens", 0) or 0) > 0
        ),
    }

    summary = {
        "vllm_batch_invariant": "1",
        "cache_policy": args.cache_policy,
        "async_scheduling": args.async_scheduling,
        "verdict": verdict,
        "prom": {k: v["prom"] for k, v in runs.items()},
        "decode_h2d_coverage": {
            k: {
                "decode_h2d_tokens": v["decode_h2d_tokens"],
                "decode_h2d_episodes": v["decode_h2d_episodes"],
                "episodes": v["episodes_brief"],
            }
            for k, v in runs.items()
        },
        "comparisons": comparisons,
    }
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n=== BATCH-INVARIANT SUMMARY ({out_p.name}) ===")
    print("VERDICT:", json.dumps(verdict))
    for name, cmp_d in comparisons.items():
        print(f"  {name:22s}: {cmp_d['exact_reqs']}/{cmp_d['total_reqs']} exact ({cmp_d['token_match_pct']}%)")
        for rid, info in cmp_d["per_req"].items():
            if not info["exact"]:
                print(f"    DIV {rid}: ref_pre={info['ref_preemptions']} cand_pre={info['cand_preemptions']} {info['first_div']}")


if __name__ == "__main__":
    main()
