#!/usr/bin/env python3
"""Export deterministic frozen JSONL traces & manifest for Stage 2 Real GPU Replay.

1. Explicitly reconstructs Stage 0/1 historical `syfi` and `syfi_heavy` session
   IDs (using the original dict insertion order + seed=42) and EXCLUDES ALL of
   them from `syfi_heavy_holdout` and `syfi_heavy_deploy` so holdout has 0/24
   historical overlap.
2. Separates three crystal-clear heavy Syfi roles:
   - `syfi_heavy_legacy`: exact 24 sessions from Stage 0/1 (CPU->GPU anchor)
   - `syfi_heavy`: 24 dev sessions (excluding legacy) for GPU pilot/calibration
   - `syfi_heavy_holdout`: 24 strictly unseen locked holdout sessions (0 overlap
     with legacy, Stage 0/1 general syfi, dev, or deploy)
   - `syfi_heavy_deploy`: 64 strictly unseen sessions for 32B natural-capacity runs
3. Fixes prompt cap overshoot (`keep = min(keep, in_len - 16)`) so every prompt
   strictly satisfies `len(prompt) == in_len <= max_prompt_len`.
4. Handles Mooncake last partial hash block (`input_length % 512`) cleanly and
   documents exact scaling (~1/8) in `manifest.json`.
5. Records full SHA256 hashes, prompt/output distributions, truncation rates,
   adjacent-turn LCP, previous-output retention fraction, and non-contiguous
   original round fraction in `manifest.json`.

Every token ID is strictly in [1000, 30000], avoiding BOS/EOS/special tokens on
DeepSeek-R1-Distill-Llama-8B (vocab 128256) and Qwen2.5/Qwen3 (vocab 151936+).
"""

from __future__ import annotations

import os

import gzip
import hashlib
import json
import random
import statistics
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SYFI_PATH = os.environ.get("SYFI_TRACE_PATH", "./syfi_coding_trace.v0.0.1.jsonl.gz")
MOONCAKE_PATH = (
    os.environ.get("MOONCAKE_TRACE_PATH", "./conversation_trace.jsonl")
)
OUT_DIR = Path(os.environ.get("TRACE_OUT_DIR", "./traces"))
GENERATOR_VERSION = "stage2_v2_clean_holdout"


@dataclass
class TraceReq:
    req_id: str
    arrival_ms: float
    prompt_token_ids: list[int]
    output_token_ids: list[int]
    session_id: str = ""
    turn_idx: int = 0
    dep_req_id: str | None = None
    think_gap_ms: float = 0.0


def _tok_block(tag: int, length: int) -> list[int]:
    rng = random.Random(tag)
    return [rng.randint(1000, 30000) for _ in range(length)]


def _lcp_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def build_w1_or_w2(
    *,
    name: str,
    strip_thinking: bool,
    num_sessions: int = 24,
    turns_per_session: int = 4,
    sys_prompt_len: int = 512,
    init_prompt_len: int = 768,
    turn_append_len: int = 256,
    decode_min: int = 512,
    decode_max: int = 1280,
    think_gap_ms: float = 1500.0,
    arrival_span_ms: float = 8000.0,
    seed: int = 42,
) -> list[TraceReq]:
    rng = random.Random(seed)
    shared_sys = _tok_block(1001, sys_prompt_len)
    reqs: list[TraceReq] = []
    for s in range(num_sessions):
        arr = rng.uniform(0.0, arrival_span_ms)
        ctx = list(shared_sys) + _tok_block(100_000 + s * 100, init_prompt_len)
        prev_rid: str | None = None
        for t in range(turns_per_session):
            rid = f"{name}_s{s}_t{t}"
            if t > 0:
                ctx = ctx + _tok_block(200_000 + s * 100 + t, turn_append_len)
            out_len = rng.randint(decode_min, decode_max)
            out_toks = _tok_block(500_000 + s * 100 + t, out_len)
            reqs.append(
                TraceReq(
                    req_id=rid,
                    arrival_ms=round(arr if t == 0 else 0.0, 2),
                    prompt_token_ids=list(ctx),
                    output_token_ids=out_toks,
                    session_id=f"{name}_s{s}",
                    turn_idx=t,
                    dep_req_id=prev_rid,
                    think_gap_ms=think_gap_ms if prev_rid else 0.0,
                )
            )
            if strip_thinking:
                ans = _tok_block(800_000 + s * 100 + t, 128)
                ctx = ctx + ans
            else:
                ctx = ctx + out_toks
            prev_rid = rid
    return reqs


def build_w5_mixed(seed: int = 42) -> list[TraceReq]:
    reqs = build_w1_or_w2(
        name="w5long",
        strip_thinking=True,
        num_sessions=16,
        turns_per_session=4,
        sys_prompt_len=512,
        init_prompt_len=768,
        turn_append_len=256,
        decode_min=640,
        decode_max=1400,
        think_gap_ms=1200.0,
        arrival_span_ms=6000.0,
        seed=seed,
    )
    rng = random.Random(seed + 7)
    short_sys = _tok_block(2002, 512)
    for i in range(32):
        rid = f"w5short_{i}"
        p = list(short_sys) + _tok_block(900_000 + i, rng.randint(512, 1536))
        o = _tok_block(950_000 + i, rng.randint(64, 192))
        reqs.append(
            TraceReq(
                req_id=rid,
                arrival_ms=round(rng.uniform(500.0, 12000.0), 2),
                prompt_token_ids=p,
                output_token_ids=o,
                session_id=f"short_{i}",
                turn_idx=0,
            )
        )
    return reqs


def _load_syfi_raw(path: str = SYFI_PATH) -> dict[str, list[dict]]:
    """Preserves exact file insertion order (matching Stage 0/1)."""
    sessions: dict[str, list[dict]] = defaultdict(list)
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if (r.get("reasoning_output_tokens") or 0) > 0:
                sessions[r["session_id"]].append(r)
    return sessions


def _eligible_syfi_legacy_order(
    sessions: dict[str, list[dict]],
    *,
    max_turns: int = 5,
    min_session_out: int = 4000,
    seed: int = 42,
) -> list[tuple[str, list[dict]]]:
    eligible: list[tuple[str, list[dict]]] = []
    for sid, rlist in sessions.items():
        rlist_sorted = sorted(rlist, key=lambda x: x["round_index"])
        if len(rlist_sorted) >= max_turns and (
            sum((x.get("output_tokens") or 0) for x in rlist_sorted[:max_turns])
            >= min_session_out
        ):
            eligible.append((sid, rlist_sorted[:max_turns]))
    rng = random.Random(seed)
    rng.shuffle(eligible)
    return eligible


def _eligible_syfi_sorted_filtered(
    sessions: dict[str, list[dict]],
    *,
    exclude_sids: set[str],
    max_turns: int = 5,
    min_session_out: int = 4000,
    seed: int = 20261229,
) -> list[tuple[str, list[dict]]]:
    eligible: list[tuple[str, list[dict]]] = []
    for sid in sorted(sessions):
        if sid in exclude_sids:
            continue
        rlist_sorted = sorted(sessions[sid], key=lambda x: x["round_index"])
        if len(rlist_sorted) >= max_turns and (
            sum((x.get("output_tokens") or 0) for x in rlist_sorted[:max_turns])
            >= min_session_out
        ):
            eligible.append((sid, rlist_sorted[:max_turns]))
    rng = random.Random(seed)
    rng.shuffle(eligible)
    return eligible


def build_syfi_from_slice(
    chosen: list[tuple[str, list[dict]]],
    *,
    prefix_name: str,
    input_scale: float = 1 / 12.0,
    output_scale: float = 1.0,
    max_prompt_len: int = 4096,
    max_out_len: int = 2048,
    arrival_span_ms: float = 6000.0,
    think_gap_scale: float = 1.0,
    tag_offset: int = 0,
    seed: int = 42,
) -> tuple[list[TraceReq], dict[str, Any]]:
    rng = random.Random(seed + tag_offset)
    reqs: list[TraceReq] = []
    raw_in_lens: list[int] = []
    raw_out_lens: list[int] = []
    out_truncated = 0
    in_truncated = 0
    non_contiguous_turns = 0
    turn_transitions = 0
    prev_out_reused_turns = 0
    lcp_ratios: list[float] = []

    for s_idx, (sid, rlist) in enumerate(chosen):
        arr = rng.uniform(0.0, arrival_span_ms)
        prev_prompt: list[int] = []
        prev_out: list[int] = []
        prev_rid: str | None = None
        for t, r in enumerate(rlist):
            in_raw = max(256, r.get("input_tokens_total") or 1024)
            pref_raw = r.get("prefix_tokens") or 0
            out_raw = max(64, r.get("output_tokens") or 128)
            raw_in_lens.append(in_raw)
            raw_out_lens.append(out_raw)
            if int(round(in_raw * input_scale)) > max_prompt_len:
                in_truncated += 1
            if int(round(out_raw * output_scale)) > max_out_len:
                out_truncated += 1

            in_len = max(128, min(max_prompt_len, int(round(in_raw * input_scale))))
            out_len = max(64, min(max_out_len, int(round(out_raw * output_scale))))
            pref_frac = min(1.0, pref_raw / max(1, in_raw))
            pref_len = int(round(in_len * pref_frac))

            if t == 0 or not prev_prompt:
                prompt = _tok_block(3_000_000 + tag_offset + s_idx * 50, in_len)
            else:
                turn_transitions += 1
                if r["round_index"] != rlist[t - 1]["round_index"] + 1:
                    non_contiguous_turns += 1
                prev_in_raw = rlist[t - 1].get("input_tokens_total") or 1
                if pref_raw <= prev_in_raw:
                    keep = min(len(prev_prompt), pref_len, in_len - 16)
                    prompt = prev_prompt[:keep] + _tok_block(
                        3_500_000 + tag_offset + s_idx * 50 + t,
                        in_len - keep,
                    )
                else:
                    prev_out_reused_turns += 1
                    combined = prev_prompt + prev_out
                    keep = min(len(combined), pref_len, in_len - 16)
                    prompt = combined[:keep] + _tok_block(
                        3_500_000 + tag_offset + s_idx * 50 + t,
                        in_len - keep,
                    )
                lcp_ratios.append(_lcp_len(prev_prompt + prev_out, prompt) / max(1, len(prompt)))

            assert len(prompt) == in_len <= max_prompt_len, (len(prompt), in_len)
            out_toks = _tok_block(4_000_000 + tag_offset + s_idx * 50 + t, out_len)
            rid = f"{prefix_name}_s{s_idx}_t{t}"
            tools = r.get("tools") or []
            gap_ms = 1200.0
            if tools and tools[0].get("tool_wall_latency_ms"):
                gap_ms = float(
                    min(4000.0, max(500.0, tools[0]["tool_wall_latency_ms"]))
                )
            gap_ms *= think_gap_scale
            reqs.append(
                TraceReq(
                    req_id=rid,
                    arrival_ms=round(arr if t == 0 else 0.0, 2),
                    prompt_token_ids=prompt,
                    output_token_ids=out_toks,
                    session_id=sid,
                    turn_idx=t,
                    dep_req_id=prev_rid,
                    think_gap_ms=round(gap_ms, 1) if prev_rid else 0.0,
                )
            )
            prev_prompt = prompt
            prev_out = out_toks
            prev_rid = rid

    extra_stats = {
        "source": "syfi_coding_trace.v0.0.1.jsonl.gz (scaled structured replay)",
        "input_scale": input_scale,
        "output_scale": output_scale,
        "max_prompt_len": max_prompt_len,
        "max_out_len": max_out_len,
        "raw_prompt_median": int(statistics.median(raw_in_lens)),
        "raw_output_median": int(statistics.median(raw_out_lens)),
        "prompt_truncated_count": in_truncated,
        "output_truncated_count": out_truncated,
        "non_contiguous_turn_pct": round(
            100.0 * non_contiguous_turns / max(1, turn_transitions), 1
        ),
        "prev_output_reused_turn_pct": round(
            100.0 * prev_out_reused_turns / max(1, turn_transitions), 1
        ),
        "mean_adjacent_lcp_pct": round(100.0 * statistics.mean(lcp_ratios), 1)
        if lcp_ratios
        else 0.0,
    }
    return reqs, extra_stats


def build_mooncake_conv_scaled(
    path: str = MOONCAKE_PATH,
    num_reqs: int = 160,
    hash_block_tokens: int = 64,
    max_hash_blocks: int = 80,
    time_compress: float = 0.04,
) -> tuple[list[TraceReq], dict[str, Any]]:
    """Scaled replay of Mooncake conversation_trace.jsonl (~1/8 input scale:
    512-tok hash blocks -> 64-tok blocks, preserving last partial block ratio)."""
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if 1 <= len(r["hash_ids"]) <= max_hash_blocks:
                rows.append(r)
                if len(rows) >= num_reqs:
                    break
    t0 = rows[0]["timestamp"]
    block_cache: dict[int, list[int]] = {}
    reqs: list[TraceReq] = []
    raw_in_total = 0
    for i, r in enumerate(rows):
        hids = r["hash_ids"]
        raw_in = int(r.get("input_length") or len(hids) * 512)
        raw_in_total += raw_in
        toks: list[int] = []
        for idx, h in enumerate(hids):
            if h not in block_cache:
                block_cache[h] = _tok_block(7_000_000 + h, hash_block_tokens)
            if idx == len(hids) - 1:
                rem = raw_in - (len(hids) - 1) * 512
                if 0 < rem < 512:
                    last_len = max(16, int(round(rem * hash_block_tokens / 512.0)))
                    toks.extend(block_cache[h][:last_len])
                else:
                    toks.extend(block_cache[h])
            else:
                toks.extend(block_cache[h])
        out_len = max(32, min(1536, r["output_length"]))
        out_toks = _tok_block(8_000_000 + i, out_len)
        reqs.append(
            TraceReq(
                req_id=f"mc_conv_{i}",
                arrival_ms=round((r["timestamp"] - t0) * time_compress, 2),
                prompt_token_ids=toks,
                output_token_ids=out_toks,
                session_id=f"mc_{i}",
                turn_idx=0,
            )
        )
    extra_stats = {
        "source": "Mooncake FAST25 conversation_trace.jsonl (1/8 scaled hash-tree replay)",
        "raw_prompt_total": raw_in_total,
        "hash_block_tokens": hash_block_tokens,
        "time_compress": time_compress,
    }
    return reqs, extra_stats


def build_correctness_trace() -> tuple[list[TraceReq], dict[str, Any]]:
    """Compact high-preemption trace guaranteeing preemption + decode spill +
    same-request decode reload under num_gpu_blocks=160 (2,544 usable tokens).
    8 concurrent requests x (512..640 prompt + 256..320 decode) ~= 6,400 total
    tokens > 2.5x GPU pool, with max_req_total = 960 < max_model_len = 1024."""
    shared_sys = _tok_block(99001, 256)
    reqs: list[TraceReq] = []
    for i in range(8):
        p = list(shared_sys) + _tok_block(99100 + i, 256 + (i % 3) * 64)
        o = _tok_block(99200 + i, 256 + (i % 2) * 64)
        reqs.append(
            TraceReq(
                req_id=f"corr_{i}",
                arrival_ms=float(i * 30),
                prompt_token_ids=p,
                output_token_ids=o,
                session_id=f"corr_s{i}",
                turn_idx=0,
            )
        )
    return reqs, {"source": "synthetic high-preemption correctness workload"}


def save_trace(
    name: str, reqs: list[TraceReq], extra_stats: dict[str, Any] | None = None
) -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{name}.jsonl"
    h = hashlib.sha256()
    with open(out_path, "w") as f:
        for r in reqs:
            assert all(1000 <= t <= 30000 for t in r.prompt_token_ids)
            assert all(1000 <= t <= 30000 for t in r.output_token_ids)
            line = json.dumps(asdict(r)) + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    prompt_lens = [len(r.prompt_token_ids) for r in reqs]
    out_lens = [len(r.output_token_ids) for r in reqs]
    max_total = max(p + o for p, o in zip(prompt_lens, out_lens))
    info: dict[str, Any] = {
        "name": name,
        "path": str(out_path),
        "sha256": h.hexdigest(),
        "num_reqs": len(reqs),
        "num_sessions": len({r.session_id for r in reqs}),
        "has_dependencies": any(r.dep_req_id is not None for r in reqs),
        "total_prompt_tokens": sum(prompt_lens),
        "total_output_tokens": sum(out_lens),
        "prompt_median": int(statistics.median(prompt_lens)),
        "output_median": int(statistics.median(out_lens)),
        "max_prompt_len_actual": max(prompt_lens),
        "max_output_len_actual": max(out_lens),
        "max_req_total_tokens": max_total,
    }
    if extra_stats:
        info["meta"] = extra_stats
    return info


def main() -> None:
    raw_sessions = _load_syfi_raw()

    # 1. Exact reconstruction of Stage 0/1 historical session sets
    legacy_heavy_all = _eligible_syfi_legacy_order(
        raw_sessions, min_session_out=4000, seed=42
    )
    legacy_gen_all = _eligible_syfi_legacy_order(
        raw_sessions, min_session_out=1500, seed=42
    )
    legacy_heavy_24 = legacy_heavy_all[:24]
    legacy_gen_24 = legacy_gen_all[:24]
    historical_seen_sids = {sid for sid, _ in legacy_heavy_24} | {
        sid for sid, _ in legacy_gen_24
    }

    # 2. Sample STRICTLY DISJOINT Dev, Locked Holdout, and Deploy slices from
    #    remaining unseen heavy sessions (zero overlap with Stage 0/1!)
    unseen_heavy = _eligible_syfi_sorted_filtered(
        raw_sessions,
        exclude_sids=historical_seen_sids,
        min_session_out=4000,
        seed=20261229,
    )
    assert len(unseen_heavy) >= 112, f"Need >=112 unseen heavy sessions, got {len(unseen_heavy)}"

    dev_heavy_24 = unseen_heavy[:24]
    locked_holdout_24 = unseen_heavy[24:48]
    deploy_heavy_64 = unseen_heavy[48:112]

    sids_legacy = {sid for sid, _ in legacy_heavy_24}
    sids_dev = {sid for sid, _ in dev_heavy_24}
    sids_hold = {sid for sid, _ in locked_holdout_24}
    sids_depl = {sid for sid, _ in deploy_heavy_64}

    # Strict pairwise disjointness across ALL historical + Stage 2 slices!
    assert sids_dev.isdisjoint(historical_seen_sids)
    assert sids_hold.isdisjoint(historical_seen_sids)
    assert sids_depl.isdisjoint(historical_seen_sids)
    assert sids_dev.isdisjoint(sids_hold)
    assert sids_dev.isdisjoint(sids_depl)
    assert sids_hold.isdisjoint(sids_depl)

    syfi_legacy_reqs, syfi_legacy_meta = build_syfi_from_slice(
        legacy_heavy_24, prefix_name="syfi_leg", input_scale=1 / 12.0, output_scale=1.0
    )
    syfi_dev_reqs, syfi_dev_meta = build_syfi_from_slice(
        dev_heavy_24,
        prefix_name="syfi_dev",
        input_scale=1 / 12.0,
        output_scale=1.0,
        tag_offset=10_000,
    )
    syfi_hold_reqs, syfi_hold_meta = build_syfi_from_slice(
        locked_holdout_24,
        prefix_name="syfi_ho",
        input_scale=1 / 12.0,
        output_scale=1.0,
        tag_offset=20_000,
    )
    syfi_depl_reqs, syfi_depl_meta = build_syfi_from_slice(
        deploy_heavy_64,
        prefix_name="syfi_dp",
        input_scale=1 / 6.0,
        output_scale=1.0,
        max_prompt_len=8192,
        max_out_len=2560,
        arrival_span_ms=10000.0,
        think_gap_scale=0.5,
        tag_offset=30_000,
    )
    syfi_gen_reqs, syfi_gen_meta = build_syfi_from_slice(
        legacy_gen_24,
        prefix_name="syfi_gen",
        input_scale=1 / 16.0,
        output_scale=1.0,
        tag_offset=40_000,
    )
    mc_reqs, mc_meta = build_mooncake_conv_scaled()
    corr_reqs, corr_meta = build_correctness_trace()

    traces: dict[str, tuple[list[TraceReq], dict[str, Any] | None]] = {
        "syfi_heavy_legacy": (syfi_legacy_reqs, syfi_legacy_meta),
        "syfi_heavy": (syfi_dev_reqs, syfi_dev_meta),
        "syfi_heavy_holdout": (syfi_hold_reqs, syfi_hold_meta),
        "syfi_heavy_deploy": (syfi_depl_reqs, syfi_depl_meta),
        "syfi": (syfi_gen_reqs, syfi_gen_meta),
        "w1": (build_w1_or_w2(name="w1", strip_thinking=True), {"source": "synthetic stripped-thinking reasoning"}),
        "w2": (build_w1_or_w2(name="w2", strip_thinking=False), {"source": "synthetic append-only coding agent"}),
        "w4": (
            build_w1_or_w2(
                name="w4",
                strip_thinking=True,
                num_sessions=12,
                decode_min=64,
                decode_max=160,
                arrival_span_ms=10000.0,
            ),
            {"source": "synthetic low-preemption control"},
        ),
        "w5": (build_w5_mixed(), {"source": "synthetic mixed long reasoning + short bursty"}),
        "mooncake_conv_scaled": (mc_reqs, mc_meta),
        "correctness": (corr_reqs, corr_meta),
    }

    manifest: dict[str, Any] = {
        "generator_version": GENERATOR_VERSION,
        "historical_seen_session_count": len(historical_seen_sids),
        "unseen_heavy_pool_size": len(unseen_heavy),
        "traces": {},
        "session_splits": {
            "stage01_legacy_heavy_sids": sorted(sids_legacy),
            "stage01_legacy_gen_sids": sorted(sid for sid, _ in legacy_gen_24),
            "stage2_dev_heavy_sids": sorted(sids_dev),
            "stage2_locked_holdout_sids": sorted(sids_hold),
            "stage2_deploy_heavy_count": len(sids_depl),
            "holdout_overlap_with_stage01": 0,
            "holdout_overlap_with_dev": 0,
            "holdout_overlap_with_deploy": 0,
        },
    }

    print(
        f"Historical Stage0/1 seen sessions: {len(historical_seen_sids)} | "
        f"Unseen heavy pool: {len(unseen_heavy)}"
    )
    print(
        f"{'Trace':22s} {'Reqs':>5s} {'Sess':>5s} {'PromptTok':>10s} "
        f"{'OutTok':>10s} {'MaxP':>6s} {'MaxTot':>7s} {'SHA256[:10]':>11s}"
    )
    print("-" * 84)
    for name, (reqs, extra) in traces.items():
        info = save_trace(name, reqs, extra)
        manifest["traces"][name] = info
        print(
            f"{name:22s} {info['num_reqs']:5d} {info['num_sessions']:5d} "
            f"{info['total_prompt_tokens']:10,d} {info['total_output_tokens']:10,d} "
            f"{info['max_prompt_len_actual']:6d} {info['max_req_total_tokens']:7d} "
            f"{info['sha256'][:10]:>11s}"
        )

    # Remove old stale mooncake_conv.jsonl if present from v1
    old_mc = OUT_DIR / "mooncake_conv.jsonl"
    if old_mc.exists():
        old_mc.unlink()

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nVerified 0-leakage manifest saved to {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
