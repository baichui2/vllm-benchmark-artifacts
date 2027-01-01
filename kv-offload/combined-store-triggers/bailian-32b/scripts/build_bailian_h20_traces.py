#!/usr/bin/env python3
"""Freeze 6 real Alibaba Cloud Qwen-Bailian Thinking trace windows for H20-96GB runs (Plan B).

Source dataset:
  `alibaba-edu/qwen-bailian-usagetraces-anon` (`qwen_thinking_blksz_16.jsonl`, Apache 2.0),
  the exact production reasoning trace used in vLLM RFC #76227 and PR #77365.

Generates 6 non-overlapping 75-request production windows (filtered strictly to
`input_length + output_length <= 16384`, matching `--max-model-len 16384`):
  Main 5 balanced windows:
    1. bailian_w1_t0.jsonl       (t >=    0s, 4x paced -> ~72s span; multi-turn rich)
    2. bailian_w2_t120.jsonl     (t >=  120s, 4x paced -> ~59s span; multi-turn rich)
    3. bailian_w3_t1800.jsonl    (t >= 1800s, 1x untouched -> ~71s span; shared-prefix burst)
    4. bailian_w4_t2100.jsonl    (t >= 2100s, 1x untouched -> ~51s span; high shared-prefix)
    5. bailian_w5_t2400.jsonl    (t >= 2400s, 1x untouched -> ~60s span; very high shared-prefix)
  Held-out unseen window:
    6. bailian_w6_holdout.jsonl  (t >= 2700s, 1x untouched -> ~58s span; held-out unseen window)

Methodological safeguards:
  - Deterministic keyed mapping from 16-token Bailian `hash_ids` -> 16 valid Qwen3 token IDs
    in [1000, 28999] (zero accidental collisions or shifted overlaps).
  - Anti-bias verbatim parent-output splicing: whenever `parent_chat_id` is present in the
    window, `lcp_16 == floor(I_p / 16)`, and `(I_c - I_p) >= (O_p - 4)` (unstripped hybrid-
    thinking turns), the parent's exact `prompt_token_ids + output_token_ids` are spliced
    verbatim into the child's prompt so `eager_all` receives full upper-bound prefix-cache
    credit across turns.
  - Hybrid causal metadata: retains exact `arrival_ms` AND sets `dep_req_id` to in-window
    `parent_chat_id` (cleared cleanly to `None` if parent fell outside the window or exceeded
    `max_model_len`), with `min_think_gap_ms = 500.0` so single-GPU queueing never causes
    time-travel child submission before parent completion.
  - Separately tracks `expected_reusable_prompt_prefix_tok` (reusable from prior prompts)
    and `expected_reusable_output_prefix_tok` (reusable solely from prior outputs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
DEFAULT_RAW_PATH = SUITE_DIR / "qwen_thinking_blksz_16.jsonl"
DEFAULT_OUT_DIR = SUITE_DIR / "traces"

WINDOW_SPECS: list[dict[str, Any]] = [
    {"id": "w1", "file": "bailian_w1_t0.jsonl",      "t_start": 0.0,    "n_reqs": 75, "time_scale": 4.0, "role": "main"},
    {"id": "w2", "file": "bailian_w2_t120.jsonl",    "t_start": 120.0,  "n_reqs": 75, "time_scale": 4.0, "role": "main"},
    {"id": "w3", "file": "bailian_w3_t1800.jsonl",   "t_start": 1800.0, "n_reqs": 75, "time_scale": 1.0, "role": "main"},
    {"id": "w4", "file": "bailian_w4_t2100.jsonl",   "t_start": 2100.0, "n_reqs": 75, "time_scale": 1.0, "role": "main"},
    {"id": "w5", "file": "bailian_w5_t2400.jsonl",   "t_start": 2400.0, "n_reqs": 75, "time_scale": 1.0, "role": "main"},
    {"id": "w6", "file": "bailian_w6_holdout.jsonl", "t_start": 2700.0, "n_reqs": 75, "time_scale": 1.0, "role": "holdout"},
]


def det_toks(domain_tag: str, n: int) -> list[int]:
    """Generate `n` deterministic token IDs in [1000, 28999] for an isolated domain tag."""
    out: list[int] = []
    chunk_idx = 0
    while len(out) < n:
        h = hashlib.blake2b(f"{domain_tag}:{chunk_idx}".encode("utf-8"), digest_size=32).digest()
        for i in range(0, 32, 2):
            if len(out) < n:
                out.append(int.from_bytes(h[i : i + 2], "little") % 28000 + 1000)
        chunk_idx += 1
    return out


def bailian_hash_to_toks(hid: int) -> list[int]:
    """Deterministically map a 16-token Bailian block hash_id to 16 token IDs in [1000, 28999]."""
    h = hashlib.blake2b(f"bailian_blk16:{hid}".encode("utf-8"), digest_size=32).digest()
    return [int.from_bytes(h[i : i + 2], "little") % 28000 + 1000 for i in range(0, 32, 2)]


def _chain_blocks(toks: list[int], block_size: int = 64) -> list[bytes]:
    digests: list[bytes] = []
    chain = b""
    for i in range(0, len(toks) - block_size + 1, block_size):
        blk = toks[i : i + block_size]
        buf = b"".join(t.to_bytes(2, "little") for t in blk)
        chain = hashlib.blake2b(chain + buf, digest_size=16).digest()
        digests.append(chain)
    return digests


def build_window_records(
    raw_filtered: list[dict[str, Any]],
    *,
    win_id: str,
    t_start: float,
    n_reqs: int,
    time_scale: float,
    max_model_len: int = 16384,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    win = [r for r in raw_filtered if r["timestamp"] >= t_start][:n_reqs]
    if len(win) < n_reqs:
        raise RuntimeError(f"Window {win_id}: only {len(win)} requests available from t>={t_start}")

    t0 = float(win[0]["timestamp"])
    raw_by_chat: dict[int, dict[str, Any]] = {int(r["chat_id"]): r for r in win}
    built_by_chat: dict[int, dict[str, Any]] = {}

    records: list[dict[str, Any]] = []
    seen_prompt_blocks: set[bytes] = set()
    seen_all_blocks: set[bytes] = set()

    spliced_pairs = 0
    stripped_pairs = 0
    in_win_deps = 0
    orphaned_parents = 0

    for idx, r in enumerate(win):
        cid = int(r["chat_id"])
        pid = int(r.get("parent_chat_id", -1))
        in_len = int(r["input_length"])
        out_len = int(r["output_length"])
        turn_num = int(r.get("turn", 1))

        # Base prompt reconstructed faithfully from Bailian 16-token hash_ids
        base_toks: list[int] = []
        for hid in r["hash_ids"]:
            base_toks.extend(bailian_hash_to_toks(int(hid)))
        if len(base_toks) > in_len:
            base_toks = base_toks[:in_len]
        elif len(base_toks) < in_len:
            base_toks.extend(det_toks(f"pad:{win_id}:{cid}", in_len - len(base_toks)))

        dep_req_id: str | None = None
        parent_spliced = False
        min_think_gap_ms = 0.0

        if pid != -1:
            if pid in built_by_chat:
                in_win_deps += 1
                p_raw = raw_by_chat[pid]
                p_rec = built_by_chat[pid]
                dep_req_id = p_rec["req_id"]
                min_think_gap_ms = 500.0

                # Check if this hybrid-thinking pair preserved parent output verbatim
                lcp16 = 0
                for a, b in zip(p_raw["hash_ids"], r["hash_ids"]):
                    if a != b:
                        break
                    lcp16 += 1
                p_in = int(p_raw["input_length"])
                p_out = int(p_raw["output_length"])
                if lcp16 == (p_in // 16) and (in_len - p_in) >= (p_out - 4):
                    # Splice verbatim parent prompt + parent output so eager_all gets full upper-bound credit!
                    splice_out = min(p_out, max(0, in_len - p_in))
                    prefix_spliced = list(p_rec["prompt_token_ids"]) + list(
                        p_rec["output_token_ids"][:splice_out]
                    )
                    if len(prefix_spliced) < in_len:
                        prompt_toks = prefix_spliced + base_toks[len(prefix_spliced) :]
                    else:
                        prompt_toks = prefix_spliced[:in_len]
                    parent_spliced = True
                    spliced_pairs += 1
                else:
                    stripped_pairs += 1
                    prompt_toks = base_toks
            else:
                orphaned_parents += 1
                prompt_toks = base_toks
        else:
            prompt_toks = base_toks

        if len(prompt_toks) != in_len:
            raise RuntimeError(f"{win_id} chat={cid}: prompt len {len(prompt_toks)} != {in_len}")
        if in_len + out_len > max_model_len:
            raise RuntimeError(f"{win_id} chat={cid}: total {in_len + out_len} > {max_model_len}")

        # Isolated deterministic output token IDs per request (zero accidental shift overlap)
        out_toks = det_toks(f"out:{win_id}:idx{idx}:chat{cid}", out_len)

        # Compute exact 64-token prefix reuse (prompt-only vs prompt+output)
        p_blks = _chain_blocks(prompt_toks, 64)
        exp_reuse_prompt = 0
        exp_reuse_all = 0
        for b in p_blks:
            if b in seen_prompt_blocks:
                exp_reuse_prompt += 64
            if b in seen_all_blocks:
                exp_reuse_all += 64
        exp_reuse_out_only = max(0, exp_reuse_all - exp_reuse_prompt)

        for b in p_blks:
            seen_prompt_blocks.add(b)
        for b in _chain_blocks(prompt_toks + out_toks, 64):
            seen_all_blocks.add(b)

        req_id = f"bailian_{win_id}_r{idx:03d}_c{cid}"
        arrival_ms = round((float(r["timestamp"]) - t0) * 1000.0 * time_scale, 2)
        rec = {
            "req_id": req_id,
            "session_id": f"chat_{cid}",
            "chat_id": cid,
            "parent_chat_id": pid,
            "turn_idx": max(0, turn_num - 1),
            "dep_req_id": dep_req_id,
            "arrival_ms": arrival_ms,
            "think_gap_ms": min_think_gap_ms,
            "parent_output_spliced": parent_spliced,
            "prompt_token_ids": prompt_toks,
            "output_token_ids": out_toks,
            "expected_reusable_prefix_tok": exp_reuse_prompt,
            "expected_reusable_output_prefix_tok": exp_reuse_out_only,
        }
        records.append(rec)
        built_by_chat[cid] = rec

    raw_span_s = round(float(win[-1]["timestamp"]) - t0, 3)
    paced_span_s = round(records[-1]["arrival_ms"] / 1000.0, 3)
    stats = {
        "window_id": win_id,
        "raw_t_start_s": round(t0, 3),
        "raw_t_end_s": round(float(win[-1]["timestamp"]), 3),
        "raw_span_s": raw_span_s,
        "time_scale": time_scale,
        "paced_span_s": paced_span_s,
        "unique_prompt_full_blocks": len(seen_prompt_blocks),
        "unique_prompt_kv_gib_256k": round(len(seen_prompt_blocks) * 16.0 / 1024.0, 2),
        "in_window_parent_deps": in_win_deps,
        "parent_output_spliced_pairs": spliced_pairs,
        "parent_stripped_pairs": stripped_pairs,
        "orphaned_parent_refs_cleared": orphaned_parents,
        "multi_turn_reqs": sum(1 for rec in records if rec["turn_idx"] > 0),
        "reusable_reqs": sum(1 for rec in records if rec["expected_reusable_prefix_tok"] > 0),
    }
    return records, stats


def verify_window_invariants(records: list[dict[str, Any]], block_size: int = 64) -> None:
    by_id = {r["req_id"]: r for r in records}
    for r in records:
        p = r["prompt_token_ids"]
        o = r["output_token_ids"]
        if not p or not o:
            raise ValueError(f"{r['req_id']}: empty prompt or output")
        if min(p) < 1000 or max(p) > 28999 or min(o) < 1000 or max(o) > 28999:
            raise ValueError(f"{r['req_id']}: token ID outside [1000, 28999]")
        if len(p) + len(o) > 16384:
            raise ValueError(f"{r['req_id']}: seq len {len(p) + len(o)} > 16384")
        dep = r["dep_req_id"]
        if dep is not None:
            if dep not in by_id:
                raise ValueError(f"{r['req_id']}: broken dep_req_id={dep}")
            prev = by_id[dep]
            if r["parent_output_spliced"]:
                p_in = len(prev["prompt_token_ids"])
                p_out = len(prev["output_token_ids"])
                splice_len = min(p_out, max(0, len(p) - p_in))
                if p[:p_in] != prev["prompt_token_ids"]:
                    raise ValueError(f"{r['req_id']}: spliced parent prompt mismatch")
                if splice_len > 0 and p[p_in : p_in + splice_len] != prev["output_token_ids"][:splice_len]:
                    raise ValueError(f"{r['req_id']}: spliced parent output mismatch")
            # Ensure zero accidental 16-token shifted output overlap
            if len(prev["output_token_ids"]) >= 528 and len(o) >= 512:
                if prev["output_token_ids"][16:528] == o[:512]:
                    raise ValueError(f"{r['req_id']}: accidental 16-token shifted output overlap")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-trace", default=str(DEFAULT_RAW_PATH))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--max-model-len", type=int, default=16384)
    args = ap.parse_args()

    raw_path = Path(args.raw_trace)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_all = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
    n_over_max = sum(1 for r in raw_all if int(r["input_length"]) + int(r["output_length"]) > args.max_model_len)
    n_under_p64 = sum(1 for r in raw_all if int(r["input_length"]) < 64)
    n_both_overlap = sum(
        1
        for r in raw_all
        if int(r["input_length"]) + int(r["output_length"]) > args.max_model_len
        and int(r["input_length"]) < 64
    )
    n_under_o1 = sum(1 for r in raw_all if int(r["output_length"]) < 1)
    raw_filtered = [
        r for r in raw_all
        if int(r["input_length"]) + int(r["output_length"]) <= args.max_model_len
        and int(r["input_length"]) >= 64
        and int(r["output_length"]) >= 1
    ]

    manifest: dict[str, Any] = {
        "dataset": "alibaba-edu/qwen-bailian-usagetraces-anon (qwen_thinking_blksz_16.jsonl, Apache 2.0)",
        "source_slice_reqs": len(raw_all),
        "source_slice_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "max_model_len_filter": args.max_model_len,
        "min_prompt_tokens_filter": 64,
        "min_output_tokens_filter": 1,
        "filtered_eligible_reqs": len(raw_filtered),
        "dropped_total": len(raw_all) - len(raw_filtered),
        "dropped_over_max_model_len": n_over_max,
        "dropped_under_min_prompt_64": n_under_p64,
        "dropped_overlap_max_and_min_prompt": n_both_overlap,
        "dropped_under_min_output_1": n_under_o1,
        "traces": {},
    }

    for spec in WINDOW_SPECS:
        recs, stats = build_window_records(
            raw_filtered,
            win_id=spec["id"],
            t_start=spec["t_start"],
            n_reqs=spec["n_reqs"],
            time_scale=spec["time_scale"],
            max_model_len=args.max_model_len,
        )
        verify_window_invariants(recs, block_size=64)

        fp = out_dir / spec["file"]
        with open(fp, "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()

        tot_p = sum(len(r["prompt_token_ids"]) for r in recs)
        tot_o = sum(len(r["output_token_ids"]) for r in recs)
        tot_reuse_p = sum(r["expected_reusable_prefix_tok"] for r in recs)
        tot_reuse_o = sum(r["expected_reusable_output_prefix_tok"] for r in recs)
        max_seq = max(len(r["prompt_token_ids"]) + len(r["output_token_ids"]) for r in recs)
        tot_p_full = sum((len(r["prompt_token_ids"]) // 64) * 64 for r in recs)

        info = {
            "file": spec["file"],
            "role": spec["role"],
            "sha256": sha,
            "num_reqs": len(recs),
            "total_prompt_tokens": tot_p,
            "total_output_tokens": tot_o,
            "total_expected_reusable_prompt_tokens": tot_reuse_p,
            "total_expected_reusable_output_tokens": tot_reuse_o,
            "prompt_prefix_reuse_pct": round(100.0 * tot_reuse_p / max(1, tot_p_full), 2),
            "max_seq_len": max_seq,
            **stats,
        }
        manifest["traces"][spec["file"]] = info
        print(
            f"Wrote {spec['file']:26s} | reqs={len(recs):2d} span={stats['raw_span_s']:4.1f}s(x{spec['time_scale']:.0f}->{stats['paced_span_s']:4.1f}s) "
            f"uniqP={stats['unique_prompt_kv_gib_256k']:4.1f}G hit64={info['prompt_prefix_reuse_pct']:5.1f}% "
            f"out={tot_o:7,d} deps={stats['in_window_parent_deps']:2d}(spl={stats['parent_output_spliced_pairs']:2d}) "
            f"outReuse={tot_reuse_o:5,d} sha={sha[:12]}"
        )

    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nSaved verified Bailian manifest to {out_dir / 'MANIFEST.json'}")


if __name__ == "__main__":
    main()
