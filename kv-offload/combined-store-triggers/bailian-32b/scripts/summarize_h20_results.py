#!/usr/bin/env python3
"""Strict, Fuzz-Hardened Summarizer & Pre-Registered Tier Evaluator (Plan B — Bailian Thinking, v4).

Closes Astra R33 P0-3, P0-6, P0-7, P1-4, P1-9, P1-16:
  - Runs FULL upfront schema + frozen MANIFEST.json + exact hyperparameter + recomputed
    experiment_fingerprint validation BEFORE computing any summary metric or printing VERIFIED.
  - Rejects all known false-pass inputs (strict bool passed, finite numeric checks, exact
    48 GiB / 24 GiB byte budgets, exact frozen trace SHA256s and token totals, exact `{0,1,2}`
    position tags per expected window order, zero unknown modes, complete reverse groups,
    strict parent pinning verification, prom_stable=True, consistent env_fingerprint & GPU blocks).
  - Never crashes on null JSON, null nested fields, missing `wall_s`, or missing `reuse_capture_pct`.
  - Reports separated capture metrics (`C_prompt`, `C_output`, `H_excess`), causal gate delays,
    stratified `w1-w3` (with in-window parent deps) vs `w4-w5` (no in-window deps), and
    evaluates the frozen quantitative Pre-Registered Tier 1 / Tier 2 / Tier 3 / Inconclusive table.
  - Supports stage-aware gating via `--through-stage {1,2,3a,3,6,all}`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

from run_h20_closed_loop import compute_experiment_fingerprint

EXPECTED_MAIN_WINDOWS = ("w1", "w2", "w3", "w4", "w5")
EXPECTED_WINDOW_TRACES: dict[str, str] = {
    "w1": "bailian_w1_t0",
    "w2": "bailian_w2_t120",
    "w3": "bailian_w3_t1800",
    "w4": "bailian_w4_t2100",
    "w5": "bailian_w5_t2400",
    "w6": "bailian_w6_holdout",
}
EXPECTED_MODES = ("prompt_only", "eager_all", "dual_d")
ALLOWED_MODES = frozenset(EXPECTED_MODES)

EXPECTED_MAIN_ORDERS: dict[str, tuple[str, str, str]] = {
    "w1": ("prompt_only", "eager_all", "dual_d"),
    "w2": ("eager_all", "dual_d", "prompt_only"),
    "w3": ("dual_d", "prompt_only", "eager_all"),
    "w4": ("prompt_only", "dual_d", "eager_all"),
    "w5": ("dual_d", "eager_all", "prompt_only"),
}
EXPECTED_REV_ORDERS: dict[str, tuple[str, str, str]] = {
    "w1": ("dual_d", "eager_all", "prompt_only"),
    "w4": ("eager_all", "dual_d", "prompt_only"),
}

MAIN_CPU_BYTES = 48 * (1 << 30)
TIGHT_CPU_BYTES = 24 * (1 << 30)

EXPECTED_FIXED_CFG: dict[str, Any] = {
    "block_size": 64,
    "blocks_per_chunk": 1,
    "max_model_len": 16384,
    "max_num_seqs": 128,
    "max_num_batched_tokens": 8192,
    "stream_interval": 1,
    "cache_policy": "lru",
    "distributed_executor_backend": "mp",
    "async_scheduling": True,
    "gpu_memory_utilization": 0.90,
}

# Frozen Pre-Registered Quantitative Outcome Tier Thresholds (P0-7)
TIER_RULES = {
    "majority_min_wins": 3,               # >= 3 / 5 main windows
    "tier1_min_gain_vs_a_pct": 2.0,       # D vs A mean tok/s >= +2.0%
    "tier1_min_gain_vs_b_pct": 2.0,       # D vs B mean tok/s >= +2.0%
    "tier2_min_gain_vs_a_pct": 2.0,       # D vs A clear throughput gain >= +2.0%
    "tier2_non_inferior_vs_b_pct": -1.0,  # D vs B mean tok/s >= -1.0%
    "tier2_min_d2h_cut_vs_b_pct": -50.0,  # D vs B mean D2H <= -50.0%
    "max_e2e95_reg_pct": 3.0,             # Mean E2E95 regression tolerance <= +3.0%
    "max_gap95_reg_pct": 5.0,             # Mean Gap95 regression tolerance <= +5.0%
    "max_ttft95_reg_pct": 5.0,            # Mean TTFT95 regression tolerance <= +5.0%
    "max_single_win_e2e95_reg_pct": 10.0, # Single-window severe E2E95 regression guard
    "max_prompt_cap_drop_pp": 1.0,        # Prompt capture drop <= 1.0 percentage point vs A
    "rev_direction_agree_tol_pp": 2.0,    # Reverse repeat must preserve sign or stay within 2pp of forward
}


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_strict_bool(v: Any) -> bool:
    return isinstance(v, bool)


def pct_delta(new: float | None, base: float | None) -> float | None:
    if not _is_finite_num(new) or not _is_finite_num(base) or float(base) == 0.0:
        return None
    return 100.0 * (float(new) - float(base)) / float(base)


def fmt_opt(val: Any, fmt: str = ".1f", suffix: str = "") -> str:
    if not _is_finite_num(val):
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def fmt_pct(val: float | None, prec: int = 2) -> str:
    if not _is_finite_num(val):
        return "N/A"
    return f"{float(val):+.{prec}f}%"


def _extract_pos(slot_tag: Any) -> tuple[str, int | None]:
    if not isinstance(slot_tag, str):
        return "", None
    m = re.match(r"^(.+)_pos(\d+)$", slot_tag)
    if m:
        return m.group(1), int(m.group(2))
    return slot_tag, None


def _extract_win_id(slot: str, prefix: str) -> str | None:
    m = re.match(rf"^{re.escape(prefix)}(w\d+)$", slot)
    return m.group(1) if m else None


def _get_wall_s(r: dict[str, Any]) -> float | None:
    v = r.get("user_wall_s")
    if _is_finite_num(v):
        return float(v)
    v2 = r.get("wall_s")
    if _is_finite_num(v2):
        return float(v2)
    return None


def _get_prompt_cap(r: dict[str, Any]) -> float | None:
    v = r.get("prompt_reuse_capture_pct")
    if _is_finite_num(v):
        return float(v)
    v2 = r.get("reuse_capture_pct")
    if _is_finite_num(v2):
        return float(v2)
    return None


def _load_trace_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    if not manifest_path.exists():
        raise RuntimeError(f"Frozen trace manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_stem: dict[str, dict[str, Any]] = {}
    for fname, entry in data.get("traces", {}).items():
        stem = Path(fname).stem
        by_stem[stem] = entry
    return by_stem


def _recompute_and_check_fingerprint(r: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    fp = r.get("experiment_fingerprint")
    fields = r.get("experiment_fingerprint_fields")
    if not isinstance(fp, str) or len(fp) != 64:
        return ["missing/invalid experiment_fingerprint (must be 64-char sha256)"]
    if not isinstance(fields, dict):
        return ["missing experiment_fingerprint_fields"]

    prov = r.get("provenance") if isinstance(r.get("provenance"), dict) else {}
    required_fp_keys = (
        "runner_sha256",
        "prod_files_digest",
        "env_fingerprint",
        "vllm_version",
        "model",
        "model_revision",
        "trace_sha256",
        "mode",
        "slot_tag",
        "cpu_bytes",
        "cache_policy",
        "distributed_executor_backend",
        "async_scheduling",
        "stream_interval",
        "num_gpu_blocks",
        "expected_gpu_blocks",
        "block_size",
        "blocks_per_chunk",
        "gpu_memory_utilization",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "diag_enabled",
    )
    missing = [k for k in required_fp_keys if k not in fields]
    if missing:
        return [f"experiment_fingerprint_fields missing keys: {missing}"]

    # Verify fingerprint fields match actual top-level and provenance values (anti-tamper!)
    cross_checks = [
        ("runner_sha256", prov.get("runner_sha256")),
        ("prod_files_digest", prov.get("pr79003_prod_files_digest")),
        ("env_fingerprint", prov.get("env_fingerprint")),
        ("vllm_version", prov.get("vllm_version")),
        ("model", r.get("model")),
        ("model_revision", r.get("model_revision")),
        ("trace_sha256", prov.get("trace_sha256")),
        ("mode", r.get("mode")),
        ("slot_tag", r.get("slot_tag")),
        ("cpu_bytes", r.get("cpu_bytes")),
        ("cache_policy", r.get("cache_policy")),
        ("distributed_executor_backend", r.get("distributed_executor_backend")),
        ("async_scheduling", r.get("async_scheduling")),
        ("stream_interval", r.get("stream_interval")),
        ("block_size", r.get("block_size")),
        ("blocks_per_chunk", r.get("blocks_per_chunk")),
        ("gpu_memory_utilization", r.get("gpu_memory_utilization")),
        ("max_model_len", r.get("max_model_len")),
        ("max_num_seqs", r.get("max_num_seqs")),
        ("max_num_batched_tokens", r.get("max_num_batched_tokens")),
        ("diag_enabled", r.get("diag_enabled")),
    ]
    for k, actual_v in cross_checks:
        if fields.get(k) != actual_v:
            errs.append(f"fingerprint field {k}={fields.get(k)!r} != record value {actual_v!r}")
    if errs:
        return errs

    try:
        recomputed, _ = compute_experiment_fingerprint(
            runner_sha256=fields["runner_sha256"],
            prod_files_digest=fields["prod_files_digest"],
            env_fingerprint=fields["env_fingerprint"],
            vllm_version=fields["vllm_version"],
            model=fields["model"],
            model_revision=fields["model_revision"],
            trace_sha256=fields["trace_sha256"],
            mode=fields["mode"],
            slot_tag=fields["slot_tag"],
            cpu_bytes=int(fields["cpu_bytes"]),
            cache_policy=fields["cache_policy"],
            distributed_executor_backend=fields["distributed_executor_backend"],
            async_scheduling=bool(fields["async_scheduling"]),
            stream_interval=int(fields["stream_interval"]),
            num_gpu_blocks=int(fields["num_gpu_blocks"]),
            expected_gpu_blocks=int(fields["expected_gpu_blocks"]),
            block_size=int(fields["block_size"]),
            blocks_per_chunk=int(fields["blocks_per_chunk"]),
            gpu_memory_utilization=float(fields["gpu_memory_utilization"]),
            max_model_len=int(fields["max_model_len"]),
            max_num_seqs=int(fields["max_num_seqs"]),
            max_num_batched_tokens=int(fields["max_num_batched_tokens"]),
            diag_enabled=bool(fields["diag_enabled"]),
            diag_script_sha256=str(fields.get("diag_script_sha256", "")),
        )
    except Exception as e:
        return [f"fingerprint recomputation error: {e}"]
    if recomputed != fp:
        errs.append(f"recomputed fingerprint {recomputed[:12]} != stored {fp[:12]}")
    return errs


def validate_record_schema(
    r: Any,
    manifest_by_stem: dict[str, dict[str, Any]],
) -> list[str]:
    """Full upfront schema, hyperparameter, manifest, and fingerprint validation (P0-3)."""
    if not isinstance(r, dict):
        return ["JSON root is not an object"]
    errs: list[str] = []

    mode = r.get("mode")
    if mode not in ALLOWED_MODES:
        errs.append(f"invalid/unknown mode={mode!r} (allowed={sorted(ALLOWED_MODES)})")

    trace = r.get("trace")
    if not isinstance(trace, str) or trace not in manifest_by_stem:
        errs.append(f"unknown trace={trace!r} (not in frozen traces/MANIFEST.json)")

    slot_tag = r.get("slot_tag")
    base_slot, pos_idx = _extract_pos(slot_tag)
    if not isinstance(slot_tag, str) or not base_slot:
        errs.append(f"invalid slot_tag={slot_tag!r}")
    if pos_idx is None:
        errs.append(f"missing _posN execution-order tag in slot_tag={slot_tag!r}")

    # Integrity checks (strict bool!)
    integ = r.get("integrity")
    if not isinstance(integ, dict):
        errs.append("missing integrity object")
    else:
        if not (_is_strict_bool(integ.get("passed")) and integ["passed"] is True):
            errs.append(f"integrity.passed is not strict boolean True (got {integ.get('passed')!r})")
        if integ.get("pinning_warnings_checked_by_parent") is not True:
            errs.append("integrity.pinning_warnings_checked_by_parent != True")
        pw = integ.get("pinning_warnings")
        if not isinstance(pw, list) or len(pw) != 0:
            errs.append(f"integrity.pinning_warnings non-empty/invalid: {pw!r}")
        if integ.get("prom_stable") is not True:
            errs.append(f"integrity.prom_stable != True ({integ.get('prom_stable')!r})")

    # Provenance checks
    prov = r.get("provenance")
    if not isinstance(prov, dict):
        errs.append("missing provenance object")
    else:
        for req_k in (
            "vllm_version",
            "pr79003_prod_files_digest",
            "runner_sha256",
            "env_fingerprint",
            "resolved_distributed_executor_backend",
            "resolved_async_scheduling",
            "resolved_stream_interval",
            "actual_gpu_blocks",
            "actual_block_size",
            "actual_cpu_kv_cache_size_bytes",
            "trace_sha256",
        ):
            if prov.get(req_k) is None:
                errs.append(f"missing provenance.{req_k}")
        if prov.get("pr79003_all_8_prod_files_verified") is not True:
            errs.append("provenance.pr79003_all_8_prod_files_verified != True")
        if not _is_finite_num(prov.get("actual_gpu_blocks")) or int(prov["actual_gpu_blocks"]) <= 0:
            errs.append(f"invalid provenance.actual_gpu_blocks={prov.get('actual_gpu_blocks')!r}")
        if prov.get("actual_block_size") != EXPECTED_FIXED_CFG["block_size"]:
            errs.append(f"provenance.actual_block_size={prov.get('actual_block_size')!r} != 64")
        if prov.get("resolved_distributed_executor_backend") != EXPECTED_FIXED_CFG["distributed_executor_backend"]:
            errs.append(f"resolved executor={prov.get('resolved_distributed_executor_backend')!r} != 'mp'")
        if prov.get("resolved_async_scheduling") is not True:
            errs.append(f"resolved async_scheduling={prov.get('resolved_async_scheduling')!r} != True")
        if prov.get("resolved_stream_interval") != EXPECTED_FIXED_CFG["stream_interval"]:
            errs.append(f"resolved stream_interval={prov.get('resolved_stream_interval')!r} != 1")

        # Exact frozen MANIFEST.json match!
        if isinstance(trace, str) and trace in manifest_by_stem:
            m_ent = manifest_by_stem[trace]
            if prov.get("trace_sha256") != m_ent["sha256"]:
                errs.append(
                    f"trace_sha256={str(prov.get('trace_sha256'))[:12]} != frozen manifest {m_ent['sha256'][:12]}"
                )
            if r.get("num_reqs") != m_ent["num_reqs"]:
                errs.append(f"num_reqs={r.get('num_reqs')!r} != manifest {m_ent['num_reqs']}")
            if r.get("total_prompt_tokens") != m_ent["total_prompt_tokens"]:
                errs.append(
                    f"total_prompt_tokens={r.get('total_prompt_tokens')!r} != manifest {m_ent['total_prompt_tokens']}"
                )
            if r.get("total_output_tokens") != m_ent["total_output_tokens"]:
                errs.append(
                    f"total_output_tokens={r.get('total_output_tokens')!r} != manifest {m_ent['total_output_tokens']}"
                )
            reqs_list = r.get("requests")
            if isinstance(reqs_list, list):
                if len(reqs_list) != m_ent["num_reqs"]:
                    errs.append(f"len(requests)={len(reqs_list)} != manifest {m_ent['num_reqs']}")
                else:
                    rids = [x.get("req_id") for x in reqs_list if isinstance(x, dict)]
                    if len(set(rids)) != m_ent["num_reqs"]:
                        errs.append("duplicate/missing req_id inside requests[]")

    # Exact fixed hyperparameter checks
    for k, exp_v in EXPECTED_FIXED_CFG.items():
        actual_v = r.get(k)
        if isinstance(exp_v, bool):
            if not (_is_strict_bool(actual_v) and actual_v is exp_v):
                errs.append(f"config {k}={actual_v!r} != expected {exp_v!r}")
        elif isinstance(exp_v, float):
            if not _is_finite_num(actual_v) or abs(float(actual_v) - exp_v) > 1e-6:
                errs.append(f"config {k}={actual_v!r} != expected {exp_v!r}")
        else:
            if actual_v != exp_v:
                errs.append(f"config {k}={actual_v!r} != expected {exp_v!r}")

    if r.get("diag_enabled") is not False:
        errs.append(f"diag_enabled={r.get('diag_enabled')!r} must be False for main/rev/tight24/holdout runs")

    # Exact CPU budget check by slot prefix
    cpu_bytes = r.get("cpu_bytes")
    cpu_gib = r.get("cpu_gib")
    if not _is_finite_num(cpu_bytes) or not _is_finite_num(cpu_gib):
        errs.append(f"invalid cpu_bytes={cpu_bytes!r} or cpu_gib={cpu_gib!r}")
    else:
        exp_bytes = TIGHT_CPU_BYTES if base_slot.startswith("tight24_") else MAIN_CPU_BYTES
        if int(cpu_bytes) != exp_bytes:
            errs.append(f"cpu_bytes={cpu_bytes} != expected {exp_bytes} for slot {base_slot}")
        if isinstance(prov, dict) and _is_finite_num(prov.get("actual_cpu_kv_cache_size_bytes")):
            if int(prov["actual_cpu_kv_cache_size_bytes"]) < int(exp_bytes * 0.95):
                errs.append(
                    f"actual_cpu_kv_cache_size_bytes={prov['actual_cpu_kv_cache_size_bytes']} < 95% of {exp_bytes}"
                )

    # Finite scalar metric checks
    wall_s = _get_wall_s(r)
    if wall_s is None or wall_s <= 0:
        errs.append(f"missing/invalid user_wall_s/wall_s={wall_s!r}")
    if not _is_finite_num(r.get("output_tok_per_s")) or float(r["output_tok_per_s"]) <= 0:
        errs.append(f"invalid output_tok_per_s={r.get('output_tok_per_s')!r}")
    if not _is_finite_num(r.get("preemptions_total")) or float(r["preemptions_total"]) < 0:
        errs.append(f"invalid preemptions_total={r.get('preemptions_total')!r}")
    if not _is_finite_num(r.get("d2h_gib")) or float(r["d2h_gib"]) < 0:
        errs.append(f"invalid d2h_gib={r.get('d2h_gib')!r}")
    if not _is_finite_num(r.get("h2d_gib")) or float(r["h2d_gib"]) < 0:
        errs.append(f"invalid h2d_gib={r.get('h2d_gib')!r}")

    cp = _get_prompt_cap(r)
    if cp is None or not (0.0 <= cp <= 100.01):
        errs.append(f"invalid prompt_reuse_capture_pct={cp!r} (must be finite in [0, 100])")

    # Nested all_reqs checks
    a = r.get("all_reqs")
    if not isinstance(a, dict):
        errs.append("missing/null all_reqs object")
    else:
        for dist_k in ("ttft_ms", "e2e_ms", "max_observed_gap_ms"):
            d = a.get(dist_k)
            if not isinstance(d, dict):
                errs.append(f"missing all_reqs.{dist_k}")
            else:
                if not _is_finite_num(d.get("p95")) or float(d["p95"]) < 0:
                    errs.append(f"invalid all_reqs.{dist_k}.p95={d.get('p95')!r}")
                if dist_k == "max_observed_gap_ms" and (
                    not _is_finite_num(d.get("p95_nearest")) or float(d["p95_nearest"]) < 0
                ):
                    errs.append(f"invalid all_reqs.max_observed_gap_ms.p95_nearest={d.get('p95_nearest')!r}")
        for pct_k in ("pct_gap_gt_5s", "pct_gap_gt_60s", "mean_tot_stall_s"):
            if not _is_finite_num(a.get(pct_k)) or float(a[pct_k]) < 0:
                errs.append(f"invalid all_reqs.{pct_k}={a.get(pct_k)!r}")

    # Recompute experiment_fingerprint
    errs.extend(_recompute_and_check_fingerprint(r))
    return errs


def _consistency_signature(r: dict[str, Any]) -> dict[str, Any]:
    prov = r["provenance"]
    return {
        "cpu_bytes": int(r["cpu_bytes"]),
        "model": r.get("model"),
        "model_revision": r.get("model_revision") or prov.get("model_revision"),
        "env_fingerprint": prov.get("env_fingerprint"),
        "vllm_version": prov.get("vllm_version"),
        "prod_files_digest": prov.get("pr79003_prod_files_digest"),
        "runner_sha256": prov.get("runner_sha256"),
        "executor": prov.get("resolved_distributed_executor_backend"),
        "async_scheduling": prov.get("resolved_async_scheduling"),
        "stream_interval": prov.get("resolved_stream_interval"),
        "block_size": prov.get("actual_block_size"),
        "blocks_per_chunk": r.get("blocks_per_chunk"),
        "max_model_len": r.get("max_model_len"),
        "max_num_seqs": r.get("max_num_seqs"),
        "max_num_batched_tokens": r.get("max_num_batched_tokens"),
        "gpu_memory_utilization": r.get("gpu_memory_utilization"),
        "actual_gpu_blocks": prov.get("actual_gpu_blocks"),
        "compilation_mode": prov.get("resolved_compilation_mode"),
        "cudagraph_mode": prov.get("resolved_cudagraph_mode"),
    }


def _stat_line(label: str, vals: list[float | None], *, lower_better: bool = False, prec: int = 2) -> str:
    clean = [v for v in vals if _is_finite_num(v)]
    if len(clean) != len(vals) or not clean:
        return f"  {label:30s}: INCOMPLETE ({[round(v, prec) if _is_finite_num(v) else None for v in vals]})"
    wins = sum(1 for v in clean if (v < 0 if lower_better else v > 0))
    return (
        f"  {label:30s}: mean={statistics.mean(clean):+.{prec}f}%  med={statistics.median(clean):+.{prec}f}%  "
        f"wins={wins}/{len(clean)}  per-win={[round(v, prec) for v in clean]}"
    )


def evaluate_preregistered_tier(
    complete_main: dict[str, dict[str, dict[str, Any]]],
    rev_verified: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Evaluate frozen P0-7 Pre-Registered Outcome Tiers (Tier 1 / Tier 2 / Tier 3 / Inconclusive)."""
    wins = list(EXPECTED_MAIN_WINDOWS)
    if not all(w in complete_main for w in wins):
        return {"tier": "INCOMPLETE", "reasons": ["Fewer than 5 complete main windows"]}

    def _s(fn) -> list[float]:
        return [float(fn(complete_main[w]["prompt_only"], complete_main[w]["eager_all"], complete_main[w]["dual_d"])) for w in wins]

    tp_a = _s(lambda a, b, d: pct_delta(d["output_tok_per_s"], a["output_tok_per_s"]))
    tp_b = _s(lambda a, b, d: pct_delta(d["output_tok_per_s"], b["output_tok_per_s"]))
    e2e_a = _s(lambda a, b, d: pct_delta(d["all_reqs"]["e2e_ms"]["p95"], a["all_reqs"]["e2e_ms"]["p95"]))
    e2e_b = _s(lambda a, b, d: pct_delta(d["all_reqs"]["e2e_ms"]["p95"], b["all_reqs"]["e2e_ms"]["p95"]))
    gap_a = _s(lambda a, b, d: pct_delta(d["all_reqs"]["max_observed_gap_ms"]["p95"], a["all_reqs"]["max_observed_gap_ms"]["p95"]))
    gap_b = _s(lambda a, b, d: pct_delta(d["all_reqs"]["max_observed_gap_ms"]["p95"], b["all_reqs"]["max_observed_gap_ms"]["p95"]))
    ttft_a = _s(lambda a, b, d: pct_delta(d["all_reqs"]["ttft_ms"]["p95"], a["all_reqs"]["ttft_ms"]["p95"]))
    d2h_b = _s(lambda a, b, d: pct_delta(d["d2h_gib"], b["d2h_gib"]))
    cap_diff_a = _s(lambda a, b, d: (_get_prompt_cap(d) or 0.0) - (_get_prompt_cap(a) or 0.0))

    mean_tp_a, wins_tp_a = statistics.mean(tp_a), sum(1 for v in tp_a if v > 0)
    mean_tp_b, wins_tp_b = statistics.mean(tp_b), sum(1 for v in tp_b if v > 0)
    mean_e2e_a, max_e2e_a = statistics.mean(e2e_a), max(e2e_a)
    mean_e2e_b, max_e2e_b = statistics.mean(e2e_b), max(e2e_b)
    mean_gap_a = statistics.mean(gap_a)
    mean_gap_b = statistics.mean(gap_b)
    mean_ttft_a = statistics.mean(ttft_a)
    mean_d2h_b = statistics.mean(d2h_b)
    min_cap_diff_a = min(cap_diff_a)

    # Check preemption coverage across main windows (if < 3/5 windows had preemptions, data is inconclusive)
    preempt_windows = sum(
        1 for w in wins if complete_main[w]["prompt_only"]["preemptions_total"] > 0 and complete_main[w]["dual_d"]["preemptions_total"] > 0
    )
    if preempt_windows < TIER_RULES["majority_min_wins"]:
        return {
            "tier": "INCONCLUSIVE",
            "reasons": [f"Insufficient preemption coverage: only {preempt_windows}/5 windows triggered preemptions"],
        }

    # Latency & prompt capture guards
    lat_ok_a = (
        mean_e2e_a <= TIER_RULES["max_e2e95_reg_pct"]
        and max_e2e_a <= TIER_RULES["max_single_win_e2e95_reg_pct"]
        and mean_gap_a <= TIER_RULES["max_gap95_reg_pct"]
        and mean_ttft_a <= TIER_RULES["max_ttft95_reg_pct"]
    )
    lat_ok_b = (
        mean_e2e_b <= TIER_RULES["max_e2e95_reg_pct"]
        and max_e2e_b <= TIER_RULES["max_single_win_e2e95_reg_pct"]
        and mean_gap_b <= TIER_RULES["max_gap95_reg_pct"]
    )
    cap_ok = min_cap_diff_a >= -TIER_RULES["max_prompt_cap_drop_pp"]

    # Reverse-repeat reproduction check (if present)
    rev_checked = len(rev_verified) > 0
    rev_reproduced = True
    rev_notes: list[str] = []
    for wid, r_modes in sorted(rev_verified.items()):
        if wid not in complete_main:
            continue
        f_va = pct_delta(complete_main[wid]["dual_d"]["output_tok_per_s"], complete_main[wid]["prompt_only"]["output_tok_per_s"])
        r_va = pct_delta(r_modes["dual_d"]["output_tok_per_s"], r_modes["prompt_only"]["output_tok_per_s"])
        assert f_va is not None and r_va is not None
        same_sign = (f_va >= 0 and r_va >= 0) or (f_va <= 0 and r_va <= 0)
        close_mag = abs(r_va - f_va) <= TIER_RULES["rev_direction_agree_tol_pp"]
        ok = same_sign or close_mag
        rev_reproduced = rev_reproduced and ok
        rev_notes.append(f"{wid}: fwd={f_va:+.2f}% rev={r_va:+.2f}% ({'OK' if ok else 'DRIFT'})")

    reasons: list[str] = []
    if (
        mean_tp_a >= TIER_RULES["tier1_min_gain_vs_a_pct"]
        and wins_tp_a >= TIER_RULES["majority_min_wins"]
        and mean_tp_b >= TIER_RULES["tier1_min_gain_vs_b_pct"]
        and wins_tp_b >= TIER_RULES["majority_min_wins"]
        and lat_ok_a
        and lat_ok_b
        and cap_ok
    ):
        tier = "TIER_1_DIRECT_THROUGHPUT_WIN" if (rev_checked and rev_reproduced) else (
            "PROVISIONAL_TIER_1_AWAITING_REVERSE_REPEAT" if not rev_checked else "INCONCLUSIVE_REVERSE_DRIFT"
        )
        reasons.append(f"D vs A={mean_tp_a:+.2f}% ({wins_tp_a}/5), D vs B={mean_tp_b:+.2f}% ({wins_tp_b}/5), D2H vs B={mean_d2h_b:+.1f}%")
    elif (
        mean_tp_a >= TIER_RULES["tier2_min_gain_vs_a_pct"]
        and wins_tp_a >= TIER_RULES["majority_min_wins"]
        and mean_tp_b >= TIER_RULES["tier2_non_inferior_vs_b_pct"]
        and mean_d2h_b <= TIER_RULES["tier2_min_d2h_cut_vs_b_pct"]
        and lat_ok_a
        and cap_ok
    ):
        tier = "TIER_2_RESOURCE_EFFICIENCY_WIN" if (rev_checked and rev_reproduced) else (
            "PROVISIONAL_TIER_2_AWAITING_REVERSE_REPEAT" if not rev_checked else "INCONCLUSIVE_REVERSE_DRIFT"
        )
        reasons.append(
            f"D vs A={mean_tp_a:+.2f}% ({wins_tp_a}/5), D vs B={mean_tp_b:+.2f}% (non-inferior), D2H vs B={mean_d2h_b:+.1f}%"
        )
    elif wins_tp_a < TIER_RULES["majority_min_wins"] or mean_tp_a <= 0.0 or not lat_ok_a:
        tier = "TIER_3_STOP_LOSS"
        reasons.append(
            f"D vs A={mean_tp_a:+.2f}% ({wins_tp_a}/5), lat_ok_a={lat_ok_a} (E2E95={mean_e2e_a:+.1f}%, Gap95={mean_gap_a:+.1f}%, TTFT95={mean_ttft_a:+.1f}%)"
        )
    else:
        tier = "INCONCLUSIVE_MIXED"
        reasons.append(
            f"D vs A={mean_tp_a:+.2f}% ({wins_tp_a}/5), D vs B={mean_tp_b:+.2f}% ({wins_tp_b}/5), "
            f"D2H vs B={mean_d2h_b:+.1f}%, lat_ok_a={lat_ok_a}, lat_ok_b={lat_ok_b}, cap_ok={cap_ok}"
        )

    return {
        "tier": tier,
        "reasons": reasons,
        "reverse_notes": rev_notes,
        "summary_stats": {
            "mean_tp_vs_a_pct": round(mean_tp_a, 2),
            "wins_tp_vs_a": wins_tp_a,
            "mean_tp_vs_b_pct": round(mean_tp_b, 2),
            "wins_tp_vs_b": wins_tp_b,
            "mean_e2e95_vs_a_pct": round(mean_e2e_a, 2),
            "mean_gap95_vs_a_pct": round(mean_gap_a, 2),
            "mean_d2h_vs_b_pct": round(mean_d2h_b, 2),
            "min_prompt_cap_diff_vs_a_pp": round(min_cap_diff_a, 2),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results_v3_bailian")
    ap.add_argument("--manifest", default=str(SUITE_DIR / "traces" / "MANIFEST.json"))
    ap.add_argument(
        "--through-stage",
        default="2",
        choices=["1", "2", "3a", "3", "6", "all"],
        help="Required stage completeness for --strict-exit (1=w1 pilot, 2=5 main wins, 3a=main+rev_w4, 3=main+rev_w1/w4, 6=main+stage6, all=full)",
    )
    ap.add_argument("--strict-exit", action="store_true", help="Exit non-zero on ANY schema, manifest, fingerprint, order, or completeness failure")
    args = ap.parse_args()

    rdir = Path(args.results_dir)
    if not rdir.exists():
        print(f"Results directory does not exist: {rdir}")
        raise SystemExit(1 if args.strict_exit else 0)

    manifest_by_stem = _load_trace_manifest(Path(args.manifest))

    files = sorted(rdir.glob("*.json"))
    groups: dict[tuple[str, str, int], dict[str, tuple[Path, dict[str, Any]]]] = defaultdict(dict)
    duplicate_errors: list[str] = []
    invalid_files: list[str] = []

    for fp in files:
        name = fp.name
        if (
            name.startswith("step0_")
            or name.startswith("stage0")
            or name.startswith(".")
            or name.endswith(".failed.json")
            or name.endswith(".corrupt.json")
            or name.endswith(".incomplete.json")
            or name.endswith(".quarantined.json")
            or name.endswith(".worker_tmp.json")
            or name.endswith(".diag.json")
            or name == "stage6_diag_summary.json"
        ):
            continue
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception as e:
            invalid_files.append(f"{name}: JSON parse error ({e})")
            continue

        errs = validate_record_schema(data, manifest_by_stem)
        if errs:
            invalid_files.append(f"{name}: {'; '.join(errs)}")
            continue

        slot, _ = _extract_pos(data["slot_tag"])
        key = (slot, data["trace"], int(round(float(data["cpu_gib"]))))
        mode = data["mode"]
        if mode in groups[key]:
            prev_fp = groups[key][mode][0]
            duplicate_errors.append(
                f"Duplicate entry for {key} mode={mode}: {prev_fp.name} and {fp.name}"
            )
            continue
        groups[key][mode] = (fp, data)

    if invalid_files:
        print("!!! INVALID / FAILED RESULT FILES EXCLUDED !!!")
        for line in invalid_files:
            print(f"  - {line}")
        print()
    if duplicate_errors:
        print("!!! DUPLICATE RESULT FILES DETECTED (REFUSING SILENT OVERWRITE) !!!")
        for line in duplicate_errors:
            print(f"  - {line}")
        print()

    if not groups:
        print(f"No valid benchmark JSON files found in {rdir}")
        raise SystemExit(1 if args.strict_exit else 0)

    print(f"Found {len(groups)} valid experiment group(s) in {rdir}\n")
    hdr = (
        f"{'Group':32s} | {'Mode':11s} | {'Out/s':6s} {'Wall':5s} {'Pse':5s} | "
        f"{'E2E95':5s} {'G95':5s} {'>5s':4s} {'>60s':4s} {'Stl':4s} | "
        f"{'Pre':3s} {'Rep':3s} {'Cp%':5s} {'Co%':5s} {'Evict':5s} | {'D2H':6s} {'H2D':6s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for (slot, trace, cpu_g), m_map in sorted(groups.items()):
        gname = f"{slot}:{trace}@{cpu_g}G"
        for m in EXPECTED_MODES:
            pair = m_map.get(m)
            if not pair:
                continue
            _, r = pair
            a = r["all_reqs"]
            gap_d = a["max_observed_gap_ms"]
            wall_s = _get_wall_s(r)
            pause_ms = r.get("engine_pause_wait_ms", r.get("tail_drain_ms"))
            print(
                f"{gname:32s} | {m:11s} | {fmt_opt(r.get('output_tok_per_s'), '6.1f')} "
                f"{fmt_opt(wall_s, '5.1f')} {fmt_opt(pause_ms, '4.0f', 'm') if _is_finite_num(pause_ms) else '  N/A'} | "
                f"{fmt_opt(a['e2e_ms']['p95']/1000.0, '5.1f')} "
                f"{fmt_opt(gap_d['p95']/1000.0, '5.1f')} "
                f"{fmt_opt(a.get('pct_gap_gt_5s'), '4.1f')} "
                f"{fmt_opt(a.get('pct_gap_gt_60s'), '4.1f')} "
                f"{fmt_opt(a.get('mean_tot_stall_s'), '4.1f')} | "
                f"{fmt_opt(r.get('preemptions_total'), '3d'):>3s} {fmt_opt(r.get('repeated_preempt_reqs'), '3d'):>3s} "
                f"{fmt_opt(_get_prompt_cap(r), '5.1f')} "
                f"{fmt_opt(r.get('output_reuse_capture_pct'), '5.1f'):>5s} "
                f"{fmt_opt(r.get('cpu_chunk_evictions'), '5d'):>5s} | "
                f"{fmt_opt(r.get('d2h_gib'), '5.1f', 'G'):>6s} {fmt_opt(r.get('h2d_gib'), '5.1f', 'G'):>6s}"
            )
        if all(k in m_map for k in EXPECTED_MODES):
            pa, pb, pd = m_map["prompt_only"][1], m_map["eager_all"][1], m_map["dual_d"][1]
            va = pct_delta(pd["output_tok_per_s"], pa["output_tok_per_s"])
            vb = pct_delta(pd["output_tok_per_s"], pb["output_tok_per_s"])
            e2e_a = pct_delta(pd["all_reqs"]["e2e_ms"]["p95"], pa["all_reqs"]["e2e_ms"]["p95"])
            e2e_b = pct_delta(pd["all_reqs"]["e2e_ms"]["p95"], pb["all_reqs"]["e2e_ms"]["p95"])
            g95_a = pct_delta(pd["all_reqs"]["max_observed_gap_ms"]["p95"], pa["all_reqs"]["max_observed_gap_ms"]["p95"])
            g95_b = pct_delta(pd["all_reqs"]["max_observed_gap_ms"]["p95"], pb["all_reqs"]["max_observed_gap_ms"]["p95"])
            d2h_b = pct_delta(pd.get("d2h_gib"), pb.get("d2h_gib"))
            print(
                f"  => [{gname}] tok/s vs A: {fmt_pct(va)} vs B: {fmt_pct(vb)} | "
                f"E2E95 vs A: {fmt_pct(e2e_a, 1)} vs B: {fmt_pct(e2e_b, 1)} | "
                f"G95 vs A: {fmt_pct(g95_a, 1)} vs B: {fmt_pct(g95_b, 1)} | D2H vs B: {fmt_pct(d2h_b, 1)}"
            )

    # =========================================================================
    # 1. STRICT MAIN WINDOW INTEGRITY & SUMMARY
    # =========================================================================
    main_groups_by_win: dict[str, list[tuple[tuple[str, str, int], dict[str, tuple[Path, dict[str, Any]]]]]] = defaultdict(list)
    for key, m_map in groups.items():
        slot, _, _ = key
        wid = _extract_win_id(slot, "main_")
        if wid is not None:
            main_groups_by_win[wid].append((key, m_map))

    required_main_wins = ("w1",) if args.through_stage == "1" else EXPECTED_MAIN_WINDOWS

    print("\n" + "=" * 84)
    print(f"1. MAIN BAILIAN THINKING SUMMARY (required windows for stage={args.through_stage}: {list(required_main_wins)})")
    print("=" * 84)

    all_errors: list[str] = []
    if invalid_files:
        all_errors.append(f"{len(invalid_files)} invalid result file(s) present")
    if duplicate_errors:
        all_errors.append(f"{len(duplicate_errors)} duplicate result file(s) present")

    complete_main: dict[str, dict[str, dict[str, Any]]] = {}
    ref_sig: dict[str, Any] | None = None

    for wid in EXPECTED_MAIN_WINDOWS:
        entries = main_groups_by_win.get(wid, [])
        if len(entries) == 0:
            continue
        if len(entries) > 1:
            all_errors.append(f"Window {wid} has multiple main groups: {[k for k, _ in entries]}")
            continue
        (slot, trace, cpu_g), m_map = entries[0]
        if set(m_map.keys()) != ALLOWED_MODES:
            all_errors.append(f"Window {wid} ({slot}) mode set {sorted(m_map.keys())} != {list(EXPECTED_MODES)}")
            continue

        expected_trace = EXPECTED_WINDOW_TRACES[wid]
        if trace != expected_trace:
            all_errors.append(f"Window {wid} ({slot}) trace '{trace}' != expected '{expected_trace}'")
            continue

        # Exact {0, 1, 2} position check (rejects duplicate _pos0 or missing _pos!)
        exp_order = EXPECTED_MAIN_ORDERS[wid]
        pos_map = {m: _extract_pos(m_map[m][1]["slot_tag"])[1] for m in EXPECTED_MODES}
        if [pos_map[m] for m in exp_order] != [0, 1, 2]:
            all_errors.append(
                f"Window {wid} position tags {pos_map} do not match exact order {exp_order} -> [0, 1, 2]"
            )
            continue

        win_drift = False
        for m in EXPECTED_MODES:
            sig = _consistency_signature(m_map[m][1])
            if ref_sig is None:
                ref_sig = sig
            else:
                diffs = {k: (ref_sig[k], sig[k]) for k in ref_sig if ref_sig[k] != sig[k]}
                if diffs:
                    all_errors.append(f"Config/env drift on window {wid} mode={m}: {diffs}")
                    win_drift = True
        if not win_drift:
            complete_main[wid] = {m: m_map[m][1] for m in EXPECTED_MODES}

    extra_main_wins = sorted(set(main_groups_by_win.keys()) - set(EXPECTED_MAIN_WINDOWS))
    if extra_main_wins:
        all_errors.append(f"Unexpected extra main windows: {extra_main_wins}")

    if len(complete_main) > 1:
        win_shas = {w: complete_main[w]["prompt_only"]["provenance"]["trace_sha256"] for w in complete_main}
        if len(set(win_shas.values())) != len(complete_main):
            all_errors.append(f"Duplicate trace SHA256 across different main windows: {win_shas}")

    # Stage 1 Pilot preemption coverage check
    if args.through_stage == "1" and "w1" in complete_main:
        for m in EXPECTED_MODES:
            if complete_main["w1"][m]["preemptions_total"] <= 0:
                all_errors.append(f"Pilot w1 mode={m} triggered 0 preemptions!")

    # Validate ANY reverse-order groups present (reject partial 1-mode or wrong-order rev groups!)
    rev_groups = [(k, m) for k, m in sorted(groups.items()) if k[0].startswith("rev_")]
    rev_verified: dict[str, dict[str, dict[str, Any]]] = {}
    for (slot, trace, cpu_g), m_map in rev_groups:
        wid = _extract_win_id(slot, "rev_")
        if wid not in EXPECTED_REV_ORDERS:
            all_errors.append(f"Unexpected reverse group {slot}")
            continue
        if set(m_map.keys()) != ALLOWED_MODES:
            all_errors.append(f"Reverse group {slot} incomplete modes: {sorted(m_map.keys())}")
            continue
        if trace != EXPECTED_WINDOW_TRACES[wid]:
            all_errors.append(f"Reverse group {slot} trace '{trace}' != expected '{EXPECTED_WINDOW_TRACES[wid]}'")
            continue
        exp_rev_ord = EXPECTED_REV_ORDERS[wid]
        pos_map = {m: _extract_pos(m_map[m][1]["slot_tag"])[1] for m in EXPECTED_MODES}
        if [pos_map[m] for m in exp_rev_ord] != [0, 1, 2]:
            all_errors.append(f"Reverse group {slot} positions {pos_map} != {exp_rev_ord} -> [0, 1, 2]")
            continue
        if ref_sig is not None:
            rev_drift = False
            for m in EXPECTED_MODES:
                sig = _consistency_signature(m_map[m][1])
                diffs = {k: (ref_sig[k], sig[k]) for k in ref_sig if ref_sig[k] != sig[k]}
                if diffs:
                    all_errors.append(f"Config/env drift on reverse {slot} mode={m}: {diffs}")
                    rev_drift = True
            if rev_drift:
                continue
        rev_verified[wid] = {m: m_map[m][1] for m in EXPECTED_MODES}

    # Stage-specific required completeness checks
    missing_main = [w for w in required_main_wins if w not in complete_main]
    if missing_main:
        all_errors.append(f"Missing required main windows for stage={args.through_stage}: {missing_main}")
    if args.through_stage == "3a" and "w4" not in rev_verified:
        all_errors.append("Stage 3a requires verified rev_w4")
    if args.through_stage in ("3", "all"):
        for rw in ("w1", "w4"):
            if rw not in rev_verified:
                all_errors.append(f"Stage {args.through_stage} requires verified rev_{rw}")
    if args.through_stage in ("6", "all"):
        s6_sum = rdir / "stage6_diag" / "stage6_diag_summary.json"
        if not s6_sum.exists():
            all_errors.append(f"Stage {args.through_stage} requires verified {s6_sum}")
        else:
            try:
                s6d = json.loads(s6_sum.read_text(encoding="utf-8"))
                if s6d.get("verified") is not True:
                    all_errors.append(f"Stage 6 summary verified!=True: {s6d.get('errors')}")
            except Exception as e:
                all_errors.append(f"Stage 6 summary parse error: {e}")

    if all_errors:
        print(f"UNVERIFIED / INCOMPLETE (through-stage={args.through_stage}) — {len(complete_main)}/5 main windows valid.")
        print("Validation errors:")
        for e in all_errors:
            print(f"  [!] {e}")
    else:
        assert ref_sig is not None
        print(
            f"COMPLETE & VERIFIED (through-stage={args.through_stage}) | "
            f"{len(complete_main)}/{len(required_main_wins)} required main windows | "
            f"cpu={ref_sig['cpu_bytes'] // (1 << 30)}G gpu_blocks={ref_sig['actual_gpu_blocks']} "
            f"exec={ref_sig['executor']} async={ref_sig['async_scheduling']} "
            f"vllm={ref_sig['vllm_version']} env={str(ref_sig['env_fingerprint'])[:12]} "
            f"prod={str(ref_sig['prod_files_digest'])[:12]}"
        )

        if all(w in complete_main for w in EXPECTED_MAIN_WINDOWS):
            ordered_wins = list(EXPECTED_MAIN_WINDOWS)

            def _series(fn, wlist=ordered_wins):
                return [fn(complete_main[w]["prompt_only"], complete_main[w]["eager_all"], complete_main[w]["dual_d"]) for w in wlist]

            print("\n[Primary Baseline: D (combined) vs A (default prompt_only)]")
            print(_stat_line("Throughput (tok/s) vs A", _series(lambda a, b, d: pct_delta(d["output_tok_per_s"], a["output_tok_per_s"]))))
            print(_stat_line("E2E p95 vs A", _series(lambda a, b, d: pct_delta(d["all_reqs"]["e2e_ms"]["p95"], a["all_reqs"]["e2e_ms"]["p95"])), lower_better=True, prec=1))
            print(_stat_line("Gap p95 (linear) vs A", _series(lambda a, b, d: pct_delta(d["all_reqs"]["max_observed_gap_ms"]["p95"], a["all_reqs"]["max_observed_gap_ms"]["p95"])), lower_better=True, prec=1))
            print(_stat_line("Gap p95 (nearest) vs A", _series(lambda a, b, d: pct_delta(d["all_reqs"]["max_observed_gap_ms"]["p95_nearest"], a["all_reqs"]["max_observed_gap_ms"]["p95_nearest"])), lower_better=True, prec=1))
            print(_stat_line("TTFT p95 vs A", _series(lambda a, b, d: pct_delta(d["all_reqs"]["ttft_ms"]["p95"], a["all_reqs"]["ttft_ms"]["p95"])), lower_better=True, prec=1))
            print(_stat_line("Mean total stall (>1s) vs A", _series(lambda a, b, d: pct_delta(d["all_reqs"]["mean_tot_stall_s"], a["all_reqs"]["mean_tot_stall_s"])), lower_better=True, prec=1))

            print("\n[Secondary Counterfactual: D (combined) vs B (eager_all)]")
            print(_stat_line("Throughput (tok/s) vs B", _series(lambda a, b, d: pct_delta(d["output_tok_per_s"], b["output_tok_per_s"]))))
            print(_stat_line("E2E p95 vs B", _series(lambda a, b, d: pct_delta(d["all_reqs"]["e2e_ms"]["p95"], b["all_reqs"]["e2e_ms"]["p95"])), lower_better=True, prec=1))
            print(_stat_line("Gap p95 (linear) vs B", _series(lambda a, b, d: pct_delta(d["all_reqs"]["max_observed_gap_ms"]["p95"], b["all_reqs"]["max_observed_gap_ms"]["p95"])), lower_better=True, prec=1))
            print(_stat_line("D2H bytes vs B", _series(lambda a, b, d: pct_delta(d["d2h_gib"], b["d2h_gib"])), lower_better=True, prec=1))
            print(_stat_line("Total PCIe (D2H+H2D) vs B", _series(lambda a, b, d: pct_delta(d.get("tot_pcie_gib"), b.get("tot_pcie_gib"))), lower_better=True, prec=1))

            # Stratified w1-w3 (with in-window parent deps) vs w4-w5 (no in-window deps) (P1-4)
            print("\n[Stratified Breakdown: w1-w3 (with in-window parent deps) vs w4-w5 (no in-window deps)]")
            print(_stat_line("w1-w3 tok/s D vs A", _series(lambda a, b, d: pct_delta(d["output_tok_per_s"], a["output_tok_per_s"]), ["w1", "w2", "w3"])))
            print(_stat_line("w1-w3 tok/s D vs B", _series(lambda a, b, d: pct_delta(d["output_tok_per_s"], b["output_tok_per_s"]), ["w1", "w2", "w3"])))
            print(_stat_line("w4-w5 tok/s D vs A", _series(lambda a, b, d: pct_delta(d["output_tok_per_s"], a["output_tok_per_s"]), ["w4", "w5"])))
            print(_stat_line("w4-w5 tok/s D vs B", _series(lambda a, b, d: pct_delta(d["output_tok_per_s"], b["output_tok_per_s"]), ["w4", "w5"])))

            print("\n[5-Window Arithmetic Means by Mode]")
            for m in EXPECTED_MODES:
                rows = [complete_main[w][m] for w in ordered_wins]
                ev_vals = [r["cpu_chunk_evictions"] for r in rows if _is_finite_num(r.get("cpu_chunk_evictions"))]
                ev_str = f"{statistics.mean(ev_vals):.1f}" if len(ev_vals) == len(rows) else "N/A"
                co_vals = [r["output_reuse_capture_pct"] for r in rows if _is_finite_num(r.get("output_reuse_capture_pct"))]
                co_str = f"{statistics.mean(co_vals):.1f}%" if co_vals else "N/A"
                ex_sum = sum(int(r.get("excess_cached_tokens", 0) or 0) for r in rows)
                print(
                    f"  {m:11s}: out={statistics.mean(r['output_tok_per_s'] for r in rows):6.2f} tok/s | "
                    f"wall={statistics.mean(_get_wall_s(r) or 0.0 for r in rows):5.1f}s | "
                    f"E2E95={statistics.mean(r['all_reqs']['e2e_ms']['p95'] for r in rows)/1000:5.1f}s | "
                    f"G95={statistics.mean(r['all_reqs']['max_observed_gap_ms']['p95'] for r in rows)/1000:5.1f}s | "
                    f">5s={statistics.mean(r['all_reqs']['pct_gap_gt_5s'] for r in rows):4.1f}% | "
                    f"Pre={statistics.mean(r['preemptions_total'] for r in rows):5.1f} | "
                    f"Cp={statistics.mean(_get_prompt_cap(r) or 0.0 for r in rows):5.1f}% Co={co_str:>5s} Hex={ex_sum} | "
                    f"Evict={ev_str:>6s} | "
                    f"D2H={statistics.mean(r['d2h_gib'] for r in rows):5.1f}G | "
                    f"H2D={statistics.mean(r['h2d_gib'] for r in rows):5.1f}G"
                )

            tier_eval = evaluate_preregistered_tier(complete_main, rev_verified)
            print("\n[Pre-Registered Outcome Tier Evaluation (Frozen P0-7 Table)]")
            print(f"  Verdict : {tier_eval['tier']}")
            for rsn in tier_eval.get("reasons", []):
                print(f"  Detail  : {rsn}")
            for rn in tier_eval.get("reverse_notes", []):
                print(f"  Repeat  : {rn}")

    if rev_verified:
        print("\n" + "=" * 84)
        print("2. REVERSE-ORDER REPEATABILITY (paired vs forward; NOT pooled as independent windows)")
        print("=" * 84)
        for wid, m_map in sorted(rev_verified.items()):
            pa, pb, pd = m_map["prompt_only"], m_map["eager_all"], m_map["dual_d"]
            r_va = pct_delta(pd["output_tok_per_s"], pa["output_tok_per_s"])
            r_vb = pct_delta(pd["output_tok_per_s"], pb["output_tok_per_s"])
            fwd = complete_main.get(wid)
            if fwd:
                f_va = pct_delta(fwd["dual_d"]["output_tok_per_s"], fwd["prompt_only"]["output_tok_per_s"])
                f_vb = pct_delta(fwd["dual_d"]["output_tok_per_s"], fwd["eager_all"]["output_tok_per_s"])
                print(
                    f"  {wid}: REV vs A={fmt_pct(r_va)} (FWD={fmt_pct(f_va)}) | "
                    f"REV vs B={fmt_pct(r_vb)} (FWD={fmt_pct(f_vb)})"
                )
            else:
                print(f"  {wid}: REV vs A={fmt_pct(r_va)} | REV vs B={fmt_pct(r_vb)} (forward run not present)")

    if args.strict_exit and all_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
