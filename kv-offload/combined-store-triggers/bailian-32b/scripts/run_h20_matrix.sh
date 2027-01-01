#!/usr/bin/env bash
# Turnkey H20-96GB Real-GPU Verification Orchestrator for PR #79003 (Plan B — Bailian Thinking, v4 Tier A)
#
# Closes Astra R33 P0-1, P0-5, P1-14, P1-16, and Carbon H20 compile-cache speedup:
#   - NO default `STAGE=all` (refuses to run without an explicit STAGE!).
#   - Enforces `--strict-python` (Python >= 3.13.13 or 3.14.4+) and `--strict-shm` (/dev/shm >= 64 GiB).
#   - Verifies exact host/env/model binding across Stage 0A -> 0B -> 0C -> Stage 1 -> Stage 2 -> Stage 6 -> [optional 3a].
#   - Passes Stage 0C's calibrated `natural_gpu_blocks` as `--expected-gpu-blocks` to abort immediately on block drift.
#   - Redirects ALL 8 compile/temp caches onto data disk (`/root/autodl-tmp/cache/` when present) to prevent
#     30 GiB system-disk ENOSPC and reuse Inductor/Triton/vLLM caches across cold starts.
#
# Tier A Execution Order (~4.0-4.5h total on H20-96GB):
#   STAGE=0   -> 0a (env/patch/Py3.13/shm) -> 0b (48G pinning + 6-req decode-spill parity) -> 0c (PCIe + Mode-A natural KV)
#   STAGE=1   -> Pilot w1 (A, B, D @ 48G) + strict Stage 1 gate
#   STAGE=2   -> Remaining 4 balanced main windows w2..w5 @ 48G + strict Stage 2 gate & pre-registered Tier verdict
#   STAGE=6   -> Standalone 3-mode event-level diagnostic on w4 @ 48G (answers "Why did preemptions increase?")
#   STAGE=3a  -> Optional single reverse repeat (rev_w4: B, D, A @ 48G, ~35m) if Stage 2 passes pre-registered continue bar
#
# Opt-in legacy/extended stages (NOT run in Tier A):
#   STAGE=3   -> Two reverse repeats (rev_w1, rev_w4)
#   STAGE=4   -> 24 GiB constrained-CPU 5-window sensitivity (11 slots)
#   STAGE=5   -> GPU-held-out window w6 (previously evaluated in simulation)
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE="${STAGE:-}"

usage() {
  cat >&2 << 'EOF'
FATAL: STAGE must be specified explicitly (default `all` is disabled to enforce pre-registered gating!).
Usage:
  PYTHON=/root/autodl-tmp/venv-h20-py313/bin/python \
  MODEL=/root/autodl-tmp/models/Qwen3-32B \
  MODEL_REVISION=hf-9216db5781bf21249d130ec9da846c4624c16137 \
  STAGE=<0a|0b|0c|0|1|2|6|3a|3|4|5> \
  bash run_h20_matrix.sh

Recommended Tier A sequence:
  STAGE=0 -> STAGE=1 -> STAGE=2 -> STAGE=6 -> (if Stage 2 passes) STAGE=3a
EOF
  exit 2
}

case "$STAGE" in
  0a|0b|0c|0|1|2|3a|3|4|5|6|cross80) ;;
  *) usage ;;
esac

PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-/root/autodl-tmp/models/Qwen3-32B}"
MODEL_REVISION="${MODEL_REVISION:-}"
EXECUTOR="${EXECUTOR:-mp}"
HW_PROFILE="${HW_PROFILE:-h20_96g}"
CPU_MAIN_GIB="${CPU_MAIN_GIB:-48}"
CPU_TIGHT_GIB="${CPU_TIGHT_GIB:-24}"
STRICT_SHM="${STRICT_SHM:-1}"
STRICT_PYTHON="${STRICT_PYTHON:-1}"

if [[ -d /root/autodl-tmp ]]; then
  OUT="${OUT:-/root/autodl-tmp/results_v4_bailian}"
  CACHE_BASE="${CACHE_BASE:-/root/autodl-tmp/cache}"
  TMPDIR="${TMPDIR:-/root/autodl-tmp/tmp}"
else
  OUT="${OUT:-$DIR/results_v4_bailian}"
  CACHE_BASE="${CACHE_BASE:-$OUT/.cache}"
  TMPDIR="${TMPDIR:-$OUT/.tmp}"
fi

# Redirect all 8 compile/cache paths off 30 GiB system disk and keep warm caches across boots
export CACHE_BASE TMPDIR
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$CACHE_BASE/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$CACHE_BASE/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$CACHE_BASE/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$CACHE_BASE/cuda}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$CACHE_BASE/torch_extensions}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_BASE/xdg}"
export HF_HOME="${HF_HOME:-$CACHE_BASE/hf}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
unset PROMETHEUS_MULTIPROC_DIR || true

mkdir -p "$OUT" "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" \
         "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" \
         "$XDG_CACHE_HOME" "$HF_HOME"

STAGE0A_JSON="$OUT/stage0a_env_and_patch.json"
STAGE0B_JSON="$OUT/stage0b_preflight_smoke.json"
CAL_JSON="$OUT/step0_calibration.json"
CPU_MAIN_BYTES=$(( CPU_MAIN_GIB * 1073741824 ))
CPU_TIGHT_BYTES=$(( CPU_TIGHT_GIB * 1073741824 ))

COMMON_FLAGS=()
if [[ "$STRICT_PYTHON" == "1" ]]; then COMMON_FLAGS+=(--strict-python); fi
if [[ -n "$MODEL_REVISION" ]]; then COMMON_FLAGS+=(--model-revision "$MODEL_REVISION"); fi

verify_stage0_gate() {
  # P0-5 + Astra R36 P0-9: Require ALL THREE of 0A, 0B, and 0C to exist, pass, and share the exact host env_fingerprint!
  EXPECTED_GPU_BLOCKS="$("$PYTHON" - "$DIR" "$STAGE0A_JSON" "$STAGE0B_JSON" "$CAL_JSON" "$OUT" "$MODEL_REVISION" "$STRICT_PYTHON" "$HW_PROFILE" << 'PY'
import hashlib, json, sys
from pathlib import Path

suite_dir, s0a_p, s0b_p, s0c_p, out_dir, mrev, strict_py, hw_prof = sys.argv[1:9]
sys.path.insert(0, suite_dir)
from verify_and_apply_pr79003 import check_host_environment, compute_env_fingerprint, verify_installed_pr79003

for label, p in (("Stage 0A", s0a_p), ("Stage 0B", s0b_p), ("Stage 0C", s0c_p)):
    if not Path(p).is_file():
        sys.stderr.write(f"FATAL: {label} report missing ({p}). Run STAGE=0 first.\n")
        sys.exit(2)

d0a = json.loads(Path(s0a_p).read_text())
d0b = json.loads(Path(s0b_p).read_text())
d0c = json.loads(Path(s0c_p).read_text())

patch_rep = verify_installed_pr79003(require_patched=True)
env_rep = check_host_environment(min_shm_gib=64.0, disk_path=Path(out_dir))
if strict_py == "1" and not env_rep.get("python_recommended_ok", False):
    sys.stderr.write(f"FATAL: Python {env_rep['python_version']} fails formal benchmark gate.\n")
    sys.exit(2)
cur_efp, cur_fields = compute_env_fingerprint(env_rep, patch_rep, model_revision=mrev)

if d0a.get("stage0a_passed") is not True:
    sys.stderr.write("FATAL: Stage 0A did not pass!\n")
    sys.exit(2)
if d0b.get("overall_passed") is not True:
    sys.stderr.write("FATAL: Stage 0B did not pass (overall_passed != True)!\n")
    sys.exit(2)
if d0c.get("vllm_engine", {}).get("calibration_status") != "OK":
    sys.stderr.write(f"FATAL: Stage 0C calibration_status={d0c.get('vllm_engine', {}).get('calibration_status')}\n")
    sys.exit(2)
c_prof = d0c.get("hw_profile") or d0c.get("vllm_engine", {}).get("hw_profile") or "h20_96g"
if c_prof != hw_prof:
    sys.stderr.write(f"FATAL: Stage 0C hw_profile={c_prof!r} != requested HW_PROFILE={hw_prof!r}\n")
    sys.exit(2)

STATIC_ENV_KEYS = (
    "suite_version", "python_version", "torch_version", "cuda_version",
    "gpu_name", "vllm_version", "prod_files_digest", "model_revision",
    "numactl_prefix", "vllm_cache_root",
)
cur_hw_parts = [x.strip() for x in str(cur_fields.get("gpu_hw_identity") or "").split(",")]

for label, d in (("Stage 0A", d0a), ("Stage 0B", d0b), ("Stage 0C", d0c)):
    df = d.get("env_fingerprint_fields")
    stored_efp = d.get("env_fingerprint")
    if not isinstance(df, dict) or not isinstance(stored_efp, str) or len(stored_efp) != 64:
        sys.stderr.write(f"FATAL: {label} missing/invalid env_fingerprint or fields!\n")
        sys.exit(2)
    recomp = hashlib.sha256(json.dumps(df, sort_keys=True).encode("utf-8")).hexdigest()
    if recomp != stored_efp:
        sys.stderr.write(f"FATAL: {label} env_fingerprint tamper/mismatch ({recomp[:12]} != {stored_efp[:12]})!\n")
        sys.exit(2)
    if stored_efp != cur_efp:
        # Strict legacy-only fallback (Astra R36 P0-9): ONLY pre-static-schema 0B/0C with gpu_query and no gpu_hw_identity
        is_legacy = (label != "Stage 0A") and ("gpu_query" in df) and ("gpu_hw_identity" not in df)
        legacy_parts = [x.strip() for x in str(df.get("gpu_query") or "").split(",")]
        # legacy gpu_query = index,name,memory.total,memory.free,driver,gen,width (7 fields)
        # cur gpu_hw_identity = index,name,memory.total,driver,gen,width (6 fields)
        hw_match = (
            len(legacy_parts) >= 7
            and len(cur_hw_parts) >= 6
            and legacy_parts[0:3] == cur_hw_parts[0:3]
            and legacy_parts[4] == cur_hw_parts[3]
        )
        if not is_legacy or not hw_match or any(df.get(k) != cur_fields.get(k) for k in STATIC_ENV_KEYS):
            sys.stderr.write(
                f"FATAL: {label} env_fingerprint={stored_efp[:12]} != current host/env {cur_efp[:12]}! "
                "Use a fresh OUT directory and re-run STAGE=0 on this host/env.\n"
            )
            sys.exit(2)

blocks = d0c["vllm_engine"].get("natural_gpu_blocks")
if not isinstance(blocks, int) or blocks <= 0:
    sys.stderr.write(f"FATAL: invalid Stage 0C natural_gpu_blocks={blocks!r}\n")
    sys.exit(2)
sys.stderr.write(
    f"[STAGE 0 GATE OK] hw_profile={hw_prof} env_fp={cur_efp[:12]} natural_gpu_blocks={blocks} "
    f"natural_kv_gib={d0c['vllm_engine'].get('natural_kv_gib_est_256k')}G\n"
)
print(blocks)
PY
)"
}

run_slot() {
  local tag="$1"
  local trace="$2"
  local order="$3"
  local cbytes="$4"
  "$PYTHON" "$DIR/run_h20_closed_loop.py" \
    --model "$MODEL" \
    --trace "$DIR/traces/$trace" \
    --mode-order "$order" \
    --slot-tag "$tag" \
    --cpu-bytes "$cbytes" \
    --distributed-executor-backend "$EXECUTOR" \
    --async-scheduling \
    --stream-interval 1 \
    --num-gpu-blocks 0 \
    --expected-gpu-blocks "$EXPECTED_GPU_BLOCKS" \
    --gpu-memory-utilization 0.90 \
    --block-size 64 \
    --blocks-per-chunk 1 \
    --max-model-len 16384 \
    --max-num-seqs 128 \
    --max-num-batched-tokens 8192 \
    --skip-existing \
    --out-dir "$OUT" \
    "${COMMON_FLAGS[@]}"
}

if [[ "$STAGE" == "0a" || "$STAGE" == "0" ]]; then
  echo "=== STAGE 0A: Host Environment (/dev/shm >= 64G, Py >= 3.13.13) & Exact 8-File Verification ==="
  s0a_flags=("${COMMON_FLAGS[@]}")
  if [[ "$STRICT_SHM" == "1" ]]; then s0a_flags+=(--strict-shm); fi
  "$PYTHON" "$DIR/verify_and_apply_pr79003.py" \
    --check-env --verify-only --disk-path "$OUT" \
    "${s0a_flags[@]}" \
    --out "$STAGE0A_JSON"
fi

if [[ "$STAGE" == "0b" || "$STAGE" == "0" ]]; then
  echo "=== STAGE 0B: 48 GiB CPU Pinning, D2H/H2D & Mandatory 6-Req Decode-Spill Parity Smoke ==="
  s0b_flags=("${COMMON_FLAGS[@]}")
  if [[ "$STRICT_SHM" == "1" ]]; then s0b_flags+=(--strict-shm); fi
  "$PYTHON" "$DIR/stage0b_preflight_smoke.py" \
    --model "$MODEL" \
    --distributed-executor-backend "$EXECUTOR" \
    --async-scheduling \
    --cpu-bytes "$CPU_MAIN_BYTES" \
    "${s0b_flags[@]}" \
    --out "$STAGE0B_JSON"
fi

if [[ "$STAGE" == "0c" || "$STAGE" == "0" ]]; then
  echo "=== STAGE 0C: Isolated PCIe + Mode-A (48G CPU) Natural GPU KV & Decode/Mixed Calibration (profile=${HW_PROFILE}) ==="
  "$PYTHON" "$DIR/step0_calibrate_h20.py" \
    --model "$MODEL" \
    --distributed-executor-backend "$EXECUTOR" \
    --async-scheduling \
    --cpu-bytes "$CPU_MAIN_BYTES" \
    --gpu-memory-utilization 0.90 \
    --block-size 64 \
    --max-model-len 16384 \
    --hw-profile "$HW_PROFILE" \
    "${COMMON_FLAGS[@]}" \
    --out "$CAL_JSON"
fi

if [[ "$STAGE" == "1" ]]; then
  verify_stage0_gate
  echo "=== STAGE 1: Pilot Bailian Window w1 (A -> B -> D) @ ${CPU_MAIN_GIB}G CPU ==="
  run_slot "main_w1" "bailian_w1_t0.jsonl" "prompt_only,eager_all,dual_d" "$CPU_MAIN_BYTES"
  "$PYTHON" "$DIR/summarize_h20_results.py" --results-dir "$OUT" --through-stage 1 --strict-exit
fi

if [[ "$STAGE" == "2" ]]; then
  verify_stage0_gate
  echo "=== STAGE 2: Verifying Stage 1 Pilot before running remaining 4 balanced windows w2..w5 ==="
  "$PYTHON" "$DIR/summarize_h20_results.py" --results-dir "$OUT" --through-stage 1 --strict-exit
  run_slot "main_w2" "bailian_w2_t120.jsonl"  "eager_all,dual_d,prompt_only" "$CPU_MAIN_BYTES"
  run_slot "main_w3" "bailian_w3_t1800.jsonl" "dual_d,prompt_only,eager_all" "$CPU_MAIN_BYTES"
  run_slot "main_w4" "bailian_w4_t2100.jsonl" "prompt_only,dual_d,eager_all" "$CPU_MAIN_BYTES"
  run_slot "main_w5" "bailian_w5_t2400.jsonl" "dual_d,eager_all,prompt_only" "$CPU_MAIN_BYTES"
  "$PYTHON" "$DIR/summarize_h20_results.py" --results-dir "$OUT" --through-stage 2 --strict-exit
fi

if [[ "$STAGE" == "3a" ]]; then
  verify_stage0_gate
  echo "=== STAGE 3A (Tier A Optional): Single Reverse-Order Repeat (rev_w4: B -> D -> A) @ ${CPU_MAIN_GIB}G ==="
  "$PYTHON" "$DIR/summarize_h20_results.py" --results-dir "$OUT" --through-stage 2 --strict-exit
  run_slot "rev_w4" "bailian_w4_t2100.jsonl" "eager_all,dual_d,prompt_only" "$CPU_MAIN_BYTES"
  "$PYTHON" "$DIR/summarize_h20_results.py" --results-dir "$OUT" --through-stage 3a --strict-exit
fi

if [[ "$STAGE" == "3" ]]; then
  verify_stage0_gate
  echo "=== STAGE 3 (Extended): Two Reverse-Order Repeats (rev_w1, rev_w4) @ ${CPU_MAIN_GIB}G ==="
  "$PYTHON" "$DIR/summarize_h20_results.py" --results-dir "$OUT" --through-stage 2 --strict-exit
  run_slot "rev_w1" "bailian_w1_t0.jsonl"    "dual_d,eager_all,prompt_only" "$CPU_MAIN_BYTES"
  run_slot "rev_w4" "bailian_w4_t2100.jsonl" "eager_all,dual_d,prompt_only" "$CPU_MAIN_BYTES"
  "$PYTHON" "$DIR/summarize_h20_results.py" --results-dir "$OUT" --through-stage 3 --strict-exit
fi

if [[ "$STAGE" == "4" ]]; then
  verify_stage0_gate
  echo "=== STAGE 4 (Opt-in Sensitivity): Constrained-CPU (${CPU_TIGHT_GIB}G CPU, 11 slots) ==="
  run_slot "tight24_w1" "bailian_w1_t0.jsonl"    "prompt_only,eager_all,dual_d" "$CPU_TIGHT_BYTES"
  run_slot "tight24_w2" "bailian_w2_t120.jsonl"  "eager_all,dual_d" "$CPU_TIGHT_BYTES"
  run_slot "tight24_w3" "bailian_w3_t1800.jsonl" "dual_d,eager_all" "$CPU_TIGHT_BYTES"
  run_slot "tight24_w4" "bailian_w4_t2100.jsonl" "eager_all,dual_d" "$CPU_TIGHT_BYTES"
  run_slot "tight24_w5" "bailian_w5_t2400.jsonl" "dual_d,eager_all" "$CPU_TIGHT_BYTES"
fi

if [[ "$STAGE" == "5" ]]; then
  verify_stage0_gate
  echo "=== STAGE 5 (Opt-in): GPU-Held-Out Window w6 (previously evaluated in simulation) @ ${CPU_MAIN_GIB}G ==="
  run_slot "holdout_w6" "bailian_w6_holdout.jsonl" "prompt_only,eager_all,dual_d" "$CPU_MAIN_BYTES"
fi

if [[ "$STAGE" == "cross80" ]]; then
  verify_stage0_gate
  echo "=== STAGE CROSS80: Standard 80GB GPU Cross-Card Verification (w1 + w3 @ ${CPU_MAIN_GIB}G CPU, profile=${HW_PROFILE}) ==="
  run_slot "main_w1" "bailian_w1_t0.jsonl"    "prompt_only,eager_all,dual_d" "$CPU_MAIN_BYTES"
  run_slot "main_w3" "bailian_w3_t1800.jsonl" "dual_d,prompt_only,eager_all" "$CPU_MAIN_BYTES"
  "$PYTHON" "$DIR/summarize_h20_results.py" --results-dir "$OUT" --through-stage 1 --strict-exit
fi

if [[ "$STAGE" == "6" ]]; then
  verify_stage0_gate
  echo "=== STAGE 6: Standalone 3-Mode (A/B/D) Event-Level Preemption Diagnostic (w4 @ ${CPU_MAIN_GIB}G) ==="
  "$PYTHON" "$DIR/stage6_diag_h20.py" \
    --model "$MODEL" \
    --trace "$DIR/traces/bailian_w4_t2100.jsonl" \
    --cpu-bytes "$CPU_MAIN_BYTES" \
    --expected-gpu-blocks "$EXPECTED_GPU_BLOCKS" \
    --distributed-executor-backend "$EXECUTOR" \
    --async-scheduling \
    --slot-tag "diag_w4" \
    --out-dir "$OUT/stage6_diag" \
    "${COMMON_FLAGS[@]}"
fi
