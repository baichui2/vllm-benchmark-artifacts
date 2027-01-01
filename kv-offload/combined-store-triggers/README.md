# Reproduction & Benchmark Artifact — `[KV Offload] Allow on_compute and on_preemption together`

> **Update (`Qwen/Qwen3-32B` Bailian thinking-trace suite on H20-96GB & H100 NVL 94GB)**: See [`bailian-32b/README.md`](bailian-32b/README.md) for the follow-up 48 GiB CPU KV multi-window benchmarks, reverse-order repeats, H100 NVL cross-check, and Stage 6 scheduler diagnostics. The sections below archive the earlier A100 80GB (`Qwen3-32B` 30-req and `DeepSeek-R1-Distill-Llama-8B`) runs.

## Environment & Versions

- **GPU**: 1x NVIDIA A100-SXM4-80GB (PCIe 4.0 x16, ~26 GB/s D2H)
- **Software**: Python 3.14.10, `torch 2.14.0+cu132`, `vllm 0.36.0rc1.dev1017+g2b464631e` (initial matrix) and `vllm 0.36.0rc1.dev1152+g4fe34243e` (follow-up `w4` ABBA+BAAB control and `w1` sync replay)
  - **Combined-trigger runs** (`dual_d` and patched `prompt_only`/`preempt_only`/`eager_all`): initial runs used pre-rebase implementations overlaid on the `2b464631ec` wheel prior to rebasing onto `d4061b40fc` and renaming `source_ready` to `submit_before_forward`. Each result JSON records its exact provenance (`offload_scheduler_sha16` / `offload_worker_sha16` when captured): pilot/32B runs used pre-rebase scheduler `1efa32b4d2e99d8f` (worker `5be0555d5bfb7706`); later instrumented sync and `w4` control runs used pre-rebase scheduler `1afe148cc34ea0b7` (worker `5be0555d5bfb7706`, adding the SWA decode stale-block update).
  - **Follow-up runs on `4fe34243e1`** (`followup_4fe34243e1_w4_pr1_abbabaab_nohook.json` and `followup_4fe34243e1_w1_lru_sync.json`): ran in isolated virtual environments on the `4fe34243e1` nightly wheel (unmodified baseline vs rebased PR 1 production changes, prior to the `#77818` rebase). Note: in `followup_4fe34243e1_w1_lru_sync.json`, `provenance.offload_scheduler_sha16` reports `"MISSING"` because `run_stage2_gpu.py` checks the pre-`#77539` single-file scheduler path (`offloading/scheduler.py`). To reproduce on current `main`, install vLLM from the PR branch directly.
  - **Unmodified baseline runs** (`phase2_diag_base_w1_lru_sync.json`, `phase2_base_w4_lru_async.json`, and `BASE` slots in `followup_4fe34243e1_w4_pr1_abbabaab_nohook_runs/`): unmodified `2b464631ec` or `4fe34243e1` wheel.
- **Models**: `Qwen/Qwen3-32B` (natural GPU KV capacity, no block override) and `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`

## Contents

- `scripts/verify_batch_invariant.py` (+ helper `scripts/verify_stage2_correctness.py`): `VLLM_BATCH_INVARIANT=1` greedy correctness verification comparing GPU-only reference against `on_compute` prompt-only, combined triggers, and `on_preemption`-only.
- `scripts/run_stage2_gpu.py`: Fixed-token multi-turn replay runner recording throughput, per-request latency/gaps, Prometheus D2H/H2D bytes, and prefix-cache hit statistics.
- `scripts/exp_scheduler_diag.py`: Instrumented scheduler subclass (`InstrumentedScheduler`) recording per-episode recomputed tokens (`sum(max(0, C_before - H_resume))`), cross-checked with interval overlap and total scheduled tokens (conservation error = 0 across all runs), plus readmission event diagnostics.
- `scripts/build_stage2_traces.py`: Synthetic / replay trace generator for the 8B workloads.
- `traces/`: Frozen, anonymized JSONL replay traces used in all reported runs:
  - `correctness.jsonl`: 8 requests for the `VLLM_BATCH_INVARIANT=1` audit.
  - `syfi_deploy_long_input_3turn.jsonl`: 10 sessions × 3 turns = 30 requests (161,242 prompt / 11,731 output tokens), derived from the public SyFi multi-turn coding trace structure with synthetic token IDs in `[1000, 30000]` (no raw prompt text) and anonymized `session_NNN` IDs.
  - `syfi_heavy.jsonl`: 8B long-decode replay workload derived from SyFi with synthetic token IDs in `[1000, 30000]` and anonymized `session_NNN` IDs.
  - `w1.jsonl`, `w4.jsonl`: Synthetic 8B replay workloads with token IDs in `[1000, 30000]` and synthetic session IDs (`w1_s*`, `w4_s*`).
  - *Note on `provenance.trace_sha256`*: In the two SyFi-derived result JSONs, `provenance.trace_sha256` records the pre-anonymization trace digest; excluding `session_id`, the anonymized JSONL token sequences and arrival timings are byte-identical to the traces used during the runs.
- `results/`: Sanitized raw JSON outputs for all 9 initial benchmark runs, 4 initial per-episode diagnostic traces (`diag_*_r0.json`), plus the 2 follow-up runs on `4fe34243e1` (`followup_4fe34243e1_w4_pr1_abbabaab_nohook.json` + 8 per-slot uninstrumented run JSONs, and `followup_4fe34243e1_w1_lru_sync.json` + 2 diagnostic JSONs).

## Reproduction Commands

Run from this directory with `PYTHONPATH=scripts` (outputs write to `rerun/` so archived `results/` files are not overwritten):

### 1. `VLLM_BATCH_INVARIANT=1` Correctness Audit (8B)

```bash
PYTHONPATH=scripts VLLM_BATCH_INVARIANT=1 python scripts/verify_batch_invariant.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --trace traces/correctness.jsonl \
  --num-gpu-blocks 160 \
  --max-model-len 1024 \
  --cache-policy lru \
  --out rerun/phase1_batch_invariant_lru_sync.json
```

### 2. `Qwen3-32B` Natural-Capacity Multi-Turn Replay

```bash
PYTHONPATH=scripts python scripts/run_stage2_gpu.py \
  --model Qwen/Qwen3-32B \
  --trace traces/syfi_deploy_long_input_3turn.jsonl \
  --modes prompt_only,dual_d,preempt_only \
  --num-gpu-blocks 0 \
  --gpu-memory-utilization 0.90 \
  --block-size 64 \
  --blocks-per-chunk 1 \
  --max-model-len 12288 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 4096 \
  --cpu-bytes 19327352832 \
  --cache-policy lru \
  --async-scheduling \
  --out rerun/phase3_32b_long_input_lru_async.json
```

### 3. 8B Async Replays (`w1`, `syfi_heavy`, `w4`)

```bash
# w1 (for syfi_heavy, replace --trace traces/syfi_heavy.jsonl, --modes gpu_only,prompt_only,eager_all,preempt_only,dual_d, and --out rerun/phase2_pilot_syfi_heavy_lru_async.json)
# For the same-build w4 comparison, use --trace traces/w4.jsonl --modes prompt_only,dual_d --out rerun/phase2_pilot_w4_lru_async.json
PYTHONPATH=scripts python scripts/run_stage2_gpu.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --trace traces/w1.jsonl \
  --modes prompt_only,eager_all,preempt_only,dual_d \
  --num-gpu-blocks 640 \
  --blocks-per-chunk 4 \
  --cpu-bytes 5368709120 \
  --cache-policy lru \
  --async-scheduling \
  --out rerun/phase2_pilot_w1_lru_async.json

# Low-pressure default-config control: patched build
PYTHONPATH=scripts python scripts/run_stage2_gpu.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --trace traces/w4.jsonl \
  --modes prompt_only \
  --repeats 2 \
  --num-gpu-blocks 640 \
  --blocks-per-chunk 4 \
  --cpu-bytes 5368709120 \
  --cache-policy lru \
  --async-scheduling \
  --patch-tag pr1 \
  --out rerun/phase2_pr1_w4_lru_async_ctrl.json

# Low-pressure default-config control: unmodified 2b464631ec baseline
PYTHONPATH=scripts python scripts/run_stage2_gpu.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --trace traces/w4.jsonl \
  --modes prompt_only \
  --repeats 2 \
  --num-gpu-blocks 640 \
  --blocks-per-chunk 4 \
  --cpu-bytes 5368709120 \
  --cache-policy lru \
  --async-scheduling \
  --patch-tag base_2b464631ec \
  --out rerun/phase2_base_w4_lru_async_ctrl.json
```

### 4. 8B Instrumented Sync Replay (Exact Recomputation & Readmission Diagnostics)

```bash
# Patched build
PYTHONPATH=scripts python scripts/run_stage2_gpu.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --trace traces/w1.jsonl \
  --modes prompt_only,preempt_only,dual_d \
  --num-gpu-blocks 640 \
  --blocks-per-chunk 4 \
  --cpu-bytes 5368709120 \
  --cache-policy lru \
  --patch-tag pr1 \
  --scheduler-cls exp_scheduler_diag.InstrumentedScheduler \
  --diag-out rerun/diag_pr1_w1_lru_sync.json \
  --out rerun/phase2_diag_pr1_w1_lru_sync.json

# Unmodified 2b464631ec baseline
PYTHONPATH=scripts python scripts/run_stage2_gpu.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
  --trace traces/w1.jsonl \
  --modes preempt_only \
  --num-gpu-blocks 640 \
  --blocks-per-chunk 4 \
  --cpu-bytes 5368709120 \
  --cache-policy lru \
  --patch-tag base_2b464631ec \
  --scheduler-cls exp_scheduler_diag.InstrumentedScheduler \
  --diag-out rerun/diag_base_w1_lru_sync.json \
  --out rerun/phase2_diag_base_w1_lru_sync.json
```
