# `Qwen/Qwen3-32B` Bailian Thinking-Trace Benchmark Artifact (H20-96GB & H100 NVL 94GB)

Reproduction scripts, frozen synthetic-token replay traces, raw run JSONs, and scheduler diagnostics for the `Qwen/Qwen3-32B` (BF16) benchmarks reported in vLLM PR #79003 (`[KV Offload] Allow on_compute and on_preemption together`).

## Environment & Provenance

- **Code version**: All GPU runs were collected on `vllm 0.36.0rc1.dev1181+g52d2113ba` (`base 52d2113ba4`) with the 8 production files from PR #79003 commit `4e0c0865c3` applied (`scripts/pr79003_prod_only.patch`; per-file SHA-256 recorded in `scripts/prod_files_sha256.json`, combined digest `96716228b7d1eec3a08408ba63b13aec6cdc73fa12746ffbe9b87c94f1dc5269`).
- **Model**: `Qwen/Qwen3-32B` (BF16, HF revision `9216db5781bf21249d130ec9da846c4624c16137`).
- **Software**: Python 3.13.15, `torch 2.14.0+cu130`, CUDA 13.0, MP executor + async scheduling, `gpu_memory_utilization=0.90`, `block_size=64`, `blocks_per_chunk=1`, LRU eviction, `48 GiB` CPU KV cache (`3,072` chunks) for main runs.
- **Hardware**:
  - **1× NVIDIA H20 (96 GB, `97,871 MiB`)**: driver `580.65.06`, PCIe Gen5 ×16 (isolated burst `53.10 GB/s` D2H / `57.06 GB/s` H2D), natural GPU KV `1,384` blocks (`21.625 GiB`), 4,096-token uncached prefill probe `2,011.9 tok/s`.
  - **1× NVIDIA H100 NVL (94 GB, `95,830 MiB`)**: driver `610.57.04`, PCIe Gen5 ×16 (isolated burst `55.72 GB/s` D2H / `55.11 GB/s` H2D), natural GPU KV `1,272` blocks (`19.875 GiB`), 4,096-token uncached prefill probe `6,723.5 tok/s`.

## Trace Construction

Five non-overlapping 75-request windows (`w1`–`w5`, 375 requests total, 1,167,301 output tokens) were derived from the first 10,000 records of `alibaba-edu/qwen-bailian-usagetraces-anon` (`qwen_thinking_blksz_16.jsonl`), filtered to `input + output <= 16,384` tokens (`scripts/build_bailian_h20_traces.py`, `traces/MANIFEST.json`):

- Prompt token IDs are deterministically reconstructed from the anonymized 16-token block hashes; output token IDs are synthetic and forced to match original trace output lengths (`trace_decode_token_ids`).
- Planned interarrival spacing is scaled 4× on `w1`/`w2` and kept at 1× on `w3`–`w5`.
- Requests with an in-window parent wait until at least 500 ms after parent completion before submission (causal parent gating). In-window parent-child pair counts are `17 / 12 / 3 / 0 / 0` for `w1`–`w5` (29 of 32 pairs include synthetic parent output in the child prompt). Throughput includes these waits; E2E latency is measured from actual submission.

## Contents

Mode labels in raw JSONs and summarizer output: `prompt_only` (`A`), `eager_all` (`B`), and `dual_d` (`D`, reported as `combined` in PR #79003).

- `scripts/`: Trace builder, closed-loop runner, Stage 0B correctness/smoke script, Stage 0C calibration script, Stage 6 scheduler instrumentation (`h20_diag_scheduler.py`, `stage6_diag_h20.py`), summarizer (`summarize_h20_results.py`), environment/patch verifier, matrix script, and production patch metadata.
- `traces/`: Frozen `bailian_w1_t0.jsonl` through `bailian_w5_t2400.jsonl` plus `MANIFEST.json`.
- `results/h20_96gb/`:
  - `stage0a_env_and_patch.json`, `stage0b_preflight_smoke.json`, `step0_calibration.json`, and `stage0b_diag/stage0b_corr_*.diag.json`.
  - 15 main matrix JSONs (`main_w1`–`main_w5` × 3 modes) and 6 reverse-order repeats (`rev_w1`, `rev_w4` × 3 modes).
  - `stage6_diag/`: 3 instrumented `w4` run JSONs, 3 per-episode `.diag.json` files, and `stage6_diag_summary.json`.
- `results/h100_nvl_94gb/`:
  - `stage0a_env_and_patch.json`, `stage0b_preflight_smoke.json`, `step0_calibration.json`, and `stage0b_diag/stage0b_corr_*.diag.json`.
  - 6 cross-check JSONs (`main_w1`, `main_w3` × 3 modes).

## Validation & Audit Notes

- **Stage 0B correctness vs 48 GiB smoke**: `stage0b_preflight_smoke.py` runs two separate checks: (1) a 48 GiB CPU-cache pinning and reload smoke (`9,216` tokens reloaded on each GPU), and (2) a `VLLM_BATCH_INVARIANT=1` greedy parity check using `4 GiB` CPU KV and `num_gpu_blocks=68` (`6/6` exact greedy matches on both GPUs, `3` preemptions, `1,024` prompt + `384` decode tokens reloaded across 2 episodes, `0` failed loads / invalid blocks).
- **Stage 6 validator note**: The original Stage 6 validator compared the CLI GPU-block override (`0`, automatic sizing) against the expected resolved capacity (`1,384`). Validation was rerun using `provenance.actual_gpu_blocks` (`1,384`), producing `stage6_diag_summary.json` (`verified=true`). The six underlying run and diagnostic files are unchanged.
- **Suite tier verdict & dropped chunks**: Running `scripts/summarize_h20_results.py --results-dir results/h20_96gb --manifest traces/MANIFEST.json --through-stage 3 --strict-exit` classifies the H20 5-window suite as `TIER_2_RESOURCE_EFFICIENCY_WIN` (mean paired throughput `+4.48%` vs `prompt_only`, `+1.99%` vs `eager_all`; mean paired max-gap p95 `-8.52%` vs `prompt_only`, `+5.28%` vs `eager_all`). Across all runs, `eager_all` recorded 6 dropped chunks (`1/2/1/1` on H20 `w1`/`w2`/`w3`/`rev_w1` and `1` on H100 `w1`) due to source GPU block reuse before store completion; `prompt_only` and `combined` recorded `0`.

## Quick Summary Verification

```bash
python scripts/summarize_h20_results.py \
  --results-dir results/h20_96gb \
  --manifest traces/MANIFEST.json \
  --through-stage 3 \
  --strict-exit
```
