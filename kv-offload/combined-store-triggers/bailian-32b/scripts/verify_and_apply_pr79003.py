#!/usr/bin/env python3
"""Verify (and optionally apply) PR #79003 production-only files onto an installed vLLM package,
and provide shared host/cgroup/env-fingerprint/process-group utilities for the H20 Plan B v4 suite.

Closes Astra R33 P0-1, P1-14, P1-16, P1-17:
  - Asserts prod_files_sha256.json contains the EXACT 8 expected production file paths.
  - Verifies pr79003_prod_only.patch exact SHA256 before patching.
  - Hard-checks exact installed vLLM wheel version (0.36.0rc1.dev1181+g52d2113ba) unless overridden.
  - Supports --strict-python hard gate enforcing Python 3.13.13+ or 3.14.4+ for formal benchmarks
    (matching vLLM AGENTS.md / agent-workflow.md performance requirements).
  - Reads cgroup v2 memory/cpu/cpuset limits + ulimit -l alongside /proc/meminfo, and checks
    disk headroom on the actual data/output disk (--disk-path).
  - Computes a deterministic env_fingerprint binding Python, torch, CUDA, GPU/driver, anonymized
    machine ID (no raw GPU UUID), vLLM version, 8-file prod digest, and model revision.
  - Provides unified process-group child execution with live streaming logs, SIGTERM/SIGHUP
    forwarding, TERM->KILL escalation, bounded drain, and post-exit GPU clear verification.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SUITE_VERSION = "h20_bailian_v4"
SUITE_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = SUITE_DIR / "prod_files_sha256.json"
PROD_PATCH_PATH = SUITE_DIR / "pr79003_prod_only.patch"

EXPECTED_VLLM_VERSION = "0.36.0rc1.dev1181+g52d2113ba"
EXPECTED_PROD_PATCH_SHA256 = "96dc39e836e5ccf45e6c1cae96aa3a93fb65e1df4e046549a5d0f684b552fa2b"
EXPECTED_PROD_FILES: frozenset[str] = frozenset(
    {
        "vllm/distributed/kv_transfer/kv_connector/v1/offloading/common.py",
        "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler/scheduler.py",
        "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler/state.py",
        "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler/store_triggers/base.py",
        "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler/store_triggers/on_preemption.py",
        "vllm/distributed/kv_transfer/kv_connector/v1/offloading/worker.py",
        "vllm/v1/kv_offload/base.py",
        "vllm/v1/kv_offload/config.py",
    }
)

PINNING_WARN_PATTERNS: tuple[str, ...] = (
    "cudaHostRegister failed",
    "stays pageable",
    "unpinned DMA",
    "Could not load the CUDA runtime for host registration",
)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(json.dumps(payload, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def scan_pinning_warnings(log_text: str) -> list[str]:
    hits: list[str] = []
    for line in log_text.splitlines():
        for pat in PINNING_WARN_PATTERNS:
            if pat in line:
                hits.append(line.strip())
                break
    return hits


def _cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception as e:
        return f"ERR: {e}"


def wait_gpu_clear(timeout_s: float = 20.0, *, strict: bool = False) -> tuple[bool, str]:
    """Wait until no GPU compute apps remain; optionally raise if GPU stays occupied."""
    t0 = time.perf_counter()
    last_apps = ""
    while True:
        apps = _cmd_out(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader",
            ]
        )
        if not apps or apps.startswith("ERR:"):
            return True, ""
        last_apps = apps
        if time.perf_counter() - t0 >= timeout_s:
            if strict:
                raise RuntimeError(
                    f"GPU still occupied after {timeout_s:.1f}s wait: {last_apps}"
                )
            return False, last_apps
        time.sleep(0.5)


def run_managed_child(
    cmd: list[str],
    log_path: Path,
    env: dict[str, str],
    *,
    timeout_s: int,
    apply_numa_prefix: bool = True,
    strict_gpu_clear: bool = False,
) -> tuple[int, str]:
    """Run a child in its own process group with live streaming log file and clean signal handling."""
    full_cmd = list(cmd)
    if apply_numa_prefix:
        numa_prefix = env.get("NUMACTL_PREFIX", os.environ.get("NUMACTL_PREFIX", "")).strip().split()
        if numa_prefix:
            full_cmd = numa_prefix + full_cmd

    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc_holder: dict[str, subprocess.Popen[Any] | None] = {"proc": None}
    forwarded_sig: dict[str, int | None] = {"sig": None}

    def _kill_pg(p: subprocess.Popen[Any]) -> None:
        if p.poll() is not None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            if p.poll() is not None:
                return
            time.sleep(0.2)
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=10.0)
        except Exception:
            pass

    prev_handlers: dict[int, Any] = {}

    def _on_signal(signum: int, _frame: Any) -> None:
        forwarded_sig["sig"] = signum
        p = proc_holder["proc"]
        if p is not None:
            _kill_pg(p)
        raise KeyboardInterrupt(f"Received signal {signum}; terminated child pgid")

    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        try:
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _on_signal)
        except (ValueError, OSError):
            pass

    timed_out = False
    rc = -1
    try:
        with open(log_path, "w", encoding="utf-8", buffering=1) as log_f:
            proc = subprocess.Popen(
                full_cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            proc_holder["proc"] = proc
            try:
                rc = proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_pg(proc)
                rc = proc.returncode if proc.returncode is not None else -9
            finally:
                if proc.poll() is None:
                    _kill_pg(proc)
                    rc = proc.returncode if proc.returncode is not None else -9
                log_f.flush()
    finally:
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass

    clear_ok, residual = wait_gpu_clear(20.0, strict=False)
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""

    if forwarded_sig["sig"] is not None:
        raise RuntimeError(
            f"Aborted on signal {forwarded_sig['sig']}; child log saved to {log_path}"
        )
    if timed_out:
        raise RuntimeError(
            f"Child timed out after {timeout_s}s (gpu_clear={clear_ok}, residual={residual!r}); log={log_path}"
        )
    if strict_gpu_clear and not clear_ok:
        raise RuntimeError(
            f"GPU compute apps still resident after child exit (rc={rc}): {residual}; log={log_path}"
        )
    return rc, log_text


def get_vllm_root_dir() -> Path:
    """Return the parent directory containing the installed `vllm/` package."""
    import vllm

    pkg_dir = Path(os.path.realpath(vllm.__file__)).parent
    return pkg_dir.parent


def load_prod_manifest(manifest_path: Path = MANIFEST_PATH) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise RuntimeError(f"Invalid manifest {manifest_path}: missing 'files' dict")
    actual_keys = frozenset(files.keys())
    if actual_keys != EXPECTED_PROD_FILES:
        missing = sorted(EXPECTED_PROD_FILES - actual_keys)
        extra = sorted(actual_keys - EXPECTED_PROD_FILES)
        raise RuntimeError(
            f"Manifest {manifest_path} does not match exact 8 expected PR #79003 prod files! "
            f"missing={missing} extra={extra}"
        )
    if manifest.get("prod_patch_sha256") != EXPECTED_PROD_PATCH_SHA256:
        raise RuntimeError(
            f"Manifest prod_patch_sha256={manifest.get('prod_patch_sha256')} "
            f"!= expected {EXPECTED_PROD_PATCH_SHA256}"
        )
    return manifest


def verify_installed_pr79003(
    *,
    manifest_path: Path = MANIFEST_PATH,
    require_patched: bool = True,
    allow_other_vllm_version: bool = False,
) -> dict[str, Any]:
    """Check exact 8 PR #79003 production files + installed wheel version + patch file SHA256."""
    manifest = load_prod_manifest(manifest_path)
    root = get_vllm_root_dir()
    vllm_ver = importlib.metadata.version("vllm")
    vllm_ver_ok = vllm_ver == EXPECTED_VLLM_VERSION

    patch_sha = file_sha256(PROD_PATCH_PATH) if PROD_PATCH_PATH.exists() else "MISSING"
    patch_sha_ok = patch_sha == EXPECTED_PROD_PATCH_SHA256

    files_report: dict[str, dict[str, Any]] = {}
    all_patched = True
    all_base = True
    mismatches: list[str] = []

    for rel in sorted(EXPECTED_PROD_FILES):
        spec = manifest["files"][rel]
        fp = root / rel
        if not fp.exists():
            actual = "MISSING"
            state = "missing"
        else:
            actual = file_sha256(fp)
            if actual == spec["patched_sha256"]:
                state = "patched"
            elif actual == spec["base_sha256"]:
                state = "base"
            else:
                state = "unknown"

        if state != "patched":
            all_patched = False
            mismatches.append(
                f"{rel}: state={state} actual={actual[:16]} expected={spec['patched_sha256'][:16]}"
            )
        if state != "base":
            all_base = False

        files_report[rel] = {
            "state": state,
            "actual_sha256": actual,
            "expected_patched_sha256": spec["patched_sha256"],
            "expected_base_sha256": spec["base_sha256"],
        }

    if not vllm_ver_ok and not allow_other_vllm_version:
        mismatches.append(
            f"vllm wheel version={vllm_ver} != expected {EXPECTED_VLLM_VERSION}"
        )
    if not patch_sha_ok:
        mismatches.append(
            f"pr79003_prod_only.patch sha256={patch_sha[:16]} != expected {EXPECTED_PROD_PATCH_SHA256[:16]}"
        )

    agg_h = hashlib.sha256()
    for rel in sorted(files_report):
        agg_h.update(f"{rel}:{files_report[rel]['actual_sha256']}\n".encode("utf-8"))
    actual_manifest_sha256 = agg_h.hexdigest()

    result = {
        "pr": manifest["pr"],
        "expected_base_commit": manifest["base_commit"],
        "expected_head_commit": manifest["head_commit"],
        "vllm_version": vllm_ver,
        "expected_vllm_version": EXPECTED_VLLM_VERSION,
        "vllm_version_ok": vllm_ver_ok,
        "prod_patch_sha256": patch_sha,
        "prod_patch_sha_ok": patch_sha_ok,
        "vllm_root": str(root),
        "all_patched": all_patched and (vllm_ver_ok or allow_other_vllm_version) and patch_sha_ok,
        "all_8_files_patched": all_patched,
        "all_base": all_base,
        "actual_prod_files_digest": actual_manifest_sha256,
        "files": files_report,
        "mismatches": mismatches,
    }
    if require_patched and not result["all_patched"]:
        msg = "PR #79003 8-file production SHA256 / wheel verification FAILED:\n  " + "\n  ".join(mismatches)
        raise RuntimeError(msg)
    return result


def _read_text_opt(path: str) -> str | None:
    p = Path(path)
    try:
        if p.exists():
            return p.read_text(encoding="utf-8", errors="replace").strip()
    except Exception:
        pass
    return None


def _read_cgroup_v2() -> dict[str, Any]:
    mem_max_raw = _read_text_opt("/sys/fs/cgroup/memory.max")
    mem_cur_raw = _read_text_opt("/sys/fs/cgroup/memory.current")
    mem_peak_raw = _read_text_opt("/sys/fs/cgroup/memory.peak")
    mem_events_raw = _read_text_opt("/sys/fs/cgroup/memory.events")
    cpu_max_raw = _read_text_opt("/sys/fs/cgroup/cpu.max")
    cpuset_raw = _read_text_opt("/sys/fs/cgroup/cpuset.cpus.effective")

    def _bytes_to_gib(raw: str | None) -> float | None:
        if raw is None or raw == "max":
            return None
        try:
            return round(int(raw) / (1 << 30), 2)
        except ValueError:
            return None

    events: dict[str, int] = {}
    if mem_events_raw:
        for line in mem_events_raw.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].isdigit():
                events[parts[0]] = int(parts[1])

    try:
        soft_mlock, hard_mlock = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    except Exception:
        soft_mlock, hard_mlock = (-2, -2)

    return {
        "memory_max_raw": mem_max_raw,
        "memory_max_gib": _bytes_to_gib(mem_max_raw),
        "memory_current_gib": _bytes_to_gib(mem_cur_raw),
        "memory_peak_gib": _bytes_to_gib(mem_peak_raw),
        "memory_events": events,
        "cpu_max": cpu_max_raw,
        "cpuset_cpus_effective": cpuset_raw,
        "rlimit_memlock_soft": soft_mlock,
        "rlimit_memlock_hard": hard_mlock,
    }


def _anonymized_machine_id(gpu_hw_identity: str) -> str:
    """Stable anonymized host identity hash (static GPU hw fields only; never leaks raw IDs/UUIDs)."""
    mid = _read_text_opt("/etc/machine-id") or platform.node()
    raw = f"{mid}|{platform.node()}|{gpu_hw_identity}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def check_host_environment(
    *,
    min_shm_gib: float = 64.0,
    min_ram_gib: float = 128.0,
    min_disk_gib: float = 100.0,
    disk_path: Path | None = None,
) -> dict[str, Any]:
    """Check /dev/shm, cgroup v2 & host RAM, disk on target path, Python >= 3.13.13, CUDA & GPU."""
    py_ver = sys.version_info[:3]
    py_ok = (py_ver >= (3, 14, 4)) or ((3, 13, 13) <= py_ver < (3, 14, 0))

    shm_info: dict[str, Any] = {}
    if Path("/dev/shm").exists():
        du = shutil.disk_usage("/dev/shm")
        shm_info = {
            "total_gib": round(du.total / (1 << 30), 2),
            "free_gib": round(du.free / (1 << 30), 2),
            "meets_min_gib": (du.free / (1 << 30)) >= min_shm_gib,
        }
    else:
        shm_info = {"total_gib": 0.0, "free_gib": 0.0, "meets_min_gib": False}

    ram_total_gib = 0.0
    ram_avail_gib = 0.0
    if Path("/proc/meminfo").exists():
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                ram_total_gib = round(int(line.split()[1]) / (1 << 20), 2)
            elif line.startswith("MemAvailable:"):
                ram_avail_gib = round(int(line.split()[1]) / (1 << 20), 2)

    cgroup = _read_cgroup_v2()
    effective_ram_gib = (
        min(ram_total_gib, cgroup["memory_max_gib"])
        if cgroup["memory_max_gib"] is not None and ram_total_gib > 0
        else (cgroup["memory_max_gib"] if cgroup["memory_max_gib"] is not None else ram_total_gib)
    )

    check_dp = disk_path if (disk_path is not None and disk_path.exists()) else SUITE_DIR
    disk_du = shutil.disk_usage(str(check_dp))
    disk_free_gib = round(disk_du.free / (1 << 30), 2)

    # Static GPU hardware identity (excludes dynamic memory.free and dynamic PCIe idle gen!)
    gpu_hw_identity = _cmd_out(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max",
            "--format=csv,noheader",
        ]
    )
    # Live GPU status snapshot (display/logging only; never hashed into static env_fingerprint)
    gpu_query = _cmd_out(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,driver_version,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader",
        ]
    )
    competing_procs = _cmd_out(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ]
    )
    numa_node = _cmd_out(
        [
            "bash",
            "-lc",
            "bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -n1 | tr 'A-Z' 'a-z' | sed 's/^00000000:/0000:/'); "
            "cat /sys/bus/pci/devices/$bus/numa_node 2>/dev/null || echo unknown",
        ]
    )

    torch_ver = "N/A"
    cuda_ver = "N/A"
    gpu_name = "N/A"
    try:
        import torch

        torch_ver = torch.__version__
        cuda_ver = str(torch.version.cuda)
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    warnings: list[str] = []
    if not py_ok:
        warnings.append(
            f"Python {platform.python_version()} is outside formal vLLM benchmark requirement (3.13.13+ or 3.14.4+)"
        )
    if not shm_info.get("meets_min_gib", False):
        warnings.append(
            f"/dev/shm free={shm_info.get('free_gib')} GiB < required {min_shm_gib} GiB "
            "(48 GiB shared CPU KV offload region may fail to allocate or degrade!)"
        )
    if effective_ram_gib < min_ram_gib:
        warnings.append(
            f"Effective RAM={effective_ram_gib} GiB (host={ram_total_gib}, cgroup={cgroup['memory_max_gib']}) < recommended {min_ram_gib} GiB"
        )
    if disk_free_gib < min_disk_gib:
        warnings.append(f"Disk free at {check_dp} = {disk_free_gib} GiB < recommended {min_disk_gib} GiB")
    if competing_procs and not competing_procs.startswith("ERR:"):
        warnings.append(f"Competing GPU compute processes detected: {competing_procs}")

    return {
        "suite_version": SUITE_VERSION,
        "python_version": platform.python_version(),
        "python_recommended_ok": py_ok,
        "torch_version": torch_ver,
        "cuda_version": cuda_ver,
        "gpu_name": gpu_name,
        "gpu_hw_identity": gpu_hw_identity,
        "machine_id_anon": _anonymized_machine_id(gpu_hw_identity),
        "shm": shm_info,
        "ram_total_gib": ram_total_gib,
        "ram_avail_gib": ram_avail_gib,
        "effective_ram_gib": effective_ram_gib,
        "cgroup_v2": cgroup,
        "disk_checked_path": str(check_dp),
        "disk_free_gib": disk_free_gib,
        "gpu_query": gpu_query,
        "gpu_numa_node": numa_node,
        "competing_gpu_procs": competing_procs,
        "warnings": warnings,
    }


def compute_env_fingerprint(
    env_rep: dict[str, Any],
    patch_rep: dict[str, Any],
    *,
    model_revision: str = "",
) -> tuple[str, dict[str, Any]]:
    """Deterministic digest binding STATIC host/software/model identity across Stage 0 -> main -> Stage 6."""
    fields = {
        "suite_version": SUITE_VERSION,
        "python_version": env_rep.get("python_version"),
        "torch_version": env_rep.get("torch_version"),
        "cuda_version": env_rep.get("cuda_version"),
        "gpu_name": env_rep.get("gpu_name"),
        "gpu_hw_identity": env_rep.get("gpu_hw_identity"),
        "machine_id_anon": env_rep.get("machine_id_anon"),
        "vllm_version": patch_rep.get("vllm_version"),
        "prod_files_digest": patch_rep.get("actual_prod_files_digest"),
        "model_revision": model_revision,
        "numactl_prefix": os.environ.get("NUMACTL_PREFIX", "").strip(),
        "vllm_cache_root": os.environ.get("VLLM_CACHE_ROOT", "").strip(),
    }
    raw = json.dumps(fields, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest(), fields


def apply_prod_patch(*, force: bool = False) -> dict[str, Any]:
    """Apply pr79003_prod_only.patch onto installed vLLM package and verify all 8 SHA256s."""
    pre = verify_installed_pr79003(require_patched=False, allow_other_vllm_version=force)
    if not pre["prod_patch_sha_ok"]:
        raise RuntimeError(
            f"Refusing to apply: pr79003_prod_only.patch SHA256 mismatch: {pre['prod_patch_sha256']}"
        )
    if not pre["vllm_version_ok"] and not force:
        raise RuntimeError(
            f"Refusing to apply onto unexpected vLLM version {pre['vllm_version']} "
            f"(expected {EXPECTED_VLLM_VERSION}). Pass --force-patch only for non-formal debugging."
        )
    if pre["all_patched"]:
        print("[OK] Installed vLLM already matches exact wheel version & all 8 PR #79003 prod file SHA256s.")
        return pre

    root = Path(pre["vllm_root"])
    non_base = [
        f"{rel} ({info['state']})"
        for rel, info in pre["files"].items()
        if info["state"] != "base"
    ]
    if non_base and not force:
        raise RuntimeError(
            "Refusing to patch because installed vLLM files do not match exact base commit "
            f"{pre['expected_base_commit'][:10]}:\n  " + "\n  ".join(non_base) + "\n"
            "Install matching commit wheel (https://wheels.vllm.ai/"
            f"{pre['expected_base_commit']}) or pass --force-patch."
        )

    if shutil.which("patch"):
        cmd = ["patch", "-p1", "--forward", "--batch", "-d", str(root), "-i", str(PROD_PATCH_PATH)]
    elif shutil.which("git"):
        cmd = ["git", "apply", "--directory", str(root), "--unsafe-paths", str(PROD_PATCH_PATH)]
    else:
        raise RuntimeError("Neither `patch` nor `git` binary found in PATH; install `patch` or `git`.")

    print(f"Applying production-only patch to {root}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Patch command failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    post = verify_installed_pr79003(require_patched=(not force), allow_other_vllm_version=force)
    if post["all_patched"]:
        print("[OK] Applied PR #79003 production patch and verified exact wheel + all 8 file SHA256s!")
    else:
        print(
            "[WARN] --force-patch applied onto non-matching base; post-patch digest="
            f"{post['actual_prod_files_digest'][:16]} (mismatches: {len(post['mismatches'])})",
            flush=True,
        )
    return post


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true", help="Verify exact wheel + all 8 prod file SHA256s")
    ap.add_argument("--apply", action="store_true", help="Apply prod-only patch and verify exact wheel + all 8 SHA256s")
    ap.add_argument("--force-patch", action="store_true", help="DEBUG ONLY: allow patching non-matching base")
    ap.add_argument("--check-env", action="store_true", help="Check /dev/shm, cgroup RAM, Python, GPU readiness")
    ap.add_argument("--strict-shm", action="store_true", help="Exit non-zero if /dev/shm < --min-shm-gib")
    ap.add_argument("--strict-python", action="store_true", help="Exit non-zero unless Python >= 3.13.13 or 3.14.4+")
    ap.add_argument("--min-shm-gib", type=float, default=64.0)
    ap.add_argument("--disk-path", default="", help="Directory on target data disk to check free space")
    ap.add_argument("--model-revision", default="", help="Model revision label to include in env_fingerprint")
    ap.add_argument("--out", default="", help="Optional JSON report path")
    args = ap.parse_args()

    disk_p = Path(args.disk_path) if args.disk_path else (Path(args.out).parent if args.out else SUITE_DIR)
    if not disk_p.exists():
        disk_p.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"suite_version": SUITE_VERSION}
    env_rep: dict[str, Any] | None = None
    patch_rep: dict[str, Any] | None = None

    if args.check_env or (not args.verify_only and not args.apply):
        env_rep = check_host_environment(min_shm_gib=args.min_shm_gib, disk_path=disk_p)
        report["env"] = env_rep
        print("=== Host Environment Check ===", flush=True)
        print(json.dumps(env_rep, indent=2), flush=True)
        if args.strict_shm and not env_rep["shm"].get("meets_min_gib", False):
            raise SystemExit(
                f"FATAL: /dev/shm free={env_rep['shm'].get('free_gib')} GiB < {args.min_shm_gib} GiB"
            )
        if args.strict_python and not env_rep.get("python_recommended_ok", False):
            raise SystemExit(
                f"FATAL: Python {env_rep['python_version']} fails formal vLLM benchmark gate (requires 3.13.13+ or 3.14.4+)"
            )

    if args.apply:
        patch_rep = apply_prod_patch(force=args.force_patch)
        report["patch"] = patch_rep
    elif args.verify_only:
        patch_rep = verify_installed_pr79003(require_patched=True)
        report["patch"] = patch_rep
        print("[OK] Exact wheel version & all 8 PR #79003 production files verified!", flush=True)

    if env_rep is not None and patch_rep is not None:
        efp, efp_fields = compute_env_fingerprint(
            env_rep, patch_rep, model_revision=args.model_revision
        )
        report["env_fingerprint"] = efp
        report["env_fingerprint_fields"] = efp_fields
        report["stage0a_passed"] = bool(
            patch_rep["all_patched"]
            and (not args.strict_shm or env_rep["shm"].get("meets_min_gib", False))
            and (not args.strict_python or env_rep.get("python_recommended_ok", False))
        )

    if args.out:
        atomic_write_json(Path(args.out), report)


if __name__ == "__main__":
    main()
