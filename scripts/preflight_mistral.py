#!/usr/bin/env python3
"""Zero-GPU preflight check for flagship Mistral open-weight checkpoints on Duke compsci-gpu."""

from __future__ import annotations

import json
import os
import shutil
import urllib.request


TARGETS = [
    ("mistralai/Mistral-Small-4-119B-2603-NVFP4", 66.0, 1, "1x Blackwell 96GB (NVFP4 MoE, Apache 2.0)"),
    ("mistralai/Devstral-2-123B-Instruct-2512", 144.0, 2, "2x Blackwell 192GB single-node TP=2 (FP8 dense)"),
    ("mistralai/Mistral-Large-3-675B-Instruct-2512-NVFP4", 405.0, 8, "2x4 Blackwell 768GB TP=4 PP=2 (NVFP4 MoE, Apache 2.0)"),
    ("mistralai/Mistral-Large-4-1T-A52B-NVFP4", 610.0, 8, "2x4 Blackwell 768GB TP=4 PP=2 (NVFP4 1T MoE, tight VRAM)"),
]


def check_hf_repo(repo_id: str) -> str:
    url = f"https://huggingface.co/api/models/{repo_id}"
    headers = {}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        gated = data.get("gated", False)
        return "UNGATED" if not gated else f"GATED({gated})"
    except Exception as exc:
        return f"ERR({str(exc).splitlines()[0][:60]})"


def pkg_version(name: str) -> str:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return "missing"


def main() -> int:
    print("=== ShadowCache Mistral Big-Model Preflight ===")
    print(
        f"vllm={pkg_version('vllm')} | mistral_common={pkg_version('mistral_common')} | "
        f"numba={pkg_version('numba')} | faiss={pkg_version('faiss')} | "
        f"HF_TOKEN_set={bool(os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN'))}"
    )

    scratch_root = os.environ.get("HF_HOME") or f"/usr/project/xtmp/{os.environ.get('USER', 'user')}/hf_cache"
    probe_dir = scratch_root if os.path.exists(scratch_root) else os.path.dirname(scratch_root)
    if os.path.exists(probe_dir):
        usage = shutil.disk_usage(probe_dir)
        free_gb = usage.free / (1024**3)
        print(f"Scratch path {probe_dir}: {free_gb:.1f} GiB free")
    else:
        free_gb = -1.0
        print(f"Scratch path {probe_dir}: not present locally (run on cluster login node)")

    print()
    for repo_id, weight_gb, gpus, note in TARGETS:
        gate = check_hf_repo(repo_id)
        disk_ok = "N/A" if free_gb < 0 else ("OK" if free_gb >= (weight_gb + 30.0) else "LOW_DISK")
        print(f"- {repo_id:52s} | {gate:14s} | weights~{weight_gb:5.1f}G | {gpus}x BW | disk={disk_ok:8s} | {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
