#!/usr/bin/env python3
"""Standalone zero-dependency NVIDIA GPU scanner for your laptop.

Run this BEFORE installing anything to see your exact GPU, VRAM, CUDA version,
and the exact Ollama + Whisper commands recommended for PLASMA:

    python scripts/detect_gpu.py
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
import sys


def detect() -> None:
    print("=" * 64)
    print("  PLASMA — Laptop NVIDIA GPU & AI Stack Scanner")
    print("=" * 64)
    print(f"OS:     {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python: {sys.version.split()[0]}")

    if not shutil.which("nvidia-smi"):
        print("\n[!] `nvidia-smi` was not found on this machine.")
        print("    If this is your laptop with an NVIDIA GPU:")
        print("      1. Install/update the latest NVIDIA Game Ready or Studio driver.")
        print("      2. On Windows, restart PowerShell and re-run this script.")
        print("      3. On Linux/WSL2, verify `nvidia-smi` works inside your terminal.")
        print("\n    CPU fallback recommendation:")
        print("      ollama pull qwen2.5:3b")
        print("      STT: faster-whisper `base` (device=cpu, compute_type=int8)")
        return

    header = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
    cuda_match = re.search(r"CUDA Version:\s*([0-9.]+)", header.stdout)
    cuda_ver = cuda_match.group(1) if cuda_match else "unknown"

    query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if query.returncode != 0 or not query.stdout.strip():
        print("\n[!] Found nvidia-smi, but could not query GPU details.")
        return

    print(f"CUDA:   {cuda_ver}")
    best_gb = 0.0
    for line in query.stdout.strip().splitlines():
        idx, name, total_mb, free_mb, driver = [p.strip() for p in line.split(",")]
        total_gb = float(total_mb) / 1024.0
        free_gb = float(free_mb) / 1024.0
        best_gb = max(best_gb, total_gb)
        print(f"GPU {idx}:  {name} | {total_gb:.2f} GB VRAM ({free_gb:.2f} GB free) | Driver {driver}")

    if best_gb < 5.0:
        llm, whisper, emb = "qwen2.5:3b", "base", "all-MiniLM-L6-v2"
    elif best_gb < 7.5:
        llm, whisper, emb = "qwen2.5:7b", "small", "BAAI/bge-small-en-v1.5"
    elif best_gb < 11.0:
        llm, whisper, emb = "llama3.1:8b", "small", "BAAI/bge-base-en-v1.5"
    elif best_gb < 15.0:
        llm, whisper, emb = "qwen2.5:14b", "medium", "BAAI/bge-base-en-v1.5"
    else:
        llm, whisper, emb = "qwen2.5-coder:14b", "large-v3-turbo", "BAAI/bge-large-en-v1.5"

    print("\n--- Recommended PLASMA Stack for Your Laptop ---")
    print("1. Install Ollama (https://ollama.com) and run:")
    print(f"     ollama pull {llm}")
    print("2. Configure .env:")
    print("     PLASMA_LLM_BACKEND=auto")
    print(f"     PLASMA_OLLAMA_MODEL={llm}")
    print(f"     PLASMA_STT_MODEL={whisper}")
    print("     PLASMA_STT_DEVICE=cuda")
    print(f"3. Embeddings model: {emb}")
    print("4. Install PLASMA with local voice extras:")
    print("     pip install -e \".[voice,gpu]\"")
    print("5. Launch PLASMA HUD:")
    print("     plasma hud")


if __name__ == "__main__":
    detect()
