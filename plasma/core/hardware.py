"""Hardware & NVIDIA GPU auto-detection with VRAM-tier model recommendations."""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None  # type: ignore[assignment]


@dataclass
class GPUInfo:
    """Telemetry snapshot for a single NVIDIA GPU."""

    index: int
    name: str
    vram_total_mb: int
    vram_used_mb: int = 0
    vram_free_mb: int = 0
    utilization_pct: int = 0
    temperature_c: int | None = None
    driver_version: str = ""
    cuda_version: str = ""

    @property
    def vram_total_gb(self) -> float:
        return round(self.vram_total_mb / 1024, 2)


@dataclass
class ModelRecommendation:
    """Optimal local AI model stack chosen for the detected hardware."""

    tier: str
    llm_model: str
    llm_alternatives: list[str]
    whisper_model: str
    whisper_device: str
    whisper_compute_type: str
    embedding_model: str
    notes: str


@dataclass
class HardwareProfile:
    """Full hardware snapshot for PLASMA telemetry and auto-tuning."""

    os_name: str
    os_release: str
    architecture: str
    cpu_model: str
    cpu_cores: int
    cpu_threads: int
    cpu_percent: float
    ram_total_gb: float
    ram_used_gb: float
    ram_percent: float
    disk_total_gb: float
    disk_free_gb: float
    disk_percent: float
    battery_percent: float | None = None
    battery_plugged: bool | None = None
    has_nvidia_gpu: bool = False
    gpus: list[GPUInfo] = field(default_factory=list)
    recommendation: ModelRecommendation | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_int(value: str, default: int = 0) -> int:
    try:
        return int(float(value.strip()))
    except (ValueError, AttributeError):
        return default


def _safe_opt_int(value: str) -> int | None:
    raw = value.strip()
    if not raw or raw.lower() in {"n/a", "[n/a]", "not supported"}:
        return None
    try:
        return int(float(raw))
    except ValueError:
        return None


def _parse_cuda_version_from_smi() -> str:
    """Extract CUDA Version from the `nvidia-smi` header when available."""
    if not shutil.which("nvidia-smi"):
        return ""
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode != 0:
            return ""
        import re

        match = re.search(r"CUDA Version:\s*([0-9.]+)", proc.stdout)
        return match.group(1) if match else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def detect_nvidia_gpus() -> list[GPUInfo]:
    """Detect installed NVIDIA GPUs via `nvidia-smi`, falling back to PyTorch CUDA."""
    gpus: list[GPUInfo] = []

    if shutil.which("nvidia-smi"):
        query = (
            "index,name,memory.total,memory.used,memory.free,"
            "utilization.gpu,temperature.gpu,driver_version"
        )
        try:
            proc = subprocess.run(
                ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                cuda_ver = _parse_cuda_version_from_smi()
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) < 8:
                        continue
                    gpus.append(
                        GPUInfo(
                            index=_safe_int(parts[0]),
                            name=parts[1],
                            vram_total_mb=_safe_int(parts[2]),
                            vram_used_mb=_safe_int(parts[3]),
                            vram_free_mb=_safe_int(parts[4]),
                            utilization_pct=_safe_int(parts[5]),
                            temperature_c=_safe_opt_int(parts[6]),
                            driver_version=parts[7],
                            cuda_version=cuda_ver,
                        )
                    )
                if gpus:
                    return gpus
        except (OSError, subprocess.SubprocessError, ValueError):
            gpus = []

    # Fallback: check PyTorch CUDA if installed in this environment
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                total_mb = int(props.total_memory // (1024 * 1024))
                gpus.append(
                    GPUInfo(
                        index=idx,
                        name=props.name,
                        vram_total_mb=total_mb,
                        vram_free_mb=total_mb,
                        cuda_version=getattr(torch.version, "cuda", "") or "",
                    )
                )
    except (ImportError, RuntimeError, AttributeError):
        return gpus

    return gpus


def recommend_models(gpus: list[GPUInfo], ram_total_gb: float = 16.0) -> ModelRecommendation:
    """Pick the best local LLM, Whisper STT, and embedding models for the user's VRAM."""
    if not gpus:
        small_ram = ram_total_gb < 12
        return ModelRecommendation(
            tier="CPU-Only (No NVIDIA GPU detected)",
            llm_model="qwen2.5:1.5b" if small_ram else "qwen2.5:3b",
            llm_alternatives=["llama3.2:3b", "phi3:mini", "gemma2:2b"],
            whisper_model="base",
            whisper_device="cpu",
            whisper_compute_type="int8",
            embedding_model="all-MiniLM-L6-v2",
            notes=(
                "No NVIDIA GPU was detected in this environment. Running in CPU fallback mode. "
                "When you run PLASMA on your NVIDIA laptop, it will automatically upgrade to CUDA!"
            ),
        )

    best_vram_gb = max(g.vram_total_gb for g in gpus)
    gpu_name = max(gpus, key=lambda g: g.vram_total_gb).name

    if best_vram_gb < 5.0:
        return ModelRecommendation(
            tier="4 GB VRAM Entry CUDA",
            llm_model="qwen2.5:3b",
            llm_alternatives=["llama3.2:3b", "phi3.5:3.8b"],
            whisper_model="base",
            whisper_device="cuda",
            whisper_compute_type="float16",
            embedding_model="all-MiniLM-L6-v2",
            notes=f"{gpu_name} ({best_vram_gb} GB VRAM): snappy 3B–4B quantized LLMs + fast CUDA Whisper base.",
        )
    if best_vram_gb < 7.5:
        return ModelRecommendation(
            tier="6 GB VRAM Mid-Range CUDA",
            llm_model="qwen2.5:7b",
            llm_alternatives=["llama3.1:8b", "qwen2.5-coder:7b", "mistral:7b"],
            whisper_model="small",
            whisper_device="cuda",
            whisper_compute_type="float16",
            embedding_model="BAAI/bge-small-en-v1.5",
            notes=f"{gpu_name} ({best_vram_gb} GB VRAM): strong 7B 4-bit LLMs (Ollama Q4_K_M) + Whisper small.",
        )
    if best_vram_gb < 11.0:
        return ModelRecommendation(
            tier="8 GB VRAM Sweet-Spot CUDA",
            llm_model="llama3.1:8b",
            llm_alternatives=["qwen2.5-coder:7b", "qwen2.5:7b", "gemma2:9b"],
            whisper_model="small",
            whisper_device="cuda",
            whisper_compute_type="float16",
            embedding_model="BAAI/bge-base-en-v1.5",
            notes=f"{gpu_name} ({best_vram_gb} GB VRAM): ideal for full 8B tool-calling LLMs + real-time Whisper.",
        )
    if best_vram_gb < 15.0:
        return ModelRecommendation(
            tier="12 GB VRAM High-Performance CUDA",
            llm_model="qwen2.5:14b",
            llm_alternatives=["qwen2.5-coder:14b", "llama3.1:8b", "mistral-nemo:12b"],
            whisper_model="medium",
            whisper_device="cuda",
            whisper_compute_type="float16",
            embedding_model="BAAI/bge-base-en-v1.5",
            notes=f"{gpu_name} ({best_vram_gb} GB VRAM): runs 14B Q4 models comfortably with Whisper medium.",
        )
    return ModelRecommendation(
        tier="16 GB+ VRAM Workstation CUDA",
        llm_model="qwen2.5-coder:14b",
        llm_alternatives=["llama3.3:70b", "qwen2.5:32b", "deepseek-r1:14b"],
        whisper_model="large-v3-turbo",
        whisper_device="cuda",
        whisper_compute_type="float16",
        embedding_model="BAAI/bge-large-en-v1.5",
        notes=f"{gpu_name} ({best_vram_gb} GB VRAM): flagship local AI performance with Whisper large-v3-turbo.",
    )


def _cpu_model_name() -> str:
    if platform.system() == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if "model name" in line.lower():
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def get_hardware_profile() -> HardwareProfile:
    """Collect a live snapshot of CPU, RAM, disk, battery, and NVIDIA GPUs."""
    gpus = detect_nvidia_gpus()

    if psutil is not None:
        cpu_cores = psutil.cpu_count(logical=False) or 1
        cpu_threads = psutil.cpu_count(logical=True) or cpu_cores
        cpu_pct = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024**3), 2)
        ram_used_gb = round(vm.used / (1024**3), 2)
        ram_pct = float(vm.percent)
        disk = psutil.disk_usage("/")
        disk_total_gb = round(disk.total / (1024**3), 1)
        disk_free_gb = round(disk.free / (1024**3), 1)
        disk_pct = float(disk.percent)
        bat = psutil.sensors_battery()
        bat_pct = round(bat.percent, 1) if bat else None
        bat_plugged = bool(bat.power_plugged) if bat else None
    else:  # pragma: no cover
        import os

        cpu_cores = os.cpu_count() or 1
        cpu_threads = cpu_cores
        cpu_pct = 0.0
        ram_total_gb = ram_used_gb = ram_pct = 0.0
        usage = shutil.disk_usage("/")
        disk_total_gb = round(usage.total / (1024**3), 1)
        disk_free_gb = round(usage.free / (1024**3), 1)
        disk_pct = round(((usage.total - usage.free) / usage.total) * 100, 1) if usage.total else 0.0
        bat_pct = None
        bat_plugged = None

    rec = recommend_models(gpus, ram_total_gb=ram_total_gb)

    return HardwareProfile(
        os_name=platform.system(),
        os_release=platform.release(),
        architecture=platform.machine(),
        cpu_model=_cpu_model_name(),
        cpu_cores=cpu_cores,
        cpu_threads=cpu_threads,
        cpu_percent=cpu_pct,
        ram_total_gb=ram_total_gb,
        ram_used_gb=ram_used_gb,
        ram_percent=ram_pct,
        disk_total_gb=disk_total_gb,
        disk_free_gb=disk_free_gb,
        disk_percent=disk_pct,
        battery_percent=bat_pct,
        battery_plugged=bat_plugged,
        has_nvidia_gpu=bool(gpus),
        gpus=gpus,
        recommendation=rec,
    )


def format_hardware_summary(profile: HardwareProfile) -> str:
    """Return a clean human-readable summary suitable for chat/voice output."""
    lines = [
        f"System: {profile.os_name} {profile.os_release} ({profile.architecture})",
        f"CPU: {profile.cpu_model} ({profile.cpu_cores} cores / {profile.cpu_threads} threads, {profile.cpu_percent:.0f}% load)",
        f"RAM: {profile.ram_used_gb:.1f} / {profile.ram_total_gb:.1f} GB ({profile.ram_percent:.0f}%)",
        f"Disk: {profile.disk_free_gb:.1f} GB free / {profile.disk_total_gb:.1f} GB total ({profile.disk_percent:.0f}% used)",
    ]
    if profile.battery_percent is not None:
        plug = "charging" if profile.battery_plugged else "on battery"
        lines.append(f"Battery: {profile.battery_percent:.0f}% ({plug})")

    if profile.gpus:
        for gpu in profile.gpus:
            temp = f", {gpu.temperature_c}°C" if gpu.temperature_c is not None else ""
            cuda = f", CUDA {gpu.cuda_version}" if gpu.cuda_version else ""
            lines.append(
                f"GPU {gpu.index}: {gpu.name} — {gpu.vram_used_mb}/{gpu.vram_total_mb} MB VRAM "
                f"({gpu.utilization_pct}% util{temp}{cuda})"
            )
    else:
        lines.append(
            "GPU: No NVIDIA GPU detected in this environment (CPU fallback active). "
            "Run `python scripts/detect_gpu.py` on your laptop to inspect your NVIDIA card."
        )

    if profile.recommendation:
        r = profile.recommendation
        lines.append(f"Recommended Profile ({r.tier}):")
        lines.append(f"  - LLM (Ollama): {r.llm_model} (alts: {', '.join(r.llm_alternatives[:3])})")
        lines.append(
            f"  - Voice STT: faster-whisper `{r.whisper_model}` on `{r.whisper_device}` ({r.whisper_compute_type})"
        )
        lines.append(f"  - Embeddings: {r.embedding_model}")

    return "\n".join(lines)
