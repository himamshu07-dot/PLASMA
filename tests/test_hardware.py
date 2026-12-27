"""Tests for NVIDIA GPU detection and VRAM-tier model recommendations."""

from plasma.core.hardware import (
    GPUInfo,
    format_hardware_summary,
    get_hardware_profile,
    recommend_models,
)


def test_recommend_cpu_fallback() -> None:
    rec = recommend_models([], ram_total_gb=16.0)
    assert rec.whisper_device == "cpu"
    assert rec.whisper_compute_type == "int8"
    assert "CPU" in rec.tier


def test_recommend_4gb_vram() -> None:
    gpu = GPUInfo(index=0, name="NVIDIA GeForce RTX 3050 Laptop GPU", vram_total_mb=4096)
    rec = recommend_models([gpu])
    assert rec.whisper_device == "cuda"
    assert rec.whisper_model == "base"
    assert rec.llm_model == "qwen2.5:3b"


def test_recommend_8gb_vram() -> None:
    gpu = GPUInfo(index=0, name="NVIDIA GeForce RTX 4060 Laptop GPU", vram_total_mb=8188)
    rec = recommend_models([gpu])
    assert rec.whisper_device == "cuda"
    assert rec.llm_model == "llama3.1:8b"
    assert rec.whisper_model == "small"


def test_recommend_16gb_vram() -> None:
    gpu = GPUInfo(index=0, name="NVIDIA GeForce RTX 4090 Laptop GPU", vram_total_mb=16384)
    rec = recommend_models([gpu])
    assert rec.whisper_model == "large-v3-turbo"
    assert rec.whisper_device == "cuda"


def test_hardware_profile_snapshot() -> None:
    profile = get_hardware_profile()
    assert profile.cpu_threads >= 1
    assert profile.recommendation is not None
    summary = format_hardware_summary(profile)
    assert "System:" in summary
    assert "Recommended Profile" in summary
