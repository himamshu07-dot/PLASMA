"""Configuration loader for PLASMA using environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class PlasmaConfig:
    """Central runtime configuration for PLASMA."""

    name: str = field(default_factory=lambda: os.getenv("PLASMA_NAME", "PLASMA"))
    user_name: str = field(default_factory=lambda: os.getenv("PLASMA_USER_NAME", "Sir"))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("PLASMA_DATA_DIR", "data")))

    # LLM backend selection: auto | ollama | openai | local
    llm_backend: str = field(
        default_factory=lambda: os.getenv("PLASMA_LLM_BACKEND", "auto").lower()
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("PLASMA_OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    )
    ollama_model: str = field(default_factory=lambda: os.getenv("PLASMA_OLLAMA_MODEL", "auto"))

    openai_base_url: str = field(
        default_factory=lambda: os.getenv("PLASMA_OPENAI_BASE_URL", "").rstrip("/")
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("PLASMA_OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("PLASMA_OPENAI_MODEL", ""))

    # Voice settings
    stt_engine: str = field(
        default_factory=lambda: os.getenv("PLASMA_STT_ENGINE", "faster-whisper").lower()
    )
    stt_model: str = field(default_factory=lambda: os.getenv("PLASMA_STT_MODEL", "auto"))
    stt_device: str = field(default_factory=lambda: os.getenv("PLASMA_STT_DEVICE", "auto"))
    tts_engine: str = field(default_factory=lambda: os.getenv("PLASMA_TTS_ENGINE", "auto").lower())
    tts_voice: str = field(default_factory=lambda: os.getenv("PLASMA_TTS_VOICE", "en-US-GuyNeural"))
    wake_word: str = field(default_factory=lambda: os.getenv("PLASMA_WAKE_WORD", "plasma").lower())

    # Safety & sandbox
    require_confirmation: bool = field(
        default_factory=lambda: _env_bool("PLASMA_REQUIRE_CONFIRMATION", True)
    )
    safe_root: Path = field(
        default_factory=lambda: Path(os.getenv("PLASMA_SAFE_ROOT", ".")).resolve()
    )

    # Server
    host: str = field(default_factory=lambda: os.getenv("PLASMA_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("PLASMA_PORT", "8000")))

    @property
    def db_path(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "plasma.db"

    @property
    def workflows_path(self) -> Path:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        return self.data_dir / "workflows.json"
