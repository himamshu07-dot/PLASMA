"""Speech-to-text via faster-whisper (auto-uses NVIDIA CUDA float16 when available)."""

from __future__ import annotations

from pathlib import Path

from plasma.core.hardware import detect_nvidia_gpus, recommend_models


class WhisperSTT:
    """Lazy-loading local Speech-to-Text engine powered by `faster-whisper`."""

    def __init__(self, model_size: str = "auto", device: str = "auto") -> None:
        self.requested_model = model_size
        self.requested_device = device
        self._model = None
        self.resolved_model = ""
        self.resolved_device = ""
        self.resolved_compute = ""

    def _resolve_config(self) -> tuple[str, str, str]:
        gpus = detect_nvidia_gpus()
        rec = recommend_models(gpus)
        model_size = rec.whisper_model if self.requested_model == "auto" else self.requested_model
        if self.requested_device == "auto":
            device = rec.whisper_device
            compute = rec.whisper_compute_type
        elif self.requested_device == "cuda":
            device = "cuda"
            compute = "float16"
        else:
            device = "cpu"
            compute = "int8"
        return model_size, device, compute

    def is_installed(self) -> bool:
        try:
            import faster_whisper  # noqa: F401

            return True
        except ImportError:
            return False

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run `pip install -e '.[voice]'` on your laptop."
            ) from exc

        model_size, device, compute = self._resolve_config()
        self.resolved_model = model_size
        self.resolved_device = device
        self.resolved_compute = compute
        self._model = WhisperModel(model_size, device=device, compute_type=compute)

    def transcribe_file(self, audio_path: str | Path, language: str = "en") -> str:
        self.load()
        segments, _info = self._model.transcribe(str(audio_path), language=language, vad_filter=True)  # type: ignore[union-attr]
        return " ".join(seg.text.strip() for seg in segments).strip()

    def record_and_transcribe(self, seconds: float = 5.0, sample_rate: int = 16000) -> str:
        try:
            import numpy as np  # type: ignore[import-not-found]
            import sounddevice as sd  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Microphone capture requires `sounddevice` and `numpy`. "
                "Install with `pip install -e '.[voice]'`."
            ) from exc

        self.load()
        audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
        flat = np.squeeze(audio)
        segments, _info = self._model.transcribe(flat, language="en", vad_filter=True)  # type: ignore[union-attr]
        return " ".join(seg.text.strip() for seg in segments).strip()
