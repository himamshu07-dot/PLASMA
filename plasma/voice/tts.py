"""Text-to-speech output supporting offline pyttsx3 and neural edge-tts with console fallback."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path


class SpeechOutput:
    """Unified TTS wrapper with graceful fallback when audio packages are absent."""

    def __init__(self, engine: str = "auto", voice: str = "en-US-GuyNeural") -> None:
        self.engine = engine.lower()
        self.voice = voice
        self._pyttsx_engine = None

    def available_engine(self) -> str:
        if self.engine == "none":
            return "none"
        if self.engine in {"auto", "pyttsx3"}:
            try:
                import pyttsx3  # noqa: F401

                return "pyttsx3"
            except ImportError:
                pass
        if self.engine in {"auto", "edge-tts"}:
            try:
                import edge_tts  # noqa: F401

                return "edge-tts"
            except ImportError:
                pass
        return "console"

    def speak(self, text: str) -> str:
        """Speak text aloud if an audio TTS engine is available, else return text."""
        clean = text.strip()
        if not clean:
            return ""
        chosen = self.available_engine()
        if chosen == "pyttsx3":
            import pyttsx3  # type: ignore[import-not-found]

            if self._pyttsx_engine is None:
                self._pyttsx_engine = pyttsx3.init()
                self._pyttsx_engine.setProperty("rate", 178)
            self._pyttsx_engine.say(clean)
            self._pyttsx_engine.runAndWait()
            return "pyttsx3"

        if chosen == "edge-tts":
            asyncio.run(self._synthesize_edge(clean))
            return "edge-tts"

        return "console"

    async def _synthesize_edge(self, text: str) -> Path:
        import edge_tts  # type: ignore[import-not-found]

        out = Path(tempfile.gettempdir()) / "plasma_speech.mp3"
        communicate = edge_tts.Communicate(text, self.voice)
        await communicate.save(str(out))
        return out
