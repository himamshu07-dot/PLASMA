"""Interactive voice conversation loop using push-to-talk (Enter) and optional wake word."""

from __future__ import annotations

from plasma.core.agent import PlasmaAgent
from plasma.voice.stt import WhisperSTT
from plasma.voice.tts import SpeechOutput


def run_voice_loop(agent: PlasmaAgent, record_seconds: float = 5.0) -> None:
    """Run a push-to-talk voice loop on the user's laptop."""
    stt = WhisperSTT(model_size=agent.config.stt_model, device=agent.config.stt_device)
    tts = SpeechOutput(engine=agent.config.tts_engine, voice=agent.config.tts_voice)

    if not stt.is_installed():
        print(
            "Local voice dependencies are not installed in this environment.\n"
            "On your laptop, run:\n"
            "  pip install -e '.[voice]'\n"
            "Tip: You can also use voice input & speech synthesis right now inside `plasma hud` (Web HUD)!"
        )
        return

    print(f"PLASMA Voice Mode ready (TTS: {tts.available_engine()}). Press Enter to talk, or type 'quit'.")
    while True:
        cmd = input("\n[Press Enter to speak | or type command | quit]: ").strip()
        if cmd.lower() in {"quit", "exit", "q"}:
            print("Voice mode standing by.")
            break
        if cmd:
            transcript = cmd
        else:
            print(f"Listening for {record_seconds:.0f}s...")
            transcript = stt.record_and_transcribe(seconds=record_seconds)
            if not transcript:
                print("(No speech detected)")
                continue
            print(f"You: {transcript}")

        turn = agent.handle_message(transcript)
        print(f"PLASMA: {turn.reply}")
        tts.speak(turn.reply)
