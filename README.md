# PLASMA — Personal AI Assistant

> **Your local-first, NVIDIA GPU-aware personal AI assistant inspired by Tony Stark's JARVIS.**

PLASMA is designed as a **real-world, modular Python AI engineering project** — not a toy script. It combines:

- **NVIDIA GPU Auto-Detection & VRAM Auto-Tuning** (`nvidia-smi` + PyTorch CUDA fallback)
- **Futuristic Web HUD** (FastAPI + WebSockets + pulsing reactive core orb + browser voice I/O)
- **Local Voice Pipeline** (`faster-whisper` on CUDA `float16` / CPU `int8` + offline `pyttsx3` / neural `edge-tts`)
- **Persistent Long-Term Memory** (SQLite + FTS5 full-text search for facts, preferences, reminders, chat logs, and audit trail)
- **Multi-Backend LLM Brain** (Local **Ollama** with native tool calling, any **OpenAI-compatible** API, plus a built-in **zero-key Intent Router** so PLASMA works immediately!)
- **Modular Tool Engine with Safety Guardrails** (System/GPU telemetry, cross-platform app launching, sandboxed file manager, Python AST code analyzer, web search, automation workflows, and human-in-the-loop confirmation for risky actions)

---

## 1. Detect Your Laptop's NVIDIA GPU First

Run the standalone zero-dependency scanner directly on your laptop:

```bash
python scripts/detect_gpu.py
```

It automatically detects your NVIDIA GPU model, VRAM, driver, and CUDA version and prints the exact Ollama LLM, Whisper STT model, and embedding model best suited for your hardware:

| VRAM Tier | Example GPUs | Recommended LLM (Ollama) | Whisper STT | Embeddings |
| --- | --- | --- | --- | --- |
| CPU-Only | No NVIDIA GPU detected | `qwen2.5:3b` (CPU fallback) | `base` (`int8`) | `all-MiniLM-L6-v2` |
| 4 GB | RTX 2050 / 3050 | `qwen2.5:3b` | `base` (`float16`) | `all-MiniLM-L6-v2` |
| 6 GB | RTX 3060 / 4050 | `qwen2.5:7b` | `small` (`float16`) | `BAAI/bge-small-en-v1.5` |
| 8 GB | RTX 3070 / 4060 / 4070 | `llama3.1:8b` | `small` (`float16`) | `BAAI/bge-base-en-v1.5` |
| 12 GB | RTX 3060 12GB / 4070 Ti | `qwen2.5:14b` | `medium` (`float16`) | `BAAI/bge-base-en-v1.5` |
| 16 GB+ | RTX 4080 / 4090 / 5090 | `qwen2.5-coder:14b` | `large-v3-turbo` (`float16`) | `BAAI/bge-large-en-v1.5` |

> **Note:** Cloud sandboxes/remote dev VMs don't have access to your physical laptop GPU. When you clone this repo onto your NVIDIA laptop, PLASMA automatically switches from CPU fallback to CUDA acceleration!

---

## 2. Quick Start

### Option A — Automated Laptop Setup

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
```

**Linux / WSL2:**
```bash
chmod +x scripts/setup_linux.sh
./scripts/setup_linux.sh
```

### Option B — Manual Install

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"        # Core + HUD + CLI + tests (fast, lightweight)
# Add local GPU voice & telemetry on your laptop:
pip install -e ".[voice,gpu]"
cp .env.example .env
```

---

## 3. Run PLASMA

| Command | Description |
| --- | --- |
| `plasma gpu` | Scan CPU, RAM, disk, NVIDIA GPU/VRAM & show recommended AI stack |
| `plasma doctor` | Verify Python, GPU, LLM backend, DB, tools, and optional extras |
| `plasma hud` | Launch the futuristic Web HUD at `http://127.0.0.1:8000` (includes browser mic & voice replies!) |
| `plasma chat` | Start the Rich interactive terminal console |
| `plasma chat --once "check my gpu"` | Run a single command and exit |
| `plasma voice` | Start local push-to-talk voice mode (`faster-whisper` + TTS) |
| `plasma memory list` | Inspect saved long-term memories |

---

## 4. Connect Your Local NVIDIA LLM (Ollama)

1. Install [Ollama](https://ollama.com).
2. Pull the model recommended by `python scripts/detect_gpu.py` (for example on an 8 GB RTX laptop):
   ```bash
   ollama pull llama3.1:8b
   ```
3. Start PLASMA (`plasma hud` or `plasma chat`). With `PLASMA_LLM_BACKEND=auto` in `.env`, PLASMA automatically connects to Ollama and gives your local LLM full tool-calling access!

You can also point `.env` at any OpenAI-compatible server (LM Studio, vLLM, Groq, OpenAI, or Gemini OpenAI-compat) using `PLASMA_OPENAI_BASE_URL`, `PLASMA_OPENAI_API_KEY`, and `PLASMA_OPENAI_MODEL`.

---

## 5. Architecture

```text
plasma/
├── config.py                 # .env & runtime configuration
├── cli.py                    # Rich CLI (chat, hud, voice, gpu, doctor, memory)
├── core/
│   ├── agent.py              # Main tool-calling loop, memory injection & confirmation gates
│   ├── events.py             # Async EventBus powering live HUD state transitions
│   ├── hardware.py           # NVIDIA GPU detection (nvidia-smi/torch) & VRAM recommender
│   └── safety.py             # Command risk classifier & sandboxed path traversal guard
├── llm/
│   ├── base.py               # LLMProvider protocol & ToolCall types
│   ├── ollama_provider.py    # Local NVIDIA GPU Ollama backend (native tool calling)
│   ├── openai_provider.py    # OpenAI-compatible /v1/chat/completions client
│   └── local_router.py       # Zero-key intent router fallback (works out of the box)
├── memory/
│   └── store.py              # SQLite + FTS5 long-term memory, reminders, chat logs & audit trail
├── tools/
│   ├── registry.py           # @tool decorator, JSON schema generator & audited execution
│   ├── system_tools.py       # GPU telemetry, time, open apps, risk-checked shell commands
│   ├── file_tools.py         # Sandboxed list, search, read, write, mkdir & organize files
│   ├── code_tools.py         # Python AST analyzer, code search & module scaffolding
│   ├── web_tools.py          # DuckDuckGo Instant Answer web search
│   ├── memory_tools.py       # Remember, recall, forget & reminder tools
│   └── automation_tools.py   # Reusable multi-step JSON macro workflows
├── voice/
│   ├── stt.py                # faster-whisper STT (auto CUDA float16 / CPU int8)
│   ├── tts.py                # pyttsx3 / edge-tts / console fallback
│   └── runner.py             # Push-to-talk voice conversation loop
└── server/
    ├── app.py                # FastAPI REST API + WebSocket live event stream
    └── static/               # Obsidian-cyan JARVIS Web HUD (index.html, styles.css, app.js)
```

---

## 6. How to Add Your Own Tool (Learning Guide)

Create a new function and register it with `@registry.register(...)`:

```python
from plasma.core.safety import RiskLevel
from plasma.tools.registry import ToolRegistry

def register_custom_tools(registry: ToolRegistry) -> None:
    @registry.register(
        name="battery_saver_tip",
        description="Return a tip to save laptop battery while running AI models.",
        category="system",
        risk=RiskLevel.SAFE,
    )
    def battery_saver_tip() -> str:
        return "Unload unused Ollama models with `ollama stop <model>` to free VRAM and battery."
```

PLASMA automatically generates the OpenAI/Ollama JSON schema from Python type hints, logs every call to the SQLite audit log, and exposes it to both the CLI and Web HUD!

---

## 7. Run Tests

```bash
pytest -v
```

---

## 8. Roadmap Ideas (Grow Your Own Real-World JARVIS)

1. **Vector RAG Memory**: Upgrade `MemoryStore` with `sentence-transformers` (`BAAI/bge-small-en-v1.5` on CUDA) for semantic recall across personal PDFs and notes.
2. **Always-On Wake Word**: Add `openWakeWord` so PLASMA listens hands-free for *"Hey PLASMA"*.
3. **Screen Vision**: Capture screenshots and pass them to a local vision model (`llama3.2-vision` or `qwen2.5-vl` in Ollama) to debug UI or code errors directly.
4. **Scheduled Background Automations**: Add `APScheduler` to trigger morning briefings, backup checks, and GitHub repo digests automatically.
5. **Plugin Marketplace**: Auto-load user tools from a `plugins/` folder at startup.

## License

MIT
