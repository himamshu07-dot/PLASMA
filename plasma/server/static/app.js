(() => {
  const el = (id) => document.getElementById(id);

  let voiceEnabled = true;
  let recognizing = false;
  let recognition = null;
  let ws = null;

  const orbCore = el("orbCore");
  const orbState = el("orbState");
  const orbDetail = el("orbDetail");
  const chatFeed = el("chatFeed");
  const chatForm = el("chatForm");
  const chatInput = el("chatInput");
  const sendBtn = el("sendBtn");
  const micBtn = el("micBtn");

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderSimpleText(text) {
    return escapeHtml(text).replace(/`([^`]+)`/g, "<code>$1</code>");
  }

  function setOrb(state, detail = "") {
    orbCore.className = `orb-core ${state || "idle"}`;
    orbState.textContent = String(state || "idle").replace("_", " ").toUpperCase();
    if (detail) orbDetail.textContent = detail;
  }

  function speakText(text) {
    if (!voiceEnabled || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const cleaned = text.replace(/[`*_#]/g, "").slice(0, 380);
    const utter = new SpeechSynthesisUtterance(cleaned);
    utter.rate = 1.03;
    utter.pitch = 0.95;
    utter.onstart = () => setOrb("speaking", "Speaking response...");
    utter.onend = () => setOrb("idle", "Ready");
    window.speechSynthesis.speak(utter);
  }

  function appendMessage(role, body, meta = "", toolEvents = [], pending = []) {
    const wrap = document.createElement("div");
    wrap.className = `msg ${role}`;
    const metaLabel = meta || (role === "user" ? "YOU" : "PLASMA");
    let html = `<div class="msg-meta">${escapeHtml(metaLabel)}</div><div class="msg-body">${renderSimpleText(body)}</div>`;

    for (const t of toolEvents || []) {
      const cls = t.ok ? "tool-card" : "tool-card err";
      html += `<div class="${cls}">⚡ tool: ${escapeHtml(t.tool)} • ${t.ok ? "OK" : (t.requires_confirmation ? "NEEDS CONFIRM" : "ERR")}</div>`;
    }

    wrap.innerHTML = html;

    for (const p of pending || []) {
      const card = document.createElement("div");
      card.className = "confirm-card";
      card.innerHTML = `
        <div class="mono" style="font-size:0.72rem;color:#fcd34d;">CONFIRM REQUIRED: ${escapeHtml(p.tool)}</div>
        <div style="font-size:0.75rem;margin-top:4px;color:#e2e8f0;">${escapeHtml(JSON.stringify(p.args))}</div>
        <div class="confirm-actions">
          <button class="btn-approve">Approve & Run</button>
          <button class="btn-cancel">Cancel</button>
        </div>
      `;
      const approveBtn = card.querySelector(".btn-approve");
      const cancelBtn = card.querySelector(".btn-cancel");
      const handle = async (approve) => {
        approveBtn.disabled = true;
        cancelBtn.disabled = true;
        const res = await fetch("/api/confirm", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ token: p.token, approve }),
        });
        const data = await res.json();
        card.innerHTML = `<div class="mono" style="font-size:0.74rem;color:${approve ? "#5eead4" : "#fca5a5"}">${escapeHtml(data.output || "Done")}</div>`;
        refreshAllPanels();
      };
      approveBtn.onclick = () => handle(true);
      cancelBtn.onclick = () => handle(false);
      wrap.appendChild(card);
    }

    chatFeed.appendChild(wrap);
    chatFeed.scrollTop = chatFeed.scrollHeight;
  }

  async function sendCommand(text) {
    const clean = text.trim();
    if (!clean) return;
    appendMessage("user", clean);
    chatInput.value = "";
    sendBtn.disabled = true;
    setOrb("thinking", "Reasoning...");
    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: clean, session_id: "hud" }),
      });
      if (!resp.ok) {
        const errText = await resp.text();
        throw new Error(`HTTP ${resp.status}: ${errText.slice(0, 160)}`);
      }
      const data = await resp.json();
      const meta = `PLASMA • ${(data.provider || "local").toUpperCase()} (${data.model || ""})`;
      appendMessage("assistant", data.reply, meta, data.tool_events, data.pending_confirmations);
      speakText(data.reply);
      refreshAllPanels();
    } catch (err) {
      setOrb("error", "Connection error");
      appendMessage("assistant", `Network error: ${err}`, "PLASMA • ERROR");
    } finally {
      sendBtn.disabled = false;
    }
  }

  async function loadHealth() {
    try {
      const r = await fetch("/api/health");
      const d = await r.json();
      el("providerPill").textContent = `BACKEND: ${d.provider.toUpperCase()} (${d.model})`;
      el("connDot").className = "brand-dot";
    } catch {
      el("connDot").className = "brand-dot offline";
    }
  }

  async function loadSystem() {
    try {
      const r = await fetch("/api/system");
      const s = await r.json();
      el("cpuText").textContent = `${Math.round(s.cpu_percent)}%`;
      el("cpuBar").style.width = `${Math.min(100, s.cpu_percent)}%`;

      el("ramText").textContent = `${s.ram_used_gb.toFixed(1)}/${s.ram_total_gb.toFixed(1)} GB`;
      el("ramBar").style.width = `${Math.min(100, s.ram_percent)}%`;

      el("diskText").textContent = `${s.disk_free_gb.toFixed(1)} GB free`;
      el("diskBar").style.width = `${Math.min(100, s.disk_percent)}%`;

      if (s.has_nvidia_gpu && s.gpus && s.gpus.length > 0) {
        const g = s.gpus[0];
        const vramPct = g.vram_total_mb ? Math.round((g.vram_used_mb / g.vram_total_mb) * 100) : 0;
        el("gpuBadge").textContent = `GPU: ${g.name}`;
        el("gpuBadge").className = "pill";
        el("gpuUtilText").textContent = `${g.utilization_pct}% • ${g.vram_used_mb}/${g.vram_total_mb} MB`;
        el("gpuBar").style.width = `${vramPct}%`;
        el("gpuNameText").textContent = `${g.name}${g.cuda_version ? ` • CUDA ${g.cuda_version}` : ""}`;
      } else {
        el("gpuBadge").textContent = "GPU: CPU FALLBACK";
        el("gpuBadge").className = "pill warn";
        el("gpuUtilText").textContent = "N/A";
        el("gpuBar").style.width = "0%";
        el("gpuNameText").textContent = "No NVIDIA GPU in this environment (auto-detects on laptop)";
      }

      if (s.recommendation) {
        el("recTier").textContent = s.recommendation.tier;
        el("recLlm").textContent = s.recommendation.llm_model;
        el("recStt").textContent = `${s.recommendation.whisper_model} (${s.recommendation.whisper_device})`;
        el("recEmb").textContent = s.recommendation.embedding_model;
      }
    } catch {
      /* ignore transient telemetry hiccup */
    }
  }

  async function loadMemories() {
    const r = await fetch("/api/memories");
    const d = await r.json();
    const box = el("memoryList");
    if (!d.memories.length) {
      box.innerHTML = `<div class="empty">No long-term memories yet.</div>`;
      return;
    }
    box.innerHTML = "";
    for (const m of d.memories) {
      const card = document.createElement("div");
      card.className = "list-card";
      card.innerHTML = `
        <div class="list-card-head">
          <span>#${m.id} • ${escapeHtml(m.category)}</span>
          <button class="del-btn" data-id="${m.id}">DEL</button>
        </div>
        <div class="list-card-body">${escapeHtml(m.content)}</div>
      `;
      card.querySelector(".del-btn").onclick = async () => {
        await fetch(`/api/memories/${m.id}`, { method: "DELETE" });
        loadMemories();
      };
      box.appendChild(card);
    }
  }

  async function loadReminders() {
    const r = await fetch("/api/reminders");
    const d = await r.json();
    const box = el("reminderList");
    if (!d.reminders.length) {
      box.innerHTML = `<div class="empty">All caught up — no open tasks.</div>`;
      return;
    }
    box.innerHTML = "";
    for (const item of d.reminders) {
      const card = document.createElement("div");
      card.className = "list-card";
      card.innerHTML = `
        <div class="list-card-head">
          <span>#${item.id} OPEN</span>
          <button class="run-btn">DONE</button>
        </div>
        <div class="list-card-body">${escapeHtml(item.text)}</div>
      `;
      card.querySelector(".run-btn").onclick = async () => {
        await fetch(`/api/reminders/${item.id}/complete`, { method: "POST" });
        loadReminders();
      };
      box.appendChild(card);
    }
  }

  async function loadWorkflows() {
    const r = await fetch("/api/workflows");
    const d = await r.json();
    const box = el("workflowList");
    const entries = Object.entries(d.workflows || {});
    if (!entries.length) {
      box.innerHTML = `<div class="empty">No workflows saved.</div>`;
      return;
    }
    box.innerHTML = "";
    for (const [name, spec] of entries) {
      const card = document.createElement("div");
      card.className = "list-card";
      card.innerHTML = `
        <div class="list-card-head">
          <span>${escapeHtml(name)}</span>
          <button class="run-btn">RUN</button>
        </div>
        <div class="list-card-body">${escapeHtml(spec.description || "")}</div>
      `;
      card.querySelector(".run-btn").onclick = () => sendCommand(`run workflow ${name}`);
      box.appendChild(card);
    }
  }

  async function loadAudit() {
    const r = await fetch("/api/audit?limit=25");
    const d = await r.json();
    const box = el("auditList");
    if (!d.entries.length) {
      box.innerHTML = `<div class="empty">No tool calls recorded yet.</div>`;
      return;
    }
    box.innerHTML = "";
    for (const a of d.entries) {
      const card = document.createElement("div");
      card.className = "list-card";
      card.innerHTML = `
        <div class="list-card-head">
          <span>${escapeHtml(a.tool_name)}</span>
          <span>${escapeHtml(a.status.toUpperCase())}</span>
        </div>
        <div class="list-card-body mono" style="font-size:0.68rem;color:#8aa0bd;">${escapeHtml(a.result_preview.slice(0, 120))}</div>
      `;
      box.appendChild(card);
    }
  }

  function refreshAllPanels() {
    loadHealth();
    loadMemories();
    loadReminders();
    loadWorkflows();
    loadAudit();
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "state") {
          setOrb(msg.data.state, msg.data.detail);
        }
      } catch { /* ignore */ }
    };
    ws.onclose = () => setTimeout(connectWS, 3000);
  }

  // Event bindings
  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendCommand(chatInput.value);
  });

  document.querySelectorAll(".chip").forEach((btn) => {
    btn.addEventListener("click", () => sendCommand(btn.dataset.cmd));
  });

  el("clearChatBtn").addEventListener("click", async () => {
    await fetch("/api/messages?session_id=hud", { method: "DELETE" });
    chatFeed.innerHTML = `<div class="msg assistant"><div class="msg-meta">PLASMA • RESET</div><div class="msg-body">Session history cleared. Long-term memories remain intact.</div></div>`;
  });

  el("refreshSysBtn").addEventListener("click", loadSystem);

  el("voiceToggleBtn").addEventListener("click", () => {
    voiceEnabled = !voiceEnabled;
    el("voiceToggleIcon").textContent = voiceEnabled ? "🔊" : "🔇";
    el("voiceToggleText").textContent = voiceEnabled ? "Voice On" : "Muted";
    el("voiceToggleBtn").classList.toggle("muted", !voiceEnabled);
    if (!voiceEnabled && "speechSynthesis" in window) window.speechSynthesis.cancel();
  });

  // Browser Speech Recognition
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRec) {
    recognition = new SpeechRec();
    recognition.lang = "en-US";
    recognition.interimResults = false;
    recognition.onstart = () => {
      recognizing = true;
      micBtn.classList.add("active");
      setOrb("listening", "Listening to your voice...");
    };
    recognition.onresult = (e) => {
      const transcript = e.results[0][0].transcript;
      chatInput.value = transcript;
      sendCommand(transcript);
    };
    recognition.onerror = () => setOrb("idle", "Mic ready");
    recognition.onend = () => {
      recognizing = false;
      micBtn.classList.remove("active");
    };
    micBtn.addEventListener("click", () => {
      if (recognizing) recognition.stop();
      else recognition.start();
    });
  } else {
    micBtn.title = "Speech recognition unavailable in this browser; type commands instead.";
    micBtn.style.opacity = "0.45";
  }

  // Tabs
  document.querySelectorAll(".tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      el(`tab-${tab.dataset.tab}`).classList.add("active");
    });
  });

  el("memoryForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const val = el("memoryInput").value.trim();
    if (!val) return;
    await fetch("/api/memories", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: val, category: "fact" }),
    });
    el("memoryInput").value = "";
    loadMemories();
  });

  el("reminderForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const val = el("reminderInput").value.trim();
    if (!val) return;
    await fetch("/api/reminders", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: val }),
    });
    el("reminderInput").value = "";
    loadReminders();
  });

  // Boot
  loadHealth();
  loadSystem();
  refreshAllPanels();
  connectWS();
  setInterval(loadSystem, 5000);
})();
