/* Browser voice client for OmniPlay WS /ws/voice/{session_id}. */

(() => {
  const TARGET_INPUT_RATE = 16000;
  const MAX_WS_BUFFERED_BYTES = 65536;

  const els = {
    authBadge: document.getElementById("authBadge"),
    ragBadge: document.getElementById("ragBadge"),
    toolsBadge: document.getElementById("toolsBadge"),
    connBadge: document.getElementById("connBadge"),
    assistantBadge: document.getElementById("assistantBadge"),
    errorBanner: document.getElementById("errorBanner"),
    errorText: document.getElementById("errorText"),
    dismissErrorBtn: document.getElementById("dismissErrorBtn"),
    authLoggedOutPanel: document.getElementById("authLoggedOutPanel"),
    authLoggedInPanel: document.getElementById("authLoggedInPanel"),
    loginEmail: document.getElementById("loginEmail"),
    loginPassword: document.getElementById("loginPassword"),
    loginBtn: document.getElementById("loginBtn"),
    logoutBtn: document.getElementById("logoutBtn"),
    userDisplayName: document.getElementById("userDisplayName"),
    agentSelect: document.getElementById("agentSelect"),
    profileSelect: document.getElementById("profileSelect"),
    agentLangSelect: document.getElementById("agentLangSelect"),
    vocabularyInput: document.getElementById("vocabularyInput"),
    ragPolicySelect: document.getElementById("ragPolicySelect"),
    attachedKbList: document.getElementById("attachedKbList"),
    toolPolicySelect: document.getElementById("toolPolicySelect"),
    attachedToolsList: document.getElementById("attachedToolsList"),
    profileNoteDisplay: document.getElementById("profileNoteDisplay"),
    applyAgentConfigBtn: document.getElementById("applyAgentConfigBtn"),
    refreshAgentsBtn: document.getElementById("refreshAgentsBtn"),
    startSessionBtn: document.getElementById("startSessionBtn"),
    endSessionBtn: document.getElementById("endSessionBtn"),
    sessionIdDisplay: document.getElementById("sessionIdDisplay"),
    agentMetaDisplay: document.getElementById("agentMetaDisplay"),
    connectWsBtn: document.getElementById("connectWsBtn"),
    disconnectWsBtn: document.getElementById("disconnectWsBtn"),
    startMicBtn: document.getElementById("startMicBtn"),
    stopMicBtn: document.getElementById("stopMicBtn"),
    micRateDisplay: document.getElementById("micRateDisplay"),
    visualizer: document.getElementById("audioVisualizer"),
    liveTranscript: document.getElementById("liveTranscript"),
    liveAssistantText: document.getElementById("liveAssistantText"),
    ragStatusText: document.getElementById("ragStatusText"),
    knowledgeSourcesList: document.getElementById("knowledgeSourcesList"),
    toolStatusText: document.getElementById("toolStatusText"),
    pendingConfirmationsList: document.getElementById("pendingConfirmationsList"),
    toolExecutionsList: document.getElementById("toolExecutionsList"),
    historyList: document.getElementById("historyList"),
    modelStatusList: document.getElementById("modelStatusList"),
    warmupModelsBtn: document.getElementById("warmupModelsBtn"),
    refreshModelsBtn: document.getElementById("refreshModelsBtn"),
    mColdLoad: document.getElementById("mColdLoad"),
    mWsConnect: document.getElementById("mWsConnect"),
    mAudioBuf: document.getElementById("mAudioBuf"),
    mVadDelay: document.getElementById("mVadDelay"),
    mStt: document.getElementById("mStt"),
    mSttBreakdown: document.getElementById("mSttBreakdown"),
    mLlmTtft: document.getElementById("mLlmTtft"),
    mLlmTotal: document.getElementById("mLlmTotal"),
    mTtsQueue: document.getElementById("mTtsQueue"),
    mTtsStandalone: document.getElementById("mTtsStandalone"),
    mTtfa: document.getElementById("mTtfa"),
    mTtfSent: document.getElementById("mTtfSent"),
    mPlaybackStart: document.getElementById("mPlaybackStart"),
    mSpeechToPlayback: document.getElementById("mSpeechToPlayback"),
    mTurnTotal: document.getElementById("mTurnTotal"),
    mRetrieval: document.getElementById("mRetrieval"),
    mRagChunks: document.getElementById("mRagChunks"),
    mToolLatency: document.getElementById("mToolLatency"),
    mToolCounts: document.getElementById("mToolCounts"),
  };

  const state = {
    accessToken: null,
    user: null,
    agents: [],
    profiles: [],
    sessionId: null,
    ws: null,
    wsConnected: false,
    assistantState: "disconnected",
    micActive: false,
    warmingModels: false,
    modelsHealth: null,

    // Capture resources
    mediaStream: null,
    captureCtx: null,
    sourceNode: null,
    workletNode: null,

    // Playback resources
    playbackCtx: null,
    outputSampleRate: 24000,
    nextPlayTime: 0,
    activeSources: new Set(),
    audioStreamEnded: false,
    playbackQueue: Promise.resolve(),

    // Monotonic client-side timing
    activeTurnId: null,
    wsConnectStartMs: null,
    audioStartClientMs: null,
    firstPlaybackStarted: false,
    clientPlaybackLatencyMs: null,
    turnSpeechEndedMs: null,
    lastServerTurnSec: null,
    lastClientTurnSec: null,
    lastRms: 0,
  };

  function showError(message) {
    els.errorText.textContent = message;
    els.errorBanner.classList.remove("hidden");
  }

  function clearError() {
    els.errorBanner.classList.add("hidden");
    els.errorText.textContent = "";
  }

  function setConnState(newState) {
    state.wsConnected = newState === "connected";
    els.connBadge.textContent = `WS: ${newState}`;
    els.connBadge.dataset.state = newState;
    updateButtons();
  }

  function setAssistantState(newState) {
    state.assistantState = newState;
    els.assistantBadge.textContent = `State: ${newState}`;
    els.assistantBadge.dataset.state = newState;

    // Half-duplex: mute capture worklet when not actively listening or recording
    const allowMicTx =
      state.wsConnected &&
      state.micActive &&
      (newState === "listening" || newState === "recording");

    if (state.workletNode) {
      state.workletNode.port.postMessage({
        type: "set_muted",
        muted: !allowMicTx,
      });
    }
    updateButtons();
  }

  function setAuthState(user, accessToken) {
    state.user = user || null;
    state.accessToken = accessToken || null;
    const isSignedIn = Boolean(state.user && state.accessToken);
    els.authBadge.textContent = isSignedIn ? `Auth: ${state.user.display_name}` : "Auth: signed out";
    els.authBadge.dataset.state = isSignedIn ? "connected" : "disconnected";
    els.authLoggedOutPanel.classList.toggle("hidden", isSignedIn);
    els.authLoggedInPanel.classList.toggle("hidden", !isSignedIn);
    els.userDisplayName.textContent = isSignedIn
      ? `${state.user.display_name} (${state.user.email})`
      : "—";
    if (!isSignedIn) {
      state.agents = [];
      state.profiles = [];
      state.sessionId = null;
      state.modelsHealth = null;
      els.agentSelect.innerHTML = "";
      els.agentLangSelect.value = "en";
      els.vocabularyInput.value = "";
      els.ragPolicySelect.value = "disabled";
      els.attachedKbList.textContent = "Select an agent to inspect attached knowledge bases.";
      renderRagStatus("disabled", "RAG: Disabled");
      renderKnowledgeSources([]);
      els.profileNoteDisplay.textContent = "";
      els.sessionIdDisplay.textContent = "None";
      els.agentMetaDisplay.textContent = "";
      renderModelStatus(null);
    }
    updateButtons();
  }

  function renderModelStatus(report) {
    state.modelsHealth = report || null;
    els.modelStatusList.innerHTML = "";
    if (!report || !report.models) {
      const line = document.createElement("div");
      line.className = "meta-line";
      line.textContent = "Sign in to inspect local AI model readiness.";
      els.modelStatusList.appendChild(line);
      els.mColdLoad.textContent = "—";
      return;
    }

    if (report.cold_init_total_seconds != null) {
      els.mColdLoad.textContent = `${report.cold_init_total_seconds.toFixed(2)}s`;
    }

    const order = [
      ["vad", (m) => `${m.provider} (${m.model_id})`],
      ["stt", (m) => `${m.provider} (${m.model_id})`],
      ["llm", (m) => `${m.model_id} (${m.provider})`],
      ["tts", (m) => `${m.provider}`],
      ["embedding", (m) => `${m.model_id} (${m.provider})`],
    ];
    for (const [key, labelFn] of order) {
      const m = report.models[key];
      if (!m) continue;
      const row = document.createElement("div");
      row.className = "model-row";

      const nameEl = document.createElement("span");
      nameEl.className = "model-row-name";
      const label = labelFn(m);
      const timingParts = [];
      if (m.load_time_seconds != null) {
        timingParts.push(`load ${m.load_time_seconds.toFixed(2)}s`);
      }
      if (m.warmup_time_seconds != null) {
        timingParts.push(`warm ${m.warmup_time_seconds.toFixed(2)}s`);
      }
      nameEl.textContent = timingParts.length > 0 ? `${label} (${timingParts.join(", ")})` : label;

      const statusEl = document.createElement("span");
      statusEl.className = "model-row-status";
      statusEl.dataset.status = m.status;
      statusEl.textContent = m.warmed_up && m.status === "ready" ? "ready (warm)" : m.status;

      row.appendChild(nameEl);
      row.appendChild(statusEl);
      els.modelStatusList.appendChild(row);
    }
  }

  async function refreshModelStatus() {
    if (!state.accessToken) {
      renderModelStatus(null);
      return null;
    }
    try {
      const resp = await apiFetch("/api/v1/health/models");
      if (!resp.ok) return null;
      const report = await resp.json();
      renderModelStatus(report);
      return report;
    } catch {
      return null;
    }
  }

  async function warmupModels({ silent = false } = {}) {
    if (!state.accessToken || state.warmingModels) return;
    state.warmingModels = true;
    updateButtons();
    try {
      if (state.modelsHealth && state.modelsHealth.models) {
        const preview = JSON.parse(JSON.stringify(state.modelsHealth));
        for (const k of ["vad", "stt", "tts", "llm"]) {
          if (preview.models[k] && preview.models[k].status === "not_loaded") {
            preview.models[k].status = "loading";
          }
        }
        renderModelStatus(preview);
      }
      const resp = await apiFetch("/api/v1/models/warmup", { method: "POST" });
      if (!resp.ok) {
        if (!silent) {
          const errData = await resp.json().catch(() => ({}));
          showError(errData.detail || `Model warm-up failed (HTTP ${resp.status}).`);
        }
        await refreshModelStatus();
        return;
      }
      const report = await resp.json();
      renderModelStatus(report);
    } catch (err) {
      if (!silent) {
        showError(err.message);
      }
    } finally {
      state.warmingModels = false;
      updateButtons();
    }
  }

  async function tryRefreshAccessToken() {
    try {
      const resp = await fetch("/api/v1/auth/refresh", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (!resp.ok) {
        setAuthState(null, null);
        return false;
      }
      const data = await resp.json();
      setAuthState(data.user, data.access_token);
      return true;
    } catch {
      return false;
    }
  }

  async function apiFetch(url, options = {}, allowRefresh = true) {
    const headers = new Headers(options.headers || {});
    if (state.accessToken) {
      headers.set("Authorization", `Bearer ${state.accessToken}`);
    }
    const resp = await fetch(url, {
      ...options,
      credentials: "same-origin",
      headers,
    });
    if (resp.status === 401 && allowRefresh) {
      const refreshed = await tryRefreshAccessToken();
      if (refreshed) {
        return apiFetch(url, options, false);
      }
      setAuthState(null, null);
      throw new Error("Session expired or unauthorized. Please sign in again.");
    }
    return resp;
  }

  async function login() {
    clearError();
    const email = els.loginEmail.value.trim();
    const password = els.loginPassword.value;
    if (!email || !password) {
      showError("Enter email and password to sign in.");
      return;
    }
    try {
      const resp = await fetch("/api/v1/auth/login", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ email, password }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `Login failed (HTTP ${resp.status}).`);
      }
      els.loginPassword.value = "";
      setAuthState(data.user, data.access_token);
      await loadModelProfiles();
      await loadAgents();
      await refreshModelStatus();
    } catch (err) {
      showError(err.message);
    }
  }

  async function logout() {
    clearError();
    try {
      await stopMicrophone();
      stopPlayback();
      if (state.ws) {
        state.ws.close(1000);
      }
      await fetch("/api/v1/auth/logout", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
    } finally {
      setAuthState(null, null);
      setConnState("disconnected");
      setAssistantState("disconnected");
    }
  }

  function updateButtons() {
    const isSignedIn = Boolean(state.accessToken);
    const hasSession = Boolean(state.sessionId);
    const hasAgents = state.agents.length > 0;
    els.applyAgentConfigBtn.disabled = !isSignedIn || !els.agentSelect.value || state.wsConnected;
    els.refreshAgentsBtn.disabled = !isSignedIn;
    els.startSessionBtn.disabled = !isSignedIn || !hasAgents || state.wsConnected;
    els.endSessionBtn.disabled = !isSignedIn || !hasSession;
    els.connectWsBtn.disabled = !isSignedIn || !hasSession || state.wsConnected;
    els.disconnectWsBtn.disabled = !state.wsConnected;
    els.startMicBtn.disabled = !state.wsConnected || state.micActive;
    els.stopMicBtn.disabled = !state.micActive;
    els.warmupModelsBtn.disabled = !isSignedIn || state.warmingModels;
    els.refreshModelsBtn.disabled = !isSignedIn || state.warmingModels;
  }

  function drawVisualizer(rms) {
    const canvas = els.visualizer;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#090e18";
    ctx.fillRect(0, 0, w, h);

    const bars = 32;
    const level = Math.min(1, rms * 6);
    const activeBars = Math.round(level * bars);
    const barW = (w - 16) / bars;

    for (let i = 0; i < bars; i += 1) {
      const heightFactor = 0.25 + 0.75 * Math.sin(((i + 1) / bars) * Math.PI);
      const barH = i < activeBars ? Math.max(6, (h - 16) * level * heightFactor) : 4;
      ctx.fillStyle =
        state.assistantState === "speaking"
          ? "#34d399"
          : i < activeBars
          ? "#38bdf8"
          : "#1f2b45";
      ctx.fillRect(8 + i * barW, (h - barH) / 2, Math.max(2, barW - 3), barH);
    }
  }

  function appendHistoryMessage(role, content) {
    const empty = els.historyList.querySelector(".history-empty");
    if (empty) {
      empty.remove();
    }
    const item = document.createElement("div");
    item.className = `msg-item ${role}`;
    const roleEl = document.createElement("div");
    roleEl.className = "msg-role";
    roleEl.textContent = role;
    const textEl = document.createElement("div");
    textEl.textContent = content;
    item.appendChild(roleEl);
    item.appendChild(textEl);
    els.historyList.appendChild(item);
    els.historyList.scrollTop = els.historyList.scrollHeight;
  }

  async function loadAgents() {
    clearError();
    if (!state.accessToken) {
      updateButtons();
      return;
    }
    try {
      const resp = await apiFetch("/api/v1/agents?limit=100");
      if (!resp.ok) {
        throw new Error(`Failed to fetch agents (HTTP ${resp.status}).`);
      }
      const data = await resp.json();
      state.agents = data.items || [];
      els.agentSelect.innerHTML = "";

      if (state.agents.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No active agents — create one via /docs";
        els.agentSelect.appendChild(opt);
        els.agentMetaDisplay.textContent = "";
      } else {
        for (const agent of state.agents) {
          const opt = document.createElement("option");
          opt.value = agent.id;
          opt.textContent = `${agent.name} [${agent.model_profile || "custom"}] (${agent.stt_model} / ${agent.tts_runtime || "onnx"})`;
          els.agentSelect.appendChild(opt);
        }
        updateSelectedAgentMeta();
      }
      updateButtons();
    } catch (err) {
      showError(err.message);
    }
  }

  function updateProfileNote() {
    const selectedId = els.profileSelect.value;
    const spec = state.profiles.find((p) => p.id === selectedId);
    if (spec) {
      els.profileNoteDisplay.textContent = spec.notes || spec.description || "";
    } else if (selectedId === "custom") {
      els.profileNoteDisplay.textContent = "Custom agent parameter combination.";
    } else {
      els.profileNoteDisplay.textContent = "";
    }
  }

  async function loadModelProfiles() {
    if (!state.accessToken) return;
    try {
      const resp = await apiFetch("/api/v1/models");
      if (!resp.ok) return;
      const catalogue = await resp.json();
      state.profiles = catalogue.profiles || [];
      if (state.profiles.length > 0) {
        els.profileSelect.innerHTML = "";
        for (const prof of state.profiles) {
          const opt = document.createElement("option");
          opt.value = prof.id;
          opt.textContent = `${prof.display_name} — ${prof.stt_model} (b=${prof.stt_beam_size}) + ${prof.tts_runtime}`;
          els.profileSelect.appendChild(opt);
        }
        const customOpt = document.createElement("option");
        customOpt.value = "custom";
        customOpt.textContent = "Custom (agent-specific parameters)";
        customOpt.disabled = true;
        els.profileSelect.appendChild(customOpt);
        updateProfileNote();
      }
    } catch {
      // Keep fallback options
    }
  }

  function renderRagStatus(statusKind, label) {
    if (els.ragStatusText) {
      els.ragStatusText.dataset.status = statusKind;
      els.ragStatusText.textContent = label;
    }
    if (els.ragBadge) {
      const badgeStateMap = {
        disabled: "disconnected",
        idle: "listening",
        searching: "thinking",
        grounded: "connected",
        empty: "recording",
        failed: "error",
      };
      els.ragBadge.dataset.state = badgeStateMap[statusKind] || "disconnected";
      els.ragBadge.textContent = label;
    }
  }

  function renderKnowledgeSources(sources) {
    if (!els.knowledgeSourcesList) return;
    els.knowledgeSourcesList.innerHTML = "";
    if (!sources || sources.length === 0) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = "No retrieved knowledge sources for this turn.";
      els.knowledgeSourcesList.appendChild(empty);
      return;
    }
    for (const src of sources) {
      const card = document.createElement("div");
      card.className = "source-card";

      const hdr = document.createElement("div");
      hdr.className = "source-card-header";
      const docEl = document.createElement("span");
      let pageLabel = "";
      if (src.page_start != null) {
        pageLabel =
          src.page_end != null && src.page_end !== src.page_start
            ? ` (pp. ${src.page_start}-${src.page_end})`
            : ` (p. ${src.page_start})`;
      }
      docEl.textContent = `${src.document_name}${pageLabel}`;

      const scoreEl = document.createElement("span");
      scoreEl.className = "source-score";
      scoreEl.textContent =
        src.similarity_score != null ? `sim ${Number(src.similarity_score).toFixed(2)}` : "";

      hdr.appendChild(docEl);
      hdr.appendChild(scoreEl);
      card.appendChild(hdr);

      if (src.snippet) {
        const snip = document.createElement("div");
        snip.className = "source-snippet";
        snip.textContent = src.snippet;
        card.appendChild(snip);
      }
      els.knowledgeSourcesList.appendChild(card);
    }
  }

  function renderToolStatus(statusKind, label) {
    if (els.toolStatusText) {
      els.toolStatusText.dataset.status = statusKind;
      els.toolStatusText.textContent = label;
    }
    if (els.toolsBadge) {
      const badgeMap = {
        disabled: "disconnected",
        idle: "listening",
        searching: "thinking",
        grounded: "connected",
        empty: "recording",
        failed: "error",
      };
      els.toolsBadge.dataset.state = badgeMap[statusKind] || "disconnected";
      els.toolsBadge.textContent = label;
    }
  }

  async function submitConfirmationDecision(executionId, action, expectedHash, btnGroup) {
    clearError();
    if (!executionId || !state.accessToken) return;
    for (const b of btnGroup) b.disabled = true;
    try {
      const body = {};
      if (action === "confirm" && expectedHash) {
        body.expected_arguments_hash = expectedHash;
      }
      const resp = await apiFetch(`/api/v1/tool-executions/${executionId}/${action}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || `Confirmation ${action} failed (HTTP ${resp.status}).`);
      }
      if (data && data.status) {
        if (data.status === "succeeded") {
          renderToolStatus("grounded", `Tools: ${data.tool_name || "action"} succeeded`);
        } else if (data.status === "rejected" || data.status === "cancelled") {
          renderToolStatus("idle", `Tools: ${data.tool_name || "action"} ${data.status}`);
        } else {
          renderToolStatus("failed", `Tools: ${data.tool_name || "action"} ${data.status}`);
        }
      }
      if (state.sessionId) {
        await refreshSessionToolExecutions(state.sessionId);
      } else {
        renderToolExecutions([data]);
        renderPendingConfirmations([]);
      }
    } catch (err) {
      showError(err.message);
      for (const b of btnGroup) b.disabled = false;
    }
  }

  function renderPendingConfirmations(pendingList) {
    if (!els.pendingConfirmationsList) return;
    els.pendingConfirmationsList.innerHTML = "";
    if (!pendingList || pendingList.length === 0) return;
    renderToolStatus("empty", `Tools: ${pendingList.length} Awaiting Confirmation`);
    for (const item of pendingList) {
      const card = document.createElement("div");
      card.className = "confirm-card";
      const title = document.createElement("div");
      title.className = "confirm-card-title";
      title.textContent = `Confirmation Required: ${item.tool_name || "tool"}`;
      card.appendChild(title);

      const summary = document.createElement("div");
      summary.className = "source-snippet";
      summary.textContent = item.summary || "Confirm execution of this side-effecting tool.";
      card.appendChild(summary);

      const argsPre = document.createElement("pre");
      argsPre.className = "confirm-args";
      argsPre.textContent = JSON.stringify(item.arguments || {}, null, 2);
      card.appendChild(argsPre);

      const btnRow = document.createElement("div");
      btnRow.className = "btn-row";
      btnRow.style.marginBottom = "0";
      const confirmBtn = document.createElement("button");
      confirmBtn.className = "primary";
      confirmBtn.type = "button";
      confirmBtn.textContent = "Confirm Action";

      const rejectBtn = document.createElement("button");
      rejectBtn.className = "danger";
      rejectBtn.type = "button";
      rejectBtn.textContent = "Reject Action";

      const execId = item.execution_id || item.id;
      const hash = item.arguments_hash || null;
      confirmBtn.addEventListener("click", () =>
        submitConfirmationDecision(execId, "confirm", hash, [confirmBtn, rejectBtn])
      );
      rejectBtn.addEventListener("click", () =>
        submitConfirmationDecision(execId, "reject", hash, [confirmBtn, rejectBtn])
      );

      btnRow.appendChild(confirmBtn);
      btnRow.appendChild(rejectBtn);
      card.appendChild(btnRow);
      els.pendingConfirmationsList.appendChild(card);
    }
  }

  function renderToolExecutions(executions) {
    if (!els.toolExecutionsList) return;
    els.toolExecutionsList.innerHTML = "";
    if (!executions || executions.length === 0) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = "No tool calls executed yet.";
      els.toolExecutionsList.appendChild(empty);
      return;
    }
    for (const ex of executions) {
      const card = document.createElement("div");
      card.className = "source-card";
      const hdr = document.createElement("div");
      hdr.className = "source-card-header";
      const nameEl = document.createElement("span");
      const latTxt =
        ex.execution_duration_seconds != null
          ? ` (${Number(ex.execution_duration_seconds).toFixed(3)}s)`
          : "";
      nameEl.textContent = `${ex.tool_name || "tool"}${latTxt}`;

      const badge = document.createElement("span");
      badge.className = "tool-card-status";
      badge.dataset.status = ex.status || "requested";
      badge.textContent = ex.status || "requested";

      hdr.appendChild(nameEl);
      hdr.appendChild(badge);
      card.appendChild(hdr);

      const argsLine = document.createElement("div");
      argsLine.className = "source-snippet";
      argsLine.textContent = `Args: ${JSON.stringify(ex.arguments || {})}`;
      card.appendChild(argsLine);

      if (ex.result != null) {
        const resLine = document.createElement("div");
        resLine.className = "source-snippet";
        resLine.textContent = `Result: ${JSON.stringify(ex.result)}`;
        card.appendChild(resLine);
      } else if (ex.error_message) {
        const errLine = document.createElement("div");
        errLine.className = "source-snippet";
        errLine.textContent = `Error: ${ex.error_message}`;
        card.appendChild(errLine);
      }
      els.toolExecutionsList.appendChild(card);
    }
  }

  async function refreshSessionToolExecutions(sessionId) {
    if (!state.accessToken || !sessionId) return;
    try {
      const resp = await apiFetch(`/api/v1/sessions/${sessionId}/tool-executions?limit=25`);
      if (!resp.ok) return;
      const data = await resp.json();
      const items = data.items || [];
      renderToolExecutions(items);
      const pending = items
        .filter((ex) => ex.status === "awaiting_confirmation")
        .map((ex) => ({
          execution_id: ex.id,
          tool_id: ex.tool_id,
          tool_name: ex.tool_name,
          tool_call_id: ex.tool_call_id,
          arguments: ex.arguments,
          arguments_hash: ex.arguments_hash,
          summary: ex.confirmation_summary || `Confirm ${ex.tool_name}`,
          expires_at: ex.confirmation_expires_at,
        }));
      renderPendingConfirmations(pending);
    } catch {
      // Ignore transient errors
    }
  }

  async function loadAgentTools(agentId) {
    if (!els.attachedToolsList) return;
    if (!state.accessToken || !agentId) {
      els.attachedToolsList.textContent = "Select an agent to inspect attached tools.";
      return;
    }
    try {
      const resp = await apiFetch(`/api/v1/agents/${agentId}/tools`);
      if (!resp.ok) {
        els.attachedToolsList.textContent = "Unable to load attached tools.";
        return;
      }
      const data = await resp.json();
      const items = data.items || [];
      if (items.length === 0) {
        els.attachedToolsList.textContent = "Attached Tools: None (attach via /api/v1/agents/{id}/tools).";
      } else {
        const labels = items.map(
          (t) => `${t.name} [${t.risk_classification}${t.requires_confirmation ? ", confirm" : ""}]`
        );
        els.attachedToolsList.textContent = `Attached Tools (${items.length}): ${labels.join(", ")}`;
      }
    } catch {
      els.attachedToolsList.textContent = "Unable to inspect attached tools.";
    }
  }

  async function loadAgentKnowledgeBases(agentId) {
    if (!state.accessToken || !agentId) {
      els.attachedKbList.textContent = "Select an agent to inspect attached knowledge bases.";
      return;
    }
    try {
      const resp = await apiFetch(`/api/v1/agents/${agentId}/knowledge-bases`);
      if (!resp.ok) {
        els.attachedKbList.textContent = "Unable to load attached knowledge bases.";
        return;
      }
      const data = await resp.json();
      const items = data.items || [];
      if (items.length === 0) {
        els.attachedKbList.textContent = "Attached KBs: None (attach via /api/v1/agents/{id}/knowledge-bases).";
      } else {
        const labels = items.map((kb) => `${kb.name}${kb.is_active ? "" : " [inactive]"}`);
        els.attachedKbList.textContent = `Attached KBs (${items.length}): ${labels.join(", ")}`;
      }
    } catch {
      els.attachedKbList.textContent = "Unable to inspect attached knowledge bases.";
    }
  }

  async function applyAgentConfig() {
    clearError();
    const agentId = els.agentSelect.value;
    if (!agentId) return;
    const ragMode = els.ragPolicySelect ? els.ragPolicySelect.value : "disabled";
    const toolMode = els.toolPolicySelect ? els.toolPolicySelect.value : "disabled";
    const payload = {
      language: els.agentLangSelect.value,
      vocabulary_hints: els.vocabularyInput.value.trim() || null,
      rag_enabled: ragMode !== "disabled",
      tools_enabled: toolMode !== "disabled",
    };
    if (ragMode === "knowledge_only" || ragMode === "hybrid") {
      payload.knowledge_response_policy = ragMode;
    }
    if (toolMode !== "disabled") {
      payload.tool_execution_policy = toolMode;
    }
    const chosenProfile = els.profileSelect.value;
    if (chosenProfile && chosenProfile !== "custom") {
      payload.model_profile = chosenProfile;
    }
    try {
      const resp = await apiFetch(`/api/v1/agents/${agentId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data.detail || `Failed to update agent (HTTP ${resp.status}).`);
      }
      await loadAgents();
      els.agentSelect.value = agentId;
      updateSelectedAgentMeta();
    } catch (err) {
      showError(err.message);
    }
  }

  function updateSelectedAgentMeta() {
    const agent = state.agents.find((a) => a.id === els.agentSelect.value);
    if (!agent) {
      els.agentMetaDisplay.textContent = "";
      els.attachedKbList.textContent = "Select an agent to inspect attached knowledge bases.";
      renderRagStatus("disabled", "RAG: Disabled");
      return;
    }
    if (agent.model_profile && els.profileSelect.querySelector(`option[value="${agent.model_profile}"]`)) {
      els.profileSelect.value = agent.model_profile;
    }
    if (els.agentLangSelect.querySelector(`option[value="${agent.language}"]`)) {
      els.agentLangSelect.value = agent.language;
    }
    els.vocabularyInput.value = agent.vocabulary_hints || "";
    if (els.ragPolicySelect) {
      els.ragPolicySelect.value = agent.rag_enabled
        ? agent.knowledge_response_policy || "knowledge_only"
        : "disabled";
    }
    if (agent.rag_enabled) {
      renderRagStatus("idle", `RAG: Ready (${agent.knowledge_response_policy || "knowledge_only"})`);
    } else {
      renderRagStatus("disabled", "RAG: Disabled");
    }
    if (els.toolPolicySelect) {
      els.toolPolicySelect.value = agent.tools_enabled
        ? agent.tool_execution_policy || "confirm_side_effects"
        : "disabled";
    }
    if (agent.tools_enabled) {
      renderToolStatus("idle", `Tools: Ready (${agent.tool_execution_policy || "confirm_side_effects"})`);
    } else {
      renderToolStatus("disabled", "Tools: Disabled");
    }
    loadAgentKnowledgeBases(agent.id);
    loadAgentTools(agent.id);
    updateProfileNote();
    const ragText = agent.rag_enabled
      ? `RAG=${agent.knowledge_response_policy || "knowledge_only"} (k=${agent.retrieval_top_k || 3})`
      : "RAG=off";
    const toolText = agent.tools_enabled
      ? `Tools=${agent.tool_execution_policy || "confirm_side_effects"}`
      : "Tools=off";
    els.agentMetaDisplay.textContent =
      `Profile: ${agent.model_profile || "custom"} | LLM: ${agent.llm_model} | STT: ${agent.stt_model} (beam=${agent.stt_beam_size || 1}, ${agent.language}) | TTS: ${agent.tts_runtime || "onnx"} (${agent.voice}) | ${ragText} | ${toolText}`;
  }

  async function refreshSessionHistory(sessionId) {
    try {
      const resp = await apiFetch(`/api/v1/sessions/${sessionId}/messages?limit=200`);
      if (!resp.ok) return;
      const data = await resp.json();
      els.historyList.innerHTML = "";
      if (!data.items || data.items.length === 0) {
        const empty = document.createElement("div");
        empty.className = "history-empty";
        empty.textContent = "No messages yet. Connect WebSocket and start speaking.";
        els.historyList.appendChild(empty);
        return;
      }
      for (const msg of data.items) {
        appendHistoryMessage(msg.role, msg.content);
      }
    } catch {
      // Ignore transient history fetch errors
    }
  }

  async function startSession() {
    clearError();
    const agentId = els.agentSelect.value;
    if (!agentId) {
      showError("Please create and select an active agent first.");
      return;
    }

    try {
      const resp = await apiFetch("/api/v1/sessions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ agent_id: agentId }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `Failed to start session (HTTP ${resp.status}).`);
      }
      state.sessionId = data.id;
      els.sessionIdDisplay.textContent = data.id;
      els.liveTranscript.textContent = "—";
      els.liveAssistantText.textContent = "—";
      await refreshSessionHistory(data.id);
      await refreshSessionToolExecutions(data.id);
      updateButtons();
    } catch (err) {
      showError(err.message);
    }
  }

  async function endSession() {
    if (!state.sessionId) return;
    clearError();

    try {
      await stopMicrophone();
      stopPlayback();

      if (state.ws && state.wsConnected) {
        state.ws.send(JSON.stringify({ type: "end_session", status: "completed" }));
      } else {
        const resp = await apiFetch(`/api/v1/sessions/${state.sessionId}/end`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: "completed" }),
        });
        if (!resp.ok) {
          const data = await resp.json();
          throw new Error(data.detail || `Failed to end session (HTTP ${resp.status}).`);
        }
        state.sessionId = null;
        els.sessionIdDisplay.textContent = "Ended";
        setAssistantState("disconnected");
      }
    } catch (err) {
      showError(err.message);
    }
  }

  async function ensurePlaybackContext(sampleRate) {
    if (!state.playbackCtx || state.playbackCtx.state === "closed") {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      state.playbackCtx = new AudioCtx({ sampleRate });
    }
    if (state.playbackCtx.state === "suspended") {
      try {
        await state.playbackCtx.resume();
      } catch {
        // Ignore resume rejection if not yet in user gesture
      }
    }
    return state.playbackCtx;
  }

  function renderTurnTotal() {
    const serverTxt =
      state.lastServerTurnSec != null ? `${state.lastServerTurnSec.toFixed(2)}s` : "—";
    const clientTxt =
      state.lastClientTurnSec != null ? `${state.lastClientTurnSec.toFixed(2)}s` : "—";
    els.mTurnTotal.textContent = `${serverTxt} / ${clientTxt}`;
  }

  function resetTurnTimers() {
    state.activeTurnId = null;
    state.audioStartClientMs = null;
    state.firstPlaybackStarted = false;
    state.clientPlaybackLatencyMs = null;
    state.turnSpeechEndedMs = null;
    state.lastServerTurnSec = null;
    state.lastClientTurnSec = null;
  }

  function stopPlayback() {
    for (const src of state.activeSources) {
      try {
        src.onended = null;
        src.stop();
        src.disconnect();
      } catch {
        // Ignore already stopped sources
      }
    }
    state.activeSources.clear();
    state.nextPlayTime = 0;
    state.audioStreamEnded = false;
    state.playbackQueue = Promise.resolve();
  }

  function maybeNotifyPlaybackDone() {
    if (!state.audioStreamEnded || state.activeSources.size > 0) {
      return;
    }
    state.audioStreamEnded = false;

    if (state.turnSpeechEndedMs !== null) {
      state.lastClientTurnSec = Math.max(0, (performance.now() - state.turnSpeechEndedMs) / 1000);
      renderTurnTotal();
    }

    if (state.ws && state.wsConnected) {
      state.ws.send(JSON.stringify({ type: "playback_done", turn_id: state.activeTurnId }));
    }
  }

  function schedulePcm16Playback(arrayBuffer) {
    if (!arrayBuffer || arrayBuffer.byteLength < 2) return;
    state.playbackQueue = state.playbackQueue.then(async () => {
      const ctx = await ensurePlaybackContext(state.outputSampleRate);
      if (!ctx || ctx.state === "closed") return;

      const sampleCount = Math.floor(arrayBuffer.byteLength / 2);
      if (sampleCount <= 0) return;

      const pcm16 = new Int16Array(arrayBuffer, 0, sampleCount);
      const float32 = new Float32Array(sampleCount);
      for (let i = 0; i < sampleCount; i += 1) {
        float32[i] = pcm16[i] / 32768.0;
      }

      const audioBuffer = ctx.createBuffer(1, float32.length, state.outputSampleRate);
      audioBuffer.copyToChannel(float32, 0);

      const source = ctx.createBufferSource();
      source.buffer = audioBuffer;
      source.connect(ctx.destination);

      const startTime = Math.max(ctx.currentTime + 0.01, state.nextPlayTime);
      state.nextPlayTime = startTime + audioBuffer.duration;
      state.activeSources.add(source);

      if (!state.firstPlaybackStarted) {
        state.firstPlaybackStarted = true;
        const nowMs = performance.now();
        if (state.audioStartClientMs !== null) {
          state.clientPlaybackLatencyMs = Math.max(0, nowMs - state.audioStartClientMs);
          els.mPlaybackStart.textContent = `${state.clientPlaybackLatencyMs.toFixed(0)} ms`;
        }
        if (state.turnSpeechEndedMs !== null) {
          const speechToPlaySec = Math.max(0, (nowMs - state.turnSpeechEndedMs) / 1000);
          els.mSpeechToPlayback.textContent = `${speechToPlaySec.toFixed(2)}s`;
        }
      }

      source.onended = () => {
        state.activeSources.delete(source);
        try {
          source.disconnect();
        } catch {
          // Ignore disconnect error
        }
        maybeNotifyPlaybackDone();
      };
      source.start(startTime);
    });
  }

  async function connectWebSocket() {
    if (!state.sessionId) {
      showError("Start a session before connecting WebSocket.");
      return;
    }
    if (!state.accessToken) {
      showError("Sign in before connecting WebSocket.");
      return;
    }
    clearError();
    // Prepare playback AudioContext during user click to satisfy autoplay policy
    ensurePlaybackContext(state.outputSampleRate);

    setConnState("connecting");
    setAssistantState("connecting");
    state.wsConnectStartMs = performance.now();

    let ticket;
    try {
      const tokenResp = await apiFetch(`/api/v1/sessions/${state.sessionId}/token`, {
        method: "POST",
      });
      const tokenData = await tokenResp.json();
      if (!tokenResp.ok) {
        throw new Error(tokenData.detail || `Failed to obtain voice ticket (HTTP ${tokenResp.status}).`);
      }
      ticket = tokenData.ticket;
    } catch (err) {
      setConnState("disconnected");
      setAssistantState("disconnected");
      showError(err.message);
      return;
    }

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws/voice/${state.sessionId}`;

    const ws = new WebSocket(wsUrl);
    ws.binaryType = "arraybuffer";
    state.ws = ws;

    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "auth", ticket }));
    };

    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        schedulePcm16Playback(event.data);
        return;
      }

      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch {
        return;
      }

      switch (msg.type) {
        case "ready": {
          const elapsedMs = performance.now() - state.wsConnectStartMs;
          els.mWsConnect.textContent = `${elapsedMs.toFixed(0)} ms`;
          setConnState("connected");
          if (msg.output_audio_format && msg.output_audio_format.sample_rate) {
            state.outputSampleRate = msg.output_audio_format.sample_rate;
          }
          if (msg.rag) {
            if (msg.rag.rag_enabled) {
              renderRagStatus("idle", `RAG: Ready (${msg.rag.knowledge_response_policy || "knowledge_only"})`);
            } else {
              renderRagStatus("disabled", "RAG: Disabled");
            }
          }
          if (msg.tools) {
            if (msg.tools.tools_enabled) {
              renderToolStatus("idle", `Tools: Ready (${msg.tools.tool_execution_policy || "confirm_side_effects"})`);
            } else {
              renderToolStatus("disabled", "Tools: Disabled");
            }
          }
          refreshModelStatus().then((report) => {
            if (report && report.overall_status !== "ready" && !state.warmingModels) {
              warmupModels({ silent: true });
            }
          });
          break;
        }
        case "listening":
          setAssistantState("listening");
          break;
        case "speech_started":
          if (msg.turn_id) state.activeTurnId = msg.turn_id;
          setAssistantState("recording");
          break;
        case "speech_ended":
          resetTurnTimers();
          state.activeTurnId = msg.turn_id || null;
          state.turnSpeechEndedMs = performance.now();
          els.mStt.textContent = "—";
          els.mSttBreakdown.textContent = "—";
          els.mLlmTtft.textContent = "—";
          els.mLlmTotal.textContent = "—";
          els.mTtsQueue.textContent = "—";
          els.mTtsStandalone.textContent = "—";
          els.mTtfa.textContent = "—";
          els.mTtfSent.textContent = "—";
          els.mPlaybackStart.textContent = "—";
          els.mSpeechToPlayback.textContent = "—";
          els.mTurnTotal.textContent = "—";
          if (els.mRetrieval) els.mRetrieval.textContent = "—";
          if (els.mRagChunks) els.mRagChunks.textContent = "—";
          if (els.mToolLatency) els.mToolLatency.textContent = "—";
          if (els.mToolCounts) els.mToolCounts.textContent = "—";
          renderKnowledgeSources([]);
          renderPendingConfirmations([]);
          if (msg.audio_duration_seconds != null) {
            els.mAudioBuf.textContent = `${msg.audio_duration_seconds.toFixed(2)}s`;
          }
          if (msg.endpoint_detection_delay_ms != null) {
            els.mVadDelay.textContent = `${msg.endpoint_detection_delay_ms.toFixed(0)} ms`;
          }
          break;
        case "transcribing":
          setAssistantState("transcribing");
          els.liveTranscript.textContent = "Transcribing...";
          break;
        case "transcript":
          els.liveTranscript.textContent = msg.text;
          appendHistoryMessage("user", msg.text);
          if (msg.stt_latency_seconds != null) {
            els.mStt.textContent = `${msg.stt_latency_seconds.toFixed(2)}s`;
          }
          if (msg.stt_preprocess_seconds != null && msg.stt_infer_seconds != null) {
            els.mSttBreakdown.textContent = `${(msg.stt_preprocess_seconds * 1000).toFixed(1)}ms / ${msg.stt_infer_seconds.toFixed(2)}s`;
          }
          break;
        case "retrieval_started":
          renderRagStatus("searching", "RAG: Searching KB...");
          break;
        case "retrieval_completed":
          if (els.mRetrieval) {
            const qe = msg.query_embedding_latency_seconds != null ? `${(msg.query_embedding_latency_seconds * 1000).toFixed(0)}ms` : "—";
            const vs = msg.vector_search_latency_seconds != null ? `${(msg.vector_search_latency_seconds * 1000).toFixed(1)}ms` : "—";
            const tot = msg.total_retrieval_latency_seconds != null ? `${(msg.total_retrieval_latency_seconds * 1000).toFixed(0)}ms` : "—";
            els.mRetrieval.textContent = `${qe} / ${vs} / ${tot}`;
          }
          if (els.mRagChunks) {
            els.mRagChunks.textContent = `${msg.candidate_chunk_count ?? 0} -> ${msg.selected_chunk_count ?? 0} (${msg.retrieved_context_tokens ?? 0} tok)`;
          }
          if (msg.status === "retrieval_failed") {
            renderRagStatus("failed", `RAG: Error (${msg.error || "failed"})`);
          } else if (msg.grounded) {
            renderRagStatus("grounded", `RAG: Grounded (${msg.selected_chunk_count || 0} sources)`);
          } else if (msg.status === "no_relevant_knowledge" || msg.status === "skipped_no_knowledge_base") {
            renderRagStatus("empty", "RAG: No Relevant Knowledge");
          } else if (msg.status === "skipped_greeting") {
            renderRagStatus("idle", "RAG: Greeting Bypassed");
          } else {
            renderRagStatus("disabled", "RAG: Disabled");
          }
          break;
        case "knowledge_sources":
          renderKnowledgeSources(msg.sources || []);
          break;
        case "tool_call_requested":
          renderToolStatus("searching", `Tools: Requested ${msg.tool_name || ""}`.trim());
          break;
        case "tool_execution_started":
          renderToolStatus("searching", `Tools: Running ${msg.tool_name || ""}`.trim());
          break;
        case "tool_confirmation_required":
          renderPendingConfirmations([msg]);
          break;
        case "tool_execution_completed":
          renderToolStatus("grounded", `Tools: ${msg.tool_name || "tool"} succeeded`);
          break;
        case "tool_execution_failed":
        case "tool_execution_cancelled":
          renderToolStatus("failed", `Tools: ${msg.tool_name || "tool"} ${msg.status || "failed"}`);
          break;
        case "thinking":
          setAssistantState("thinking");
          els.liveAssistantText.textContent = "";
          break;
        case "assistant_text_delta":
          if (els.liveAssistantText.textContent === "—") {
            els.liveAssistantText.textContent = "";
          }
          els.liveAssistantText.textContent += msg.text;
          break;
        case "llm_done":
          if (msg.turn_id && state.activeTurnId && msg.turn_id !== state.activeTurnId) break;
          els.mLlmTtft.textContent = msg.llm_ttft_seconds != null ? `${Math.max(0, msg.llm_ttft_seconds).toFixed(2)}s` : "—";
          els.mLlmTotal.textContent = msg.llm_total_latency_seconds != null ? `${Math.max(0, msg.llm_total_latency_seconds).toFixed(2)}s` : "—";
          if (msg.sentence_buffer_delay_seconds != null) {
            els.mTtsQueue.textContent = `${Math.max(0, msg.sentence_buffer_delay_seconds).toFixed(2)}s / —`;
          }
          break;
        case "audio_start":
          if (msg.turn_id && state.activeTurnId && msg.turn_id !== state.activeTurnId) break;
          if (!state.activeTurnId && msg.turn_id) state.activeTurnId = msg.turn_id;
          setAssistantState("speaking");
          state.outputSampleRate = msg.sample_rate || 24000;
          state.audioStreamEnded = false;
          state.firstPlaybackStarted = false;
          state.audioStartClientMs = performance.now();
          if (msg.time_to_first_audio_seconds != null) {
            els.mTtfa.textContent = `${Math.max(0, msg.time_to_first_audio_seconds).toFixed(2)}s`;
          }
          if (msg.tts_first_chunk_seconds != null) {
            els.mTtsStandalone.textContent = `${Math.max(0, msg.tts_first_chunk_seconds).toFixed(2)}s / —`;
          }
          state.playbackQueue = state.playbackQueue.then(async () => {
            const ctx = await ensurePlaybackContext(state.outputSampleRate);
            if (ctx) {
              state.nextPlayTime = ctx.currentTime + 0.02;
            }
          });
          break;
        case "audio_first_sent":
          if (msg.turn_id && state.activeTurnId && msg.turn_id !== state.activeTurnId) break;
          if (msg.time_to_first_audio_sent_seconds != null) {
            els.mTtfSent.textContent = `${Math.max(0, msg.time_to_first_audio_sent_seconds).toFixed(2)}s`;
          }
          break;
        case "audio_end":
          if (msg.turn_id && state.activeTurnId && msg.turn_id !== state.activeTurnId) break;
          state.playbackQueue = state.playbackQueue.then(() => {
            state.audioStreamEnded = true;
            maybeNotifyPlaybackDone();
          });
          break;
        case "turn_completed":
          if (msg.turn_id && state.activeTurnId && msg.turn_id !== state.activeTurnId) break;
          if (msg.response) {
            els.liveAssistantText.textContent = msg.response;
            appendHistoryMessage("assistant", msg.response);
          }
          if (msg.metrics) {
            const m = msg.metrics;
            if (m.stt_preprocess_seconds != null && m.stt_infer_seconds != null) {
              els.mSttBreakdown.textContent = `${(m.stt_preprocess_seconds * 1000).toFixed(1)}ms / ${m.stt_infer_seconds.toFixed(2)}s`;
            }
            if (m.llm_ttft_seconds != null) {
              els.mLlmTtft.textContent = `${m.llm_ttft_seconds.toFixed(2)}s`;
            }
            if (m.llm_total_latency_seconds != null) {
              els.mLlmTotal.textContent = `${m.llm_total_latency_seconds.toFixed(2)}s`;
            }
            if (m.sentence_buffer_delay_seconds != null || m.tts_queue_wait_seconds != null) {
              const sb = m.sentence_buffer_delay_seconds != null ? `${m.sentence_buffer_delay_seconds.toFixed(2)}s` : "—";
              const tq = m.tts_queue_wait_seconds != null ? `${m.tts_queue_wait_seconds.toFixed(2)}s` : "—";
              els.mTtsQueue.textContent = `${sb} / ${tq}`;
            }
            if (m.tts_first_chunk_seconds != null || m.tts_total_latency_seconds != null) {
              const fc = m.tts_first_chunk_seconds != null ? `${m.tts_first_chunk_seconds.toFixed(2)}s` : "—";
              const tt = m.tts_total_latency_seconds != null ? `${m.tts_total_latency_seconds.toFixed(2)}s` : "—";
              els.mTtsStandalone.textContent = `${fc} / ${tt}`;
            }
            if (m.time_to_first_audio_seconds != null) {
              els.mTtfa.textContent = `${m.time_to_first_audio_seconds.toFixed(2)}s`;
            }
            if (m.time_to_first_audio_sent_seconds != null) {
              els.mTtfSent.textContent = `${m.time_to_first_audio_sent_seconds.toFixed(2)}s`;
            }
            if (m.turn_total_seconds != null) {
              state.lastServerTurnSec = m.turn_total_seconds;
              renderTurnTotal();
            }
            if (els.mToolLatency && m.agent_orchestration_latency_seconds != null) {
              const td = m.tool_decision_latency_seconds != null ? `${Number(m.tool_decision_latency_seconds).toFixed(2)}s` : "—";
              const te = m.tool_execution_latency_seconds != null ? `${Number(m.tool_execution_latency_seconds).toFixed(2)}s` : "—";
              const to = Number(m.agent_orchestration_latency_seconds).toFixed(2) + "s";
              els.mToolLatency.textContent = `${td} / ${te} / ${to}`;
            }
            if (els.mToolCounts && m.tool_calls_attempted != null) {
              els.mToolCounts.textContent = `${m.tool_calls_succeeded ?? 0} / ${m.tool_calls_failed ?? 0} / ${m.tool_confirmations_pending ?? 0}`;
            }
          }
          if (Array.isArray(msg.tool_executions)) {
            renderToolExecutions(msg.tool_executions);
          }
          if (Array.isArray(msg.pending_confirmations)) {
            renderPendingConfirmations(msg.pending_confirmations);
          }
          if (state.sessionId) {
            refreshSessionToolExecutions(state.sessionId);
          }
          refreshModelStatus();
          break;
        case "session_ended":
          state.sessionId = null;
          els.sessionIdDisplay.textContent = "Ended";
          break;
        case "error":
          showError(`[${msg.code}] ${msg.detail}`);
          if (!msg.recoverable || msg.code === "empty_transcription") {
            resetTurnTimers();
          }
          if (!msg.recoverable) {
            setAssistantState("error");
          }
          break;
        default:
          break;
      }
    };

    ws.onerror = () => {
      resetTurnTimers();
      showError("WebSocket connection error occurred.");
      setAssistantState("error");
    };

    ws.onclose = async () => {
      state.ws = null;
      resetTurnTimers();
      await stopMicrophone();
      stopPlayback();
      setConnState("disconnected");
      setAssistantState("disconnected");
    };
  }

  function disconnectWebSocket() {
    if (state.ws) {
      state.ws.close(1000);
    }
  }

  async function startMicrophone() {
    clearError();
    if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError(
        "Microphone capture requires a trusted HTTPS or localhost (127.0.0.1 / localhost) browser context."
      );
      return;
    }

    try {
      ensurePlaybackContext(state.outputSampleRate);

      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const captureCtx = new AudioCtx();
      await captureCtx.audioWorklet.addModule("/playground/static/audio-worklet.js");

      const sourceNode = captureCtx.createMediaStreamSource(stream);
      const workletNode = new AudioWorkletNode(captureCtx, "pcm16-capture-processor", {
        numberOfInputs: 1,
        numberOfOutputs: 0,
        channelCount: 1,
        processorOptions: {
          targetSampleRate: TARGET_INPUT_RATE,
          chunkSamples: 1024,
        },
      });

      workletNode.port.onmessage = (event) => {
        const payload = event.data;
        if (!payload) return;
        if (payload.rms != null) {
          drawVisualizer(payload.rms);
        }
        if (
          payload.type === "audio" &&
          payload.pcmBuffer &&
          state.ws &&
          state.wsConnected &&
          state.ws.readyState === WebSocket.OPEN &&
          state.ws.bufferedAmount < MAX_WS_BUFFERED_BYTES
        ) {
          state.ws.send(payload.pcmBuffer);
        }
      };

      sourceNode.connect(workletNode);

      state.mediaStream = stream;
      state.captureCtx = captureCtx;
      state.sourceNode = sourceNode;
      state.workletNode = workletNode;
      state.micActive = true;

      els.micRateDisplay.textContent = `${captureCtx.sampleRate} Hz`;
      setAssistantState(state.assistantState);
    } catch (err) {
      await stopMicrophone();
      showError(`Microphone access failed: ${err.message}`);
    }
  }

  async function stopMicrophone() {
    state.micActive = false;
    if (state.workletNode) {
      try {
        state.workletNode.port.onmessage = null;
        state.workletNode.disconnect();
      } catch {
        // Ignore
      }
      state.workletNode = null;
    }
    if (state.sourceNode) {
      try {
        state.sourceNode.disconnect();
      } catch {
        // Ignore
      }
      state.sourceNode = null;
    }
    if (state.mediaStream) {
      for (const track of state.mediaStream.getTracks()) {
        track.stop();
      }
      state.mediaStream = null;
    }
    if (state.captureCtx) {
      try {
        await state.captureCtx.close();
      } catch {
        // Ignore
      }
      state.captureCtx = null;
    }
    els.micRateDisplay.textContent = "—";
    drawVisualizer(0);
    updateButtons();
  }

  // Event listeners
  els.loginBtn.addEventListener("click", login);
  els.logoutBtn.addEventListener("click", logout);
  els.loginPassword.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      login();
    }
  });
  els.dismissErrorBtn.addEventListener("click", clearError);
  els.agentSelect.addEventListener("change", updateSelectedAgentMeta);
  els.profileSelect.addEventListener("change", updateProfileNote);
  els.applyAgentConfigBtn.addEventListener("click", applyAgentConfig);
  els.refreshAgentsBtn.addEventListener("click", async () => {
    await loadModelProfiles();
    await loadAgents();
  });
  els.startSessionBtn.addEventListener("click", startSession);
  els.endSessionBtn.addEventListener("click", endSession);
  els.connectWsBtn.addEventListener("click", connectWebSocket);
  els.disconnectWsBtn.addEventListener("click", disconnectWebSocket);
  els.startMicBtn.addEventListener("click", startMicrophone);
  els.warmupModelsBtn.addEventListener("click", () => warmupModels({ silent: false }));
  els.refreshModelsBtn.addEventListener("click", refreshModelStatus);
  els.stopMicBtn.addEventListener("click", async () => {
    await stopMicrophone();
    stopPlayback();
    if (state.ws && state.wsConnected) {
      state.ws.send(JSON.stringify({ type: "stop" }));
    }
  });

  window.addEventListener("beforeunload", () => {
    stopMicrophone();
    stopPlayback();
    if (state.ws) {
      state.ws.close(1000);
    }
  });

  drawVisualizer(0);
  (async () => {
    const ok = await tryRefreshAccessToken();
    if (ok) {
      await loadModelProfiles();
      await loadAgents();
      await refreshModelStatus();
    } else {
      updateButtons();
    }
  })();
})();
