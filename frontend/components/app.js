(function () {
  "use strict";

  const state = {
    adminToken: sessionStorage.getItem("cassiel_admin_token") || "",
    overview: null,
    activePage: "overview",
    sessions: JSON.parse(localStorage.getItem("cassiel_sessions") || "[]"),
    activeSessionId: null,
    abortController: null,
    streaming: false,
  };

  const PAGE_TITLES = {
    overview: "Overview",
    playground: "AI Playground",
    keys: "API Key Management",
    docs: "API & DeepSeek Harness",
    analytics: "Analytics",
    settings: "Settings & Diagnostics",
  };

  function $(id) {
    return document.getElementById(id);
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message) {
    const el = $("toast");
    el.textContent = message;
    el.hidden = false;
    clearTimeout(el._timer);
    el._timer = setTimeout(() => {
      el.hidden = true;
    }, 2600);
  }

  async function copyToClipboard(text, label) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
        showToast(label || "Copied");
        return;
      }
    } catch (_e) {}
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
      showToast(label || "Copied");
    } catch (_e2) {
      showToast("Copy failed — select and copy manually");
    }
  }

  async function apiFetch(url, options) {
    const opts = Object.assign({ headers: {} }, options || {});
    if (state.adminToken) {
      opts.headers["X-Cassiel-Admin-Token"] = state.adminToken;
    }
    const resp = await fetch(url, opts);
    if (resp.status === 401) {
      handleUnauthorized();
      throw new Error("Administrator session expired.");
    }
    return resp;
  }

  async function readErrorMessage(resp, fallback) {
    try {
      const body = await resp.json();
      return (body && body.error && body.error.message) || (body && body.detail && body.detail.error && body.detail.error.message) || fallback;
    } catch (_e) {
      return fallback;
    }
  }

  function handleUnauthorized() {
    state.adminToken = "";
    sessionStorage.removeItem("cassiel_admin_token");
    $("app-shell").hidden = true;
    $("auth-gate").hidden = false;
  }

  function formatNumber(n) {
    return new Intl.NumberFormat().format(Number(n || 0));
  }

  function formatUtc(iso) {
    if (!iso) return "—";
    try {
      return new Intl.DateTimeFormat(undefined, {
        month: "short",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      }).format(new Date(iso));
    } catch (_e) {
      return iso;
    }
  }

  function renderMessageMarkdown(text) {
    const container = document.createElement("div");
    const raw = String(text || "");

    let thinkText = "";
    let bodyText = raw;
    const thinkMatch = raw.match(/<think>([\s\S]*?)<\/think>/);
    if (thinkMatch) {
      thinkText = thinkMatch[1].trim();
      bodyText = raw.replace(thinkMatch[0], "").trim();
    } else if (raw.startsWith("<think>")) {
      thinkText = raw.slice(7).trim();
      bodyText = "";
    }

    if (thinkText) {
      const details = document.createElement("details");
      details.className = "trace-box";
      const summary = document.createElement("summary");
      summary.textContent = "Reasoning Trace";
      summary.style.cursor = "pointer";
      summary.style.fontWeight = "500";
      const pre = document.createElement("pre");
      pre.style.whiteSpace = "pre-wrap";
      pre.style.margin = "6px 0 0";
      pre.textContent = thinkText;
      details.appendChild(summary);
      details.appendChild(pre);
      container.appendChild(details);
    }

    const parts = bodyText.split(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g);
    for (let i = 0; i < parts.length; i += 3) {
      const prose = parts[i];
      if (prose) {
        const lines = prose.split("\n");
        lines.forEach((line) => {
          const p = document.createElement("div");
          p.style.marginBottom = line.trim() === "" ? "8px" : "4px";
          const segs = line.split(/(`[^`]+`)/g);
          segs.forEach((seg) => {
            if (seg.startsWith("`") && seg.endsWith("`") && seg.length >= 2) {
              const codeEl = document.createElement("code");
              codeEl.className = "mono";
              codeEl.style.background = "var(--background)";
              codeEl.style.border = "1px solid var(--border)";
              codeEl.style.padding = "1px 5px";
              codeEl.style.borderRadius = "4px";
              codeEl.textContent = seg.slice(1, -1);
              p.appendChild(codeEl);
            } else {
              p.appendChild(document.createTextNode(seg));
            }
          });
          container.appendChild(p);
        });
      }

      if (i + 2 < parts.length) {
        const lang = parts[i + 1] || "code";
        const codeContent = parts[i + 2];
        const block = document.createElement("div");
        block.className = "code-block";
        block.style.margin = "8px 0";

        const hdr = document.createElement("div");
        hdr.className = "code-block-header";
        const langSpan = document.createElement("span");
        langSpan.textContent = lang;
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "btn btn-sm";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", () => copyToClipboard(codeContent, "Code copied"));
        hdr.appendChild(langSpan);
        hdr.appendChild(copyBtn);

        const pre = document.createElement("pre");
        pre.textContent = codeContent;

        block.appendChild(hdr);
        block.appendChild(pre);
        container.appendChild(block);
      }
    }
    return container;
  }

  function switchPage(page) {
    state.activePage = page;
    document.querySelectorAll("[data-section]").forEach((sec) => {
      sec.hidden = sec.getAttribute("data-section") !== page;
    });
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      const active = btn.getAttribute("data-page") === page;
      btn.setAttribute("aria-current", active ? "page" : "false");
    });
    $("page-heading").textContent = PAGE_TITLES[page] || "Overview";
    $("sidebar").classList.remove("open");
    $("mobile-menu-btn").setAttribute("aria-expanded", "false");

    if (page === "keys") loadKeys();
    if (page === "analytics") loadAnalytics();
    if (page === "settings") loadSettings();
  }

  async function refreshOverview() {
    const resp = await apiFetch("/api/admin/overview");
    if (!resp.ok) return;
    const data = await resp.json();
    state.overview = data;

    const m = data.model;
    const rt = data.runtime;
    const an = data.analytics;
    const tun = data.tunnel;

    $("env-badge").textContent = rt.environment;
    $("model-status-pill").textContent = m.loaded ? `Loaded · ${m.public_model_id}` : "Model unloaded";
    $("model-status-pill").className = `badge ${m.loaded ? "badge-success" : "badge-warning"}`;

    $("tunnel-status-pill").textContent = tun.online ? "Tunnel online" : "Tunnel offline";
    $("tunnel-status-pill").className = `badge ${tun.online ? "badge-sky" : ""}`;

    $("ov-model-state").textContent = m.loaded ? "Loaded" : "Standby";
    $("ov-model-repo").textContent = m.resolved_repo_id + (m.fallback_used ? " (v2 fallback)" : "");

    if (rt.gpus && rt.gpus.length > 0) {
      const totalGb = (rt.total_vram_mb / 1024).toFixed(1);
      $("ov-gpu-summary").textContent = `${rt.gpu_count} × GPU · ${totalGb} GB`;
      $("ov-gpu-detail").textContent = rt.gpus.map((g) => `${g.name} (${g.free_vram_mb}/${g.total_vram_mb} MB)`).join(" · ");
    } else {
      $("ov-gpu-summary").textContent = "CPU Mode";
      $("ov-gpu-detail").textContent = `CUDA unavailable · PyTorch ${rt.pytorch_version}`;
    }

    $("ov-ram-summary").textContent = `${rt.ram_available_gb} / ${rt.ram_total_gb} GiB`;
    $("ov-disk-detail").textContent = `Disk ${rt.disk_free_gb} / ${rt.disk_total_gb} GiB free`;

    $("ov-total-requests").textContent = formatNumber(an.total_requests);
    $("ov-req-breakdown").textContent = `${formatNumber(an.successful_requests)} ok · ${formatNumber(an.failed_requests)} failed`;
    $("ov-total-tokens").textContent = formatNumber(an.total_tokens);
    $("ov-token-split").textContent = `${formatNumber(an.prompt_tokens)} prompt · ${formatNumber(an.completion_tokens)} completion`;
    $("ov-active-keys").textContent = formatNumber(an.active_api_keys);
    $("ov-avg-latency").textContent = `${an.avg_response_time_ms} ms`;
    $("ov-uptime").textContent = `Uptime ${data.uptime_seconds}s`;
    $("ov-base-url").textContent = data.public_base_url || data.base_url;

    const sel = $("pg-model-select");
    sel.innerHTML = "";
    const opt = document.createElement("option");
    opt.value = m.public_model_id;
    opt.textContent = m.public_model_id;
    sel.appendChild(opt);

    const body = $("ov-recent-body");
    body.innerHTML = "";
    const rows = an.recent_requests || [];
    $("ov-recent-count").textContent = `${rows.length} entries`;
    if (rows.length === 0) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="7" style="color:var(--muted-foreground); text-align:center; padding:20px;">No API requests recorded yet.</td>`;
      body.appendChild(tr);
    } else {
      rows.forEach((r) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td class="tabular">${escapeHtml(formatUtc(r.created_at))}</td>
          <td class="mono">${escapeHtml(r.key_name || "Playground")}</td>
          <td class="mono">${escapeHtml(r.endpoint)}</td>
          <td class="mono">${escapeHtml(r.model)}</td>
          <td class="tabular">${formatNumber(r.total_tokens)}</td>
          <td class="tabular">${Number(r.response_time_ms).toFixed(1)} ms</td>
          <td><span class="badge ${r.status_code < 400 ? "badge-success" : "badge-destructive"}">${r.status_code}</span></td>
        `;
        body.appendChild(tr);
      });
    }

    const isRemoteWithoutTunnel = (rt.environment === "kaggle" || rt.environment === "colab") && !tun.public_url;
    $("remote-url-warning").hidden = !isRemoteWithoutTunnel;

    const externalHost = tun.public_url || (isRemoteWithoutTunnel ? "https://YOUR-TUNNEL-URL.trycloudflare.com" : data.base_url);
    updateDocsSnippets(externalHost, m.public_model_id);
    updateTunnelUI(tun);
    $("set-diagnostics-json").textContent = JSON.stringify({ model: m, runtime: rt, tunnel: tun }, null, 2);
  }

  function updateDocsSnippets(baseUrl, modelId) {
    const v1 = `${baseUrl}/v1`;
    $("doc-base-v1").textContent = v1;
    $("doc-model-id").textContent = modelId;

    $("snippet-dsh").textContent = JSON.stringify(
      {
        id: "cassiel-local",
        name: "Cassiel Local AI",
        protocol: "openai-completions",
        baseUrl: v1,
        apiKey: "sk-cassiel-YOUR-GENERATED-KEY",
        models: [{ id: modelId, name: "Qwen3 8B Abliterated" }],
      },
      null,
      2
    );

    $("snippet-python").textContent = `from openai import OpenAI

client = OpenAI(
    api_key="sk-cassiel-YOUR-GENERATED-KEY",
    base_url="${v1}",
)

stream = client.chat.completions.create(
    model="${modelId}",
    messages=[{"role": "user", "content": "Write a Python file manager."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)`;

    $("snippet-js").textContent = `const resp = await fetch("${v1}/chat/completions", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "Authorization": "Bearer sk-cassiel-YOUR-GENERATED-KEY"
  },
  body: JSON.stringify({
    model: "${modelId}",
    stream: true,
    messages: [{ role: "user", content: "Explain FastAPI SSE streaming." }]
  })
});
const reader = resp.body.getReader();
const decoder = new TextDecoder();
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  console.log(decoder.decode(value));
}`;

    $("snippet-curl").textContent = `curl -sS "${v1}/chat/completions" \\
  -H "Authorization: Bearer sk-cassiel-YOUR-GENERATED-KEY" \\
  -H "Content-Type: application/json" \\
  -d '{"model":"${modelId}","messages":[{"role":"user","content":"Hello"}]}'`;

    $("snippet-clients").textContent = `# Cline / Roo Code / Continue / OpenCode
Provider Type: OpenAI Compatible
Base URL: ${v1}
API Key: sk-cassiel-YOUR-GENERATED-KEY
Model ID: ${modelId}`;
  }

  function updateTunnelUI(tun) {
    $("set-tunnel-badge").textContent = tun.online ? "Online" : "Offline";
    $("set-tunnel-badge").className = `badge ${tun.online ? "badge-sky" : ""}`;
    $("set-tunnel-note").textContent = tun.policy_note || "";
    $("set-tunnel-url").textContent = tun.public_url || "No active public tunnel URL";
    $("tunnel-start-btn").disabled = !tun.permitted || tun.online;
    $("tunnel-stop-btn").disabled = !tun.online;
    $("tunnel-copy-btn").disabled = !tun.public_url;
  }

  function saveSessions() {
    localStorage.setItem("cassiel_sessions", JSON.stringify(state.sessions.slice(0, 30)));
  }

  function ensureActiveSession() {
    if (!state.activeSessionId || !state.sessions.find((s) => s.id === state.activeSessionId)) {
      if (state.sessions.length === 0) {
        const s = { id: `sess_${Date.now()}`, title: "New Conversation", messages: [] };
        state.sessions.unshift(s);
      }
      state.activeSessionId = state.sessions[0].id;
      saveSessions();
    }
    return state.sessions.find((s) => s.id === state.activeSessionId);
  }

  function buildMessageRow(msg) {
    const isUser = msg.role === "user";
    const row = document.createElement("article");
    row.className = `message-row ${isUser ? "align-end" : "align-start"}`;

    const avatar = document.createElement("div");
    avatar.className = "avatar-circle";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = isUser ? "Y" : "C";

    const col = document.createElement("div");
    col.className = "message-content-col";

    const hdr = document.createElement("div");
    hdr.className = "message-header";
    const roleSpan = document.createElement("strong");
    roleSpan.textContent = isUser ? "You" : "Cassiel";
    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "btn btn-sm";
    copyBtn.style.height = "24px";
    copyBtn.style.padding = "0 8px";
    copyBtn.textContent = "Copy";
    copyBtn.addEventListener("click", () => copyToClipboard(msg.content, "Message copied"));
    hdr.appendChild(roleSpan);
    hdr.appendChild(copyBtn);

    const bubble = document.createElement("div");
    bubble.className = `bubble ${isUser ? "user-bubble" : ""}`;
    bubble.appendChild(renderMessageMarkdown(msg.content));

    col.appendChild(hdr);
    col.appendChild(bubble);
    row.appendChild(avatar);
    row.appendChild(col);
    return { row, bubble };
  }

  function renderPlayground() {
    const active = ensureActiveSession();
    const list = $("session-list");
    list.innerHTML = "";
    state.sessions.forEach((sess) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `session-item ${sess.id === active.id ? "active" : ""}`;
      btn.textContent = sess.title || "Conversation";
      btn.addEventListener("click", () => {
        state.activeSessionId = sess.id;
        renderPlayground();
      });
      list.appendChild(btn);
    });

    const msgBox = $("chat-messages");
    msgBox.innerHTML = "";
    if (active.messages.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = "Start a conversation below to test streaming inference, thinking traces, and code blocks.";
      msgBox.appendChild(empty);
      return null;
    }

    let lastBubble = null;
    active.messages.forEach((msg) => {
      const { row, bubble } = buildMessageRow(msg);
      msgBox.appendChild(row);
      lastBubble = bubble;
    });
    msgBox.scrollTop = msgBox.scrollHeight;
    return lastBubble;
  }

  async function runPlaygroundGeneration(session) {
    if (state.streaming) return;
    state.streaming = true;
    state.abortController = new AbortController();
    $("stop-gen-btn").hidden = false;
    $("send-chat-btn").disabled = true;

    const assistantMsg = { role: "assistant", content: "Generating…" };
    session.messages.push(assistantMsg);
    const activeBubble = renderPlayground();
    assistantMsg.content = "";

    let rafPending = false;
    const scheduleBubblePaint = () => {
      if (!activeBubble || rafPending) return;
      rafPending = true;
      requestAnimationFrame(() => {
        rafPending = false;
        activeBubble.textContent = assistantMsg.content || "Generating…";
        const msgBox = $("chat-messages");
        msgBox.scrollTop = msgBox.scrollHeight;
      });
    };

    try {
      const payload = {
        model: $("pg-model-select").value || "qwen3-8b-abliterated",
        messages: session.messages.slice(0, -1).map((m) => ({ role: m.role, content: m.content })),
        temperature: Number($("pg-temp-input").value || 0.6),
        max_tokens: Number($("pg-max-tokens-input").value || 1024),
        enable_thinking: $("pg-thinking-toggle").checked,
        stream: true,
      };
      const resp = await apiFetch("/api/admin/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: state.abortController.signal,
      });
      if (!resp.ok || !resp.body) {
        throw new Error(`HTTP ${resp.status}`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const raw = line.slice(6).trim();
          if (raw === "[DONE]") break;
          try {
            const parsed = JSON.parse(raw);
            if (parsed.delta) {
              assistantMsg.content += parsed.delta;
              scheduleBubblePaint();
            } else if (parsed.error) {
              assistantMsg.content += `\n\n[Error: ${parsed.error}]`;
              scheduleBubblePaint();
            }
          } catch (_e) {}
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        assistantMsg.content += "\n\n[Generation stopped]";
      } else {
        assistantMsg.content += `\n\n[Error: ${err.message}]`;
      }
    } finally {
      state.streaming = false;
      state.abortController = null;
      $("stop-gen-btn").hidden = true;
      $("send-chat-btn").disabled = false;
      saveSessions();
      renderPlayground();
      refreshOverview();
    }
  }

  async function loadKeys() {
    const resp = await apiFetch("/api/admin/keys");
    if (!resp.ok) return;
    const data = await resp.json();
    const tbody = $("keys-table-body");
    tbody.innerHTML = "";
    const keys = data.keys || [];
    if (keys.length === 0) {
      const tr = document.createElement("tr");
      tr.innerHTML = `<td colspan="8" style="color:var(--muted-foreground); text-align:center; padding:20px;">No API keys generated yet.</td>`;
      tbody.appendChild(tr);
      return;
    }
    keys.forEach((k) => {
      const tr = document.createElement("tr");
      const statusCls = k.status === "active" ? "badge-success" : k.status === "revoked" ? "badge-destructive" : "badge-warning";
      tr.innerHTML = `
        <td>${escapeHtml(k.key_name)}</td>
        <td class="mono" translate="no">${escapeHtml(k.key_prefix)}</td>
        <td><span class="badge ${statusCls}">${escapeHtml(k.status)}</span></td>
        <td class="tabular">${formatNumber(k.total_requests)}</td>
        <td class="tabular">${formatNumber(k.total_tokens)}</td>
        <td class="tabular">${escapeHtml(formatUtc(k.last_used_at))}</td>
        <td class="tabular">${escapeHtml(formatUtc(k.expires_at))}</td>
        <td class="row-wrap"></td>
      `;
      const actionsCell = tr.lastElementChild;
      if (k.status === "active") {
        const revBtn = document.createElement("button");
        revBtn.type = "button";
        revBtn.className = "btn btn-sm";
        revBtn.textContent = "Revoke";
        revBtn.addEventListener("click", async () => {
          const r = await apiFetch(`/api/admin/keys/${k.id}/revoke`, { method: "POST" });
          showToast(r.ok ? `Revoked ${k.key_name}` : await readErrorMessage(r, "Revoke failed"));
          loadKeys();
          refreshOverview();
        });
        actionsCell.appendChild(revBtn);
      }
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn btn-destructive btn-sm";
      delBtn.textContent = "Delete";
      delBtn.addEventListener("click", async () => {
        if (!window.confirm(`Permanently delete API key "${k.key_name}"?`)) return;
        const r = await apiFetch(`/api/admin/keys/${k.id}`, { method: "DELETE" });
        showToast(r.ok ? `Deleted ${k.key_name}` : await readErrorMessage(r, "Delete failed"));
        loadKeys();
        refreshOverview();
      });
      actionsCell.appendChild(delBtn);
      tbody.appendChild(tr);
    });
  }

  async function loadAnalytics() {
    const resp = await apiFetch("/api/admin/analytics");
    if (!resp.ok) return;
    const data = await resp.json();
    $("an-total-req").textContent = formatNumber(data.total_requests);
    $("an-total-tok").textContent = formatNumber(data.total_tokens);
    $("an-avg-lat").textContent = `${data.avg_response_time_ms} ms`;
    $("an-err-rate").textContent = `${data.error_rate_pct}%`;

    const perKeyBody = $("an-per-key-body");
    perKeyBody.innerHTML = "";
    (data.per_key_usage || []).forEach((k) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${escapeHtml(k.key_name)}</td>
        <td class="mono" translate="no">${escapeHtml(k.key_prefix)}</td>
        <td><span class="badge">${escapeHtml(k.status)}</span></td>
        <td class="tabular">${formatNumber(k.requests)}</td>
        <td class="tabular">${formatNumber(k.tokens)}</td>
        <td class="tabular">${Number(k.avg_latency_ms || 0).toFixed(1)} ms</td>
        <td class="tabular">${formatNumber(k.errors)}</td>
      `;
      perKeyBody.appendChild(tr);
    });

    const histBody = $("an-history-body");
    histBody.innerHTML = "";
    (data.recent_requests || []).forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="tabular">${escapeHtml(formatUtc(r.created_at))}</td>
        <td class="mono">${escapeHtml(r.key_name || "Playground")}</td>
        <td class="mono">${escapeHtml(r.endpoint)}</td>
        <td class="tabular">${formatNumber(r.prompt_tokens)}</td>
        <td class="tabular">${formatNumber(r.completion_tokens)}</td>
        <td class="tabular">${formatNumber(r.total_tokens)}</td>
        <td class="tabular">${Number(r.response_time_ms).toFixed(1)} ms</td>
        <td><span class="badge ${r.status_code < 400 ? "badge-success" : "badge-destructive"}">${r.status_code}</span></td>
      `;
      histBody.appendChild(tr);
    });
  }

  async function loadSettings() {
    const resp = await apiFetch("/api/admin/settings");
    if (!resp.ok) return;
    const s = await resp.json();
    $("set-temp").value = s.default_temperature;
    $("set-top-p").value = s.default_top_p;
    $("set-top-k").value = s.default_top_k;
    $("set-max-tok").value = s.default_max_tokens;
    $("set-rep-pen").value = s.default_repetition_penalty;
    $("set-ctx-limit").value = s.context_limit;
    $("set-rpm").value = s.default_rate_limit_rpm;
    $("set-thinking").checked = Boolean(s.enable_thinking_default);
  }

  async function boot() {
    document.querySelectorAll(".nav-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchPage(btn.getAttribute("data-page")));
    });

    $("mobile-menu-btn").addEventListener("click", () => {
      const open = $("sidebar").classList.toggle("open");
      $("mobile-menu-btn").setAttribute("aria-expanded", open ? "true" : "false");
    });

    $("login-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      $("login-error").hidden = true;
      const password = $("admin-password-input").value;
      const resp = await fetch("/api/admin/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
      if (!resp.ok) {
        $("login-error").textContent = await readErrorMessage(resp, "Invalid administrator password.");
        $("login-error").hidden = false;
        return;
      }
      const data = await resp.json();
      state.adminToken = data.admin_token || "";
      sessionStorage.setItem("cassiel_admin_token", state.adminToken);
      $("admin-password-input").value = "";
      $("auth-gate").hidden = true;
      $("app-shell").hidden = false;
      renderPlayground();
      await refreshOverview();
    });

    $("logout-btn").addEventListener("click", async () => {
      await fetch("/api/admin/auth/logout", {
        method: "POST",
        headers: state.adminToken ? { "X-Cassiel-Admin-Token": state.adminToken } : {},
      });
      handleUnauthorized();
    });

    $("refresh-btn").addEventListener("click", async () => {
      await refreshOverview();
      showToast("Telemetry refreshed");
    });

    $("copy-base-url-btn").addEventListener("click", () => {
      if (state.overview) {
        copyToClipboard(state.overview.public_base_url || state.overview.base_url, "URL copied");
      }
    });

    $("load-model-btn").addEventListener("click", async () => {
      $("load-model-btn").disabled = true;
      $("load-model-btn").textContent = "Loading…";
      try {
        await apiFetch("/api/admin/model/load", { method: "POST" });
        await refreshOverview();
        showToast("Model loaded");
      } finally {
        $("load-model-btn").disabled = false;
        $("load-model-btn").textContent = "Load Model";
      }
    });

    $("new-chat-btn").addEventListener("click", () => {
      const s = { id: `sess_${Date.now()}`, title: "New Conversation", messages: [] };
      state.sessions.unshift(s);
      state.activeSessionId = s.id;
      saveSessions();
      renderPlayground();
    });

    $("clear-chat-btn").addEventListener("click", () => {
      const s = ensureActiveSession();
      s.messages = [];
      s.title = "New Conversation";
      saveSessions();
      renderPlayground();
    });

    $("chat-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("chat-form").requestSubmit();
      }
    });

    $("chat-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = $("chat-input").value.trim();
      if (!text || state.streaming) return;
      const sess = ensureActiveSession();
      if (sess.messages.length === 0) {
        sess.title = text.slice(0, 36);
      }
      sess.messages.push({ role: "user", content: text });
      $("chat-input").value = "";
      saveSessions();
      await runPlaygroundGeneration(sess);
    });

    $("regenerate-btn").addEventListener("click", async () => {
      if (state.streaming) return;
      const sess = ensureActiveSession();
      if (sess.messages.length === 0) return;
      if (sess.messages[sess.messages.length - 1].role === "assistant") {
        sess.messages.pop();
      }
      if (sess.messages.length > 0 && sess.messages[sess.messages.length - 1].role === "user") {
        await runPlaygroundGeneration(sess);
      }
    });

    $("stop-gen-btn").addEventListener("click", () => {
      if (state.abortController) {
        state.abortController.abort();
      }
    });

    $("create-key-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        key_name: $("key-name-input").value.trim(),
        expires_in_days: $("key-expiry-input").value ? Number($("key-expiry-input").value) : null,
        request_limit: $("key-req-limit-input").value ? Number($("key-req-limit-input").value) : null,
        token_limit: $("key-tok-limit-input").value ? Number($("key-tok-limit-input").value) : null,
      };
      const resp = await apiFetch("/api/admin/keys", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (resp.ok) {
        const created = await resp.json();
        $("new-key-value").textContent = created.api_key;
        $("new-key-banner").hidden = false;
        $("create-key-form").reset();
        loadKeys();
        refreshOverview();
      } else {
        showToast(await readErrorMessage(resp, "Failed to create API key"));
      }
    });

    $("copy-new-key-btn").addEventListener("click", () => {
      copyToClipboard($("new-key-value").textContent, "API key copied");
    });

    $("dismiss-new-key-btn").addEventListener("click", () => {
      $("new-key-value").textContent = "";
      $("new-key-banner").hidden = true;
    });

    document.querySelectorAll(".copy-snippet-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = $(btn.getAttribute("data-target"));
        if (target) copyToClipboard(target.textContent, "Copied to clipboard");
      });
    });

    $("settings-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        default_temperature: Number($("set-temp").value),
        default_top_p: Number($("set-top-p").value),
        default_top_k: Number($("set-top-k").value),
        default_max_tokens: Number($("set-max-tok").value),
        default_repetition_penalty: Number($("set-rep-pen").value),
        context_limit: Number($("set-ctx-limit").value),
        default_rate_limit_rpm: Number($("set-rpm").value),
        enable_thinking_default: $("set-thinking").checked,
      };
      const resp = await apiFetch("/api/admin/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      showToast(resp.ok ? "Settings saved" : await readErrorMessage(resp, "Failed to save settings"));
    });

    $("password-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const resp = await apiFetch("/api/admin/auth/password", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          current_password: $("cur-admin-pw").value,
          new_password: $("new-admin-pw").value,
        }),
      });
      if (resp.ok) {
        $("password-form").reset();
        showToast("Administrator password updated");
      } else {
        showToast(await readErrorMessage(resp, "Password update failed"));
      }
    });

    $("tunnel-start-btn").addEventListener("click", async () => {
      const resp = await apiFetch("/api/admin/tunnel/start", { method: "POST" });
      if (resp.ok) {
        const tun = await resp.json();
        updateTunnelUI(tun);
        refreshOverview();
        showToast(tun.online ? "Tunnel started" : (tun.last_error || "Tunnel unavailable"));
      }
    });

    $("tunnel-stop-btn").addEventListener("click", async () => {
      const resp = await apiFetch("/api/admin/tunnel/stop", { method: "POST" });
      if (resp.ok) {
        updateTunnelUI(await resp.json());
        refreshOverview();
        showToast("Tunnel stopped");
      }
    });

    $("tunnel-copy-btn").addEventListener("click", () => {
      const url = $("set-tunnel-url").textContent;
      if (url && url.startsWith("http")) {
        copyToClipboard(url, "Tunnel URL copied");
      }
    });

    const stResp = await fetch("/api/admin/auth/status", {
      headers: state.adminToken ? { "X-Cassiel-Admin-Token": state.adminToken } : {},
    });
    const st = await stResp.json();
    if (st.authenticated) {
      $("auth-gate").hidden = true;
      $("app-shell").hidden = false;
      renderPlayground();
      await refreshOverview();
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
