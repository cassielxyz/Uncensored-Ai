"""Interactive inline notebook panel (Chatbot, API Key Manager, Gateway/Harness) for Kaggle, Colab, and Jupyter."""

from __future__ import annotations

import html
import http.client
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

from src.auth.security import AuthService
from src.common.config import CassielConfig
from src.database.db import DatabaseManager
from src.inference.backend import GenerationParams, InferenceBackend


SHADCN_WIDGET_CSS = """
<style>
.cassiel-widgets-scope .p-TabBar-tab,
.cassiel-widgets-scope .lm-TabBar-tab {
  min-width: 150px !important;
  max-width: none !important;
  width: auto !important;
  padding: 6px 16px !important;
  background: #111114 !important;
  color: #a1a1aa !important;
  border: 1px solid #27272a !important;
  font-family: Inter, system-ui, sans-serif !important;
  font-size: 13px !important;
}
.cassiel-widgets-scope .p-TabBar-tab.p-mod-current,
.cassiel-widgets-scope .lm-TabBar-tab.lm-mod-current {
  background: #18181b !important;
  color: #fafafa !important;
  border-top: 2px solid #38bdf8 !important;
}
.cassiel-widgets-scope .widget-tab-contents {
  background: #09090b !important;
  border: 1px solid #27272a !important;
  border-radius: 0 0 8px 8px !important;
  padding: 16px !important;
}
.cassiel-widgets-scope .widget-button {
  border-radius: 6px !important;
  font-family: Inter, system-ui, sans-serif !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  box-shadow: none !important;
  border: 1px solid #27272a !important;
  background: #18181b !important;
  color: #fafafa !important;
}
.cassiel-widgets-scope .widget-button.mod-primary,
.cassiel-widgets-scope .widget-button.mod-info {
  background: #38bdf8 !important;
  color: #09090b !important;
  border-color: #38bdf8 !important;
  font-weight: 600 !important;
}
.cassiel-widgets-scope .widget-button.mod-danger {
  background: rgba(239, 68, 68, 0.14) !important;
  color: #f87171 !important;
  border-color: rgba(239, 68, 68, 0.35) !important;
}
.cassiel-widgets-scope .widget-text input,
.cassiel-widgets-scope .widget-textarea textarea {
  background: #0c0c0f !important;
  color: #fafafa !important;
  border: 1px solid #27272a !important;
  border-radius: 6px !important;
  padding: 6px 10px !important;
}
.cassiel-widgets-scope .widget-label {
  color: #d4d4d8 !important;
  font-size: 13px !important;
}
</style>
"""


def is_batch_execution() -> bool:
    """Return True when running inside non-interactive Kaggle Batch commit."""
    return os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").lower() == "batch"


def render_static_summary_html(
    base_url: str,
    public_url: Optional[str],
    model_id: str,
    resolved_repo: str,
    admin_password_hint: str,
    keys: List[Dict[str, Any]],
    environment: str = "local",
    session_api_key_hint: Optional[str] = None,
    context_limit: int = 8192,
    max_output_tokens: int = 4096,
    max_model_context: int = 40960,
) -> str:
    """Build clean shadcn dark card including full DeepSeek Harness configuration details."""
    is_remote = environment in {"kaggle", "colab"}
    if public_url:
        external_v1 = f"{public_url}/v1"
        dashboard_url = public_url
        external_badge = "<span style='color:#34d399;font-size:12px;'>Public HTTPS active</span>"
    elif is_remote:
        external_v1 = "Tunnel offline — external desktop apps cannot reach 127.0.0.1"
        dashboard_url = base_url
        external_badge = "<span style='color:#fbbf24;font-size:12px;'>Local-only mode</span>"
    else:
        external_v1 = f"{base_url}/v1"
        dashboard_url = base_url
        external_badge = "<span style='color:#34d399;font-size:12px;'>Localhost active</span>"

    api_key_display = session_api_key_hint or "Generate in API Keys tab below (sk-cassiel-...)"

    rows_html = "".join(
        f"<tr>"
        f"<td style='padding:7px 10px;border-bottom:1px solid #27272a;'>{html.escape(str(k['key_name']))}</td>"
        f"<td style='padding:7px 10px;border-bottom:1px solid #27272a;font-family:monospace;'>{html.escape(str(k['key_prefix']))}</td>"
        f"<td style='padding:7px 10px;border-bottom:1px solid #27272a;'>{html.escape(str(k['status']))}</td>"
        f"<td style='padding:7px 10px;border-bottom:1px solid #27272a;'>{int(k.get('total_requests', 0))}</td>"
        f"</tr>"
        for k in keys
    ) or "<tr><td colspan='4' style='padding:10px;color:#a1a1aa;'>No API keys issued yet.</td></tr>"

    return f"""
    <div style="background:#09090b;color:#fafafa;border:1px solid #27272a;border-radius:10px;padding:18px;font-family:Inter,system-ui,sans-serif;max-width:960px;">
      <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #27272a;padding-bottom:12px;margin-bottom:14px;">
        <div>
          <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#38bdf8;margin-right:8px;"></span>
          <strong style="font-size:15px;">Cassiel Local AI</strong>
          <span style="color:#a1a1aa;font-size:12.5px;margin-left:8px;">Notebook Control Plane</span>
        </div>
        <span style="font-size:12px;padding:2px 10px;border-radius:999px;background:rgba(56,189,248,0.12);color:#7dd3fc;border:1px solid rgba(56,189,248,0.32);">
          {html.escape(model_id)}
        </span>
      </div>

      <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-bottom:12px;font-size:13px;">
        <div style="background:#0c0c0f;border:1px solid #27272a;border-radius:8px;padding:12px;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <span style="color:#a1a1aa;font-size:12px;">Web Dashboard URL</span>
            {external_badge}
          </div>
          <div style="margin-top:6px;">
            <a href="{html.escape(dashboard_url)}" target="_blank" style="font-family:monospace;color:#7dd3fc;word-break:break-all;text-decoration:none;">{html.escape(dashboard_url)}</a>
          </div>
          <div style="margin-top:6px;color:#a1a1aa;font-size:12px;">
            Admin Password: <code style="color:#fafafa;background:#18181b;padding:2px 6px;border-radius:4px;">{html.escape(admin_password_hint)}</code>
          </div>
        </div>
        <div style="background:#0c0c0f;border:1px solid #27272a;border-radius:8px;padding:12px;">
          <div style="color:#a1a1aa;font-size:12px;">Loaded Model Repository</div>
          <div style="font-family:monospace;margin-top:6px;color:#e4e4e7;">{html.escape(resolved_repo)}</div>
          <div style="margin-top:6px;color:#a1a1aa;font-size:12px;">
            Active Context Limit: <code style="color:#fafafa;">{int(context_limit)}</code> · Arch Max: <code style="color:#fafafa;">{int(max_model_context)}</code>
          </div>
        </div>
      </div>

      <!-- DeepSeek Harness Complete Setup Table -->
      <div style="background:#0c0c0f;border:1px solid rgba(56,189,248,0.32);border-radius:8px;padding:12px;margin-bottom:12px;font-size:13px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <strong style="font-size:13px;color:#fafafa;">DeepSeek Harness Configuration (Settings → Models → Add custom provider)</strong>
          <span style="font-size:11.5px;color:#7dd3fc;">Copy values below</span>
        </div>
        <table style="width:100%;border-collapse:collapse;font-size:12.5px;text-align:left;">
          <tbody>
            <tr>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;color:#a1a1aa;width:220px;">Provider ID</td>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;font-family:monospace;color:#fafafa;">cassiel-local</td>
            </tr>
            <tr>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;color:#a1a1aa;">Display name</td>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;font-family:monospace;color:#fafafa;">Cassiel Local AI</td>
            </tr>
            <tr>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;color:#a1a1aa;">Base URL</td>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;font-family:monospace;color:#7dd3fc;word-break:break-all;">{html.escape(external_v1)}</td>
            </tr>
            <tr>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;color:#a1a1aa;">API protocol</td>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;font-family:monospace;color:#fafafa;">OpenAI Chat Completions (openai-completions)</td>
            </tr>
            <tr>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;color:#a1a1aa;">API key (shown once)</td>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;font-family:monospace;color:#34d399;word-break:break-all;user-select:all;">{html.escape(api_key_display)}</td>
            </tr>
            <tr>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;color:#a1a1aa;">Model ID</td>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;font-family:monospace;color:#fafafa;">{html.escape(model_id)}</td>
            </tr>
            <tr>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;color:#a1a1aa;">Context window (recommended)</td>
              <td style="padding:6px 10px;border-bottom:1px solid #27272a;font-family:monospace;color:#fafafa;">{int(context_limit)} <span style="color:#a1a1aa;font-family:Inter,sans-serif;">(model max {int(max_model_context)})</span></td>
            </tr>
            <tr>
              <td style="padding:6px 10px;color:#a1a1aa;">Max output tokens (recommended)</td>
              <td style="padding:6px 10px;font-family:monospace;color:#fafafa;">{int(max_output_tokens)}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div style="background:#0c0c0f;border:1px solid #27272a;border-radius:8px;padding:12px;font-size:13px;">
        <div style="color:#a1a1aa;font-size:12px;margin-bottom:8px;">Issued API Keys (Hashed in SQLite)</div>
        <table style="width:100%;border-collapse:collapse;font-size:12.5px;text-align:left;">
          <thead><tr style="background:#18181b;">
            <th style="padding:7px 10px;color:#a1a1aa;border-bottom:1px solid #27272a;">Name</th>
            <th style="padding:7px 10px;color:#a1a1aa;border-bottom:1px solid #27272a;">Prefix</th>
            <th style="padding:7px 10px;color:#a1a1aa;border-bottom:1px solid #27272a;">Status</th>
            <th style="padding:7px 10px;color:#a1a1aa;border-bottom:1px solid #27272a;">Requests</th>
          </tr></thead>
          <tbody>{rows_html}</tbody>
        </table>
      </div>
    </div>
    """


def launch_notebook_panel(
    app: Any,
    backend: InferenceBackend,
    db: DatabaseManager,
    auth: AuthService,
    config: CassielConfig,
    base_url: str,
    admin_password: str = "",
    embed_colab_iframe: bool = True,
    auto_start_tunnel: bool = True,
) -> None:
    """
    Display the shadcn Control Plane card (with full DeepSeek Harness settings),
    inline Colab Web Dashboard iframe (when on Colab), and interactive
    AI Chat + API Keys + Gateway/Harness tabs at the bottom of the notebook.
    """
    from IPython.display import HTML, display
    from src.runtime.environment import evaluate_tunnel_policy

    model_st = backend.status()
    batch_mode = is_batch_execution()
    if auto_start_tunnel and not batch_mode:
        permitted, _note = evaluate_tunnel_policy(app.state.paths.env_name)
        if permitted and not app.state.tunnel.status().online:
            app.state.tunnel.start(wait_seconds=20.0)

    # In interactive mode only, mint a ready-to-use session API key once if none exists in memory
    session_key_hint: Optional[str] = None
    if not batch_mode:
        if not getattr(app.state, "interactive_session_key", None):
            issued = auth.create_api_key("deepseek-harness-session")
            app.state.interactive_session_key = issued["api_key"]
        session_key_hint = app.state.interactive_session_key
    else:
        session_key_hint = "(masked in batch logs)"

    tunnel_st = app.state.tunnel.status()
    pw_hint = "(masked in batch logs)" if batch_mode else (admin_password or "(existing DB password)")
    saved_settings = db.get_all_settings()
    active_ctx = int(saved_settings.get("context_limit", config.context_limit))
    rec_out_tokens = min(4096, max(512, active_ctx // 2))

    display(
        HTML(
            render_static_summary_html(
                base_url=base_url,
                public_url=tunnel_st.public_url,
                model_id=model_st.public_model_id,
                resolved_repo=model_st.resolved_repo_id,
                admin_password_hint=pw_hint,
                keys=db.list_api_keys(),
                environment=app.state.paths.env_name,
                session_api_key_hint=session_key_hint,
                context_limit=active_ctx,
                max_output_tokens=rec_out_tokens,
                max_model_context=model_st.max_context_length,
            )
        )
    )

    if batch_mode:
        print("Batch execution detected: skipping blocking interactive widgets.")
        return

    # On Google Colab interactive sessions, embed the full shadcn Web Dashboard inline
    if embed_colab_iframe:
        try:
            from google.colab import output as colab_output  # type: ignore

            colab_output.serve_kernel_port_as_iframe(config.port, height=840)
        except Exception:
            pass

    try:
        import ipywidgets as widgets
    except ImportError:
        print("ipywidgets not installed; use the embedded Web Dashboard above.")
        return

    display(HTML(SHADCN_WIDGET_CSS))
    chat_history: List[Dict[str, str]] = []

    # --- Tab 1: AI Chat ---
    chat_output = widgets.Output(
        layout=widgets.Layout(
            border="1px solid #27272a",
            padding="12px",
            height="320px",
            overflow_y="auto",
        )
    )
    system_box = widgets.Text(
        value="You are Cassiel, a concise senior software engineer.",
        description="System:",
        layout=widgets.Layout(width="100%"),
    )
    temp_slider = widgets.FloatSlider(value=0.6, min=0.0, max=1.5, step=0.05, description="Temp:")
    max_tok_input = widgets.IntText(value=512, description="Max tokens:", layout=widgets.Layout(width="200px"))
    thinking_chk = widgets.Checkbox(value=False, description="Thinking trace")
    prompt_box = widgets.Textarea(
        placeholder="Ask Cassiel to write code, debug architecture, or reason step-by-step...",
        layout=widgets.Layout(width="100%", height="84px"),
    )
    send_btn = widgets.Button(
        description="Send Message",
        button_style="info",
        layout=widgets.Layout(width="160px", height="36px"),
    )
    stop_btn = widgets.Button(
        description="Stop",
        button_style="danger",
        disabled=True,
        layout=widgets.Layout(width="90px", height="36px"),
    )
    clear_btn = widgets.Button(
        description="Clear Chat",
        layout=widgets.Layout(width="130px", height="36px"),
    )

    ui_lock = threading.Lock()
    gen_state: Dict[str, Any] = {
        "cancel": threading.Event(),
        "conn": None,
        "running": False,
    }

    def _render_chat() -> None:
        with ui_lock:
            with chat_output:
                chat_output.clear_output(wait=True)
                if not chat_history:
                    display(
                        HTML(
                            "<div style='border:1px dashed #27272a;border-radius:8px;padding:24px;text-align:center;color:#a1a1aa;font-size:13px;'>"
                            "No messages yet. Enter a prompt below and click Send Message."
                            "</div>"
                        )
                    )
                    return
                blocks = []
                for msg in chat_history:
                    is_user = msg["role"] == "user"
                    bg = "#141922" if is_user else "#18181b"
                    border = "rgba(56,189,248,0.32)" if is_user else "#27272a"
                    label = "You" if is_user else "Cassiel"
                    color = "#7dd3fc" if is_user else "#fafafa"
                    body = html.escape(msg["content"]).replace("\n", "<br/>")
                    blocks.append(
                        f"<div style='background:{bg};border:1px solid {border};border-radius:8px;padding:10px 12px;margin-bottom:8px;'>"
                        f"<div style='font-size:11.5px;font-weight:600;color:{color};margin-bottom:4px;'>{label}</div>"
                        f"<div style='font-size:13.5px;font-family:Inter,system-ui,sans-serif;color:#fafafa;'>{body}</div>"
                        f"</div>"
                    )
                display(HTML("".join(blocks)))

    def _stream_worker(
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        enable_thinking: bool,
        assistant_msg: Dict[str, str],
        cancel_ev: threading.Event,
    ) -> None:
        reply_chunks: List[str] = []
        last_paint = time.monotonic()
        conn: Optional[http.client.HTTPConnection] = None
        try:
            admin_token = auth.issue_admin_token(ttl_seconds=3600)
            payload = json.dumps(
                {
                    "model": backend.status().public_model_id,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "enable_thinking": enable_thinking,
                    "stream": True,
                }
            ).encode("utf-8")
            used_http = False
            try:
                conn = http.client.HTTPConnection("127.0.0.1", int(config.port), timeout=300)
                gen_state["conn"] = conn
                conn.request(
                    "POST",
                    "/api/admin/chat/stream",
                    body=payload,
                    headers={
                        "Content-Type": "application/json",
                        "Cookie": f"cassiel_admin_session={admin_token}",
                    },
                )
                resp = conn.getresponse()
                used_http = True
                if resp.status >= 400:
                    err_body = resp.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"HTTP {resp.status}: {err_body[:300]}")
                while not cancel_ev.is_set():
                    raw_line = resp.fp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    event = json.loads(data_str)
                    if "error" in event:
                        err = event["error"]
                        msg_txt = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                        raise RuntimeError(msg_txt)
                    delta = event.get("delta") or ""
                    if delta:
                        reply_chunks.append(delta)
                        now = time.monotonic()
                        if now - last_paint >= 0.25:
                            assistant_msg["content"] = "".join(reply_chunks)
                            _render_chat()
                            last_paint = now
            except (ConnectionRefusedError, OSError):
                if used_http or cancel_ev.is_set():
                    raise
                params = GenerationParams(
                    temperature=temperature,
                    max_new_tokens=max_tokens,
                    enable_thinking=enable_thinking,
                )
                for chunk in backend.stream_generate(messages, params):
                    if cancel_ev.is_set():
                        break
                    if chunk.delta_text:
                        reply_chunks.append(chunk.delta_text)
                        now = time.monotonic()
                        if now - last_paint >= 0.25:
                            assistant_msg["content"] = "".join(reply_chunks)
                            _render_chat()
                            last_paint = now

            text_out = "".join(reply_chunks)
            if cancel_ev.is_set():
                assistant_msg["content"] = f"{text_out}\n\n[Generation stopped]" if text_out else "[Generation stopped]"
            else:
                assistant_msg["content"] = text_out or "[Empty response]"
        except Exception as exc:
            if cancel_ev.is_set():
                partial = "".join(reply_chunks)
                assistant_msg["content"] = f"{partial}\n\n[Generation stopped]" if partial else "[Generation stopped]"
            else:
                assistant_msg["content"] = f"[Generation error: {exc}]"
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            gen_state["conn"] = None
            gen_state["running"] = False
            send_btn.description = "Send Message"
            send_btn.disabled = False
            stop_btn.disabled = True
            _render_chat()

    def _on_send(_btn: Any) -> None:
        if gen_state["running"]:
            return
        text = prompt_box.value.strip()
        if not text:
            return
        cancel_ev = threading.Event()
        gen_state["cancel"] = cancel_ev
        gen_state["running"] = True
        send_btn.disabled = True
        send_btn.description = "Generating..."
        stop_btn.disabled = False

        chat_history.append({"role": "user", "content": text})
        assistant_msg = {"role": "assistant", "content": "Generating response..."}
        chat_history.append(assistant_msg)
        prompt_box.value = ""
        _render_chat()

        messages = [{"role": "system", "content": system_box.value.strip()}] + chat_history[:-1]
        worker = threading.Thread(
            target=_stream_worker,
            args=(
                messages,
                max(16, int(max_tok_input.value)),
                float(temp_slider.value),
                bool(thinking_chk.value),
                assistant_msg,
                cancel_ev,
            ),
            daemon=True,
        )
        worker.start()

    def _on_stop(_btn: Any) -> None:
        gen_state["cancel"].set()
        conn = gen_state.get("conn")
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def _on_clear(_btn: Any) -> None:
        if gen_state["running"]:
            _on_stop(_btn)
        chat_history.clear()
        _render_chat()

    send_btn.on_click(_on_send)
    stop_btn.on_click(_on_stop)
    clear_btn.on_click(_on_clear)
    _render_chat()

    chat_tab = widgets.VBox(
        [
            system_box,
            widgets.HBox([temp_slider, max_tok_input, thinking_chk], layout=widgets.Layout(gap="12px")),
            chat_output,
            prompt_box,
            widgets.HBox([send_btn, stop_btn, clear_btn], layout=widgets.Layout(gap="8px")),
        ],
        layout=widgets.Layout(gap="10px"),
    )

    # --- Tab 2: API Keys ---
    key_name_in = widgets.Text(value="deepseek-harness", description="Key Name:", layout=widgets.Layout(width="320px"))
    key_exp_in = widgets.IntText(value=30, description="Expiry days:", layout=widgets.Layout(width="220px"))
    key_req_lim = widgets.IntText(value=0, description="Req limit:", layout=widgets.Layout(width="220px"))
    key_tok_lim = widgets.IntText(value=0, description="Tok limit:", layout=widgets.Layout(width="220px"))
    mint_btn = widgets.Button(
        description="Generate API Key",
        button_style="info",
        layout=widgets.Layout(width="180px", height="36px"),
    )
    revoke_id_in = widgets.IntText(value=0, description="Key ID:", layout=widgets.Layout(width="220px"))
    revoke_btn = widgets.Button(
        description="Revoke Key",
        button_style="danger",
        layout=widgets.Layout(width="140px", height="36px"),
    )
    keys_out = widgets.Output()

    def _refresh_keys(new_plaintext: Optional[str] = None) -> None:
        with keys_out:
            keys_out.clear_output(wait=True)
            if new_plaintext:
                display(
                    HTML(
                        f"<div style='background:rgba(56,189,248,0.12);border:1px solid rgba(56,189,248,0.35);border-radius:8px;padding:12px;margin-bottom:10px;'>"
                        f"<div style='font-size:12.5px;font-weight:600;color:#fafafa;margin-bottom:4px;'>New API Key (copy once — never stored in plaintext):</div>"
                        f"<code style='user-select:all;font-size:13px;color:#7dd3fc;'>{html.escape(new_plaintext)}</code>"
                        f"</div>"
                    )
                )
            all_keys = db.list_api_keys()
            rows = "".join(
                f"<tr>"
                f"<td style='padding:7px 10px;border-bottom:1px solid #27272a;'>{k['id']}</td>"
                f"<td style='padding:7px 10px;border-bottom:1px solid #27272a;'>{html.escape(k['key_name'])}</td>"
                f"<td style='padding:7px 10px;border-bottom:1px solid #27272a;font-family:monospace;'>{html.escape(k['key_prefix'])}</td>"
                f"<td style='padding:7px 10px;border-bottom:1px solid #27272a;'>{html.escape(k['status'])}</td>"
                f"<td style='padding:7px 10px;border-bottom:1px solid #27272a;'>{k['total_requests']}</td>"
                f"<td style='padding:7px 10px;border-bottom:1px solid #27272a;'>{k['total_tokens']}</td>"
                f"</tr>"
                for k in all_keys
            ) or "<tr><td colspan='6' style='padding:10px;color:#a1a1aa;'>No keys issued yet.</td></tr>"
            display(
                HTML(
                    f"<table style='width:100%;border-collapse:collapse;font-size:12.5px;text-align:left;border:1px solid #27272a;'>"
                    f"<thead><tr style='background:#18181b;color:#a1a1aa;'>"
                    f"<th style='padding:7px 10px;border-bottom:1px solid #27272a;'>ID</th>"
                    f"<th style='padding:7px 10px;border-bottom:1px solid #27272a;'>Name</th>"
                    f"<th style='padding:7px 10px;border-bottom:1px solid #27272a;'>Prefix</th>"
                    f"<th style='padding:7px 10px;border-bottom:1px solid #27272a;'>Status</th>"
                    f"<th style='padding:7px 10px;border-bottom:1px solid #27272a;'>Requests</th>"
                    f"<th style='padding:7px 10px;border-bottom:1px solid #27272a;'>Tokens</th>"
                    f"</tr></thead><tbody>{rows}</tbody></table>"
                )
            )

    def _on_mint(_btn: Any) -> None:
        name = key_name_in.value.strip() or "cassiel-client"
        exp = int(key_exp_in.value) if int(key_exp_in.value) > 0 else None
        req_lim = int(key_req_lim.value) if int(key_req_lim.value) > 0 else None
        tok_lim = int(key_tok_lim.value) if int(key_tok_lim.value) > 0 else None
        issued = auth.create_api_key(
            key_name=name,
            expires_in_days=exp,
            request_limit=req_lim,
            token_limit=tok_lim,
        )
        _refresh_keys(new_plaintext=issued["api_key"])

    def _on_revoke(_btn: Any) -> None:
        kid = int(revoke_id_in.value)
        if kid > 0:
            db.revoke_api_key(kid)
        _refresh_keys()

    mint_btn.on_click(_on_mint)
    revoke_btn.on_click(_on_revoke)
    _refresh_keys()

    keys_tab = widgets.VBox(
        [
            widgets.HBox([key_name_in, key_exp_in], layout=widgets.Layout(gap="10px")),
            widgets.HBox([key_req_lim, key_tok_lim, mint_btn], layout=widgets.Layout(gap="10px")),
            widgets.HBox([revoke_id_in, revoke_btn], layout=widgets.Layout(gap="10px")),
            keys_out,
        ],
        layout=widgets.Layout(gap="10px"),
    )

    # --- Tab 3: Gateway & Harness ---
    start_tun_btn = widgets.Button(
        description="Start Quick Tunnel",
        button_style="info",
        layout=widgets.Layout(width="180px", height="36px"),
    )
    stop_tun_btn = widgets.Button(
        description="Stop Tunnel",
        layout=widgets.Layout(width="140px", height="36px"),
    )
    gw_out = widgets.Output()

    def _refresh_gw() -> None:
        with gw_out:
            gw_out.clear_output(wait=True)
            tun = app.state.tunnel.status()
            env_name = app.state.paths.env_name
            is_remote = env_name in {"kaggle", "colab"}
            external_url = tun.public_url or (
                "https://START-TUNNEL-FIRST.trycloudflare.com" if is_remote else base_url
            )
            warning_html = ""
            if is_remote and not tun.public_url:
                warning_html = (
                    "<div style='background:rgba(251,191,36,0.12);border:1px solid rgba(251,191,36,0.35);"
                    "border-radius:8px;padding:10px 12px;margin-bottom:10px;color:#fbbf24;font-size:12.5px;'>"
                    "<strong>Why 127.0.0.1:8000 fails in DeepSeek Harness on your PC:</strong> "
                    "127.0.0.1 only works inside this remote container. Desktop apps need an active HTTPS tunnel URL "
                    "(enabled automatically on Kaggle Interactive, or on paid Colab plans)."
                    "</div>"
                )
            dsh = json.dumps(
                {
                    "id": "cassiel-local",
                    "name": "Cassiel Local AI",
                    "protocol": "openai-completions",
                    "baseUrl": f"{external_url}/v1",
                    "apiKey": session_key_hint or "sk-cassiel-YOUR-GENERATED-KEY",
                    "contextWindow": active_ctx,
                    "maxOutputTokens": rec_out_tokens,
                    "models": [{"id": model_st.public_model_id, "name": "Qwen3 8B Abliterated"}],
                },
                indent=2,
            )
            display(
                HTML(
                    f"{warning_html}"
                    f"<div style='font-size:13px;color:#e4e4e7;'>"
                    f"<p style='margin:0 0 6px;'><strong>Tunnel Policy:</strong> {html.escape(tun.policy_note)}</p>"
                    f"<p style='margin:0 0 6px;'><strong>External Base URL:</strong> <code>{html.escape(external_url)}/v1</code></p>"
                    f"<pre style='background:#060608;border:1px solid #27272a;color:#e4e4e7;padding:12px;border-radius:8px;overflow-x:auto;'>{html.escape(dsh)}</pre>"
                    f"</div>"
                )
            )

    def _on_start_tun(_btn: Any) -> None:
        if app.state.paths.env_name == "kaggle":
            os.environ["CASSIEL_ALLOW_TUNNEL"] = "1"
        app.state.tunnel.start(wait_seconds=20.0)
        _refresh_gw()

    def _on_stop_tun(_btn: Any) -> None:
        app.state.tunnel.stop()
        _refresh_gw()

    start_tun_btn.on_click(_on_start_tun)
    stop_tun_btn.on_click(_on_stop_tun)
    _refresh_gw()

    gw_tab = widgets.VBox(
        [widgets.HBox([start_tun_btn, stop_tun_btn], layout=widgets.Layout(gap="10px")), gw_out],
        layout=widgets.Layout(gap="10px"),
    )

    tabs = widgets.Tab(children=[chat_tab, keys_tab, gw_tab])
    tabs.set_title(0, "AI Chat")
    tabs.set_title(1, "API Keys")
    tabs.set_title(2, "Gateway & Harness")
    tabs.add_class("cassiel-widgets-scope")
    display(tabs)
