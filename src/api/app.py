"""FastAPI gateway implementing OpenAI-compatible endpoints and Cassiel Admin Dashboard API."""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Any, AsyncIterator, Dict, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from src.api.ui_loader import load_frontend_asset
from src.auth.security import AuthService
from src.common.config import CassielConfig, RuntimePaths, resolve_runtime_paths
from src.common.schemas import (
    AdminLoginRequest,
    AdminPasswordSetupRequest,
    ChatCompletionRequest,
    CreateApiKeyRequest,
    SettingsUpdateRequest,
)
from src.database.db import DatabaseManager
from src.inference.backend import (
    GenerationParams,
    InferenceBackend,
    MockInferenceBackend,
    TransformersInferenceBackend,
)
from src.runtime.environment import collect_runtime_diagnostics, detect_environment
from src.runtime.tunnel import QuickTunnelManager


ADMIN_COOKIE_NAME = "cassiel_admin_session"


def _openai_error(message: str, err_type: str, code: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": None,
                "code": code,
            }
        },
    )


def create_app(
    config: Optional[CassielConfig] = None,
    db: Optional[DatabaseManager] = None,
    backend: Optional[InferenceBackend] = None,
    paths: Optional[RuntimePaths] = None,
    use_mock_backend: bool = False,
    auto_load_model: bool = False,
) -> FastAPI:
    """Create and wire the FastAPI application with DB, auth, inference, and tunnel."""
    cfg = config or CassielConfig()
    env_name = detect_environment()
    resolved_paths = paths or resolve_runtime_paths(env_name)
    database = db or DatabaseManager(resolved_paths.db_path)
    auth_service = AuthService(database, default_rpm=cfg.default_rate_limit_rpm)
    generated_admin_pw = auth_service.ensure_admin_initialized()

    owns_backend = backend is None
    if backend is not None:
        inference_backend: InferenceBackend = backend
    elif use_mock_backend:
        inference_backend = MockInferenceBackend(public_model_id=cfg.public_model_id)
    else:
        inference_backend = TransformersInferenceBackend(
            requested_repo_id=cfg.primary_model_repo,
            public_model_id=cfg.public_model_id,
            fallback_repos=cfg.fallback_repos,
            cache_dir=str(resolved_paths.cache_dir),
        )

    tunnel_manager = QuickTunnelManager(
        target_port=cfg.port,
        env_name=env_name,
        bin_dir=resolved_paths.base_dir / "bin",
    )
    inference_semaphore = asyncio.Semaphore(1)
    started_at = time.time()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if auto_load_model and not inference_backend.status().loaded:
            await asyncio.to_thread(inference_backend.load)
        yield
        tunnel_manager.stop()
        if owns_backend:
            inference_backend.shutdown()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )

    app.state.config = cfg
    app.state.db = database
    app.state.auth = auth_service
    app.state.backend = inference_backend
    app.state.tunnel = tunnel_manager
    app.state.paths = resolved_paths
    app.state.started_at = started_at
    app.state.initial_admin_password = generated_admin_pw

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Cassiel-Admin-Token"],
    )

    @app.middleware("http")
    async def enforce_request_size_limit(request: Request, call_next: Any) -> Response:
        content_len = request.headers.get("content-length")
        if content_len:
            try:
                if int(content_len) > cfg.max_request_bytes:
                    return _openai_error(
                        f"Request body exceeds limit of {cfg.max_request_bytes} bytes.",
                        "invalid_request_error",
                        "request_too_large",
                        413,
                    )
            except ValueError:
                return _openai_error(
                    "Invalid Content-Length header.",
                    "invalid_request_error",
                    "invalid_content_length",
                    status.HTTP_400_BAD_REQUEST,
                )

        if request.method in {"POST", "PUT", "PATCH"}:
            total = 0
            chunks: list[bytes] = []
            async for chunk in request.stream():
                total += len(chunk)
                if total > cfg.max_request_bytes:
                    return _openai_error(
                        f"Request body exceeds limit of {cfg.max_request_bytes} bytes.",
                        "invalid_request_error",
                        "request_too_large",
                        413,
                    )
                chunks.append(chunk)
            request._body = b"".join(chunks)

        return await call_next(request)

    # ------------------------------------------------------------------
    # Auth Dependencies
    # ------------------------------------------------------------------
    def require_api_key(authorization: Optional[str] = Header(default=None)) -> Dict[str, Any]:
        record, code, message = auth_service.validate_bearer_api_key(authorization)
        if not record:
            raise HTTPException(
                status_code=code,
                detail={
                    "error": {
                        "message": message,
                        "type": "authentication_error" if code == 401 else "rate_limit_error",
                        "code": "invalid_api_key" if code == 401 else "rate_limit_exceeded",
                    }
                },
            )
        return record

    def require_admin(
        request: Request,
        authorization: Optional[str] = Header(default=None),
        x_cassiel_admin_token: Optional[str] = Header(default=None),
    ) -> str:
        candidates = []
        if x_cassiel_admin_token:
            candidates.append(x_cassiel_admin_token.strip())
        if authorization and authorization.lower().startswith("bearer "):
            candidates.append(authorization.split(" ", 1)[1].strip())
        cookie_tok = request.cookies.get(ADMIN_COOKIE_NAME)
        if cookie_tok:
            candidates.append(cookie_tok.strip())

        for tok in candidates:
            if auth_service.verify_admin_token(tok):
                return tok

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": {"message": "Administrator authentication required.", "code": "admin_unauthorized"}},
        )

    def _effective_generation_params(req: ChatCompletionRequest) -> GenerationParams:
        saved = database.get_all_settings()
        ctx_limit = int(saved.get("context_limit", cfg.context_limit))
        requested_max = (
            req.max_completion_tokens
            or req.max_tokens
            or int(saved.get("default_max_tokens", cfg.default_max_tokens))
        )
        # Clamp oversized client defaults (e.g. DeepSeek Harness 128000) so prompt context is preserved
        safe_max_new_tokens = min(int(requested_max), max(512, ctx_limit // 2), 16384)
        return GenerationParams(
            temperature=req.temperature
            if req.temperature is not None
            else float(saved.get("default_temperature", cfg.default_temperature)),
            top_p=req.top_p
            if req.top_p is not None
            else float(saved.get("default_top_p", cfg.default_top_p)),
            top_k=req.top_k
            if req.top_k is not None
            else int(saved.get("default_top_k", cfg.default_top_k)),
            max_new_tokens=safe_max_new_tokens,
            repetition_penalty=req.repetition_penalty
            if req.repetition_penalty is not None
            else float(saved.get("default_repetition_penalty", cfg.default_repetition_penalty)),
            context_limit=ctx_limit,
            enable_thinking=req.enable_thinking
            if req.enable_thinking is not None
            else bool(saved.get("enable_thinking_default", cfg.enable_thinking_default)),
            stop=req.stop if isinstance(req.stop, list) else None,
        )

    def _shared_sse_response(
        request: Request,
        messages: list[dict[str, str]],
        params: GenerationParams,
        endpoint: str,
        api_key_id: Optional[int],
        openai_format: bool,
        include_usage: bool = False,
    ) -> StreamingResponse:
        model_st = inference_backend.status()
        completion_id = f"chatcmpl-{secrets.token_hex(12)}"
        created_ts = int(time.time())
        t0 = time.perf_counter()

        async def event_stream() -> AsyncIterator[str]:
            prompt_tokens = 0
            completion_tokens = 0
            status_code = 200
            sent_finish_reason = False
            disconnected = False
            gen_iter = None
            pending_task: Optional[asyncio.Task[Any]] = None

            try:
                async with inference_semaphore:
                    if openai_format:
                        first_chunk = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": model_st.public_model_id,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(first_chunk)}\n\n"

                    gen_iter = inference_backend.stream_generate(messages, params)
                    pending_task = asyncio.create_task(asyncio.to_thread(next, gen_iter, None))

                    while True:
                        if await request.is_disconnected():
                            disconnected = True
                            break
                        try:
                            chunk = await asyncio.wait_for(asyncio.shield(pending_task), timeout=8.0)
                        except asyncio.TimeoutError:
                            yield ": keepalive\n\n"
                            continue

                        pending_task = None
                        if chunk is None:
                            break
                        if chunk.prompt_tokens:
                            prompt_tokens = chunk.prompt_tokens
                        if chunk.completion_tokens:
                            completion_tokens = chunk.completion_tokens

                        if chunk.delta_text:
                            if openai_format:
                                data_obj = {
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": model_st.public_model_id,
                                    "choices": [{"index": 0, "delta": {"content": chunk.delta_text}, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(data_obj)}\n\n"
                            else:
                                yield f"data: {json.dumps({'delta': chunk.delta_text})}\n\n"

                        if chunk.finish_reason is not None:
                            sent_finish_reason = True
                            if openai_format:
                                end_obj: Dict[str, Any] = {
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": model_st.public_model_id,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": chunk.finish_reason}],
                                }
                                if include_usage:
                                    end_obj["usage"] = {
                                        "prompt_tokens": prompt_tokens,
                                        "completion_tokens": completion_tokens,
                                        "total_tokens": prompt_tokens + completion_tokens,
                                    }
                                yield f"data: {json.dumps(end_obj)}\n\n"
                            else:
                                yield f"data: {json.dumps({'finish_reason': chunk.finish_reason, 'prompt_tokens': prompt_tokens, 'completion_tokens': completion_tokens})}\n\n"
                            break

                        pending_task = asyncio.create_task(asyncio.to_thread(next, gen_iter, None))

                    if not disconnected:
                        if openai_format and not sent_finish_reason:
                            fallback_end = {
                                "id": completion_id,
                                "object": "chat.completion.chunk",
                                "created": created_ts,
                                "model": model_st.public_model_id,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            }
                            yield f"data: {json.dumps(fallback_end)}\n\n"
                        yield "data: [DONE]\n\n"
            except Exception as exc:
                status_code = 500
                if openai_format:
                    yield f"data: {json.dumps({'error': {'message': str(exc), 'type': 'server_error'}})}\n\n"
                    if not sent_finish_reason:
                        err_end = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": model_st.public_model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        }
                        yield f"data: {json.dumps(err_end)}\n\n"
                else:
                    yield f"data: {json.dumps({'error': str(exc)})}\n\n"
                yield "data: [DONE]\n\n"
            finally:
                # Always close generator & drain worker inside semaphore before releasing GPU lock
                if pending_task is not None and not pending_task.done():
                    await asyncio.gather(pending_task, return_exceptions=True)
                if gen_iter is not None:
                    try:
                        await asyncio.to_thread(gen_iter.close)
                    except Exception:
                        pass
                database.record_usage(
                    api_key_id=api_key_id,
                    endpoint=endpoint,
                    model=model_st.public_model_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    response_time_ms=(time.perf_counter() - t0) * 1000.0,
                    status_code=status_code,
                )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ------------------------------------------------------------------
    # Frontend Routes
    # ------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_dashboard() -> Response:
        content, media_type = load_frontend_asset("pages/index.html")
        return Response(content=content, media_type=media_type)

    @app.get("/assets/tokens.css", include_in_schema=False)
    def serve_tokens_css() -> Response:
        content, media_type = load_frontend_asset("styles/tokens.css")
        return Response(content=content, media_type=media_type)

    @app.get("/assets/app.css", include_in_schema=False)
    def serve_app_css() -> Response:
        content, media_type = load_frontend_asset("styles/app.css")
        return Response(content=content, media_type=media_type)

    @app.get("/assets/app.js", include_in_schema=False)
    def serve_app_js() -> Response:
        content, media_type = load_frontend_asset("components/app.js")
        return Response(content=content, media_type=media_type)

    # ------------------------------------------------------------------
    # Health & Directory Endpoints
    # ------------------------------------------------------------------
    @app.get("/v1")
    def v1_root() -> Dict[str, Any]:
        return {
            "service": cfg.app_name,
            "api_version": "v1",
            "dashboard_url": "/",
            "endpoints": [
                "/v1/health",
                "/v1/models",
                "/v1/chat/completions",
                "/v1/account/usage",
                "/v1/account/keys",
            ],
        }

    @app.get("/health")
    @app.get("/v1/health")
    def health_check() -> Dict[str, Any]:
        model_st = inference_backend.status()
        return {
            "status": "ok",
            "service": cfg.app_name,
            "version": cfg.app_version,
            "environment": env_name,
            "uptime_seconds": round(time.time() - started_at, 2),
            "model_loaded": model_st.loaded,
            "model_id": model_st.public_model_id,
            "backend": model_st.backend_name,
        }

    # ------------------------------------------------------------------
    # Universal OpenAI-Compatible Endpoints
    # ------------------------------------------------------------------
    @app.get("/v1/models")
    def list_models(
        key_record: Dict[str, Any] = Depends(require_api_key),
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        model_st = inference_backend.status()
        database.record_usage(
            api_key_id=int(key_record["id"]),
            endpoint="/v1/models",
            model=model_st.public_model_id,
            prompt_tokens=0,
            completion_tokens=0,
            response_time_ms=(time.perf_counter() - t0) * 1000.0,
            status_code=200,
        )
        return {
            "object": "list",
            "data": [
                {
                    "id": model_st.public_model_id,
                    "object": "model",
                    "created": int(started_at),
                    "owned_by": "cassiel-local",
                    "root": model_st.resolved_repo_id,
                    "loaded": model_st.loaded,
                    "max_context_length": model_st.max_context_length,
                    "supports_thinking": model_st.supports_thinking_toggle,
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(
        payload: ChatCompletionRequest,
        request: Request,
        key_record: Dict[str, Any] = Depends(require_api_key),
    ) -> Response:
        model_st = inference_backend.status()
        allowed_models = {
            model_st.public_model_id,
            model_st.resolved_repo_id,
            model_st.requested_repo_id,
        }
        if payload.model not in allowed_models:
            database.record_usage(
                api_key_id=int(key_record["id"]),
                endpoint="/v1/chat/completions",
                model=payload.model,
                prompt_tokens=0,
                completion_tokens=0,
                response_time_ms=0.0,
                status_code=404,
            )
            return _openai_error(
                f"Model '{payload.model}' not found. Active model is '{model_st.public_model_id}'.",
                "invalid_request_error",
                "model_not_found",
                status.HTTP_404_NOT_FOUND,
            )

        messages = [
            {"role": "system" if m.role == "developer" else m.role, "content": m.text_content()}
            for m in payload.messages
        ]
        params = _effective_generation_params(payload)
        key_id = int(key_record["id"])

        if payload.stream:
            include_usage = bool(
                isinstance(payload.stream_options, dict) and payload.stream_options.get("include_usage")
            )
            return _shared_sse_response(
                request=request,
                messages=messages,
                params=params,
                endpoint="/v1/chat/completions",
                api_key_id=key_id,
                openai_format=True,
                include_usage=include_usage,
            )

        completion_id = f"chatcmpl-{secrets.token_hex(12)}"
        created_ts = int(time.time())
        t0 = time.perf_counter()
        try:
            async with inference_semaphore:
                result = await asyncio.to_thread(inference_backend.generate, messages, params)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            database.record_usage(
                api_key_id=key_id,
                endpoint="/v1/chat/completions",
                model=model_st.public_model_id,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                response_time_ms=elapsed_ms,
                status_code=200,
            )
            return JSONResponse(
                status_code=200,
                content={
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created_ts,
                    "model": model_st.public_model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": result.text,
                            },
                            "finish_reason": result.finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.prompt_tokens + result.completion_tokens,
                    },
                },
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            database.record_usage(
                api_key_id=key_id,
                endpoint="/v1/chat/completions",
                model=model_st.public_model_id,
                prompt_tokens=0,
                completion_tokens=0,
                response_time_ms=elapsed_ms,
                status_code=500,
            )
            return _openai_error(
                f"Inference failure: {exc}",
                "server_error",
                "inference_failed",
                status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

    @app.get("/v1/account/usage")
    def account_usage(key_record: Dict[str, Any] = Depends(require_api_key)) -> Dict[str, Any]:
        usage = database.get_usage_for_key(int(key_record["id"]))
        return {
            "key_id": key_record["id"],
            "key_name": key_record["key_name"],
            "key_prefix": key_record["key_prefix"],
            "status": key_record["status"],
            "usage": usage,
        }

    @app.get("/v1/account/keys")
    def admin_account_keys(_admin: str = Depends(require_admin)) -> Dict[str, Any]:
        return {"keys": database.list_api_keys()}

    # ------------------------------------------------------------------
    # Dashboard & Admin Management Routes
    # ------------------------------------------------------------------
    @app.get("/api/admin/auth/status")
    def admin_auth_status(request: Request) -> Dict[str, Any]:
        tok = request.cookies.get(ADMIN_COOKIE_NAME, "")
        auth_hdr = request.headers.get("authorization", "")
        bearer = auth_hdr.split(" ", 1)[1].strip() if auth_hdr.lower().startswith("bearer ") else ""
        authenticated = auth_service.verify_admin_token(tok) or auth_service.verify_admin_token(bearer)
        return {
            "authenticated": authenticated,
            "admin_configured": database.has_admin_password(),
        }

    @app.post("/api/admin/auth/login")
    def admin_login(payload: AdminLoginRequest, request: Request, response: Response) -> Dict[str, Any]:
        client_ip = (
            request.headers.get("cf-connecting-ip")
            or request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )
        allowed, retry_after = auth_service.login_rate_limiter.check_and_record(f"login:{client_ip}", max_requests=12)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail={"error": {"message": f"Too many login attempts. Retry in {retry_after}s."}},
            )
        if not auth_service.verify_admin_password(payload.password):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail={"error": {"message": "Invalid administrator password."}},
            )
        token = auth_service.issue_admin_token()
        is_https = (
            request.headers.get("x-forwarded-proto", "").lower() == "https"
            or request.url.scheme == "https"
        )
        response.set_cookie(
            key=ADMIN_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            secure=is_https,
            max_age=43200,
        )
        return {"authenticated": True, "admin_token": token}

    @app.post("/api/admin/auth/logout")
    def admin_logout(request: Request, response: Response) -> Dict[str, Any]:
        tok = request.cookies.get(ADMIN_COOKIE_NAME, "")
        hdr = request.headers.get("x-cassiel-admin-token", "")
        if tok:
            auth_service.revoke_admin_token(tok)
        if hdr:
            auth_service.revoke_admin_token(hdr)
        response.delete_cookie(ADMIN_COOKIE_NAME)
        return {"authenticated": False}

    @app.post("/api/admin/auth/password")
    def admin_change_password(
        payload: AdminPasswordSetupRequest,
        _admin: str = Depends(require_admin),
    ) -> Dict[str, Any]:
        ok, msg = auth_service.update_admin_password(
            new_password=payload.new_password,
            current_password=payload.current_password,
        )
        if not ok:
            raise HTTPException(status_code=400, detail={"error": {"message": msg}})
        return {"updated": True, "message": msg}

    @app.get("/api/admin/overview")
    def admin_overview(request: Request, _admin: str = Depends(require_admin)) -> Dict[str, Any]:
        diag = collect_runtime_diagnostics(resolved_paths.base_dir)
        model_st = inference_backend.status()
        tunnel_st = tunnel_manager.status()
        analytics = database.get_analytics_summary(limit=15)
        local_base_url = f"http://127.0.0.1:{cfg.port}"
        base_url = tunnel_st.public_url or str(request.base_url).rstrip("/")
        return {
            "service": cfg.app_name,
            "version": cfg.app_version,
            "uptime_seconds": round(time.time() - started_at, 1),
            "base_url": base_url,
            "local_base_url": local_base_url,
            "public_base_url": tunnel_st.public_url,
            "model": asdict(model_st),
            "runtime": diag.to_dict(),
            "tunnel": asdict(tunnel_st),
            "analytics": analytics,
        }

    @app.post("/api/admin/model/load")
    async def admin_load_model(_admin: str = Depends(require_admin)) -> Dict[str, Any]:
        async with inference_semaphore:
            st = await asyncio.to_thread(inference_backend.load)
        return {"model": asdict(st)}

    @app.post("/api/admin/chat/stream")
    async def admin_playground_stream(
        payload: ChatCompletionRequest,
        request: Request,
        _admin: str = Depends(require_admin),
    ) -> StreamingResponse:
        messages = [
            {"role": "system" if m.role == "developer" else m.role, "content": m.text_content()}
            for m in payload.messages
        ]
        params = _effective_generation_params(payload)
        return _shared_sse_response(
            request=request,
            messages=messages,
            params=params,
            endpoint="/api/admin/chat/stream",
            api_key_id=None,
            openai_format=False,
        )

    @app.get("/api/admin/keys")
    def admin_list_keys(_admin: str = Depends(require_admin)) -> Dict[str, Any]:
        return {"keys": database.list_api_keys()}

    @app.post("/api/admin/keys", status_code=201)
    def admin_create_key(
        payload: CreateApiKeyRequest,
        _admin: str = Depends(require_admin),
    ) -> Dict[str, Any]:
        return auth_service.create_api_key(
            key_name=payload.key_name,
            expires_in_days=payload.expires_in_days,
            request_limit=payload.request_limit,
            token_limit=payload.token_limit,
        )

    @app.post("/api/admin/keys/{key_id}/revoke")
    def admin_revoke_key(key_id: int, _admin: str = Depends(require_admin)) -> Dict[str, Any]:
        ok = database.revoke_api_key(key_id)
        if not ok:
            raise HTTPException(status_code=404, detail={"error": {"message": "Key not found or already revoked."}})
        return {"revoked": True, "id": key_id}

    @app.delete("/api/admin/keys/{key_id}")
    def admin_delete_key(key_id: int, _admin: str = Depends(require_admin)) -> Dict[str, Any]:
        ok = database.delete_api_key(key_id)
        if not ok:
            raise HTTPException(status_code=404, detail={"error": {"message": "Key not found."}})
        return {"deleted": True, "id": key_id}

    @app.get("/api/admin/analytics")
    def admin_analytics(_admin: str = Depends(require_admin)) -> Dict[str, Any]:
        return database.get_analytics_summary(limit=100)

    @app.get("/api/admin/settings")
    def admin_get_settings(_admin: str = Depends(require_admin)) -> Dict[str, Any]:
        saved = database.get_all_settings()
        return {
            "default_temperature": saved.get("default_temperature", cfg.default_temperature),
            "default_top_p": saved.get("default_top_p", cfg.default_top_p),
            "default_top_k": saved.get("default_top_k", cfg.default_top_k),
            "default_max_tokens": saved.get("default_max_tokens", cfg.default_max_tokens),
            "default_repetition_penalty": saved.get("default_repetition_penalty", cfg.default_repetition_penalty),
            "context_limit": saved.get("context_limit", cfg.context_limit),
            "enable_thinking_default": saved.get("enable_thinking_default", cfg.enable_thinking_default),
            "default_rate_limit_rpm": saved.get("default_rate_limit_rpm", cfg.default_rate_limit_rpm),
        }

    @app.put("/api/admin/settings")
    def admin_update_settings(
        payload: SettingsUpdateRequest,
        _admin: str = Depends(require_admin),
    ) -> Dict[str, Any]:
        updates = payload.model_dump(exclude_none=True)
        for key, value in updates.items():
            database.set_setting(key, value)
        return admin_get_settings(_admin)

    @app.get("/api/admin/tunnel/status")
    def admin_tunnel_status(_admin: str = Depends(require_admin)) -> Dict[str, Any]:
        return asdict(tunnel_manager.status())

    @app.post("/api/admin/tunnel/start")
    async def admin_tunnel_start(_admin: str = Depends(require_admin)) -> Dict[str, Any]:
        st = await asyncio.to_thread(tunnel_manager.start)
        return asdict(st)

    @app.post("/api/admin/tunnel/stop")
    async def admin_tunnel_stop(_admin: str = Depends(require_admin)) -> Dict[str, Any]:
        await asyncio.to_thread(tunnel_manager.stop)
        return asdict(tunnel_manager.status())

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and "error" in exc.detail:
            return JSONResponse(status_code=exc.status_code, content=exc.detail)
        return _openai_error(str(exc.detail), "api_error", "http_error", exc.status_code)

    return app
