"""Modular LLM inference engine with Transformers + BitsAndBytes and backend ABC."""

from __future__ import annotations

import gc
import os
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from src.common.config import DEFAULT_PUBLIC_MODEL_ID, FALLBACK_MODEL_CANDIDATES, PRIMARY_MODEL_ID


@dataclass
class GenerationParams:
    """Validated generation options exposed by API and playground."""

    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    max_new_tokens: int = 1024
    repetition_penalty: float = 1.05
    context_limit: int = 8192
    enable_thinking: bool = False
    stop: Optional[List[str]] = None


@dataclass
class GenerationResult:
    """Non-streaming completion result with exact token accounting."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str = "stop"


@dataclass
class StreamChunk:
    """Incremental streaming token delta."""

    delta_text: str
    finish_reason: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class ModelStatus:
    """Live loaded model metadata and compatibility diagnostics."""

    loaded: bool
    backend_name: str
    public_model_id: str
    resolved_repo_id: str
    requested_repo_id: str
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    quantization: str = "none"
    device_map: str = "cpu"
    supports_thinking_toggle: bool = False
    max_context_length: int = 8192
    load_time_seconds: float = 0.0
    last_error: Optional[str] = None
    gpu_memory_allocated_mb: float = 0.0


class InferenceBackend(ABC):
    """Abstract inference interface allowing Transformers or future llama.cpp backends."""

    @abstractmethod
    def load(self) -> ModelStatus:
        raise NotImplementedError

    @abstractmethod
    def status(self) -> ModelStatus:
        raise NotImplementedError

    @abstractmethod
    def generate(
        self, messages: List[Dict[str, str]], params: GenerationParams
    ) -> GenerationResult:
        raise NotImplementedError

    @abstractmethod
    def stream_generate(
        self, messages: List[Dict[str, str]], params: GenerationParams
    ) -> Iterator[StreamChunk]:
        raise NotImplementedError

    @abstractmethod
    def shutdown(self) -> None:
        raise NotImplementedError


def _apply_stop_sequences(text: str, stop: Optional[List[str]]) -> tuple[str, bool]:
    if not stop:
        return text, False
    earliest_idx = None
    for seq in stop:
        if not seq:
            continue
        idx = text.find(seq)
        if idx != -1 and (earliest_idx is None or idx < earliest_idx):
            earliest_idx = idx
    if earliest_idx is not None:
        return text[:earliest_idx], True
    return text, False


class MockInferenceBackend(InferenceBackend):
    """Deterministic lightweight backend for unit/API/streaming tests without GPU weights."""

    def __init__(self, public_model_id: str = DEFAULT_PUBLIC_MODEL_ID) -> None:
        self.public_model_id = public_model_id
        self._loaded = True
        self._lock = threading.Lock()

    def load(self) -> ModelStatus:
        self._loaded = True
        return self.status()

    def status(self) -> ModelStatus:
        return ModelStatus(
            loaded=self._loaded,
            backend_name="mock",
            public_model_id=self.public_model_id,
            resolved_repo_id="mock/qwen3-8b-abliterated",
            requested_repo_id=PRIMARY_MODEL_ID,
            fallback_used=False,
            quantization="mock",
            device_map="cpu",
            supports_thinking_toggle=True,
            max_context_length=8192,
            load_time_seconds=0.01,
        )

    def _build_reply(self, messages: List[Dict[str, str]], params: GenerationParams) -> str:
        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = msg.get("content", "")
                break
        if "python" in last_user.lower() or "code" in last_user.lower():
            base = (
                "Here is a clean Python example:\n\n"
                "```python\ndef greet(name: str) -> str:\n"
                "    return f'Hello, {name}!'\n```\n"
            )
        else:
            base = f"Cassiel mock response ({len(messages)} turns): {last_user[:160]}"
        if params.enable_thinking:
            return f"<think>\nAnalyzing request with {len(messages)} messages.\n</think>\n\n{base}"
        return base

    def generate(
        self, messages: List[Dict[str, str]], params: GenerationParams
    ) -> GenerationResult:
        with self._lock:
            reply = self._build_reply(messages, params)
            reply, stopped = _apply_stop_sequences(reply, params.stop)
            prompt_tokens = sum(max(1, len(m.get("content", "").split())) for m in messages) + 8
            completion_tokens = min(params.max_new_tokens, max(1, len(reply.split())))
            return GenerationResult(
                text=reply,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                finish_reason="stop" if stopped or completion_tokens < params.max_new_tokens else "length",
            )

    def stream_generate(
        self, messages: List[Dict[str, str]], params: GenerationParams
    ) -> Iterator[StreamChunk]:
        with self._lock:
            reply = self._build_reply(messages, params)
            reply, _ = _apply_stop_sequences(reply, params.stop)
            prompt_tokens = sum(max(1, len(m.get("content", "").split())) for m in messages) + 8
            tokens = reply.split(" ")
            emitted = 0
            for idx, tok in enumerate(tokens):
                if emitted >= params.max_new_tokens:
                    yield StreamChunk(
                        delta_text="",
                        finish_reason="length",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=emitted,
                    )
                    return
                piece = tok if idx == 0 else " " + tok
                emitted += 1
                yield StreamChunk(delta_text=piece)
                time.sleep(0.005)
            yield StreamChunk(
                delta_text="",
                finish_reason="stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=emitted,
            )

    def shutdown(self) -> None:
        self._loaded = False


class TransformersInferenceBackend(InferenceBackend):
    """Hugging Face Transformers + BitsAndBytes NF4 inference backend."""

    def __init__(
        self,
        requested_repo_id: str = PRIMARY_MODEL_ID,
        public_model_id: str = DEFAULT_PUBLIC_MODEL_ID,
        fallback_repos: Optional[List[str]] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.requested_repo_id = requested_repo_id
        self.public_model_id = public_model_id
        self.fallback_repos = fallback_repos or list(FALLBACK_MODEL_CANDIDATES)
        self.cache_dir = cache_dir
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._status = ModelStatus(
            loaded=False,
            backend_name="transformers-bnb",
            public_model_id=public_model_id,
            resolved_repo_id=requested_repo_id,
            requested_repo_id=requested_repo_id,
        )

    def _find_local_input_model(self) -> Optional[str]:
        """Auto-detect pre-attached model weights in /kaggle/input or explicit local path."""
        req_path = Path(self.requested_repo_id)
        if req_path.is_dir() and (req_path / "config.json").is_file():
            return str(req_path)

        kaggle_input = Path("/kaggle/input")
        if kaggle_input.is_dir():
            for cfg_file in kaggle_input.glob("*/*/config.json"):
                parent = cfg_file.parent
                if list(parent.glob("*.safetensors")):
                    return str(parent)
            for cfg_file in kaggle_input.glob("*/config.json"):
                parent = cfg_file.parent
                if list(parent.glob("*.safetensors")):
                    return str(parent)
        return None

    def _has_complete_hf_cache(self, repo_id: str) -> bool:
        """Return True if Hugging Face cache_dir already holds a complete model snapshot."""
        if not self.cache_dir:
            return False
        cache_root = Path(self.cache_dir)
        repo_folder_name = f"models--{repo_id.replace('/', '--')}"
        candidates = [
            cache_root / "hub" / repo_folder_name / "snapshots",
            cache_root / repo_folder_name / "snapshots",
        ]
        for snap_root in candidates:
            if not snap_root.is_dir():
                continue
            for snap in snap_root.iterdir():
                if snap.is_dir() and (snap / "config.json").is_file():
                    if (snap / "model.safetensors.index.json").is_file() or list(snap.glob("*.safetensors")):
                        return True
        return False

    def _resolve_accessible_repo(self) -> tuple[str, bool, Optional[str], bool]:
        """
        Resolve model location, preferring pre-attached local weights or complete
        local HF cache (local_files_only=True) before querying Hugging Face Hub.
        Returns (repo_or_path, fallback_used, fallback_reason, local_files_only).
        """
        local_dir = self._find_local_input_model()
        if local_dir:
            return local_dir, False, None, True

        candidates = [self.requested_repo_id] + [
            r for r in self.fallback_repos if r != self.requested_repo_id
        ]
        for idx, repo_id in enumerate(candidates):
            if self._has_complete_hf_cache(repo_id):
                if idx == 0:
                    return repo_id, False, None, True
                return (
                    repo_id,
                    True,
                    f"Loaded pre-cached local snapshot for {repo_id}",
                    True,
                )

        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        api = HfApi(token=token)
        reasons: List[str] = []
        for idx, repo_id in enumerate(candidates):
            try:
                info = api.model_info(repo_id, token=token)
                gated = getattr(info, "gated", False)
                if gated and not token:
                    reasons.append(f"{repo_id} is gated ({gated}) and HF_TOKEN is not configured")
                    continue
                if idx == 0:
                    return repo_id, False, None, False
                return repo_id, True, "; ".join(reasons), False
            except Exception as exc:
                reasons.append(f"{repo_id} inaccessible: {exc}")
        raise RuntimeError("No accessible model repository found: " + " | ".join(reasons))

    def load(self) -> ModelStatus:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        start = time.time()
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return self.status()

            repo_id, fallback_used, fallback_reason, local_only = self._resolve_accessible_repo()
            token = None if local_only else (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN"))

            tokenizer = AutoTokenizer.from_pretrained(
                repo_id,
                cache_dir=None if Path(repo_id).is_dir() else self.cache_dir,
                token=token,
                local_files_only=local_only,
                trust_remote_code=True,
            )
            if not getattr(tokenizer, "chat_template", None):
                local_tmpl = Path(repo_id) / "chat_template.jinja" if Path(repo_id).is_dir() else None
                if local_tmpl and local_tmpl.is_file():
                    tokenizer.chat_template = local_tmpl.read_text(encoding="utf-8")
                else:
                    try:
                        from huggingface_hub import hf_hub_download

                        tmpl_path = hf_hub_download(
                            repo_id=repo_id,
                            filename="chat_template.jinja",
                            cache_dir=self.cache_dir,
                            token=token,
                            local_files_only=local_only,
                        )
                        with open(tmpl_path, encoding="utf-8") as tmpl_f:
                            tokenizer.chat_template = tmpl_f.read()
                    except Exception:
                        pass
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token = tokenizer.eos_token

            cuda_ok = torch.cuda.is_available()
            gpu_count = torch.cuda.device_count() if cuda_ok else 0

            load_kwargs: Dict[str, Any] = {
                "cache_dir": None if Path(repo_id).is_dir() else self.cache_dir,
                "token": token,
                "local_files_only": local_only,
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
            }
            quantization_label = "none"
            device_map_label = "cpu"

            if cuda_ok:
                # Tesla T4 (sm_75) lacks native bfloat16 Tensor Cores; use float16 on sm < 80 for 2-4x speedup
                ampere_or_newer = all(
                    torch.cuda.get_device_properties(i).major >= 8 for i in range(gpu_count)
                )
                compute_dtype = (
                    torch.bfloat16
                    if (ampere_or_newer and torch.cuda.is_bf16_supported())
                    else torch.float16
                )
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                load_kwargs["quantization_config"] = bnb_config
                load_kwargs["torch_dtype"] = compute_dtype
                load_kwargs["attn_implementation"] = "sdpa"

                # Pin 4-bit 8B model (~5.85 GB) onto GPU 0 when >= 11 GB VRAM is free to avoid slow cross-GPU PCIe hops
                try:
                    free_gpu0_gb = torch.cuda.mem_get_info(0)[0] / (1024**3)
                except Exception:
                    free_gpu0_gb = 0.0

                if free_gpu0_gb >= 11.0:
                    load_kwargs["device_map"] = {"": 0}
                    device_map_label = "cuda:0 (single GPU fast-path)"
                else:
                    load_kwargs["device_map"] = "auto"
                    device_map_label = f"auto ({gpu_count} CUDA GPUs)"
                quantization_label = f"4bit-nf4-{str(compute_dtype).split('.')[-1]}"
            else:
                load_kwargs["torch_dtype"] = torch.float32
                load_kwargs["device_map"] = "cpu"

            try:
                model = AutoModelForCausalLM.from_pretrained(repo_id, **load_kwargs)
            except Exception:
                load_kwargs.pop("attn_implementation", None)
                model = AutoModelForCausalLM.from_pretrained(repo_id, **load_kwargs)
            model.eval()

            template_str = getattr(tokenizer, "chat_template", None) or ""
            supports_thinking = "enable_thinking" in template_str or "<think>" in template_str
            max_ctx = int(getattr(model.config, "max_position_embeddings", 8192) or 8192)

            self._model = model
            self._tokenizer = tokenizer
            self._status = ModelStatus(
                loaded=True,
                backend_name="transformers-bnb",
                public_model_id=self.public_model_id,
                resolved_repo_id=repo_id,
                requested_repo_id=self.requested_repo_id,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                quantization=quantization_label,
                device_map=device_map_label,
                supports_thinking_toggle=supports_thinking,
                max_context_length=max_ctx,
                load_time_seconds=round(time.time() - start, 2),
                last_error=None,
            )
            return self.status()

    def status(self) -> ModelStatus:
        gpu_mb = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                gpu_mb = round(
                    sum(
                        torch.cuda.memory_allocated(i) / (1024**2)
                        for i in range(torch.cuda.device_count())
                    ),
                    1,
                )
        except Exception:
            pass
        self._status.gpu_memory_allocated_mb = gpu_mb
        return self._status

    def _prepare_inputs(
        self, messages: List[Dict[str, str]], params: GenerationParams
    ) -> tuple[Any, int]:
        assert self._tokenizer is not None and self._model is not None
        template_kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self._status.supports_thinking_toggle:
            template_kwargs["enable_thinking"] = params.enable_thinking

        try:
            prompt_text = self._tokenizer.apply_chat_template(messages, **template_kwargs)
        except TypeError:
            template_kwargs.pop("enable_thinking", None)
            prompt_text = self._tokenizer.apply_chat_template(messages, **template_kwargs)

        self._tokenizer.truncation_side = "left"
        max_input_len = max(512, min(params.context_limit, self._status.max_context_length) - params.max_new_tokens)
        encoded = self._tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_input_len,
        )
        device = getattr(self._model, "device", None)
        if device is not None and str(device) != "meta":
            encoded = {k: v.to(device) for k, v in encoded.items()}
        prompt_tokens = int(encoded["input_ids"].shape[-1])
        return encoded, prompt_tokens

    def _build_gen_kwargs(self, encoded: Dict[str, Any], params: GenerationParams) -> Dict[str, Any]:
        do_sample = params.temperature > 0.0
        kwargs: Dict[str, Any] = {
            **encoded,
            "max_new_tokens": params.max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": params.repetition_penalty,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if do_sample:
            kwargs["temperature"] = max(0.01, params.temperature)
            kwargs["top_p"] = params.top_p
            kwargs["top_k"] = params.top_k
        return kwargs

    def generate(
        self, messages: List[Dict[str, str]], params: GenerationParams
    ) -> GenerationResult:
        import torch

        with self._lock:
            if self._model is None or self._tokenizer is None:
                self.load()
            encoded, prompt_tokens = self._prepare_inputs(messages, params)
            gen_kwargs = self._build_gen_kwargs(encoded, params)
            with torch.inference_mode():
                outputs = self._model.generate(**gen_kwargs)
            new_tokens = outputs[0][prompt_tokens:]
            completion_tokens = int(new_tokens.shape[-1])
            text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
            text, stopped = _apply_stop_sequences(text, params.stop)
            finish_reason = "stop" if (stopped or completion_tokens < params.max_new_tokens) else "length"
            return GenerationResult(
                text=text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                finish_reason=finish_reason,
            )

    def stream_generate(
        self, messages: List[Dict[str, str]], params: GenerationParams
    ) -> Iterator[StreamChunk]:
        import torch
        from transformers import TextIteratorStreamer

        with self._lock:
            if self._model is None or self._tokenizer is None:
                self.load()
            encoded, prompt_tokens = self._prepare_inputs(messages, params)
            streamer = TextIteratorStreamer(
                self._tokenizer,
                skip_prompt=True,
                skip_special_tokens=True,
                timeout=120.0,
            )
            gen_kwargs = self._build_gen_kwargs(encoded, params)
            gen_kwargs["streamer"] = streamer

            error_holder: List[BaseException] = []

            def _worker() -> None:
                try:
                    with torch.inference_mode():
                        self._model.generate(**gen_kwargs)
                except BaseException as exc:  # pragma: no cover
                    error_holder.append(exc)
                finally:
                    streamer.end()

            thread = threading.Thread(target=_worker, daemon=True)
            thread.start()

            emitted_text = ""
            approx_tokens = 0
            stopped_early = False
            for text_piece in streamer:
                if not text_piece:
                    continue
                emitted_text += text_piece
                if params.stop:
                    for seq in params.stop:
                        if seq and seq in emitted_text:
                            stopped_early = True
                            break
                if stopped_early:
                    break
                approx_tokens += max(1, len(text_piece.split()))
                yield StreamChunk(delta_text=text_piece)

            thread.join(timeout=5.0)
            if error_holder:
                raise error_holder[0]

            finish_reason = "stop" if (stopped_early or approx_tokens < params.max_new_tokens) else "length"
            yield StreamChunk(
                delta_text="",
                finish_reason=finish_reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=approx_tokens,
            )

    def shutdown(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
            self._status.loaded = False
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


class LlamaCppBackend(InferenceBackend):
    """Clean backend adapter interface for future llama.cpp (GGUF) integration."""

    def __init__(self, model_path: str, public_model_id: str = DEFAULT_PUBLIC_MODEL_ID) -> None:
        self.model_path = model_path
        self.public_model_id = public_model_id

    def load(self) -> ModelStatus:
        raise NotImplementedError("LlamaCppBackend is reserved for optional GGUF runtime integration.")

    def status(self) -> ModelStatus:
        return ModelStatus(
            loaded=False,
            backend_name="llama-cpp",
            public_model_id=self.public_model_id,
            resolved_repo_id=self.model_path,
            requested_repo_id=self.model_path,
        )

    def generate(self, messages: List[Dict[str, str]], params: GenerationParams) -> GenerationResult:
        raise NotImplementedError("LlamaCppBackend is reserved for optional GGUF runtime integration.")

    def stream_generate(self, messages: List[Dict[str, str]], params: GenerationParams) -> Iterator[StreamChunk]:
        raise NotImplementedError("LlamaCppBackend is reserved for optional GGUF runtime integration.")

    def shutdown(self) -> None:
        pass
