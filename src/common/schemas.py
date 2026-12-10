"""Pydantic request and response schemas for Cassiel Local AI."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union
from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    """Single message in an OpenAI-compatible conversation."""

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: Union[str, List[Dict[str, Any]], None] = ""
    name: Optional[str] = None

    def text_content(self) -> str:
        """Extract normalized plain text from string or multi-part content."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts: List[str] = []
        for item in self.content:
            if isinstance(item, dict) and item.get("type") in {"text", "input_text"}:
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible /v1/chat/completions payload."""

    model: str = Field(..., min_length=1, max_length=200)
    messages: List[ChatMessage] = Field(..., min_length=1, max_length=256)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=1, le=200)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=2_000_000)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1, le=2_000_000)
    repetition_penalty: Optional[float] = Field(default=None, ge=0.5, le=2.0)
    stream: bool = False
    stream_options: Optional[Dict[str, Any]] = None
    stop: Optional[Union[str, List[str]]] = None
    enable_thinking: Optional[bool] = None
    user: Optional[str] = Field(default=None, max_length=128)

    @field_validator("stop")
    @classmethod
    def normalize_stop(cls, value: Optional[Union[str, List[str]]]) -> Optional[List[str]]:
        if value is None:
            return None
        if isinstance(value, str):
            return [value] if value else None
        cleaned = [item for item in value if item]
        return cleaned[:8] if cleaned else None


class CreateApiKeyRequest(BaseModel):
    """Admin request to mint a new sk-cassiel-* API key."""

    key_name: str = Field(..., min_length=2, max_length=80)
    expires_in_days: Optional[int] = Field(default=None, ge=1, le=3650)
    request_limit: Optional[int] = Field(default=None, ge=1, le=10_000_000)
    token_limit: Optional[int] = Field(default=None, ge=100, le=1_000_000_000)


class AdminLoginRequest(BaseModel):
    """Administrator password authentication payload."""

    password: str = Field(..., min_length=1, max_length=256)


class AdminPasswordSetupRequest(BaseModel):
    """Initial administrator password setup or rotation payload."""

    new_password: str = Field(..., min_length=10, max_length=256)
    current_password: Optional[str] = Field(default=None, max_length=256)


class SettingsUpdateRequest(BaseModel):
    """Mutable application generation and security defaults."""

    default_temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    default_top_p: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    default_top_k: Optional[int] = Field(default=None, ge=1, le=200)
    default_max_tokens: Optional[int] = Field(default=None, ge=16, le=16384)
    default_repetition_penalty: Optional[float] = Field(default=None, ge=0.5, le=2.0)
    context_limit: Optional[int] = Field(default=None, ge=512, le=40960)
    enable_thinking_default: Optional[bool] = None
    default_rate_limit_rpm: Optional[int] = Field(default=None, ge=1, le=10000)
