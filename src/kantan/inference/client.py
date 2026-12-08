"""OpenAI-compatible HTTP VLM client using httpx."""

import base64
import json
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx

from kantan.inference.prompts import parse_action_response
from kantan.types import ProposedAction, StepTelemetry


def _extract_content_text(raw: Any) -> str:
    """Normalize an OpenAI content field (str, list of text parts, or None) to str."""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts: list[str] = []
        for part in raw:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text_val = part.get("text")
                if isinstance(text_val, str):
                    parts.append(text_val)
        return "".join(parts)
    return str(raw)


class VLMClient(Protocol):
    """Abstract VLM client interface for inference and health checks."""

    def propose_action(
        self, messages: list[dict[str, Any]]
    ) -> tuple[ProposedAction, StepTelemetry]:
        """Submit chat messages and return a parsed ProposedAction plus latency/token metrics."""
        ...

    def health_check(self) -> tuple[bool, str]:
        """Verify endpoint reachability and list available model info."""
        ...


def build_user_observation_message(
    text: str,
    jpeg_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible multimodal user message with optional JPEG frame."""
    if jpeg_bytes is None:
        return {"role": "user", "content": text}

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            },
        ],
    }


class OpenAICompatibleVLMClient:
    """HTTP client targeting any OpenAI-compatible `/v1/chat/completions` VLM endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "not-needed",
        timeout_seconds: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        headers = {"Content-Type": "application/json"}
        if api_key and api_key != "not-needed":
            headers["Authorization"] = f"Bearer {api_key}"
        client_kwargs: dict[str, Any] = {
            "base_url": self.base_url,
            "headers": headers,
            "timeout": timeout_seconds,
        }
        if transport is not None:
            client_kwargs["transport"] = transport
        self._client = httpx.Client(**client_kwargs)

    @staticmethod
    def _parse_json_completion(body: dict[str, Any]) -> tuple[str, int, int]:
        """Extract assistant text and token usage from a non-streaming completion payload."""
        choices = body.get("choices") or []
        content = ""
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message") or {}
                if isinstance(message, dict):
                    content = _extract_content_text(message.get("content"))

        usage = body.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0) if isinstance(usage, dict) else 0
        completion_tokens = (
            int(usage.get("completion_tokens", 0) or 0) if isinstance(usage, dict) else 0
        )
        return content, prompt_tokens, completion_tokens

    @staticmethod
    def _consume_sse_stream(
        resp: httpx.Response,
        on_token: Callable[[str], None] | None = None,
    ) -> tuple[str, int, int]:
        """Consume an SSE chat completion stream, invoking on_token for each text delta."""
        parts: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0

        for raw_line in resp.iter_lines():
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str:
                continue
            if data_str == "[DONE]":
                break

            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue

            usage = chunk.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])

            choices = chunk.get("choices")
            if isinstance(choices, list) and choices:
                first = choices[0]
                if isinstance(first, dict):
                    delta = first.get("delta")
                    if isinstance(delta, dict):
                        piece = _extract_content_text(delta.get("content"))
                    else:
                        msg = first.get("message")
                        piece = (
                            _extract_content_text(msg.get("content"))
                            if isinstance(msg, dict)
                            else ""
                        )
                    if piece:
                        parts.append(piece)
                        if on_token is not None:
                            on_token(piece)

        return "".join(parts), prompt_tokens, completion_tokens

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        on_token: Callable[[str], None] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> tuple[str, StepTelemetry]:
        """Stream a chat completion over SSE with automatic fallback for non-SSE or strict servers.

        Automatically retries without `stream_options` if the server rejects it with HTTP 400,
        and falls back cleanly when a server returns a standard `application/json` response.
        """
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        t0 = time.perf_counter()
        full_text = ""
        prompt_tokens = 0
        completion_tokens = 0

        while True:
            with self._client.stream("POST", "/chat/completions", json=payload) as resp:
                if resp.status_code == 400 and "stream_options" in payload:
                    payload.pop("stream_options", None)
                    continue
                if resp.is_error:
                    resp.read()
                    resp.raise_for_status()

                content_type = resp.headers.get("content-type", "").lower()
                if "application/json" in content_type and "text/event-stream" not in content_type:
                    raw_body = resp.read().decode("utf-8", errors="replace")
                    body = json.loads(raw_body)
                    if not isinstance(body, dict):
                        raise ValueError("Completion response JSON must be an object.")
                    full_text, prompt_tokens, completion_tokens = self._parse_json_completion(body)
                    if full_text and on_token is not None:
                        on_token(full_text)
                else:
                    full_text, prompt_tokens, completion_tokens = self._consume_sse_stream(
                        resp, on_token=on_token
                    )
                break

        latency_ms = (time.perf_counter() - t0) * 1000.0
        telemetry = StepTelemetry(
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
        return full_text, telemetry

    def propose_action(
        self, messages: list[dict[str, Any]]
    ) -> tuple[ProposedAction, StepTelemetry]:
        """Request next action from the VLM endpoint with json_object fallback."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 512,
            "response_format": {"type": "json_object"},
        }

        t0 = time.perf_counter()
        resp = self._client.post("/chat/completions", json=payload)
        if resp.status_code == 400 and "response_format" in payload:
            payload.pop("response_format", None)
            resp = self._client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        body = resp.json()
        content = _extract_content_text(body["choices"][0]["message"]["content"])

        usage = body.get("usage") or {}
        telemetry = StepTelemetry(
            latency_ms=round(latency_ms, 2),
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
        )
        action = parse_action_response(content)
        return action, telemetry

    def health_check(self) -> tuple[bool, str]:
        """Probe GET /models to verify endpoint connectivity."""
        try:
            resp = self._client.get("/models", timeout=2.0)
            resp.raise_for_status()
            data = resp.json()
            models = [m.get("id", "?") for m in data.get("data", []) if isinstance(m, dict)]
            if models:
                return True, f"Reachable ({len(models)} model(s): {', '.join(models[:4])})"
            return True, f"Reachable at {self.base_url}"
        except Exception as exc:
            return False, f"Unreachable ({exc})"

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()
