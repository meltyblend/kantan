"""OpenAI-compatible HTTP VLM client using httpx."""

import base64
import time
from typing import Any, Protocol

import httpx

from kantan.inference.prompts import parse_action_response
from kantan.types import ProposedAction, StepTelemetry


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
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        headers = {"Content-Type": "application/json"}
        if api_key and api_key != "not-needed":
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=headers,
            timeout=timeout_seconds,
        )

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
        content = body["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )

        usage = body.get("usage") or {}
        telemetry = StepTelemetry(
            latency_ms=round(latency_ms, 2),
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
        )
        action = parse_action_response(str(content))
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
