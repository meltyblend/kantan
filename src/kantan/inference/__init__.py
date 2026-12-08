"""Single-VLM inference client, conversational prompt, /bestfit, and /load registry."""

from kantan.inference.bestfit import run_bestfit
from kantan.inference.client import (
    OpenAICompatibleVLMClient,
    VLMClient,
    build_user_observation_message,
)
from kantan.inference.loader import load_model_command, unload_model_command
from kantan.inference.local_models import discover_local_models
from kantan.inference.model_registry import ModelRegistry
from kantan.inference.profiler import probe_hardware
from kantan.inference.prompts import (
    CONVERSATIONAL_SYSTEM_PROMPT,
    LOCKED_SYSTEM_PROMPT,
    StreamToolFilter,
    extract_tool_call,
    parse_action_response,
)
from kantan.inference.runtime_mgr import RuntimeManager

__all__ = [
    "CONVERSATIONAL_SYSTEM_PROMPT",
    "LOCKED_SYSTEM_PROMPT",
    "ModelRegistry",
    "OpenAICompatibleVLMClient",
    "RuntimeManager",
    "StreamToolFilter",
    "VLMClient",
    "build_user_observation_message",
    "discover_local_models",
    "extract_tool_call",
    "load_model_command",
    "parse_action_response",
    "probe_hardware",
    "run_bestfit",
    "unload_model_command",
]
