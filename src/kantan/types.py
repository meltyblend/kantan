"""Core domain enums and Pydantic models shared across Kantan modules."""

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class ActionType(str, Enum):
    """Supported agent actions across local tools, Playwright DOM, and OS GUI."""

    # Local structured tools
    READ_FILE = "READ_FILE"
    EDIT_FILE = "EDIT_FILE"
    WRITE_FILE = "WRITE_FILE"
    DELETE_FILE = "DELETE_FILE"
    LIST_DIR = "LIST_DIR"
    RUN_COMMAND = "RUN_COMMAND"
    CAPTURE_SCREEN = "CAPTURE_SCREEN"

    # Browser (Playwright Managed)
    BROWSER_NAVIGATE = "BROWSER_NAVIGATE"
    BROWSER_CLICK = "BROWSER_CLICK"
    BROWSER_TYPE = "BROWSER_TYPE"
    BROWSER_EXTRACT = "BROWSER_EXTRACT"
    BROWSER_CLOSE = "BROWSER_CLOSE"

    # OS GUI fallback
    OS_CLICK = "OS_CLICK"
    OS_DOUBLE_CLICK = "OS_DOUBLE_CLICK"
    OS_RIGHT_CLICK = "OS_RIGHT_CLICK"
    OS_TYPE = "OS_TYPE"
    OS_HOTKEY = "OS_HOTKEY"
    OS_SCROLL = "OS_SCROLL"
    OS_MOVE = "OS_MOVE"

    # Control flow
    WAIT = "WAIT"
    MILESTONE_COMPLETE = "MILESTONE_COMPLETE"
    TASK_COMPLETE = "TASK_COMPLETE"
    ASK_USER = "ASK_USER"


class SecurityTier(str, Enum):
    """Deterministic actor-layer security classification."""

    TIER_1_AUTO = "TIER_1_AUTO"
    TIER_2_CONFIRM = "TIER_2_CONFIRM"
    TIER_3_BLOCKED = "TIER_3_BLOCKED"


class ApprovalChoice(str, Enum):
    """User decision for Tier 2 confirmation prompts."""

    APPROVE = "APPROVE"
    ALWAYS = "ALWAYS"
    SKIP = "SKIP"
    STOP = "STOP"


class ExecutionMode(str, Enum):
    """Target execution surface mode for a CLI run."""

    AUTO = "auto"
    DESKTOP = "desktop"
    BROWSER = "browser"


class ProposedAction(BaseModel):
    """Structured action proposed by the VLM before policy gating."""

    action: ActionType
    args: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    coordinate_space: Literal["model_pixels", "normalized_1000"] = "model_pixels"


class ScreenshotRef(BaseModel):
    """Metadata reference for an ephemeral screenshot (never stores raw bytes)."""

    shot_id: str
    sha256: str
    path: str
    width: int
    height: int
    dhash: str
    captured_at: str


class ActionResult(BaseModel):
    """Normalized execution output returned by any adapter."""

    ok: bool
    output: str = ""
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class StepTelemetry(BaseModel):
    """Timing and token metrics for a single VLM inference call."""

    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
