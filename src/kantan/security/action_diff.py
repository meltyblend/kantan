"""Human-readable action diff previews for Tier 2 confirmation prompts."""

import difflib
from dataclasses import dataclass, field
from pathlib import Path

from kantan.types import ActionType, ProposedAction

_MAX_DIFF_LINES = 40
_MAX_NEW_FILE_LINES = 20


@dataclass(frozen=True)
class ActionDiff:
    """Structured preview of a pending Tier 2 action."""

    action: ActionType
    summary: str
    target: str
    details: dict[str, str] = field(default_factory=dict)
    risk_reason: str = ""
    diff_lines: list[str] = field(default_factory=list)


def _resolve_target_path(raw_path: str, workspace_dir: Path | None) -> Path | None:
    """Resolve a target file path safely without raising OSError."""
    if not raw_path or raw_path == "<unknown>":
        return None
    try:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            if workspace_dir is None:
                return None
            candidate = workspace_dir / candidate
        return candidate.resolve()
    except (OSError, RuntimeError):
        return None


def _read_existing_text(resolved: Path | None) -> str | None:
    """Safely read UTF-8 text from an existing file, returning None if missing or unreadable."""
    if resolved is None:
        return None
    try:
        if not resolved.is_file():
            return None
        return resolved.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _compute_unified_diff(
    old_text: str,
    new_text: str,
    label: str,
    max_lines: int = _MAX_DIFF_LINES,
) -> list[str]:
    """Compute a capped unified diff between old_text and new_text."""
    raw_diff = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            lineterm="",
        )
    )
    if len(raw_diff) <= max_lines:
        return raw_diff
    kept = max(1, max_lines - 1)
    omitted = len(raw_diff) - kept
    return [*raw_diff[:kept], f"... ({omitted} more lines truncated)"]


def build_action_diff(
    action: ProposedAction,
    risk_reason: str = "",
    workspace_dir: Path | None = None,
) -> ActionDiff:
    """Construct a human-readable ActionDiff from a ProposedAction."""
    if isinstance(risk_reason, Path):
        if workspace_dir is None:
            workspace_dir = risk_reason
        risk_reason = ""

    args = action.args
    details: dict[str, str] = {}
    diff_lines: list[str] = []
    target = ""
    summary = f"{action.action.value}"

    if action.action == ActionType.EDIT_FILE:
        target = str(args.get("path", "<unknown>"))
        summary = f"Edit file: {target}"
        old_text = "" if args.get("old_text") is None else str(args.get("old_text"))
        new_text = "" if args.get("new_text") is None else str(args.get("new_text"))
        replace_all = bool(args.get("replace_all", False))
        if replace_all:
            details["replace_all"] = "true"
        resolved = _resolve_target_path(target, workspace_dir)
        existing = _read_existing_text(resolved)
        if existing is not None and old_text and old_text in existing:
            updated = (
                existing.replace(old_text, new_text)
                if replace_all
                else existing.replace(old_text, new_text, 1)
            )
            diff_lines = _compute_unified_diff(existing, updated, target)
        elif old_text or new_text:
            diff_lines = _compute_unified_diff(old_text, new_text, target)
    elif action.action == ActionType.WRITE_FILE:
        target = str(args.get("path", "<unknown>"))
        summary = f"{action.action.value}: {target}"
        content_str = "" if args.get("content") is None else str(args.get("content"))
        if "content" in args:
            preview = content_str[:200] + ("..." if len(content_str) > 200 else "")
            details["content_preview"] = preview
            details["bytes"] = str(len(content_str.encode("utf-8")))
        resolved = _resolve_target_path(target, workspace_dir)
        existing = _read_existing_text(resolved)
        if existing is not None:
            diff_lines = _compute_unified_diff(existing, content_str, target)
        else:
            new_lines = [f"+{line}" for line in content_str.splitlines()]
            diff_lines = new_lines[:_MAX_NEW_FILE_LINES]
            if len(new_lines) > _MAX_NEW_FILE_LINES:
                details["diff_truncated"] = f"{len(new_lines) - _MAX_NEW_FILE_LINES} more lines"
    elif action.action in {
        ActionType.READ_FILE,
        ActionType.DELETE_FILE,
        ActionType.LIST_DIR,
    }:
        target = str(args.get("path", "<unknown>"))
        summary = f"{action.action.value}: {target}"
    elif action.action == ActionType.CAPTURE_SCREEN:
        target = "desktop"
        summary = "Capture desktop screenshot"
    elif action.action == ActionType.RUN_COMMAND:
        target = str(args.get("command", ""))
        summary = f"Execute shell command: {target}"
        details["command"] = target
    elif action.action in {
        ActionType.BROWSER_NAVIGATE,
        ActionType.BROWSER_CLICK,
        ActionType.BROWSER_TYPE,
    }:
        target = str(args.get("url") or args.get("selector") or "<page>")
        summary = f"{action.action.value} on {target}"
        if "text" in args:
            details["text"] = str(args["text"])[:120]
    elif action.action in {
        ActionType.OS_CLICK,
        ActionType.OS_DOUBLE_CLICK,
        ActionType.OS_RIGHT_CLICK,
        ActionType.OS_HOTKEY,
        ActionType.OS_TYPE,
    }:
        if action.action == ActionType.OS_HOTKEY:
            target = "+".join(str(k) for k in args.get("keys", []))
        elif action.action == ActionType.OS_TYPE:
            target = str(args.get("text", ""))[:80]
        else:
            target = f"({args.get('x')}, {args.get('y')}) [{action.coordinate_space}]"
        summary = f"{action.action.value}: {target}"
    else:
        target = str(args)
        summary = f"{action.action.value}"

    if action.rationale:
        details["rationale"] = action.rationale

    return ActionDiff(
        action=action.action,
        summary=summary,
        target=target,
        details=details,
        risk_reason=risk_reason or "Irreversible or external side-effect action.",
        diff_lines=diff_lines,
    )
