"""Human-readable action diff previews for Tier 2 confirmation prompts."""

from dataclasses import dataclass

from kantan.types import ActionType, ProposedAction


@dataclass(frozen=True)
class ActionDiff:
    """Structured preview of a pending Tier 2 action."""

    action: ActionType
    summary: str
    target: str
    details: dict[str, str]
    risk_reason: str


def build_action_diff(action: ProposedAction, risk_reason: str = "") -> ActionDiff:
    """Construct a human-readable ActionDiff from a ProposedAction."""
    args = action.args
    details: dict[str, str] = {}
    target = ""
    summary = f"{action.action.value}"

    if action.action in {
        ActionType.READ_FILE,
        ActionType.WRITE_FILE,
        ActionType.DELETE_FILE,
        ActionType.LIST_DIR,
    }:
        target = str(args.get("path", "<unknown>"))
        summary = f"{action.action.value}: {target}"
        if "content" in args:
            content_str = str(args["content"])
            preview = content_str[:200] + ("..." if len(content_str) > 200 else "")
            details["content_preview"] = preview
            details["bytes"] = str(len(content_str.encode("utf-8")))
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
    )
