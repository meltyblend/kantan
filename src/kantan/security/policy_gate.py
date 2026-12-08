"""Deterministic 3-tier actor-layer PolicyGate and single-use approval tokens."""

import hashlib
import json
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Prompt

from kantan.security.action_diff import ActionDiff, build_action_diff
from kantan.types import ActionType, ApprovalChoice, ProposedAction, SecurityTier

_SENSITIVE_PATH_PATTERNS = (
    re.compile(r"(^|/)\.ssh(/|$)", re.IGNORECASE),
    re.compile(r"(^|/)\.env($|\.)", re.IGNORECASE),
    re.compile(r"(^|/)id_(rsa|ed25519|ecdsa|dsa)(\.pub)?$", re.IGNORECASE),
    re.compile(r"(^|/)\.aws/credentials$", re.IGNORECASE),
    re.compile(r"(^|/)\.gnupg(/|$)", re.IGNORECASE),
    re.compile(r"appdata/local/google/chrome/user data", re.IGNORECASE),
    re.compile(r"appdata/local/microsoft/edge/user data", re.IGNORECASE),
    re.compile(r"windows/system32", re.IGNORECASE),
    re.compile(r"(^|/)(1password|bitwarden|keepass)(/|$)", re.IGNORECASE),
)

_TIER3_COMMAND_PATTERNS = (
    re.compile(r"(^|\s)(\.ssh|\.env\b|id_rsa|id_ed25519|\.aws[/\\]credentials|\.gnupg)", re.I),
    re.compile(r"\b(reg\s+delete|reg\s+add|bcdedit|diskpart|cmdkey)\b", re.I),
    re.compile(r"(^|\s)format\s+[a-z]:", re.I),
    re.compile(r"\brm\s+-rf\s+/(\s|$)", re.I),
    re.compile(r"\bremove-item\b.*(\\|/)(windows|system32|users|\*)\b", re.I),
    re.compile(r"\b(set-mppreference|netsh\s+advfirewall|uac)\b", re.I),
    re.compile(r"chrome[/\\]user data|edge[/\\]user data", re.I),
)

_SHELL_METACHAR_RE = re.compile(r"(\||;|&&|\|\||>|<|`|\$\()")

_SAFE_COMMAND_ALLOWLIST = (
    re.compile(r"^git\s+(status|diff|log)(\s+[-\w./:=]+)*$", re.I),
    re.compile(r"^pytest(\s+[-\w./:=]+)*$", re.I),
    re.compile(r"^python\s+--version$", re.I),
    re.compile(r"^(dir|ls)(\s+[-\w./:\\]+)*$", re.I),
)

_DESTRUCTIVE_KEYWORDS_RE = re.compile(
    r"\b(send|submit|delete|remove|purchase|buy|pay|checkout|publish|post|confirm order)\b",
    re.I,
)

_BLOCKED_URL_SCHEMES = ("file://", "chrome://", "edge://", "about:config")

_HIGH_RISK_HOTKEYS = {
    ("alt", "f4"),
    ("ctrl", "shift", "del"),
    ("ctrl", "shift", "delete"),
    ("ctrl", "enter"),
}


def compute_action_hash(action: ProposedAction) -> str:
    """Compute a canonical SHA-256 hash binding an action type and its exact arguments."""
    payload = {
        "action": action.action.value,
        "args": action.args,
        "coordinate_space": action.coordinate_space,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class PolicyDecision:
    """Result of deterministic policy evaluation."""

    tier: SecurityTier
    allowed: bool
    reason: str
    action_hash: str
    diff: ActionDiff | None = None


class ApprovalHandler(Protocol):
    """Interface for obtaining human confirmation on Tier 2 actions."""

    def request_approval(self, decision: PolicyDecision) -> ApprovalChoice:
        """Prompt user to approve, skip, or stop the pending action."""
        ...


class TerminalApprovalHandler:
    """Interactive Rich terminal prompt for Tier 2 approvals."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def request_approval(self, decision: PolicyDecision) -> ApprovalChoice:
        """Render ActionDiff panel and prompt [a]pprove / [s]kip / [q]uit."""
        diff = decision.diff
        lines = [f"[bold yellow]Reason:[/bold yellow] {decision.reason}"]
        if diff is not None:
            lines.append(f"[bold]Action:[/bold] {diff.summary}")
            lines.append(f"[bold]Target:[/bold] {diff.target}")
            for k, v in diff.details.items():
                lines.append(f"[bold]{k}:[/bold] {v}")
            if diff.diff_lines:
                lines.append("[bold]Diff Preview:[/bold]")
                for dline in diff.diff_lines:
                    safe_line = escape(dline)
                    if dline.startswith("+++") or dline.startswith("---"):
                        lines.append(f"[bold]{safe_line}[/bold]")
                    elif dline.startswith("@@"):
                        lines.append(f"[cyan]{safe_line}[/cyan]")
                    elif dline.startswith("+"):
                        lines.append(f"[green]{safe_line}[/green]")
                    elif dline.startswith("-"):
                        lines.append(f"[red]{safe_line}[/red]")
                    else:
                        lines.append(f"[dim]{safe_line}[/dim]")
        lines.append(f"[dim]Action Hash: {decision.action_hash[:12]}[/dim]")

        self.console.print(
            Panel(
                "\n".join(lines),
                title="[bold red]Tier 2 Approval Required[/bold red]",
                border_style="yellow",
            )
        )
        choice = Prompt.ask(
            "Proceed?",
            choices=["a", "s", "q"],
            default="s",
            console=self.console,
        )
        if choice == "a":
            return ApprovalChoice.APPROVE
        if choice == "q":
            return ApprovalChoice.STOP
        return ApprovalChoice.SKIP


class PolicyGate:
    """Deterministic 3-tier policy engine enforced outside the model."""

    def __init__(self, allowed_roots: list[Path]) -> None:
        resolved_roots: list[Path] = []
        for root in allowed_roots:
            try:
                resolved_roots.append(root.expanduser().resolve())
            except (OSError, RuntimeError):
                resolved_roots.append(Path(os.path.abspath(str(root))))
        self.allowed_roots = resolved_roots
        self._issued_tokens: dict[str, str] = {}

    @property
    def workspace_dir(self) -> Path | None:
        """Return the primary approved workspace directory, if configured."""
        return self.allowed_roots[0] if self.allowed_roots else None

    def _canonicalize_path(self, raw_path: str) -> Path:
        try:
            p = Path(raw_path).expanduser()
        except (OSError, RuntimeError):
            p = Path(raw_path)
        if not p.is_absolute() and self.allowed_roots:
            p = self.allowed_roots[0] / p
        try:
            return p.resolve()
        except OSError:
            return Path(os.path.abspath(str(p)))

    def _is_sensitive_path(self, resolved_path: Path) -> bool:
        norm = resolved_path.as_posix().lower()
        return any(pattern.search(norm) for pattern in _SENSITIVE_PATH_PATTERNS)

    def _is_within_allowed_roots(self, resolved_path: Path) -> bool:
        for root in self.allowed_roots:
            try:
                resolved_path.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def _is_tier3_command(self, command: str) -> bool:
        return any(pattern.search(command) for pattern in _TIER3_COMMAND_PATTERNS)

    def issue_approval_token(self, action_hash: str) -> str:
        """Issue a single-use approval token bound to an exact action_hash."""
        token = secrets.token_urlsafe(16)
        self._issued_tokens[token] = action_hash
        return token

    def consume_approval_token(self, token: str, action_hash: str) -> bool:
        """Consume and validate a single-use approval token for an exact action_hash."""
        expected_hash = self._issued_tokens.pop(token, None)
        if expected_hash is None:
            return False
        return secrets.compare_digest(expected_hash, action_hash)

    def _tier2_or_session_allow(
        self,
        action: ProposedAction,
        reason: str,
        action_hash: str,
        session_allowed_actions: set[ActionType] | None,
        *,
        allow_session_override: bool = True,
    ) -> PolicyDecision:
        """Auto-approve safe Tier 2 actions on the session allowlist; else require confirmation."""
        if (
            allow_session_override
            and session_allowed_actions
            and action.action in session_allowed_actions
        ):
            return PolicyDecision(
                tier=SecurityTier.TIER_1_AUTO,
                allowed=True,
                reason=f"Auto-approved by session allowlist ({action.action.value}).",
                action_hash=action_hash,
            )
        return PolicyDecision(
            tier=SecurityTier.TIER_2_CONFIRM,
            allowed=False,
            reason=reason,
            action_hash=action_hash,
            diff=build_action_diff(action, reason, workspace_dir=self.workspace_dir),
        )

    def evaluate(
        self,
        action: ProposedAction,
        session_allowed_actions: set[ActionType] | None = None,
    ) -> PolicyDecision:
        """Classify a ProposedAction into Tier 1, Tier 2, or Tier 3."""
        action_hash = compute_action_hash(action)
        atype = action.action
        args = action.args

        # 0. On-demand screen capture (read-only)
        if atype == ActionType.CAPTURE_SCREEN:
            return PolicyDecision(
                tier=SecurityTier.TIER_1_AUTO,
                allowed=True,
                reason="On-demand screen capture is read-only.",
                action_hash=action_hash,
            )

        # 1. File / directory actions (ALL Tier 3 hard-blocks evaluated BEFORE any allowlist)
        if atype in {
            ActionType.READ_FILE,
            ActionType.EDIT_FILE,
            ActionType.WRITE_FILE,
            ActionType.DELETE_FILE,
            ActionType.LIST_DIR,
        }:
            raw_path = str(args.get("path", "."))
            resolved = self._canonicalize_path(raw_path)
            if self._is_sensitive_path(resolved):
                return PolicyDecision(
                    tier=SecurityTier.TIER_3_BLOCKED,
                    allowed=False,
                    reason=f"Access to sensitive path {resolved} is hard-blocked (Tier 3).",
                    action_hash=action_hash,
                )

            in_workspace = self._is_within_allowed_roots(resolved)
            if atype in {ActionType.EDIT_FILE, ActionType.WRITE_FILE, ActionType.DELETE_FILE}:
                if not in_workspace:
                    return PolicyDecision(
                        tier=SecurityTier.TIER_3_BLOCKED,
                        allowed=False,
                        reason=(
                            f"Modification outside approved workspace ({resolved}) "
                            "is hard-blocked (Tier 3)."
                        ),
                        action_hash=action_hash,
                    )
                reason = (
                    "File edit inside workspace requires user confirmation."
                    if atype == ActionType.EDIT_FILE
                    else "File modification inside workspace requires user confirmation."
                )
                return self._tier2_or_session_allow(
                    action,
                    reason,
                    action_hash,
                    session_allowed_actions,
                    allow_session_override=True,
                )

            # READ_FILE / LIST_DIR
            if in_workspace:
                return PolicyDecision(
                    tier=SecurityTier.TIER_1_AUTO,
                    allowed=True,
                    reason="Read-only access inside approved workspace.",
                    action_hash=action_hash,
                )
            reason = f"Read outside approved workspace ({resolved}) requires confirmation."
            return self._tier2_or_session_allow(
                action,
                reason,
                action_hash,
                session_allowed_actions,
                allow_session_override=False,
            )

        # 2. Shell command execution (Tier 3 checked FIRST, never bypassed by session allowlist)
        if atype == ActionType.RUN_COMMAND:
            command = str(args.get("command", "")).strip()
            if not command or self._is_tier3_command(command):
                return PolicyDecision(
                    tier=SecurityTier.TIER_3_BLOCKED,
                    allowed=False,
                    reason="Command references sensitive secrets or destructive system operations.",
                    action_hash=action_hash,
                )
            if not _SHELL_METACHAR_RE.search(command) and any(
                pat.match(command) for pat in _SAFE_COMMAND_ALLOWLIST
            ):
                return PolicyDecision(
                    tier=SecurityTier.TIER_1_AUTO,
                    allowed=True,
                    reason="Allowlisted read-only diagnostic command without shell chaining.",
                    action_hash=action_hash,
                )
            reason = "Shell command is outside the read-only allowlist."
            return self._tier2_or_session_allow(
                action,
                reason,
                action_hash,
                session_allowed_actions,
                allow_session_override=True,
            )

        # 3. Browser actions (Tier 3 checked FIRST, never bypassed by session allowlist)
        if atype == ActionType.BROWSER_NAVIGATE:
            url = str(args.get("url", "")).strip()
            lower_url = url.lower()
            if any(lower_url.startswith(scheme) for scheme in _BLOCKED_URL_SCHEMES):
                return PolicyDecision(
                    tier=SecurityTier.TIER_3_BLOCKED,
                    allowed=False,
                    reason=f"Navigation to restricted scheme {url!r} is hard-blocked (Tier 3).",
                    action_hash=action_hash,
                )
            if not (lower_url.startswith("http://") or lower_url.startswith("https://")):
                reason = f"Non-HTTP(S) URL navigation ({url!r}) requires confirmation."
                return self._tier2_or_session_allow(
                    action,
                    reason,
                    action_hash,
                    session_allowed_actions,
                    allow_session_override=False,
                )
            return PolicyDecision(
                tier=SecurityTier.TIER_1_AUTO,
                allowed=True,
                reason="Standard HTTP(S) navigation in isolated managed browser.",
                action_hash=action_hash,
            )

        if atype in {ActionType.BROWSER_EXTRACT, ActionType.BROWSER_CLOSE, ActionType.BROWSER_TYPE}:
            return PolicyDecision(
                tier=SecurityTier.TIER_1_AUTO,
                allowed=True,
                reason="Reversible browser inspection or form input.",
                action_hash=action_hash,
            )

        if atype == ActionType.BROWSER_CLICK:
            selector = str(args.get("selector", ""))
            combined = f"{selector} {action.rationale}"
            if _DESTRUCTIVE_KEYWORDS_RE.search(combined):
                reason = "Browser click appears to trigger submission, deletion, or external send."
                return self._tier2_or_session_allow(
                    action,
                    reason,
                    action_hash,
                    session_allowed_actions,
                    allow_session_override=True,
                )
            return PolicyDecision(
                tier=SecurityTier.TIER_1_AUTO,
                allowed=True,
                reason="Reversible browser click.",
                action_hash=action_hash,
            )

        # 4. OS GUI actions
        if atype in {ActionType.OS_MOVE, ActionType.OS_SCROLL}:
            return PolicyDecision(
                tier=SecurityTier.TIER_1_AUTO,
                allowed=True,
                reason="Non-destructive pointer movement or scroll.",
                action_hash=action_hash,
            )

        if atype == ActionType.OS_HOTKEY:
            keys = tuple(str(k).strip().lower() for k in args.get("keys", []))
            if keys in _HIGH_RISK_HOTKEYS or _DESTRUCTIVE_KEYWORDS_RE.search(action.rationale):
                reason = f"Hotkey chord {keys} has high-impact or irreversible side effects."
                return self._tier2_or_session_allow(
                    action,
                    reason,
                    action_hash,
                    session_allowed_actions,
                    allow_session_override=True,
                )
            return PolicyDecision(
                tier=SecurityTier.TIER_1_AUTO,
                allowed=True,
                reason="Standard keyboard shortcut.",
                action_hash=action_hash,
            )

        if atype in {
            ActionType.OS_CLICK,
            ActionType.OS_DOUBLE_CLICK,
            ActionType.OS_RIGHT_CLICK,
            ActionType.OS_TYPE,
        }:
            if _DESTRUCTIVE_KEYWORDS_RE.search(action.rationale):
                reason = "OS GUI action rationale indicates irreversible submit/send/delete."
                return self._tier2_or_session_allow(
                    action,
                    reason,
                    action_hash,
                    session_allowed_actions,
                    allow_session_override=True,
                )
            return PolicyDecision(
                tier=SecurityTier.TIER_1_AUTO,
                allowed=True,
                reason="Standard desktop GUI interaction.",
                action_hash=action_hash,
            )

        # 5. Control actions
        return PolicyDecision(
            tier=SecurityTier.TIER_1_AUTO,
            allowed=True,
            reason="Agent control flow action.",
            action_hash=action_hash,
        )
