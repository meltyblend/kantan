"""Claude Code / agy-style terminal UI helpers and live streaming renderer for Kantan."""

from collections.abc import Callable
from types import TracebackType

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.status import Status

from kantan.inference.prompts import StreamToolFilter
from kantan.security.policy_gate import PolicyDecision
from kantan.types import ActionResult, ActionType, ApprovalChoice, ProposedAction, SecurityTier

_MAX_HEADER_ARG = 64
_MAX_SUMMARY_LEN = 100


def _truncate_inline(text: str, max_len: int) -> str:
    """Collapse internal whitespace to a single line and truncate with ellipsis."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_len:
        return collapsed
    return collapsed[: max(1, max_len - 3)].rstrip() + "..."


def _first_nonempty_line(text: str) -> str:
    """Return the first non-empty line of text, or empty string if none."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def _decision_action_label(decision: PolicyDecision) -> str:
    """Extract a clean action name from a PolicyDecision safely."""
    if decision.diff is not None:
        return decision.diff.action.value
    action_obj = getattr(decision, "action", None)
    if action_obj is not None:
        inner = getattr(action_obj, "action", action_obj)
        return str(getattr(inner, "value", inner))
    return "this action"


def format_tool_header(action: ProposedAction) -> str:
    """Format a compact Claude Code-style tool header such as `Read(README.md)`."""
    atype = action.action
    args = action.args

    if atype == ActionType.READ_FILE:
        return f"Read({_truncate_inline(str(args.get('path', '')), _MAX_HEADER_ARG)})"
    if atype == ActionType.EDIT_FILE:
        return f"Edit({_truncate_inline(str(args.get('path', '')), _MAX_HEADER_ARG)})"
    if atype == ActionType.WRITE_FILE:
        return f"Write({_truncate_inline(str(args.get('path', '')), _MAX_HEADER_ARG)})"
    if atype == ActionType.DELETE_FILE:
        return f"Delete({_truncate_inline(str(args.get('path', '')), _MAX_HEADER_ARG)})"
    if atype == ActionType.LIST_DIR:
        raw_path = str(args.get("path") or ".").strip() or "."
        return f"List({_truncate_inline(raw_path, _MAX_HEADER_ARG)})"
    if atype == ActionType.RUN_COMMAND:
        cmd = _truncate_inline(str(args.get("command", "")), _MAX_HEADER_ARG)
        return f"Bash({cmd})"
    if atype == ActionType.CAPTURE_SCREEN:
        return "Screen(capture)"

    if atype == ActionType.BROWSER_NAVIGATE:
        url = _truncate_inline(str(args.get("url", "")), _MAX_HEADER_ARG)
        return f"Browse({url})"
    if atype == ActionType.BROWSER_CLICK:
        sel = _truncate_inline(str(args.get("selector", "")), _MAX_HEADER_ARG)
        return f"Browser(click {sel})"
    if atype == ActionType.BROWSER_TYPE:
        sel = _truncate_inline(str(args.get("selector", "")), _MAX_HEADER_ARG)
        return f"Browser(type {sel})"
    if atype == ActionType.BROWSER_EXTRACT:
        return "Browser(extract DOM)"
    if atype == ActionType.BROWSER_CLOSE:
        return "Browser(close)"

    if atype == ActionType.OS_CLICK:
        return f"Desktop(click {args.get('x', 0)}, {args.get('y', 0)})"
    if atype == ActionType.OS_DOUBLE_CLICK:
        return f"Desktop(double-click {args.get('x', 0)}, {args.get('y', 0)})"
    if atype == ActionType.OS_RIGHT_CLICK:
        return f"Desktop(right-click {args.get('x', 0)}, {args.get('y', 0)})"
    if atype == ActionType.OS_TYPE:
        txt = _truncate_inline(str(args.get("text", "")), 40)
        return f"Desktop(type {txt!r})"
    if atype == ActionType.OS_HOTKEY:
        keys = "+".join(str(k) for k in args.get("keys", []))
        return f"Desktop(hotkey {keys})"
    if atype == ActionType.OS_SCROLL:
        delta_y = args.get("delta_y", -3)
        return f"Desktop(scroll {delta_y} at {args.get('x', 0)}, {args.get('y', 0)})"
    if atype == ActionType.OS_MOVE:
        return f"Desktop(move {args.get('x', 0)}, {args.get('y', 0)})"

    if atype == ActionType.WAIT:
        return f"Wait({args.get('seconds', 1.0)}s)"
    if atype == ActionType.MILESTONE_COMPLETE:
        title = _truncate_inline(str(args.get("title", "milestone")), _MAX_HEADER_ARG)
        return f"Milestone({title})"

    return f"{atype.value}()"


def summarize_tool_result(action: ProposedAction, result: ActionResult) -> str:
    """Build a concise 1-line summary (<= 100 chars) for a tool execution result."""
    if not result.ok:
        err_text = result.error or result.output or "Action failed"
        first = _first_nonempty_line(err_text) or err_text
        return _truncate_inline(first, _MAX_SUMMARY_LEN)

    atype = action.action
    meta = result.metadata

    if atype == ActionType.READ_FILE:
        if not result.output:
            return "Read 0 lines"
        line_count = len(result.output.splitlines())
        unit = "line" if line_count == 1 else "lines"
        return f"Read {line_count} {unit}"

    if atype == ActionType.EDIT_FILE:
        if "added_lines" in meta and "removed_lines" in meta:
            display_path = str(action.args.get("path") or meta.get("path") or "file")
            added = int(meta["added_lines"])
            removed = int(meta["removed_lines"])
            return _truncate_inline(
                f"Edited {display_path} (+{added}/-{removed} lines)",
                _MAX_SUMMARY_LEN,
            )
        first = _first_nonempty_line(result.output) or "Edited file"
        return _truncate_inline(first, _MAX_SUMMARY_LEN)

    if atype == ActionType.WRITE_FILE:
        display_path = str(action.args.get("path") or "")
        if display_path and "content" in action.args:
            content = str(action.args.get("content") or "")
            line_count = len(content.splitlines())
            unit = "line" if line_count == 1 else "lines"
            return _truncate_inline(
                f"Wrote {display_path} ({line_count} {unit})",
                _MAX_SUMMARY_LEN,
            )
        first = _first_nonempty_line(result.output) or "Wrote file"
        return _truncate_inline(first, _MAX_SUMMARY_LEN)

    if atype == ActionType.DELETE_FILE:
        display_path = str(action.args.get("path") or "")
        if display_path:
            return _truncate_inline(f"Deleted {display_path}", _MAX_SUMMARY_LEN)
        first = _first_nonempty_line(result.output) or "Deleted file"
        return _truncate_inline(first, _MAX_SUMMARY_LEN)

    if atype == ActionType.LIST_DIR:
        if "count" in meta:
            count = int(meta["count"])
        elif result.output.strip() == "<empty directory>" or not result.output.strip():
            count = 0
        else:
            count = len([ln for ln in result.output.splitlines() if ln.strip()])
        unit = "item" if count == 1 else "items"
        return f"{count} {unit}"

    if atype == ActionType.RUN_COMMAND:
        if "returncode" in meta:
            rc = int(meta["returncode"])
            first = _first_nonempty_line(result.output)
            if first and first != f"(exit code {rc})":
                return _truncate_inline(f"Exit {rc} · {first}", _MAX_SUMMARY_LEN)
            return f"Exit {rc}"
        first = _first_nonempty_line(result.output) or "Exit 0"
        return _truncate_inline(first, _MAX_SUMMARY_LEN)

    if atype == ActionType.CAPTURE_SCREEN:
        if "width" in meta and "height" in meta:
            health = str(meta.get("health", "OK"))
            return _truncate_inline(
                f"Captured {meta['width']}x{meta['height']} ({health})",
                _MAX_SUMMARY_LEN,
            )
        first = _first_nonempty_line(result.output) or "Captured screen"
        return _truncate_inline(first, _MAX_SUMMARY_LEN)

    first = _first_nonempty_line(result.output) or "Done"
    return _truncate_inline(first, _MAX_SUMMARY_LEN)


def render_tool_result(
    console: Console,
    action: ProposedAction,
    result: ActionResult,
    *,
    verbose: bool = False,
    latency_ms: float = 0.0,
    tier: SecurityTier | None = None,
) -> None:
    """Render a compact Claude Code-style tool status block to the console."""
    header = format_tool_header(action)
    if (
        action.action == ActionType.CAPTURE_SCREEN
        and result.ok
        and "width" in result.metadata
        and "height" in result.metadata
    ):
        dims = f"{result.metadata['width']}x{result.metadata['height']}"
        win_title = str(result.metadata.get("window_title") or "").strip()
        if win_title:
            header = f"Screen({dims} · {_truncate_inline(win_title, 40)})"
        else:
            header = f"Screen({dims})"

    summary = summarize_tool_result(action, result)
    meta_suffix = ""
    if verbose:
        parts = [f"{latency_ms:.0f} ms"]
        if tier is not None:
            parts.append(tier.value)
        meta_suffix = f" [dim]({escape(' · '.join(parts))})[/dim]"

    if result.ok:
        console.print(f"[bold green]●[/bold green] [bold]{escape(header)}[/bold]{meta_suffix}")
        console.print(f"  [dim]⎿[/dim]  {escape(summary)}")
    else:
        console.print(f"[bold red]✖[/bold red] [bold]{escape(header)}[/bold]{meta_suffix}")
        console.print(f"  [dim]⎿[/dim]  [red]{escape(summary)}[/red]")


def render_blocked_tool(console: Console, action: ProposedAction, reason: str) -> None:
    """Render a Tier 3 policy-blocked tool block."""
    header = format_tool_header(action)
    console.print(f"[bold red]✖[/bold red] [bold]Blocked {escape(header)}[/bold]")
    console.print(f"  [dim]⎿[/dim]  [red]{escape(reason)}[/red]")


def render_assistant_markdown(console: Console, text: str) -> None:
    """Render non-empty assistant Markdown prose with clean vertical spacing."""
    cleaned = text.strip()
    if not cleaned:
        return
    console.print()
    console.print(Markdown(cleaned))
    console.print()


def render_approval_panel(console: Console, decision: PolicyDecision) -> None:
    """Render a yellow-bordered Tier 2 confirmation panel with colorized unified diff."""
    lines: list[str] = []
    diff = decision.diff

    if diff is not None:
        lines.append(f"[bold]Action:[/bold] {escape(diff.summary)}")
        lines.append(f"[bold]Target:[/bold] {escape(diff.target)}")
        rationale = diff.details.get("rationale", "").strip()
        if rationale:
            lines.append(f"[bold]Rationale:[/bold] {escape(rationale)}")
        lines.append(f"[bold yellow]Reason:[/bold yellow] {escape(decision.reason)}")

        for key, value in diff.details.items():
            if key == "rationale":
                continue
            if key == "content_preview" and diff.diff_lines:
                continue
            lines.append(f"[bold]{escape(key)}:[/bold] {escape(value)}")

        if diff.diff_lines:
            lines.append("")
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
    else:
        lines.append(f"[bold yellow]Reason:[/bold yellow] {escape(decision.reason)}")

    lines.append(f"[dim]Action Hash: {escape(decision.action_hash[:12])}[/dim]")

    console.print(
        Panel(
            "\n".join(lines),
            title="[bold yellow]Allow Action? (Tier 2)[/bold yellow]",
            border_style="yellow",
        )
    )


def prompt_chat_approval(
    console: Console,
    decision: PolicyDecision,
    *,
    input_fn: Callable[[str], str] | None = None,
) -> tuple[ApprovalChoice, str]:
    """Display the Tier 2 approval panel and prompt for once/always/no/redirect."""
    render_approval_panel(console, decision)
    action_label = _decision_action_label(decision)
    prompt_text = (
        f"[y] Yes once  [a] Always allow {action_label} this session  [n] No / redirect: "
    )

    try:
        if input_fn is not None:
            raw = input_fn(prompt_text)
        else:
            raw = console.input(escape(prompt_text))
    except (EOFError, KeyboardInterrupt):
        return ApprovalChoice.STOP, ""

    text = raw.strip()
    if not text:
        return ApprovalChoice.SKIP, ""

    lower = text.lower()
    if lower in {"y", "yes"}:
        return ApprovalChoice.APPROVE, ""
    if lower in {"a", "always"}:
        return ApprovalChoice.ALWAYS, ""
    if lower in {"q", "quit", "stop"}:
        return ApprovalChoice.STOP, ""
    if lower in {"n", "no"}:
        return ApprovalChoice.SKIP, ""

    parts = text.split(None, 1)
    if len(parts) == 2 and parts[0].lower() in {"n", "no"}:
        return ApprovalChoice.SKIP, parts[1].strip()

    return ApprovalChoice.SKIP, text


class LiveChatStream:
    """Context manager that streams filtered Markdown prose with a Thinking spinner on TTY."""

    def __init__(
        self,
        console: Console,
        model_label: str,
        *,
        refresh_per_second: float = 12.0,
    ) -> None:
        self.console = console
        self.model_label = model_label
        self._refresh_per_second = refresh_per_second
        self._status: Status | None = None
        self._live: Live | None = None
        self._prose_chunks: list[str] = []
        self._has_non_ws_prose = False
        self._streamed_live = False
        self._finished = False
        self._filter = StreamToolFilter(on_prose=self._handle_prose)

    @property
    def prose_text(self) -> str:
        """Accumulated prose emitted by StreamToolFilter."""
        return "".join(self._prose_chunks)

    @property
    def streamed_live(self) -> bool:
        """True if live Markdown rendering was already drawn to an interactive terminal."""
        return self._streamed_live

    @property
    def suppressed_tool(self) -> bool:
        """True if a tool call block or bare JSON tool call was suppressed."""
        return self._filter.suppressed_tool

    def _stop_status(self) -> None:
        if self._status is not None:
            try:
                self._status.stop()
            finally:
                self._status = None

    def _stop_live(self, *, trailing_newline: bool) -> None:
        if self._live is not None:
            try:
                self._live.stop()
            finally:
                self._live = None
            if trailing_newline:
                self.console.print()

    def _handle_prose(self, chunk: str) -> None:
        if not chunk:
            return
        self._prose_chunks.append(chunk)

        if not self._has_non_ws_prose:
            if not chunk.strip():
                return
            self._has_non_ws_prose = True
            self._stop_status()
            if self.console.is_terminal:
                self.console.print()
                self._live = Live(
                    Markdown(self.prose_text.strip()),
                    console=self.console,
                    refresh_per_second=self._refresh_per_second,
                    transient=False,
                )
                self._live.start()
                self._streamed_live = True
            return

        if self._live is not None:
            self._live.update(Markdown(self.prose_text.strip()))

    def on_token(self, chunk: str) -> None:
        """Feed one streamed token chunk through the incremental tool filter."""
        self._filter.feed(chunk)

    def __call__(self, chunk: str) -> None:
        """Allow passing the stream instance directly as an `on_token` callback."""
        self.on_token(chunk)

    def finish(self) -> str:
        """Flush buffered prose, stop spinner/live view, and return trimmed prose text."""
        if self._finished:
            return self.prose_text.strip()
        self._finished = True
        self._filter.finish()
        self._stop_status()
        cleaned = self.prose_text.strip()
        if self._live is not None:
            if cleaned:
                self._live.update(Markdown(cleaned))
            self._stop_live(trailing_newline=True)
        return cleaned

    def __enter__(self) -> "LiveChatStream":
        if self.console.is_terminal:
            self._status = self.console.status(
                f"[dim]Thinking ({escape(self.model_label)})...[/dim]",
                spinner="dots",
            )
            self._status.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        if exc_type is not None:
            self._stop_status()
            self._stop_live(trailing_newline=False)
            return
        self.finish()


__all__ = [
    "LiveChatStream",
    "format_tool_header",
    "prompt_chat_approval",
    "render_approval_panel",
    "render_assistant_markdown",
    "render_blocked_tool",
    "render_tool_result",
    "summarize_tool_result",
]
