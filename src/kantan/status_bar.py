"""Shared Claude Code / agy-style divider and bottom status bar used across Kantan."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from typing import Any, Literal

from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.layout import HSplit, Window
from prompt_toolkit.layout.controls import UIContent, UIControl
from prompt_toolkit.layout.dimension import Dimension
from rich.console import Console
from rich.text import Text

from kantan.config import KantanConfig
from kantan.types import ExecutionMode

EffortLevel = Literal["low", "medium", "high", "xhigh"]
EFFORT_LEVELS: tuple[EffortLevel, ...] = ("low", "medium", "high", "xhigh")

# Mapping: effort -> (max_tokens, temperature, max_tool_steps)
EFFORT_PROFILES: dict[str, tuple[int, float, int]] = {
    "low": (512, 0.1, 8),
    "medium": (2048, 0.2, 16),
    "high": (4096, 0.2, 24),
    "xhigh": (8192, 0.2, 32),
}

DEFAULT_LEFT_HINT = "/help for shortcuts"
RULE_CHAR = "─"

STATUS_BAR_PTK_STYLE: dict[str, str] = {
    "prompt": "bold #58a6ff",
    "prompt.rule": "noreverse bg:default #484f58",
    "bottom-toolbar": "noreverse bg:default #8b949e",
    "bottom-toolbar.text": "noreverse bg:default #8b949e",
    "toolbar.rule": "noreverse bg:default #484f58",
    "toolbar.left": "noreverse bg:default #8b949e",
    "toolbar.left.cmd": "noreverse bg:default #c9d1d9",
    "toolbar.auto": "noreverse bg:default bold #f0883e",
    "toolbar.manual": "noreverse bg:default #79c0ff",
    "toolbar.dry": "noreverse bg:default bold #d29922",
    "toolbar.sep": "noreverse bg:default #484f58",
    "toolbar.model": "noreverse bg:default #c9d1d9",
    "toolbar.effort": "noreverse bg:default #8b949e",
}


def get_effort_profile(effort: str) -> tuple[int, float, int]:
    """Return `(max_tokens, temperature, max_tool_steps)` for an effort level."""
    return EFFORT_PROFILES.get(effort.strip().lower(), EFFORT_PROFILES["medium"])


def terminal_width(default: int = 80) -> int:
    """Return current terminal column width safely."""
    try:
        cols = shutil.get_terminal_size(fallback=(default, 24)).columns
        return max(20, int(cols))
    except OSError:
        return default


def mode_badge(mode: ExecutionMode, *, dry_run: bool = False) -> tuple[str, bool]:
    """Return `(label, is_auto)` indicating whether Kantan is in auto mode or manual mode."""
    is_auto = mode == ExecutionMode.AUTO
    if is_auto:
        label = "auto (dry-run)" if dry_run else "auto"
    else:
        base = f"manual ({mode.value})"
        label = f"{base} · dry-run" if dry_run else base
    return label, is_auto


def active_model_label(config: KantanConfig) -> str:
    """Return the user-friendly active model name (alias when loaded, else raw model id)."""
    return (config.active_alias or config.model or "no-model").strip()


def _truncate(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len == 1:
        return "…"
    return text[: max_len - 1] + "…"


def _layout_status_parts(
    *,
    width: int,
    left_text: str,
    mode_label: str,
    model_label: str,
    effort_label: str,
) -> tuple[str, str, str, str, int]:
    """Fit left hint and right status tokens cleanly onto one single terminal row.

    Prioritizes keeping `effort_label` and `mode_label` completely intact, truncating
    `model_label` and `left_text` gracefully before ever clipping effort.
    """
    safe_w = max(1, width)
    sep = " · "
    right_fixed = len(mode_label) + len(sep) + len(sep) + len(effort_label)

    # First try fitting full left_text + truncated model + mode + effort.
    max_model_w = max(8, safe_w - len(left_text) - right_fixed - 2)
    clipped_model = _truncate(model_label, max_model_w)
    right_len = len(mode_label) + len(sep) + len(clipped_model) + len(sep) + len(effort_label)

    clipped_left = left_text
    if len(clipped_left) + right_len + 1 > safe_w:
        avail_left = max(0, safe_w - right_len - 1)
        # Drop unreadable tiny fragments (< 5 chars, smaller than "/help").
        clipped_left = _truncate(left_text, avail_left) if avail_left >= 5 else ""

    if len(clipped_left) + right_len + (1 if clipped_left else 0) > safe_w:
        min_gap = 1 if clipped_left else 0
        avail_model = safe_w - len(clipped_left) - right_fixed - min_gap
        if avail_model < 4 and clipped_left:
            clipped_left = ""
            avail_model = safe_w - right_fixed
        clipped_model = _truncate(model_label, max(1, avail_model))
        right_len = len(mode_label) + len(sep) + len(clipped_model) + len(sep) + len(effort_label)

    mode_out = mode_label
    if right_len > safe_w:
        avail_mode = max(1, safe_w - len(clipped_model) - len(effort_label) - 2 * len(sep))
        mode_out = _truncate(mode_label, avail_mode)
        right_len = len(mode_out) + len(sep) + len(clipped_model) + len(sep) + len(effort_label)

    if clipped_left:
        pad = max(1, safe_w - len(clipped_left) - right_len)
        if len(clipped_left) + pad + right_len > safe_w:
            clipped_left = ""
            pad = max(0, safe_w - right_len)
    else:
        pad = max(0, safe_w - right_len)

    return clipped_left, mode_out, clipped_model, effort_label, pad


def build_ptk_status_left(left_text: str = DEFAULT_LEFT_HINT) -> StyleAndTextTuples:
    """Build left-side prompt-toolkit fragments for the status bar."""
    if not left_text:
        return []
    if left_text.startswith("/help"):
        rest = left_text[len("/help") :]
        frags: StyleAndTextTuples = [("class:toolbar.left.cmd", "/help")]
        if rest:
            frags.append(("class:toolbar.left", rest))
        return frags
    return [("class:toolbar.left", left_text)]


def build_ptk_status_right(
    config: KantanConfig,
    mode: ExecutionMode,
    *,
    dry_run: bool = False,
) -> StyleAndTextTuples:
    """Build right-side prompt-toolkit fragments (`auto · model · effort`) with zero clipping."""
    mode_label, is_auto = mode_badge(mode, dry_run=dry_run)
    model_label = active_model_label(config)
    effort_label = config.effort

    mode_cls = "class:toolbar.auto" if is_auto else "class:toolbar.manual"
    if dry_run:
        mode_cls = "class:toolbar.dry"

    return [
        ("class:toolbar.left", " "),
        (mode_cls, mode_label),
        ("class:toolbar.sep", " · "),
        ("class:toolbar.model", model_label),
        ("class:toolbar.sep", " · "),
        ("class:toolbar.effort", effort_label),
    ]


def create_ptk_rule_window(style_class: str = "class:prompt.rule") -> Window:
    """Create a native 1-row prompt-toolkit horizontal rule that adapts live on every resize."""
    return Window(
        height=Dimension.exact(1),
        char=RULE_CHAR,
        style=style_class,
    )


class _StatusBarControl(UIControl):
    """Single-row status bar control rendered against the exact live prompt-toolkit width."""

    def __init__(
        self,
        get_config: Callable[[], KantanConfig],
        get_mode: Callable[[], ExecutionMode],
        *,
        get_dry_run: Callable[[], bool] | None = None,
        left_text: str = DEFAULT_LEFT_HINT,
    ) -> None:
        self._get_config = get_config
        self._get_mode = get_mode
        self._get_dry_run = get_dry_run
        self._left_text = left_text

    def preferred_width(self, max_available_width: int) -> int | None:
        return max_available_width

    def preferred_height(
        self,
        width: int,
        max_available_height: int,
        wrap_lines: bool,
        get_line_prefix: Any,
    ) -> int | None:
        return 1

    def create_content(self, width: int, height: int) -> UIContent:
        safe_width = max(1, width)
        dry_run = bool(self._get_dry_run()) if self._get_dry_run is not None else False
        fragments = build_ptk_status_bar(
            self._get_config(),
            self._get_mode(),
            width=safe_width,
            dry_run=dry_run,
            left_text=self._left_text,
            include_top_rule=False,
        )
        return UIContent(
            get_line=lambda i: fragments if i == 0 else [],
            line_count=1,
            show_cursor=False,
        )


def create_ptk_status_bar_container(
    get_config: Callable[[], KantanConfig],
    get_mode: Callable[[], ExecutionMode],
    *,
    get_dry_run: Callable[[], bool] | None = None,
    left_text: str = DEFAULT_LEFT_HINT,
    include_top_rule: bool = True,
) -> HSplit:
    """Create a resize-safe native prompt-toolkit divider + left/right status bar container."""
    status_row = Window(
        content=_StatusBarControl(
            get_config,
            get_mode,
            get_dry_run=get_dry_run,
            left_text=left_text,
        ),
        height=Dimension.exact(1),
        wrap_lines=False,
        style="class:bottom-toolbar",
    )
    children = (
        [create_ptk_rule_window("class:toolbar.rule"), status_row]
        if include_top_rule
        else [status_row]
    )
    return HSplit(children)


def build_ptk_prompt_message(width: int | None = None) -> StyleAndTextTuples:
    """Build the top horizontal divider rule and crisp `> ` input prompt for explicit width."""
    w = max(20, width if width is not None else terminal_width())
    return [
        ("class:prompt.rule", RULE_CHAR * w + "\n"),
        ("class:prompt", "> "),
    ]


def build_ptk_status_bar(
    config: KantanConfig,
    mode: ExecutionMode,
    *,
    width: int | None = None,
    dry_run: bool = False,
    left_text: str = DEFAULT_LEFT_HINT,
    include_top_rule: bool = True,
) -> StyleAndTextTuples:
    """Build prompt-toolkit formatted fragments for the bottom divider + left/right status bar."""
    w = max(1, width if width is not None else terminal_width())
    mode_label, is_auto = mode_badge(mode, dry_run=dry_run)
    model_label = active_model_label(config)
    effort_label = config.effort

    left_out, mode_out, model_out, effort_out, pad = _layout_status_parts(
        width=w,
        left_text=left_text,
        mode_label=mode_label,
        model_label=model_label,
        effort_label=effort_label,
    )

    fragments: StyleAndTextTuples = []
    if include_top_rule:
        fragments.append(("class:toolbar.rule", RULE_CHAR * w + "\n"))

    if left_out:
        fragments.extend(build_ptk_status_left(left_out))

    if pad > 0:
        fragments.append(("class:toolbar.left", " " * pad))

    mode_cls = "class:toolbar.auto" if is_auto else "class:toolbar.manual"
    if dry_run:
        mode_cls = "class:toolbar.dry"

    fragments.extend(
        [
            (mode_cls, mode_out),
            ("class:toolbar.sep", " · "),
            ("class:toolbar.model", model_out),
            ("class:toolbar.sep", " · "),
            ("class:toolbar.effort", effort_out),
        ]
    )
    return fragments


def render_rich_status_bar(
    console: Console,
    config: KantanConfig,
    mode: ExecutionMode,
    *,
    dry_run: bool = False,
    left_text: str = DEFAULT_LEFT_HINT,
    include_top_rule: bool = True,
) -> None:
    """Render the same divider + left/right status bar via Rich for non-TTY or one-shot views."""
    w = max(20, console.width)
    mode_label, is_auto = mode_badge(mode, dry_run=dry_run)
    model_label = active_model_label(config)
    effort_label = config.effort

    left_out, mode_out, model_out, effort_out, pad = _layout_status_parts(
        width=w,
        left_text=left_text,
        mode_label=mode_label,
        model_label=model_label,
        effort_label=effort_label,
    )

    if include_top_rule:
        console.print(Text(RULE_CHAR * w, style="#484f58"))

    row = Text()
    if left_out:
        if left_out.startswith("/help"):
            row.append("/help", style="#c9d1d9")
            if len(left_out) > len("/help"):
                row.append(left_out[len("/help") :], style="#8b949e")
        else:
            row.append(left_out, style="#8b949e")
    if pad > 0:
        row.append(" " * pad)

    if dry_run:
        mode_style = "bold #d29922"
    elif is_auto:
        mode_style = "bold #f0883e"
    else:
        mode_style = "#79c0ff"

    row.append(mode_out, style=mode_style)
    row.append(" · ", style="#484f58")
    row.append(model_out, style="#c9d1d9")
    row.append(" · ", style="#484f58")
    row.append(effort_out, style="#8b949e")
    console.print(row)
