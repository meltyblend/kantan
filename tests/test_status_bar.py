"""Unit tests for the shared Kantan divider + status bar and /effort command."""

from pathlib import Path

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.console import Console

from kantan.config import KantanConfig
from kantan.repl import KantanShell, SlashCommandCompleter
from kantan.status_bar import (
    EFFORT_LEVELS,
    RULE_CHAR,
    build_ptk_prompt_message,
    build_ptk_status_bar,
    get_effort_profile,
    mode_badge,
    render_rich_status_bar,
)
from kantan.types import ExecutionMode


def test_mode_badge_auto_vs_manual_and_dry_run() -> None:
    assert mode_badge(ExecutionMode.AUTO) == ("auto", True)
    assert mode_badge(ExecutionMode.AUTO, dry_run=True) == ("auto (dry-run)", True)
    assert mode_badge(ExecutionMode.DESKTOP) == ("manual (desktop)", False)
    assert mode_badge(ExecutionMode.BROWSER) == ("manual (browser)", False)
    assert mode_badge(ExecutionMode.DESKTOP, dry_run=True) == ("manual (desktop) · dry-run", False)


def test_ptk_status_bar_layout_and_exact_width_fit() -> None:
    cfg = KantanConfig(model="gemma3:4b-it-q8_0", active_alias="gemma", effort="xhigh")

    msg = build_ptk_prompt_message(width=80)
    msg_text = "".join(t for _, t in msg)
    lines = msg_text.splitlines()
    assert lines[0] == RULE_CHAR * 80
    assert lines[1] == "> "

    for width in (45, 80, 120):
        frags = build_ptk_status_bar(cfg, ExecutionMode.AUTO, width=width, include_top_rule=True)
        rendered = "".join(t for _, t in frags)
        rule_line, status_line = rendered.split("\n", 1)
        assert rule_line == RULE_CHAR * width
        assert len(status_line) == width
        assert "auto" in status_line
        assert "gemma" in status_line
        assert "xhigh" in status_line
        if width >= 80:
            assert status_line.startswith("/help for shortcuts")
            assert status_line.endswith("auto · gemma · xhigh")


def test_rich_status_bar_shows_manual_mode_when_not_auto() -> None:
    cfg = KantanConfig(model="qwen3-vl:8b", effort="high")
    console = Console(record=True, width=90)
    render_rich_status_bar(console, cfg, ExecutionMode.DESKTOP)
    text = console.export_text()
    assert "/help for shortcuts" in text
    assert "manual (desktop) · qwen3-vl:8b · high" in text


def test_effort_command_and_autocomplete(tmp_path: Path) -> None:
    for level in EFFORT_LEVELS:
        max_tok, temp, steps = get_effort_profile(level)
        assert max_tok >= 512
        assert 0.0 <= temp <= 1.0
        assert steps >= 8

    completer = SlashCommandCompleter()
    event = CompleteEvent()
    effort_subs = [c.text for c in completer.get_completions(Document("/effort "), event)]
    assert effort_subs == ["low", "medium", "high", "xhigh"]

    cfg = KantanConfig(data_dir=tmp_path / ".kantan", workspace_dir=tmp_path)
    console = Console(record=True, width=90)
    shell = KantanShell(
        config=cfg,
        run_task_fn=lambda *_args: None,
        doctor_fn=lambda *_args: None,
        history_fn=lambda *_args: None,
        clean_fn=lambda *_args: None,
        console=console,
        user_logo_file=tmp_path / "logo.txt",
    )

    assert shell.handle_line("/effort") is True
    assert cfg.effort == "medium"
    assert shell.handle_line("/effort xhigh") is True
    assert cfg.effort == "xhigh"
    assert shell.handle_line("/effort bogus") is True
    assert cfg.effort == "xhigh"


def test_native_ptk_status_bar_container_resizes_without_clipping_effort() -> None:
    from prompt_toolkit.layout import HSplit
    from prompt_toolkit.layout.mouse_handlers import MouseHandlers
    from prompt_toolkit.layout.screen import Screen, WritePosition

    from kantan.status_bar import create_ptk_rule_window, create_ptk_status_bar_container

    cfg = KantanConfig(model="gemma3:4b-it-q8_0", active_alias="gemma3_4bq8", effort="xhigh")
    container = HSplit(
        [
            create_ptk_rule_window("class:prompt.rule"),
            create_ptk_status_bar_container(
                lambda: cfg,
                lambda: ExecutionMode.AUTO,
                get_dry_run=lambda: False,
                include_top_rule=True,
            ),
        ]
    )

    for width in (140, 90, 60, 48, 35, 25):
        scr = Screen(default_char=None, initial_width=width)
        container.write_to_screen(
            scr,
            MouseHandlers(),
            WritePosition(0, 0, width, 3),
            "",
            False,
            None,
        )
        rows = [
            "".join(scr.data_buffer[r][c].char for c in range(width))
            for r in range(3)
        ]
        # Both top and bottom rules match exact live width with zero wrapping
        assert rows[0] == RULE_CHAR * width
        assert rows[1] == RULE_CHAR * width
        # Right-aligned effort text is NEVER cut off at any width
        assert rows[2].endswith(" · xhigh")
        if width >= 48:
            assert rows[2].endswith("auto · gemma3_4bq8 · xhigh")
            assert rows[2].startswith("/help for shortcuts")


def test_compute_reflow_extra_rows_compensates_for_wrapped_top_rule() -> None:
    from prompt_toolkit.data_structures import Point
    from prompt_toolkit.layout.mouse_handlers import MouseHandlers
    from prompt_toolkit.layout.screen import Screen, WritePosition

    from kantan.repl import _compute_reflow_extra_rows
    from kantan.status_bar import create_ptk_rule_window

    # Simulate a 119-column top rule rendered in a 120-column Windows Terminal.
    scr = Screen(default_char=None, initial_width=119)
    create_ptk_rule_window("class:prompt.rule").write_to_screen(
        scr,
        MouseHandlers(),
        WritePosition(0, 0, 119, 1),
        "",
        False,
        None,
    )

    # Cursor on prompt row 1 (`> ` at x=2):
    cursor = Point(x=2, y=1)
    # No wrap when widening or staying >= 119 cols.
    assert _compute_reflow_extra_rows(scr, cursor, 140) == 0
    assert _compute_reflow_extra_rows(scr, cursor, 119) == 0
    # Shrinking to 80 cols wraps 119 chars into 2 physical rows -> +1 extra row.
    assert _compute_reflow_extra_rows(scr, cursor, 80) == 1
    # Shrinking to 50 cols wraps 119 chars into 3 physical rows -> +2 extra rows.
    assert _compute_reflow_extra_rows(scr, cursor, 50) == 2
    # Long typed prompt on row 1 wrapping past 60 cols adds its own wrapped row too.
    assert _compute_reflow_extra_rows(scr, Point(x=90, y=1), 60) == 2
    # Safe when no previous screen exists.
    assert _compute_reflow_extra_rows(None, cursor, 80) == 0
