"""Tests for adaptive startup ASCII/Unicode logo loading and rendering."""

from pathlib import Path

from rich.console import Console

from kantan.banner import (
    DEFAULT_LOGO,
    load_logo,
    measure_logo,
    normalize_logo,
    render_banner,
    reset_user_logo,
    save_user_logo,
)


def test_default_logo_dimensions_and_rendering() -> None:
    w, h = measure_logo(DEFAULT_LOGO)
    assert h == 4
    assert w > 0

    console = Console(record=True, width=100)
    render_banner(console, ["Workspace: /demo", "Mode: auto"], "kantan v0.1.0", DEFAULT_LOGO)
    out = console.export_text()
    assert "kantan v0.1.0" in out
    assert "Workspace: /demo" in out
    assert "/_/\\_\\\\_,_/_//_/\\__/\\_,_/_//_/" in out


def test_small_logo_with_brackets_never_breaks_rich_markup() -> None:
    small_art = "\n".join(
        [
            "  /\\_/\\  ",
            " ( o.o ) ",
            " [> ^ <] ",
            "  -----  ",
        ]
    )
    console = Console(record=True, width=100)
    render_banner(console, ["Workspace: /demo"], "kantan", small_art)
    out = console.export_text()
    assert "[> ^ <]" in out
    assert "Workspace: /demo" in out


def test_large_anime_ascii_art_switches_between_stacked_and_side_by_side() -> None:
    # Wide 75-col x 22-row anime-style block
    wide_art = "\n".join(f"line-{i:02d} " + ("*" * 67) for i in range(22))

    # Narrower terminal (90 cols) -> stacked layout (logo above info panel, no squished text)
    narrow_console = Console(record=True, width=90)
    render_banner(
        narrow_console,
        ["Workspace: C:/very/long/workspace/path", "Mode: auto"],
        "kantan",
        wide_art,
    )
    narrow_out = narrow_console.export_text()
    assert "line-00 " + ("*" * 67) in narrow_out
    assert "Workspace: C:/very/long/workspace/path" in narrow_out

    # Wide terminal (140 cols) -> side-by-side inside Panel
    wide_console = Console(record=True, width=140)
    render_banner(wide_console, ["Workspace: /demo", "Mode: auto"], "kantan", wide_art)
    wide_out = wide_console.export_text()
    assert "line-21" in wide_out
    assert "Workspace: /demo" in wide_out


def test_oversized_logo_on_extra_narrow_terminal_does_not_crash() -> None:
    huge_art = "\n".join("X" * 120 for _ in range(30))
    tiny_console = Console(record=True, width=40)
    render_banner(tiny_console, ["Workspace: /demo"], "kantan", huge_art)
    out = tiny_console.export_text()
    assert "Workspace: /demo" in out


def test_logo_precedence_save_and_reset(tmp_path: Path) -> None:
    user_file = tmp_path / "user_logo.txt"
    override_file = tmp_path / "override.txt"
    override_file.write_text("OVERRIDE_ART\n", encoding="utf-8")

    # Disabled
    logo, src = load_logo(logo_path=None, user_logo_file=user_file, show_logo=False)
    assert logo is None
    assert src == "disabled"

    # Default when no user file exists
    logo, src = load_logo(logo_path=None, user_logo_file=user_file, show_logo=True)
    assert logo == DEFAULT_LOGO
    assert src == "default"

    # Save user file
    saved_path = save_user_logo("\n  CUSTOM  \n\n", user_logo_file=user_file)
    assert saved_path == user_file
    logo, src = load_logo(logo_path=None, user_logo_file=user_file, show_logo=True)
    assert logo == "  CUSTOM  "
    assert src == str(user_file)

    # Explicit logo_path overrides user file
    logo, src = load_logo(logo_path=override_file, user_logo_file=user_file, show_logo=True)
    assert logo == "OVERRIDE_ART"
    assert src == str(override_file)

    # Reset removes user file
    assert reset_user_logo(user_logo_file=user_file) is True
    assert reset_user_logo(user_logo_file=user_file) is False
    assert normalize_logo("\r\n  A  \r\n\r\n") == "  A  "
