"""Startup ASCII/Unicode logo loading, persistence, and adaptive Rich banner rendering."""

from pathlib import Path

from rich.cells import cell_len
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

DEFAULT_LOGO = "\n".join(
    [
        "   __             __          ",
        "  / /_____ ____  / /____ ____ ",
        " /  '_/ _ `/ _ \\/ __/ _ `/ _ \\",
        "/_/\\_\\\\_,_/_//_/\\__/\\_,_/_//_/",
    ]
)

_MIN_INFO_WIDTH = 41
_SIDE_GAP = 3
_PANEL_CHROME = 6


def default_user_logo_path() -> Path:
    """Return the persistent user logo file path (~/.kantan/logo.txt)."""
    return Path.home() / ".kantan" / "logo.txt"


def normalize_logo(raw: str) -> str:
    """Normalize line endings and strip leading/trailing empty lines without altering spacing."""
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and lines[0] == "":
        lines.pop(0)
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def measure_logo(logo: str) -> tuple[int, int]:
    """Return (max_cell_width, line_count) for an ASCII/Unicode logo."""
    if not logo:
        return 0, 0
    lines = logo.split("\n")
    max_w = max((cell_len(line) for line in lines), default=0)
    return max_w, len(lines)


def load_logo(
    logo_path: Path | None = None,
    user_logo_file: Path | None = None,
    show_logo: bool = True,
) -> tuple[str | None, str]:
    """Load the active logo using precedence: disabled -> logo_path -> user file -> default."""
    if not show_logo:
        return None, "disabled"

    if logo_path is not None:
        if str(logo_path).strip().lower() in {"none", "off"}:
            return None, "disabled"
        resolved = logo_path.expanduser()
        try:
            if resolved.is_file():
                text = normalize_logo(resolved.read_text(encoding="utf-8", errors="replace"))
                if text:
                    return text, str(resolved)
        except OSError:
            pass
        return DEFAULT_LOGO, "default (fallback)"

    user_file = user_logo_file or default_user_logo_path()
    try:
        if user_file.is_file():
            text = normalize_logo(user_file.read_text(encoding="utf-8", errors="replace"))
            if text:
                return text, str(user_file)
    except OSError:
        pass

    return DEFAULT_LOGO, "default"


def save_user_logo(art: str, user_logo_file: Path | None = None) -> Path:
    """Persist custom ASCII/Unicode art to the user's logo file."""
    normalized = normalize_logo(art)
    if not normalized:
        raise ValueError("Logo art cannot be empty.")
    target = user_logo_file or default_user_logo_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(normalized + "\n", encoding="utf-8")
    return target


def reset_user_logo(user_logo_file: Path | None = None) -> bool:
    """Delete the custom user logo file so the built-in default logo is restored."""
    target = user_logo_file or default_user_logo_path()
    if target.is_file():
        target.unlink()
        return True
    return False


def render_banner(
    console: Console,
    info_lines: list[str],
    title: str,
    logo: str | None,
) -> None:
    """Render startup banner adaptively (side-by-side or stacked) for any logo size."""
    info_markup = "\n".join(info_lines)
    if not logo:
        console.print(Panel(info_markup, title=title, border_style="cyan", expand=False))
        return

    logo_w, _ = measure_logo(logo)
    console_w = console.size.width or 80
    logo_text = Text(logo, style="cyan", no_wrap=True, overflow="crop")

    if logo_w + _SIDE_GAP + _MIN_INFO_WIDTH + _PANEL_CHROME <= console_w:
        grid = Table.grid(padding=(0, _SIDE_GAP))
        grid.add_column(no_wrap=True, vertical="middle")
        grid.add_column(vertical="middle")
        grid.add_row(logo_text, Text.from_markup(info_markup))
        console.print(Panel(grid, title=title, border_style="cyan", expand=False))
    else:
        console.print(logo_text)
        console.print(Panel(info_markup, title=title, border_style="cyan", expand=False))
