"""Interactive Claude Code / agy-style REPL shell for Kantan CLI."""

import shlex
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from prompt_toolkit import PromptSession
from prompt_toolkit.application import Application
from prompt_toolkit.application.current import get_app
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.data_structures import Point
from prompt_toolkit.document import Document
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.filters import is_done
from prompt_toolkit.history import FileHistory, History, InMemoryHistory
from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.screen import Screen
from prompt_toolkit.output import Output
from prompt_toolkit.shortcuts import CompleteStyle
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from kantan import __version__
from kantan.banner import (
    default_user_logo_path,
    load_logo,
    measure_logo,
    render_banner,
    reset_user_logo,
    save_user_logo,
)
from kantan.config import KantanConfig
from kantan.inference.bestfit import (
    parse_bestfit_repl_arg,
    render_bestfit_usage,
    run_bestfit,
)
from kantan.status_bar import (
    DEFAULT_LEFT_HINT,
    EFFORT_LEVELS,
    RULE_CHAR,
    STATUS_BAR_PTK_STYLE,
    create_ptk_rule_window,
    create_ptk_status_bar_container,
    render_rich_status_bar,
)
from kantan.types import ExecutionMode

RunTaskFn = Callable[[KantanConfig, str, ExecutionMode, bool], None]
ChatFn = Callable[[KantanConfig, str, bool, ExecutionMode, bool, bool], None]
DoctorFn = Callable[[KantanConfig], None]
HistoryFn = Callable[[KantanConfig, int], None]
CleanFn = Callable[[KantanConfig], None]
BestfitFn = Callable[[KantanConfig, str], None]
LoadFn = Callable[[KantanConfig, str], None]
UnloadFn = Callable[[KantanConfig], None]
RenameFn = Callable[[KantanConfig, str, str], None]
NewChatFn = Callable[[], None]
CompactFn = Callable[[], str]
ContextStatsFn = Callable[[], dict[str, Any]]
ModelNamesFn = Callable[[], list[tuple[str, str]]]
CleanupFn = Callable[[], None]

SLASH_COMMANDS: list[tuple[str, str]] = [
    ("/help", "Show available commands"),
    ("/bestfit", "Find, search, download, and name the best local VLM"),
    ("/load", "Load a named local model onto GPU (or list saved models)"),
    ("/unload", "Unload the active local model to free GPU VRAM"),
    ("/rename", "Rename a saved model alias (/rename <old> <new>)"),
    ("/new", "Start a fresh conversation and clear chat history"),
    ("/compact", "Compact conversation history to free context window"),
    ("/context", "Show turns, token budget usage, and active model"),
    ("/screen", "Capture a fresh desktop screenshot and send with your message"),
    ("/doctor", "Run environment, capture, Playwright, and VLM diagnostics"),
    ("/logo", "View or customize startup ASCII/Unicode art"),
    ("/mode", "View or switch execution mode (auto|desktop|browser)"),
    ("/effort", "View or switch reasoning effort (low|medium|high|xhigh)"),
    ("/model", "View or switch raw VLM model identifier"),
    ("/url", "View or switch VLM base URL"),
    ("/workspace", "View or switch approved workspace directory"),
    ("/dry-run", "Toggle or set dry-run mode (on|off)"),
    ("/verbose", "Toggle detailed tool latency and tier logs (on|off)"),
    ("/history", "Show recent tasks from the SQLite Task Ledger"),
    ("/clean", "Sweep leftover temporary screenshot directories"),
    ("/clear", "Clear the terminal screen"),
    ("/exit", "Exit the interactive CLI"),
    ("/quit", "Exit the interactive CLI"),
]

SUBCOMMAND_COMPLETIONS: dict[str, list[tuple[str, str]]] = {
    "/bestfit": [
        ("search", "Search curated & Hugging Face models for your hardware"),
        ("local", "List and activate models already installed locally"),
        ("hardware", "Show detected GPU, VRAM, RAM, disk, and local runtimes"),
    ],
    "/load": [
        ("list", "List all named local models"),
        ("unload", "Free GPU VRAM by unloading the active model"),
        ("rename", "Rename a saved model alias"),
        ("remove", "Remove a saved model alias (keeps files on disk)"),
    ],
    "/logo": [
        ("set", "Save ASCII/Unicode art from a file"),
        ("paste", "Paste multi-line art directly in the terminal"),
        ("reset", "Restore the built-in default logo"),
        ("off", "Hide the startup logo"),
        ("on", "Show the startup logo"),
    ],
    "/mode": [
        ("auto", "Use local tools, browser, or desktop automatically"),
        ("desktop", "Target desktop screen & mouse/keyboard"),
        ("browser", "Target isolated Playwright Chromium"),
    ],
    "/effort": [
        ("low", "Fast & concise (512 max tokens, 8 max tool steps)"),
        ("medium", "Balanced default (2048 max tokens, 16 max tool steps)"),
        ("high", "Thorough reasoning (4096 max tokens, 24 max tool steps)"),
        ("xhigh", "Maximum depth (8192 max tokens, 32 max tool steps)"),
    ],
    "/dry-run": [
        ("on", "Preview actions without executing them"),
        ("off", "Execute approved actions normally"),
    ],
    "/verbose": [
        ("on", "Show step latency and security tier details"),
        ("off", "Keep tool traces compact (default)"),
    ],
}

_PROMPT_STYLE = Style.from_dict(
    {
        **STATUS_BAR_PTK_STYLE,
        "completion-menu": "bg:#161b22 #c9d1d9",
        "completion-menu.completion": "bg:#161b22 #79c0ff",
        "completion-menu.completion.current": "bg:#1f6feb #ffffff bold",
        "completion-menu.meta.completion": "bg:#161b22 #8b949e",
        "completion-menu.meta.completion.current": "bg:#1f6feb #e6edf3",
        "scrollbar.background": "bg:#0d1117",
        "scrollbar.button": "bg:#30363d",
    }
)


def _actual_terminal_columns(output: Output) -> int:
    """Return physical terminal wrap width (accounting for Win32Output's -1 column margin)."""
    if hasattr(output, "get_win32_screen_buffer_info"):
        try:
            info = output.get_win32_screen_buffer_info()
            return max(1, int(info.srWindow.Right - info.srWindow.Left + 1))
        except Exception:
            pass
    try:
        return max(1, int(output.get_size().columns))
    except Exception:
        return 80


def _compute_reflow_extra_rows(
    prev_screen: Screen | None,
    cursor_pos: Point,
    new_columns: int,
) -> int:
    """Compute extra physical rows added above `cursor_pos` when the terminal narrows."""
    if prev_screen is None or new_columns <= 0:
        return 0
    extra = 0
    for row_idx in range(max(0, cursor_pos.y)):
        row_cells = prev_screen.data_buffer.get(row_idx)
        if not row_cells:
            continue
        max_col = max(
            (
                col + (cell.width or 1)
                for col, cell in row_cells.items()
                if cell.char != " " or cell.style
            ),
            default=0,
        )
        if max_col > new_columns:
            extra += (max_col - 1) // new_columns
    if cursor_pos.x > 0 and cursor_pos.x >= new_columns:
        extra += cursor_pos.x // new_columns
    return extra


class _KantanPromptSession(PromptSession[str]):
    """Resize-safe PromptSession with native top/bottom horizontal rules and flush-right status."""

    def __init__(
        self,
        *args: Any,
        get_config: Callable[[], KantanConfig],
        get_mode: Callable[[], ExecutionMode],
        get_dry_run: Callable[[], bool],
        **kwargs: Any,
    ) -> None:
        self._get_config = get_config
        self._get_mode = get_mode
        self._get_dry_run = get_dry_run
        super().__init__(*args, **kwargs)

    def _create_layout(self) -> Layout:
        base_layout = super()._create_layout()
        top_rule = ConditionalContainer(
            create_ptk_rule_window("class:prompt.rule"),
            filter=~is_done,
        )
        bottom_bar = ConditionalContainer(
            create_ptk_status_bar_container(
                self._get_config,
                self._get_mode,
                get_dry_run=self._get_dry_run,
                left_text=DEFAULT_LEFT_HINT,
                include_top_rule=True,
            ),
            filter=~is_done,
        )
        return Layout(
            HSplit([top_rule, base_layout.container, bottom_bar]),
            focused_element=base_layout.current_window,
        )

    def _create_application(
        self, editing_mode: EditingMode, erase_when_done: bool
    ) -> Application[str]:
        app = super()._create_application(editing_mode, erase_when_done)
        # Poll resize 5x faster on Windows so drag-resizing feels responsive.
        app.terminal_size_polling_interval = 0.1

        orig_on_resize = app._on_resize

        def _on_resize_with_reflow_compensation() -> None:
            if not app.full_screen:
                actual_cols = _actual_terminal_columns(app.output)
                extra_rows = _compute_reflow_extra_rows(
                    app.renderer._last_screen,
                    app.renderer._cursor_pos,
                    actual_cols,
                )
                if extra_rows > 0:
                    app.output.cursor_up(extra_rows)
            orig_on_resize()

        app._on_resize = _on_resize_with_reflow_compensation  # type: ignore[method-assign]
        return app

    def _get_default_buffer_control_height(self) -> Dimension:
        app = get_app()
        if app.is_done:
            return Dimension()
        comp_state = self.default_buffer.complete_state
        if comp_state is not None and comp_state.completions:
            needed = min(self.reserve_space_for_menu, len(comp_state.completions) + 1)
            return Dimension(min=max(2, needed))
        return Dimension()


class SlashCommandCompleter(Completer):
    """Live autocomplete menu triggered as soon as the user types `/`."""

    def __init__(self, model_names_fn: ModelNamesFn | None = None) -> None:
        self._model_names_fn = model_names_fn

    def get_completions(
        self,
        document: Document,
        complete_event: CompleteEvent,
    ) -> Iterable[Completion]:
        text = document.text_before_cursor.lstrip()
        if not text.startswith("/"):
            return

        if " " not in text:
            lower_prefix = text.lower()
            for cmd, desc in SLASH_COMMANDS:
                if cmd.startswith(lower_prefix):
                    yield Completion(
                        text=cmd,
                        start_position=-len(text),
                        display=cmd,
                        display_meta=desc,
                    )
            return

        cmd_part, rest = text.split(" ", 1)
        cmd_lower = cmd_part.lower()
        sub_prefix = rest.lstrip()
        if " " in sub_prefix:
            return
        lower_sub = sub_prefix.lower()

        dynamic_items: list[tuple[str, str]] = []
        if cmd_lower in {"/load", "/rename"} and self._model_names_fn is not None:
            try:
                dynamic_items = list(self._model_names_fn())
            except Exception:
                dynamic_items = []

        static_items = SUBCOMMAND_COMPLETIONS.get(cmd_lower, [])
        seen: set[str] = set()
        for sub, desc in [*dynamic_items, *static_items]:
            key = sub.lower()
            if key in seen:
                continue
            seen.add(key)
            if key.startswith(lower_sub):
                yield Completion(
                    text=sub,
                    start_position=-len(sub_prefix),
                    display=sub,
                    display_meta=desc,
                )


class KantanShell:
    """Interactive terminal prompt where users chat with Kantan and manage local models."""

    def __init__(
        self,
        config: KantanConfig,
        run_task_fn: RunTaskFn,
        doctor_fn: DoctorFn,
        history_fn: HistoryFn,
        clean_fn: CleanFn,
        mode: ExecutionMode = ExecutionMode.AUTO,
        dry_run: bool = False,
        console: Console | None = None,
        user_logo_file: Path | None = None,
        bestfit_fn: BestfitFn | None = None,
        cleanup_fn: CleanupFn | None = None,
        chat_fn: ChatFn | None = None,
        load_fn: LoadFn | None = None,
        unload_fn: UnloadFn | None = None,
        rename_fn: RenameFn | None = None,
        new_chat_fn: NewChatFn | None = None,
        compact_fn: CompactFn | None = None,
        context_stats_fn: ContextStatsFn | None = None,
        model_names_fn: ModelNamesFn | None = None,
    ) -> None:
        self.config = config
        self.run_task_fn = run_task_fn
        self.doctor_fn = doctor_fn
        self.history_fn = history_fn
        self.clean_fn = clean_fn
        self.bestfit_fn = bestfit_fn
        self.cleanup_fn = cleanup_fn
        self.chat_fn = chat_fn
        self.load_fn = load_fn
        self.unload_fn = unload_fn
        self.rename_fn = rename_fn
        self.new_chat_fn = new_chat_fn
        self.compact_fn = compact_fn
        self.context_stats_fn = context_stats_fn
        self.model_names_fn = model_names_fn
        self.mode = mode
        self.dry_run = dry_run
        self.console = console or Console()
        self.user_logo_file = user_logo_file or default_user_logo_path()
        self.logo, self.logo_source = load_logo(
            logo_path=self.config.logo_path,
            user_logo_file=self.user_logo_file,
            show_logo=self.config.show_logo,
        )
        self._prompt_session = self._build_prompt_session()

    def _build_history(self) -> History:
        try:
            hist_path = self.config.resolved_history_path
            hist_path.parent.mkdir(parents=True, exist_ok=True)
            with hist_path.open("a", encoding="utf-8"):
                pass
            return FileHistory(str(hist_path))
        except OSError:
            return InMemoryHistory()

    def _build_prompt_session(self) -> PromptSession[str] | None:
        try:
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                return None
            return _KantanPromptSession(
                get_config=lambda: self.config,
                get_mode=lambda: self.mode,
                get_dry_run=lambda: self.dry_run,
                completer=SlashCommandCompleter(model_names_fn=self.model_names_fn),
                complete_while_typing=True,
                complete_style=CompleteStyle.COLUMN,
                reserve_space_for_menu=8,
                history=self._build_history(),
                style=_PROMPT_STYLE,
            )
        except Exception:
            return None

    def _reload_logo(self) -> None:
        self.logo, self.logo_source = load_logo(
            logo_path=self.config.logo_path,
            user_logo_file=self.user_logo_file,
            show_logo=self.config.show_logo,
        )

    def render_banner(self) -> None:
        """Display startup status banner with adaptive ASCII/Unicode logo."""
        dry_label = "[yellow]ON[/yellow]" if self.dry_run else "[green]OFF[/green]"
        model_display = (
            f"{escape(self.config.active_alias)} [dim]({escape(self.config.model)})[/dim]"
            if self.config.active_alias
            else escape(self.config.model)
        )
        info_lines = [
            f"[bold]Workspace:[/bold] {escape(str(self.config.workspace_dir))}",
            f"[bold]Model:[/bold] {model_display}",
            f"[bold]Endpoint:[/bold] {escape(self.config.base_url)}",
            f"[bold]Mode:[/bold] {self.mode.value}   [bold]Dry-Run:[/bold] {dry_label}",
            "[dim]Chat naturally, or type / for commands.[/dim]",
        ]
        render_banner(
            console=self.console,
            info_lines=info_lines,
            title=f"[bold cyan]kantan v{__version__}[/bold cyan]",
            logo=self.logo,
        )

    def render_help(self) -> None:
        """Print available interactive slash commands."""
        table = Table(title="Interactive Commands")
        table.add_column("Command", style="bold cyan")
        table.add_column("Description")
        for cmd, desc in SLASH_COMMANDS:
            table.add_row(cmd, desc)
        self.console.print(table)

    def _split_tokens(self, text: str) -> list[str]:
        try:
            raw_parts = shlex.split(text, posix=False)
        except ValueError:
            raw_parts = text.split()
        cleaned: list[str] = []
        for part in raw_parts:
            if len(part) >= 2 and part[0] == part[-1] and part[0] in {'"', "'"}:
                cleaned.append(part[1:-1])
            else:
                cleaned.append(part)
        return cleaned

    def _parse_command(self, line: str) -> tuple[str, str]:
        parts = self._split_tokens(line)
        cmd = parts[0].lower()
        rest = line[len(parts[0]) :].strip() if len(parts) > 1 else ""
        if len(rest) >= 2 and rest[0] == rest[-1] and rest[0] in {'"', "'"}:
            rest = rest[1:-1]
        return cmd, rest

    def _handle_logo_command(self, arg: str) -> None:
        if not arg:
            if self.logo:
                w, h = measure_logo(self.logo)
                self.console.print(
                    f"Logo source: [bold]{self.logo_source}[/bold] ({w} cols x {h} lines)"
                )
            else:
                self.console.print("Logo is currently [yellow]disabled[/yellow].")
            self.render_banner()
            return

        tokens = self._split_tokens(arg)
        sub = tokens[0].lower()
        sub_arg = arg[len(tokens[0]) :].strip() if len(tokens) > 1 else ""
        if len(tokens) == 2:
            sub_arg = tokens[1]

        if sub == "off":
            self.config.show_logo = False
            self._reload_logo()
            self.console.print("Startup logo [yellow]disabled[/yellow].")
            return

        if sub == "on":
            self.config.show_logo = True
            self._reload_logo()
            self.console.print(f"Startup logo [green]enabled[/green] ({self.logo_source}).")
            self.render_banner()
            return

        if sub == "reset":
            removed = reset_user_logo(self.user_logo_file)
            self.config.logo_path = None
            self.config.show_logo = True
            self._reload_logo()
            note = "Removed custom logo file. " if removed else ""
            self.console.print(f"{note}Restored built-in default logo.")
            self.render_banner()
            return

        if sub == "set":
            if not sub_arg:
                self.console.print("[yellow]Usage: /logo set <path-to-art-file>[/yellow]")
                return
            src_path = Path(sub_arg).expanduser()
            if not src_path.is_file():
                self.console.print(f"[yellow]File not found: {src_path}[/yellow]")
                return
            raw = src_path.read_text(encoding="utf-8", errors="replace")
            try:
                saved = save_user_logo(raw, self.user_logo_file)
            except ValueError as exc:
                self.console.print(f"[yellow]{exc}[/yellow]")
                return
            self.config.logo_path = None
            self.config.show_logo = True
            self._reload_logo()
            w, h = measure_logo(self.logo or "")
            self.console.print(
                f"Saved custom logo to [bold green]{saved}[/bold green] ({w}x{h})."
            )
            self.render_banner()
            return

        if sub == "paste":
            self.console.print(
                "Paste your ASCII/Unicode art below. "
                "Type [bold]END[/bold] on a new line to save, or [bold]CANCEL[/bold] to abort:"
            )
            pasted: list[str] = []
            while True:
                try:
                    line = self.console.input("")
                except (EOFError, KeyboardInterrupt):
                    self.console.print("[yellow]Logo paste cancelled.[/yellow]")
                    return
                marker = line.strip().upper()
                if marker == "END":
                    break
                if marker == "CANCEL":
                    self.console.print("[yellow]Logo paste cancelled.[/yellow]")
                    return
                pasted.append(line)

            try:
                saved = save_user_logo("\n".join(pasted), self.user_logo_file)
            except ValueError as exc:
                self.console.print(f"[yellow]{exc}[/yellow]")
                return
            self.config.logo_path = None
            self.config.show_logo = True
            self._reload_logo()
            w, h = measure_logo(self.logo or "")
            self.console.print(
                f"Saved custom logo to [bold green]{saved}[/bold green] ({w}x{h})."
            )
            self.render_banner()
            return

        self.console.print(
            "[yellow]Usage: /logo [set <file> | paste | reset | off | on][/yellow]"
        )

    def _render_context_panel(self) -> None:
        model_desc = (
            f"{self.config.active_alias} ({self.config.model})"
            if self.config.active_alias
            else self.config.model
        )
        lines = [
            f"[bold]Model:[/bold] {escape(model_desc)}",
            f"[bold]Endpoint:[/bold] {escape(self.config.base_url)}",
            f"[bold]Workspace:[/bold] {escape(str(self.config.workspace_dir))}",
            f"[bold]Mode:[/bold] {self.mode.value}   "
            f"[bold]Effort:[/bold] {self.config.effort}   "
            f"[bold]Verbose:[/bold] {'ON' if self.config.verbose else 'OFF'}",
        ]
        if self.context_stats_fn is not None:
            stats = self.context_stats_fn()
            turns = stats.get("turns", 0)
            est = stats.get("estimated_tokens", 0)
            limit = stats.get("token_limit", self.config.shift_token_limit)
            pct = stats.get("usage_pct", 0)
            allowed = stats.get("session_allowed") or []
            lines.append(
                f"[bold]Conversation:[/bold] {turns} turn(s)  |  "
                f"~{est:,} / {limit:,} tokens ({pct}%)"
            )
            if allowed:
                lines.append(
                    f"[bold]Session Auto-Allow (Tier 2):[/bold] {escape(', '.join(allowed))}"
                )
        self.console.print(Panel("\n".join(lines), title="Session Context", border_style="cyan"))

    def _dispatch_message(self, text: str, *, attach_screen: bool = False) -> None:
        try:
            if self.chat_fn is not None:
                self.chat_fn(
                    self.config,
                    text,
                    attach_screen,
                    self.mode,
                    self.dry_run,
                    self.config.verbose,
                )
            else:
                self.run_task_fn(self.config, text, self.mode, self.dry_run)
        except KeyboardInterrupt:
            self.console.print("\n[yellow]Interrupted. Back at prompt.[/yellow]")
        except Exception as exc:
            msg = str(exc)
            self.console.print(f"[red]Error:[/red] {escape(msg)}")
            lower = msg.lower()
            if any(k in lower for k in ("connect", "refused", "timeout", "unreachable", "10061")):
                self.console.print(
                    "[dim]Hint: Run /load <name> to load a saved model, /bestfit to download one, "
                    "or /doctor to diagnose your endpoint.[/dim]"
                )

    def _handle_slash_command(self, line: str) -> bool:
        cmd, arg = self._parse_command(line)

        if cmd in {"/exit", "/quit"}:
            if self.cleanup_fn is not None:
                self.cleanup_fn()
            self.console.print("[dim]Goodbye.[/dim]")
            return False

        if cmd in {"/", "/help"}:
            self.render_help()
            return True

        if cmd == "/bestfit":
            if self.bestfit_fn is not None:
                self.bestfit_fn(self.config, arg)
            else:
                mode_name, query = parse_bestfit_repl_arg(arg)
                if mode_name == "usage_error":
                    self.console.print(f"[yellow]{query}[/yellow]")
                elif mode_name == "help":
                    render_bestfit_usage(self.console)
                elif mode_name == "hardware":
                    run_bestfit(self.config, hardware_only=True, console=self.console)
                elif mode_name == "local":
                    run_bestfit(self.config, local_only=True, console=self.console)
                elif mode_name == "search":
                    run_bestfit(self.config, search_query=query, console=self.console)
                else:
                    run_bestfit(self.config, console=self.console)
            return True

        if cmd == "/load":
            if self.load_fn is not None:
                self.load_fn(self.config, arg)
            else:
                self.console.print(
                    "[yellow]/load is not configured in this shell instance.[/yellow]"
                )
            return True

        if cmd == "/unload":
            if self.unload_fn is not None:
                self.unload_fn(self.config)
            else:
                self.config.active_alias = None
                self.console.print("[dim]No local model runtime manager attached.[/dim]")
            return True

        if cmd == "/rename":
            tokens = self._split_tokens(arg)
            if len(tokens) != 2:
                self.console.print("[yellow]Usage: /rename <old_name> <new_name>[/yellow]")
                return True
            if self.rename_fn is not None:
                self.rename_fn(self.config, tokens[0], tokens[1])
            else:
                self.console.print(
                    "[yellow]/rename is not configured in this shell instance.[/yellow]"
                )
            return True

        if cmd == "/new":
            if self.new_chat_fn is not None:
                self.new_chat_fn()
            self.console.print("[green]Started a fresh conversation.[/green]")
            return True

        if cmd == "/compact":
            if self.compact_fn is not None:
                msg = self.compact_fn()
                self.console.print(f"[cyan]{escape(msg)}[/cyan]")
            else:
                self.console.print("[dim]Nothing to compact yet.[/dim]")
            return True

        if cmd == "/context":
            self._render_context_panel()
            return True

        if cmd == "/screen":
            prompt = (
                arg.strip()
                or "Describe what is currently on my screen and let me know how I can help."
            )
            self._dispatch_message(prompt, attach_screen=True)
            return True

        if cmd == "/doctor":
            self.doctor_fn(self.config)
            return True

        if cmd == "/history":
            limit = 10
            if arg:
                try:
                    limit = max(1, int(arg))
                except ValueError:
                    self.console.print("[yellow]Usage: /history [positive integer][/yellow]")
                    return True
            self.history_fn(self.config, limit)
            return True

        if cmd == "/logo":
            self._handle_logo_command(arg)
            return True

        if cmd == "/clean":
            self.clean_fn(self.config)
            return True

        if cmd == "/clear":
            self.console.clear()
            return True

        if cmd == "/mode":
            if not arg:
                self.console.print(f"Current mode: [bold]{self.mode.value}[/bold]")
                return True
            try:
                self.mode = ExecutionMode(arg.lower())
                self.console.print(f"Mode set to [bold green]{self.mode.value}[/bold green].")
            except ValueError:
                self.console.print(
                    "[yellow]Invalid mode. Choose auto, desktop, or browser.[/yellow]"
                )
            return True

        if cmd == "/effort":
            if not arg:
                self.console.print(f"Current effort: [bold]{self.config.effort}[/bold]")
                return True
            level = arg.strip().lower()
            if level not in EFFORT_LEVELS:
                opts = ", ".join(EFFORT_LEVELS)
                self.console.print(f"[yellow]Invalid effort. Choose one of: {opts}.[/yellow]")
                return True
            self.config.effort = level  # type: ignore[assignment]
            self.console.print(f"Effort set to [bold green]{self.config.effort}[/bold green].")
            return True

        if cmd == "/model":
            if not arg:
                self.console.print(f"Current model: [bold]{escape(self.config.model)}[/bold]")
            else:
                self.config.model = arg
                self.config.active_alias = None
                self.console.print(
                    f"Model set to [bold green]{escape(self.config.model)}[/bold green]."
                )
            return True

        if cmd == "/url":
            if not arg:
                self.console.print(f"Current endpoint: [bold]{escape(self.config.base_url)}[/bold]")
            else:
                self.config.base_url = arg
                self.console.print(
                    f"Endpoint set to [bold green]{escape(self.config.base_url)}[/bold green]."
                )
            return True

        if cmd == "/workspace":
            if not arg:
                self.console.print(
                    f"Current workspace: [bold]{escape(str(self.config.workspace_dir))}[/bold]"
                )
                return True
            candidate = Path(arg).expanduser().resolve()
            if not candidate.is_dir():
                self.console.print(f"[yellow]Directory not found: {candidate}[/yellow]")
                return True
            self.config.workspace_dir = candidate
            ws_text = escape(str(self.config.workspace_dir))
            self.console.print(f"Workspace set to [bold green]{ws_text}[/bold green].")
            return True

        if cmd == "/dry-run":
            if not arg:
                self.dry_run = not self.dry_run
            elif arg.lower() in {"on", "true", "1", "yes"}:
                self.dry_run = True
            elif arg.lower() in {"off", "false", "0", "no"}:
                self.dry_run = False
            else:
                self.console.print("[yellow]Usage: /dry-run [on|off][/yellow]")
                return True
            label = "ON" if self.dry_run else "OFF"
            self.console.print(f"Dry-run is now [bold]{label}[/bold].")
            return True

        if cmd == "/verbose":
            if not arg:
                self.config.verbose = not self.config.verbose
            elif arg.lower() in {"on", "true", "1", "yes"}:
                self.config.verbose = True
            elif arg.lower() in {"off", "false", "0", "no"}:
                self.config.verbose = False
            else:
                self.console.print("[yellow]Usage: /verbose [on|off][/yellow]")
                return True
            label = "ON" if self.config.verbose else "OFF"
            self.console.print(f"Verbose tool logs: [bold]{label}[/bold].")
            return True

        self.console.print(
            f"[yellow]Unknown command {cmd!r}. Type /help for available commands.[/yellow]"
        )
        return True

    def handle_line(self, raw_line: str) -> bool:
        """Process one user input line; return False when the shell should exit."""
        line = raw_line.strip()
        if not line:
            return True
        if line.startswith("/"):
            return self._handle_slash_command(line)

        self._dispatch_message(line, attach_screen=False)
        return True

    def _read_prompt_line(self) -> str:
        if self._prompt_session is not None:
            self.console.print()
            return self._prompt_session.prompt([("class:prompt", "> ")])
        self.console.print()
        self.console.print(Text(RULE_CHAR * max(20, self.console.width), style="#484f58"))
        line = self.console.input("[bold #58a6ff]>[/bold #58a6ff] ")
        if not sys.stdin.isatty():
            self.console.print()
        render_rich_status_bar(
            self.console,
            self.config,
            self.mode,
            dry_run=self.dry_run,
            left_text=DEFAULT_LEFT_HINT,
            include_top_rule=True,
        )
        return line

    def run_interactive(self) -> None:
        """Start the interactive terminal loop until /exit, /quit, EOF, or Ctrl+C."""
        self.render_banner()
        try:
            while True:
                try:
                    raw_line = self._read_prompt_line()
                except (EOFError, KeyboardInterrupt):
                    self.console.print("\n[dim]Goodbye.[/dim]")
                    break
                if not self.handle_line(raw_line):
                    break
        finally:
            if self.cleanup_fn is not None:
                self.cleanup_fn()
