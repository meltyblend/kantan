"""Interactive REPL shell for Kantan CLI with live slash-command autocomplete."""

import shlex
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.shortcuts import CompleteStyle
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.table import Table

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
from kantan.types import ExecutionMode

RunTaskFn = Callable[[KantanConfig, str, ExecutionMode, bool], None]
DoctorFn = Callable[[KantanConfig], None]
HistoryFn = Callable[[KantanConfig, int], None]
CleanFn = Callable[[KantanConfig], None]

SLASH_COMMANDS: list[tuple[str, str]] = [
    ("/help", "Show available commands"),
    ("/doctor", "Run environment, capture, Playwright, and VLM diagnostics"),
    ("/logo", "View or customize startup ASCII/Unicode art"),
    ("/mode", "View or switch execution mode (auto|desktop|browser)"),
    ("/model", "View or switch VLM model"),
    ("/url", "View or switch VLM base URL"),
    ("/workspace", "View or switch approved workspace directory"),
    ("/dry-run", "Toggle or set dry-run mode (on|off)"),
    ("/history", "Show recent tasks from the SQLite Task Ledger"),
    ("/clean", "Sweep leftover temporary screenshot directories"),
    ("/clear", "Clear the terminal screen"),
    ("/exit", "Exit the interactive CLI"),
    ("/quit", "Exit the interactive CLI"),
]

SUBCOMMAND_COMPLETIONS: dict[str, list[tuple[str, str]]] = {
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
    "/dry-run": [
        ("on", "Preview actions without executing them"),
        ("off", "Execute approved actions normally"),
    ],
}

_PROMPT_STYLE = Style.from_dict(
    {
        "prompt": "bold ansicyan",
        "completion-menu": "bg:#161b22 #c9d1d9",
        "completion-menu.completion": "bg:#161b22 #79c0ff",
        "completion-menu.completion.current": "bg:#1f6feb #ffffff bold",
        "completion-menu.meta.completion": "bg:#161b22 #8b949e",
        "completion-menu.meta.completion.current": "bg:#1f6feb #e6edf3",
        "scrollbar.background": "bg:#0d1117",
        "scrollbar.button": "bg:#30363d",
    }
)


class SlashCommandCompleter(Completer):
    """Live autocomplete menu triggered as soon as the user types `/`."""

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
        sub_options = SUBCOMMAND_COMPLETIONS.get(cmd_part.lower())
        if not sub_options:
            return
        sub_prefix = rest.lstrip()
        if " " in sub_prefix:
            return
        lower_sub = sub_prefix.lower()
        for sub, desc in sub_options:
            if sub.startswith(lower_sub):
                yield Completion(
                    text=sub,
                    start_position=-len(sub_prefix),
                    display=sub,
                    display_meta=desc,
                )


class KantanShell:
    """Interactive terminal prompt where users run tasks and inspect/configure state."""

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
    ) -> None:
        self.config = config
        self.run_task_fn = run_task_fn
        self.doctor_fn = doctor_fn
        self.history_fn = history_fn
        self.clean_fn = clean_fn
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

    def _build_prompt_session(self) -> PromptSession[str] | None:
        try:
            if not (sys.stdin.isatty() and sys.stdout.isatty()):
                return None
            return PromptSession(
                completer=SlashCommandCompleter(),
                complete_while_typing=True,
                complete_style=CompleteStyle.COLUMN,
                reserve_space_for_menu=8,
                history=InMemoryHistory(),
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
        info_lines = [
            f"[bold]Workspace:[/bold] {self.config.workspace_dir}",
            f"[bold]Model:[/bold] {self.config.model}",
            f"[bold]Endpoint:[/bold] {self.config.base_url}",
            f"[bold]Mode:[/bold] {self.mode.value}   [bold]Dry-Run:[/bold] {dry_label}",
            "[dim]Type a task, or type / to browse commands (/logo to customize art).[/dim]",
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

    def _handle_slash_command(self, line: str) -> bool:
        cmd, arg = self._parse_command(line)

        if cmd in {"/exit", "/quit"}:
            self.console.print("[dim]Goodbye.[/dim]")
            return False

        if cmd in {"/", "/help"}:
            self.render_help()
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

        if cmd == "/model":
            if not arg:
                self.console.print(f"Current model: [bold]{self.config.model}[/bold]")
            else:
                self.config.model = arg
                self.console.print(f"Model set to [bold green]{self.config.model}[/bold green].")
            return True

        if cmd == "/url":
            if not arg:
                self.console.print(f"Current endpoint: [bold]{self.config.base_url}[/bold]")
            else:
                self.config.base_url = arg
                self.console.print(
                    f"Endpoint set to [bold green]{self.config.base_url}[/bold green]."
                )
            return True

        if cmd == "/workspace":
            if not arg:
                self.console.print(f"Current workspace: [bold]{self.config.workspace_dir}[/bold]")
                return True
            candidate = Path(arg).expanduser().resolve()
            if not candidate.is_dir():
                self.console.print(f"[yellow]Directory not found: {candidate}[/yellow]")
                return True
            self.config.workspace_dir = candidate
            self.console.print(
                f"Workspace set to [bold green]{self.config.workspace_dir}[/bold green]."
            )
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

        try:
            self.run_task_fn(self.config, line, self.mode, self.dry_run)
        except KeyboardInterrupt:
            self.console.print("\n[yellow]Task interrupted. Back at prompt.[/yellow]")
        except Exception as exc:
            msg = str(exc)
            self.console.print(f"[red]Error:[/red] {msg}")
            lower = msg.lower()
            if any(k in lower for k in ("connect", "refused", "timeout", "unreachable", "10061")):
                self.console.print(
                    "[dim]Hint: Run /doctor to verify your VLM endpoint and local setup.[/dim]"
                )
        return True

    def _read_prompt_line(self) -> str:
        if self._prompt_session is not None:
            self.console.print()
            return self._prompt_session.prompt([("class:prompt", "kantan> ")])
        return self.console.input("\n[bold cyan]kantan>[/bold cyan] ")

    def run_interactive(self) -> None:
        """Start the interactive terminal loop until /exit, /quit, EOF, or Ctrl+C."""
        self.render_banner()
        while True:
            try:
                raw_line = self._read_prompt_line()
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[dim]Goodbye.[/dim]")
                break
            if not self.handle_line(raw_line):
                break
