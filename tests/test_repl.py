"""Unit and CLI tests for the interactive Kantan REPL shell."""

from pathlib import Path

from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.console import Console
from typer.testing import CliRunner

from kantan import __version__
from kantan.banner import DEFAULT_LOGO
from kantan.cli import app
from kantan.config import KantanConfig
from kantan.repl import KantanShell, SlashCommandCompleter
from kantan.types import ExecutionMode


def _make_shell(
    tmp_path: Path,
    calls: dict[str, list[object]],
    raise_on_run: Exception | None = None,
) -> KantanShell:
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", workspace_dir=tmp_path)

    def _run(c: KantanConfig, goal: str, mode: ExecutionMode, dry_run: bool) -> None:
        if raise_on_run is not None:
            raise raise_on_run
        calls["run"].append((c.workspace_dir, goal, mode, dry_run))

    def _doctor(c: KantanConfig) -> None:
        calls["doctor"].append(c.base_url)

    def _history(c: KantanConfig, limit: int) -> None:
        calls["history"].append(limit)

    def _clean(c: KantanConfig) -> None:
        calls["clean"].append(c.temp_shots_root)

    def _bestfit(c: KantanConfig, arg: str) -> None:
        calls.setdefault("bestfit", []).append((c.model, arg))

    def _cleanup() -> None:
        calls.setdefault("cleanup", []).append(True)

    return KantanShell(
        config=cfg,
        run_task_fn=_run,
        doctor_fn=_doctor,
        history_fn=_history,
        clean_fn=_clean,
        bestfit_fn=_bestfit,
        cleanup_fn=_cleanup,
        console=Console(record=True, width=100),
        user_logo_file=tmp_path / "logo.txt",
    )


def test_shell_slash_commands_and_task_dispatch(tmp_path: Path) -> None:
    calls: dict[str, list[object]] = {"run": [], "doctor": [], "history": [], "clean": []}
    shell = _make_shell(tmp_path, calls)

    assert shell.handle_line("") is True
    assert shell.handle_line("/") is True
    assert shell.handle_line("/help") is True
    assert shell.handle_line("/doctor") is True
    assert calls["doctor"] == [shell.config.base_url]

    assert shell.handle_line("/history 5") is True
    assert calls["history"] == [5]

    assert shell.handle_line("/clean") is True
    assert len(calls["clean"]) == 1

    assert shell.handle_line("/bestfit") is True
    assert shell.handle_line("/bestfit search qwen2.5") is True
    assert shell.handle_line("/bestfit local") is True
    assert calls["bestfit"] == [
        (shell.config.model, ""),
        (shell.config.model, "search qwen2.5"),
        (shell.config.model, "local"),
    ]

    assert shell.handle_line("/mode desktop") is True
    assert shell.mode == ExecutionMode.DESKTOP
    assert shell.handle_line("/mode invalid") is True
    assert shell.mode == ExecutionMode.DESKTOP

    assert shell.handle_line("/model qwen2.5-vl") is True
    assert shell.config.model == "qwen2.5-vl"

    assert shell.handle_line("/url http://localhost:11434/v1") is True
    assert shell.config.base_url == "http://localhost:11434/v1"

    subdir = tmp_path / "sub"
    subdir.mkdir()
    assert shell.handle_line(f"/workspace {subdir}") is True
    assert shell.config.workspace_dir == subdir.resolve()

    assert shell.handle_line("/dry-run on") is True
    assert shell.dry_run is True
    assert shell.handle_line("/dry-run off") is True
    assert shell.dry_run is False

    assert shell.handle_line("/bogus") is True

    assert shell.handle_line("list files in workspace") is True
    assert calls["run"] == [
        (subdir.resolve(), "list files in workspace", ExecutionMode.DESKTOP, False)
    ]

    assert shell.handle_line("/exit") is False
    assert shell.handle_line("/quit") is False
    assert len(calls["cleanup"]) == 2


def test_shell_logo_commands_set_off_on_reset_and_paste(
    tmp_path: Path, monkeypatch: object
) -> None:
    calls: dict[str, list[object]] = {"run": [], "doctor": [], "history": [], "clean": []}
    shell = _make_shell(tmp_path, calls)
    assert shell.logo == DEFAULT_LOGO

    art_file = tmp_path / "my_art.txt"
    art_file.write_text("  /\\_/\\\n ( o.o )\n", encoding="utf-8")

    assert shell.handle_line("/logo") is True
    assert shell.handle_line(f"/logo set {art_file}") is True
    assert shell.logo == "  /\\_/\\\n ( o.o )"
    assert (tmp_path / "logo.txt").is_file()

    assert shell.handle_line("/logo off") is True
    assert shell.logo is None
    assert shell.handle_line("/logo on") is True
    assert shell.logo == "  /\\_/\\\n ( o.o )"

    # Test /logo paste with simulated lines
    pasted_inputs = iter(["  ^_^  ", " /___\\ ", "END"])
    monkeypatch.setattr(shell.console, "input", lambda _prompt="": next(pasted_inputs))
    assert shell.handle_line("/logo paste") is True
    assert shell.logo == "  ^_^  \n /___\\ "

    # Test /logo paste abort with CANCEL
    cancel_inputs = iter(["partial", "CANCEL"])
    monkeypatch.setattr(shell.console, "input", lambda _prompt="": next(cancel_inputs))
    assert shell.handle_line("/logo paste") is True
    assert shell.logo == "  ^_^  \n /___\\ "

    # Reset back to built-in default
    assert shell.handle_line("/logo reset") is True
    assert shell.logo == DEFAULT_LOGO
    assert not (tmp_path / "logo.txt").exists()


def test_shell_catches_task_errors_gracefully(tmp_path: Path) -> None:
    calls: dict[str, list[object]] = {"run": [], "doctor": [], "history": [], "clean": []}
    shell = _make_shell(tmp_path, calls, raise_on_run=ConnectionRefusedError("Connection refused"))

    assert shell.handle_line("run something") is True
    output = shell.console.export_text()
    assert "Connection refused" in output
    assert "/doctor" in output


def test_cli_version_logo_flags_and_interactive_entrypoint(tmp_path: Path) -> None:
    runner = CliRunner()

    res_ver = runner.invoke(app, ["--version"])
    assert res_ver.exit_code == 0
    assert f"kantan {__version__}" in res_ver.output

    custom_logo = tmp_path / "anime.txt"
    custom_logo.write_text("CUSTOM_ANIME_LOGO\n", encoding="utf-8")

    res_logo = runner.invoke(app, ["--logo", str(custom_logo)], input="/exit\n")
    assert res_logo.exit_code == 0
    assert "CUSTOM_ANIME_LOGO" in res_logo.output
    assert "Goodbye." in res_logo.output

    res_no_logo = runner.invoke(app, ["--no-logo"], input="/help\n/exit\n")
    assert res_no_logo.exit_code == 0
    assert f"kantan v{__version__}" in res_no_logo.output
    assert "Interactive Commands" in res_no_logo.output
    assert "Goodbye." in res_no_logo.output


def test_slash_command_completer() -> None:
    completer = SlashCommandCompleter()
    event = CompleteEvent()

    all_items = list(completer.get_completions(Document("/"), event))
    names = [c.text for c in all_items]
    assert "/help" in names
    assert "/bestfit" in names
    assert "/logo" in names
    assert "/doctor" in names
    assert "/exit" in names
    assert all(c.display_meta_text for c in all_items)

    bf_subs = [c.text for c in completer.get_completions(Document("/bestfit "), event)]
    assert bf_subs == ["search", "local", "hardware"]

    lo_items = [c.text for c in completer.get_completions(Document("/lo"), event)]
    assert lo_items == ["/load", "/logo"]

    logo_subs = [c.text for c in completer.get_completions(Document("/logo "), event)]
    assert logo_subs == ["set", "paste", "reset", "off", "on"]

    mode_subs = [c.text for c in completer.get_completions(Document("/mode d"), event)]
    assert mode_subs == ["desktop"]

    plain_items = list(completer.get_completions(Document("summarize README.md"), event))
    assert plain_items == []
