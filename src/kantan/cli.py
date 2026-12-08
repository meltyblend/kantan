"""Thin Typer CLI entrypoint for Kantan."""

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from kantan import __version__
from kantan.agent.chat_session import ChatSession
from kantan.agent.engine import AgentEngine
from kantan.config import KantanConfig
from kantan.inference.bestfit import (
    parse_bestfit_repl_arg,
    render_bestfit_usage,
    run_bestfit,
)
from kantan.inference.client import OpenAICompatibleVLMClient
from kantan.inference.loader import (
    load_model_command,
    rename_model_command,
    unload_model_command,
)
from kantan.inference.model_registry import ModelRegistry
from kantan.inference.models import RuntimeBackend
from kantan.inference.runtime_mgr import RuntimeManager
from kantan.ledger.store import TaskLedger
from kantan.os_adapter import get_os_adapter
from kantan.perception.capture import TempScreenshotBuffer
from kantan.repl import KantanShell
from kantan.status_bar import EFFORT_LEVELS, render_rich_status_bar
from kantan.types import ExecutionMode

app = typer.Typer(
    name="kantan",
    help="Local-first Computer-Use Agent thin CLI.",
)
console = Console()
_runtime_manager = RuntimeManager()


def _ensure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr to UTF-8 on Windows so Braille/Unicode art renders cleanly."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _build_config(
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    workspace: Path | None = None,
    max_steps: int | None = None,
    headless: bool | None = None,
    logo_path: Path | None = None,
    no_logo: bool = False,
    effort: str | None = None,
) -> KantanConfig:
    cfg = KantanConfig()
    if base_url is not None:
        cfg.base_url = base_url
    if model is not None:
        cfg.model = model
    if api_key is not None:
        cfg.api_key = api_key
    if workspace is not None:
        cfg.workspace_dir = workspace.expanduser().resolve()
    if max_steps is not None:
        cfg.max_steps = max_steps
    if headless is not None:
        cfg.headless_browser = headless
    if logo_path is not None:
        cfg.logo_path = logo_path
    if no_logo:
        cfg.show_logo = False
    if effort is not None:
        norm = effort.strip().lower()
        if norm not in EFFORT_LEVELS:
            opts = ", ".join(EFFORT_LEVELS)
            raise typer.BadParameter(f"Invalid effort '{effort}'. Choose: {opts}")
        cfg.effort = norm  # type: ignore[assignment]
    return cfg


def _execute_task(
    cfg: KantanConfig,
    goal: str,
    mode: ExecutionMode,
    dry_run: bool,
) -> None:
    os_adapter = get_os_adapter()
    vlm_client = OpenAICompatibleVLMClient(
        base_url=cfg.base_url,
        model=cfg.model,
        api_key=cfg.api_key,
        timeout_seconds=cfg.timeout_seconds,
    )
    try:
        engine = AgentEngine(
            config=cfg,
            os_adapter=os_adapter,
            vlm_client=vlm_client,
            console=console,
        )
        summary = engine.run(goal=goal, mode=mode, dry_run=dry_run)
        console.print(
            Panel(
                f"[bold]Task ID:[/bold] {summary.task_id}\n"
                f"[bold]Status:[/bold] {summary.status}\n"
                f"[bold]Steps:[/bold] {summary.steps_executed} | "
                f"[bold]Shifts:[/bold] {summary.shifts_used}\n"
                f"[bold]Summary:[/bold] {summary.summary}",
                title="Kantan Run Complete",
                border_style="green" if summary.status == "completed" else "yellow",
            )
        )
    finally:
        vlm_client.close()


def _run_doctor(cfg: KantanConfig) -> None:
    table = Table(title=f"Kantan Doctor (v{__version__})")
    table.add_column("Check", style="bold cyan")
    table.add_column("Status")
    table.add_column("Details")

    # 1. Python & Platform
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    table.add_row("Python & Platform", "[green]OK[/green]", f"Python {py_ver} on {sys.platform}")

    # 2. OS Adapter & Monitors
    os_adapter = None
    try:
        os_adapter = get_os_adapter()
        monitors = os_adapter.list_monitors()
        mon_desc = "; ".join(
            f"#{m.index} {m.width}x{m.height}@({m.left},{m.top}) scale={m.scale_factor}x"
            for m in monitors
        )
        table.add_row(
            "OS Adapter & Monitors",
            "[green]OK[/green]" if monitors else "[yellow]WARN[/yellow]",
            f"{os_adapter.platform_name}: {mon_desc or 'none detected'}",
        )
    except Exception as exc:
        table.add_row("OS Adapter & Monitors", "[yellow]WARN[/yellow]", str(exc))

    # 3. Screen Capture & Health Smoke Check
    if os_adapter is not None:
        smoke_buf: TempScreenshotBuffer | None = None
        try:
            smoke_root = Path(tempfile.gettempdir()) / "kantan_doctor_shots"
            smoke_buf = TempScreenshotBuffer(
                temp_shots_root=smoke_root,
                session_id="doctor_smoke",
                max_temp_shots=1,
            )
            img, _ = os_adapter.capture_monitor(0)
            ref, _, health = smoke_buf.save_frame(
                img, max_edge=cfg.max_image_edge, quality=cfg.jpeg_quality, prefix="doctor"
            )
            status_tag = "[green]OK[/green]" if health.value == "OK" else "[yellow]WARN[/yellow]"
            table.add_row(
                "Capture & Health",
                status_tag,
                f"Frame {ref.width}x{ref.height}, health={health.value}",
            )
        except Exception as exc:
            table.add_row("Capture & Health", "[yellow]WARN[/yellow]", f"Unavailable: {exc}")
        finally:
            if smoke_buf is not None:
                smoke_buf.cleanup()
    else:
        table.add_row("Capture & Health", "[yellow]SKIP[/yellow]", "No OSAdapter available")

    # 4. Playwright Availability (non-blocking cache check, no driver subprocess)
    try:
        if importlib.util.find_spec("playwright") is None:
            table.add_row(
                "Playwright Browser",
                "[yellow]WARN[/yellow]",
                "Playwright package not installed",
            )
        else:
            env_path = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
            if env_path:
                pw_root = Path(env_path)
            elif sys.platform == "win32":
                pw_root = Path(os.environ.get("LOCALAPPDATA", "")) / "ms-playwright"
            elif sys.platform == "darwin":
                pw_root = Path.home() / "Library/Caches/ms-playwright"
            else:
                pw_root = Path.home() / ".cache/ms-playwright"

            chromium_dirs = sorted(pw_root.glob("chromium-*")) if pw_root.exists() else []
            if chromium_dirs:
                pw_status = "[green]OK[/green]"
                pw_detail = f"Chromium cached at {chromium_dirs[-1]}"
            else:
                pw_status = "[yellow]WARN[/yellow]"
                pw_detail = (
                    "Playwright installed; run 'playwright install chromium' for browser mode"
                )
            table.add_row("Playwright Browser", pw_status, pw_detail)
    except Exception as exc:
        table.add_row("Playwright Browser", "[yellow]WARN[/yellow]", f"Check failed: {exc}")

    # 5. VLM Endpoint Connectivity
    client = OpenAICompatibleVLMClient(
        base_url=cfg.base_url,
        model=cfg.model,
        api_key=cfg.api_key,
    )
    try:
        ok, detail = client.health_check()
        table.add_row(
            f"VLM ({cfg.base_url})",
            "[green]OK[/green]" if ok else "[yellow]OFFLINE[/yellow]",
            detail,
        )
    finally:
        client.close()

    console.print(table)


def _show_history(cfg: KantanConfig, limit: int) -> None:
    ledger = TaskLedger(cfg.ledger_db_path)
    tasks = ledger.list_tasks(limit=limit)
    if not tasks:
        console.print("[dim]No tasks recorded in the Task Ledger yet.[/dim]")
        return

    table = Table(title="Kantan Task History")
    table.add_column("Task ID", style="cyan")
    table.add_column("Status")
    table.add_column("Mode")
    table.add_column("Shifts", justify="right")
    table.add_column("Goal")
    table.add_column("Updated (UTC)")

    for t in tasks:
        table.add_row(
            t.task_id,
            t.status,
            t.mode,
            str(t.shift_count),
            t.goal[:60] + ("..." if len(t.goal) > 60 else ""),
            t.updated_at[:19],
        )
    console.print(table)


def _run_clean(cfg: KantanConfig) -> None:
    removed = TempScreenshotBuffer.sweep_stale_dirs(cfg.temp_shots_root)
    console.print(f"Removed {removed} stale temporary screenshot directory(ies).")


def _build_registry(cfg: KantanConfig) -> ModelRegistry:
    return ModelRegistry(cfg.resolved_registry_path)


def _sync_active_alias(cfg: KantanConfig, registry: ModelRegistry) -> None:
    """Populate cfg.active_alias if the configured model matches a named model in the registry."""
    if cfg.active_alias:
        return
    try:
        matched = registry.find_by_artifact(ollama_tag=cfg.model)
        if matched is None:
            default_entry = registry.get_default()
            if default_entry is not None and (
                default_entry.ollama_tag == cfg.model or default_entry.model_id == cfg.model
            ):
                matched = default_entry
        if matched is not None:
            cfg.active_alias = matched.name
    except Exception:
        pass


def _run_bestfit_repl(cfg: KantanConfig, arg: str, registry: ModelRegistry | None = None) -> None:
    reg = registry or _build_registry(cfg)
    mode_name, query = parse_bestfit_repl_arg(arg)
    if mode_name == "usage_error":
        console.print(f"[yellow]{query}[/yellow]")
        return
    if mode_name == "help":
        render_bestfit_usage(console)
        return
    if mode_name == "hardware":
        run_bestfit(
            cfg,
            hardware_only=True,
            console=console,
            runtime_manager=_runtime_manager,
            registry=reg,
        )
        return
    if mode_name == "local":
        run_bestfit(
            cfg,
            local_only=True,
            console=console,
            runtime_manager=_runtime_manager,
            registry=reg,
        )
        return
    if mode_name == "search":
        run_bestfit(
            cfg,
            search_query=query,
            console=console,
            runtime_manager=_runtime_manager,
            registry=reg,
        )
        return
    run_bestfit(cfg, console=console, runtime_manager=_runtime_manager, registry=reg)


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"kantan {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    base_url: Annotated[
        str | None, typer.Option("--base-url", help="OpenAI-compatible VLM base URL.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="VLM model name.")] = None,
    api_key: Annotated[str | None, typer.Option("--api-key", help="API key if required.")] = None,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", help="Approved local workspace path.")
    ] = None,
    mode: Annotated[
        ExecutionMode, typer.Option("--mode", help="Execution mode: auto, desktop, or browser.")
    ] = ExecutionMode.AUTO,
    effort: Annotated[
        str | None,
        typer.Option("--effort", help="Reasoning effort: low, medium, high, or xhigh."),
    ] = None,
    max_steps: Annotated[
        int | None, typer.Option("--max-steps", min=1, help="Maximum steps per run.")
    ] = None,
    headless: Annotated[
        bool | None, typer.Option("--headless", help="Run managed Chromium headless.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Plan and policy-gate without executing actions.")
    ] = False,
    logo: Annotated[
        Path | None, typer.Option("--logo", help="Path to a custom ASCII/Unicode logo file.")
    ] = None,
    no_logo: Annotated[
        bool, typer.Option("--no-logo", help="Disable the startup logo banner.")
    ] = False,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-v",
            callback=_version_callback,
            is_eager=True,
            help="Show Kantan version and exit.",
        ),
    ] = False,
) -> None:
    """Launch the interactive Kantan CLI when called without a subcommand."""
    _ensure_utf8_stdio()
    if ctx.invoked_subcommand is not None:
        return
    cfg = _build_config(
        base_url=base_url,
        model=model,
        api_key=api_key,
        workspace=workspace,
        max_steps=max_steps,
        headless=headless,
        logo_path=logo,
        no_logo=no_logo,
        effort=effort,
    )
    registry = _build_registry(cfg)
    _sync_active_alias(cfg, registry)
    chat_session = ChatSession(config=cfg, console=console)

    def _chat_turn(
        c: KantanConfig,
        user_text: str,
        attach_screen: bool,
        run_mode: ExecutionMode,
        is_dry_run: bool,
        is_verbose: bool,
    ) -> None:
        chat_session.send_message(
            user_text,
            attach_screen=attach_screen,
            mode=run_mode,
            dry_run=is_dry_run,
            verbose=is_verbose,
        )

    def _load_cmd(c: KantanConfig, arg: str) -> None:
        load_model_command(
            c,
            arg,
            registry=registry,
            runtime_manager=_runtime_manager,
            console=console,
        )

    def _unload_cmd(c: KantanConfig) -> None:
        unload_model_command(c, _runtime_manager, console)

    def _rename_cmd(c: KantanConfig, old_name: str, new_name: str) -> None:
        rename_model_command(
            old_name,
            new_name,
            registry=registry,
            config=c,
            console=console,
        )

    def _model_names() -> list[tuple[str, str]]:
        return [
            (m.name, f"{m.display_name} ({m.backend} · {m.quantization or 'default'})")
            for m in registry.list_models()
        ]

    def _cleanup() -> None:
        chat_session.close()
        _runtime_manager.stop_managed_server()

    shell = KantanShell(
        config=cfg,
        run_task_fn=_execute_task,
        doctor_fn=_run_doctor,
        history_fn=_show_history,
        clean_fn=_run_clean,
        bestfit_fn=lambda c, arg: _run_bestfit_repl(c, arg, registry=registry),
        cleanup_fn=_cleanup,
        chat_fn=_chat_turn,
        load_fn=_load_cmd,
        unload_fn=_unload_cmd,
        rename_fn=_rename_cmd,
        new_chat_fn=chat_session.reset,
        compact_fn=chat_session.compact,
        context_stats_fn=chat_session.context_stats,
        model_names_fn=_model_names,
        mode=mode,
        dry_run=dry_run,
        console=console,
    )
    shell.run_interactive()


@app.command()
def run(
    goal: Annotated[str, typer.Argument(help="Plain-language task goal for the agent.")],
    base_url: Annotated[
        str | None, typer.Option("--base-url", help="OpenAI-compatible VLM base URL.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", help="VLM model name.")] = None,
    api_key: Annotated[str | None, typer.Option("--api-key", help="API key if required.")] = None,
    workspace: Annotated[
        Path | None, typer.Option("--workspace", help="Approved local workspace path.")
    ] = None,
    mode: Annotated[
        ExecutionMode, typer.Option("--mode", help="Execution mode: auto, desktop, or browser.")
    ] = ExecutionMode.AUTO,
    effort: Annotated[
        str | None,
        typer.Option("--effort", help="Reasoning effort: low, medium, high, or xhigh."),
    ] = None,
    max_steps: Annotated[
        int | None, typer.Option("--max-steps", min=1, help="Maximum steps per run.")
    ] = None,
    headless: Annotated[
        bool | None, typer.Option("--headless", help="Run managed Chromium headless.")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Plan and policy-gate without executing actions.")
    ] = False,
) -> None:
    """Execute one plain-language computer-use task."""
    cfg = _build_config(
        base_url=base_url,
        model=model,
        api_key=api_key,
        workspace=workspace,
        max_steps=max_steps,
        headless=headless,
    )
    _execute_task(cfg=cfg, goal=goal, mode=mode, dry_run=dry_run)


@app.command()
def doctor(
    base_url: Annotated[
        str | None, typer.Option("--base-url", help="Override VLM base URL for health check.")
    ] = None,
) -> None:
    """Check local runtime, monitors, capture health, Playwright, and VLM server status."""
    cfg = _build_config(base_url=base_url)
    _sync_active_alias(cfg, _build_registry(cfg))
    _run_doctor(cfg)
    render_rich_status_bar(console, cfg, ExecutionMode.AUTO)


@app.command()
def history(
    limit: Annotated[int, typer.Option("--limit", min=1, help="Number of recent tasks.")] = 10,
) -> None:
    """Display recent tasks recorded in the SQLite Task Ledger."""
    cfg = _build_config()
    _show_history(cfg, limit=limit)


@app.command()
def clean() -> None:
    """Sweep leftover temporary screenshot directories."""
    cfg = _build_config()
    _run_clean(cfg)


@app.command()
def bestfit(
    query_parts: Annotated[
        list[str] | None,
        typer.Argument(
            help="Optional mode ('hardware', 'local', 'search <name>') or model search query."
        ),
    ] = None,
    search: Annotated[
        str | None,
        typer.Option("--search", "-s", help="Search curated & Hugging Face models by name."),
    ] = None,
    local: Annotated[
        bool,
        typer.Option("--local", "-l", help="List only models already installed on this machine."),
    ] = False,
    hardware: Annotated[
        bool,
        typer.Option("--hardware", help="Show detected hardware and local runtimes only."),
    ] = False,
    backend: Annotated[
        RuntimeBackend,
        typer.Option("--backend", "-b", help="Preferred backend: auto, ollama, or gguf."),
    ] = RuntimeBackend.AUTO,
    show_all: Annotated[
        bool,
        typer.Option("--show-all", "-a", help="Include models that exceed current VRAM/RAM."),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Skip download confirmation prompt."),
    ] = False,
) -> None:
    """Detect hardware and pick, search, or download the best local VLM for this machine."""
    _ensure_utf8_stdio()
    cfg = _build_config()

    resolved_search = search
    resolved_local = local
    resolved_hardware = hardware

    if query_parts:
        raw_arg = " ".join(query_parts).strip()
        mode_name, parsed_query = parse_bestfit_repl_arg(raw_arg)
        if mode_name == "usage_error":
            console.print(f"[yellow]{parsed_query}[/yellow]")
            raise typer.Exit(code=2)
        if mode_name == "help":
            render_bestfit_usage(console)
            return
        if mode_name == "hardware":
            resolved_hardware = True
        elif mode_name == "local":
            resolved_local = True
        elif mode_name == "search":
            resolved_search = parsed_query

    run_bestfit(
        cfg,
        search_query=resolved_search,
        local_only=resolved_local,
        hardware_only=resolved_hardware,
        backend=backend,
        show_all=show_all,
        assume_yes=yes,
        console=console,
        runtime_manager=_runtime_manager,
        registry=_build_registry(cfg),
    )


@app.command()
def load(
    name: Annotated[
        str | None,
        typer.Argument(help="Named model alias to load (omit to list saved models)."),
    ] = None,
    default: Annotated[
        bool,
        typer.Option("--default", help="Also set this model as your default."),
    ] = False,
) -> None:
    """Load a named local model onto GPU (or list all named models)."""
    _ensure_utf8_stdio()
    cfg = _build_config()
    registry = _build_registry(cfg)
    _sync_active_alias(cfg, registry)
    arg = "" if not name else (f"{name} --default" if default else name)
    load_model_command(
        cfg,
        arg,
        registry=registry,
        runtime_manager=_runtime_manager,
        console=console,
    )
    render_rich_status_bar(console, cfg, ExecutionMode.AUTO)
