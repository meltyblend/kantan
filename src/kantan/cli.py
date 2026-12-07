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
from kantan.agent.engine import AgentEngine
from kantan.config import KantanConfig
from kantan.inference.client import OpenAICompatibleVLMClient
from kantan.ledger.store import TaskLedger
from kantan.os_adapter import get_os_adapter
from kantan.perception.capture import TempScreenshotBuffer
from kantan.repl import KantanShell
from kantan.types import ExecutionMode

app = typer.Typer(
    name="kantan",
    help="Local-first Computer-Use Agent thin CLI.",
)
console = Console()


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
    )
    shell = KantanShell(
        config=cfg,
        run_task_fn=_execute_task,
        doctor_fn=_run_doctor,
        history_fn=_show_history,
        clean_fn=_run_clean,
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
    _run_doctor(cfg)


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
