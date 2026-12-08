"""High-level /bestfit orchestrator for profiling, discovery, search, picking, and setup."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

import httpx
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from kantan.config import KantanConfig
from kantan.inference.catalog import load_curated_catalog
from kantan.inference.downloader import build_download_plan, execute_download_plan
from kantan.inference.fit import (
    rank_bestfit_models,
    rank_local_models,
    rank_search_results,
)
from kantan.inference.loader import prompt_and_register_model
from kantan.inference.local_models import discover_local_models
from kantan.inference.model_registry import ModelRegistry
from kantan.inference.models import (
    ActivationResult,
    CatalogModel,
    DownloadPlan,
    DownloadResult,
    FitCandidate,
    HardwareProfile,
    InstalledModel,
    RegisteredModel,
    RuntimeBackend,
)
from kantan.inference.picker import pick_model_interactive, render_hardware_table
from kantan.inference.profiler import probe_hardware
from kantan.inference.runtime_mgr import RuntimeManager, save_env_defaults
from kantan.status_bar import render_rich_status_bar
from kantan.types import ExecutionMode

ProbeHardwareFn = Callable[[Path | None, str | None, bool], HardwareProfile]
DiscoverLocalFn = Callable[[Path | None, Sequence[Path], str | None, bool], list[InstalledModel]]
LoadCatalogFn = Callable[[], list[CatalogModel]]
PickerFn = Callable[..., tuple[FitCandidate, Literal["ollama", "gguf"]] | None]
DownloadFn = Callable[[DownloadPlan, Console | None], DownloadResult]
InputFn = Callable[[str], str]


def _safe_which(binary: str) -> str | None:
    """Locate an executable on PATH while tolerating sandboxed filesystem errors."""
    try:
        return shutil.which(binary)
    except OSError:
        return None


def _should_prompt_model_name(
    *,
    prompt_name: bool | None,
    registry: ModelRegistry | None,
    input_fn: InputFn | None,
    console: Console,
) -> bool:
    """Decide whether `/bestfit` should prompt the user to name a model in the registry."""
    if prompt_name is False:
        return False
    if prompt_name is True:
        return True
    if registry is not None:
        return True
    if input_fn is not None:
        return False
    return console.is_terminal


def _resolve_registry(
    config: KantanConfig,
    registry: ModelRegistry | None,
) -> ModelRegistry:
    """Return an explicit `ModelRegistry` or default to the configured registry path."""
    if registry is not None:
        return registry
    return ModelRegistry(config.resolved_registry_path)


def _default_env_path(config: KantanConfig) -> Path:
    """Resolve ~/.kantan/.env safely with workspace data_dir fallback."""
    try:
        return Path.home() / ".kantan" / ".env"
    except OSError:
        return config.data_dir / ".env"


def _prompt_yes_no(
    prompt: str,
    *,
    default: bool,
    console: Console,
    input_fn: InputFn | None = None,
) -> bool:
    """Prompt the user for a yes/no confirmation safely across TTY and non-TTY streams."""
    default_hint = "Y" if default else "N"
    while True:
        try:
            raw = (
                input_fn(prompt)
                if input_fn is not None
                else console.input(escape(prompt))
            )
        except (EOFError, KeyboardInterrupt):
            return False

        answer = raw.strip().lower()
        if not answer:
            return default
        if answer in {"y", "yes"}:
            return True
        if answer in {"n", "no"}:
            return False
        console.print(
            f"[yellow]Please enter 'y' or 'n' (or press Enter for {default_hint}).[/yellow]"
        )


def _render_download_plan(plan: DownloadPlan, console: Console) -> None:
    """Display a clear pre-download confirmation summary panel."""
    remaining_gb = max(0.0, plan.disk_free_gb - plan.total_gb)
    lines: list[str] = [
        f"[bold]Model:[/bold] {escape(plan.display_name)} ({escape(plan.quant)})",
        f"[bold]Backend:[/bold] {escape(plan.backend)}   "
        f"[bold]Source:[/bold] {escape(plan.source_badge)}",
    ]
    if plan.backend == "ollama" and plan.ollama_tag:
        lines.append(f"[bold]Ollama Tag:[/bold] {escape(plan.ollama_tag)}")
        if plan.destination_dir:
            lines.append(
                f"[bold]Destination:[/bold] {escape(plan.destination_dir)} "
                "[dim](Ollama model store)[/dim]"
            )
    else:
        if plan.hf_repo:
            lines.append(f"[bold]HF Repo:[/bold] {escape(plan.hf_repo)}")
        if plan.files:
            file_list = ", ".join(escape(f.filename) for f in plan.files)
            lines.append(f"[bold]Files:[/bold] {file_list}")
        lines.append(
            f"[bold]Destination:[/bold] {escape(plan.destination_dir)} "
            "[dim](Kantan GGUF store)[/dim]"
        )

    lines.append(
        f"[bold]Download Size:[/bold] ~{plan.total_gb:.2f} GiB   "
        f"[bold]Free Disk:[/bold] {plan.disk_free_gb:.2f} GiB -> ~{remaining_gb:.2f} GiB after"
    )
    for warning in plan.warnings:
        lines.append(f"[yellow]Warning:[/yellow] {escape(warning)}")

    border = "cyan" if plan.disk_ok else "red"
    console.print(
        Panel(
            "\n".join(lines),
            title="Confirm Model Download",
            border_style=border,
        )
    )


def _render_activation_result(act: ActivationResult, console: Console) -> None:
    """Display the outcome of activating a downloaded or local model."""
    lines = [
        f"[bold]Backend:[/bold] {escape(act.backend)}",
        f"[bold]Active Model:[/bold] {escape(act.model_name)}",
        f"[bold]Endpoint:[/bold] {escape(act.base_url)}",
    ]
    if act.managed_server_pid is not None:
        lines.append(
            f"[bold]Managed Server:[/bold] Running locally (PID {act.managed_server_pid}, "
            "auto-stopped on /exit)"
        )
    if act.launch_command and act.managed_server_pid is None:
        cmd_str = " ".join(
            f'"{part}"' if " " in part else part for part in act.launch_command
        )
        lines.append(f"[bold]Launch Command:[/bold] {escape(cmd_str)}")
    if act.detail:
        lines.append(f"[bold]Status:[/bold] {escape(act.detail)}")

    title = "Model Ready" if act.ok else "Model Configured (Action Needed)"
    border = "green" if act.ok else "yellow"
    console.print(Panel("\n".join(lines), title=title, border_style=border))


def _maybe_save_env(
    config: KantanConfig,
    act: ActivationResult,
    *,
    console: Console,
    input_fn: InputFn | None,
    save_env: bool | None,
    env_path: Path | None,
) -> ActivationResult:
    """Optionally persist KANTAN_BASE_URL and KANTAN_MODEL to ~/.kantan/.env."""
    target_env = env_path or _default_env_path(config)
    should_save = save_env
    if should_save is None:
        should_save = _prompt_yes_no(
            f"Save endpoint & model as defaults in {target_env}? [y/N]: ",
            default=False,
            console=console,
            input_fn=input_fn,
        )
    if not should_save:
        if save_env is None:
            console.print("[dim]Not saved to .env (active for this session only).[/dim]")
        return act

    try:
        saved = save_env_defaults(target_env, act.base_url, act.model_name)
    except OSError as exc:
        console.print(
            f"[yellow]Could not save defaults to {escape(str(target_env))}: "
            f"{escape(str(exc))}[/yellow]"
        )
        return act

    console.print(f"Saved defaults to [bold green]{escape(str(saved))}[/bold green].")
    return act.model_copy(update={"saved_env_path": str(saved)})


def _activate_gguf_flow(
    config: KantanConfig,
    gguf_path: Path,
    mmproj_path: Path | None,
    candidate: FitCandidate,
    hw: HardwareProfile,
    runtime_mgr: RuntimeManager,
    *,
    console: Console,
    input_fn: InputFn | None,
    auto_start_server: bool | None,
) -> ActivationResult:
    """Activate a local or freshly downloaded GGUF model, optionally starting llama-server."""
    llama_rt = hw.runtimes.get("llama_server")
    llama_exe = (llama_rt.executable if llama_rt else None) or _safe_which("llama-server")

    start_server = False
    if llama_exe:
        if auto_start_server is not None:
            start_server = auto_start_server
        else:
            start_server = _prompt_yes_no(
                "Start local llama-server for this session "
                "(127.0.0.1:8080, auto-stopped on /exit)? [Y/n]: ",
                default=True,
                console=console,
                input_fn=input_fn,
            )
    else:
        console.print(
            "[yellow]llama-server was not found on PATH. "
            "Preparing launch command so you can start it manually.[/yellow]"
        )

    if start_server:
        console.print("[dim]Starting local llama-server and waiting for /v1/models...[/dim]")

    return runtime_mgr.activate_gguf(
        config=config,
        gguf_path=gguf_path,
        mmproj_path=mmproj_path,
        candidate=candidate,
        start_server=start_server,
        executable=llama_exe,
    )


def _activate_installed_model(
    config: KantanConfig,
    candidate: FitCandidate,
    installed: InstalledModel,
    hw: HardwareProfile,
    runtime_mgr: RuntimeManager,
    *,
    console: Console,
    input_fn: InputFn | None,
    auto_start_server: bool | None,
    check_health: bool = True,
) -> ActivationResult:
    """Activate an already-installed model without re-downloading it."""
    if installed.backend == "endpoint":
        endpoint = installed.endpoint_url or config.base_url
        model_id = installed.model_api_id or installed.display_name
        return runtime_mgr.activate_endpoint(config, endpoint, model_id)

    if installed.backend == "ollama":
        tag = (
            installed.ollama_tag
            or candidate.selected_variant.ollama_tag
            or candidate.model.ollama_tag
            or installed.display_name
        )
        return runtime_mgr.activate_ollama(config, tag, check_health=check_health)

    if installed.gguf_path:
        mmproj = Path(installed.mmproj_path) if installed.mmproj_path else None
        return _activate_gguf_flow(
            config=config,
            gguf_path=Path(installed.gguf_path),
            mmproj_path=mmproj,
            candidate=candidate,
            hw=hw,
            runtime_mgr=runtime_mgr,
            console=console,
            input_fn=input_fn,
            auto_start_server=auto_start_server,
        )

    return ActivationResult(
        ok=False,
        backend="gguf",
        base_url=config.base_url,
        model_name=candidate.model.name,
        detail="Installed model record is missing a GGUF file path.",
    )


def parse_bestfit_repl_arg(arg: str) -> tuple[str, str | None]:
    """Parse `/bestfit <arg>` into a `(mode, query)` tuple.

    Modes: `"default"`, `"hardware"`, `"local"`, `"search"`, `"help"`, `"usage_error"`.
    """
    stripped = arg.strip()
    if not stripped:
        return "default", None

    parts = stripped.split(None, 1)
    head = parts[0].lower()
    tail = parts[1].strip() if len(parts) > 1 else ""

    if head in {"hardware", "hw"}:
        return "hardware", None
    if head in {"local", "installed"}:
        return "local", None
    if head in {"help", "-h", "--help"}:
        return "help", None
    if head == "search":
        if not tail:
            return "usage_error", "Usage: /bestfit search <model_name>"
        return "search", tail

    # Convenient shortcut: `/bestfit qwen2.5` acts as `/bestfit search qwen2.5`
    return "search", stripped


def render_bestfit_usage(console: Console) -> None:
    """Print concise usage examples for /bestfit subcommands."""
    console.print(
        Panel(
            "[bold cyan]/bestfit[/bold cyan]                 "
            "Recommend & pick the best local VLMs for your hardware\n"
            "[bold cyan]/bestfit search <name>[/bold cyan]   "
            "Search curated & Hugging Face models + fitting alternatives\n"
            "[bold cyan]/bestfit local[/bold cyan]           "
            "List and activate models already installed on this machine\n"
            "[bold cyan]/bestfit hardware[/bold cyan]        "
            "Show detected GPU, VRAM, RAM, disk, and local runtimes",
            title="Kantan /bestfit Commands",
            border_style="cyan",
        )
    )


def run_bestfit(
    config: KantanConfig,
    *,
    search_query: str | None = None,
    local_only: bool = False,
    hardware_only: bool = False,
    backend: RuntimeBackend | None = None,
    show_all: bool = False,
    assume_yes: bool = False,
    auto_start_server: bool | None = None,
    save_env: bool | None = None,
    probe_network: bool = True,
    console: Console | None = None,
    runtime_manager: RuntimeManager | None = None,
    registry: ModelRegistry | None = None,
    prompt_name: bool | None = None,
    input_fn: InputFn | None = None,
    env_path: Path | None = None,
    probe_hardware_fn: ProbeHardwareFn = probe_hardware,
    discover_local_fn: DiscoverLocalFn = discover_local_models,
    load_catalog_fn: LoadCatalogFn = load_curated_catalog,
    picker_fn: PickerFn = pick_model_interactive,
    download_fn: DownloadFn = execute_download_plan,
    hf_client: httpx.Client | None = None,
) -> ActivationResult | None:
    """Run the full `/bestfit` workflow: profile -> discover -> score -> pick -> install -> use."""
    out = console or Console()
    rt_mgr = runtime_manager or RuntimeManager()
    preferred = backend or RuntimeBackend(config.preferred_backend)
    should_prompt_name = _should_prompt_model_name(
        prompt_name=prompt_name,
        registry=registry,
        input_fn=input_fn,
        console=out,
    )

    with out.status("[dim]Detecting hardware & local models...[/dim]", spinner="dots"):
        hw = probe_hardware_fn(config.resolved_models_dir, config.base_url, probe_network)

        if hardware_only:
            installed: list[InstalledModel] = []
            catalog: list[CatalogModel] = []
        else:
            if discover_local_fn is discover_local_models:
                installed = discover_local_models(
                    config.resolved_models_dir,
                    config.extra_model_dirs,
                    config.base_url,
                    probe_network,
                    known_runtimes=hw.runtimes,
                )
            else:
                installed = discover_local_fn(
                    config.resolved_models_dir,
                    config.extra_model_dirs,
                    config.base_url,
                    probe_network,
                )
            catalog = load_catalog_fn()

    if hardware_only:
        render_hardware_table(hw, out)
        render_rich_status_bar(out, config, ExecutionMode.AUTO)
        return None

    status_note = ""
    title = "Kantan /bestfit"
    show_all_default = show_all

    if local_only:
        title = "Kantan /bestfit local (Installed Models)"
        candidates = rank_local_models(hw, installed, catalog, preferred_backend=preferred)
        show_all_default = True
        if not candidates:
            out.print(
                "[yellow]No local models detected on this machine yet.[/yellow] "
                "Run [bold cyan]/bestfit[/bold cyan] to browse models that fit your hardware."
            )
            return None
    elif search_query:
        title = f"Kantan /bestfit search: {search_query}"
        candidates, hf_note = rank_search_results(
            query=search_query,
            hw=hw,
            catalog=catalog,
            installed=installed,
            preferred_backend=preferred,
            allow_hf_search=config.allow_hf_search and probe_network,
            hf_client=hf_client,
        )
        show_all_default = True
        if hf_note:
            status_note = hf_note
        if not candidates:
            out.print(
                f"[yellow]No models found matching {escape(search_query)!r}.[/yellow] "
                "Try a broader family name like [bold]qwen[/bold], [bold]gemma[/bold], "
                "or [bold]ui-tars[/bold]."
            )
            return None
    else:
        candidates = rank_bestfit_models(
            hw=hw,
            catalog=catalog,
            installed=installed,
            preferred_backend=preferred,
            include_too_big=True,
        )
        if installed:
            status_note = f"{len(installed)} local model(s) detected (press 'i' for installed only)"
        if not candidates:
            out.print("[yellow]Model catalog is empty.[/yellow]")
            return None

    picker_kwargs: dict[str, object] = {
        "candidates": candidates,
        "hw": hw,
        "title": title,
        "initial_backend": preferred,
        "show_all_default": show_all_default,
        "installed_only_default": False,
        "status_note": status_note,
        "console": out,
        "input_fn": input_fn,
    }
    if picker_fn is pick_model_interactive:
        picker_kwargs["status_config"] = config
        picker_kwargs["status_mode"] = ExecutionMode.AUTO
    selection = picker_fn(**picker_kwargs)
    if selection is None:
        out.print("[dim]Selection cancelled.[/dim]")
        return None

    candidate, chosen_backend = selection

    # Case 1: Model is already installed locally — skip downloading!
    if candidate.installed is not None:
        inst = candidate.installed
        use_installed = inst.backend == "endpoint" or inst.backend == chosen_backend
        if not use_installed:
            use_installed = _prompt_yes_no(
                f"{candidate.model.name} is already installed via {inst.backend}. "
                f"Use the installed version instead of downloading for {chosen_backend}? [Y/n]: ",
                default=True,
                console=out,
                input_fn=input_fn,
            )

        if use_installed:
            out.print(
                f"Activating already-installed model "
                f"[bold green]{escape(inst.display_name)}[/bold green] ({escape(inst.backend)})..."
            )
            act = _activate_installed_model(
                config=config,
                candidate=candidate,
                installed=inst,
                hw=hw,
                runtime_mgr=rt_mgr,
                console=out,
                input_fn=input_fn,
                auto_start_server=auto_start_server,
                check_health=probe_network,
            )
            _render_activation_result(act, out)
            registered_local: RegisteredModel | None = None
            if act.ok:
                if should_prompt_name:
                    active_registry = _resolve_registry(config, registry)
                    registered_local = prompt_and_register_model(
                        active_registry,
                        backend=inst.backend,
                        model_id=candidate.model.id,
                        display_name=inst.display_name,
                        ollama_tag=(
                            inst.ollama_tag
                            or (act.model_name if inst.backend == "ollama" else None)
                        ),
                        gguf_path=inst.gguf_path,
                        mmproj_path=inst.mmproj_path,
                        endpoint_url=inst.endpoint_url,
                        quantization=inst.quantization or candidate.selected_variant.quant,
                        context_tokens=inst.context_length or candidate.memory.context_tokens,
                        gpu_layers=candidate.gpu_layers,
                        use_cpu_moe=candidate.use_cpu_moe,
                        has_vision=inst.has_vision,
                        console=out,
                        input_fn=input_fn,
                    )
                    if registered_local is not None:
                        config.active_alias = registered_local.name
                        try:
                            active_registry.mark_loaded(registered_local.name)
                        except OSError:
                            pass
                act = _maybe_save_env(
                    config,
                    act,
                    console=out,
                    input_fn=input_fn,
                    save_env=save_env,
                    env_path=env_path,
                )
                active_label = (
                    registered_local.name if registered_local is not None else act.model_name
                )
                out.print(
                    f"[green]Ready![/green] Type any task at the [bold cyan]kantan>[/bold cyan] "
                    f"prompt to use [bold]{escape(active_label)}[/bold]."
                )
            return act

    # Case 2: Model needs to be downloaded — build verified plan and confirm first.
    try:
        plan = build_download_plan(
            candidate=candidate,
            hw=hw,
            models_dir=config.resolved_models_dir,
            backend=chosen_backend,
        )
    except ValueError as exc:
        out.print(
            f"[yellow]Cannot download {escape(candidate.model.name)}: "
            f"{escape(str(exc))}[/yellow]"
        )
        return None

    _render_download_plan(plan, out)

    if not plan.disk_ok:
        out.print(
            "[red]Download aborted:[/red] Insufficient free disk space for safe download "
            "(requires 1.25x download size + 2 GiB safety headroom)."
        )
        return None

    if not assume_yes:
        confirmed = _prompt_yes_no(
            f"Download {plan.display_name} ({plan.quant}, ~{plan.total_gb:.2f} GiB) now? [Y/n]: ",
            default=True,
            console=out,
            input_fn=input_fn,
        )
        if not confirmed:
            out.print("[dim]Download cancelled.[/dim]")
            return None

    dl_result = download_fn(plan, out)
    if dl_result.cancelled:
        out.print(
            "[yellow]Download cancelled.[/yellow] "
            "Any partial GGUF file was kept so you can resume later."
        )
        return None
    if not dl_result.ok:
        out.print(
            Panel(
                escape(dl_result.error or "Unknown download failure."),
                title="Download Failed",
                border_style="red",
            )
        )
        return None

    # Case 3: Post-download naming and zero-friction activation.
    registered_dl: RegisteredModel | None = None
    active_dl_registry: ModelRegistry | None = None

    if dl_result.backend == "ollama":
        tag = dl_result.ollama_tag or plan.ollama_tag or candidate.model.id
        dest_note = f" -> {escape(plan.destination_dir)}" if plan.destination_dir else ""
        out.print(f"[green]Download complete:[/green] {escape(tag)}{dest_note}")
        if should_prompt_name:
            active_dl_registry = _resolve_registry(config, registry)
            registered_dl = prompt_and_register_model(
                active_dl_registry,
                backend="ollama",
                model_id=candidate.model.id,
                display_name=candidate.model.name,
                ollama_tag=tag,
                quantization=candidate.selected_variant.quant,
                context_tokens=candidate.memory.context_tokens,
                gpu_layers=candidate.gpu_layers,
                use_cpu_moe=candidate.use_cpu_moe,
                has_vision=candidate.model.has_vision,
                console=out,
                input_fn=input_fn,
            )
        act = rt_mgr.activate_ollama(config, tag, check_health=probe_network)
    elif dl_result.gguf_path:
        out.print(f"[green]Download complete:[/green] {escape(dl_result.gguf_path)}")
        if should_prompt_name:
            active_dl_registry = _resolve_registry(config, registry)
            registered_dl = prompt_and_register_model(
                active_dl_registry,
                backend="gguf",
                model_id=candidate.model.id,
                display_name=candidate.model.name,
                gguf_path=dl_result.gguf_path,
                mmproj_path=dl_result.mmproj_path,
                quantization=candidate.selected_variant.quant,
                context_tokens=candidate.memory.context_tokens,
                gpu_layers=candidate.gpu_layers,
                use_cpu_moe=candidate.use_cpu_moe,
                has_vision=candidate.model.has_vision,
                console=out,
                input_fn=input_fn,
            )
        mmproj = Path(dl_result.mmproj_path) if dl_result.mmproj_path else None
        act = _activate_gguf_flow(
            config=config,
            gguf_path=Path(dl_result.gguf_path),
            mmproj_path=mmproj,
            candidate=candidate,
            hw=hw,
            runtime_mgr=rt_mgr,
            console=out,
            input_fn=input_fn,
            auto_start_server=auto_start_server,
        )
    else:
        act = ActivationResult(
            ok=False,
            backend=dl_result.backend,
            base_url=config.base_url,
            model_name=candidate.model.name,
            detail="Download completed, but no model artifact path was returned.",
        )

    if act.ok and registered_dl is not None:
        config.active_alias = registered_dl.name
        if active_dl_registry is not None:
            try:
                active_dl_registry.mark_loaded(registered_dl.name)
            except OSError:
                pass

    _render_activation_result(act, out)
    if act.ok:
        act = _maybe_save_env(
            config,
            act,
            console=out,
            input_fn=input_fn,
            save_env=save_env,
            env_path=env_path,
        )
        active_label = registered_dl.name if registered_dl is not None else act.model_name
        out.print(
            f"[green]Ready![/green] Type any task at the [bold cyan]kantan>[/bold cyan] "
            f"prompt to use [bold]{escape(active_label)}[/bold]."
        )
    return act
