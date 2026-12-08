"""Post-download model naming and `/load`, `/unload`, `/rename`, `/remove` handlers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from kantan.config import KantanConfig
from kantan.inference.local_models import discover_local_models
from kantan.inference.model_registry import (
    ModelRegistry,
    slugify_default_name,
    validate_model_name,
)
from kantan.inference.models import ActivationResult, InstalledModel, RegisteredModel
from kantan.inference.runtime_mgr import RuntimeManager

InputFn = Callable[[str], str]

_DEFAULT_OLLAMA_API_URL = "http://127.0.0.1:11434"


def _derive_ollama_api_url(endpoint_url: str | None) -> str:
    """Convert an optional Ollama root or `/v1` URL into its native API base URL."""
    if not endpoint_url or not endpoint_url.strip():
        return _DEFAULT_OLLAMA_API_URL
    cleaned = endpoint_url.strip().rstrip("/")
    if cleaned.lower().endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned or _DEFAULT_OLLAMA_API_URL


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


def _format_launch_command(command: list[str]) -> str:
    """Render a subprocess argv list into a copy-pasteable shell string."""
    return " ".join(f'"{part}"' if " " in part else part for part in command)


def _safe_discover_local(
    config: KantanConfig,
    probe_network: bool,
    discover_local_fn: Callable[..., list[InstalledModel]] | None,
) -> list[InstalledModel]:
    """Discover local models safely across standard and mocked discovery callables."""
    fn = discover_local_fn or discover_local_models
    try:
        return fn(
            config.resolved_models_dir,
            config.extra_model_dirs,
            config.base_url,
            probe_network,
        )
    except TypeError:
        try:
            return fn()
        except Exception:
            return []
    except OSError:
        return []


def _match_unnamed_local_models(
    query: str,
    installed: list[InstalledModel],
) -> list[InstalledModel]:
    """Find installed local models matching `query` by tag, display name, id, or GGUF stem."""
    needle = query.strip().lower()
    if not needle:
        return []

    matches: list[InstalledModel] = []
    for inst in installed:
        keys: set[str] = {
            inst.id.strip().lower(),
            inst.display_name.strip().lower(),
        }
        if inst.ollama_tag:
            tag_lower = inst.ollama_tag.strip().lower()
            keys.add(tag_lower)
            if tag_lower.endswith(":latest"):
                keys.add(tag_lower[:-7])
        if inst.model_api_id:
            keys.add(inst.model_api_id.strip().lower())
        if inst.gguf_path:
            gguf_file = Path(inst.gguf_path)
            keys.add(gguf_file.stem.lower())
            keys.add(gguf_file.name.lower())
        if needle in keys:
            matches.append(inst)
    return matches


def _render_load_usage(console: Console) -> None:
    """Print concise usage examples for `/load` subcommands."""
    console.print(
        Panel(
            "[bold cyan]/load[/bold cyan]                          "
            "List all named models in Kantan's registry\n"
            "[bold cyan]/load <name> [--default][/bold cyan]       "
            "Load a named model onto GPU (and optionally mark default)\n"
            "[bold cyan]/load unload[/bold cyan]                   "
            "Unload the active model and free GPU VRAM\n"
            "[bold cyan]/load rename <old> <new>[/bold cyan]       "
            "Rename a saved model alias\n"
            "[bold cyan]/load remove <name>[/bold cyan]            "
            "Remove a saved alias (keeps weight files on disk)",
            title="Kantan /load Commands",
            border_style="cyan",
        )
    )


def _render_loaded_panel(
    entry: RegisteredModel,
    act: ActivationResult,
    *,
    is_registered: bool,
    is_default: bool,
    console: Console,
) -> None:
    """Render a crisp green summary panel when a model finishes loading."""
    alias_label = escape(entry.name) if is_registered else "[dim](unnamed local)[/dim]"
    if is_registered and is_default:
        alias_label = f"{alias_label} [cyan](default)[/cyan]"

    model_label = escape(entry.display_name)
    if act.model_name and act.model_name.lower() != entry.display_name.lower():
        model_label = f"{model_label} [dim]({escape(act.model_name)})[/dim]"

    lines = [
        f"[bold]Alias:[/bold] {alias_label}",
        f"[bold]Model:[/bold] {model_label}",
        f"[bold]Backend:[/bold] {escape(act.backend)}",
        f"[bold]Endpoint:[/bold] {escape(act.base_url)}",
    ]
    if act.managed_server_pid is not None:
        lines.append(
            f"[bold]PID:[/bold] {act.managed_server_pid} "
            "[dim](managed llama-server, auto-stopped on /exit)[/dim]"
        )
    if act.detail:
        lines.append(f"[bold]Status:[/bold] {escape(act.detail)}")

    console.print(Panel("\n".join(lines), title="Model Loaded", border_style="green"))
    console.print("[green]Ready![/green] Start chatting at the [bold cyan]>[/bold cyan] prompt.")


def _render_load_error_panel(
    entry: RegisteredModel,
    act: ActivationResult,
    *,
    is_registered: bool,
    console: Console,
) -> None:
    """Render an informative yellow/red status panel when model loading fails."""
    lines: list[str] = []
    if is_registered:
        lines.append(f"[bold]Alias:[/bold] {escape(entry.name)}")
    lines.extend(
        [
            f"[bold]Model:[/bold] {escape(entry.display_name)}",
            f"[bold]Backend:[/bold] {escape(act.backend)}",
            f"[bold]Endpoint:[/bold] {escape(act.base_url)}",
        ]
    )
    if act.detail:
        lines.append(f"[bold]Status:[/bold] {escape(act.detail)}")
    if act.launch_command:
        cmd_str = _format_launch_command(act.launch_command)
        lines.append(f"[bold]Launch Command:[/bold] {escape(cmd_str)}")

    border = "yellow" if act.launch_command else "red"
    title = "Model Load Needs Action" if act.launch_command else "Model Load Failed"
    console.print(Panel("\n".join(lines), title=title, border_style=border))


def prompt_and_register_model(
    registry: ModelRegistry,
    *,
    backend: Literal["ollama", "gguf", "endpoint"],
    model_id: str,
    display_name: str,
    ollama_tag: str | None = None,
    gguf_path: str | None = None,
    mmproj_path: str | None = None,
    endpoint_url: str | None = None,
    quantization: str | None = None,
    context_tokens: int = 16384,
    gpu_layers: int = -1,
    use_cpu_moe: bool = False,
    has_vision: bool = True,
    console: Console | None = None,
    input_fn: InputFn | None = None,
    set_default: bool = False,
) -> RegisteredModel | None:
    """Prompt the user for a unique model alias and persist it to Kantan's model registry."""
    out = console or Console()

    existing = registry.find_by_artifact(ollama_tag=ollama_tag, gguf_path=gguf_path)
    if existing is not None:
        out.print(f"[dim]Model is already named '{escape(existing.name)}'.[/dim]")
        return existing

    suggested = registry.suggest_unique_name(model_id or display_name, quant=quantization)
    prompt_text = f"Name this model for /load (press Enter for '{suggested}'): "

    while True:
        hit_eof = False
        try:
            raw = (
                input_fn(prompt_text)
                if input_fn is not None
                else out.input(escape(prompt_text))
            )
        except KeyboardInterrupt:
            out.print("[dim]Model naming cancelled.[/dim]")
            return None
        except EOFError:
            raw = ""
            hit_eof = True

        candidate_raw = raw.strip() or suggested
        try:
            clean_name = validate_model_name(candidate_raw)
        except ValueError as exc:
            out.print(f"[yellow]{escape(str(exc))}[/yellow]")
            if hit_eof:
                return None
            continue

        if registry.name_exists(clean_name):
            conflict = registry.get(clean_name)
            if conflict is not None:
                out.print(
                    f"[yellow]A model named '{escape(conflict.name)}' already exists "
                    f"({escape(conflict.display_name)}). Please choose a different name.[/yellow]"
                )
            else:
                out.print(
                    f"[yellow]A model named '{escape(clean_name)}' already exists. "
                    "Please choose a different name.[/yellow]"
                )
            if hit_eof:
                return None
            continue

        entry = RegisteredModel(
            name=clean_name,
            backend=backend,
            model_id=model_id,
            display_name=display_name,
            ollama_tag=ollama_tag,
            gguf_path=gguf_path,
            mmproj_path=mmproj_path,
            endpoint_url=endpoint_url,
            quantization=quantization,
            context_tokens=context_tokens,
            gpu_layers=gpu_layers,
            use_cpu_moe=use_cpu_moe,
            has_vision=has_vision,
        )
        try:
            saved = registry.register(entry)
        except ValueError as exc:
            out.print(f"[yellow]{escape(str(exc))}[/yellow]")
            if hit_eof:
                return None
            continue
        except OSError as exc:
            out.print(f"[red]Could not save model registry:[/red] {escape(str(exc))}")
            return None

        if set_default:
            try:
                marked = registry.mark_loaded(saved.name, set_default=True)
                if marked is not None:
                    saved = marked
            except OSError:
                pass

        out.print(
            f"[green]Saved as[/green] [bold cyan]{escape(saved.name)}[/bold cyan] "
            f"— run [bold]/load {escape(saved.name)}[/bold] anytime!"
        )
        return saved


def render_registered_models(
    registry: ModelRegistry,
    config: KantanConfig,
    console: Console,
) -> None:
    """Render a Rich table of all user-named models in Kantan's registry."""
    data = registry.load()
    if not data.models:
        console.print(
            "[dim]No named models yet. Run [bold cyan]/bestfit[/bold cyan] to download & name "
            "a model, or [bold cyan]/bestfit local[/bold cyan] to name one you already have.[/dim]"
        )
        return

    active_lower = config.active_alias.strip().lower() if config.active_alias else None
    default_lower = data.default_model.strip().lower() if data.default_model else None

    table = Table(title="Saved Models (/load <name>)")
    table.add_column("Name", style="bold cyan", no_wrap=True)
    table.add_column("Model")
    table.add_column("Backend", no_wrap=True)
    table.add_column("Quant", no_wrap=True)
    table.add_column("Status", no_wrap=True)

    for model in data.models:
        name_lower = model.name.lower()
        status_parts: list[str] = []
        if active_lower is not None and name_lower == active_lower:
            status_parts.append("[bold green]Active[/bold green]")
        if default_lower is not None and name_lower == default_lower:
            status_parts.append("[cyan]Default[/cyan]")
        status_cell = ", ".join(status_parts) if status_parts else "[dim]-[/dim]"

        table.add_row(
            escape(model.name),
            escape(model.display_name),
            escape(model.backend),
            escape(model.quantization or "-"),
            status_cell,
        )

    console.print(table)


def unload_model_command(
    config: KantanConfig,
    runtime_manager: RuntimeManager,
    console: Console,
) -> str:
    """Unload any active Ollama model or managed `llama-server` and clear `active_alias`."""
    msg = runtime_manager.unload_all()
    config.active_alias = None
    console.print(f"[cyan]{escape(msg)}[/cyan]")
    return msg


def rename_model_command(
    old_name: str,
    new_name: str,
    *,
    registry: ModelRegistry,
    config: KantanConfig,
    console: Console,
) -> RegisteredModel | None:
    """Rename a saved model alias in the registry and update `config.active_alias` if active."""
    clean_old = old_name.strip()
    clean_new = new_name.strip()
    if not clean_old or not clean_new:
        console.print("[yellow]Usage: /load rename <old_name> <new_name>[/yellow]")
        return None

    try:
        updated = registry.rename(clean_old, clean_new)
    except KeyError as exc:
        detail = str(exc.args[0]) if exc.args else str(exc)
        console.print(f"[yellow]{escape(detail)}[/yellow]")
        return None
    except ValueError as exc:
        console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        return None
    except OSError as exc:
        console.print(f"[red]Could not update model registry:[/red] {escape(str(exc))}")
        return None

    if (
        config.active_alias is not None
        and config.active_alias.strip().lower() == clean_old.lower()
    ):
        config.active_alias = updated.name

    console.print(
        f"[green]Renamed[/green] [dim]{escape(clean_old)}[/dim] -> "
        f"[bold cyan]{escape(updated.name)}[/bold cyan]."
    )
    return updated


def remove_model_alias_command(
    name: str,
    *,
    registry: ModelRegistry,
    config: KantanConfig,
    console: Console,
) -> bool:
    """Remove a saved alias from Kantan's registry without deleting model files on disk."""
    clean = name.strip()
    if not clean:
        console.print("[yellow]Usage: /load remove <name>[/yellow]")
        return False

    existing = registry.get(clean)
    try:
        removed = registry.remove(clean)
    except OSError as exc:
        console.print(f"[red]Could not update model registry:[/red] {escape(str(exc))}")
        return False

    if not removed:
        console.print(f"[yellow]No saved model named '{escape(clean)}'.[/yellow]")
        return False

    if config.active_alias is not None and config.active_alias.strip().lower() == clean.lower():
        config.active_alias = None

    label = existing.name if existing is not None else clean
    console.print(
        f"[green]Removed alias[/green] [bold cyan]{escape(label)}[/bold cyan] "
        "[dim](model weight files on disk were not deleted).[/dim]"
    )
    return True


def load_model_command(
    config: KantanConfig,
    arg: str,
    *,
    registry: ModelRegistry,
    runtime_manager: RuntimeManager,
    console: Console,
    input_fn: InputFn | None = None,
    probe_network: bool = True,
    discover_local_fn: Callable[..., list[InstalledModel]] | None = None,
) -> ActivationResult | None:
    """Dispatch `/load` subcommands and load named or unnamed local models onto GPU."""
    tokens = arg.strip().split()
    if not tokens:
        render_registered_models(registry, config, console)
        return None

    head = tokens[0].lower()
    if head == "list":
        render_registered_models(registry, config, console)
        return None
    if head in {"help", "-h", "--help"}:
        _render_load_usage(console)
        return None
    if head == "unload":
        unload_model_command(config, runtime_manager, console)
        return None
    if head == "rename":
        if len(tokens) != 3:
            console.print("[yellow]Usage: /load rename <old_name> <new_name>[/yellow]")
            return None
        rename_model_command(
            tokens[1],
            tokens[2],
            registry=registry,
            config=config,
            console=console,
        )
        return None
    if head in {"remove", "delete"}:
        if len(tokens) != 2:
            console.print("[yellow]Usage: /load remove <name>[/yellow]")
            return None
        remove_model_alias_command(
            tokens[1],
            registry=registry,
            config=config,
            console=console,
        )
        return None

    set_default = False
    name_tokens: list[str] = []
    for tok in tokens:
        if tok in {"--default", "-d"}:
            set_default = True
        else:
            name_tokens.append(tok)

    if not name_tokens:
        render_registered_models(registry, config, console)
        return None

    requested_name = " ".join(name_tokens).strip()
    entry = registry.get(requested_name)
    is_registered = entry is not None

    if entry is None:
        local_models = _safe_discover_local(config, probe_network, discover_local_fn)
        matches = _match_unnamed_local_models(requested_name, local_models)

        if len(matches) == 1:
            local_match = matches[0]
            existing_by_artifact = registry.find_by_artifact(
                ollama_tag=local_match.ollama_tag,
                gguf_path=local_match.gguf_path,
            )
            if existing_by_artifact is not None:
                console.print(
                    f"[dim]Local model '{escape(local_match.display_name)}' is already named "
                    f"'{escape(existing_by_artifact.name)}'.[/dim]"
                )
                entry = existing_by_artifact
                is_registered = True
            else:
                console.print(
                    f"[cyan]Found unnamed local model '{escape(local_match.display_name)}'.[/cyan]"
                )
                should_name = _prompt_yes_no(
                    f"Save a short name for '{local_match.display_name}' for /load? [Y/n]: ",
                    default=True,
                    console=console,
                    input_fn=input_fn,
                )
                if should_name:
                    saved = prompt_and_register_model(
                        registry,
                        backend=local_match.backend,
                        model_id=local_match.model_api_id or local_match.id,
                        display_name=local_match.display_name,
                        ollama_tag=local_match.ollama_tag,
                        gguf_path=local_match.gguf_path,
                        mmproj_path=local_match.mmproj_path,
                        endpoint_url=local_match.endpoint_url,
                        quantization=local_match.quantization,
                        context_tokens=local_match.context_length or 16384,
                        has_vision=local_match.has_vision,
                        console=console,
                        input_fn=input_fn,
                        set_default=set_default,
                    )
                    if saved is not None:
                        entry = saved
                        is_registered = True

                if entry is None:
                    fallback_name = slugify_default_name(
                        local_match.ollama_tag or local_match.display_name or local_match.id
                    )
                    entry = RegisteredModel(
                        name=fallback_name,
                        backend=local_match.backend,
                        model_id=local_match.model_api_id or local_match.id,
                        display_name=local_match.display_name,
                        ollama_tag=local_match.ollama_tag,
                        gguf_path=local_match.gguf_path,
                        mmproj_path=local_match.mmproj_path,
                        endpoint_url=local_match.endpoint_url,
                        quantization=local_match.quantization,
                        context_tokens=local_match.context_length or 16384,
                        has_vision=local_match.has_vision,
                    )
                    is_registered = False
        elif len(matches) > 1:
            options = ", ".join(escape(m.display_name) for m in matches[:5])
            console.print(
                f"[yellow]Multiple unnamed local models matched '{escape(requested_name)}': "
                f"{options}. Run /bestfit local to pick and name one.[/yellow]"
            )
            return None
        else:
            console.print(f"[yellow]No saved model named '{escape(requested_name)}'.[/yellow]")
            render_registered_models(registry, config, console)
            return None

    if entry.backend == "ollama" and entry.endpoint_url:
        ok_art, art_msg = registry.verify_artifact_exists(
            entry,
            probe_ollama=probe_network,
            ollama_url=_derive_ollama_api_url(entry.endpoint_url),
        )
    else:
        ok_art, art_msg = registry.verify_artifact_exists(
            entry,
            probe_ollama=probe_network,
        )

    if not ok_art:
        console.print(f"[red]Model artifact missing:[/red] {escape(art_msg)}")
        if is_registered:
            remove_stale = _prompt_yes_no(
                f"Remove stale alias '{entry.name}'? [y/N]: ",
                default=False,
                console=console,
                input_fn=input_fn,
            )
            if remove_stale:
                try:
                    registry.remove(entry.name)
                except OSError as exc:
                    console.print(
                        f"[red]Could not update model registry:[/red] {escape(str(exc))}"
                    )
                else:
                    if (
                        config.active_alias is not None
                        and config.active_alias.strip().lower() == entry.name.lower()
                    ):
                        config.active_alias = None
                    console.print(
                        f"[green]Removed stale alias[/green] "
                        f"[bold cyan]{escape(entry.name)}[/bold cyan]."
                    )
        return None

    with console.status(
        f"[dim]Loading '{escape(entry.name)}' ({escape(entry.display_name)}) onto GPU...[/dim]",
        spinner="dots",
    ):
        act = runtime_manager.load_registered_model(
            config,
            entry,
            warm_ollama=probe_network,
            start_llama_server=True,
        )

    if not is_registered:
        config.active_alias = None

    if act.ok:
        is_default_now = set_default
        if is_registered:
            try:
                registry.mark_loaded(entry.name, set_default=set_default)
            except OSError:
                pass
            default_entry = registry.get_default()
            is_default_now = (
                default_entry is not None
                and default_entry.name.lower() == entry.name.lower()
            )
        _render_loaded_panel(
            entry,
            act,
            is_registered=is_registered,
            is_default=is_default_now,
            console=console,
        )
    else:
        _render_load_error_panel(entry, act, is_registered=is_registered, console=console)

    return act
