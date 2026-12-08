"""Interactive `/bestfit` terminal picker UI and hardware summary renderer."""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from prompt_toolkit.application import Application
from prompt_toolkit.application.current import get_app
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.input import Input
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import ConditionalContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.output import Output
from prompt_toolkit.styles import Style
from rich.console import Console
from rich.table import Table
from rich.text import Text

from kantan.config import KantanConfig
from kantan.inference.models import (
    FitCandidate,
    FitTier,
    HardwareProfile,
    ModelSource,
    RuntimeBackend,
)
from kantan.status_bar import (
    DEFAULT_LEFT_HINT,
    STATUS_BAR_PTK_STYLE,
    create_ptk_rule_window,
    create_ptk_status_bar_container,
    render_rich_status_bar,
)
from kantan.types import ExecutionMode

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[@-Z\\-_]")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")

_FIT_RICH_STYLES: dict[FitTier, str] = {
    FitTier.PERFECT: "bold green",
    FitTier.GOOD: "bold cyan",
    FitTier.TIGHT: "bold yellow",
    FitTier.TOO_BIG: "bold red",
}

_FIT_PTK_CLASSES: dict[FitTier, str] = {
    FitTier.PERFECT: "class:fit.perfect",
    FitTier.GOOD: "class:fit.good",
    FitTier.TIGHT: "class:fit.tight",
    FitTier.TOO_BIG: "class:fit.too_big",
}

_SOURCE_LABELS: dict[ModelSource, str] = {
    ModelSource.CURATED: "Curated",
    ModelSource.HF_COMMUNITY: "HF Community",
    ModelSource.LOCAL_ONLY: "Local",
}

_BACKEND_CYCLE: tuple[RuntimeBackend, ...] = (
    RuntimeBackend.AUTO,
    RuntimeBackend.OLLAMA,
    RuntimeBackend.GGUF,
)

_PICKER_STYLE = Style.from_dict(
    {
        **STATUS_BAR_PTK_STYLE,
        "header": "bg:#161b22 #c9d1d9",
        "header.title": "bg:#161b22 #79c0ff bold",
        "header.hw": "bg:#161b22 #8b949e",
        "header.meta": "bg:#161b22 #c9d1d9",
        "header.accent": "bg:#161b22 #79c0ff bold",
        "header.filter.active": "bg:#1f6feb #ffffff bold",
        "header.note": "bg:#161b22 #d29922",
        "separator": "bg:#0d1117 #30363d",
        "table.header": "bg:#161b22 #79c0ff bold",
        "table.body": "bg:#0d1117 #c9d1d9",
        "table.empty": "bg:#0d1117 #8b949e italic",
        "table.scroll": "bg:#0d1117 #8b949e",
        "row.normal": "bg:#0d1117 #c9d1d9",
        "row.dim": "bg:#0d1117 #8b949e",
        "row.selected": "bg:#1f6feb #ffffff bold",
        "fit.perfect": "bg:#0d1117 #3fb950 bold",
        "fit.good": "bg:#0d1117 #58a6ff bold",
        "fit.tight": "bg:#0d1117 #d29922 bold",
        "fit.too_big": "bg:#0d1117 #f85149 bold",
        "detail": "bg:#161b22 #c9d1d9",
        "detail.title": "bg:#161b22 #e6edf3 bold",
        "detail.warning": "bg:#161b22 #d29922",
        "detail.muted": "bg:#161b22 #8b949e",
        "footer": "bg:#0d1117 #8b949e",
        "footer.key": "bg:#0d1117 #79c0ff bold",
    }
)


def _sanitize_text(value: str) -> str:
    """Strip ANSI escape codes and control characters for safe terminal display."""
    cleaned = _ANSI_ESCAPE_RE.sub("", value)
    cleaned = _CONTROL_CHARS_RE.sub(" ", cleaned)
    return cleaned.strip()


def _truncate(text: str, width: int) -> str:
    """Truncate text cleanly to fit within a fixed column width."""
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width == 1:
        return text[:1]
    return f"{text[: width - 1]}…"


def _format_speed(tok_s: float) -> str:
    """Format estimated throughput as a compact tokens/sec string."""
    if tok_s <= 0:
        return "-"
    if tok_s < 10.0:
        return f"{tok_s:.1f} t/s"
    return f"{tok_s:.0f} t/s"


def _format_params(candidate: FitCandidate) -> str:
    """Format parameter count, including active params for MoE models."""
    total = f"{candidate.model.params_b:g}B"
    if candidate.model.is_moe and candidate.model.active_params_b:
        return f"{total} ({candidate.model.active_params_b:g}B active)"
    return total


def _format_hw_summary(hw: HardwareProfile) -> str:
    """Build a compact one-line hardware summary for headers."""
    if hw.is_unified_memory:
        gpu_part = (
            f"{_sanitize_text(hw.primary_gpu_name)} | "
            f"Unified {hw.unified_wired_budget_gb:.1f} GB budget"
        )
    elif hw.has_gpu:
        gpu_part = (
            f"{_sanitize_text(hw.primary_gpu_name)} | "
            f"VRAM {hw.total_vram_gb:.1f} GB ({hw.free_vram_gb:.1f} free)"
        )
    else:
        gpu_part = f"CPU only ({hw.cpu_cores} cores)"

    return (
        f"{gpu_part} | RAM {hw.ram_total_gb:.1f} GB ({hw.ram_available_gb:.1f} avail) | "
        f"Disk {hw.disk_free_gb:.1f} GB free"
    )


@dataclass
class PickerState:
    """Pure, testable state controller for the interactive `/bestfit` picker."""

    candidates: Sequence[FitCandidate]
    hw: HardwareProfile
    title: str = "Kantan /bestfit"
    show_all: bool = False
    installed_only: bool = False
    backend_filter: RuntimeBackend = RuntimeBackend.AUTO
    search_filter: str = ""
    filter_editing: bool = False
    status_note: str = ""
    selected_index: int = 0
    status_config: KantanConfig | None = None
    status_mode: ExecutionMode = ExecutionMode.AUTO
    status_dry_run: bool = False

    def __post_init__(self) -> None:
        self.candidates = list(self.candidates)
        self.visible_candidates()

    def _matches_backend(self, candidate: FitCandidate) -> bool:
        if self.backend_filter == RuntimeBackend.AUTO:
            return True
        target = self.backend_filter.value
        if target in candidate.available_backends:
            return True
        return candidate.installed is not None and candidate.installed.backend == target

    def _matches_search(self, candidate: FitCandidate, query: str) -> bool:
        if not query:
            return True
        haystacks = (
            candidate.model.name,
            candidate.model.id,
            candidate.model.family,
            candidate.selected_variant.quant,
            *candidate.model.tags,
        )
        return any(query in field.lower() for field in haystacks)

    def visible_candidates(self) -> list[FitCandidate]:
        """Return candidates passing active filters and clamp `selected_index`."""
        query = self.search_filter.strip().lower()
        visible: list[FitCandidate] = []
        for candidate in self.candidates:
            if not self.show_all and candidate.fit_tier == FitTier.TOO_BIG:
                continue
            if self.installed_only and not candidate.is_installed:
                continue
            if not self._matches_backend(candidate):
                continue
            if not self._matches_search(candidate, query):
                continue
            visible.append(candidate)

        if not visible:
            self.selected_index = 0
        else:
            self.selected_index = max(0, min(self.selected_index, len(visible) - 1))
        return visible

    def selected_candidate(self) -> FitCandidate | None:
        """Return the currently highlighted candidate, or None when list is empty."""
        visible = self.visible_candidates()
        if not visible:
            return None
        return visible[self.selected_index]

    def move_up(self, step: int = 1) -> None:
        """Move the selection cursor upward by `step`, clamped at the top."""
        visible = self.visible_candidates()
        if not visible:
            self.selected_index = 0
            return
        self.selected_index = max(0, self.selected_index - max(0, step))

    def move_down(self, step: int = 1) -> None:
        """Move the selection cursor downward by `step`, clamped at the bottom."""
        visible = self.visible_candidates()
        if not visible:
            self.selected_index = 0
            return
        self.selected_index = min(len(visible) - 1, self.selected_index + max(0, step))

    def toggle_show_all(self) -> None:
        """Toggle visibility of `TOO_BIG` candidates."""
        self.show_all = not self.show_all
        self.visible_candidates()

    def toggle_installed_only(self) -> None:
        """Toggle filtering to already-installed local models."""
        self.installed_only = not self.installed_only
        self.visible_candidates()

    def cycle_backend(self) -> None:
        """Cycle backend filter across AUTO -> OLLAMA -> GGUF -> AUTO."""
        idx = _BACKEND_CYCLE.index(self.backend_filter)
        self.backend_filter = _BACKEND_CYCLE[(idx + 1) % len(_BACKEND_CYCLE)]
        self.visible_candidates()

    def effective_backend_for(self, candidate: FitCandidate) -> Literal["ollama", "gguf"]:
        """Resolve which runtime backend will be used when activating `candidate`."""
        if candidate.installed is not None and candidate.installed.backend in ("ollama", "gguf"):
            return candidate.installed.backend
        if (
            self.backend_filter == RuntimeBackend.OLLAMA
            and "ollama" in candidate.available_backends
        ):
            return "ollama"
        if (
            self.backend_filter == RuntimeBackend.GGUF
            and "gguf" in candidate.available_backends
        ):
            return "gguf"
        return candidate.recommended_backend


def candidate_badges(candidate: FitCandidate) -> list[str]:
    """Return ordered plain-text status badges for a fit candidate."""
    badges: list[str] = []
    if candidate.is_running:
        badges.append("Running")
    if candidate.installed is not None:
        if candidate.installed.backend == "ollama":
            badges.append("Installed:Ollama")
        elif candidate.installed.backend == "gguf":
            badges.append("Installed:GGUF")
        else:
            badges.append("Installed:Endpoint")

    source_label = _SOURCE_LABELS.get(candidate.model.source)
    if source_label:
        badges.append(source_label)

    if not candidate.model.has_vision:
        badges.append("No Vision")
    if candidate.is_similar_suggestion:
        badges.append("Similar")
    if candidate.model.is_moe:
        badges.append("MoE")
    return badges


def format_detail_lines(candidate: FitCandidate, hw: HardwareProfile) -> list[str]:
    """Build a concise, sanitized multi-line breakdown for the selected candidate."""
    badges_text = " ".join(f"[{badge}]" for badge in candidate_badges(candidate))
    name = _sanitize_text(candidate.model.name)
    quant = _sanitize_text(candidate.selected_variant.quant)
    family = _sanitize_text(candidate.model.family)
    params = _format_params(candidate)

    header_parts = [f"{name} ({quant}, {params})", f"Family: {family}"]
    if badges_text:
        header_parts.append(badges_text)

    source_label = _SOURCE_LABELS.get(candidate.model.source, candidate.model.source.value)
    source_parts = [f"Source: {source_label}"]
    ollama_tag = (
        candidate.selected_variant.ollama_tag
        or candidate.model.ollama_tag
        or (candidate.installed.ollama_tag if candidate.installed else None)
    )
    hf_repo = candidate.model.hf_repo or (
        candidate.installed.hf_repo if candidate.installed else None
    )
    if ollama_tag:
        source_parts.append(f"Ollama: {_sanitize_text(ollama_tag)}")
    if hf_repo:
        source_parts.append(f"Repo: {_sanitize_text(hf_repo)}")
    if candidate.model.tags:
        clean_tags = ", ".join(_sanitize_text(tag) for tag in candidate.model.tags if tag.strip())
        if clean_tags:
            source_parts.append(f"Tags: {clean_tags}")

    mem = candidate.memory
    mem_line = (
        f"Memory: Weights {mem.weights_gb:.2f} GB + mmproj {mem.mmproj_gb:.2f} GB "
        f"+ KV {mem.kv_cache_gb:.2f} GB @ {mem.context_tokens} ctx "
        f"+ Overhead {mem.overhead_gb:.2f} GB = {mem.total_gb:.2f} GB "
        f"(VRAM {mem.vram_used_gb:.2f} GB / RAM {mem.ram_used_gb:.2f} GB)"
    )

    placement_extras: list[str] = []
    if candidate.gpu_layers >= 0:
        placement_extras.append(f"gpu_layers={candidate.gpu_layers}")
    if candidate.use_cpu_moe:
        placement_extras.append("cpu-moe")
    placement_suffix = f" ({', '.join(placement_extras)})" if placement_extras else ""

    if candidate.is_installed:
        disk_note = "On disk"
    else:
        disk_note = f"Download {candidate.download_gb:.2f} GB / {hw.disk_free_gb:.1f} GB free"

    speed_str = _format_speed(candidate.est_tok_s)
    latency_str = _sanitize_text(candidate.est_step_latency)
    speed_part = f"{speed_str} ({latency_str})" if latency_str else speed_str

    fit_parts = [
        f"Run mode: {candidate.run_mode.value}{placement_suffix}",
        f"Fit: {candidate.fit_tier.value} (score {candidate.score})",
        f"Speed: {speed_part}",
        disk_note,
    ]

    lines = [
        " | ".join(header_parts),
        " | ".join(source_parts),
        mem_line,
        " | ".join(fit_parts),
    ]

    reasons: list[str] = []
    if candidate.fit_reason.strip():
        reasons.append(_sanitize_text(candidate.fit_reason))
    if candidate.match_reason.strip():
        reasons.append(_sanitize_text(candidate.match_reason))
    if reasons:
        lines.append(f"Fit reason: {' — '.join(reasons)}")

    for warning in candidate.warnings:
        clean_warning = _sanitize_text(warning)
        if clean_warning:
            lines.append(f"Warning: {clean_warning}")

    return lines


def render_hardware_table(hw: HardwareProfile, console: Console) -> None:
    """Render detected hardware specs and local runtime statuses as Rich tables."""
    hw_table = Table(title="Hardware Profile", header_style="bold cyan")
    hw_table.add_column("Component", style="bold")
    hw_table.add_column("Details")

    hw_table.add_row(Text("Platform"), Text(_sanitize_text(hw.platform)))
    hw_table.add_row(Text("CPU Cores"), Text(str(hw.cpu_cores)))
    hw_table.add_row(
        Text("System RAM"),
        Text(f"{hw.ram_total_gb:.2f} GB total ({hw.ram_available_gb:.2f} GB available)"),
    )

    if hw.is_unified_memory:
        if hw.gpus:
            for idx, gpu in enumerate(hw.gpus):
                label = "GPU (Unified)" if len(hw.gpus) == 1 else f"GPU #{idx} (Unified)"
                gpu_name = _sanitize_text(gpu.name)
                hw_table.add_row(
                    Text(label),
                    Text(
                        f"{gpu_name} ({gpu.vendor.title()}) — Unified Memory, "
                        f"usable wired budget {hw.unified_wired_budget_gb:.2f} GB"
                    ),
                )
        else:
            hw_table.add_row(
                Text("GPU (Unified)"),
                Text(
                    f"Unified Memory — usable wired budget {hw.unified_wired_budget_gb:.2f} GB"
                ),
            )
    elif hw.gpus:
        for gpu in hw.gpus:
            label = "GPU" if len(hw.gpus) == 1 else f"GPU #{gpu.index}"
            driver = (
                f", driver {_sanitize_text(gpu.driver_version)}" if gpu.driver_version else ""
            )
            detail = (
                f"{_sanitize_text(gpu.name)} ({gpu.vendor.upper()}) — "
                f"{gpu.vram_total_gb:.2f} GB VRAM ({gpu.vram_free_gb:.2f} GB free{driver})"
            )
            hw_table.add_row(Text(label), Text(detail))
        if len(hw.gpus) > 1:
            hw_table.add_row(
                Text("Total VRAM"),
                Text(f"{hw.total_vram_gb:.2f} GB total ({hw.free_vram_gb:.2f} GB free)"),
            )
    else:
        hw_table.add_row(
            Text("GPU"),
            Text("CPU only (no discrete GPU detected)", style="yellow"),
        )

    disk_path_suffix = f" ({_sanitize_text(hw.disk_path)})" if hw.disk_path else ""
    hw_table.add_row(
        Text("Model Disk"),
        Text(f"{hw.disk_free_gb:.2f} GB free{disk_path_suffix}"),
    )
    console.print(hw_table)

    rt_table = Table(title="Local Inference Runtimes", header_style="bold cyan")
    rt_table.add_column("Runtime", style="bold")
    rt_table.add_column("Status")
    rt_table.add_column("Endpoint / Executable")
    rt_table.add_column("Details")

    if not hw.runtimes:
        rt_table.add_row(
            Text("-"),
            Text("No runtimes detected", style="dim"),
            Text("-"),
            Text("-"),
        )
    else:
        for key, rt in hw.runtimes.items():
            if rt.running:
                status_text = Text("Running", style="bold green")
            elif rt.installed:
                status_text = Text("Installed (stopped)", style="cyan")
            else:
                status_text = Text("Not installed", style="dim")

            target = _sanitize_text(rt.endpoint_url or rt.executable or "-")
            detail_parts: list[str] = []
            if rt.detail.strip():
                detail_parts.append(_sanitize_text(rt.detail))
            if rt.running_models:
                loaded = ", ".join(_sanitize_text(m) for m in rt.running_models)
                detail_parts.append(f"Loaded: {loaded}")
            rt_table.add_row(
                Text(_sanitize_text(key)),
                status_text,
                Text(target),
                Text(" | ".join(detail_parts) if detail_parts else "-"),
            )

    console.print(rt_table)


def render_candidates_table(state: PickerState, console: Console) -> list[FitCandidate]:
    """Render visible candidates as a numbered Rich table and return them."""
    visible = state.visible_candidates()

    title_line = Text()
    title_line.append(_sanitize_text(state.title), style="bold cyan")
    title_line.append(f"  |  {_format_hw_summary(state.hw)}", style="dim")
    console.print(title_line)

    filter_parts = [
        f"Backend: {state.backend_filter.value.upper()}",
        f"View: {'All' if state.show_all else 'Fitting'}",
        f"Installed only: {'ON' if state.installed_only else 'OFF'}",
    ]
    if state.search_filter.strip():
        filter_parts.append(f"Filter: {_sanitize_text(state.search_filter.strip())}")
    filter_parts.append(f"Showing {len(visible)}/{len(state.candidates)}")
    console.print(Text(" | ".join(filter_parts), style="dim"))

    if state.status_note.strip():
        console.print(Text(_sanitize_text(state.status_note), style="yellow"))

    table = Table(header_style="bold cyan")
    table.add_column("#", justify="right", style="bold cyan", no_wrap=True)
    table.add_column("Model")
    table.add_column("Quant", no_wrap=True)
    table.add_column("Size", justify="right", no_wrap=True)
    table.add_column("Fit", no_wrap=True)
    table.add_column("Speed", justify="right", no_wrap=True)
    table.add_column("Score", justify="right", no_wrap=True)
    table.add_column("Status")

    for idx, candidate in enumerate(visible, start=1):
        badges_str = " ".join(f"[{badge}]" for badge in candidate_badges(candidate))
        fit_style = _FIT_RICH_STYLES.get(candidate.fit_tier, "")
        table.add_row(
            Text(str(idx)),
            Text(_sanitize_text(candidate.model.name)),
            Text(_sanitize_text(candidate.selected_variant.quant)),
            Text(f"{candidate.memory.total_gb:.1f} GB"),
            Text(candidate.fit_tier.value, style=fit_style),
            Text(_format_speed(candidate.est_tok_s)),
            Text(str(candidate.score)),
            Text(badges_str),
        )

    console.print(table)

    if not visible:
        if state.candidates:
            console.print(
                Text(
                    "No models match the active filters. "
                    "Try 'a' to show all tiers or 'i' to toggle installed-only.",
                    style="yellow",
                )
            )
        else:
            console.print(Text("No candidate models available.", style="yellow"))

    return visible


def _terminal_size() -> tuple[int, int]:
    """Return `(rows, cols)` of the active prompt_toolkit terminal with safe defaults."""
    try:
        size = get_app().output.get_size()
        return max(8, size.rows), max(40, size.columns)
    except Exception:
        return 24, 100


def _compute_table_columns(width: int) -> tuple[int, int]:
    """Compute adaptive widths for the Model and Status columns."""
    # Fixed columns: pointer(2) + #(3) + quant(9) + size(8) + fit(8) + speed(9) + score(6) + gaps(8)
    fixed = 53
    remaining = max(18, width - fixed)
    model_width = max(12, min(32, int(remaining * 0.52)))
    status_width = max(6, remaining - model_width)
    return model_width, status_width


def _build_picker_app(
    state: PickerState,
    *,
    app_input: Input | None = None,
    app_output: Output | None = None,
) -> Application[tuple[FitCandidate, Literal["ollama", "gguf"]] | None]:
    """Construct the full-screen `prompt_toolkit` application for interactive selection."""
    scroll_state = {"offset": 0, "viewport_rows": 10}
    is_editing = Condition(lambda: state.filter_editing)
    is_navigating = ~is_editing

    def _header_height() -> int:
        return 3 if state.status_note.strip() else 2

    def _detail_height(rows: int) -> int:
        available = rows - _header_height() - 5
        if available <= 1:
            return 1
        if rows < 16:
            return min(3, available)
        if rows < 22:
            return min(5, available)
        return min(6, available)

    def _get_header_text() -> StyleAndTextTuples:
        _, width = _terminal_size()
        title_str = _sanitize_text(state.title)
        hw_str = _format_hw_summary(state.hw)

        line1_prefix = f" {title_str}  "
        hw_avail = max(0, width - len(line1_prefix) - 1)
        line1_hw = _truncate(hw_str, hw_avail)

        visible = state.visible_candidates()
        backend_label = state.backend_filter.value.upper()
        view_label = "All" if state.show_all else "Fitting"
        installed_label = "ON" if state.installed_only else "OFF"

        fragments: StyleAndTextTuples = [
            ("class:header.title", line1_prefix),
            ("class:header.hw", line1_hw.ljust(max(0, width - len(line1_prefix)))),
            ("", "\n"),
            ("class:header.meta", " Backend: "),
            ("class:header.accent", backend_label),
            ("class:header.meta", " | View: "),
            ("class:header.accent", view_label),
            ("class:header.meta", " | Installed: "),
            ("class:header.accent", installed_label),
            ("class:header.meta", f" | Models: {len(visible)}/{len(state.candidates)} | Filter: "),
        ]

        clean_filter = _sanitize_text(state.search_filter)
        if state.filter_editing:
            fragments.append(("class:header.filter.active", f" {clean_filter}_ "))
        elif clean_filter:
            fragments.append(("class:header.accent", clean_filter))
        else:
            fragments.append(("class:header.hw", "(none)"))

        if state.status_note.strip():
            fragments.append(("", "\n"))
            note = _truncate(f" Note: {_sanitize_text(state.status_note)}", width)
            fragments.append(("class:header.note", note.ljust(width)))

        return fragments

    show_status_bar = Condition(
        lambda: state.status_config is not None and _terminal_size()[0] >= 12
    )

    def _get_table_text() -> StyleAndTextTuples:
        rows, width = _terminal_size()
        detail_h = _detail_height(rows)
        status_h = 2 if show_status_bar() else 0
        # Header + 2 separators + table header + detail + footer + optional status bar
        reserved = _header_height() + 2 + 1 + detail_h + 1 + status_h
        viewport_rows = max(1, rows - reserved)
        scroll_state["viewport_rows"] = viewport_rows

        model_w, status_w = _compute_table_columns(width)
        header_line = (
            f"  {'#':>3} "
            f"{'Model':<{model_w}} "
            f"{'Quant':<8} "
            f"{'Size':>7} "
            f"{'Fit':<7} "
            f"{'Speed':>8} "
            f"{'Score':>5} "
            f"{'Status':<{status_w}}"
        )
        fragments: StyleAndTextTuples = [
            ("class:table.header", _truncate(header_line, width).ljust(width)),
            ("", "\n"),
        ]

        visible = state.visible_candidates()
        if not visible:
            msg = (
                "  No models match the active filters. "
                "Press 'a' (All), 'i' (Installed), 'b' (Backend), or '/' (Filter)."
                if state.candidates
                else "  No candidate models available."
            )
            fragments.append(("class:table.empty", _truncate(msg, width)))
            return fragments

        offset = scroll_state["offset"]
        if state.selected_index < offset:
            offset = state.selected_index
        elif state.selected_index >= offset + viewport_rows:
            offset = state.selected_index - viewport_rows + 1
        max_offset = max(0, len(visible) - viewport_rows)
        offset = max(0, min(offset, max_offset))
        scroll_state["offset"] = offset

        end = min(len(visible), offset + viewport_rows)
        for idx in range(offset, end):
            cand = visible[idx]
            is_sel = idx == state.selected_index
            pointer = ">" if is_sel else " "
            name_col = _truncate(_sanitize_text(cand.model.name), model_w)
            quant_col = _truncate(_sanitize_text(cand.selected_variant.quant), 8)
            size_col = f"{cand.memory.total_gb:.1f} GB"
            fit_col = cand.fit_tier.value
            speed_col = _format_speed(cand.est_tok_s)
            score_col = str(cand.score)
            badges_col = _truncate(
                " ".join(f"[{badge}]" for badge in candidate_badges(cand)),
                status_w,
            )

            prefix = f"{pointer} {idx + 1:>3} {name_col:<{model_w}} {quant_col:<8} {size_col:>7} "
            fit_seg = f"{fit_col:<7}"
            suffix = f" {speed_col:>8} {score_col:>5} {badges_col:<{status_w}}"

            if is_sel:
                full_line = _truncate(prefix + fit_seg + suffix, width).ljust(width)
                fragments.append(("class:row.selected", full_line))
            else:
                fit_cls = _FIT_PTK_CLASSES.get(cand.fit_tier, "class:row.normal")
                row_cls = (
                    "class:row.dim" if cand.fit_tier == FitTier.TOO_BIG else "class:row.normal"
                )
                # Respect terminal width across the three segments cleanly.
                used = 0
                for seg_cls, seg_text in (
                    (row_cls, prefix),
                    (fit_cls, fit_seg),
                    (row_cls, suffix),
                ):
                    avail = width - used
                    if avail <= 0:
                        break
                    clipped = seg_text[:avail]
                    fragments.append((seg_cls, clipped))
                    used += len(clipped)
                if used < width:
                    fragments.append((row_cls, " " * (width - used)))

            if idx < end - 1:
                fragments.append(("", "\n"))

        return fragments

    def _get_detail_text() -> StyleAndTextTuples:
        rows, width = _terminal_size()
        max_lines = _detail_height(rows)
        selected = state.selected_candidate()
        if selected is None:
            return [("class:detail.muted", _truncate(" No model selected.", width).ljust(width))]

        raw_lines = format_detail_lines(selected, state.hw)
        clipped_lines = raw_lines[:max_lines]
        fragments: StyleAndTextTuples = []
        for idx, line in enumerate(clipped_lines):
            if idx == 0:
                style = "class:detail.title"
            elif line.startswith("Warning:"):
                style = "class:detail.warning"
            else:
                style = "class:detail"
            padded = _truncate(f" {line}", width).ljust(width)
            fragments.append((style, padded))
            if idx < len(clipped_lines) - 1:
                fragments.append(("", "\n"))
        return fragments

    def _get_footer_text() -> StyleAndTextTuples:
        _, width = _terminal_size()
        if state.filter_editing:
            pairs = [
                ("Type", "Filter"),
                ("Backspace", "Delete"),
                ("Ctrl+U", "Clear"),
                ("Enter/Esc", "Done"),
            ]
        else:
            pairs = [
                ("Up/Down or j/k", "Move"),
                ("Enter", "Select"),
                ("i", "Installed"),
                ("a", "All/Fit"),
                ("b", "Backend"),
                ("/", "Filter"),
                ("q/Esc", "Cancel"),
            ]

        fragments: StyleAndTextTuples = [("class:footer", " ")]
        used = 1
        for idx, (key_label, desc) in enumerate(pairs):
            sep = " | " if idx > 0 else ""
            piece_len = len(sep) + len(key_label) + 2 + len(desc)
            if used + piece_len > width:
                break
            if sep:
                fragments.append(("class:footer", sep))
            fragments.append(("class:footer.key", key_label))
            fragments.append(("class:footer", f": {desc}"))
            used += piece_len
        if used < width:
            fragments.append(("class:footer", " " * (width - used)))
        return fragments

    kb = KeyBindings()

    @kb.add("up", filter=is_navigating)
    @kb.add("k", filter=is_navigating)
    def _on_up(event: KeyPressEvent) -> None:
        state.move_up(1)

    @kb.add("down", filter=is_navigating)
    @kb.add("j", filter=is_navigating)
    def _on_down(event: KeyPressEvent) -> None:
        state.move_down(1)

    @kb.add("pageup", filter=is_navigating)
    def _on_pageup(event: KeyPressEvent) -> None:
        state.move_up(max(1, scroll_state["viewport_rows"] - 1))

    @kb.add("pagedown", filter=is_navigating)
    def _on_pagedown(event: KeyPressEvent) -> None:
        state.move_down(max(1, scroll_state["viewport_rows"] - 1))

    @kb.add("home", filter=is_navigating)
    def _on_home(event: KeyPressEvent) -> None:
        state.selected_index = 0
        state.visible_candidates()

    @kb.add("end", filter=is_navigating)
    def _on_end(event: KeyPressEvent) -> None:
        state.move_down(len(state.candidates))

    @kb.add("enter", filter=is_navigating)
    def _on_select(event: KeyPressEvent) -> None:
        selected = state.selected_candidate()
        if selected is None:
            return
        event.app.exit(result=(selected, state.effective_backend_for(selected)))

    @kb.add("escape", filter=is_navigating)
    @kb.add("q", filter=is_navigating)
    def _on_cancel(event: KeyPressEvent) -> None:
        event.app.exit(result=None)

    @kb.add("c-c")
    def _on_ctrl_c(event: KeyPressEvent) -> None:
        event.app.exit(result=None)

    @kb.add("a", filter=is_navigating)
    def _on_toggle_all(event: KeyPressEvent) -> None:
        state.toggle_show_all()

    @kb.add("i", filter=is_navigating)
    def _on_toggle_installed(event: KeyPressEvent) -> None:
        state.toggle_installed_only()

    @kb.add("b", filter=is_navigating)
    def _on_cycle_backend(event: KeyPressEvent) -> None:
        state.cycle_backend()

    @kb.add("/", filter=is_navigating)
    def _on_start_filter(event: KeyPressEvent) -> None:
        state.filter_editing = True

    @kb.add("enter", filter=is_editing)
    @kb.add("escape", filter=is_editing)
    def _on_stop_filter(event: KeyPressEvent) -> None:
        state.filter_editing = False

    @kb.add("backspace", filter=is_editing)
    def _on_filter_backspace(event: KeyPressEvent) -> None:
        state.search_filter = state.search_filter[:-1]
        state.visible_candidates()

    @kb.add("c-u", filter=is_editing)
    def _on_filter_clear(event: KeyPressEvent) -> None:
        state.search_filter = ""
        state.visible_candidates()

    @kb.add("<any>", filter=is_editing)
    def _on_filter_char(event: KeyPressEvent) -> None:
        data = event.data
        if len(data) == 1 and data.isprintable() and event.key_sequence[0].key == data:
            state.search_filter += data
            state.visible_candidates()

    status_bar_container = ConditionalContainer(
        create_ptk_status_bar_container(
            lambda: state.status_config or KantanConfig(),
            lambda: state.status_mode,
            get_dry_run=lambda: state.status_dry_run,
            left_text=DEFAULT_LEFT_HINT,
            include_top_rule=True,
        ),
        filter=show_status_bar,
    )

    layout = Layout(
        HSplit(
            [
                Window(
                    content=FormattedTextControl(_get_header_text),
                    height=lambda: Dimension.exact(_header_height()),
                    style="class:header",
                ),
                create_ptk_rule_window("class:separator"),
                Window(
                    content=FormattedTextControl(_get_table_text),
                    height=Dimension(min=1, preferred=2, weight=1),
                    style="class:table.body",
                ),
                create_ptk_rule_window("class:separator"),
                Window(
                    content=FormattedTextControl(_get_detail_text),
                    height=lambda: Dimension.exact(_detail_height(_terminal_size()[0])),
                    style="class:detail",
                ),
                Window(
                    content=FormattedTextControl(_get_footer_text),
                    height=Dimension.exact(1),
                    style="class:footer",
                ),
                status_bar_container,
            ]
        )
    )

    return Application(
        layout=layout,
        key_bindings=kb,
        style=_PICKER_STYLE,
        full_screen=True,
        mouse_support=False,
        terminal_size_polling_interval=0.1,
        input=app_input,
        output=app_output,
    )


def _run_non_tty_picker(
    state: PickerState,
    console: Console,
    input_fn: Callable[[str], str] | None,
) -> tuple[FitCandidate, Literal["ollama", "gguf"]] | None:
    """Fallback numbered prompt loop for non-TTY pipes and unit tests."""
    prompt_text = "Enter model # to select (or 'a' all, 'i' installed, 'q' cancel): "
    visible: list[FitCandidate] = []
    need_render = True

    while True:
        if need_render:
            visible = render_candidates_table(state, console)
            if state.status_config is not None:
                render_rich_status_bar(
                    console,
                    state.status_config,
                    state.status_mode,
                    dry_run=state.status_dry_run,
                    left_text=DEFAULT_LEFT_HINT,
                    include_top_rule=True,
                )
            need_render = False

        try:
            raw = input_fn(prompt_text) if input_fn is not None else console.input(prompt_text)
        except (EOFError, KeyboardInterrupt):
            return None

        choice = raw.strip()
        lower = choice.lower()

        if not choice or lower in {"q", "quit", "exit"}:
            return None
        if lower == "a":
            state.toggle_show_all()
            need_render = True
            continue
        if lower == "i":
            state.toggle_installed_only()
            need_render = True
            continue
        if lower == "b":
            state.cycle_backend()
            need_render = True
            continue
        if choice.startswith("/"):
            state.search_filter = choice[1:].strip()
            state.visible_candidates()
            need_render = True
            continue

        try:
            selected_num = int(choice)
        except ValueError:
            console.print(
                Text(
                    f"Invalid input '{_sanitize_text(choice)}'. "
                    "Enter a model number, 'a', 'i', or 'q'.",
                    style="yellow",
                )
            )
            continue

        if 1 <= selected_num <= len(visible):
            chosen = visible[selected_num - 1]
            return chosen, state.effective_backend_for(chosen)

        if visible:
            console.print(
                Text(
                    f"Selection out of range. Enter 1-{len(visible)}, 'a', 'i', or 'q'.",
                    style="yellow",
                )
            )
        else:
            console.print(
                Text(
                    "No models visible. Press 'a' for all, 'i' for installed, or 'q' to cancel.",
                    style="yellow",
                )
            )


def pick_model_interactive(
    candidates: Sequence[FitCandidate],
    hw: HardwareProfile,
    title: str = "Kantan /bestfit",
    initial_backend: RuntimeBackend = RuntimeBackend.AUTO,
    show_all_default: bool = False,
    installed_only_default: bool = False,
    status_note: str = "",
    console: Console | None = None,
    input_fn: Callable[[str], str] | None = None,
    status_config: KantanConfig | None = None,
    status_mode: ExecutionMode = ExecutionMode.AUTO,
    status_dry_run: bool = False,
) -> tuple[FitCandidate, Literal["ollama", "gguf"]] | None:
    """Launch the interactive model picker (full-screen TTY or numbered non-TTY fallback)."""
    active_console = console or Console()
    state = PickerState(
        candidates=candidates,
        hw=hw,
        title=title,
        show_all=show_all_default,
        installed_only=installed_only_default,
        backend_filter=initial_backend,
        status_note=status_note,
        status_config=status_config,
        status_mode=status_mode,
        status_dry_run=status_dry_run,
    )

    use_tty = input_fn is None and sys.stdin.isatty() and sys.stdout.isatty()
    if use_tty:
        try:
            app = _build_picker_app(state)
            return app.run()
        except KeyboardInterrupt:
            return None
        except Exception:
            return _run_non_tty_picker(state, active_console, input_fn=None)

    return _run_non_tty_picker(state, active_console, input_fn=input_fn)
