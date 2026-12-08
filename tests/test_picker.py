"""Unit tests for the interactive `/bestfit` picker UI and hardware summary renderer."""

from __future__ import annotations

import pytest
from prompt_toolkit.application.current import set_app
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import DummyInput
from prompt_toolkit.key_binding.key_processor import KeyPress
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout.mouse_handlers import MouseHandlers
from prompt_toolkit.layout.screen import Screen, WritePosition
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from kantan.inference.models import (
    GIB,
    CatalogModel,
    FitCandidate,
    FitTier,
    GPUInfo,
    HardwareProfile,
    InstalledModel,
    LocalSourceKind,
    MemoryBreakdown,
    ModelSource,
    QuantVariant,
    RunMode,
    RuntimeBackend,
    RuntimeInfo,
)
from kantan.inference.picker import (
    PickerState,
    _build_picker_app,
    candidate_badges,
    format_detail_lines,
    pick_model_interactive,
    render_candidates_table,
    render_hardware_table,
)


def _make_hw_discrete() -> HardwareProfile:
    return HardwareProfile(
        platform="Windows-11-x86_64",
        cpu_cores=16,
        ram_total_mb=32768,
        ram_available_mb=24576,
        gpus=[
            GPUInfo(
                index=0,
                name="NVIDIA GeForce RTX 4070",
                vendor="nvidia",
                vram_total_mb=12288,
                vram_free_mb=10240,
                driver_version="560.94",
            )
        ],
        is_unified_memory=False,
        disk_free_bytes=120 * GIB,
        disk_path="C:\\Users\\demo\\.kantan\\models",
        runtimes={
            "ollama": RuntimeInfo(
                name="ollama",
                installed=True,
                running=True,
                executable="ollama",
                endpoint_url="http://127.0.0.1:11434/v1",
                running_models=["qwen2.5vl:7b"],
                detail="v0.5.7",
            ),
            "llama_server": RuntimeInfo(
                name="llama_server",
                installed=True,
                running=False,
                executable="C:\\tools\\llama-server.exe",
                detail="CUDA build",
            ),
            "lm_studio": RuntimeInfo(
                name="lm_studio",
                installed=False,
                running=False,
            ),
        },
    )


def _make_hw_apple_silicon() -> HardwareProfile:
    return HardwareProfile(
        platform="macOS-15.2-arm64",
        cpu_cores=12,
        ram_total_mb=36864,
        ram_available_mb=24576,
        gpus=[
            GPUInfo(
                index=0,
                name="Apple M3 Pro",
                vendor="apple",
                vram_total_mb=36864,
                vram_free_mb=24576,
                is_unified=True,
            )
        ],
        is_unified_memory=True,
        disk_free_bytes=250 * GIB,
        disk_path="/Users/demo/.kantan/models",
        runtimes={
            "ollama": RuntimeInfo(
                name="ollama",
                installed=True,
                running=False,
                executable="/usr/local/bin/ollama",
            )
        },
    )


def _make_hw_cpu_only() -> HardwareProfile:
    return HardwareProfile(
        platform="Linux-6.8-x86_64",
        cpu_cores=8,
        ram_total_mb=16384,
        ram_available_mb=10240,
        gpus=[],
        is_unified_memory=False,
        disk_free_bytes=45 * GIB,
        disk_path="/home/demo/.kantan/models",
        runtimes={},
    )


def _make_candidate(
    *,
    model_id: str = "qwen2.5-vl-7b",
    name: str = "Qwen2.5-VL-7B",
    family: str = "qwen2.5-vl",
    quant: str = "Q4_K_M",
    params_b: float = 7.0,
    active_params_b: float | None = None,
    is_moe: bool = False,
    has_vision: bool = True,
    source: ModelSource = ModelSource.CURATED,
    tags: list[str] | None = None,
    ollama_tag: str | None = "qwen2.5vl:7b",
    hf_repo: str | None = "Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
    fit_tier: FitTier = FitTier.PERFECT,
    run_mode: RunMode = RunMode.GPU_FULL,
    score: int = 92,
    weights_gb: float = 4.4,
    mmproj_gb: float = 0.7,
    kv_cache_gb: float = 1.2,
    overhead_gb: float = 0.5,
    context_tokens: int = 16384,
    download_gb: float = 5.1,
    est_tok_s: float = 45.0,
    est_step_latency: str = "1.6s/step",
    recommended_backend: str = "ollama",
    available_backends: list[str] | None = None,
    installed: InstalledModel | None = None,
    is_similar_suggestion: bool = False,
    fit_reason: str = "Fits fully in 12 GB VRAM with headroom.",
    match_reason: str = "",
    warnings: list[str] | None = None,
) -> FitCandidate:
    total_gb = round(weights_gb + mmproj_gb + kv_cache_gb + overhead_gb, 2)
    vram_used = total_gb if run_mode == RunMode.GPU_FULL else round(total_gb * 0.5, 2)
    ram_used = 0.0 if run_mode == RunMode.GPU_FULL else round(total_gb - vram_used, 2)
    model = CatalogModel(
        id=model_id,
        name=name,
        family=family,
        params_b=params_b,
        active_params_b=active_params_b,
        is_moe=is_moe,
        has_vision=has_vision,
        ollama_tag=ollama_tag,
        hf_repo=hf_repo,
        tags=tags if tags is not None else ["cua", "vision"],
        source=source,
    )
    variant = QuantVariant(
        quant=quant,
        weights_gb=weights_gb,
        ollama_tag=ollama_tag,
    )
    memory = MemoryBreakdown(
        weights_gb=weights_gb,
        mmproj_gb=mmproj_gb,
        kv_cache_gb=kv_cache_gb,
        overhead_gb=overhead_gb,
        total_gb=total_gb,
        vram_used_gb=vram_used,
        ram_used_gb=ram_used,
        context_tokens=context_tokens,
    )
    backends = (
        available_backends if available_backends is not None else ["ollama", "gguf"]
    )
    return FitCandidate(
        model=model,
        selected_variant=variant,
        fit_tier=fit_tier,
        run_mode=run_mode,
        score=score,
        memory=memory,
        download_gb=download_gb,
        est_tok_s=est_tok_s,
        est_step_latency=est_step_latency,
        recommended_backend=recommended_backend,  # type: ignore[arg-type]
        available_backends=backends,  # type: ignore[arg-type]
        installed=installed,
        is_similar_suggestion=is_similar_suggestion,
        fit_reason=fit_reason,
        match_reason=match_reason,
        warnings=warnings if warnings is not None else [],
    )


def _sample_candidates() -> list[FitCandidate]:
    installed_ollama = InstalledModel(
        id="inst-qwen",
        display_name="qwen2.5vl:7b",
        backend="ollama",
        source=LocalSourceKind.OLLAMA,
        ollama_tag="qwen2.5vl:7b",
        has_vision=True,
        is_running=True,
        in_vram=True,
    )
    installed_gguf = InstalledModel(
        id="inst-gemma",
        display_name="gemma-3-12b-Q4_K_M.gguf",
        backend="gguf",
        source=LocalSourceKind.KANTAN,
        gguf_path="C:\\models\\gemma-3-12b-Q4_K_M.gguf",
        has_vision=True,
        is_running=False,
    )
    return [
        _make_candidate(
            model_id="qwen2.5-vl-7b",
            name="Qwen2.5-VL-7B",
            family="qwen2.5-vl",
            quant="Q4_K_M",
            fit_tier=FitTier.PERFECT,
            score=95,
            tags=["cua", "desktop", "vision"],
            recommended_backend="ollama",
            available_backends=["ollama", "gguf"],
            installed=installed_ollama,
        ),
        _make_candidate(
            model_id="gemma-3-12b",
            name="Gemma-3-12B-IT",
            family="gemma3",
            quant="Q4_K_M",
            fit_tier=FitTier.GOOD,
            score=84,
            tags=["vision", "general"],
            recommended_backend="gguf",
            available_backends=["gguf"],
            installed=installed_gguf,
        ),
        _make_candidate(
            model_id="ui-tars-7b",
            name="UI-TARS-7B-DPO",
            family="qwen2-vl",
            quant="Q6_K",
            fit_tier=FitTier.TIGHT,
            score=76,
            tags=["gui", "agent"],
            recommended_backend="ollama",
            available_backends=["ollama"],
            installed=None,
        ),
        _make_candidate(
            model_id="qwen2.5-vl-72b",
            name="Qwen2.5-VL-72B",
            family="qwen2.5-vl",
            quant="Q4_K_M",
            params_b=72.0,
            weights_gb=42.0,
            fit_tier=FitTier.TOO_BIG,
            run_mode=RunMode.UNSUPPORTED,
            score=20,
            tags=["flagship"],
            recommended_backend="gguf",
            available_backends=["ollama", "gguf"],
            installed=None,
        ),
    ]


def test_picker_state_navigation_and_bounds_clamping() -> None:
    hw = _make_hw_discrete()
    cands = _sample_candidates()
    state = PickerState(candidates=cands, hw=hw)

    # Default hides TOO_BIG (3 visible out of 4)
    visible = state.visible_candidates()
    assert [c.model.id for c in visible] == ["qwen2.5-vl-7b", "gemma-3-12b", "ui-tars-7b"]
    assert state.selected_index == 0
    assert state.selected_candidate() == visible[0]

    # Moving up at top clamps to 0
    state.move_up()
    assert state.selected_index == 0

    # Moving down steps cleanly and clamps at bottom
    state.move_down()
    assert state.selected_index == 1
    state.move_down(10)
    assert state.selected_index == 2
    assert state.selected_candidate() == visible[2]

    # Step up by 2 returns to 0
    state.move_up(2)
    assert state.selected_index == 0

    # Empty state never crashes
    empty_state = PickerState(candidates=[], hw=hw, selected_index=5)
    assert empty_state.visible_candidates() == []
    assert empty_state.selected_candidate() is None
    empty_state.move_down(3)
    empty_state.move_up(3)
    assert empty_state.selected_index == 0


def test_picker_state_filters_toggles_and_backend_cycle() -> None:
    hw = _make_hw_discrete()
    cands = _sample_candidates()
    state = PickerState(candidates=cands, hw=hw)

    # Toggle show_all reveals TOO_BIG
    state.toggle_show_all()
    assert state.show_all is True
    assert len(state.visible_candidates()) == 4
    state.move_down(3)
    assert state.selected_index == 3

    # Toggling show_all back off clamps selected_index safely from 3 -> 2
    state.toggle_show_all()
    assert state.show_all is False
    assert len(state.visible_candidates()) == 3
    assert state.selected_index == 2

    # Toggle installed_only keeps only installed models and clamps selected_index
    state.toggle_installed_only()
    assert state.installed_only is True
    assert [c.model.id for c in state.visible_candidates()] == ["qwen2.5-vl-7b", "gemma-3-12b"]
    assert state.selected_index == 1
    state.toggle_installed_only()

    # Cycle backend: AUTO -> OLLAMA -> GGUF -> AUTO
    assert state.backend_filter == RuntimeBackend.AUTO
    state.cycle_backend()
    assert state.backend_filter == RuntimeBackend.OLLAMA
    assert [c.model.id for c in state.visible_candidates()] == ["qwen2.5-vl-7b", "ui-tars-7b"]

    state.cycle_backend()
    assert state.backend_filter == RuntimeBackend.GGUF
    assert [c.model.id for c in state.visible_candidates()] == ["qwen2.5-vl-7b", "gemma-3-12b"]

    state.cycle_backend()
    assert state.backend_filter == RuntimeBackend.AUTO
    assert len(state.visible_candidates()) == 3

    # Search filter matches name, id, family, tags, and quant (case-insensitive)
    state.search_filter = "GEMMA3"
    assert [c.model.id for c in state.visible_candidates()] == ["gemma-3-12b"]

    state.search_filter = "agent"
    assert [c.model.id for c in state.visible_candidates()] == ["ui-tars-7b"]

    state.search_filter = "q6_k"
    assert [c.model.id for c in state.visible_candidates()] == ["ui-tars-7b"]

    state.search_filter = "no-such-model"
    assert state.visible_candidates() == []
    assert state.selected_candidate() is None
    assert state.selected_index == 0


def test_picker_state_effective_backend_for() -> None:
    hw = _make_hw_discrete()
    installed_ollama = InstalledModel(
        id="i1",
        display_name="m1",
        backend="ollama",
        source=LocalSourceKind.OLLAMA,
    )
    installed_gguf = InstalledModel(
        id="i2",
        display_name="m2",
        backend="gguf",
        source=LocalSourceKind.KANTAN,
    )
    installed_endpoint = InstalledModel(
        id="i3",
        display_name="m3",
        backend="endpoint",
        source=LocalSourceKind.RUNNING_ENDPOINT,
    )

    c_ollama_inst = _make_candidate(
        installed=installed_ollama,
        recommended_backend="gguf",
        available_backends=["ollama", "gguf"],
    )
    c_gguf_inst = _make_candidate(
        installed=installed_gguf,
        recommended_backend="ollama",
        available_backends=["ollama", "gguf"],
    )
    c_endpoint_inst = _make_candidate(
        installed=installed_endpoint,
        recommended_backend="ollama",
        available_backends=["ollama", "gguf"],
    )
    c_remote_both = _make_candidate(
        installed=None,
        recommended_backend="ollama",
        available_backends=["ollama", "gguf"],
    )
    c_remote_gguf_only = _make_candidate(
        installed=None,
        recommended_backend="gguf",
        available_backends=["gguf"],
    )

    state = PickerState(candidates=[c_remote_both], hw=hw, backend_filter=RuntimeBackend.GGUF)
    assert state.effective_backend_for(c_ollama_inst) == "ollama"
    assert state.effective_backend_for(c_gguf_inst) == "gguf"
    assert state.effective_backend_for(c_endpoint_inst) == "gguf"
    assert state.effective_backend_for(c_remote_both) == "gguf"

    state.backend_filter = RuntimeBackend.OLLAMA
    assert state.effective_backend_for(c_remote_gguf_only) == "gguf"
    assert state.effective_backend_for(c_remote_both) == "ollama"

    state.backend_filter = RuntimeBackend.AUTO
    assert state.effective_backend_for(c_remote_both) == "ollama"
    assert state.effective_backend_for(c_remote_gguf_only) == "gguf"


def test_candidate_badges_and_format_detail_lines() -> None:
    hw = _make_hw_discrete()

    running_ollama = _make_candidate(
        name="Qwen3-VL-30B-A3B",
        family="qwen3-vl",
        params_b=30.0,
        active_params_b=3.0,
        is_moe=True,
        has_vision=True,
        source=ModelSource.CURATED,
        tags=["cua", "moe"],
        ollama_tag="qwen3-vl:30b",
        hf_repo="Qwen/Qwen3-VL-30B-A3B-GGUF",
        installed=InstalledModel(
            id="run-1",
            display_name="qwen3-vl:30b",
            backend="ollama",
            source=LocalSourceKind.OLLAMA,
            ollama_tag="qwen3-vl:30b",
            is_running=True,
        ),
        warnings=["Requires llama.cpp >= b4500 for MoE offload."],
    )
    assert candidate_badges(running_ollama) == [
        "Running",
        "Installed:Ollama",
        "Curated",
        "MoE",
    ]
    lines = format_detail_lines(running_ollama, hw)
    joined = "\n".join(lines)
    assert "[Running]" in joined
    assert "[Installed:Ollama]" in joined
    assert "[Curated]" in joined
    assert "[MoE]" in joined
    assert "Qwen3-VL-30B-A3B" in joined
    assert "30B (3B active)" in joined
    assert "Family: qwen3-vl" in joined
    assert "Ollama: qwen3-vl:30b" in joined
    assert "Repo: Qwen/Qwen3-VL-30B-A3B-GGUF" in joined
    assert "Tags: cua, moe" in joined
    assert (
        "Weights 4.40 GB + mmproj 0.70 GB + KV 1.20 GB @ 16384 ctx "
        "+ Overhead 0.50 GB = 6.80 GB"
    ) in joined
    assert "Run mode: GPU_FULL" in joined
    assert "Fits fully in 12 GB VRAM" in joined
    assert "Warning: Requires llama.cpp >= b4500 for MoE offload." in joined

    community_no_vision = _make_candidate(
        name="Community-Text-8B [red]evil[/red]\x1b[31m",
        family="llama3",
        has_vision=False,
        source=ModelSource.HF_COMMUNITY,
        is_similar_suggestion=True,
        installed=InstalledModel(
            id="gguf-1",
            display_name="community-8b.gguf",
            backend="gguf",
            source=LocalSourceKind.HF_CACHE,
            gguf_path="/tmp/community-8b.gguf",
            is_running=False,
        ),
        warnings=["Text-only model: cannot process desktop screenshots."],
    )
    assert candidate_badges(community_no_vision) == [
        "Installed:GGUF",
        "HF Community",
        "No Vision",
        "Similar",
    ]
    lines2 = format_detail_lines(community_no_vision, hw)
    joined2 = "\n".join(lines2)
    assert "[HF Community]" in joined2
    assert "[No Vision]" in joined2
    assert "[Similar]" in joined2
    assert "[Installed:GGUF]" in joined2
    assert "\x1b" not in joined2
    assert "Text-only model" in joined2


def test_render_hardware_table_profiles() -> None:
    # 1. Discrete GPU profile
    console_gpu = Console(record=True, width=120)
    render_hardware_table(_make_hw_discrete(), console_gpu)
    out_gpu = console_gpu.export_text()
    assert "Hardware Profile" in out_gpu
    assert "NVIDIA GeForce RTX 4070" in out_gpu
    assert "12.00 GB VRAM" in out_gpu
    assert "560.94" in out_gpu
    assert "Local Inference Runtimes" in out_gpu
    assert "Running" in out_gpu
    assert "qwen2.5vl:7b" in out_gpu
    assert "Installed (stopped)" in out_gpu
    assert "Not installed" in out_gpu

    # 2. Apple Silicon unified memory profile
    console_apple = Console(record=True, width=120)
    render_hardware_table(_make_hw_apple_silicon(), console_apple)
    out_apple = console_apple.export_text()
    assert "Apple M3 Pro" in out_apple
    assert "Unified Memory" in out_apple
    assert "23.76 GB" in out_apple

    # 3. CPU-only profile with no runtimes
    console_cpu = Console(record=True, width=120)
    render_hardware_table(_make_hw_cpu_only(), console_cpu)
    out_cpu = console_cpu.export_text()
    assert "CPU only (no discrete GPU detected)" in out_cpu
    assert "16.00 GB total" in out_cpu
    assert "No runtimes detected" in out_cpu

    # 4. Multi-GPU profile shows per-GPU lines plus aggregated Total VRAM
    hw_multi = _make_hw_discrete().model_copy(
        update={
            "gpus": [
                GPUInfo(
                    index=0,
                    name="RTX 3090 [bold]A[/bold]",
                    vendor="nvidia",
                    vram_total_mb=24576,
                    vram_free_mb=22528,
                ),
                GPUInfo(
                    index=1,
                    name="RTX 3090 B",
                    vendor="nvidia",
                    vram_total_mb=24576,
                    vram_free_mb=20480,
                ),
            ]
        }
    )
    console_multi = Console(record=True, width=120)
    render_hardware_table(hw_multi, console_multi)
    out_multi = console_multi.export_text()
    assert "GPU #0" in out_multi
    assert "GPU #1" in out_multi
    assert "RTX 3090 [bold]A[/bold]" in out_multi
    assert "Total VRAM" in out_multi
    assert "48.00 GB total" in out_multi


def test_render_candidates_table_sanitizes_markup() -> None:
    hw = _make_hw_discrete()
    evil_cand = _make_candidate(
        name="Weird[/bold][red]Model",
        quant="Q4_K_M",
        tags=["[underline]tag"],
    )
    state = PickerState(candidates=[evil_cand], hw=hw, status_note="Note: [red]safe[/red]")
    console = Console(record=True, width=140)
    visible = render_candidates_table(state, console)
    assert len(visible) == 1
    output = console.export_text()
    assert "Weird[/bold][red]Model" in output
    assert "PERFECT" in output
    assert "[Curated]" in output
    assert "Note: [red]safe[/red]" in output


def test_pick_model_interactive_non_tty_select_and_toggles() -> None:
    hw = _make_hw_discrete()
    cands = _sample_candidates()

    # 1. Select valid index directly
    prompts_seen: list[str] = []
    console = Console(record=True, width=120)

    def _select_two(prompt: str) -> str:
        prompts_seen.append(prompt)
        return "2"

    result = pick_model_interactive(
        cands,
        hw,
        console=console,
        input_fn=_select_two,
    )
    assert result is not None
    chosen, backend = result
    assert chosen.model.id == "gemma-3-12b"
    assert backend == "gguf"
    assert prompts_seen == [
        "Enter model # to select (or 'a' all, 'i' installed, 'q' cancel): "
    ]

    # 2. Toggle 'a' to reveal TOO_BIG, then select index 4
    inputs_a = iter(["a", "4"])
    result_a = pick_model_interactive(
        cands,
        hw,
        console=Console(record=True, width=120),
        input_fn=lambda _p: next(inputs_a),
    )
    assert result_a is not None
    assert result_a[0].model.id == "qwen2.5-vl-72b"
    assert result_a[0].fit_tier == FitTier.TOO_BIG
    assert result_a[1] == "gguf"

    # 2b. Toggle 'i' for installed-only, then select #1
    inputs_i = iter(["i", "1"])
    result_i = pick_model_interactive(
        cands,
        hw,
        console=Console(record=True, width=120),
        input_fn=lambda _p: next(inputs_i),
    )
    assert result_i is not None
    assert result_i[0].model.id == "qwen2.5-vl-7b"
    assert result_i[0].is_installed is True

    # 3. Invalid inputs re-prompt until a valid choice is given
    console_err = Console(record=True, width=120)
    inputs_bad = iter(["notanumber", "0", "99", "1"])
    result_bad = pick_model_interactive(
        cands,
        hw,
        console=console_err,
        input_fn=lambda _p: next(inputs_bad),
    )
    assert result_bad is not None
    assert result_bad[0].model.id == "qwen2.5-vl-7b"
    assert result_bad[1] == "ollama"
    err_out = console_err.export_text()
    assert "Invalid input" in err_out
    assert "out of range" in err_out

    # 4. Cancel with 'q', empty string, and EOFError
    assert (
        pick_model_interactive(
            cands,
            hw,
            console=Console(record=True, width=120),
            input_fn=lambda _p: "q",
        )
        is None
    )
    assert (
        pick_model_interactive(
            cands,
            hw,
            console=Console(record=True, width=120),
            input_fn=lambda _p: "",
        )
        is None
    )

    def _raise_eof(_p: str) -> str:
        raise EOFError

    assert (
        pick_model_interactive(
            cands,
            hw,
            console=Console(record=True, width=120),
            input_fn=_raise_eof,
        )
        is None
    )


class _SizedDummyOutput(DummyOutput):
    """Dummy prompt_toolkit output with configurable terminal dimensions."""

    def __init__(self, rows: int = 24, cols: int = 100) -> None:
        super().__init__()
        self._size = Size(rows=rows, columns=cols)

    def get_size(self) -> Size:
        return self._size


def _render_tui_screen(
    app: object,
    rows: int,
    cols: int,
) -> list[str]:
    """Synchronously render a prompt_toolkit Application layout to plain text lines."""
    app.render_counter += 1  # type: ignore[attr-defined]
    screen = Screen()
    app.layout.container.write_to_screen(  # type: ignore[attr-defined]
        screen,
        MouseHandlers(),
        WritePosition(0, 0, cols, rows),
        "",
        False,
        None,
    )
    lines: list[str] = []
    for y in range(rows):
        row_map = screen.data_buffer.get(y, {})
        lines.append("".join(row_map[x].char for x in sorted(row_map)))
    return lines


@pytest.mark.parametrize(("rows", "cols"), [(24, 100), (10, 45), (8, 40)])
def test_tui_app_navigation_filter_and_cancel(
    rows: int,
    cols: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hw = _make_hw_discrete()
    cands = _sample_candidates()

    # 1. Toggle 'a', enter filter '/72x' + backspace -> '72', Enter to exit filter, Enter to select
    state = PickerState(candidates=cands, hw=hw, status_note="Search mode")
    app = _build_picker_app(
        state,
        app_input=DummyInput(),
        app_output=_SizedDummyOutput(rows=rows, cols=cols),
    )
    app.timeoutlen = None
    exited: list[object] = []
    monkeypatch.setattr(app, "exit", lambda result=None, **_kw: exited.append(result))

    with set_app(app):
        initial_lines = _render_tui_screen(app, rows, cols)
        assert len(initial_lines) == rows
        assert "Kantan /bestfit" in "\n".join(initial_lines)

        for kp in (
            KeyPress("a", "a"),
            KeyPress("/", "/"),
            KeyPress("7", "7"),
            KeyPress("2", "2"),
            KeyPress("x", "x"),
            KeyPress(Keys.ControlH, "\x7f"),
            KeyPress(Keys.ControlM, "\r"),
            KeyPress(Keys.ControlM, "\r"),
        ):
            app.key_processor.feed(kp)
        app.key_processor.process_keys()
        after_lines = _render_tui_screen(app, rows, cols)
        assert len(after_lines) == rows

    assert state.search_filter == "72"
    assert state.filter_editing is False
    assert len(exited) == 1
    chosen, backend = exited[0]  # type: ignore[misc]
    assert chosen.model.id == "qwen2.5-vl-72b"
    assert backend == "gguf"

    # 2. Scroll across many items (j/k, pagedown/pageup, end/home) and cancel with 'q'
    many_cands = [
        _make_candidate(model_id=f"model-{i}", name=f"VisionModel-{i:02d}", score=100 - i)
        for i in range(18)
    ]
    state2 = PickerState(candidates=many_cands, hw=hw)
    app2 = _build_picker_app(
        state2,
        app_input=DummyInput(),
        app_output=_SizedDummyOutput(rows=rows, cols=cols),
    )
    app2.timeoutlen = None
    exited2: list[object] = []
    monkeypatch.setattr(app2, "exit", lambda result=None, **_kw: exited2.append(result))

    with set_app(app2):
        _render_tui_screen(app2, rows, cols)
        for kp in (
            KeyPress("j", "j"),
            KeyPress(Keys.PageDown, ""),
            KeyPress(Keys.End, ""),
        ):
            app2.key_processor.feed(kp)
        app2.key_processor.process_keys()
        assert state2.selected_index == len(many_cands) - 1
        scrolled_text = "\n".join(_render_tui_screen(app2, rows, cols))
        assert "VisionModel-17" in scrolled_text

        for kp in (KeyPress(Keys.Home, ""), KeyPress("q", "q")):
            app2.key_processor.feed(kp)
        app2.key_processor.process_keys()

    assert state2.selected_index == 0
    assert exited2 == [None]


def test_tui_keybindings_backend_installed_escape_and_ctrl_c(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hw = _make_hw_discrete()
    cands = _sample_candidates()
    state = PickerState(candidates=cands, hw=hw)
    app = _build_picker_app(
        state,
        app_input=DummyInput(),
        app_output=_SizedDummyOutput(rows=24, cols=100),
    )
    app.timeoutlen = None
    exited: list[object] = []
    monkeypatch.setattr(app, "exit", lambda result=None, **_kw: exited.append(result))

    with set_app(app):
        # Cycle backend ('b'), toggle installed ('i'), enter filter, clear with Ctrl+U,
        # exit filter with Escape, move with Down/Up/k, then cancel with Ctrl+C.
        for kp in (
            KeyPress("b", "b"),
            KeyPress("i", "i"),
            KeyPress("/", "/"),
            KeyPress("q", "q"),
            KeyPress("w", "w"),
            KeyPress(Keys.ControlU, "\x15"),
            KeyPress(Keys.Escape, "\x1b"),
            KeyPress(Keys.Down, ""),
            KeyPress("k", "k"),
            KeyPress(Keys.ControlC, "\x03"),
        ):
            app.key_processor.feed(kp)
        app.key_processor.process_keys()
        rendered = "\n".join(_render_tui_screen(app, 24, 100))

    assert state.backend_filter == RuntimeBackend.OLLAMA
    assert state.installed_only is True
    assert state.search_filter == ""
    assert state.filter_editing is False
    assert state.selected_index == 0
    assert exited == [None]
    assert "Backend: OLLAMA" in rendered
    assert "Installed: ON" in rendered
