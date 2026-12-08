"""Unit tests for VLM hardware fit evaluation, dynamic quantization, and ranking."""

from __future__ import annotations

import pytest

from kantan.inference.catalog import load_curated_catalog
from kantan.inference.fit import (
    NO_VISION_WARNING,
    estimate_kv_cache_gb,
    rank_bestfit_models,
    rank_local_models,
    score_model_for_hardware,
)
from kantan.inference.models import (
    GIB,
    CatalogModel,
    FitTier,
    GPUInfo,
    HardwareProfile,
    InstalledModel,
    LocalSourceKind,
    QuantVariant,
    RunMode,
    RuntimeBackend,
    RuntimeInfo,
)


@pytest.fixture(scope="module")
def catalog() -> list[CatalogModel]:
    """Load the curated VLM catalog once for all fit tests."""
    return load_curated_catalog()


@pytest.fixture(scope="module")
def catalog_by_id(catalog: list[CatalogModel]) -> dict[str, CatalogModel]:
    """Index curated catalog models by ID."""
    return {m.id: m for m in catalog}


def _rtx_4070_super() -> HardwareProfile:
    return HardwareProfile(
        platform="win32",
        cpu_cores=16,
        ram_total_mb=32768,
        ram_available_mb=24576,
        gpus=[
            GPUInfo(
                index=0,
                name="NVIDIA GeForce RTX 4070 SUPER",
                vendor="nvidia",
                vram_total_mb=12288,
                vram_free_mb=10342,  # 10.10 GiB free
            )
        ],
        disk_free_bytes=120 * GIB,
        runtimes={
            "ollama": RuntimeInfo(name="ollama", installed=True, running=True),
            "llama_server": RuntimeInfo(name="llama_server", installed=True, running=False),
        },
    )


def _laptop_4gb_gpu() -> HardwareProfile:
    return HardwareProfile(
        platform="win32",
        cpu_cores=8,
        ram_total_mb=16384,
        ram_available_mb=10240,
        gpus=[
            GPUInfo(
                index=0,
                name="NVIDIA GeForce RTX 3050 Laptop GPU",
                vendor="nvidia",
                vram_total_mb=4096,
                vram_free_mb=3584,  # 3.50 GiB free
            )
        ],
        disk_free_bytes=80 * GIB,
    )


def _gpu_8gb() -> HardwareProfile:
    return HardwareProfile(
        platform="linux",
        cpu_cores=12,
        ram_total_mb=32768,
        ram_available_mb=22528,
        gpus=[
            GPUInfo(
                index=0,
                name="NVIDIA GeForce RTX 4060",
                vendor="nvidia",
                vram_total_mb=8192,
                vram_free_mb=7373,  # 7.20 GiB free
            )
        ],
        disk_free_bytes=100 * GIB,
    )


def _gpu_24gb() -> HardwareProfile:
    return HardwareProfile(
        platform="linux",
        cpu_cores=16,
        ram_total_mb=65536,
        ram_available_mb=49152,
        gpus=[
            GPUInfo(
                index=0,
                name="NVIDIA GeForce RTX 4090",
                vendor="nvidia",
                vram_total_mb=24576,
                vram_free_mb=23040,  # 22.50 GiB free
            )
        ],
        disk_free_bytes=250 * GIB,
    )


def _apple_36gb_unified() -> HardwareProfile:
    return HardwareProfile(
        platform="darwin",
        cpu_cores=14,
        ram_total_mb=36864,  # 36.0 GiB -> 23.76 GiB wired budget
        ram_available_mb=28672,
        gpus=[
            GPUInfo(
                index=0,
                name="Apple M3 Max",
                vendor="apple",
                vram_total_mb=36864,
                vram_free_mb=28672,
                is_unified=True,
            )
        ],
        is_unified_memory=True,
        disk_free_bytes=200 * GIB,
    )


def _cpu_only_16gb() -> HardwareProfile:
    return HardwareProfile(
        platform="linux",
        cpu_cores=8,
        ram_total_mb=16384,
        ram_available_mb=12288,  # 12.0 GiB avail -> 9.0 GiB budget
        gpus=[],
        disk_free_bytes=60 * GIB,
    )


def test_estimate_kv_cache_gb_formula(catalog_by_id: dict[str, CatalogModel]) -> None:
    qwen7b = catalog_by_id["qwen2.5-vl-7b"]
    # 2 * 28 * 4 * 128 * 16384 * 1.0 / 1024**3 = 0.4375 GiB + 0.12 GiB vision buffer = 0.5575
    kv_vision = estimate_kv_cache_gb(qwen7b, 16384, kv_bytes_per_elem=1.0)
    assert kv_vision == pytest.approx(0.558, abs=0.002)

    text_only = qwen7b.model_copy(update={"has_vision": False})
    kv_text = estimate_kv_cache_gb(text_only, 16384, kv_bytes_per_elem=1.0)
    assert kv_text == pytest.approx(0.438, abs=0.002)
    assert kv_vision - kv_text == pytest.approx(0.12, abs=0.002)
    assert estimate_kv_cache_gb(qwen7b, 0) == 0.0


def test_rtx_4070_super_12gb_fits(
    catalog: list[CatalogModel],
    catalog_by_id: dict[str, CatalogModel],
) -> None:
    hw = _rtx_4070_super()

    qwen7b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-7b"], hw)
    assert qwen7b.fit_tier == FitTier.PERFECT
    assert qwen7b.run_mode == RunMode.GPU_FULL
    assert qwen7b.selected_variant.quant == "Q6_K"
    assert qwen7b.memory.context_tokens == 16384
    assert qwen7b.memory.ram_used_gb == 0.0
    assert qwen7b.est_tok_s > 30.0
    assert qwen7b.est_step_latency == "~2-4s/step"

    uitars = score_model_for_hardware(catalog_by_id["ui-tars-1.5-7b"], hw)
    assert uitars.fit_tier == FitTier.PERFECT
    assert uitars.run_mode == RunMode.GPU_FULL
    assert uitars.available_backends == ["gguf"]
    assert uitars.recommended_backend == "gguf"

    gemma12b = score_model_for_hardware(catalog_by_id["gemma3-12b"], hw)
    assert gemma12b.run_mode == RunMode.GPU_FULL
    assert gemma12b.fit_tier == FitTier.GOOD
    assert gemma12b.selected_variant.quant == "Q4_K_M"
    assert gemma12b.memory.context_tokens == 8192

    qwen32b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-32b"], hw)
    assert qwen32b.run_mode == RunMode.HYBRID_OFFLOAD
    assert qwen32b.fit_tier == FitTier.TIGHT
    assert 1 <= qwen32b.gpu_layers < catalog_by_id["qwen2.5-vl-32b"].num_layers
    assert qwen32b.memory.ram_used_gb > 0.0

    qwen72b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-72b"], hw)
    assert qwen72b.fit_tier == FitTier.TOO_BIG
    assert qwen72b.run_mode == RunMode.UNSUPPORTED
    assert not qwen72b.fits
    assert "short by" in qwen72b.fit_reason.lower()
    assert "gib" in qwen72b.fit_reason.lower()

    ranked_all = rank_bestfit_models(hw, catalog, include_too_big=True)
    ranked_fit = rank_bestfit_models(hw, catalog, include_too_big=False)
    assert len(ranked_all) == len(catalog)
    assert len(ranked_fit) < len(ranked_all)
    assert all(c.fits for c in ranked_fit)
    assert ranked_fit[0].fit_tier == FitTier.PERFECT


def test_laptop_4gb_gpu_fits(catalog_by_id: dict[str, CatalogModel]) -> None:
    hw = _laptop_4gb_gpu()

    smol = score_model_for_hardware(catalog_by_id["smolvlm2-2.2b"], hw)
    assert smol.run_mode == RunMode.GPU_FULL
    assert smol.fit_tier == FitTier.PERFECT

    qwen3b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-3b"], hw)
    assert qwen3b.run_mode == RunMode.GPU_FULL
    assert qwen3b.fit_tier in (FitTier.PERFECT, FitTier.GOOD)

    qwen7b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-7b"], hw)
    assert qwen7b.run_mode == RunMode.HYBRID_OFFLOAD
    assert qwen7b.fit_tier == FitTier.TIGHT

    qwen72b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-72b"], hw)
    assert qwen72b.fit_tier == FitTier.TOO_BIG
    assert qwen72b.run_mode == RunMode.UNSUPPORTED


def test_gpu_24gb_high_quant_and_context_stepdown(catalog_by_id: dict[str, CatalogModel]) -> None:
    hw = _gpu_24gb()

    qwen7b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-7b"], hw)
    assert qwen7b.fit_tier == FitTier.PERFECT
    assert qwen7b.run_mode == RunMode.GPU_FULL
    assert qwen7b.selected_variant.quant == "Q8_0"
    assert qwen7b.memory.context_tokens == 16384

    # 32B Q4_K_M steps down context from 16384 -> 8192 to stay GPU_FULL rather than dropping quant
    qwen32b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-32b"], hw)
    assert qwen32b.run_mode == RunMode.GPU_FULL
    assert qwen32b.fit_tier == FitTier.GOOD
    assert qwen32b.selected_variant.quant == "Q4_K_M"
    assert qwen32b.memory.context_tokens == 8192

    moe30b = score_model_for_hardware(catalog_by_id["qwen3-vl-30b-a3b"], hw)
    assert moe30b.run_mode == RunMode.GPU_FULL
    assert moe30b.use_cpu_moe is False


def test_apple_silicon_36gb_unified_memory(
    catalog: list[CatalogModel],
    catalog_by_id: dict[str, CatalogModel],
) -> None:
    hw = _apple_36gb_unified()
    assert hw.unified_wired_budget_gb == pytest.approx(23.76, abs=0.05)

    qwen7b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-7b"], hw)
    assert qwen7b.fit_tier == FitTier.PERFECT
    assert qwen7b.run_mode == RunMode.GPU_FULL
    assert qwen7b.selected_variant.quant == "Q8_0"

    qwen72b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-72b"], hw)
    assert qwen72b.fit_tier == FitTier.TOO_BIG
    assert qwen72b.run_mode == RunMode.UNSUPPORTED
    assert "unified memory" in qwen72b.fit_reason.lower()
    assert "short by" in qwen72b.fit_reason.lower()

    # Apple Silicon unified memory must NEVER use PCIe offload modes
    for model in catalog:
        cand = score_model_for_hardware(model, hw)
        assert cand.run_mode not in (RunMode.HYBRID_OFFLOAD, RunMode.MOE_CPU_OFFLOAD)
        assert cand.use_cpu_moe is False
        if cand.fits:
            assert cand.memory.total_gb <= hw.unified_wired_budget_gb


def test_cpu_only_machine(catalog_by_id: dict[str, CatalogModel]) -> None:
    hw = _cpu_only_16gb()

    qwen3b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-3b"], hw)
    assert qwen3b.run_mode == RunMode.CPU_ONLY
    assert qwen3b.fit_tier == FitTier.TIGHT
    assert qwen3b.gpu_layers == 0
    assert qwen3b.memory.vram_used_gb == 0.0
    assert qwen3b.memory.ram_used_gb == qwen3b.memory.total_gb

    qwen7b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-7b"], hw)
    assert qwen7b.run_mode == RunMode.CPU_ONLY
    assert qwen7b.fit_tier == FitTier.TIGHT
    assert qwen7b.est_step_latency == ">20s/step"

    qwen72b = score_model_for_hardware(catalog_by_id["qwen2.5-vl-72b"], hw)
    assert qwen72b.fit_tier == FitTier.TOO_BIG
    assert qwen72b.run_mode == RunMode.UNSUPPORTED
    assert "short by" in qwen72b.fit_reason.lower()


def test_moe_cpu_offload_qwen3_vl_30b_a3b(catalog_by_id: dict[str, CatalogModel]) -> None:
    hw = _rtx_4070_super()
    moe = score_model_for_hardware(catalog_by_id["qwen3-vl-30b-a3b"], hw)

    assert moe.run_mode == RunMode.MOE_CPU_OFFLOAD
    assert moe.use_cpu_moe is True
    assert moe.fit_tier in (FitTier.GOOD, FitTier.TIGHT)
    assert moe.memory.vram_used_gb <= hw.free_vram_gb
    assert moe.memory.ram_used_gb > 0.0
    assert moe.recommended_backend == "gguf"
    assert "--cpu-moe" in moe.fit_reason


def test_no_vision_penalty_and_warning(
    catalog: list[CatalogModel],
    catalog_by_id: dict[str, CatalogModel],
) -> None:
    hw = _rtx_4070_super()
    vlm = catalog_by_id["qwen2.5-vl-7b"]
    text_only = CatalogModel(
        id="qwen2.5-7b-text",
        name="Qwen2.5 7B Instruct (Text Only)",
        family="Qwen2.5",
        params_b=7.6,
        has_vision=False,
        cua_quality=92,
        num_layers=28,
        kv_heads=4,
        head_dim=128,
        mmproj_gb=0.0,
        hf_repo="Qwen/Qwen2.5-7B-Instruct-GGUF",
        variants=[
            QuantVariant(quant="Q6_K", weights_gb=6.25, bits_per_weight=6.6),
            QuantVariant(quant="Q4_K_M", weights_gb=4.68, bits_per_weight=4.85),
        ],
    )

    vlm_fit = score_model_for_hardware(vlm, hw)
    txt_fit = score_model_for_hardware(text_only, hw)

    assert NO_VISION_WARNING in txt_fit.warnings
    assert NO_VISION_WARNING not in vlm_fit.warnings
    assert txt_fit.score <= vlm_fit.score - 40

    ranked = rank_bestfit_models(hw, [*catalog, text_only], include_too_big=False)
    fitting_vlms = [c for c in ranked if c.model.has_vision]
    assert ranked.index(next(c for c in ranked if c.model.id == text_only.id)) >= len(fitting_vlms)


def test_dynamic_quant_selection_across_vram_tiers(catalog_by_id: dict[str, CatalogModel]) -> None:
    qwen7b = catalog_by_id["qwen2.5-vl-7b"]

    fit_24 = score_model_for_hardware(qwen7b, _gpu_24gb())
    fit_12 = score_model_for_hardware(qwen7b, _rtx_4070_super())
    fit_8 = score_model_for_hardware(qwen7b, _gpu_8gb())

    assert fit_24.selected_variant.quant == "Q8_0"
    assert fit_12.selected_variant.quant == "Q6_K"
    assert fit_8.selected_variant.quant in ("Q5_K_M", "Q4_K_M")
    assert fit_24.selected_variant.bits_per_weight > fit_12.selected_variant.bits_per_weight
    assert fit_12.selected_variant.bits_per_weight > fit_8.selected_variant.bits_per_weight


def test_installed_tiebreaker_and_local_ranking(
    catalog: list[CatalogModel],
    catalog_by_id: dict[str, CatalogModel],
) -> None:
    hw = _rtx_4070_super()
    qwen7b = catalog_by_id["qwen2.5-vl-7b"]

    inst = InstalledModel(
        id="ollama:qwen2.5vl:7b",
        display_name="qwen2.5vl:7b",
        backend="ollama",
        source=LocalSourceKind.OLLAMA,
        ollama_tag="qwen2.5vl:7b",
        quantization="Q4_K_M",
        size_bytes=int(4.68 * GIB),
        has_vision=True,
        is_running=True,
    )

    without_inst = score_model_for_hardware(qwen7b, hw, installed=None)
    with_inst = score_model_for_hardware(qwen7b, hw, installed=inst)

    assert with_inst.is_installed is True
    assert with_inst.is_running is True
    assert with_inst.download_gb == 0.0
    assert without_inst.download_gb > 0.0
    assert with_inst.score == min(100, without_inst.score + 3)

    # Also test a local GGUF missing mmproj keeps [No Vision] warning in rank_local_models
    local_no_mmproj = InstalledModel(
        id="local:qwen2.5-vl-3b-no-proj",
        display_name="Qwen2.5-VL-3B-Instruct-Q4_K_M",
        backend="gguf",
        source=LocalSourceKind.KANTAN,
        gguf_path="C:/models/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        mmproj_path=None,
        size_bytes=int(1.93 * GIB),
        has_vision=False,
        is_running=False,
    )
    local_ranked = rank_local_models(hw, [local_no_mmproj, inst], catalog)
    assert len(local_ranked) == 2
    assert local_ranked[0].is_running is True
    assert local_ranked[0].model.id == "qwen2.5-vl-7b"
    assert NO_VISION_WARNING in local_ranked[1].warnings


def test_backend_preference_honored(catalog_by_id: dict[str, CatalogModel]) -> None:
    hw = _rtx_4070_super()
    qwen7b = catalog_by_id["qwen2.5-vl-7b"]
    llama_only = catalog_by_id["llama3.2-vision-11b"]

    auto_fit = score_model_for_hardware(qwen7b, hw, preferred_backend=RuntimeBackend.AUTO)
    gguf_fit = score_model_for_hardware(qwen7b, hw, preferred_backend=RuntimeBackend.GGUF)
    ollama_fit = score_model_for_hardware(qwen7b, hw, preferred_backend=RuntimeBackend.OLLAMA)
    llama_gguf_pref = score_model_for_hardware(
        llama_only, hw, preferred_backend=RuntimeBackend.GGUF
    )

    assert auto_fit.recommended_backend == "ollama"
    assert gguf_fit.recommended_backend == "gguf"
    assert ollama_fit.recommended_backend == "ollama"
    # Ollama-only model stays on ollama even when GGUF is preferred
    assert llama_gguf_pref.available_backends == ["ollama"]
    assert llama_gguf_pref.recommended_backend == "ollama"
