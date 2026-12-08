"""VLM hardware fit evaluation, dynamic quantization selection, and candidate ranking."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import httpx

from kantan.inference.catalog import (
    QUANT_QUALITY_ORDER,
    installed_to_catalog_model,
    match_installed_to_catalog,
    search_models,
)
from kantan.inference.models import (
    GIB,
    CatalogModel,
    FitCandidate,
    FitTier,
    HardwareProfile,
    InstalledModel,
    MemoryBreakdown,
    QuantVariant,
    RunMode,
    RuntimeBackend,
)

NO_VISION_WARNING = "No vision projector (mmproj) — cannot read screenshots"

_QUANT_RANK: dict[str, int] = {q: idx for idx, q in enumerate(QUANT_QUALITY_ORDER)}
_PERFECT_MIN_QUANT_RANK: int = _QUANT_RANK["Q4_K_S"]
_OFFLOAD_QUANT_ORDER: tuple[str, ...] = (
    "Q4_K_M",
    "Q4_K_S",
    "Q4_0",
    "IQ4_NL",
    "IQ4_XS",
    "Q5_K_M",
    "Q5_K_S",
    "Q3_K_M",
    "Q3_K_L",
    "Q3_K_S",
    "Q6_K",
    "Q8_0",
    "Q2_K",
)
_OFFLOAD_RANK: dict[str, int] = {q: idx for idx, q in enumerate(_OFFLOAD_QUANT_ORDER)}
_SIMILAR_PRIORITY_TAGS: tuple[str, ...] = ("gui-grounding", "moe", "cua", "ocr", "vision")


def estimate_kv_cache_gb(
    model: CatalogModel,
    context_tokens: int,
    kv_bytes_per_elem: float = 1.0,
) -> float:
    """Estimate KV cache memory in GiB using the GQA formula plus vision-token buffer."""
    if context_tokens <= 0:
        return 0.0
    kv_bytes = (
        2
        * model.num_layers
        * model.kv_heads
        * model.head_dim
        * context_tokens
        * kv_bytes_per_elem
    )
    kv_gb = kv_bytes / GIB
    if model.has_vision:
        kv_gb += 0.12
    return round(kv_gb, 3)


def _estimate_overhead_gb(model: CatalogModel, weights_gb: float) -> float:
    """Estimate compute-graph, CUDA/Metal workspace, and vision-encoder scratch overhead in GiB."""
    base = 0.30 + (0.12 if model.has_vision else 0.0)
    scaled = min(0.18, weights_gb * 0.01)
    return round(base + scaled, 2)


def _ordered_variants(model: CatalogModel) -> list[QuantVariant]:
    """Return model variants ordered from highest quality (Q8_0) to lowest (Q3_K_M/Q2_K)."""
    if model.variants:
        return sorted(
            model.variants,
            key=lambda v: (
                _QUANT_RANK.get(v.quant.upper(), len(QUANT_QUALITY_ORDER)),
                -v.bits_per_weight,
            ),
        )
    fallback_gb = round(max(0.2, model.params_b * 4.85 / 8.0), 2)
    return [
        QuantVariant(
            quant="Q4_K_M",
            weights_gb=fallback_gb,
            bits_per_weight=4.85,
            ollama_tag=model.ollama_tag,
        )
    ]


def _offload_ordered_variants(variants: Sequence[QuantVariant]) -> list[QuantVariant]:
    """Order variants for RAM/CPU-bandwidth-bound execution (favoring Q4_K_M balance first)."""
    return sorted(
        variants,
        key=lambda v: (
            _OFFLOAD_RANK.get(v.quant.upper(), len(_OFFLOAD_QUANT_ORDER)),
            _QUANT_RANK.get(v.quant.upper(), len(QUANT_QUALITY_ORDER)),
        ),
    )


def _candidate_contexts(model: CatalogModel, target_context: int) -> list[int]:
    """Return preferred context sizes: target_context first, stepping down to 8192 if higher."""
    ctx_high = min(max(1024, target_context), max(1024, model.max_context))
    if ctx_high > 8192:
        return [ctx_high, 8192]
    return [ctx_high]


def _memory_for_variant(
    model: CatalogModel,
    variant: QuantVariant,
    context_tokens: int,
) -> tuple[float, float, float, float, float]:
    """Compute (weights_gb, mmproj_gb, kv_gb, overhead_gb, total_gb) for a variant + context."""
    weights_gb = round(variant.weights_gb, 2)
    mmproj_gb = round(model.mmproj_gb, 2) if model.has_vision else 0.0
    kv_gb = round(estimate_kv_cache_gb(model, context_tokens), 2)
    overhead_gb = _estimate_overhead_gb(model, weights_gb)
    total_gb = round(weights_gb + mmproj_gb + kv_gb + overhead_gb, 2)
    return (weights_gb, mmproj_gb, kv_gb, overhead_gb, total_gb)


def _estimate_bandwidth_gb_s(hw: HardwareProfile) -> tuple[float, float]:
    """Estimate (gpu_bandwidth_gb_s, system_ram_bandwidth_gb_s) for roofline speed modeling."""
    ram_bw = min(80.0, max(32.0, 30.0 + hw.cpu_cores * 1.5))

    if hw.is_unified_memory:
        ram_gb = hw.ram_total_gb
        if ram_gb >= 64.0:
            gpu_bw = 400.0
        elif ram_gb >= 36.0:
            gpu_bw = 300.0
        elif ram_gb >= 24.0:
            gpu_bw = 200.0
        else:
            gpu_bw = 120.0
        return (gpu_bw, gpu_bw * 0.85)

    if not hw.has_gpu:
        return (0.0, ram_bw)

    vram_gb = hw.total_vram_gb
    if vram_gb >= 24.0:
        gpu_bw = 800.0
    elif vram_gb >= 16.0:
        gpu_bw = 520.0
    elif vram_gb >= 12.0:
        gpu_bw = 460.0
    elif vram_gb >= 8.0:
        gpu_bw = 320.0
    else:
        gpu_bw = 190.0

    primary_vendor = hw.gpus[0].vendor if hw.gpus else "unknown"
    if primary_vendor in ("amd", "intel"):
        gpu_bw *= 0.85
    return (gpu_bw, ram_bw)


def _estimate_speed_and_latency(
    model: CatalogModel,
    variant: QuantVariant,
    hw: HardwareProfile,
    run_mode: RunMode,
    gpu_layers: int,
) -> tuple[float, str]:
    """Estimate decode tokens/sec and VLM computer-use agent step latency bucket."""
    if run_mode == RunMode.UNSUPPORTED:
        return (0.0, ">20s/step")

    gpu_bw, ram_bw = _estimate_bandwidth_gb_s(hw)
    if model.is_moe and model.active_params_b and model.params_b > 0:
        active_weights_gb = max(0.3, variant.weights_gb * (model.active_params_b / model.params_b))
    else:
        active_weights_gb = max(0.3, variant.weights_gb)

    if run_mode == RunMode.GPU_FULL:
        tok_s = (gpu_bw * 0.65) / active_weights_gb
        vision_prefill_s = 0.65 + (active_weights_gb / max(gpu_bw, 100.0)) * 28.0
        if model.has_vision:
            vision_prefill_s += 0.45
    elif run_mode == RunMode.MOE_CPU_OFFLOAD:
        vram_active = active_weights_gb * 0.25
        ram_active = active_weights_gb * 0.75
        sec_per_tok = (vram_active / max(gpu_bw * 0.65, 1.0)) + (
            ram_active / max(ram_bw * 0.55, 1.0)
        )
        tok_s = 1.0 / max(sec_per_tok, 1e-4)
        vision_prefill_s = 1.8 + (0.6 if model.has_vision else 0.0)
    elif run_mode == RunMode.HYBRID_OFFLOAD:
        gpu_frac = max(0.05, min(0.95, gpu_layers / max(model.num_layers, 1)))
        sec_per_tok = (
            (gpu_frac * active_weights_gb) / max(gpu_bw * 0.55, 1.0)
            + ((1.0 - gpu_frac) * active_weights_gb) / max(ram_bw * 0.45, 1.0)
        ) * 1.25
        tok_s = 1.0 / max(sec_per_tok, 1e-4)
        vision_prefill_s = 3.2 + (1.2 if model.has_vision else 0.0)
    else:  # CPU_ONLY
        tok_s = (ram_bw * 0.45) / active_weights_gb
        vision_prefill_s = 5.0 + active_weights_gb * 0.9 + (2.5 if model.has_vision else 0.0)

    tok_s = round(max(0.5, min(220.0, tok_s)), 1)
    # Typical CUA step: screenshot vision encode + prompt prefill + ~90 output action tokens
    step_seconds = vision_prefill_s + (90.0 / tok_s)
    if step_seconds <= 4.5:
        bucket = "~2-4s/step"
    elif step_seconds <= 7.5:
        bucket = "~4-7s/step"
    elif step_seconds <= 15.0:
        bucket = "~8-14s/step"
    else:
        bucket = ">20s/step"
    return (tok_s, bucket)


def _quant_quality_multiplier(quant: str) -> float:
    """Mild quality factor by quantization precision."""
    q = quant.upper()
    if q in ("F32", "F16", "FP16", "BF16", "Q8_0", "Q6_K", "Q5_K_L", "Q5_K_M", "Q5_K"):
        return 1.0
    if q in ("Q5_K_S", "Q5_1", "Q5_0", "Q4_K_L", "Q4_K_M", "Q4_K"):
        return 0.97
    if q in ("Q4_K_S", "Q4_1", "Q4_0", "IQ4_NL", "IQ4_XS"):
        return 0.94
    if q.startswith(("Q3_", "IQ3_")):
        return 0.87
    return 0.75


def _compute_composite_score(
    model: CatalogModel,
    variant: QuantVariant,
    fit_tier: FitTier,
    run_mode: RunMode,
    memory: MemoryBreakdown,
    headroom_budget_gb: float,
    est_tok_s: float,
    installed: InstalledModel | None,
) -> int:
    """Compute 0-100 composite score (40% quality, 25% headroom, 25% speed, 10% context)."""
    if fit_tier == FitTier.TOO_BIG or run_mode == RunMode.UNSUPPORTED:
        if not model.has_vision:
            return 0
        return max(0, min(10, round(model.cua_quality * 0.10)))

    # 1. Vision / CUA quality (40%)
    quality_sub = float(model.cua_quality) * _quant_quality_multiplier(variant.quant)
    if not model.has_vision:
        quality_sub *= 0.20

    # 2. Memory headroom (25%)
    safe_budget = max(headroom_budget_gb, 0.1)
    headroom_ratio = max(0.0, min(1.0, (safe_budget - memory.total_gb) / (safe_budget * 0.40)))
    if fit_tier == FitTier.PERFECT:
        mem_sub = 90.0 + 10.0 * headroom_ratio
    elif fit_tier == FitTier.GOOD:
        mem_sub = (
            62.0 + 14.0 * headroom_ratio
            if run_mode == RunMode.MOE_CPU_OFFLOAD
            else 70.0 + 14.0 * headroom_ratio
        )
    else:  # TIGHT
        if run_mode == RunMode.GPU_FULL:
            mem_sub = 52.0 + 10.0 * headroom_ratio
        elif run_mode == RunMode.MOE_CPU_OFFLOAD:
            mem_sub = 46.0 + 12.0 * headroom_ratio
        elif run_mode == RunMode.HYBRID_OFFLOAD:
            mem_sub = 32.0 + 14.0 * headroom_ratio
        else:  # CPU_ONLY
            mem_sub = 26.0 + 14.0 * headroom_ratio

    # 3. Speed (25%) — diminishes gently above 45 tok/s where vision encode dominates CUA step time
    if est_tok_s >= 45.0:
        speed_sub = 94.0 + 6.0 * min(1.0, (est_tok_s - 45.0) / 45.0)
    elif est_tok_s >= 25.0:
        speed_sub = 78.0 + ((est_tok_s - 25.0) / 20.0) * 16.0
    elif est_tok_s >= 12.0:
        speed_sub = 52.0 + ((est_tok_s - 12.0) / 13.0) * 26.0
    elif est_tok_s >= 5.0:
        speed_sub = 25.0 + ((est_tok_s - 5.0) / 7.0) * 27.0
    else:
        speed_sub = max(5.0, est_tok_s * 5.0)

    # 4. Context (10%)
    if memory.context_tokens >= 16384:
        ctx_sub = 100.0
    elif memory.context_tokens >= 8192:
        ctx_sub = 75.0
    elif memory.context_tokens >= 4096:
        ctx_sub = 45.0
    else:
        ctx_sub = 20.0

    raw = 0.40 * quality_sub + 0.25 * mem_sub + 0.25 * speed_sub + 0.10 * ctx_sub
    if not model.has_vision:
        raw = max(1.0, raw - 35.0)

    score = max(0, min(100, round(raw)))
    if installed is not None:
        score = min(100, score + 3)
    return score


def _resolve_backends(
    model: CatalogModel,
    variant: QuantVariant,
    hw: HardwareProfile,
    installed: InstalledModel | None,
    preferred_backend: RuntimeBackend,
    use_cpu_moe: bool,
) -> tuple[list[Literal["ollama", "gguf"]], Literal["ollama", "gguf"]]:
    """Determine available local backends and the recommended runtime backend."""
    available: list[Literal["ollama", "gguf"]] = []
    has_ollama = bool(
        model.ollama_tag
        or variant.ollama_tag
        or (installed is not None and installed.backend == "ollama")
    )
    has_gguf = bool(
        model.hf_repo
        or variant.gguf_filename
        or (installed is not None and installed.backend == "gguf")
    )
    if has_ollama:
        available.append("ollama")
    if has_gguf:
        available.append("gguf")
    if not available:
        available.append("gguf")

    if preferred_backend == RuntimeBackend.OLLAMA and "ollama" in available:
        return (available, "ollama")
    if preferred_backend == RuntimeBackend.GGUF and "gguf" in available:
        return (available, "gguf")
    if len(available) == 1:
        return (available, available[0])

    # RuntimeBackend.AUTO with both ollama and gguf available
    if installed is not None and installed.backend in available:
        return (available, "ollama" if installed.backend == "ollama" else "gguf")
    if use_cpu_moe and "gguf" in available:
        return (available, "gguf")

    ollama_rt = hw.runtimes.get("ollama")
    llama_rt = hw.runtimes.get("llama_server")
    if ollama_rt and ollama_rt.running:
        return (available, "ollama")
    if llama_rt and llama_rt.running:
        return (available, "gguf")
    if ollama_rt and ollama_rt.installed:
        return (available, "ollama")
    if llama_rt and llama_rt.installed:
        return (available, "gguf")
    return (available, "ollama")


def _select_unified_memory(
    model: CatalogModel,
    variants: Sequence[QuantVariant],
    contexts: Sequence[int],
    hw: HardwareProfile,
) -> tuple[QuantVariant, FitTier, RunMode, MemoryBreakdown, int, bool, float, str, list[str]]:
    """Evaluate placement on Apple Silicon unified memory (never PCIe offload)."""
    budget = hw.unified_wired_budget_gb
    if budget <= 0.0:
        budget = round(hw.ram_total_gb * 0.66, 2)
    perfect_cap = budget * 0.85
    good_cap = budget * 0.95

    # Pass 1: highest quality >= Q4_K_S achieving PERFECT
    for variant in variants:
        q_rank = _QUANT_RANK.get(variant.quant.upper(), len(QUANT_QUALITY_ORDER))
        if q_rank > _PERFECT_MIN_QUANT_RANK:
            continue
        for ctx in contexts:
            w, mm, kv, ov, total = _memory_for_variant(model, variant, ctx)
            if total <= perfect_cap:
                mem = MemoryBreakdown(
                    weights_gb=w,
                    mmproj_gb=mm,
                    kv_cache_gb=kv,
                    overhead_gb=ov,
                    total_gb=total,
                    vram_used_gb=total,
                    ram_used_gb=0.0,
                    context_tokens=ctx,
                )
                reason = (
                    f"Fits unified memory ({variant.quant}, {total:.2f} / {budget:.2f} GiB wired)"
                )
                return (
                    variant,
                    FitTier.PERFECT,
                    RunMode.GPU_FULL,
                    mem,
                    -1,
                    False,
                    budget,
                    reason,
                    [],
                )

    # Pass 2: highest quality fitting within unified wired budget (PERFECT / GOOD / TIGHT)
    for variant in variants:
        for ctx in contexts:
            w, mm, kv, ov, total = _memory_for_variant(model, variant, ctx)
            if total <= budget:
                if total <= perfect_cap:
                    tier = FitTier.PERFECT
                elif total <= good_cap:
                    tier = FitTier.GOOD
                else:
                    tier = FitTier.TIGHT
                mem = MemoryBreakdown(
                    weights_gb=w,
                    mmproj_gb=mm,
                    kv_cache_gb=kv,
                    overhead_gb=ov,
                    total_gb=total,
                    vram_used_gb=total,
                    ram_used_gb=0.0,
                    context_tokens=ctx,
                )
                reason = (
                    f"Fits unified memory ({variant.quant}, {total:.2f} / {budget:.2f} GiB wired)"
                )
                return (variant, tier, RunMode.GPU_FULL, mem, -1, False, budget, reason, [])

    # Exceeds unified wired budget -> TOO_BIG (never PCIe offload on Apple Silicon)
    smallest = min(variants, key=lambda v: v.weights_gb)
    min_ctx = contexts[-1]
    w, mm, kv, ov, total = _memory_for_variant(model, smallest, min_ctx)
    shortfall = round(max(0.01, total - budget), 2)
    mem = MemoryBreakdown(
        weights_gb=w,
        mmproj_gb=mm,
        kv_cache_gb=kv,
        overhead_gb=ov,
        total_gb=total,
        vram_used_gb=0.0,
        ram_used_gb=0.0,
        context_tokens=min_ctx,
    )
    reason = (
        f"Too big for unified memory: needs {total:.2f} GiB ({smallest.quant}), "
        f"wired budget is {budget:.2f} GiB (short by {shortfall:.2f} GiB)"
    )
    return (smallest, FitTier.TOO_BIG, RunMode.UNSUPPORTED, mem, 0, False, budget, reason, [])


def _select_discrete_gpu(
    model: CatalogModel,
    variants: Sequence[QuantVariant],
    contexts: Sequence[int],
    hw: HardwareProfile,
) -> tuple[QuantVariant, FitTier, RunMode, MemoryBreakdown, int, bool, float, str, list[str]]:
    """Evaluate placement on a discrete GPU with optional MoE/hybrid/CPU fallback."""
    total_vram = hw.total_vram_gb
    free_vram = hw.free_vram_gb if hw.free_vram_gb > 0 else total_vram
    avail_ram = hw.ram_available_gb if hw.ram_available_gb > 0 else round(hw.ram_total_gb * 0.75, 2)
    ram_budget = round(avail_ram * 0.75, 2)

    perfect_vram_cap = free_vram * 0.85
    good_vram_cap = total_vram * 0.95

    # 1a. GPU_FULL (PERFECT): walk highest quality down to Q4_K_S preferring full context
    for variant in variants:
        q_rank = _QUANT_RANK.get(variant.quant.upper(), len(QUANT_QUALITY_ORDER))
        if q_rank > _PERFECT_MIN_QUANT_RANK:
            continue
        for ctx in contexts:
            w, mm, kv, ov, total = _memory_for_variant(model, variant, ctx)
            if total <= perfect_vram_cap and total <= good_vram_cap:
                mem = MemoryBreakdown(
                    weights_gb=w,
                    mmproj_gb=mm,
                    kv_cache_gb=kv,
                    overhead_gb=ov,
                    total_gb=total,
                    vram_used_gb=total,
                    ram_used_gb=0.0,
                    context_tokens=ctx,
                )
                reason = (
                    f"Full GPU fit ({variant.quant}, {total:.2f} / {free_vram:.2f} GiB free VRAM)"
                )
                return (
                    variant,
                    FitTier.PERFECT,
                    RunMode.GPU_FULL,
                    mem,
                    -1,
                    False,
                    free_vram,
                    reason,
                    [],
                )

    # 1b. GPU_FULL (GOOD or lower-quant PERFECT) fitting within currently free VRAM
    for variant in variants:
        for ctx in contexts:
            w, mm, kv, ov, total = _memory_for_variant(model, variant, ctx)
            if total <= free_vram and total <= good_vram_cap:
                tier = FitTier.PERFECT if total <= perfect_vram_cap else FitTier.GOOD
                mem = MemoryBreakdown(
                    weights_gb=w,
                    mmproj_gb=mm,
                    kv_cache_gb=kv,
                    overhead_gb=ov,
                    total_gb=total,
                    vram_used_gb=total,
                    ram_used_gb=0.0,
                    context_tokens=ctx,
                )
                reason = (
                    f"Full GPU fit ({variant.quant}, {total:.2f} / {free_vram:.2f} GiB free VRAM)"
                )
                return (variant, tier, RunMode.GPU_FULL, mem, -1, False, free_vram, reason, [])

    # 1c. GPU_FULL (GOOD): fits <= 95% total VRAM if user frees other GPU apps
    for variant in variants:
        for ctx in contexts:
            w, mm, kv, ov, total = _memory_for_variant(model, variant, ctx)
            if total <= good_vram_cap:
                mem = MemoryBreakdown(
                    weights_gb=w,
                    mmproj_gb=mm,
                    kv_cache_gb=kv,
                    overhead_gb=ov,
                    total_gb=total,
                    vram_used_gb=total,
                    ram_used_gb=0.0,
                    context_tokens=ctx,
                )
                warn = (
                    f"Needs {total:.2f} GiB VRAM ({free_vram:.2f} GiB currently free) — "
                    "close other GPU apps if needed"
                )
                reason = (
                    f"Full GPU fit ({variant.quant}, {total:.2f} / {total_vram:.2f} GiB total VRAM)"
                )
                return (
                    variant,
                    FitTier.GOOD,
                    RunMode.GPU_FULL,
                    mem,
                    -1,
                    False,
                    total_vram,
                    reason,
                    [warn],
                )

    offload_variants = _offload_ordered_variants(variants)

    # 2. MoE CPU expert offload (--cpu-moe)
    if model.is_moe:
        active_ratio = (
            (model.active_params_b / model.params_b)
            if (model.active_params_b and model.params_b > 0)
            else 0.15
        )
        vram_weight_ratio = min(0.35, max(0.15, active_ratio))
        combined_budget = round(free_vram + ram_budget, 2)

        for variant in offload_variants:
            for ctx in contexts:
                w, mm, kv, ov, total = _memory_for_variant(model, variant, ctx)
                active_vram_weights = round(w * vram_weight_ratio, 2)
                vram_used = round(active_vram_weights + mm + kv + ov, 2)
                ram_used = round(max(0.0, w - active_vram_weights), 2)
                if (
                    vram_used <= free_vram
                    and ram_used <= ram_budget
                    and w <= combined_budget
                ):
                    tier = (
                        FitTier.GOOD
                        if (vram_used <= free_vram * 0.85 and ram_used <= avail_ram * 0.70)
                        else FitTier.TIGHT
                    )
                    mem = MemoryBreakdown(
                        weights_gb=w,
                        mmproj_gb=mm,
                        kv_cache_gb=kv,
                        overhead_gb=ov,
                        total_gb=total,
                        vram_used_gb=vram_used,
                        ram_used_gb=ram_used,
                        context_tokens=ctx,
                    )
                    reason = (
                        f"MoE CPU offload (--cpu-moe, {variant.quant}): "
                        f"{vram_used:.2f} GiB VRAM + {ram_used:.2f} GiB RAM"
                    )
                    return (
                        variant,
                        tier,
                        RunMode.MOE_CPU_OFFLOAD,
                        mem,
                        -1,
                        True,
                        combined_budget,
                        reason,
                        [],
                    )

    # 3. Hybrid GPU + RAM layer offload (TIGHT)
    for variant in offload_variants:
        for ctx in contexts:
            w, mm, kv, ov, total = _memory_for_variant(model, variant, ctx)
            fixed_vram = round(mm + kv + ov, 2)
            avail_vram_for_weights = round(free_vram - fixed_vram, 2)
            if avail_vram_for_weights < 0.5:
                continue
            vram_weights = min(w, avail_vram_for_weights)
            ram_weights = round(max(0.0, w - vram_weights), 2)
            if ram_weights <= ram_budget and total <= (free_vram + ram_budget):
                gpu_layers = max(
                    1,
                    min(
                        max(1, model.num_layers - 1),
                        int(round(model.num_layers * (vram_weights / max(w, 0.1)))),
                    ),
                )
                vram_used = round(fixed_vram + vram_weights, 2)
                mem = MemoryBreakdown(
                    weights_gb=w,
                    mmproj_gb=mm,
                    kv_cache_gb=kv,
                    overhead_gb=ov,
                    total_gb=total,
                    vram_used_gb=vram_used,
                    ram_used_gb=ram_weights,
                    context_tokens=ctx,
                )
                reason = (
                    f"Hybrid offload ({variant.quant}, "
                    f"{gpu_layers}/{model.num_layers} GPU layers): "
                    f"{vram_used:.2f} GiB VRAM + {ram_weights:.2f} GiB RAM"
                )
                warn = "Partial RAM offload over PCIe — reduced token speed"
                return (
                    variant,
                    FitTier.TIGHT,
                    RunMode.HYBRID_OFFLOAD,
                    mem,
                    gpu_layers,
                    False,
                    free_vram + ram_budget,
                    reason,
                    [warn],
                )

    # 4. CPU-only fallback if VRAM is too small even for fixed buffers
    for variant in offload_variants:
        for ctx in contexts:
            w, mm, kv, ov, total = _memory_for_variant(model, variant, ctx)
            if total <= ram_budget:
                mem = MemoryBreakdown(
                    weights_gb=w,
                    mmproj_gb=mm,
                    kv_cache_gb=kv,
                    overhead_gb=ov,
                    total_gb=total,
                    vram_used_gb=0.0,
                    ram_used_gb=total,
                    context_tokens=ctx,
                )
                reason = f"CPU-only fit ({variant.quant}, {total:.2f} / {ram_budget:.2f} GiB RAM)"
                warn = "CPU-only execution — expect slow screenshot inference"
                return (
                    variant,
                    FitTier.TIGHT,
                    RunMode.CPU_ONLY,
                    mem,
                    0,
                    False,
                    ram_budget,
                    reason,
                    [warn],
                )

    # 5. TOO_BIG (UNSUPPORTED)
    smallest = min(variants, key=lambda v: v.weights_gb)
    min_ctx = contexts[-1]
    w, mm, kv, ov, total = _memory_for_variant(model, smallest, min_ctx)
    combined_budget = round(free_vram + ram_budget, 2)
    shortfall = round(max(0.01, total - combined_budget), 2)
    mem = MemoryBreakdown(
        weights_gb=w,
        mmproj_gb=mm,
        kv_cache_gb=kv,
        overhead_gb=ov,
        total_gb=total,
        vram_used_gb=0.0,
        ram_used_gb=0.0,
        context_tokens=min_ctx,
    )
    reason = (
        f"Too big: needs {total:.2f} GiB ({smallest.quant}), "
        f"available VRAM+RAM budget is {combined_budget:.2f} GiB (short by {shortfall:.2f} GiB)"
    )
    return (
        smallest,
        FitTier.TOO_BIG,
        RunMode.UNSUPPORTED,
        mem,
        0,
        False,
        combined_budget,
        reason,
        [],
    )


def _select_cpu_only(
    model: CatalogModel,
    variants: Sequence[QuantVariant],
    contexts: Sequence[int],
    hw: HardwareProfile,
) -> tuple[QuantVariant, FitTier, RunMode, MemoryBreakdown, int, bool, float, str, list[str]]:
    """Evaluate placement on a machine with no usable GPU."""
    avail_ram = hw.ram_available_gb if hw.ram_available_gb > 0 else round(hw.ram_total_gb * 0.75, 2)
    ram_budget = round(avail_ram * 0.75, 2)
    offload_variants = _offload_ordered_variants(variants)

    for variant in offload_variants:
        for ctx in contexts:
            w, mm, kv, ov, total = _memory_for_variant(model, variant, ctx)
            if total <= ram_budget:
                mem = MemoryBreakdown(
                    weights_gb=w,
                    mmproj_gb=mm,
                    kv_cache_gb=kv,
                    overhead_gb=ov,
                    total_gb=total,
                    vram_used_gb=0.0,
                    ram_used_gb=total,
                    context_tokens=ctx,
                )
                reason = (
                    f"CPU-only fit ({variant.quant}, {total:.2f} / {ram_budget:.2f} GiB RAM budget)"
                )
                warn = "CPU-only execution — expect slow screenshot inference"
                return (
                    variant,
                    FitTier.TIGHT,
                    RunMode.CPU_ONLY,
                    mem,
                    0,
                    False,
                    ram_budget,
                    reason,
                    [warn],
                )

    smallest = min(variants, key=lambda v: v.weights_gb)
    min_ctx = contexts[-1]
    w, mm, kv, ov, total = _memory_for_variant(model, smallest, min_ctx)
    shortfall = round(max(0.01, total - ram_budget), 2)
    mem = MemoryBreakdown(
        weights_gb=w,
        mmproj_gb=mm,
        kv_cache_gb=kv,
        overhead_gb=ov,
        total_gb=total,
        vram_used_gb=0.0,
        ram_used_gb=0.0,
        context_tokens=min_ctx,
    )
    reason = (
        f"Too big for RAM: needs {total:.2f} GiB ({smallest.quant}), "
        f"usable RAM budget is {ram_budget:.2f} GiB (short by {shortfall:.2f} GiB)"
    )
    return (smallest, FitTier.TOO_BIG, RunMode.UNSUPPORTED, mem, 0, False, ram_budget, reason, [])


def score_model_for_hardware(
    model: CatalogModel,
    hw: HardwareProfile,
    installed: InstalledModel | None = None,
    preferred_backend: RuntimeBackend = RuntimeBackend.AUTO,
    target_context: int = 16384,
    match_reason: str = "",
    is_similar_suggestion: bool = False,
) -> FitCandidate:
    """Evaluate a CatalogModel against local hardware and pick the optimal quantization."""
    variants = _ordered_variants(model)
    contexts = _candidate_contexts(model, target_context)

    if hw.is_unified_memory:
        (
            selected,
            fit_tier,
            run_mode,
            memory,
            gpu_layers,
            use_cpu_moe,
            budget_gb,
            fit_reason,
            warnings,
        ) = _select_unified_memory(model, variants, contexts, hw)
    elif hw.has_gpu:
        (
            selected,
            fit_tier,
            run_mode,
            memory,
            gpu_layers,
            use_cpu_moe,
            budget_gb,
            fit_reason,
            warnings,
        ) = _select_discrete_gpu(model, variants, contexts, hw)
    else:
        (
            selected,
            fit_tier,
            run_mode,
            memory,
            gpu_layers,
            use_cpu_moe,
            budget_gb,
            fit_reason,
            warnings,
        ) = _select_cpu_only(model, variants, contexts, hw)

    warnings = list(warnings)
    if not model.has_vision:
        warnings.insert(0, NO_VISION_WARNING)

    download_gb = (
        0.0
        if installed is not None
        else round(selected.weights_gb + (model.mmproj_gb if model.has_vision else 0.0), 2)
    )
    if installed is None and hw.disk_free_bytes > 0 and download_gb > hw.disk_free_gb:
        warnings.append(
            f"Low disk space: needs {download_gb:.2f} GiB, {hw.disk_free_gb:.2f} GiB free"
        )

    est_tok_s, est_step_latency = _estimate_speed_and_latency(
        model,
        selected,
        hw,
        run_mode,
        gpu_layers,
    )
    score = _compute_composite_score(
        model=model,
        variant=selected,
        fit_tier=fit_tier,
        run_mode=run_mode,
        memory=memory,
        headroom_budget_gb=budget_gb,
        est_tok_s=est_tok_s,
        installed=installed,
    )
    available_backends, recommended_backend = _resolve_backends(
        model=model,
        variant=selected,
        hw=hw,
        installed=installed,
        preferred_backend=preferred_backend,
        use_cpu_moe=use_cpu_moe,
    )

    return FitCandidate(
        model=model,
        selected_variant=selected,
        fit_tier=fit_tier,
        run_mode=run_mode,
        score=score,
        memory=memory,
        download_gb=download_gb,
        est_tok_s=est_tok_s,
        est_step_latency=est_step_latency,
        gpu_layers=gpu_layers,
        use_cpu_moe=use_cpu_moe,
        recommended_backend=recommended_backend,
        available_backends=available_backends,
        installed=installed,
        is_similar_suggestion=is_similar_suggestion,
        match_reason=match_reason,
        fit_reason=fit_reason,
        warnings=warnings,
    )


def _candidate_sort_key(c: FitCandidate) -> tuple[bool, bool, int, bool, int, str]:
    """Sort fitting VLMs first, then by descending score, installed tie-break, and ID."""
    return (
        not c.fits,
        not c.model.has_vision,
        -c.score,
        not c.is_installed,
        -c.model.cua_quality,
        c.model.id,
    )


def rank_bestfit_models(
    hw: HardwareProfile,
    catalog: Sequence[CatalogModel],
    installed: Sequence[InstalledModel] = (),
    preferred_backend: RuntimeBackend = RuntimeBackend.AUTO,
    include_too_big: bool = True,
) -> list[FitCandidate]:
    """Score and rank curated catalog models plus unmatched installed local models for hardware."""
    candidates: list[FitCandidate] = []
    matched_installed_ids: set[str] = set()

    for model in catalog:
        inst = match_installed_to_catalog(model, installed)
        if inst is not None:
            matched_installed_ids.add(inst.id)
        candidate = score_model_for_hardware(
            model=model,
            hw=hw,
            installed=inst,
            preferred_backend=preferred_backend,
        )
        if include_too_big or candidate.fits:
            candidates.append(candidate)

    for inst in installed:
        if inst.id in matched_installed_ids:
            continue
        local_model = installed_to_catalog_model(inst)
        candidate = score_model_for_hardware(
            model=local_model,
            hw=hw,
            installed=inst,
            preferred_backend=preferred_backend,
            match_reason=f"Installed ({inst.source.value})",
        )
        if include_too_big or candidate.fits:
            candidates.append(candidate)

    candidates.sort(key=_candidate_sort_key)
    return candidates


def _build_similar_reason(
    sim_model: CatalogModel,
    direct_models: Sequence[CatalogModel],
) -> str:
    """Build a concise user-facing explanation for why a similar alternative was suggested."""
    direct_families = {m.family for m in direct_models if m.family}
    if sim_model.family in direct_families:
        return f"Similar fitting alternative ({sim_model.family} family)"

    direct_tags = {t.lower() for m in direct_models for t in m.tags}
    sim_tags = {x.lower() for x in sim_model.tags}
    shared_tags = [
        t for t in _SIMILAR_PRIORITY_TAGS if t in direct_tags and t in sim_tags
    ]
    if shared_tags:
        return f"Similar fitting alternative ({sim_model.family}, {', '.join(shared_tags[:2])})"
    return f"Similar fitting alternative ({sim_model.family} VLM)"


def rank_search_results(
    query: str,
    hw: HardwareProfile,
    catalog: Sequence[CatalogModel],
    installed: Sequence[InstalledModel] = (),
    preferred_backend: RuntimeBackend = RuntimeBackend.AUTO,
    allow_hf_search: bool = True,
    hf_client: httpx.Client | None = None,
) -> tuple[list[FitCandidate], str | None]:
    """Search models, score them for hardware, and append fitting similar alternatives if needed."""
    direct_matches, similar_models, hf_note = search_models(
        query=query,
        catalog=catalog,
        installed=installed,
        allow_hf_search=allow_hf_search,
        hf_client=hf_client,
    )

    direct_candidates: list[FitCandidate] = []
    for model, reason in direct_matches:
        inst = match_installed_to_catalog(model, installed)
        direct_candidates.append(
            score_model_for_hardware(
                model=model,
                hw=hw,
                installed=inst,
                preferred_backend=preferred_backend,
                match_reason=reason,
                is_similar_suggestion=False,
            )
        )
    direct_candidates.sort(key=_candidate_sort_key)

    fitting_direct_count = sum(1 for c in direct_candidates if c.fits)
    has_too_big_direct = any(not c.fits for c in direct_candidates)

    results = list(direct_candidates)
    if not direct_candidates or has_too_big_direct or fitting_direct_count < 3:
        direct_only = [m for m, _ in direct_matches]
        direct_families = {m.family for m in direct_only if m.family}
        similar_candidates: list[FitCandidate] = []
        for sim_model in similar_models:
            inst = match_installed_to_catalog(sim_model, installed)
            scored = score_model_for_hardware(
                model=sim_model,
                hw=hw,
                installed=inst,
                preferred_backend=preferred_backend,
                match_reason=_build_similar_reason(sim_model, direct_only),
                is_similar_suggestion=True,
            )
            if scored.fit_tier in (FitTier.PERFECT, FitTier.GOOD) and scored.model.has_vision:
                similar_candidates.append(scored)

        similar_candidates.sort(
            key=lambda c: (
                0 if c.model.family in direct_families else 1,
                *_candidate_sort_key(c),
            )
        )
        results.extend(similar_candidates[:5])

    return (results, hf_note)


def rank_local_models(
    hw: HardwareProfile,
    installed: Sequence[InstalledModel],
    catalog: Sequence[CatalogModel],
    preferred_backend: RuntimeBackend = RuntimeBackend.AUTO,
) -> list[FitCandidate]:
    """Score and rank every locally installed model against the detected hardware."""
    candidates: list[FitCandidate] = []
    for inst in installed:
        matched_catalog: CatalogModel | None = None
        for cat_model in catalog:
            if match_installed_to_catalog(cat_model, [inst]) is not None:
                matched_catalog = cat_model
                break

        if matched_catalog is not None:
            model = matched_catalog
            # Preserve missing-mmproj status for local GGUF files lacking a projector
            if inst.backend == "gguf" and not inst.has_vision and not inst.mmproj_path:
                model = matched_catalog.model_copy(
                    update={"has_vision": False, "mmproj_gb": 0.0, "mmproj_filename": None}
                )
        else:
            model = installed_to_catalog_model(inst)

        candidates.append(
            score_model_for_hardware(
                model=model,
                hw=hw,
                installed=inst,
                preferred_backend=preferred_backend,
                match_reason=f"Installed ({inst.source.value})",
            )
        )

    candidates.sort(
        key=lambda c: (
            not c.is_running,
            not c.fits,
            not c.model.has_vision,
            -c.score,
            c.model.id,
        )
    )
    return candidates
