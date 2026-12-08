"""Curated VLM catalog loader, fuzzy/similarity search, and live HF GGUF discovery."""

from __future__ import annotations

import difflib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from kantan.inference.models import (
    GIB,
    CatalogModel,
    InstalledModel,
    ModelSource,
    QuantVariant,
)

HF_MODELS_API_URL = "https://huggingface.co/api/models"
DEFAULT_CATALOG_PATH = Path(__file__).with_name("vlm_catalog.json")

_NORM_STRIP_RE = re.compile(r"[-_.:/\s]+")
_TOKEN_SPLIT_RE = re.compile(r"[-_.:/\s]+")
_SIZE_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])(\d+(?:\.\d+)?)b(?:$|[^a-z0-9])", re.IGNORECASE)
_MOE_ACTIVE_RE = re.compile(r"(?:^|[-_.\s])a(\d+(?:\.\d+)?)b(?:$|[-_.\s])", re.IGNORECASE)
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(
    r"(?:^|[-_.])("
    r"IQ[1-4]_(?:XXS|XS|S|M|NL)"
    r"|Q[2-8]_K_(?:XL|L|M|S)"
    r"|Q[2-8]_K"
    r"|Q[2-8]_[01]"
    r"|BF16|FP16|F16|F32"
    r")(?:[-_.]|\.gguf|$)",
    re.IGNORECASE,
)

QUANT_BPW: dict[str, float] = {
    "F32": 32.0,
    "F16": 16.0,
    "FP16": 16.0,
    "BF16": 16.0,
    "Q8_0": 8.5,
    "Q6_K": 6.6,
    "Q5_K_L": 5.9,
    "Q5_K_M": 5.7,
    "Q5_K_S": 5.5,
    "Q5_K": 5.7,
    "Q5_1": 6.0,
    "Q5_0": 5.5,
    "Q4_K_L": 5.0,
    "Q4_K_M": 4.85,
    "Q4_K_S": 4.6,
    "Q4_K": 4.85,
    "Q4_1": 5.0,
    "Q4_0": 4.5,
    "IQ4_NL": 4.5,
    "IQ4_XS": 4.25,
    "Q3_K_L": 4.3,
    "Q3_K_M": 3.9,
    "Q3_K_S": 3.5,
    "Q3_K": 3.9,
    "IQ3_M": 3.7,
    "IQ3_S": 3.5,
    "IQ3_XS": 3.3,
    "IQ3_XXS": 3.06,
    "Q2_K_L": 3.35,
    "Q2_K": 3.1,
    "Q2_K_S": 2.9,
    "IQ2_M": 2.7,
    "IQ2_S": 2.5,
    "IQ2_XS": 2.3,
    "IQ2_XXS": 2.06,
    "IQ1_M": 1.75,
    "IQ1_S": 1.56,
}

QUANT_QUALITY_ORDER: tuple[str, ...] = (
    "F32",
    "F16",
    "FP16",
    "BF16",
    "Q8_0",
    "Q6_K",
    "Q5_K_L",
    "Q5_K_M",
    "Q5_K",
    "Q5_K_S",
    "Q5_1",
    "Q5_0",
    "Q4_K_L",
    "Q4_K_M",
    "Q4_K",
    "Q4_K_S",
    "Q4_1",
    "Q4_0",
    "IQ4_NL",
    "IQ4_XS",
    "Q3_K_L",
    "Q3_K_M",
    "Q3_K",
    "Q3_K_S",
    "IQ3_M",
    "IQ3_S",
    "IQ3_XS",
    "IQ3_XXS",
    "Q2_K_L",
    "Q2_K",
    "Q2_K_S",
    "IQ2_M",
    "IQ2_S",
    "IQ2_XS",
    "IQ2_XXS",
    "IQ1_M",
    "IQ1_S",
)

_QUANT_RANK: dict[str, int] = {q: idx for idx, q in enumerate(QUANT_QUALITY_ORDER)}
_PRIORITY_SIMILARITY_TAGS: frozenset[str] = frozenset(
    {"gui-grounding", "cua", "vision", "moe", "specialized", "ocr", "fast"}
)


def normalize_query(text: str) -> str:
    """Normalize a model query or identifier by stripping punctuation/whitespace and lowercasing."""
    return _NORM_STRIP_RE.sub("", text.strip().lower())


def _tokenize(text: str) -> set[str]:
    """Split a string into lowercase alphanumeric search tokens."""
    raw_tokens = [tok for tok in _TOKEN_SPLIT_RE.split(text.strip().lower()) if tok]
    tokens: set[str] = set(raw_tokens)
    for tok in raw_tokens:
        # Also split alpha/digit boundaries so e.g. 'qwen25vl' contributes 'qwen', '25', 'vl'
        for part in re.findall(r"[a-z]+|\d+", tok):
            if part:
                tokens.add(part)
    return tokens


def _extract_size_b(text: str) -> float | None:
    """Extract the primary parameter count in billions from a model name or query."""
    # Ignore active parameter token like '-A3B' when looking for total params
    cleaned = _MOE_ACTIVE_RE.sub(" ", text)
    match = _SIZE_TOKEN_RE.search(cleaned)
    if match:
        try:
            val = float(match.group(1))
            if val > 0:
                return val
        except ValueError:
            return None
    # Fallback for compact forms like 'qwen25vl72b' or 'uitars7b'
    compact = re.search(r"([a-z])(\d+(?:\.\d+)?)b(?:$|[^a-z0-9])", cleaned, re.IGNORECASE)
    if compact:
        try:
            val = float(compact.group(2))
            if val > 0:
                return val
        except ValueError:
            return None
    return None


def _extract_active_params_b(text: str) -> float | None:
    """Extract MoE active parameter count (e.g., '30B-A3B' -> 3.0) if present."""
    match = _MOE_ACTIVE_RE.search(text)
    if match:
        try:
            val = float(match.group(1))
            if val > 0:
                return val
        except ValueError:
            return None
    return None


def _extract_quant(text: str | None) -> str | None:
    """Parse a normalized GGUF quantization label from a filename or tag."""
    if not text:
        return None
    match = _QUANT_RE.search(text)
    if not match:
        return None
    quant = match.group(1).upper()
    return "F16" if quant == "FP16" else quant


def _quant_bpw(quant: str) -> float:
    """Return approximate bits-per-weight for a quantization label."""
    return QUANT_BPW.get(quant.upper(), 4.85)


def _quant_sort_key(variant: QuantVariant) -> tuple[int, float]:
    """Sort variants from highest quality to lowest quality."""
    q = variant.quant.upper()
    rank = _QUANT_RANK.get(q, len(QUANT_QUALITY_ORDER))
    return (rank, -variant.bits_per_weight)


def _infer_family(name: str) -> str:
    """Infer a concise model family label from a model display name or repo ID."""
    low = name.lower()
    if "ui-tars" in low or "uitars" in low:
        return "UI-TARS"
    if "qwen3" in low and "vl" in low:
        return "Qwen3-VL"
    if "qwen2.5" in low and "vl" in low:
        return "Qwen2.5-VL"
    if "qwen2" in low and "vl" in low:
        return "Qwen2-VL"
    if "qwen" in low:
        return "Qwen"
    if "gemma-3" in low or "gemma3" in low or "gemma 3" in low:
        return "Gemma 3"
    if "minicpm" in low:
        return "MiniCPM-V"
    if "smolvlm" in low:
        return "SmolVLM"
    if "llama3.2" in low or "llama-3.2" in low:
        return "Llama 3.2 Vision" if "vision" in low else "Llama 3.2"
    if "internvl" in low:
        return "InternVL"
    if "llava" in low:
        return "LLaVA"
    if "pixtral" in low:
        return "Pixtral"
    if "molmo" in low:
        return "Molmo"
    if "phi" in low:
        return "Phi"
    # Fallback: first token of repo/name
    tail = name.split("/")[-1]
    parts = [p for p in re.split(r"[-_:\s]+", tail) if p]
    return parts[0] if parts else "Custom"


def _estimate_arch_from_params(params_b: float) -> tuple[int, int, int]:
    """Estimate (num_layers, kv_heads, head_dim) from parameter scale."""
    if params_b <= 3.5:
        return (28, 4, 128)
    if params_b <= 9.5:
        return (32, 4, 128)
    if params_b <= 16.0:
        return (40, 8, 128)
    if params_b <= 38.0:
        return (64, 8, 128)
    return (80, 8, 128)


def _estimate_cua_quality(
    name: str,
    params_b: float,
    has_vision: bool,
    is_moe: bool = False,
) -> int:
    """Heuristic CUA quality score (0-100) for non-curated HF or local models."""
    if not has_vision:
        return 45
    low = name.lower()
    base = 70
    if "ui-tars" in low or "uitars" in low:
        base = 88
    elif "qwen3" in low and "vl" in low:
        base = 84
    elif "qwen2.5" in low and "vl" in low:
        base = 82
    elif any(k in low for k in ("internvl", "gemma-3", "gemma3", "minicpm", "molmo", "pixtral")):
        base = 78
    if params_b >= 25.0:
        base += 8
    elif params_b >= 7.0:
        base += 5
    elif params_b <= 2.5:
        base -= 6
    if is_moe:
        base += 2
    return max(50, min(94, base))


def load_curated_catalog(path: Path | None = None) -> list[CatalogModel]:
    """Load and validate the curated VLM catalog JSON file."""
    catalog_path = path if path is not None else DEFAULT_CATALOG_PATH
    raw_text = catalog_path.read_text(encoding="utf-8")
    payload = json.loads(raw_text)
    if isinstance(payload, dict):
        items = payload.get("models", [])
    elif isinstance(payload, list):
        items = payload
    else:
        raise ValueError(f"Unsupported catalog JSON format in {catalog_path}")
    return [CatalogModel.model_validate(item) for item in items]


def installed_to_catalog_model(inst: InstalledModel) -> CatalogModel:
    """Convert a locally discovered InstalledModel into a scorable CatalogModel."""
    gguf_name = Path(inst.gguf_path).name if inst.gguf_path else None
    mmproj_name = Path(inst.mmproj_path).name if inst.mmproj_path else None

    quant = (
        (inst.quantization.upper() if inst.quantization else None)
        or _extract_quant(gguf_name)
        or _extract_quant(inst.ollama_tag)
        or _extract_quant(inst.display_name)
        or "Q4_K_M"
    )
    bpw = _quant_bpw(quant)

    if inst.size_bytes > 0:
        weights_gb = round(max(0.05, inst.size_bytes / GIB), 2)
    elif inst.params_b and inst.params_b > 0:
        weights_gb = round(max(0.05, inst.params_b * bpw / 8.0), 2)
    else:
        weights_gb = 4.5

    probe_text = " ".join(
        p for p in (inst.display_name, inst.id, gguf_name, inst.ollama_tag, inst.hf_repo) if p
    )
    params_b = (
        inst.params_b
        if inst.params_b and inst.params_b > 0
        else (_extract_size_b(probe_text) or round(max(0.5, weights_gb * 8.0 / bpw), 1))
    )
    active_params_b = _extract_active_params_b(probe_text)
    is_moe = bool(active_params_b is not None or "moe" in probe_text.lower())
    if is_moe and active_params_b is None:
        active_params_b = round(max(1.0, params_b * 0.15), 1)

    has_vision = bool(inst.has_vision or inst.mmproj_path)
    if not has_vision:
        mmproj_gb = 0.0
    elif inst.mmproj_size_bytes > 0:
        mmproj_gb = round(max(0.05, inst.mmproj_size_bytes / GIB), 2)
    else:
        mmproj_gb = 0.7

    family = inst.family or _infer_family(inst.display_name)
    num_layers, kv_heads, head_dim = _estimate_arch_from_params(params_b)
    max_context = inst.context_length if inst.context_length and inst.context_length > 0 else 32768
    default_context = min(16384, max_context)

    aliases: list[str] = []
    for cand in (
        inst.ollama_tag,
        inst.model_api_id,
        inst.hf_repo,
        Path(inst.gguf_path).stem if inst.gguf_path else None,
    ):
        if cand and cand not in aliases:
            aliases.append(cand)

    tags = ["local", "vision"] if has_vision else ["local", "text-only"]
    if is_moe:
        tags.append("moe")

    variant = QuantVariant(
        quant=quant,
        weights_gb=weights_gb,
        bits_per_weight=bpw,
        gguf_filename=gguf_name,
        gguf_sha256=inst.sha256,
        ollama_tag=inst.ollama_tag,
        size_bytes=inst.size_bytes if inst.size_bytes > 0 else None,
    )

    return CatalogModel(
        id=inst.id,
        name=inst.display_name,
        family=family,
        aliases=aliases,
        params_b=params_b,
        active_params_b=active_params_b,
        is_moe=is_moe,
        has_vision=has_vision,
        cua_quality=_estimate_cua_quality(inst.display_name, params_b, has_vision, is_moe),
        default_context=default_context,
        max_context=max_context,
        num_layers=num_layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        mmproj_gb=mmproj_gb,
        mmproj_filename=mmproj_name,
        ollama_tag=inst.ollama_tag,
        hf_repo=inst.hf_repo,
        license="Local",
        tags=tags,
        description=f"Locally discovered {inst.backend} model ({inst.source.value}).",
        source=ModelSource.LOCAL_ONLY,
        variants=[variant],
    )


def _match_priority(model: CatalogModel, inst: InstalledModel) -> int:
    """Return a match priority score (higher is stronger; 0 means no match)."""
    # 1. Exact SHA-256 match
    if inst.sha256:
        inst_sha = inst.sha256.strip().lower()
        for variant in model.variants:
            if variant.gguf_sha256 and variant.gguf_sha256.strip().lower() == inst_sha:
                return 100

    # 2. Exact Ollama tag match (base tag or variant quant tag)
    if inst.ollama_tag:
        inst_tag = inst.ollama_tag.strip().lower()
        catalog_tags = {
            t.strip().lower()
            for t in [model.ollama_tag, *(v.ollama_tag for v in model.variants)]
            if t
        }
        if inst_tag in catalog_tags:
            return 95
        if model.ollama_tag:
            base_tag = model.ollama_tag.strip().lower()
            if inst_tag.startswith(f"{base_tag}-"):
                return 90

    # 3. Exact HF repo match
    if inst.hf_repo and model.hf_repo:
        if inst.hf_repo.strip().lower() == model.hf_repo.strip().lower():
            return 85

    # 4. Exact GGUF filename match
    if inst.gguf_path:
        inst_file = Path(inst.gguf_path).name.lower()
        for variant in model.variants:
            if variant.gguf_filename and Path(variant.gguf_filename).name.lower() == inst_file:
                return 82

    # 5. Normalized ID / name / alias match
    model_norms = {
        normalize_query(s)
        for s in [model.id, model.name, model.ollama_tag or "", *model.aliases]
        if s
    }
    inst_norms = {
        normalize_query(s)
        for s in [
            inst.id,
            inst.display_name,
            inst.ollama_tag or "",
            inst.model_api_id or "",
        ]
        if s
    }
    if model_norms & inst_norms:
        return 75

    # 6. Normalized family + parameter size match
    if inst.family and inst.params_b and inst.params_b > 0:
        if normalize_query(inst.family) == normalize_query(model.family):
            rel_diff = abs(inst.params_b - model.params_b) / max(model.params_b, 1.0)
            if rel_diff <= 0.15:
                return 60

    return 0


def match_installed_to_catalog(
    model: CatalogModel,
    installed: Sequence[InstalledModel],
) -> InstalledModel | None:
    """Find the best-matching locally installed model for a CatalogModel, if any."""
    best: InstalledModel | None = None
    best_key: tuple[int, int] = (0, 0)
    for inst in installed:
        prio = _match_priority(model, inst)
        if prio <= 0:
            continue
        key = (prio, 1 if inst.is_running else 0)
        if key > best_key:
            best = inst
            best_key = key
    return best


def _extract_sha256(entry: dict[str, Any]) -> str | None:
    """Extract a SHA-256 digest from a Hugging Face sibling or tree file entry."""
    lfs = entry.get("lfs")
    if isinstance(lfs, dict):
        sha = lfs.get("sha256")
        if isinstance(sha, str) and sha.strip():
            return sha.strip().lower()
        oid = lfs.get("oid")
        if isinstance(oid, str) and oid.strip():
            return oid.strip().lower()
    oid = entry.get("oid")
    if isinstance(oid, str) and len(oid.strip()) == 64:
        return oid.strip().lower()
    return None


def _extract_size_bytes(entry: dict[str, Any]) -> int | None:
    """Extract file size in bytes from a Hugging Face sibling or tree file entry."""
    size = entry.get("size")
    if isinstance(size, int) and size > 0:
        return size
    lfs = entry.get("lfs")
    if isinstance(lfs, dict):
        lfs_size = lfs.get("size")
        if isinstance(lfs_size, int) and lfs_size > 0:
            return lfs_size
    return None


def _pick_best_mmproj(mmproj_entries: list[tuple[str, int | None, str | None]]) -> tuple[
    str, int | None, str | None
]:
    """Select the preferred mmproj GGUF file (f16 > bf16 > q8_0 > first)."""

    def _rank(item: tuple[str, int | None, str | None]) -> tuple[int, str]:
        low = item[0].lower()
        if "f16" in low or "fp16" in low:
            return (0, low)
        if "bf16" in low:
            return (1, low)
        if "q8_0" in low:
            return (2, low)
        return (3, low)

    return min(mmproj_entries, key=_rank)


def _build_hf_catalog_model(
    item: dict[str, Any],
    file_entries: list[dict[str, Any]],
) -> CatalogModel | None:
    """Parse one Hugging Face repo + file list into a CatalogModel."""
    repo_id = item.get("id") or item.get("modelId")
    if not isinstance(repo_id, str) or not repo_id.strip():
        return None
    repo_id = repo_id.strip()

    mmproj_entries: list[tuple[str, int | None, str | None]] = []
    # quant -> (filename, total_bytes, sha256, is_sharded)
    quant_files: dict[str, tuple[str, int | None, str | None, bool]] = {}
    shard_totals: dict[str, int] = {}

    for entry in file_entries:
        if not isinstance(entry, dict):
            continue
        filename = entry.get("rfilename") or entry.get("path")
        if not isinstance(filename, str) or not filename.lower().endswith(".gguf"):
            continue

        size_bytes = _extract_size_bytes(entry)
        sha256 = _extract_sha256(entry)
        basename = Path(filename).name.lower()

        if "mmproj" in basename:
            mmproj_entries.append((filename, size_bytes, sha256))
            continue

        quant = _extract_quant(basename) or "Q4_K_M"
        shard_match = _SHARD_RE.search(basename)
        if shard_match:
            shard_idx = int(shard_match.group(1))
            if size_bytes:
                shard_totals[quant] = shard_totals.get(quant, 0) + size_bytes
            existing = quant_files.get(quant)
            if existing is None or (existing[3] and shard_idx == 1):
                quant_files[quant] = (filename, size_bytes, sha256, True)
            continue

        existing = quant_files.get(quant)
        if existing is None or existing[3]:
            quant_files[quant] = (filename, size_bytes, sha256, False)

    if not quant_files:
        return None

    # Infer parameter count from repo name or file sizes
    params_b = _extract_size_b(repo_id)
    if params_b is None:
        for quant, (_, size_bytes, _, is_sharded) in quant_files.items():
            eff_bytes = shard_totals.get(quant) if is_sharded else size_bytes
            if eff_bytes:
                bpw = _quant_bpw(quant)
                params_b = round(max(0.5, (eff_bytes / GIB) * 8.0 / bpw), 1)
                break
    if params_b is None:
        params_b = 7.0

    active_params_b = _extract_active_params_b(repo_id)
    is_moe = bool(active_params_b is not None or "moe" in repo_id.lower())
    if is_moe and active_params_b is None:
        active_params_b = round(max(1.0, params_b * 0.15), 1)

    variants: list[QuantVariant] = []
    for quant, (filename, size_bytes, sha256, is_sharded) in quant_files.items():
        bpw = _quant_bpw(quant)
        eff_bytes = shard_totals.get(quant) if is_sharded and quant in shard_totals else size_bytes
        if eff_bytes and eff_bytes > 0:
            weights_gb = round(max(0.01, eff_bytes / GIB), 2)
        else:
            weights_gb = round(max(0.05, params_b * bpw / 8.0), 2)
        variants.append(
            QuantVariant(
                quant=quant,
                weights_gb=weights_gb,
                bits_per_weight=bpw,
                gguf_filename=filename,
                gguf_sha256=sha256,
                size_bytes=eff_bytes,
            )
        )
    variants.sort(key=_quant_sort_key)

    has_vision = bool(mmproj_entries)
    mmproj_filename: str | None = None
    mmproj_sha256: str | None = None
    mmproj_gb = 0.0
    if mmproj_entries:
        mmproj_filename, mmproj_size, mmproj_sha256 = _pick_best_mmproj(mmproj_entries)
        mmproj_gb = round(max(0.05, mmproj_size / GIB), 2) if mmproj_size else 0.7

    short_name = repo_id.split("/")[-1]
    display_name = re.sub(r"-gguf$", "", short_name, flags=re.IGNORECASE)
    family = _infer_family(repo_id)
    num_layers, kv_heads, head_dim = _estimate_arch_from_params(params_b)

    raw_tags = item.get("tags") if isinstance(item.get("tags"), list) else []
    tags: list[str] = ["gguf", "community"]
    if has_vision:
        tags.append("vision")
    else:
        tags.append("text-only")
    if is_moe:
        tags.append("moe")
    if any(k in repo_id.lower() for k in ("ui-tars", "uitars", "cua", "gui")):
        tags.extend(["gui-grounding", "cua"])
    for raw_tag in raw_tags:
        if isinstance(raw_tag, str) and raw_tag in ("vision", "image-text-to-text", "multimodal"):
            if "vision" not in tags and has_vision:
                tags.append("vision")

    downloads = item.get("downloads")
    dl_note = f" ({downloads:,} downloads)" if isinstance(downloads, int) and downloads > 0 else ""
    vision_note = "with mmproj vision projector" if has_vision else "no mmproj vision file found"
    license_val = "Community"
    for raw_tag in raw_tags:
        if isinstance(raw_tag, str) and raw_tag.startswith("license:"):
            license_val = raw_tag.split(":", 1)[1]
            break

    return CatalogModel(
        id=repo_id.lower(),
        name=display_name,
        family=family,
        aliases=[repo_id, short_name],
        params_b=params_b,
        active_params_b=active_params_b,
        is_moe=is_moe,
        has_vision=has_vision,
        cua_quality=_estimate_cua_quality(repo_id, params_b, has_vision, is_moe),
        default_context=16384,
        max_context=32768,
        num_layers=num_layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        mmproj_gb=mmproj_gb,
        mmproj_filename=mmproj_filename,
        mmproj_sha256=mmproj_sha256,
        ollama_tag=None,
        hf_repo=repo_id,
        license=license_val,
        tags=tags,
        description=f"Hugging Face GGUF repo {repo_id}{dl_note} — {vision_note}.",
        source=ModelSource.HF_COMMUNITY,
        variants=variants,
    )


def search_huggingface_gguf(
    query: str,
    limit: int = 8,
    timeout: float = 4.0,
    client: httpx.Client | None = None,
) -> tuple[list[CatalogModel], str | None]:
    """Search Hugging Face for GGUF repositories and inspect their `.gguf` and `mmproj` files."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return ([], None)

    params: dict[str, Any] = {
        "search": cleaned_query,
        "filter": "gguf",
        "sort": "downloads",
        "direction": -1,
        "limit": limit,
        "full": "true",
    }

    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout, follow_redirects=True)
    try:
        response = active_client.get(HF_MODELS_API_URL, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            return ([], "Hugging Face search unavailable (unexpected response format)")

        results: list[CatalogModel] = []
        tree_fetches = 0
        for item in payload:
            if not isinstance(item, dict):
                continue
            repo_id = item.get("id") or item.get("modelId")
            if not isinstance(repo_id, str) or not repo_id.strip():
                continue

            siblings = item.get("siblings")
            file_entries: list[dict[str, Any]] = (
                [s for s in siblings if isinstance(s, dict)]
                if isinstance(siblings, list)
                else []
            )
            gguf_entries = [
                e
                for e in file_entries
                if isinstance(e.get("rfilename") or e.get("path"), str)
                and str(e.get("rfilename") or e.get("path")).lower().endswith(".gguf")
            ]
            missing_size = not gguf_entries or any(
                _extract_size_bytes(e) is None for e in gguf_entries
            )
            if missing_size and tree_fetches < 5:
                tree_fetches += 1
                try:
                    tree_url = f"{HF_MODELS_API_URL}/{repo_id}/tree/main"
                    tree_resp = active_client.get(tree_url, timeout=timeout)
                    tree_resp.raise_for_status()
                    tree_data = tree_resp.json()
                    if isinstance(tree_data, list):
                        file_entries = [e for e in tree_data if isinstance(e, dict)]
                except Exception:
                    # Keep whatever sibling metadata was already available
                    pass

            model = _build_hf_catalog_model(item, file_entries)
            if model is not None:
                results.append(model)

        return (results, None)
    except Exception as exc:
        return ([], f"Hugging Face search unavailable ({exc})")
    finally:
        if owns_client:
            active_client.close()


def _has_size_conflict(query_size_b: float | None, model: CatalogModel) -> bool:
    """Return True when the query explicitly specifies a different parameter size than the model."""
    if query_size_b is None:
        return False
    tolerance = max(1.0, query_size_b * 0.25)
    return abs(model.params_b - query_size_b) > tolerance


def _score_direct_match(
    query: str,
    norm_q: str,
    q_tokens: set[str],
    q_size_b: float | None,
    model: CatalogModel,
) -> tuple[float, str] | None:
    """Score how directly a CatalogModel matches a search query."""
    primary_fields = [
        model.id,
        model.name,
        model.ollama_tag or "",
        model.hf_repo or "",
        *model.aliases,
    ]
    norm_fields = [normalize_query(f) for f in primary_fields if f]
    norm_family = normalize_query(model.family)

    # 1. Exact match
    if norm_q in norm_fields:
        return (1.0, "Exact match")

    # Reject mismatched explicit sizes (e.g., querying 72b shouldn't fuzzy-match 7b)
    if _has_size_conflict(q_size_b, model):
        return None

    # 2. Substring match on primary identifiers or family
    if len(norm_q) >= 2:
        for field in norm_fields:
            if norm_q in field:
                return (0.92, "Name match")
            if len(field) >= 4 and field in norm_q:
                return (0.88, "Name match")
        if norm_family and (
            norm_q in norm_family or (len(norm_family) >= 4 and norm_family in norm_q)
        ):
            return (0.86, f"Family match ({model.family})")

    # 3. Tag match
    for tag in model.tags:
        norm_tag = normalize_query(tag)
        if norm_tag and (norm_q == norm_tag or (len(norm_q) >= 3 and norm_q in norm_tag)):
            return (0.82, f"Tag match ({tag})")

    # 4. Token overlap
    model_tokens: set[str] = set()
    for text in (*primary_fields, model.family, *model.tags):
        if text:
            model_tokens |= _tokenize(text)
    if q_tokens and model_tokens:
        overlap = len(q_tokens & model_tokens) / len(q_tokens)
        if overlap >= 0.6:
            return (0.72 + 0.12 * overlap, "Token match")

    # 5. Fuzzy SequenceMatcher similarity
    best_ratio = 0.0
    for field in (*norm_fields, norm_family):
        if not field:
            continue
        ratio = difflib.SequenceMatcher(None, norm_q, field).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
    if best_ratio >= 0.62:
        return (best_ratio * 0.70, "Fuzzy match")

    return None


def _rank_similar_candidates(
    direct_models: Sequence[CatalogModel],
    pool: Sequence[CatalogModel],
    query_tokens: set[str],
    seen_ids: set[str],
    seen_repos: set[str],
) -> list[CatalogModel]:
    """Order remaining catalog/local models by similarity to the direct matches or query."""
    direct_families = {normalize_query(m.family) for m in direct_models if m.family}
    direct_family_roots = {
        re.sub(r"\d+.*", "", fam) for fam in direct_families if re.sub(r"\d+.*", "", fam)
    }
    direct_tags = {t.lower() for m in direct_models for t in m.tags}
    ref_params = (
        sum(m.params_b for m in direct_models) / len(direct_models) if direct_models else None
    )

    scored: list[tuple[float, CatalogModel]] = []
    for candidate in pool:
        norm_id = normalize_query(candidate.id)
        repo_key = candidate.hf_repo.lower() if candidate.hf_repo else None
        if norm_id in seen_ids or (repo_key and repo_key in seen_repos):
            continue

        sim_score = 0.0
        cand_family = normalize_query(candidate.family)
        cand_root = re.sub(r"\d+.*", "", cand_family)
        if direct_models:
            if cand_family in direct_families:
                sim_score += 50.0
            elif cand_root and cand_root in direct_family_roots:
                sim_score += 28.0

            cand_tags = {t.lower() for t in candidate.tags}
            shared_priority = cand_tags & direct_tags & _PRIORITY_SIMILARITY_TAGS
            sim_score += min(30.0, len(shared_priority) * 10.0)
            if candidate.has_vision:
                sim_score += 15.0
            if ref_params is not None and candidate.params_b > 0:
                log_dist = abs(math.log2(candidate.params_b / max(ref_params, 0.5)))
                sim_score += max(0.0, 14.0 - log_dist * 4.5)
        else:
            cand_text = f"{candidate.name} {candidate.family} {' '.join(candidate.tags)}"
            cand_tokens = _tokenize(cand_text)
            if query_tokens:
                sim_score += 20.0 * (len(query_tokens & cand_tokens) / len(query_tokens))
            if candidate.has_vision:
                sim_score += 15.0

        sim_score += candidate.cua_quality * 0.15
        scored.append((sim_score, candidate))

    scored.sort(key=lambda item: (-item[0], -item[1].cua_quality, item[1].id))
    return [model for _, model in scored]


def search_models(
    query: str,
    catalog: Sequence[CatalogModel],
    installed: Sequence[InstalledModel] = (),
    allow_hf_search: bool = True,
    hf_client: httpx.Client | None = None,
) -> tuple[list[tuple[CatalogModel, str]], list[CatalogModel], str | None]:
    """Search curated catalog, installed models, and optionally HF GGUF repos.

    Returns ``(direct_matches_with_reason, similar_candidates, hf_note)``.
    """
    # Build combined local + curated search pool (avoiding duplicates of catalog entries)
    pool: list[CatalogModel] = list(catalog)
    pool_ids = {normalize_query(m.id) for m in pool}
    pool_repos = {m.hf_repo.lower() for m in pool if m.hf_repo}

    for inst in installed:
        if any(match_installed_to_catalog(m, [inst]) is not None for m in catalog):
            continue
        local_model = installed_to_catalog_model(inst)
        norm_id = normalize_query(local_model.id)
        repo_key = local_model.hf_repo.lower() if local_model.hf_repo else None
        if norm_id not in pool_ids and (not repo_key or repo_key not in pool_repos):
            pool.append(local_model)
            pool_ids.add(norm_id)
            if repo_key:
                pool_repos.add(repo_key)

    cleaned = query.strip()
    if not cleaned:
        all_direct = [(m, "Curated catalog") for m in pool]
        return (all_direct, [], None)

    norm_q = normalize_query(cleaned)
    q_tokens = _tokenize(cleaned)
    q_size_b = _extract_size_b(cleaned)

    raw_matches: list[tuple[float, CatalogModel, str]] = []
    for model in pool:
        hit = _score_direct_match(cleaned, norm_q, q_tokens, q_size_b, model)
        if hit is not None:
            raw_matches.append((hit[0], model, hit[1]))

    raw_matches.sort(key=lambda item: (-item[0], -item[1].cua_quality, item[1].id))

    direct_matches: list[tuple[CatalogModel, str]] = []
    seen_ids: set[str] = set()
    seen_repos: set[str] = set()

    for _, model, reason in raw_matches:
        norm_id = normalize_query(model.id)
        repo_key = model.hf_repo.lower() if model.hf_repo else None
        if norm_id in seen_ids or (repo_key and repo_key in seen_repos):
            continue
        direct_matches.append((model, reason))
        seen_ids.add(norm_id)
        if repo_key:
            seen_repos.add(repo_key)

    hf_note: str | None = None
    if allow_hf_search:
        hf_models, hf_note = search_huggingface_gguf(cleaned, client=hf_client)
        for hf_model in hf_models:
            norm_id = normalize_query(hf_model.id)
            repo_key = hf_model.hf_repo.lower() if hf_model.hf_repo else None
            if norm_id in seen_ids or (repo_key and repo_key in seen_repos):
                continue
            direct_matches.append((hf_model, "Hugging Face GGUF"))
            seen_ids.add(norm_id)
            if repo_key:
                seen_repos.add(repo_key)

    direct_only = [m for m, _ in direct_matches]
    similar_candidates = _rank_similar_candidates(
        direct_only,
        pool,
        q_tokens,
        seen_ids,
        seen_repos,
    )
    return (direct_matches, similar_candidates, hf_note)
