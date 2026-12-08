"""Discovery of already-installed local models across Ollama, Kantan, GGUF caches, and endpoints."""

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from kantan.inference.gguf_meta import (
    parse_params_from_name,
    parse_quant_from_name,
    read_gguf_metadata,
)
from kantan.inference.models import GGUFMetadata, InstalledModel, LocalSourceKind, RuntimeInfo

OLLAMA_API_URL = "http://127.0.0.1:11434"
OLLAMA_OPENAI_URL = "http://127.0.0.1:11434/v1"
LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1"
LM_STUDIO_URL = "http://127.0.0.1:1234/v1"

_LOCAL_CONNECT_TIMEOUT_S = 0.25
_LOCAL_READ_TIMEOUT_S = 1.0
_NETWORK_TIMEOUT_S = 1.5
_MAX_SCAN_DEPTH = 4
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
_HF_SKIP_SUBDIRS = frozenset({"blobs", ".locks", "refs", ".no_exist"})

_VISION_HINT_KEYWORDS = (
    "clip",
    "mllama",
    "vl",
    "vision",
    "gemma3",
    "gemma-3",
    "llava",
    "minicpm",
    "pixtral",
    "internvl",
    "tars",
)

_VLM_ARCHITECTURES = frozenset(
    {
        "qwen2vl",
        "qwen25vl",
        "qwen2_vl",
        "qwen3vl",
        "mllama",
        "llava",
        "minicpmv",
        "pixtral",
        "internvl",
        "gemma3",
        "paligemma",
        "idefics3",
        "smolvlm",
        "internvl2",
    }
)

_SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$",
    re.IGNORECASE,
)
_SIZE_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?[bm]$", re.IGNORECASE)
_GENERIC_MMPROJ_TOKENS = frozenset({"mmproj", "model", "projector", "vision", "clip"})
_MMPROJ_PRECISION_PRIORITY = {
    "BF16": 5,
    "F16": 4,
    "Q8_0": 3,
    "F32": 2,
}

_SOURCE_PRIORITY = {
    LocalSourceKind.KANTAN: 0,
    LocalSourceKind.OLLAMA: 1,
    LocalSourceKind.LLAMA_CPP: 2,
    LocalSourceKind.LM_STUDIO: 3,
    LocalSourceKind.HF_CACHE: 4,
    LocalSourceKind.CUSTOM_DIR: 5,
    LocalSourceKind.RUNNING_ENDPOINT: 6,
}


def _safe_home() -> Path | None:
    """Return Path.home() safely without raising on restricted environments."""
    try:
        return Path.home()
    except (OSError, RuntimeError):
        return None


def _safe_expanduser(path: Path) -> Path:
    """Expand `~` safely, returning the original path on error."""
    try:
        return path.expanduser()
    except (OSError, RuntimeError):
        return path


def _safe_is_dir(path: Path) -> bool:
    """Return True if path is an existing directory, False on OSError."""
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    """Return True if path is an existing file, False on OSError."""
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_stat_size(path: Path) -> int:
    """Return file size in bytes, or 0 on OSError."""
    try:
        return int(path.stat().st_size)
    except OSError:
        return 0


def _normalize_path_key(path_str: str) -> str:
    """Build a normalized deduplication key for a filesystem path."""
    try:
        resolved = str(Path(path_str).resolve())
    except OSError:
        resolved = path_str
    return os.path.normcase(os.path.normpath(resolved))


def _strip_sha256_prefix(digest: str | None) -> str | None:
    """Strip an optional leading `sha256:` prefix from a digest string."""
    if not digest or not isinstance(digest, str):
        return None
    cleaned = digest.strip()
    if cleaned.lower().startswith("sha256:"):
        cleaned = cleaned[7:]
    return cleaned or None


def _has_vision_hint(*values: str | None) -> bool:
    """Return True if any hint string matches a known VLM / vision projector indicator."""
    for value in values:
        if not value:
            continue
        lower = value.lower()
        if any(keyword in lower for keyword in _VISION_HINT_KEYWORDS):
            return True
    return False


def _is_vlm_architecture(arch: str | None) -> bool:
    """Return True if a GGUF general.architecture value denotes a known VLM architecture."""
    if not arch:
        return False
    lower = arch.lower()
    if lower in _VLM_ARCHITECTURES:
        return True
    return "vl" in lower or "vision" in lower


def _discover_ollama_http(client: httpx.Client) -> tuple[bool, list[InstalledModel]]:
    """Query Ollama's local HTTP API (/api/tags and /api/ps) for installed models."""
    try:
        tags_resp = client.get(f"{OLLAMA_API_URL}/api/tags")
        tags_resp.raise_for_status()
        tags_payload = tags_resp.json()
    except (httpx.HTTPError, OSError, ValueError):
        return False, []

    running_names: set[str] = set()
    running_digests: set[str] = set()
    try:
        ps_resp = client.get(f"{OLLAMA_API_URL}/api/ps")
        ps_resp.raise_for_status()
        ps_payload = ps_resp.json()
        if isinstance(ps_payload, dict) and isinstance(ps_payload.get("models"), list):
            for entry in ps_payload["models"]:
                if not isinstance(entry, dict):
                    continue
                for key in ("name", "model"):
                    val = entry.get(key)
                    if isinstance(val, str) and val.strip():
                        running_names.add(val.strip().lower())
                digest = _strip_sha256_prefix(entry.get("digest"))
                if digest:
                    running_digests.add(digest.lower())
    except (httpx.HTTPError, OSError, ValueError):
        pass

    results: list[InstalledModel] = []
    raw_models = tags_payload.get("models", []) if isinstance(tags_payload, dict) else []
    if not isinstance(raw_models, list):
        return True, results

    for item in raw_models:
        if not isinstance(item, dict):
            continue
        tag = str(item.get("name") or item.get("model") or "").strip()
        if not tag:
            continue

        details = item.get("details") if isinstance(item.get("details"), dict) else {}
        family = details.get("family") if isinstance(details.get("family"), str) else None
        raw_families = details.get("families")
        families: list[str] = (
            [str(f) for f in raw_families if isinstance(f, str)]
            if isinstance(raw_families, list)
            else []
        )
        param_size_str = str(details.get("parameter_size") or "")
        quant_raw = details.get("quantization_level")
        quant = (
            str(quant_raw).strip()
            if isinstance(quant_raw, str) and quant_raw.strip()
            else parse_quant_from_name(tag)
        )
        params_b = parse_params_from_name(param_size_str) or parse_params_from_name(tag)
        digest = _strip_sha256_prefix(item.get("digest"))
        size_bytes = int(item.get("size") or 0)

        tag_lower = tag.lower()
        is_loaded = tag_lower in running_names or (
            digest is not None and digest.lower() in running_digests
        )
        has_vision = _has_vision_hint(tag, family, *families)

        results.append(
            InstalledModel(
                id=f"ollama:{tag}",
                display_name=tag,
                backend="ollama",
                source=LocalSourceKind.OLLAMA,
                ollama_tag=tag,
                endpoint_url=OLLAMA_OPENAI_URL,
                model_api_id=tag,
                quantization=quant,
                params_b=params_b,
                size_bytes=max(0, size_bytes),
                has_vision=has_vision,
                is_running=is_loaded,
                in_vram=is_loaded,
                sha256=digest,
                family=family or (families[0] if families else None),
            )
        )

    return True, results


def _ollama_tag_from_manifest_relpath(rel_parts: tuple[str, ...]) -> str:
    """Convert Ollama manifest relative path segments into an Ollama model:tag string."""
    if len(rel_parts) >= 4:
        registry, namespace, model, tag = rel_parts[-4], rel_parts[-3], rel_parts[-2], rel_parts[-1]
        if registry == "registry.ollama.ai" and namespace == "library":
            return f"{model}:{tag}"
        if registry == "registry.ollama.ai":
            return f"{namespace}/{model}:{tag}"
        return f"{registry}/{namespace}/{model}:{tag}"
    if len(rel_parts) == 3:
        namespace, model, tag = rel_parts
        if namespace == "library":
            return f"{model}:{tag}"
        return f"{namespace}/{model}:{tag}"
    if len(rel_parts) == 2:
        return f"{rel_parts[0]}:{rel_parts[1]}"
    return rel_parts[-1] if rel_parts else "unknown"


def _ollama_manifests_root() -> Path | None:
    """Resolve Ollama's offline manifests directory from $OLLAMA_MODELS or ~/.ollama."""
    env_dir = os.environ.get("OLLAMA_MODELS", "").strip()
    if env_dir:
        return _safe_expanduser(Path(env_dir)) / "manifests"
    home = _safe_home()
    if home is None:
        return None
    return home / ".ollama" / "models" / "manifests"


def _discover_ollama_manifests() -> list[InstalledModel]:
    """Scan Ollama manifest JSON files on disk when the Ollama HTTP daemon is unreachable."""
    manifests_root = _ollama_manifests_root()
    if manifests_root is None or not _safe_is_dir(manifests_root):
        return []

    results: list[InstalledModel] = []
    stack: list[tuple[Path, int]] = [(manifests_root, 0)]
    while stack:
        current_dir, depth = stack.pop()
        try:
            with os.scandir(current_dir) as it:
                entries = list(it)
        except OSError:
            continue

        for entry in entries:
            entry_path = Path(entry.path)
            try:
                if entry.is_dir(follow_symlinks=False):
                    if depth < 6:
                        stack.append((entry_path, depth + 1))
                    continue
                if not entry.is_file(follow_symlinks=True):
                    continue
            except OSError:
                continue

            try:
                raw_text = entry_path.read_text(encoding="utf-8", errors="replace")
                payload = json.loads(raw_text)
            except (OSError, ValueError):
                continue

            if not isinstance(payload, dict):
                continue
            layers = payload.get("layers")
            if not isinstance(layers, list):
                continue

            try:
                rel_parts = entry_path.relative_to(manifests_root).parts
            except ValueError:
                rel_parts = (entry_path.name,)
            tag = _ollama_tag_from_manifest_relpath(rel_parts)

            model_size = 0
            fallback_size = 0
            projector_size = 0
            model_digest: str | None = None
            has_projector_layer = False

            for layer in layers:
                if not isinstance(layer, dict):
                    continue
                media_type = str(layer.get("mediaType") or "").lower()
                layer_size = int(layer.get("size") or 0)
                layer_digest = _strip_sha256_prefix(layer.get("digest"))

                if "projector" in media_type or "vision" in media_type or "clip" in media_type:
                    has_projector_layer = True
                    projector_size += max(0, layer_size)
                elif "image.model" in media_type or media_type.endswith(".model"):
                    model_size += max(0, layer_size)
                    if model_digest is None and layer_digest:
                        model_digest = layer_digest
                else:
                    fallback_size += max(0, layer_size)

            size_bytes = model_size if model_size > 0 else fallback_size
            has_vision = has_projector_layer or _has_vision_hint(tag)

            results.append(
                InstalledModel(
                    id=f"ollama:{tag}",
                    display_name=tag,
                    backend="ollama",
                    source=LocalSourceKind.OLLAMA,
                    ollama_tag=tag,
                    endpoint_url=OLLAMA_OPENAI_URL,
                    model_api_id=tag,
                    quantization=parse_quant_from_name(tag),
                    params_b=parse_params_from_name(tag),
                    size_bytes=size_bytes,
                    mmproj_size_bytes=projector_size,
                    has_vision=has_vision,
                    is_running=False,
                    in_vram=False,
                    sha256=model_digest,
                )
            )

    return results


def _parse_human_size_bytes(number_str: str, unit_str: str) -> int:
    """Convert CLI human-readable sizes like '5.9 GB' or '720 MB' to bytes."""
    try:
        val = float(number_str)
    except ValueError:
        return 0
    unit = unit_str.upper()
    multipliers = {
        "B": 1,
        "KB": 1024,
        "KIB": 1024,
        "MB": 1024**2,
        "MIB": 1024**2,
        "GB": 1024**3,
        "GIB": 1024**3,
        "TB": 1024**4,
        "TIB": 1024**4,
    }
    return int(val * multipliers.get(unit, 1))


def _discover_ollama_cli_list() -> list[InstalledModel]:
    """Fallback to `ollama list` CLI output when API and manifest scan find nothing."""
    try:
        exe = shutil.which("ollama")
    except OSError:
        exe = None
    if not exe:
        return []

    try:
        completed = subprocess.run(
            [exe, "list"],
            capture_output=True,
            text=True,
            timeout=2.0,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return []

    if completed.returncode != 0 or not completed.stdout:
        return []

    results: list[InstalledModel] = []
    lines = completed.stdout.splitlines()
    for line in lines[1:]:
        parts = line.split()
        if len(parts) < 4:
            continue
        tag = parts[0].strip()
        digest = parts[1].strip() or None
        size_bytes = _parse_human_size_bytes(parts[2], parts[3])
        if not tag:
            continue
        results.append(
            InstalledModel(
                id=f"ollama:{tag}",
                display_name=tag,
                backend="ollama",
                source=LocalSourceKind.OLLAMA,
                ollama_tag=tag,
                endpoint_url=OLLAMA_OPENAI_URL,
                model_api_id=tag,
                quantization=parse_quant_from_name(tag),
                params_b=parse_params_from_name(tag),
                size_bytes=max(0, size_bytes),
                has_vision=_has_vision_hint(tag),
                is_running=False,
                in_vram=False,
                sha256=digest,
            )
        )
    return results


def _resolve_manifest_path(base_dir: Path, raw_path: Any) -> Path | None:
    """Resolve an absolute or manifest-relative file path safely."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    candidate = _safe_expanduser(Path(raw_path.strip()))
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate


def _discover_kantan_managed(models_dir: Path | None) -> list[InstalledModel]:
    """Scan Kantan's managed model store (`models_dir/*/manifest.json`)."""
    if models_dir is not None:
        root = _safe_expanduser(models_dir)
    else:
        home = _safe_home()
        if home is None:
            return []
        root = home / ".kantan" / "models"

    if not _safe_is_dir(root):
        return []

    results: list[InstalledModel] = []
    try:
        with os.scandir(root) as it:
            subdirs = list(it)
    except OSError:
        return []

    for entry in subdirs:
        try:
            if not entry.is_dir(follow_symlinks=True):
                continue
        except OSError:
            continue

        model_dir = Path(entry.path)
        manifest_path = model_dir / "manifest.json"
        if not _safe_is_file(manifest_path):
            continue

        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue

        gguf_file = _resolve_manifest_path(
            model_dir,
            data.get("gguf_path") or data.get("model_path") or data.get("gguf_filename"),
        )
        if gguf_file is None or not _safe_is_file(gguf_file):
            continue

        mmproj_file = _resolve_manifest_path(
            model_dir,
            data.get("mmproj_path") or data.get("mmproj_filename"),
        )
        if mmproj_file is not None and not _safe_is_file(mmproj_file):
            mmproj_file = None

        meta = read_gguf_metadata(gguf_file)
        model_id = str(data.get("model_id") or data.get("id") or f"kantan:{model_dir.name}").strip()
        display_name = str(
            data.get("display_name") or data.get("name") or meta.name or gguf_file.stem
        ).strip()

        quant_raw = data.get("quantization") or data.get("quant")
        quantization = (
            str(quant_raw).strip()
            if isinstance(quant_raw, str) and quant_raw.strip()
            else meta.quantization or parse_quant_from_name(gguf_file.name)
        )

        params_raw = data.get("params_b")
        params_b: float | None = None
        if isinstance(params_raw, (int, float)) and params_raw > 0:
            params_b = float(params_raw)
        if params_b is None:
            params_b = (
                parse_params_from_name(meta.size_label or "")
                or parse_params_from_name(display_name)
                or parse_params_from_name(gguf_file.name)
            )

        size_bytes = (
            int(data["size_bytes"])
            if isinstance(data.get("size_bytes"), int) and data["size_bytes"] > 0
            else (meta.size_bytes or _safe_stat_size(gguf_file))
        )
        mmproj_size_bytes = 0
        if mmproj_file is not None:
            raw_mm_size = data.get("mmproj_size_bytes")
            mmproj_size_bytes = (
                int(raw_mm_size)
                if isinstance(raw_mm_size, int) and raw_mm_size > 0
                else _safe_stat_size(mmproj_file)
            )

        if isinstance(data.get("has_vision"), bool):
            has_vision = data["has_vision"]
        else:
            has_vision = bool(mmproj_file) or _is_vlm_architecture(meta.architecture)

        ctx_raw = data.get("context_length")
        context_length = (
            int(ctx_raw) if isinstance(ctx_raw, int) and ctx_raw > 0 else meta.context_length
        )

        sha256 = _strip_sha256_prefix(data.get("sha256") or data.get("gguf_sha256"))
        hf_repo = str(data["hf_repo"]).strip() if isinstance(data.get("hf_repo"), str) else None
        family = (
            str(data["family"]).strip()
            if isinstance(data.get("family"), str) and data["family"].strip()
            else meta.architecture
        )

        results.append(
            InstalledModel(
                id=model_id,
                display_name=display_name,
                backend="gguf",
                source=LocalSourceKind.KANTAN,
                gguf_path=str(gguf_file),
                mmproj_path=str(mmproj_file) if mmproj_file else None,
                quantization=quantization,
                params_b=params_b,
                size_bytes=max(0, size_bytes),
                mmproj_size_bytes=max(0, mmproj_size_bytes),
                has_vision=has_vision,
                is_running=False,
                in_vram=False,
                sha256=sha256,
                hf_repo=hf_repo,
                family=family,
                context_length=context_length,
            )
        )

    return results


def _well_known_gguf_dirs(extra_dirs: Sequence[Path]) -> list[tuple[Path, LocalSourceKind]]:
    """Build the ordered list of read-only GGUF search directories for the current OS."""
    dirs: list[tuple[Path, LocalSourceKind]] = []
    home = _safe_home()

    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            dirs.append((Path(local_app_data) / "llama.cpp", LocalSourceKind.LLAMA_CPP))
        elif home is not None:
            dirs.append((home / "AppData" / "Local" / "llama.cpp", LocalSourceKind.LLAMA_CPP))
    elif home is not None:
        dirs.append((home / ".cache" / "llama.cpp", LocalSourceKind.LLAMA_CPP))

    if home is not None:
        dirs.append((home / ".lmstudio" / "models", LocalSourceKind.LM_STUDIO))
        dirs.append((home / ".cache" / "lm-studio" / "models", LocalSourceKind.LM_STUDIO))

    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        dirs.append((_safe_expanduser(Path(hf_home)) / "hub", LocalSourceKind.HF_CACHE))
    elif home is not None:
        dirs.append((home / ".cache" / "huggingface" / "hub", LocalSourceKind.HF_CACHE))

    for extra in extra_dirs:
        dirs.append((_safe_expanduser(Path(extra)), LocalSourceKind.CUSTOM_DIR))

    return dirs


def _stem_tokens(name: str, quant: str | None = None) -> list[str]:
    """Tokenize a GGUF stem for sibling mmproj prefix/stem matching."""
    cleaned = name
    if cleaned.lower().endswith(".gguf"):
        cleaned = cleaned[:-5]
    if quant:
        cleaned = re.sub(re.escape(quant), "", cleaned, flags=re.IGNORECASE)
    raw_tokens = [tok.lower() for tok in re.split(r"[-_.\s]+", cleaned) if tok]
    return [tok for tok in raw_tokens if tok not in _GENERIC_MMPROJ_TOKENS]


def _select_sibling_mmproj(
    model_file: Path,
    model_meta: GGUFMetadata,
    mmproj_entries: list[tuple[Path, GGUFMetadata]],
) -> tuple[Path, GGUFMetadata] | None:
    """Pair a model GGUF with its matching sibling mmproj file in the same directory."""
    if not mmproj_entries:
        return None
    if len(mmproj_entries) == 1:
        return mmproj_entries[0]

    model_tokens = _stem_tokens(model_file.name, model_meta.quantization)
    model_non_size_tokens = {tok for tok in model_tokens if not _SIZE_TOKEN_RE.match(tok)}
    model_base = (model_meta.basename or "").strip().lower()

    best_specific: tuple[tuple[int, int, int, int], tuple[Path, GGUFMetadata]] | None = None
    generic_candidates: list[tuple[int, tuple[Path, GGUFMetadata]]] = []

    for mm_file, mm_meta in mmproj_entries:
        mm_tokens = _stem_tokens(mm_file.name, mm_meta.quantization)
        mm_non_size_tokens = {tok for tok in mm_tokens if not _SIZE_TOKEN_RE.match(tok)}
        mm_base = (mm_meta.basename or "").strip().lower()
        prec_score = _MMPROJ_PRECISION_PRIORITY.get((mm_meta.quantization or "").upper(), 0)

        if not mm_tokens and not mm_base:
            generic_candidates.append((prec_score, (mm_file, mm_meta)))
            continue

        basename_match = 1 if (model_base and mm_base and model_base == mm_base) else 0

        prefix_match = 0
        for tok_a, tok_b in zip(model_tokens, mm_tokens):
            if tok_a == tok_b:
                prefix_match += 1
            else:
                break

        overlap = len(model_non_size_tokens & mm_non_size_tokens)
        if basename_match > 0 or prefix_match > 0 or overlap > 0:
            score = (basename_match, prefix_match, overlap, prec_score)
            if best_specific is None or score > best_specific[0]:
                best_specific = (score, (mm_file, mm_meta))

    if best_specific is not None:
        return best_specific[1]

    if generic_candidates:
        generic_candidates.sort(key=lambda item: item[0], reverse=True)
        return generic_candidates[0][1]

    return None


def _infer_hf_repo_from_path(path: Path) -> str | None:
    """Extract `org/repo` from a Hugging Face hub cache path (`models--org--repo`)."""
    for part in path.parts:
        if part.startswith("models--"):
            segments = part.split("--")[1:]
            if len(segments) >= 2:
                return f"{segments[0]}/{'--'.join(segments[1:])}"
    return None


def _scan_gguf_directory(root: Path, source: LocalSourceKind) -> list[InstalledModel]:
    """Walk `root` up to _MAX_SCAN_DEPTH and discover GGUF models with sibling mmproj pairing."""
    if not _safe_is_dir(root):
        return []

    dir_ggufs: dict[Path, list[Path]] = {}
    stack: list[tuple[Path, int]] = [(root, 0)]
    visited_dirs: set[str] = set()

    while stack:
        current_dir, depth = stack.pop()
        dir_key = _normalize_path_key(str(current_dir))
        if dir_key in visited_dirs:
            continue
        visited_dirs.add(dir_key)

        try:
            with os.scandir(current_dir) as it:
                entries = list(it)
        except OSError:
            continue

        found_files: list[Path] = []
        for entry in entries:
            name_lower = entry.name.lower()
            entry_path = Path(entry.path)
            try:
                if entry.is_dir(follow_symlinks=False):
                    if source == LocalSourceKind.HF_CACHE and name_lower in _HF_SKIP_SUBDIRS:
                        continue
                    if depth < _MAX_SCAN_DEPTH:
                        stack.append((entry_path, depth + 1))
                    continue
                if name_lower.endswith(".part") or ".part." in name_lower:
                    continue
                if not name_lower.endswith(".gguf"):
                    continue
                if not entry.is_file(follow_symlinks=True):
                    continue
                found_files.append(entry_path)
            except OSError:
                continue

        if found_files:
            dir_ggufs[current_dir] = sorted(found_files, key=lambda p: p.name.lower())

    results: list[InstalledModel] = []
    for folder, files in dir_ggufs.items():
        # Consolidate multi-part GGUF shards (`-00001-of-0000N.gguf`)
        shard_groups: dict[str, list[tuple[int, Path]]] = {}
        standalone_files: list[Path] = []
        for fpath in files:
            shard_match = _SHARD_RE.match(fpath.name)
            if shard_match:
                prefix = shard_match.group("prefix").lower()
                part_num = int(shard_match.group("part"))
                shard_groups.setdefault(prefix, []).append((part_num, fpath))
            else:
                standalone_files.append(fpath)

        shard_extra_sizes: dict[Path, int] = {}
        primary_files: list[Path] = list(standalone_files)
        for group in shard_groups.values():
            group.sort(key=lambda item: item[0])
            primary_path = group[0][1]
            primary_files.append(primary_path)
            extra_bytes = sum(_safe_stat_size(p) for _, p in group[1:])
            if extra_bytes > 0:
                shard_extra_sizes[primary_path] = extra_bytes

        mmproj_entries: list[tuple[Path, GGUFMetadata]] = []
        model_entries: list[tuple[Path, GGUFMetadata]] = []
        if len(primary_files) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(primary_files))) as pool:
                metas = list(pool.map(read_gguf_metadata, primary_files))
        else:
            metas = [read_gguf_metadata(fpath) for fpath in primary_files]

        for fpath, meta in zip(primary_files, metas):
            if meta.is_mmproj:
                mmproj_entries.append((fpath, meta))
            else:
                model_entries.append((fpath, meta))

        for model_file, model_meta in model_entries:
            paired = _select_sibling_mmproj(model_file, model_meta, mmproj_entries)
            mmproj_path = str(paired[0]) if paired else None
            mmproj_size = paired[1].size_bytes if paired else 0

            display_name = model_meta.name or model_file.stem
            params_b = (
                parse_params_from_name(model_meta.size_label or "")
                or parse_params_from_name(model_meta.name or "")
                or parse_params_from_name(model_file.name)
                or parse_params_from_name(folder.name)
            )
            has_vision = bool(mmproj_path) or _is_vlm_architecture(model_meta.architecture)
            hf_repo = (
                _infer_hf_repo_from_path(model_file)
                if source == LocalSourceKind.HF_CACHE
                else None
            )
            total_model_bytes = model_meta.size_bytes + shard_extra_sizes.get(model_file, 0)

            results.append(
                InstalledModel(
                    id=f"{source.value}:{model_file.stem}",
                    display_name=display_name,
                    backend="gguf",
                    source=source,
                    gguf_path=str(model_file),
                    mmproj_path=mmproj_path,
                    quantization=model_meta.quantization or parse_quant_from_name(model_file.name),
                    params_b=params_b,
                    size_bytes=max(0, total_model_bytes),
                    mmproj_size_bytes=max(0, mmproj_size),
                    has_vision=has_vision,
                    is_running=False,
                    in_vram=False,
                    hf_repo=hf_repo,
                    family=model_meta.architecture,
                    context_length=model_meta.context_length,
                )
            )

    return results


def _normalize_endpoint_url(url: str) -> str:
    """Normalize an HTTP endpoint base URL for comparison."""
    cleaned = url.strip().rstrip("/")
    try:
        parsed = urlparse(cleaned)
        host = (parsed.hostname or "").lower()
        if host == "localhost":
            host = "127.0.0.1"
        port = f":{parsed.port}" if parsed.port else ""
        return f"{parsed.scheme.lower()}://{host}{port}{parsed.path.rstrip('/')}".lower()
    except ValueError:
        return cleaned.lower()


def _is_ollama_endpoint(url: str) -> bool:
    """Return True if URL points to Ollama's local port 11434."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    return (parsed.hostname or "").lower() in _LOCAL_HOSTS and parsed.port == 11434


def _endpoint_matches_installed(model_id: str, installed: InstalledModel) -> bool:
    """Check whether a running endpoint's model ID matches an already-discovered InstalledModel."""
    mid = model_id.strip()
    if not mid:
        return False
    mid_lower = mid.lower()

    if installed.ollama_tag and mid_lower == installed.ollama_tag.lower():
        return True
    if installed.model_api_id and mid_lower == installed.model_api_id.lower():
        return True
    if mid_lower == installed.display_name.lower() or mid_lower == installed.id.lower():
        return True

    if installed.gguf_path:
        if _normalize_path_key(mid) == _normalize_path_key(installed.gguf_path):
            return True
        gguf_p = Path(installed.gguf_path)
        mid_p = Path(mid)
        if mid_p.name and mid_p.name.lower() == gguf_p.name.lower():
            return True
        if mid_p.stem and mid_p.stem.lower() == gguf_p.stem.lower():
            return True

    return False


def _timeout_for_endpoint(url: str) -> httpx.Timeout:
    """Use a fast connect timeout on loopback hosts to avoid Windows TCP retry stalls."""
    try:
        host = (urlparse(url.strip()).hostname or "").lower()
    except ValueError:
        host = ""
    if host in _LOCAL_HOSTS:
        return httpx.Timeout(
            connect=_LOCAL_CONNECT_TIMEOUT_S,
            read=_LOCAL_READ_TIMEOUT_S,
            write=0.5,
            pool=0.5,
        )
    return httpx.Timeout(_NETWORK_TIMEOUT_S)


def _probe_openai_endpoints(
    discovered: list[InstalledModel],
    base_url: str | None,
    ollama_http_ok: bool,
    known_runtimes: Mapping[str, RuntimeInfo] | None = None,
) -> list[InstalledModel]:
    """Probe running OpenAI-compatible servers concurrently, skipping known-stopped ports."""
    endpoints: list[str] = []
    seen_norm: set[str] = set()

    def _add_if_needed(url: str, runtime_key: str | None = None) -> None:
        norm = _normalize_endpoint_url(url)
        if norm in seen_norm:
            return
        if known_runtimes is not None and runtime_key is not None:
            rt = known_runtimes.get(runtime_key)
            if rt is not None and not rt.running:
                seen_norm.add(norm)
                return
        seen_norm.add(norm)
        endpoints.append(url)

    _add_if_needed(LLAMA_SERVER_URL, "llama_server")
    _add_if_needed(LM_STUDIO_URL, "lm_studio")

    if base_url and base_url.strip():
        cleaned = base_url.strip().rstrip("/")
        if not (ollama_http_ok and _is_ollama_endpoint(cleaned)):
            _add_if_needed(cleaned, "custom")

    if not endpoints:
        return []

    def _fetch_models(ep_base: str) -> tuple[str, list[dict[str, Any]]]:
        try:
            with httpx.Client(timeout=_timeout_for_endpoint(ep_base)) as client:
                resp = client.get(f"{ep_base.rstrip('/')}/models")
                resp.raise_for_status()
                payload = resp.json()
        except (httpx.HTTPError, OSError, ValueError):
            return ep_base, []
        if not isinstance(payload, dict):
            return ep_base, []
        entries = payload.get("data")
        if not isinstance(entries, list):
            entries = payload.get("models")
        if not isinstance(entries, list):
            return ep_base, []
        return ep_base, [item for item in entries if isinstance(item, dict)]

    added: list[InstalledModel] = []
    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        results = list(pool.map(_fetch_models, endpoints))

    for ep_base, entries in results:
        for item in entries:
            raw_id = item.get("id") or item.get("model") or item.get("name")
            if not isinstance(raw_id, str) or not raw_id.strip():
                continue
            model_id = raw_id.strip()

            matched = False
            for existing in discovered:
                if _endpoint_matches_installed(model_id, existing):
                    existing.is_running = True
                    if not existing.endpoint_url:
                        existing.endpoint_url = ep_base
                    if not existing.model_api_id:
                        existing.model_api_id = model_id
                    matched = True

            if not matched:
                added.append(
                    InstalledModel(
                        id=f"endpoint:{ep_base}:{model_id}",
                        display_name=model_id,
                        backend="endpoint",
                        source=LocalSourceKind.RUNNING_ENDPOINT,
                        endpoint_url=ep_base,
                        model_api_id=model_id,
                        quantization=parse_quant_from_name(model_id),
                        params_b=parse_params_from_name(model_id),
                        has_vision=_has_vision_hint(model_id),
                        is_running=True,
                        in_vram=False,
                    )
                )

    return added


def _deduplicate_models(models: list[InstalledModel]) -> list[InstalledModel]:
    """Deduplicate InstalledModel entries cleanly by resolved gguf_path, ollama_tag, and id."""
    deduped: list[InstalledModel] = []
    by_path: dict[str, InstalledModel] = {}
    by_tag: dict[str, InstalledModel] = {}
    by_id: dict[str, InstalledModel] = {}

    for model in models:
        existing: InstalledModel | None = None

        path_key = _normalize_path_key(model.gguf_path) if model.gguf_path else None
        tag_key = model.ollama_tag.strip().lower() if model.ollama_tag else None
        id_key = model.id.strip().lower()

        if path_key and path_key in by_path:
            existing = by_path[path_key]
        elif tag_key and tag_key in by_tag:
            existing = by_tag[tag_key]
        elif id_key in by_id:
            # Distinct GGUF paths sharing a stem get disambiguated rather than dropped.
            if path_key and by_id[id_key].gguf_path:
                parent_hint = Path(model.gguf_path or "").parent.name
                model = model.model_copy(update={"id": f"{model.id}@{parent_hint}"})
                id_key = model.id.strip().lower()
                if id_key in by_id:
                    existing = by_id[id_key]
            else:
                existing = by_id[id_key]

        if existing is not None:
            if model.is_running:
                existing.is_running = True
            if model.in_vram:
                existing.in_vram = True
            if not existing.mmproj_path and model.mmproj_path:
                existing.mmproj_path = model.mmproj_path
                existing.mmproj_size_bytes = model.mmproj_size_bytes
                existing.has_vision = True
            continue

        deduped.append(model)
        if path_key:
            by_path[path_key] = model
        if tag_key:
            by_tag[tag_key] = model
        by_id[id_key] = model

    deduped.sort(
        key=lambda m: (
            not m.is_running,
            _SOURCE_PRIORITY.get(m.source, 99),
            m.display_name.lower(),
            m.id.lower(),
        )
    )
    return deduped


def discover_local_models(
    models_dir: Path | None = None,
    extra_dirs: Sequence[Path] = (),
    base_url: str | None = None,
    probe_network: bool = True,
    known_runtimes: Mapping[str, RuntimeInfo] | None = None,
) -> list[InstalledModel]:
    """Discover local models from Kantan store, Ollama, GGUF caches, and live endpoints."""
    discovered: list[InstalledModel] = []

    # 1. Kantan Managed Store first so rich manifest metadata wins deduplication
    discovered.extend(_discover_kantan_managed(models_dir))

    # 2. Ollama (skip HTTP probe if known_runtimes already confirmed Ollama is stopped)
    ollama_known_stopped = (
        known_runtimes is not None
        and "ollama" in known_runtimes
        and not known_runtimes["ollama"].running
    )
    ollama_http_ok = False
    if probe_network and not ollama_known_stopped:
        try:
            with httpx.Client(timeout=_timeout_for_endpoint(OLLAMA_API_URL)) as ollama_client:
                ollama_http_ok, ollama_models = _discover_ollama_http(ollama_client)
                discovered.extend(ollama_models)
        except (httpx.HTTPError, OSError):
            ollama_http_ok = False

    if not ollama_http_ok:
        discovered.extend(_discover_ollama_manifests())

    # 3. Well-known read-only GGUF directories + user extra_dirs
    for directory, source_kind in _well_known_gguf_dirs(extra_dirs):
        discovered.extend(_scan_gguf_directory(directory, source_kind))

    # Deduplicate local files before endpoint matching so running flags attach cleanly
    discovered = _deduplicate_models(discovered)

    # 4. Running OpenAI-compatible endpoints (skips ports known_runtimes already confirmed stopped)
    if probe_network:
        endpoint_models = _probe_openai_endpoints(
            discovered,
            base_url=base_url,
            ollama_http_ok=ollama_http_ok,
            known_runtimes=known_runtimes,
        )
        discovered.extend(endpoint_models)

    return _deduplicate_models(discovered)
