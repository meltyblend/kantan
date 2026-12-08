"""Named local model registry (`~/.kantan/model_registry.json`) for `/load <name>`."""

import os
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx
from pydantic import ValidationError

from kantan.inference.models import ModelRegistryData, RegisteredModel

RESERVED_MODEL_NAMES: frozenset[str] = frozenset(
    {"list", "help", "unload", "rename", "remove", "delete", "default", "all", "auto"}
)

_MODEL_NAME_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_SLUG_DISALLOWED_RE = re.compile(r"[^a-z0-9._-]+")
_SLUG_MULTI_DASH_RE = re.compile(r"-{2,}")
_SLUG_LEADING_NON_ALNUM_RE = re.compile(r"^[^a-z0-9]+")
_MAX_MODEL_NAME_LEN = 64
_OLLAMA_PROBE_TIMEOUT_S = 1.0
_MANIFEST_SCAN_MAX_DEPTH = 6


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def _normalize_path(path_str: str) -> str:
    """Return a normalized, case-folded path string for artifact deduplication."""
    try:
        resolved = str(Path(path_str).expanduser().resolve())
    except (OSError, RuntimeError):
        resolved = path_str
    return os.path.normcase(os.path.normpath(resolved))


def _slugify_fragment(raw: str) -> str:
    """Convert an arbitrary string into a lowercase slug fragment (may be empty)."""
    text = (raw or "").strip().lower()
    if not text:
        return ""
    slug = _SLUG_DISALLOWED_RE.sub("-", text)
    slug = _SLUG_MULTI_DASH_RE.sub("-", slug)
    slug = _SLUG_LEADING_NON_ALNUM_RE.sub("", slug)
    return slug.rstrip("._-")


def _join_with_limit(base: str, suffix: str) -> str:
    """Join `base` and `suffix` with `-`, trimming `base` to stay within 64 chars."""
    suffix = suffix[: _MAX_MODEL_NAME_LEN - 2].rstrip("._-")
    if not suffix:
        return base[:_MAX_MODEL_NAME_LEN].rstrip("._-") or "my-model"
    max_base = _MAX_MODEL_NAME_LEN - len(suffix) - 1
    trimmed = base[:max_base].rstrip("._-")
    if not trimmed:
        return f"m-{suffix}"[:_MAX_MODEL_NAME_LEN]
    return f"{trimmed}-{suffix}"


def validate_model_name(name: str) -> str:
    """Validate and clean a user-chosen model alias for Kantan's model registry.

    Raises `ValueError` with a clear user-facing message when invalid.
    """
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("Model name cannot be empty.")
    if len(cleaned) > _MAX_MODEL_NAME_LEN:
        raise ValueError(
            f"Model name '{cleaned}' is too long ({len(cleaned)} chars; max {_MAX_MODEL_NAME_LEN})."
        )
    if not _MODEL_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid model name '{cleaned}'. Use only letters, digits, '.', '_', or '-' "
            f"(must start with a letter or digit, max {_MAX_MODEL_NAME_LEN} chars)."
        )
    if cleaned.lower() in RESERVED_MODEL_NAMES:
        raise ValueError(
            f"'{cleaned}' is a reserved command name. Choose a different model name."
        )
    return cleaned


def slugify_default_name(raw: str) -> str:
    """Convert any model display name, id, or Ollama tag into a valid lowercase default name."""
    slug = _slugify_fragment(raw)[:_MAX_MODEL_NAME_LEN].rstrip("._-")
    if not slug:
        return "my-model"
    if slug in RESERVED_MODEL_NAMES:
        slug = _join_with_limit(slug, "model")
    try:
        return validate_model_name(slug)
    except ValueError:
        return "my-model"


def _ollama_tags_match(a: str, b: str) -> bool:
    """Compare two Ollama model tags case-insensitively, handling implicit `:latest`."""
    left = a.strip().lower()
    right = b.strip().lower()
    if not left or not right:
        return False
    if left == right:
        return True
    left_norm = left if ":" in left else f"{left}:latest"
    right_norm = right if ":" in right else f"{right}:latest"
    return left_norm == right_norm


def _ollama_tag_from_manifest_relpath(rel_parts: tuple[str, ...]) -> str:
    """Convert Ollama manifest relative path segments into an Ollama `model:tag` string."""
    if len(rel_parts) >= 4:
        registry, namespace, model, tag = (
            rel_parts[-4],
            rel_parts[-3],
            rel_parts[-2],
            rel_parts[-1],
        )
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
    return rel_parts[-1] if rel_parts else ""


def _resolve_ollama_manifests_root() -> tuple[Path | None, bool]:
    """Return `(manifests_root, permission_denied)` for `$OLLAMA_MODELS` or `~/.ollama`."""
    env_dir = os.environ.get("OLLAMA_MODELS", "").strip()
    if env_dir:
        try:
            return Path(env_dir).expanduser() / "manifests", False
        except PermissionError:
            return None, True
        except (OSError, RuntimeError):
            return Path(env_dir) / "manifests", False

    try:
        home = Path.home()
    except PermissionError:
        return None, True
    except (OSError, RuntimeError):
        return None, False
    return home / ".ollama" / "models" / "manifests", False


class ModelRegistry:
    """Persistent store of user-named models with strict case-insensitive uniqueness."""

    def __init__(self, path: Path | None = None) -> None:
        if path is not None:
            self._path = path
        else:
            try:
                self._path = Path.home() / ".kantan" / "model_registry.json"
            except (OSError, RuntimeError):
                self._path = Path(".kantan") / "model_registry.json"

    @property
    def path(self) -> Path:
        """Return the JSON file path backing this registry."""
        return self._path

    def load(self) -> ModelRegistryData:
        """Safely read registry JSON, returning an empty registry on missing/corrupt/unreadable."""
        try:
            if not self._path.is_file():
                return ModelRegistryData()
            raw = self._path.read_text(encoding="utf-8")
        except OSError:
            return ModelRegistryData()

        try:
            return ModelRegistryData.model_validate_json(raw)
        except (ValueError, ValidationError):
            return ModelRegistryData()

    def save(self, data: ModelRegistryData) -> Path:
        """Atomically persist registry data to disk using a temporary file and `os.replace()`."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        content = data.model_dump_json(indent=2) + "\n"
        tmp_path = self._path.with_name(f".{self._path.name}.tmp")
        try:
            tmp_path.write_text(content, encoding="utf-8")
            os.replace(tmp_path, self._path)
        except OSError:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return self._path

    def list_models(self) -> list[RegisteredModel]:
        """Return all registered models in stored order."""
        return self.load().models

    def get(self, name: str) -> RegisteredModel | None:
        """Return a registered model by name using case-insensitive lookup."""
        needle = name.strip().lower()
        if not needle:
            return None
        for model in self.load().models:
            if model.name.lower() == needle:
                return model
        return None

    def name_exists(self, name: str) -> bool:
        """Return True if a model with `name` (case-insensitive) is already registered."""
        return self.get(name) is not None

    def suggest_unique_name(self, base_name: str, quant: str | None = None) -> str:
        """Suggest a valid, unique lowercase name based on `base_name` and optional `quant`."""
        base = slugify_default_name(base_name)
        existing = {m.name.lower() for m in self.load().models}

        if base.lower() not in existing:
            return base

        if quant is not None and quant.strip():
            q_slug = _slugify_fragment(quant)
            if q_slug:
                candidate = _join_with_limit(base, q_slug)
                if (
                    candidate.lower() not in existing
                    and candidate.lower() not in RESERVED_MODEL_NAMES
                ):
                    return candidate

        counter = 2
        while True:
            candidate = _join_with_limit(base, str(counter))
            if candidate.lower() not in existing and candidate.lower() not in RESERVED_MODEL_NAMES:
                return candidate
            counter += 1

    def register(self, entry: RegisteredModel) -> RegisteredModel:
        """Validate, enforce strict case-insensitive uniqueness, and persist a registered model."""
        clean_name = validate_model_name(entry.name)
        data = self.load()

        for existing in data.models:
            if existing.name.lower() == clean_name.lower():
                raise ValueError(
                    f"A model named '{existing.name}' already exists "
                    f"({existing.display_name}). Choose a different name."
                )

        saved_entry = entry.model_copy(
            update={
                "name": clean_name,
                "created_at": entry.created_at or _utc_now_iso(),
            }
        )
        data.models.append(saved_entry)
        self.save(data)
        return saved_entry

    def rename(self, old_name: str, new_name: str) -> RegisteredModel:
        """Rename an existing registered model, updating `default_model` if needed."""
        data = self.load()
        old_needle = old_name.strip().lower()
        target: RegisteredModel | None = None
        for model in data.models:
            if model.name.lower() == old_needle:
                target = model
                break

        if target is None:
            raise KeyError(f"Model '{old_name}' is not registered.")

        clean_new = validate_model_name(new_name)
        if clean_new.lower() != target.name.lower():
            for existing in data.models:
                if existing.name.lower() == clean_new.lower():
                    raise ValueError(
                        f"A model named '{existing.name}' already exists "
                        f"({existing.display_name}). Choose a different name."
                    )

        previous_name = target.name
        target.name = clean_new
        if data.default_model is not None and data.default_model.lower() == previous_name.lower():
            data.default_model = clean_new

        self.save(data)
        return target

    def remove(self, name: str) -> bool:
        """Remove a registered model case-insensitively and clear `default_model` if it matched."""
        data = self.load()
        needle = name.strip().lower()
        if not needle:
            return False

        remaining = [m for m in data.models if m.name.lower() != needle]
        if len(remaining) == len(data.models):
            return False

        data.models = remaining
        if data.default_model is not None and data.default_model.lower() == needle:
            data.default_model = None

        self.save(data)
        return True

    def find_by_artifact(
        self,
        ollama_tag: str | None = None,
        gguf_path: str | None = None,
    ) -> RegisteredModel | None:
        """Find an existing registered model matching the given `ollama_tag` or `gguf_path`."""
        tag_needle = ollama_tag.strip().lower() if ollama_tag and ollama_tag.strip() else None
        path_needle = _normalize_path(gguf_path) if gguf_path and gguf_path.strip() else None
        if tag_needle is None and path_needle is None:
            return None

        for model in self.load().models:
            if tag_needle is not None and model.ollama_tag:
                if model.ollama_tag.strip().lower() == tag_needle:
                    return model
            if path_needle is not None and model.gguf_path:
                if _normalize_path(model.gguf_path) == path_needle:
                    return model
        return None

    def mark_loaded(self, name: str, set_default: bool = False) -> RegisteredModel | None:
        """Update `last_loaded_at` (and optionally `default_model`) for a registered model."""
        data = self.load()
        needle = name.strip().lower()
        if not needle:
            return None

        target: RegisteredModel | None = None
        for model in data.models:
            if model.name.lower() == needle:
                target = model
                break

        if target is None:
            return None

        target.last_loaded_at = _utc_now_iso()
        if set_default:
            data.default_model = target.name
        self.save(data)
        return target

    def get_default(self) -> RegisteredModel | None:
        """Return the registered model configured as `default_model`, if present."""
        data = self.load()
        if not data.default_model:
            return None
        needle = data.default_model.strip().lower()
        for model in data.models:
            if model.name.lower() == needle:
                return model
        return None

    def verify_artifact_exists(
        self,
        entry: RegisteredModel,
        probe_ollama: bool = True,
        ollama_url: str = "http://127.0.0.1:11434",
        http_client: httpx.Client | None = None,
    ) -> tuple[bool, str]:
        """Verify that the underlying local file or Ollama tag for `entry` still exists."""
        if entry.backend == "endpoint":
            return True, "External endpoint"

        if entry.backend == "gguf":
            return self._verify_gguf_artifact(entry)

        if entry.backend == "ollama":
            return self._verify_ollama_artifact(
                entry,
                probe_ollama=probe_ollama,
                ollama_url=ollama_url,
                http_client=http_client,
            )

        return False, f"Unknown backend '{entry.backend}'."

    @staticmethod
    def _verify_gguf_artifact(entry: RegisteredModel) -> tuple[bool, str]:
        """Verify GGUF model file (and optional mmproj projector file) exist on disk."""
        if not entry.gguf_path:
            return False, "No GGUF file path recorded for this model."

        gguf_file = Path(entry.gguf_path)
        try:
            gguf_ok = gguf_file.is_file()
        except OSError as exc:
            return False, f"Cannot access GGUF file '{entry.gguf_path}': {exc}"
        if not gguf_ok:
            return False, f"GGUF file not found: {entry.gguf_path}"

        if entry.mmproj_path:
            mmproj_file = Path(entry.mmproj_path)
            try:
                mmproj_ok = mmproj_file.is_file()
            except OSError as exc:
                return False, f"Cannot access mmproj file '{entry.mmproj_path}': {exc}"
            if not mmproj_ok:
                return False, f"Vision projector (mmproj) file not found: {entry.mmproj_path}"
            return True, f"GGUF and mmproj files present ({gguf_file.name}, {mmproj_file.name})"

        return True, f"GGUF file present ({gguf_file.name})"

    @staticmethod
    def _verify_ollama_artifact(
        entry: RegisteredModel,
        *,
        probe_ollama: bool,
        ollama_url: str,
        http_client: httpx.Client | None,
    ) -> tuple[bool, str]:
        """Verify an Ollama model tag via `/api/tags` with offline manifest fallback."""
        if not entry.ollama_tag or not entry.ollama_tag.strip():
            return False, "No Ollama tag recorded for this model."

        target_tag = entry.ollama_tag.strip()

        if probe_ollama:
            tags_url = f"{ollama_url.rstrip('/')}/api/tags"
            owns_client = http_client is None
            client = http_client or httpx.Client(timeout=_OLLAMA_PROBE_TIMEOUT_S)
            try:
                resp = client.get(tags_url, timeout=_OLLAMA_PROBE_TIMEOUT_S)
                resp.raise_for_status()
                payload = resp.json()
                raw_models = payload.get("models", []) if isinstance(payload, dict) else []
                if isinstance(raw_models, list):
                    for item in raw_models:
                        if not isinstance(item, dict):
                            continue
                        for key in ("name", "model"):
                            candidate = item.get(key)
                            if isinstance(candidate, str) and _ollama_tags_match(
                                candidate, target_tag
                            ):
                                return (
                                    True,
                                    f"Ollama model '{target_tag}' is available via Ollama API.",
                                )
                return False, f"Ollama model '{target_tag}' not found in local Ollama daemon."
            except (httpx.HTTPError, OSError, ValueError):
                pass
            finally:
                if owns_client:
                    client.close()

        manifests_root, perm_denied = _resolve_ollama_manifests_root()
        if perm_denied:
            return True, "Manifest access restricted; assuming Ollama tag is available"
        if manifests_root is None:
            return False, "Ollama daemon unreachable and manifests directory could not be resolved."

        try:
            root_exists = manifests_root.is_dir()
        except PermissionError:
            return True, "Manifest access restricted; assuming Ollama tag is available"
        except OSError:
            return False, f"Ollama daemon unreachable and manifests unreadable ({manifests_root})."

        if not root_exists:
            return (
                False,
                f"Ollama daemon unreachable and manifests directory not found ({manifests_root}).",
            )

        saw_permission_error = False
        stack: list[tuple[Path, int]] = [(manifests_root, 0)]
        while stack:
            current_dir, depth = stack.pop()
            try:
                with os.scandir(current_dir) as it:
                    dir_entries = list(it)
            except PermissionError:
                saw_permission_error = True
                continue
            except OSError:
                continue

            for dir_entry in dir_entries:
                entry_path = Path(dir_entry.path)
                try:
                    if dir_entry.is_dir(follow_symlinks=False):
                        if depth < _MANIFEST_SCAN_MAX_DEPTH:
                            stack.append((entry_path, depth + 1))
                        continue
                    if not dir_entry.is_file(follow_symlinks=True):
                        continue
                except PermissionError:
                    saw_permission_error = True
                    continue
                except OSError:
                    continue

                try:
                    rel_parts = entry_path.relative_to(manifests_root).parts
                except ValueError:
                    rel_parts = (entry_path.name,)
                found_tag = _ollama_tag_from_manifest_relpath(rel_parts)
                if found_tag and _ollama_tags_match(found_tag, target_tag):
                    return True, f"Ollama manifest found locally for '{target_tag}'."

        if saw_permission_error:
            return True, "Manifest access restricted; assuming Ollama tag is available"

        return False, f"Ollama model '{target_tag}' not found in local Ollama manifests."
