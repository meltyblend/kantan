"""Safe dual-backend model downloader (Ollama pull + resumable SHA-256 Hugging Face GGUF)."""

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlparse

import httpx
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)

from kantan.inference.models import (
    GIB,
    DownloadFileSpec,
    DownloadPlan,
    DownloadResult,
    FitCandidate,
    HardwareProfile,
    ModelSource,
)

ALLOWED_HF_HOSTS = frozenset({"huggingface.co", "www.huggingface.co"})

_OLLAMA_TAG_RE = re.compile(r"\A[a-zA-Z0-9][a-zA-Z0-9._/-]*(?::[a-zA-Z0-9._-]+)?\Z")
_HF_SUBDOMAIN_RE = re.compile(r"\A[a-z0-9-]+(?:\.[a-z0-9-]+)*\.huggingface\.co\Z")
_HF_CDN_LFS_RE = re.compile(r"\Acdn-lfs[a-z0-9-]*\.hf\.co\Z")
_HF_XETHUB_HOSTS = frozenset({"cas-bridge.xethub.hf.co"})
_CONTENT_RANGE_RE = re.compile(r"\Abytes\s+(?:(\d+)-(\d+)|\*)/(\d+|\*)\Z", re.IGNORECASE)

_CHUNK_SIZE = 256 * 1024
_DISK_SAFETY_MARGIN_BYTES = 2 * GIB
_MAX_REDIRECTS = 5


def validate_download_url(url: str) -> None:
    """Validate that a GGUF download URL is HTTPS on Hugging Face with a safe `.gguf` path."""
    if not isinstance(url, str) or not url:
        raise ValueError("Download URL must be a non-empty string.")
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise ValueError("Download URL must not contain whitespace or control characters.")

    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Download URL must use https:// (got {parsed.scheme!r}).")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Download URL must not embed credentials.")

    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HF_HOSTS:
        raise ValueError(f"Download host {host!r} is not in allowed Hugging Face hosts.")

    raw_path = parsed.path or ""
    decoded_path = unquote(raw_path)

    for candidate_path in (raw_path, decoded_path):
        if "\\" in candidate_path:
            raise ValueError("Download URL path must not contain backslashes.")
        segments = candidate_path.split("/")
        if any(seg == ".." for seg in segments):
            raise ValueError("Download URL path must not contain '..' traversal segments.")

    filename = decoded_path.rsplit("/", 1)[-1]
    if not filename.lower().endswith(".gguf") or len(filename) <= len(".gguf"):
        raise ValueError(f"Download URL path must target a .gguf file (got {filename!r}).")


def validate_redirect_url(url: str) -> None:
    """Validate that a redirect target remains HTTPS on an approved Hugging Face or HF CDN host."""
    if not isinstance(url, str) or not url:
        raise ValueError("Redirect URL must be a non-empty string.")
    if any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise ValueError("Redirect URL must not contain whitespace or control characters.")

    parsed = urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Redirect target must use https:// (got {parsed.scheme!r}).")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Redirect URL must not embed credentials.")

    host = (parsed.hostname or "").lower()
    is_allowed_host = (
        host in ALLOWED_HF_HOSTS
        or host in _HF_XETHUB_HOSTS
        or bool(_HF_SUBDOMAIN_RE.fullmatch(host))
        or bool(_HF_CDN_LFS_RE.fullmatch(host))
    )
    if not is_allowed_host:
        raise ValueError(f"Redirect target host {host!r} is not an allowed Hugging Face CDN.")

    for candidate_path in (parsed.path or "", unquote(parsed.path or "")):
        if "\\" in candidate_path or any(seg == ".." for seg in candidate_path.split("/")):
            raise ValueError("Redirect URL path contains unsafe traversal segments.")


def validate_ollama_tag(tag: str) -> None:
    """Validate an Ollama model tag against strict safe character and length limits."""
    if not isinstance(tag, str) or not tag:
        raise ValueError("Ollama tag must be a non-empty string.")
    if len(tag) > 128:
        raise ValueError(f"Ollama tag exceeds maximum length of 128 characters (got {len(tag)}).")
    if not _OLLAMA_TAG_RE.fullmatch(tag):
        raise ValueError(f"Invalid or unsafe Ollama tag: {tag!r}.")


def check_disk_headroom(required_bytes: int, free_bytes: int) -> tuple[bool, str]:
    """Check whether free disk space meets 1.25x download size plus a 2 GiB safety margin."""
    req = max(0, int(required_bytes))
    free = max(0, int(free_bytes))
    needed = int(req * 1.25) + _DISK_SAFETY_MARGIN_BYTES
    if free >= needed:
        return (
            True,
            f"Disk headroom OK: {free / GIB:.2f} GiB free "
            f"(requires {needed / GIB:.2f} GiB including safety margin).",
        )
    return (
        False,
        f"Insufficient disk space: {free / GIB:.2f} GiB free, "
        f"requires at least {needed / GIB:.2f} GiB "
        f"({req / GIB:.2f} GiB download x 1.25 + 2.00 GiB safety margin).",
    )


def _validate_local_filename(filename: str) -> str:
    """Ensure a local target filename is a safe single `.gguf` basename."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError(f"Unsafe local filename: {filename!r}.")
    if not filename.lower().endswith(".gguf") or len(filename) <= len(".gguf"):
        raise ValueError(f"Local filename must end with .gguf (got {filename!r}).")
    return filename


def _make_safe_slug(raw: str) -> str:
    """Convert a model identifier into a filesystem-safe directory slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw)
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "-")
    cleaned = re.sub(r"-{2,}", "-", cleaned).strip(".-")
    return cleaned or "model"


def _source_badge(source: ModelSource) -> str:
    """Map catalog provenance enum to a concise user-facing badge."""
    if source == ModelSource.CURATED:
        return "Curated"
    if source == ModelSource.HF_COMMUNITY:
        return "HF Community"
    return "Local"


def _safe_which(binary: str) -> str | None:
    """Locate an executable on PATH while tolerating sandboxed filesystem errors."""
    try:
        return shutil.which(binary)
    except OSError:
        return None


def _probe_disk_free_bytes(target_dir: Path) -> int | None:
    """Best-effort free-space probe for `target_dir` or its nearest existing ancestor."""
    probe = target_dir
    for _ in range(16):
        try:
            if probe.exists():
                return shutil.disk_usage(probe).free
        except OSError:
            return None
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    return None


def _resolve_ollama_models_dir() -> str:
    """Resolve the local directory where Ollama stores downloaded model manifests and blobs."""
    env_dir = os.environ.get("OLLAMA_MODELS", "").strip()
    if env_dir:
        return str(Path(env_dir).expanduser())
    try:
        return str(Path.home() / ".ollama" / "models")
    except OSError:
        return "~/.ollama/models"


def _make_progress(console: Console | None) -> Progress:
    """Create a visible Rich progress bar disabled cleanly when no Console is provided."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
        disable=console is None,
    )


def build_download_plan(
    candidate: FitCandidate,
    hw: HardwareProfile,
    models_dir: Path,
    backend: Literal["ollama", "gguf"] | None = None,
) -> DownloadPlan:
    """Construct and pre-validate a DownloadPlan for either Ollama or Hugging Face GGUF."""
    chosen_backend: Literal["ollama", "gguf"] = backend or candidate.recommended_backend
    if chosen_backend not in ("ollama", "gguf"):
        raise ValueError(f"Unsupported download backend: {chosen_backend!r}.")

    model = candidate.model
    variant = candidate.selected_variant
    warnings = list(candidate.warnings)

    if not model.has_vision and not any("[No Vision]" in w for w in warnings):
        warnings.append("[No Vision] Model does not support visual/screenshot inputs.")
    if model.source == ModelSource.HF_COMMUNITY and not any(
        "[HF Community]" in w for w in warnings
    ):
        warnings.append(
            "[HF Community] Community Hugging Face repository — verify provenance before use."
        )

    free_bytes = max(0, int(hw.disk_free_bytes))
    badge = _source_badge(model.source)

    if chosen_backend == "ollama":
        tag = variant.ollama_tag or model.ollama_tag
        if not tag:
            raise ValueError(f"Candidate '{model.id}' does not define an Ollama tag.")
        validate_ollama_tag(tag)

        if candidate.download_gb > 0:
            total_bytes = int(candidate.download_gb * GIB)
        elif variant.size_bytes:
            total_bytes = int(variant.size_bytes)
        else:
            total_bytes = int(max(0.0, variant.weights_gb) * GIB)

        disk_ok, disk_msg = check_disk_headroom(total_bytes, free_bytes)
        if not disk_ok:
            warnings.append(disk_msg)

        return DownloadPlan(
            model_id=model.id,
            display_name=model.name,
            backend="ollama",
            ollama_tag=tag,
            hf_repo=model.hf_repo,
            quant=variant.quant,
            files=[],
            total_bytes=total_bytes,
            destination_dir=_resolve_ollama_models_dir(),
            disk_free_bytes=free_bytes,
            disk_ok=disk_ok,
            source_badge=badge,
            warnings=warnings,
        )

    hf_repo = (model.hf_repo or "").strip("/")
    if not hf_repo or ".." in hf_repo or any(ch.isspace() for ch in hf_repo):
        raise ValueError(f"Candidate '{model.id}' does not define a valid Hugging Face repo.")
    if not variant.gguf_filename:
        raise ValueError(
            f"Candidate '{model.id}' ({variant.quant}) does not define a GGUF filename."
        )

    files: list[DownloadFileSpec] = []

    model_rel = variant.gguf_filename.lstrip("/")
    model_url = f"https://huggingface.co/{hf_repo}/resolve/main/{model_rel}"
    validate_download_url(model_url)
    model_local_name = _validate_local_filename(model_rel.rsplit("/", 1)[-1])

    if variant.size_bytes is not None and variant.size_bytes > 0:
        model_expected_bytes = int(variant.size_bytes)
    elif variant.weights_gb > 0:
        model_expected_bytes = int(variant.weights_gb * GIB)
    else:
        model_expected_bytes = int(max(0.0, candidate.download_gb) * GIB)

    files.append(
        DownloadFileSpec(
            role="model",
            url=model_url,
            filename=model_local_name,
            expected_bytes=model_expected_bytes,
            expected_sha256=variant.gguf_sha256,
        )
    )

    if model.mmproj_filename:
        mmproj_rel = model.mmproj_filename.lstrip("/")
        mmproj_url = f"https://huggingface.co/{hf_repo}/resolve/main/{mmproj_rel}"
        validate_download_url(mmproj_url)
        mmproj_local_name = _validate_local_filename(mmproj_rel.rsplit("/", 1)[-1])
        mmproj_expected_bytes = int(model.mmproj_gb * GIB) if model.mmproj_gb > 0 else None
        files.append(
            DownloadFileSpec(
                role="mmproj",
                url=mmproj_url,
                filename=mmproj_local_name,
                expected_bytes=mmproj_expected_bytes,
                expected_sha256=model.mmproj_sha256,
            )
        )

    total_bytes = sum(spec.expected_bytes or 0 for spec in files)
    if total_bytes <= 0 and candidate.download_gb > 0:
        total_bytes = int(candidate.download_gb * GIB)

    disk_ok, disk_msg = check_disk_headroom(total_bytes, free_bytes)
    if not disk_ok:
        warnings.append(disk_msg)

    safe_slug = _make_safe_slug(f"{model.id}-{variant.quant}")
    destination_dir = str(models_dir / safe_slug)

    return DownloadPlan(
        model_id=model.id,
        display_name=model.name,
        backend="gguf",
        ollama_tag=variant.ollama_tag or model.ollama_tag,
        hf_repo=hf_repo,
        quant=variant.quant,
        files=files,
        total_bytes=total_bytes,
        destination_dir=destination_dir,
        disk_free_bytes=free_bytes,
        disk_ok=disk_ok,
        source_badge=badge,
        warnings=warnings,
    )


def download_ollama_model(
    plan: DownloadPlan,
    console: Console | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
    client: httpx.Client | None = None,
) -> DownloadResult:
    """Pull a model via Ollama's streaming HTTP `/api/pull` with `ollama pull` CLI fallback."""
    tag = plan.ollama_tag or ""
    validate_ollama_tag(tag)

    pull_url = f"{ollama_url.rstrip('/')}/api/pull"
    dest_label = plan.destination_dir or _resolve_ollama_models_dir()
    if console is not None:
        console.print(
            f"[cyan]Pulling[/cyan] [bold]{escape(tag)}[/bold] via Ollama -> "
            f"[bold]{escape(dest_label)}[/bold] [dim](Ctrl+C to cancel)[/dim]"
        )

    owns_client = client is None
    http_client = client or httpx.Client(
        timeout=httpx.Timeout(connect=2.0, read=None, write=30.0, pool=10.0)
    )

    bytes_downloaded = 0
    layer_completed: dict[str, int] = {}

    try:
        try:
            with _make_progress(console) as progress:
                task_id = progress.add_task(f"Connecting to Ollama ({tag})...", total=None)
                with http_client.stream(
                    "POST",
                    pull_url,
                    json={"name": tag, "stream": True},
                ) as resp:
                    resp.raise_for_status()
                    progress.update(task_id, description=f"Ollama {tag}: pulling manifest...")

                    for raw_line in resp.iter_lines():
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            payload = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(payload, dict):
                            continue

                        if "error" in payload and payload["error"]:
                            return DownloadResult(
                                ok=False,
                                backend="ollama",
                                model_id=plan.model_id,
                                ollama_tag=tag,
                                bytes_downloaded=bytes_downloaded,
                                error=f"Ollama pull error: {payload['error']}",
                            )

                        status = str(payload.get("status") or "").strip()
                        completed = payload.get("completed")
                        total = payload.get("total")
                        digest = payload.get("digest")

                        if isinstance(completed, int) and completed >= 0:
                            if isinstance(digest, str) and digest:
                                layer_completed[digest] = max(
                                    layer_completed.get(digest, 0), completed
                                )
                                bytes_downloaded = sum(layer_completed.values())
                            else:
                                bytes_downloaded = max(bytes_downloaded, completed)

                        desc = f"Ollama {tag}: {status}" if status else f"Ollama pull {tag}"
                        if isinstance(total, int) and total > 0:
                            comp_val = completed if isinstance(completed, int) else 0
                            progress.update(
                                task_id,
                                description=desc,
                                total=total,
                                completed=comp_val,
                            )
                        else:
                            progress.update(task_id, description=desc)

            return DownloadResult(
                ok=True,
                backend="ollama",
                model_id=plan.model_id,
                ollama_tag=tag,
                bytes_downloaded=bytes_downloaded,
            )
        except httpx.HTTPError as http_err:
            ollama_exe = _safe_which("ollama")
            if not ollama_exe:
                return DownloadResult(
                    ok=False,
                    backend="ollama",
                    model_id=plan.model_id,
                    ollama_tag=tag,
                    bytes_downloaded=bytes_downloaded,
                    error=(
                        f"Ollama HTTP API unreachable ({http_err}) and 'ollama' CLI was not found."
                    ),
                )

            if console is not None:
                console.print(
                    f"[dim]Ollama HTTP API not active — streaming live output from "
                    f"'ollama pull {escape(tag)}' -> {escape(dest_label)}[/dim]"
                )

            try:
                if console is not None:
                    # Stream live native Ollama progress directly to the terminal.
                    proc = subprocess.run(
                        [ollama_exe, "pull", tag],
                        shell=False,
                        check=False,
                    )
                else:
                    proc = subprocess.run(
                        [ollama_exe, "pull", tag],
                        shell=False,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
            except OSError as exc:
                return DownloadResult(
                    ok=False,
                    backend="ollama",
                    model_id=plan.model_id,
                    ollama_tag=tag,
                    error=f"Failed to execute 'ollama pull': {exc}",
                )

            if proc.returncode == 0:
                return DownloadResult(
                    ok=True,
                    backend="ollama",
                    model_id=plan.model_id,
                    ollama_tag=tag,
                    bytes_downloaded=plan.total_bytes,
                )

            detail = (
                (proc.stderr or proc.stdout or "").strip()
                if console is None
                else "See ollama output above."
            )
            return DownloadResult(
                ok=False,
                backend="ollama",
                model_id=plan.model_id,
                ollama_tag=tag,
                error=f"'ollama pull {tag}' failed (exit {proc.returncode}): {detail}",
            )
    except KeyboardInterrupt:
        return DownloadResult(
            ok=False,
            backend="ollama",
            model_id=plan.model_id,
            ollama_tag=tag,
            bytes_downloaded=bytes_downloaded,
            cancelled=True,
            error="Download cancelled by user.",
        )
    finally:
        if owns_client:
            http_client.close()


@contextmanager
def _open_verified_stream(
    http_client: httpx.Client,
    url: str,
    headers: dict[str, str],
) -> Iterator[httpx.Response]:
    """Open an HTTP GET stream while enforcing HTTPS and approved HF/CDN redirect hosts."""
    current_url = url
    for _ in range(_MAX_REDIRECTS + 1):
        stream_cm = http_client.stream(
            "GET",
            current_url,
            headers=headers,
            follow_redirects=False,
        )
        response = stream_cm.__enter__()
        if response.is_redirect and "location" in response.headers:
            next_url = str(response.url.join(response.headers["location"]))
            stream_cm.__exit__(None, None, None)
            validate_redirect_url(next_url)
            current_url = next_url
            continue

        try:
            validate_redirect_url(str(response.url))
            yield response
        finally:
            stream_cm.__exit__(None, None, None)
        return

    raise ValueError(f"Exceeded maximum redirect limit ({_MAX_REDIRECTS}) downloading {url}.")


def _hash_file_into(path: Path, hasher: "hashlib._Hash") -> int:
    """Stream-hash an existing file into `hasher` and return its byte count."""
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return total


def _parse_content_range(header_value: str | None) -> tuple[int | None, int | None]:
    """Parse HTTP Content-Range returning `(range_start, total_size)` when available."""
    if not header_value:
        return None, None
    match = _CONTENT_RANGE_RE.fullmatch(header_value.strip())
    if not match:
        return None, None
    start_str, _end_str, total_str = match.groups()
    start = int(start_str) if start_str is not None else None
    total = int(total_str) if total_str and total_str != "*" else None
    return start, total


def _parse_content_length(header_value: str | None) -> int | None:
    """Parse a non-negative Content-Length header safely."""
    if not header_value:
        return None
    try:
        value = int(header_value.strip())
    except ValueError:
        return None
    return value if value >= 0 else None


def _write_manifest_atomic(dest_dir: Path, payload: dict[str, object]) -> Path:
    """Atomically write `manifest.json` inside `dest_dir`."""
    manifest_path = dest_dir / "manifest.json"
    tmp_path = dest_dir / "manifest.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, manifest_path)
    return manifest_path


def download_gguf_model(
    plan: DownloadPlan,
    console: Console | None = None,
    client: httpx.Client | None = None,
) -> DownloadResult:
    """Download GGUF weights (+ optional mmproj) with resume, SHA-256 checks, and atomic rename."""
    if not plan.files:
        return DownloadResult(
            ok=False,
            backend="gguf",
            model_id=plan.model_id,
            error="Download plan contains no files.",
        )
    if not plan.destination_dir:
        return DownloadResult(
            ok=False,
            backend="gguf",
            model_id=plan.model_id,
            error="Download plan has no destination directory.",
        )

    # Pre-validate every file URL and local filename before touching disk.
    for spec in plan.files:
        validate_download_url(spec.url)
        _validate_local_filename(spec.filename)

    dest_dir = Path(plan.destination_dir)
    required_bytes = plan.total_bytes or sum(spec.expected_bytes or 0 for spec in plan.files)

    if not plan.disk_ok:
        _, msg = check_disk_headroom(required_bytes, plan.disk_free_bytes)
        return DownloadResult(
            ok=False,
            backend="gguf",
            model_id=plan.model_id,
            error=msg,
        )

    free_bytes: int | None = plan.disk_free_bytes if plan.disk_free_bytes > 0 else None
    if free_bytes is None:
        free_bytes = _probe_disk_free_bytes(dest_dir)
    if free_bytes is not None:
        disk_ok, disk_msg = check_disk_headroom(required_bytes, free_bytes)
        if not disk_ok:
            return DownloadResult(
                ok=False,
                backend="gguf",
                model_id=plan.model_id,
                error=disk_msg,
            )

    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return DownloadResult(
            ok=False,
            backend="gguf",
            model_id=plan.model_id,
            error=f"Cannot create destination directory '{dest_dir}': {exc}",
        )

    owns_client = client is None
    http_client = client or httpx.Client(
        timeout=httpx.Timeout(connect=15.0, read=60.0, write=30.0, pool=15.0)
    )

    total_downloaded = 0
    gguf_path: Path | None = None
    mmproj_path: Path | None = None
    model_size_bytes = 0
    mmproj_size_bytes = 0
    model_sha256: str | None = None
    mmproj_sha256: str | None = None

    if console is not None:
        console.print(
            f"[cyan]Downloading[/cyan] {len(plan.files)} file(s) -> "
            f"[bold]{escape(str(dest_dir))}[/bold] [dim](Ctrl+C to cancel)[/dim]"
        )

    try:
        with _make_progress(console) as progress:
            for spec in plan.files:
                final_path = dest_dir / spec.filename
                part_path = dest_dir / f"{spec.filename}.part"

                if final_path.resolve().parent != dest_dir.resolve():
                    raise ValueError(f"Destination path escaped target dir: {spec.filename!r}.")

                existing_bytes = 0
                try:
                    if part_path.is_file():
                        existing_bytes = part_path.stat().st_size
                except OSError:
                    existing_bytes = 0

                headers: dict[str, str] = {}
                if existing_bytes > 0:
                    headers["Range"] = f"bytes={existing_bytes}-"

                task_id = progress.add_task(
                    f"Connecting ({spec.filename})...",
                    total=spec.expected_bytes,
                    completed=existing_bytes,
                )
                hasher = hashlib.sha256()
                need_fresh_retry = False

                with _open_verified_stream(http_client, spec.url, headers) as resp:
                    if existing_bytes > 0 and resp.status_code == 416:
                        _, total_from_range = _parse_content_range(
                            resp.headers.get("Content-Range")
                        )
                        if total_from_range is not None and existing_bytes == total_from_range:
                            progress.update(
                                task_id,
                                description=f"Verifying {spec.filename}...",
                                total=existing_bytes,
                                completed=existing_bytes,
                            )
                            _hash_file_into(part_path, hasher)
                        else:
                            need_fresh_retry = True
                    elif existing_bytes > 0 and resp.status_code == 206:
                        range_start, total_from_range = _parse_content_range(
                            resp.headers.get("Content-Range")
                        )
                        if range_start is not None and range_start != existing_bytes:
                            need_fresh_retry = True
                        else:
                            _hash_file_into(part_path, hasher)
                            content_len = _parse_content_length(
                                resp.headers.get("Content-Length")
                            )
                            total_size = (
                                total_from_range
                                if total_from_range is not None
                                else (
                                    existing_bytes + content_len
                                    if content_len is not None
                                    else spec.expected_bytes
                                )
                            )
                            progress.update(
                                task_id,
                                description=spec.filename,
                                total=total_size,
                                completed=existing_bytes,
                            )
                            with part_path.open("ab") as fh:
                                for chunk in resp.iter_bytes():
                                    if not chunk:
                                        continue
                                    fh.write(chunk)
                                    hasher.update(chunk)
                                    total_downloaded += len(chunk)
                                    progress.update(task_id, advance=len(chunk))
                    else:
                        resp.raise_for_status()
                        content_len = _parse_content_length(resp.headers.get("Content-Length"))
                        total_size = content_len if content_len is not None else spec.expected_bytes
                        progress.update(
                            task_id,
                            description=spec.filename,
                            total=total_size,
                            completed=0,
                        )
                        with part_path.open("wb") as fh:
                            for chunk in resp.iter_bytes():
                                if not chunk:
                                    continue
                                fh.write(chunk)
                                hasher.update(chunk)
                                total_downloaded += len(chunk)
                                progress.update(task_id, advance=len(chunk))

                if need_fresh_retry:
                    try:
                        part_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    hasher = hashlib.sha256()
                    with _open_verified_stream(http_client, spec.url, {}) as resp:
                        resp.raise_for_status()
                        content_len = _parse_content_length(resp.headers.get("Content-Length"))
                        total_size = content_len if content_len is not None else spec.expected_bytes
                        progress.update(
                            task_id,
                            description=spec.filename,
                            total=total_size,
                            completed=0,
                        )
                        with part_path.open("wb") as fh:
                            for chunk in resp.iter_bytes():
                                if not chunk:
                                    continue
                                fh.write(chunk)
                                hasher.update(chunk)
                                total_downloaded += len(chunk)
                                progress.update(task_id, advance=len(chunk))

                actual_sha256 = hasher.hexdigest().lower()
                if spec.expected_sha256 is not None:
                    expected_clean = spec.expected_sha256.strip().lower()
                    if actual_sha256 != expected_clean:
                        try:
                            part_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                        return DownloadResult(
                            ok=False,
                            backend="gguf",
                            model_id=plan.model_id,
                            bytes_downloaded=total_downloaded,
                            error=(
                                f"SHA-256 mismatch for {spec.filename}: "
                                f"expected {expected_clean}, got {actual_sha256}."
                            ),
                        )

                os.replace(part_path, final_path)
                final_size = final_path.stat().st_size
                progress.update(
                    task_id,
                    description=f"{spec.filename} (saved)",
                    total=final_size,
                    completed=final_size,
                )

                if spec.role == "model":
                    gguf_path = final_path
                    model_size_bytes = final_size
                    model_sha256 = actual_sha256
                elif spec.role == "mmproj":
                    mmproj_path = final_path
                    mmproj_size_bytes = final_size
                    mmproj_sha256 = actual_sha256

        manifest_payload: dict[str, object] = {
            "model_id": plan.model_id,
            "display_name": plan.display_name,
            "quantization": plan.quant,
            "hf_repo": plan.hf_repo,
            "gguf_path": str(gguf_path) if gguf_path is not None else None,
            "mmproj_path": str(mmproj_path) if mmproj_path is not None else None,
            "size_bytes": model_size_bytes,
            "mmproj_size_bytes": mmproj_size_bytes,
            "sha256": model_sha256,
            "mmproj_sha256": mmproj_sha256,
            "has_vision": mmproj_path is not None,
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
        }
        manifest_path = _write_manifest_atomic(dest_dir, manifest_payload)

        return DownloadResult(
            ok=True,
            backend="gguf",
            model_id=plan.model_id,
            gguf_path=str(gguf_path) if gguf_path is not None else None,
            mmproj_path=str(mmproj_path) if mmproj_path is not None else None,
            manifest_path=str(manifest_path),
            bytes_downloaded=total_downloaded,
        )
    except KeyboardInterrupt:
        return DownloadResult(
            ok=False,
            backend="gguf",
            model_id=plan.model_id,
            bytes_downloaded=total_downloaded,
            cancelled=True,
            error="Download cancelled by user; partial file preserved for resume.",
        )
    except (httpx.HTTPError, OSError, ValueError) as exc:
        return DownloadResult(
            ok=False,
            backend="gguf",
            model_id=plan.model_id,
            bytes_downloaded=total_downloaded,
            error=str(exc),
        )
    finally:
        if owns_client:
            http_client.close()


def execute_download_plan(
    plan: DownloadPlan,
    console: Console | None = None,
    client: httpx.Client | None = None,
    ollama_url: str = "http://127.0.0.1:11434",
) -> DownloadResult:
    """Execute a DownloadPlan by dispatching to the Ollama or GGUF backend downloader."""
    if plan.backend == "ollama":
        return download_ollama_model(
            plan,
            console=console,
            ollama_url=ollama_url,
            client=client,
        )
    if plan.backend == "gguf":
        return download_gguf_model(
            plan,
            console=console,
            client=client,
        )
    raise ValueError(f"Unsupported download backend: {plan.backend!r}.")
