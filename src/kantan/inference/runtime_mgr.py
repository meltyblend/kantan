"""Runtime activation, `.env` default persistence, and managed `llama-server` lifecycle."""

import atexit
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import httpx

from kantan.config import KantanConfig
from kantan.inference.models import ActivationResult, FitCandidate, RegisteredModel

_ENV_KEY_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=")
_DEFAULT_CONTEXT_TOKENS = 16384
_POLL_INTERVAL_SECONDS = 0.25
_DEFAULT_OLLAMA_API_URL = "http://127.0.0.1:11434"
_DEFAULT_OLLAMA_OPENAI_URL = "http://127.0.0.1:11434/v1"


def _ollama_api_base(url: str | None) -> str:
    """Derive Ollama's native API base URL (without `/v1`) from an endpoint URL."""
    if not url or not url.strip():
        return _DEFAULT_OLLAMA_API_URL
    cleaned = url.strip().rstrip("/")
    if cleaned.lower().endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned or _DEFAULT_OLLAMA_API_URL


def _ollama_openai_base(url: str | None) -> str:
    """Derive Ollama's OpenAI-compatible `/v1` endpoint URL from a root or `/v1` URL."""
    if not url or not url.strip():
        return _DEFAULT_OLLAMA_OPENAI_URL
    cleaned = url.strip().rstrip("/")
    if cleaned.lower().endswith("/v1"):
        return cleaned
    return f"{cleaned}/v1"


def _safe_which(binary: str) -> str | None:
    """Locate an executable on PATH while tolerating sandboxed filesystem errors."""
    try:
        return shutil.which(binary)
    except OSError:
        return None


def build_llama_server_command(
    gguf_path: Path,
    mmproj_path: Path | None = None,
    candidate: FitCandidate | None = None,
    executable: str = "llama-server",
    port: int = 8080,
    gpu_layers: int | None = None,
    context_tokens: int | None = None,
    use_cpu_moe: bool | None = None,
) -> list[str]:
    """Build a localhost-bound `llama-server` argument list for a GGUF (+ optional mmproj) model."""
    if port <= 0 or port > 65535:
        raise ValueError(f"Invalid TCP port for llama-server: {port}.")

    cmd: list[str] = [
        executable,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-m",
        str(gguf_path),
    ]

    if mmproj_path is not None:
        cmd.extend(["--mmproj", str(mmproj_path)])

    if gpu_layers is not None:
        resolved_gpu_layers = gpu_layers
    elif candidate is not None:
        resolved_gpu_layers = candidate.gpu_layers
    else:
        resolved_gpu_layers = -1
    ngl_value = "999" if resolved_gpu_layers < 0 else str(resolved_gpu_layers)
    cmd.extend(["-ngl", ngl_value])

    if context_tokens is not None and context_tokens > 0:
        resolved_context = context_tokens
    elif candidate is not None and candidate.memory.context_tokens > 0:
        resolved_context = candidate.memory.context_tokens
    else:
        resolved_context = _DEFAULT_CONTEXT_TOKENS
    cmd.extend(["-c", str(resolved_context)])

    resolved_cpu_moe = (
        use_cpu_moe
        if use_cpu_moe is not None
        else (candidate.use_cpu_moe if candidate is not None else False)
    )
    if resolved_cpu_moe:
        cmd.append("--cpu-moe")

    return cmd


def save_env_defaults(env_path: Path, base_url: str, model: str) -> Path:
    """Persist `KANTAN_BASE_URL` and `KANTAN_MODEL` in `.env` without disturbing other entries."""
    if "\n" in base_url or "\r" in base_url:
        raise ValueError("base_url must not contain newline characters.")
    if "\n" in model or "\r" in model:
        raise ValueError("model must not contain newline characters.")

    env_path.parent.mkdir(parents=True, exist_ok=True)

    updates = {
        "KANTAN_BASE_URL": f"KANTAN_BASE_URL={base_url}",
        "KANTAN_MODEL": f"KANTAN_MODEL={model}",
    }

    existing_lines: list[str] = []
    file_exists = False
    try:
        file_exists = env_path.is_file()
    except OSError:
        file_exists = False

    if file_exists:
        existing_lines = env_path.read_text(encoding="utf-8").splitlines()

    seen: set[str] = set()
    output_lines: list[str] = []

    for line in existing_lines:
        stripped = line.lstrip()
        if stripped.startswith("#"):
            output_lines.append(line)
            continue

        match = _ENV_KEY_RE.match(line)
        if match and match.group(1) in updates:
            key = match.group(1)
            if key not in seen:
                output_lines.append(updates[key])
                seen.add(key)
            continue

        output_lines.append(line)

    for key, rendered in updates.items():
        if key not in seen:
            output_lines.append(rendered)

    content = "\n".join(output_lines) + "\n"
    tmp_path = env_path.with_name(f".{env_path.name}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, env_path)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        env_path.write_text(content, encoding="utf-8")

    return env_path


def _read_stderr_snippet(proc: subprocess.Popen[bytes], max_chars: int = 400) -> str:
    """Safely read trailing stderr output from an already-exited subprocess."""
    if proc.stderr is None or proc.poll() is None:
        return ""
    try:
        raw = proc.stderr.read()
    except OSError:
        return ""
    if not raw:
        return ""
    text = raw.decode("utf-8", errors="replace").strip()
    if len(text) > max_chars:
        return "..." + text[-max_chars:]
    return text


def _close_proc_pipes(proc: subprocess.Popen[bytes]) -> None:
    """Close any open subprocess pipes without raising on Windows handles."""
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except OSError:
                pass


class RuntimeManager:
    """Manages active inference endpoints and optional managed `llama-server` subprocesses."""

    def __init__(self, http_client: httpx.Client | None = None) -> None:
        self._proc: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self._http_client = http_client
        self._active_ollama_tag: str | None = None
        self._active_ollama_url: str | None = None
        atexit.register(self.stop_managed_server)

    @property
    def active_ollama_tag(self) -> str | None:
        """Return the currently active Ollama model tag tracked for VRAM management."""
        return self._active_ollama_tag

    @property
    def active_ollama_url(self) -> str | None:
        """Return the native API base URL for the currently active Ollama model, if any."""
        return self._active_ollama_url

    @property
    def managed_pid(self) -> int | None:
        """Return the PID of the currently running managed `llama-server`, if any."""
        if self._proc is None or self._proc.poll() is not None:
            return None
        return self._proc.pid

    @property
    def managed_port(self) -> int | None:
        """Return the localhost port of the currently managed `llama-server`, if any."""
        if self._proc is None or self._proc.poll() is not None:
            return None
        return self._port

    def stop_managed_server(self) -> None:
        """Idempotently terminate any managed `llama-server` subprocess."""
        proc = self._proc
        self._proc = None
        self._port = None
        if proc is None:
            return

        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        pass
        except OSError:
            pass
        finally:
            _close_proc_pipes(proc)

    def _probe_models_endpoint(
        self,
        base_url: str,
        timeout: float = 2.0,
        client: httpx.Client | None = None,
    ) -> tuple[bool, str]:
        """Probe `GET {base_url}/models` to verify OpenAI-compatible server readiness."""
        url = f"{base_url.rstrip('/')}/models"
        http_client = client or self._http_client
        owns_client = http_client is None
        if http_client is None:
            http_client = httpx.Client(timeout=timeout)

        try:
            resp = http_client.get(url, timeout=timeout)
            resp.raise_for_status()
            try:
                body = resp.json()
            except ValueError:
                body = {}
            models = [
                str(entry.get("id", "?"))
                for entry in (body.get("data") or [])
                if isinstance(entry, dict)
            ]
            if models:
                return True, f"Reachable ({len(models)} model(s): {', '.join(models[:4])})"
            return True, f"Reachable at {base_url}"
        except (httpx.HTTPError, OSError) as exc:
            return False, f"Health check failed for {url}: {exc}"
        finally:
            if owns_client:
                http_client.close()

    def unload_ollama_model(
        self,
        ollama_tag: str,
        ollama_url: str = _DEFAULT_OLLAMA_API_URL,
        timeout: float = 5.0,
    ) -> bool:
        """Evict an Ollama model from GPU VRAM by posting `keep_alive: 0` to `/api/generate`."""
        clean_tag = ollama_tag.strip()
        if (
            self._active_ollama_tag is not None
            and self._active_ollama_tag.lower() == clean_tag.lower()
        ):
            self._active_ollama_tag = None
            self._active_ollama_url = None

        if not clean_tag:
            return False

        api_base = _ollama_api_base(ollama_url)
        url = f"{api_base}/api/generate"
        payload = {"model": clean_tag, "prompt": "", "keep_alive": 0}

        http_client = self._http_client
        owns_client = http_client is None
        if http_client is None:
            http_client = httpx.Client(timeout=timeout)

        try:
            resp = http_client.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            return True
        except (httpx.HTTPError, OSError):
            return False
        finally:
            if owns_client:
                http_client.close()

    def warm_ollama_model(
        self,
        ollama_tag: str,
        ollama_url: str = _DEFAULT_OLLAMA_API_URL,
        keep_alive: str = "15m",
        timeout: float = 120.0,
    ) -> tuple[bool, str]:
        """Pre-load an Ollama model into GPU VRAM by posting `keep_alive` to `/api/generate`."""
        clean_tag = ollama_tag.strip()
        if not clean_tag:
            return False, "No Ollama tag specified."

        api_base = _ollama_api_base(ollama_url)
        url = f"{api_base}/api/generate"
        payload = {"model": clean_tag, "prompt": "", "keep_alive": keep_alive}

        http_client = self._http_client
        owns_client = http_client is None
        if http_client is None:
            http_client = httpx.Client(timeout=timeout)

        try:
            resp = http_client.post(url, json=payload, timeout=timeout)
            if resp.status_code == 200:
                return True, "Loaded into GPU VRAM"
            resp.raise_for_status()
            return True, "Loaded into GPU VRAM"
        except (httpx.HTTPError, OSError) as exc:
            return False, str(exc)
        finally:
            if owns_client:
                http_client.close()

    def unload_all(self) -> str:
        """Stop any managed `llama-server` and evict any active Ollama model from VRAM."""
        had_server = self.managed_pid is not None
        self.stop_managed_server()

        active_tag = self._active_ollama_tag
        active_url = self._active_ollama_url or _DEFAULT_OLLAMA_API_URL

        messages: list[str] = []
        if had_server:
            messages.append("Stopped managed llama-server.")
        if active_tag:
            unloaded = self.unload_ollama_model(active_tag, ollama_url=active_url)
            if unloaded:
                messages.append(f"Unloaded {active_tag} from VRAM.")
            else:
                messages.append(
                    f"Requested unload of {active_tag} (Ollama daemon unreachable or failed)."
                )

        if not messages:
            return "No active local model to unload."
        return " ".join(messages)

    def activate_ollama(
        self,
        config: KantanConfig,
        ollama_tag: str,
        endpoint_url: str = _DEFAULT_OLLAMA_OPENAI_URL,
        check_health: bool = True,
    ) -> ActivationResult:
        """Switch Kantan config to an Ollama model and optionally verify `/models` health."""
        self.stop_managed_server()
        clean_url = endpoint_url.rstrip("/")
        api_base = _ollama_api_base(clean_url)

        if (
            self._active_ollama_tag is not None
            and self._active_ollama_tag.lower() != ollama_tag.strip().lower()
        ):
            self.unload_ollama_model(
                self._active_ollama_tag,
                ollama_url=self._active_ollama_url or api_base,
            )

        config.base_url = clean_url
        config.model = ollama_tag

        if not check_health:
            self._active_ollama_tag = ollama_tag
            self._active_ollama_url = api_base
            return ActivationResult(
                ok=True,
                backend="ollama",
                base_url=clean_url,
                model_name=ollama_tag,
                detail=f"Configured Ollama model '{ollama_tag}' at {clean_url}",
            )

        ok, detail = self._probe_models_endpoint(clean_url)
        if ok:
            self._active_ollama_tag = ollama_tag
            self._active_ollama_url = api_base
        return ActivationResult(
            ok=ok,
            backend="ollama",
            base_url=clean_url,
            model_name=ollama_tag,
            detail=detail,
        )

    def activate_endpoint(
        self,
        config: KantanConfig,
        base_url: str,
        model_name: str,
    ) -> ActivationResult:
        """Switch Kantan config to an already-running OpenAI-compatible endpoint."""
        clean_url = base_url.rstrip("/")
        if self._port is not None and f"127.0.0.1:{self._port}" not in clean_url:
            self.stop_managed_server()

        config.base_url = clean_url
        config.model = model_name
        return ActivationResult(
            ok=True,
            backend="endpoint",
            base_url=clean_url,
            model_name=model_name,
            detail=f"Configured endpoint model '{model_name}' at {clean_url}",
        )

    def activate_gguf(
        self,
        config: KantanConfig,
        gguf_path: Path,
        mmproj_path: Path | None = None,
        candidate: FitCandidate | None = None,
        start_server: bool = True,
        port: int = 8080,
        executable: str | None = None,
        ready_timeout: float = 20.0,
        gpu_layers: int | None = None,
        context_tokens: int | None = None,
        use_cpu_moe: bool | None = None,
    ) -> ActivationResult:
        """Activate a local GGUF model, optionally spawning and supervising `llama-server`."""
        base_url = f"http://127.0.0.1:{port}/v1"
        model_name = gguf_path.stem

        config.base_url = base_url
        config.model = model_name

        if not start_server:
            cmd = build_llama_server_command(
                gguf_path=gguf_path,
                mmproj_path=mmproj_path,
                candidate=candidate,
                executable=executable or "llama-server",
                port=port,
                gpu_layers=gpu_layers,
                context_tokens=context_tokens,
                use_cpu_moe=use_cpu_moe,
            )
            return ActivationResult(
                ok=True,
                backend="gguf",
                base_url=base_url,
                model_name=model_name,
                launch_command=cmd,
                detail="Manual launch command prepared",
            )

        resolved_exe = executable or _safe_which("llama-server")
        cmd = build_llama_server_command(
            gguf_path=gguf_path,
            mmproj_path=mmproj_path,
            candidate=candidate,
            executable=resolved_exe or "llama-server",
            port=port,
            gpu_layers=gpu_layers,
            context_tokens=context_tokens,
            use_cpu_moe=use_cpu_moe,
        )
        if not resolved_exe:
            return ActivationResult(
                ok=False,
                backend="gguf",
                base_url=base_url,
                model_name=model_name,
                launch_command=cmd,
                detail=(
                    "llama-server not found on PATH. "
                    "Install llama.cpp or run the launch command manually."
                ),
            )

        if self._active_ollama_tag is not None:
            self.unload_ollama_model(
                self._active_ollama_tag,
                ollama_url=self._active_ollama_url or _DEFAULT_OLLAMA_API_URL,
            )
        self.stop_managed_server()

        try:
            proc = subprocess.Popen(
                cmd,
                shell=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            return ActivationResult(
                ok=False,
                backend="gguf",
                base_url=base_url,
                model_name=model_name,
                launch_command=cmd,
                detail=f"Failed to spawn llama-server: {exc}",
            )

        self._proc = proc
        self._port = port

        deadline = time.monotonic() + max(0.0, ready_timeout)
        owns_poll_client = self._http_client is None
        poll_client = self._http_client or httpx.Client(timeout=1.5)

        try:
            while True:
                exit_code = proc.poll()
                if exit_code is not None:
                    stderr_snippet = _read_stderr_snippet(proc)
                    self.stop_managed_server()
                    suffix = f": {stderr_snippet}" if stderr_snippet else ""
                    return ActivationResult(
                        ok=False,
                        backend="gguf",
                        base_url=base_url,
                        model_name=model_name,
                        launch_command=cmd,
                        detail=f"llama-server exited early with code {exit_code}{suffix}",
                    )

                remaining = deadline - time.monotonic()
                probe_timeout = min(1.5, max(0.1, remaining))
                ok, detail = self._probe_models_endpoint(
                    base_url,
                    timeout=probe_timeout,
                    client=poll_client,
                )
                if ok:
                    return ActivationResult(
                        ok=True,
                        backend="gguf",
                        base_url=base_url,
                        model_name=model_name,
                        managed_server_pid=proc.pid,
                        launch_command=cmd,
                        detail=f"llama-server ready (PID {proc.pid}): {detail}",
                    )

                if time.monotonic() >= deadline:
                    break

                sleep_for = min(_POLL_INTERVAL_SECONDS, max(0.0, deadline - time.monotonic()))
                if sleep_for > 0:
                    time.sleep(sleep_for)
        finally:
            if owns_poll_client:
                poll_client.close()

        self.stop_managed_server()
        return ActivationResult(
            ok=False,
            backend="gguf",
            base_url=base_url,
            model_name=model_name,
            launch_command=cmd,
            detail=f"Timed out after {ready_timeout:.1f}s waiting for llama-server at {base_url}",
        )

    def load_registered_model(
        self,
        config: KantanConfig,
        entry: RegisteredModel,
        *,
        warm_ollama: bool = True,
        start_llama_server: bool = True,
        port: int = 8080,
        executable: str | None = None,
    ) -> ActivationResult:
        """Load a registered model safely, evicting any conflicting model from VRAM first."""
        if entry.backend == "ollama":
            endpoint_url = _ollama_openai_base(entry.endpoint_url)
            api_base = _ollama_api_base(endpoint_url)
            if not entry.ollama_tag or not entry.ollama_tag.strip():
                return ActivationResult(
                    ok=False,
                    backend="ollama",
                    base_url=endpoint_url,
                    model_name=entry.model_id,
                    detail=f"Registered model '{entry.name}' has no Ollama tag configured.",
                )

            ollama_tag = entry.ollama_tag.strip()
            self.stop_managed_server()
            if (
                self._active_ollama_tag is not None
                and self._active_ollama_tag.lower() != ollama_tag.lower()
            ):
                self.unload_ollama_model(
                    self._active_ollama_tag,
                    ollama_url=self._active_ollama_url or api_base,
                )

            act = self.activate_ollama(
                config=config,
                ollama_tag=ollama_tag,
                endpoint_url=endpoint_url,
            )
            if act.ok:
                config.active_alias = entry.name
                self._active_ollama_tag = ollama_tag
                self._active_ollama_url = api_base
                if warm_ollama:
                    warm_ok, warm_detail = self.warm_ollama_model(
                        ollama_tag,
                        ollama_url=api_base,
                    )
                    warm_msg = (
                        f"Warm-up: {warm_detail}"
                        if warm_ok
                        else f"Warm-up failed: {warm_detail}"
                    )
                    act.detail = f"{act.detail} | {warm_msg}" if act.detail else warm_msg
            return act

        if entry.backend == "gguf":
            base_url = f"http://127.0.0.1:{port}/v1"
            if not entry.gguf_path or not entry.gguf_path.strip():
                return ActivationResult(
                    ok=False,
                    backend="gguf",
                    base_url=base_url,
                    model_name=entry.model_id,
                    detail=f"Registered model '{entry.name}' has no GGUF file path configured.",
                )

            if self._active_ollama_tag is not None:
                self.unload_ollama_model(
                    self._active_ollama_tag,
                    ollama_url=self._active_ollama_url or _DEFAULT_OLLAMA_API_URL,
                )
            self.stop_managed_server()

            gguf_path = Path(entry.gguf_path)
            mmproj_path = Path(entry.mmproj_path) if entry.mmproj_path else None
            act = self.activate_gguf(
                config=config,
                gguf_path=gguf_path,
                mmproj_path=mmproj_path,
                start_server=start_llama_server,
                port=port,
                executable=executable,
                gpu_layers=entry.gpu_layers,
                context_tokens=entry.context_tokens,
                use_cpu_moe=entry.use_cpu_moe,
            )
            if act.ok:
                config.active_alias = entry.name
            return act

        if entry.backend == "endpoint":
            act = self.activate_endpoint(
                config=config,
                base_url=entry.endpoint_url or config.base_url,
                model_name=entry.model_id,
            )
            if act.ok:
                config.active_alias = entry.name
            return act

        return ActivationResult(
            ok=False,
            backend="endpoint",
            base_url=config.base_url,
            model_name=entry.model_id,
            detail=f"Unsupported backend '{entry.backend}' for registered model '{entry.name}'.",
        )
