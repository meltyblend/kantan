"""Unit tests for Kantan's Named Model Registry and RuntimeManager VRAM lifecycle."""

import io
import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from kantan.config import KantanConfig
from kantan.inference.model_registry import (
    RESERVED_MODEL_NAMES,
    ModelRegistry,
    slugify_default_name,
    validate_model_name,
)
from kantan.inference.models import RegisteredModel
from kantan.inference.runtime_mgr import RuntimeManager, build_llama_server_command


def _make_config() -> KantanConfig:
    """Create an isolated KantanConfig without relying on home `.env` files."""
    return KantanConfig(
        base_url="http://127.0.0.1:8080/v1",
        model="initial-model",
        api_key="test-key",
    )


def _make_ollama_entry(
    name: str = "gemma",
    ollama_tag: str = "gemma3:4b-it-q8_0",
    display_name: str = "Gemma 3 4B Vision",
    endpoint_url: str | None = None,
) -> RegisteredModel:
    """Build a sample Ollama RegisteredModel fixture."""
    return RegisteredModel(
        name=name,
        backend="ollama",
        model_id="gemma3-4b",
        display_name=display_name,
        ollama_tag=ollama_tag,
        endpoint_url=endpoint_url,
        quantization="Q8_0",
    )


def _make_gguf_entry(
    name: str = "qwen-local",
    gguf_path: str = "/models/qwen2.5-vl-7b-q4_k_m.gguf",
    mmproj_path: str | None = "/models/mmproj-f16.gguf",
    display_name: str = "Qwen2.5-VL 7B",
    gpu_layers: int = 24,
    context_tokens: int = 24576,
    use_cpu_moe: bool = False,
) -> RegisteredModel:
    """Build a sample GGUF RegisteredModel fixture."""
    return RegisteredModel(
        name=name,
        backend="gguf",
        model_id="qwen2.5-vl-7b",
        display_name=display_name,
        gguf_path=gguf_path,
        mmproj_path=mmproj_path,
        quantization="Q4_K_M",
        gpu_layers=gpu_layers,
        context_tokens=context_tokens,
        use_cpu_moe=use_cpu_moe,
    )


def _make_endpoint_entry(
    name: str = "lmstudio",
    endpoint_url: str = "http://127.0.0.1:1234/v1",
    model_id: str = "qwen2.5-vl-7b-instruct",
) -> RegisteredModel:
    """Build a sample external endpoint RegisteredModel fixture."""
    return RegisteredModel(
        name=name,
        backend="endpoint",
        model_id=model_id,
        display_name="LM Studio VLM",
        endpoint_url=endpoint_url,
    )


class _FakePopen:
    """Controllable `subprocess.Popen` fake for RuntimeManager tests."""

    def __init__(
        self,
        cmd: list[str],
        *,
        pid: int = 5150,
        exit_code: int | None = None,
        stderr_bytes: bytes = b"",
    ) -> None:
        self.cmd = cmd
        self.pid = pid
        self._exit_code = exit_code
        self.stderr = io.BytesIO(stderr_bytes)
        self.stdout = None
        self.stdin = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self._exit_code

    def terminate(self) -> None:
        self.terminated = True
        self._exit_code = 0

    def kill(self) -> None:
        self.killed = True
        self._exit_code = -9

    def wait(self, timeout: float | None = None) -> int:
        if self._exit_code is None:
            raise subprocess.TimeoutExpired(self.cmd, timeout or 1.0)
        return self._exit_code


# ---------------------------------------------------------------------------
# 1. Name validation, slugification, and unique name suggestions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("a", "a"),
        ("7", "7"),
        ("gemma3-4b", "gemma3-4b"),
        ("Qwen2.5_VL-7B", "Qwen2.5_VL-7B"),
        ("  my-vlm.q8_0  ", "my-vlm.q8_0"),
        ("a" + "b" * 63, "a" + "b" * 63),
    ],
)
def test_validate_model_name_accepts_valid_names(raw: str, expected: str) -> None:
    assert validate_model_name(raw) == expected


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "my model",
        "gemma/4b",
        "gemma\\4b",
        '"gemma"',
        "'gemma'",
        "qwen2.5vl:7b",
        ".hidden",
        "-leading-dash",
        "_leading_underscore",
        "a\nb",
        "a" * 65,
    ],
)
def test_validate_model_name_rejects_invalid_characters_and_lengths(bad_name: str) -> None:
    with pytest.raises(ValueError):
        validate_model_name(bad_name)


@pytest.mark.parametrize(
    "reserved",
    sorted(RESERVED_MODEL_NAMES) + ["LIST", "Help", "  UNLOAD  ", "Auto", "Default"],
)
def test_validate_model_name_rejects_reserved_words(reserved: str) -> None:
    with pytest.raises(ValueError, match="reserved"):
        validate_model_name(reserved)


def test_slugify_default_name_produces_valid_names() -> None:
    assert slugify_default_name("qwen2.5vl:7b") == "qwen2.5vl-7b"
    assert slugify_default_name("UI-TARS 1.5 7B") == "ui-tars-1.5-7b"
    gemma_slug = slugify_default_name("Gemma 3 4B Vision")
    assert validate_model_name(gemma_slug) == gemma_slug
    assert "gemma" in gemma_slug and "4b" in gemma_slug and "vision" in gemma_slug

    assert slugify_default_name("") == "my-model"
    assert slugify_default_name("   ///---...   ") == "my-model"

    for reserved in RESERVED_MODEL_NAMES:
        slug = slugify_default_name(reserved)
        assert validate_model_name(slug) == slug
        assert slug.lower() not in RESERVED_MODEL_NAMES

    long_slug = slugify_default_name("very-long-model-name-" * 10)
    assert len(long_slug) <= 64
    assert validate_model_name(long_slug) == long_slug


def test_suggest_unique_name_collision_resolution(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "registry.json")

    # 1) Base is free -> returns base slug.
    first = registry.suggest_unique_name("qwen2.5vl:7b", quant="Q4_K_M")
    assert first == "qwen2.5vl-7b"
    registry.register(_make_ollama_entry(name=first, ollama_tag="qwen2.5vl:7b"))

    # 2) Base collides -> tries base-quant.
    second = registry.suggest_unique_name("qwen2.5vl:7b", quant="Q4_K_M")
    assert second == "qwen2.5vl-7b-q4_k_m"
    # Register uppercase variant to verify case-insensitive collision handling.
    registry.register(_make_ollama_entry(name="QWEN2.5VL-7B-Q4_K_M", ollama_tag="qwen2.5vl:7b-q4"))

    # 3) Both base and base-quant collide -> falls back to -2, then -3.
    third = registry.suggest_unique_name("qwen2.5vl:7b", quant="Q4_K_M")
    assert third == "qwen2.5vl-7b-2"
    registry.register(_make_ollama_entry(name=third, ollama_tag="qwen2.5vl:7b-alt1"))

    fourth = registry.suggest_unique_name("qwen2.5vl:7b", quant="Q4_K_M")
    assert fourth == "qwen2.5vl-7b-3"

    # 4) Without quant, collision jumps straight to -2.
    registry.register(_make_ollama_entry(name="gemma", ollama_tag="gemma3:4b"))
    assert registry.suggest_unique_name("gemma") == "gemma-2"

    # 5) 64-character base collision still stays <= 64 chars and valid.
    long_base = "m" * 64
    registry.register(_make_ollama_entry(name=long_base, ollama_tag="long:1"))
    long_next = registry.suggest_unique_name(long_base, quant="Q8_0")
    assert len(long_next) <= 64
    assert validate_model_name(long_next) == long_next
    assert long_next.lower() != long_base.lower()


# ---------------------------------------------------------------------------
# 2. ModelRegistry CRUD, uniqueness, persistence, and artifact checks
# ---------------------------------------------------------------------------


def test_registry_default_path_falls_back_on_home_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny_home() -> Path:
        raise PermissionError("home denied")

    monkeypatch.setattr("kantan.inference.model_registry.Path.home", _deny_home)
    reg = ModelRegistry()
    assert reg.path == Path(".kantan") / "model_registry.json"


def test_registry_load_handles_missing_and_corrupt_json(tmp_path: Path) -> None:
    path = tmp_path / "model_registry.json"
    reg = ModelRegistry(path)

    # Missing file returns empty registry.
    assert reg.list_models() == []
    assert reg.get_default() is None

    # Corrupt JSON returns empty registry without raising.
    path.write_text("{not-valid-json", encoding="utf-8")
    assert reg.list_models() == []

    # Invalid schema returns empty registry without raising.
    path.write_text('{"models": "not-a-list"}', encoding="utf-8")
    assert reg.list_models() == []


def test_registry_register_enforces_case_insensitive_uniqueness_and_persists(
    tmp_path: Path,
) -> None:
    reg_path = tmp_path / "nested" / "model_registry.json"
    reg = ModelRegistry(reg_path)

    saved = reg.register(_make_ollama_entry(name="  Gemma  ", display_name="Gemma 3 4B Vision"))
    assert saved.name == "Gemma"
    assert saved.created_at and "T" in saved.created_at

    # Atomic save leaves no temporary file behind.
    assert reg_path.is_file()
    assert not reg_path.with_name(f".{reg_path.name}.tmp").exists()

    # Strict case-insensitive duplicate rejection.
    with pytest.raises(ValueError) as exc_info:
        reg.register(_make_ollama_entry(name="gemma", ollama_tag="gemma3:12b"))
    assert "A model named 'Gemma' already exists (Gemma 3 4B Vision)" in str(exc_info.value)

    with pytest.raises(ValueError):
        reg.register(_make_ollama_entry(name="GEMMA", ollama_tag="gemma3:12b"))

    # Reload via a fresh ModelRegistry instance.
    reloaded = ModelRegistry(reg_path)
    assert reloaded.name_exists("gemma") is True
    assert reloaded.name_exists("GEMMA") is True
    fetched = reloaded.get("gemma")
    assert fetched is not None
    assert fetched.name == "Gemma"
    assert fetched.ollama_tag == "gemma3:4b-it-q8_0"
    assert len(reloaded.list_models()) == 1


def test_registry_rename_updates_default_and_rejects_duplicates(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "registry.json")
    reg.register(_make_ollama_entry(name="gemma", ollama_tag="gemma3:4b"))
    reg.register(_make_ollama_entry(name="qwen", ollama_tag="qwen2.5vl:7b"))
    reg.mark_loaded("gemma", set_default=True)

    # Renaming default model updates default_model too.
    renamed = reg.rename("GEMMA", "gemma-fast")
    assert renamed.name == "gemma-fast"
    default_entry = reg.get_default()
    assert default_entry is not None and default_entry.name == "gemma-fast"
    assert reg.get("gemma") is None
    assert reg.get("gemma-fast") is not None

    # Case-only rename of the same model is permitted.
    recased = reg.rename("gemma-fast", "Gemma-Fast")
    assert recased.name == "Gemma-Fast"
    assert reg.get_default() is not None and reg.get_default().name == "Gemma-Fast"

    # Renaming to an already-taken name (case-insensitive) raises ValueError.
    with pytest.raises(ValueError, match="already exists"):
        reg.rename("Gemma-Fast", "QWEN")

    # Renaming a non-existent model raises KeyError.
    with pytest.raises(KeyError):
        reg.rename("does-not-exist", "new-name")

    # Renaming to a reserved name raises ValueError.
    with pytest.raises(ValueError, match="reserved"):
        reg.rename("Gemma-Fast", "list")


def test_registry_remove_and_default_cleanup(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "registry.json")
    reg.register(_make_ollama_entry(name="gemma", ollama_tag="gemma3:4b"))
    reg.register(_make_ollama_entry(name="qwen", ollama_tag="qwen2.5vl:7b"))
    reg.mark_loaded("gemma", set_default=True)

    assert reg.remove("missing") is False
    assert reg.remove("GEMMA") is True
    assert reg.get("gemma") is None
    assert reg.get_default() is None
    assert [m.name for m in reg.list_models()] == ["qwen"]


def test_registry_find_by_artifact_and_mark_loaded(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "registry.json")
    gguf_file = tmp_path / "models" / "qwen.gguf"
    gguf_file.parent.mkdir(parents=True)
    gguf_file.write_bytes(b"GGUF")

    reg.register(_make_ollama_entry(name="gemma", ollama_tag="Gemma3:4B-it-q8_0"))
    reg.register(_make_gguf_entry(name="qwen-gguf", gguf_path=str(gguf_file)))

    found_ollama = reg.find_by_artifact(ollama_tag="gemma3:4b-it-q8_0")
    assert found_ollama is not None and found_ollama.name == "gemma"

    unnormalized = str(tmp_path / "models" / "." / "qwen.gguf")
    found_gguf = reg.find_by_artifact(gguf_path=unnormalized)
    assert found_gguf is not None and found_gguf.name == "qwen-gguf"

    assert reg.find_by_artifact(ollama_tag="nonexistent:7b") is None
    assert reg.find_by_artifact() is None

    loaded = reg.mark_loaded("QWEN-GGUF", set_default=True)
    assert loaded is not None
    assert loaded.last_loaded_at is not None and "T" in loaded.last_loaded_at
    assert reg.get_default() is not None and reg.get_default().name == "qwen-gguf"
    assert reg.mark_loaded("unknown") is None


def test_verify_artifact_exists_gguf_and_endpoint(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "registry.json")

    gguf_file = tmp_path / "model.gguf"
    mmproj_file = tmp_path / "mmproj.gguf"
    gguf_file.write_bytes(b"GGUF")
    mmproj_file.write_bytes(b"GGUF")

    entry = _make_gguf_entry(gguf_path=str(gguf_file), mmproj_path=str(mmproj_file))
    ok, msg = reg.verify_artifact_exists(entry)
    assert ok is True
    assert "model.gguf" in msg

    # Missing mmproj should fail verification.
    mmproj_file.unlink()
    ok_mm, msg_mm = reg.verify_artifact_exists(entry)
    assert ok_mm is False
    assert "mmproj" in msg_mm.lower()

    # Deleted GGUF should fail verification.
    gguf_file.unlink()
    ok_del, msg_del = reg.verify_artifact_exists(entry)
    assert ok_del is False
    assert "not found" in msg_del.lower()

    # Endpoint always succeeds.
    ok_ep, msg_ep = reg.verify_artifact_exists(_make_endpoint_entry())
    assert ok_ep is True
    assert msg_ep == "External endpoint"


def test_verify_artifact_exists_ollama_api_and_manifest_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg = ModelRegistry(tmp_path / "registry.json")
    entry = _make_ollama_entry(name="gemma", ollama_tag="gemma3:4b-it-q8_0")

    # 1) Found via mocked /api/tags.
    def handler_found(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://127.0.0.1:11434/api/tags"
        return httpx.Response(
            200,
            json={"models": [{"name": "gemma3:4b-it-q8_0"}, {"name": "llava:latest"}]},
        )

    with httpx.Client(transport=httpx.MockTransport(handler_found)) as client:
        ok, msg = reg.verify_artifact_exists(entry, probe_ollama=True, http_client=client)
    assert ok is True
    assert "gemma3:4b-it-q8_0" in msg

    # 2) Not found via mocked /api/tags.
    def handler_missing(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "other:7b"}]})

    with httpx.Client(transport=httpx.MockTransport(handler_missing)) as client:
        ok_miss, msg_miss = reg.verify_artifact_exists(entry, probe_ollama=True, http_client=client)
    assert ok_miss is False
    assert "not found" in msg_miss.lower()

    # 3) HTTP unreachable -> falls back to $OLLAMA_MODELS/manifests.
    manifest_file = (
        tmp_path
        / "ollama_models"
        / "manifests"
        / "registry.ollama.ai"
        / "library"
        / "gemma3"
        / "4b-it-q8_0"
    )
    manifest_file.parent.mkdir(parents=True)
    manifest_file.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "ollama_models"))

    def handler_down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler_down)) as client:
        ok_fb, msg_fb = reg.verify_artifact_exists(entry, probe_ollama=True, http_client=client)
    assert ok_fb is True
    assert "manifest" in msg_fb.lower()

    # Delete manifest -> offline fallback reports missing.
    manifest_file.unlink()
    with httpx.Client(transport=httpx.MockTransport(handler_down)) as client:
        ok_fb_miss, _ = reg.verify_artifact_exists(entry, probe_ollama=True, http_client=client)
    assert ok_fb_miss is False

    # 4) PermissionError on manifests returns optimistic True with clear message.
    monkeypatch.setattr(
        "kantan.inference.model_registry._resolve_ollama_manifests_root",
        lambda: (None, True),
    )
    with httpx.Client(transport=httpx.MockTransport(handler_down)) as client:
        ok_perm, msg_perm = reg.verify_artifact_exists(entry, probe_ollama=True, http_client=client)
    assert ok_perm is True
    assert msg_perm == "Manifest access restricted; assuming Ollama tag is available"


# ---------------------------------------------------------------------------
# 3. RuntimeManager VRAM eviction, warming, /unload, and load_registered_model
# ---------------------------------------------------------------------------


def test_runtime_manager_unload_and_warm_ollama_model() -> None:
    recorded: list[tuple[str, str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8")) if request.content else {}
        recorded.append((request.method, str(request.url), payload))
        return httpx.Response(200, json={"done": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        mgr = RuntimeManager(http_client=client)
        mgr._active_ollama_tag = "gemma3:4b-it-q8_0"
        mgr._active_ollama_url = "http://127.0.0.1:11434"

        warm_ok, warm_msg = mgr.warm_ollama_model("gemma3:4b-it-q8_0", keep_alive="15m")
        assert warm_ok is True
        assert warm_msg == "Loaded into GPU VRAM"

        # Unloading a different tag does not clear _active_ollama_tag.
        assert mgr.unload_ollama_model("other:7b") is True
        assert mgr.active_ollama_tag == "gemma3:4b-it-q8_0"

        # Unloading the active tag clears _active_ollama_tag.
        assert mgr.unload_ollama_model("gemma3:4b-it-q8_0") is True
        assert mgr.active_ollama_tag is None

    assert recorded == [
        (
            "POST",
            "http://127.0.0.1:11434/api/generate",
            {"model": "gemma3:4b-it-q8_0", "prompt": "", "keep_alive": "15m"},
        ),
        (
            "POST",
            "http://127.0.0.1:11434/api/generate",
            {"model": "other:7b", "prompt": "", "keep_alive": 0},
        ),
        (
            "POST",
            "http://127.0.0.1:11434/api/generate",
            {"model": "gemma3:4b-it-q8_0", "prompt": "", "keep_alive": 0},
        ),
    ]


def test_runtime_manager_unload_and_warm_handle_http_errors_gracefully() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with httpx.Client(transport=httpx.MockTransport(failing_handler)) as client:
        mgr = RuntimeManager(http_client=client)
        mgr._active_ollama_tag = "gemma3:4b"
        assert mgr.unload_ollama_model("gemma3:4b") is False
        assert mgr.active_ollama_tag is None

        warm_ok, warm_err = mgr.warm_ollama_model("gemma3:4b")
        assert warm_ok is False
        assert "connection refused" in warm_err


def test_runtime_manager_unload_all_scenarios() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"done": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        mgr = RuntimeManager(http_client=client)

        # 1) Nothing active.
        assert mgr.unload_all() == "No active local model to unload."

        # 2) Ollama active.
        mgr._active_ollama_tag = "gemma3:4b-it-q8_0"
        mgr._active_ollama_url = "http://127.0.0.1:11434"
        msg_ollama = mgr.unload_all()
        assert msg_ollama == "Unloaded gemma3:4b-it-q8_0 from VRAM."
        assert mgr.active_ollama_tag is None
        assert calls == [{"model": "gemma3:4b-it-q8_0", "prompt": "", "keep_alive": 0}]

        # 3) Managed llama-server active.
        fake_proc = _FakePopen(["llama-server"], pid=7777)
        mgr._proc = fake_proc  # type: ignore[assignment]
        mgr._port = 8080
        msg_gguf = mgr.unload_all()
        assert msg_gguf == "Stopped managed llama-server."
        assert fake_proc.terminated is True
        assert mgr.managed_pid is None


def test_runtime_manager_vram_eviction_switching_ollama_a_to_ollama_b() -> None:
    events: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        events.append((request.method, str(request.url), body))
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "model-a"}, {"id": "model-b"}]})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    cfg = _make_config()
    entry_a = _make_ollama_entry(name="alpha", ollama_tag="gemma3:4b")
    entry_b = _make_ollama_entry(name="beta", ollama_tag="qwen2.5vl:7b")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        mgr = RuntimeManager(http_client=client)

        # Load A (no prior eviction, warms A).
        res_a = mgr.load_registered_model(cfg, entry_a, warm_ollama=True)
        assert res_a.ok is True
        assert cfg.active_alias == "alpha"
        assert cfg.model == "gemma3:4b"
        assert mgr.active_ollama_tag == "gemma3:4b"
        assert "Loaded into GPU VRAM" in res_a.detail

        events.clear()

        # Switch A -> B: MUST evict A with keep_alive=0 BEFORE probing/warming B!
        res_b = mgr.load_registered_model(cfg, entry_b, warm_ollama=True)
        assert res_b.ok is True
        assert cfg.active_alias == "beta"
        assert cfg.model == "qwen2.5vl:7b"
        assert mgr.active_ollama_tag == "qwen2.5vl:7b"
        assert "Loaded into GPU VRAM" in res_b.detail

    assert events == [
        (
            "POST",
            "http://127.0.0.1:11434/api/generate",
            {"model": "gemma3:4b", "prompt": "", "keep_alive": 0},
        ),
        ("GET", "http://127.0.0.1:11434/v1/models", None),
        (
            "POST",
            "http://127.0.0.1:11434/api/generate",
            {"model": "qwen2.5vl:7b", "prompt": "", "keep_alive": "15m"},
        ),
    ]


def test_runtime_manager_vram_eviction_switching_ollama_to_gguf_and_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str, dict[str, Any] | None]] = []
    spawned: list[_FakePopen] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakePopen:
        assert kwargs.get("shell") is False
        proc = _FakePopen(cmd, pid=6200 + len(spawned))
        spawned.append(proc)
        return proc

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        events.append((request.method, str(request.url), body))
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "served-model"}]})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    monkeypatch.setattr("kantan.inference.runtime_mgr.subprocess.Popen", fake_popen)
    monkeypatch.setattr("kantan.inference.runtime_mgr.time.sleep", lambda _s: None)

    cfg = _make_config()
    ollama_entry = _make_ollama_entry(name="gemma", ollama_tag="gemma3:4b-it-q8_0")
    gguf_entry = _make_gguf_entry(
        name="qwen-gguf",
        gguf_path="/models/qwen2.5-vl-7b-q4_k_m.gguf",
        mmproj_path="/models/mmproj-f16.gguf",
        gpu_layers=20,
        context_tokens=24576,
        use_cpu_moe=True,
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        mgr = RuntimeManager(http_client=client)

        # 1) Load Ollama without warm-up.
        act_ollama = mgr.load_registered_model(cfg, ollama_entry, warm_ollama=False)
        assert act_ollama.ok is True
        assert mgr.active_ollama_tag == "gemma3:4b-it-q8_0"
        assert cfg.active_alias == "gemma"
        events.clear()

        # 2) Switch Ollama -> GGUF: evicts Ollama (keep_alive: 0) BEFORE spawning llama-server!
        act_gguf = mgr.load_registered_model(
            cfg,
            gguf_entry,
            start_llama_server=True,
            port=8095,
            executable="/opt/llama/llama-server",
        )
        assert act_gguf.ok is True
        assert act_gguf.backend == "gguf"
        assert act_gguf.managed_server_pid == 6200
        assert cfg.active_alias == "qwen-gguf"
        assert cfg.base_url == "http://127.0.0.1:8095/v1"
        assert mgr.active_ollama_tag is None
        assert len(spawned) == 1

        cmd = act_gguf.launch_command
        assert cmd[cmd.index("-ngl") + 1] == "20"
        assert cmd[cmd.index("-c") + 1] == "24576"
        assert "--cpu-moe" in cmd
        assert "--mmproj" in cmd

        # Confirm Ollama unload occurred before llama-server readiness poll.
        assert events[0] == (
            "POST",
            "http://127.0.0.1:11434/api/generate",
            {"model": "gemma3:4b-it-q8_0", "prompt": "", "keep_alive": 0},
        )
        assert events[1] == ("GET", "http://127.0.0.1:8095/v1/models", None)

        # 3) Switch GGUF -> Ollama: stops managed llama-server!
        act_back = mgr.load_registered_model(cfg, ollama_entry, warm_ollama=True)
        assert act_back.ok is True
        assert spawned[0].terminated is True
        assert mgr.managed_pid is None
        assert mgr.active_ollama_tag == "gemma3:4b-it-q8_0"
        assert cfg.active_alias == "gemma"


def test_runtime_manager_load_registered_endpoint_and_manual_gguf() -> None:
    cfg = _make_config()
    mgr = RuntimeManager()

    # Endpoint entry.
    ep_entry = _make_endpoint_entry(
        name="studio",
        endpoint_url="http://127.0.0.1:1234/v1/",
        model_id="qwen2.5-vl-7b-instruct",
    )
    ep_act = mgr.load_registered_model(cfg, ep_entry)
    assert ep_act.ok is True
    assert ep_act.backend == "endpoint"
    assert cfg.base_url == "http://127.0.0.1:1234/v1"
    assert cfg.model == "qwen2.5-vl-7b-instruct"
    assert cfg.active_alias == "studio"

    # Manual GGUF entry (start_llama_server=False) respects RegisteredModel tuning params.
    gguf_entry = _make_gguf_entry(
        name="manual-gguf",
        gguf_path="/models/custom.gguf",
        mmproj_path=None,
        gpu_layers=-1,
        context_tokens=32768,
        use_cpu_moe=True,
    )
    gguf_act = mgr.load_registered_model(cfg, gguf_entry, start_llama_server=False, port=8089)
    assert gguf_act.ok is True
    assert gguf_act.backend == "gguf"
    assert cfg.active_alias == "manual-gguf"
    assert gguf_act.launch_command[gguf_act.launch_command.index("-ngl") + 1] == "999"
    assert gguf_act.launch_command[gguf_act.launch_command.index("-c") + 1] == "32768"
    assert "--cpu-moe" in gguf_act.launch_command
    assert "--mmproj" not in gguf_act.launch_command


def test_build_llama_server_command_direct_overrides() -> None:
    cmd = build_llama_server_command(
        gguf_path=Path("/models/m.gguf"),
        gpu_layers=12,
        context_tokens=8192,
        use_cpu_moe=True,
        port=8081,
    )
    assert cmd[cmd.index("-ngl") + 1] == "12"
    assert cmd[cmd.index("-c") + 1] == "8192"
    assert "--cpu-moe" in cmd
    assert cmd[cmd.index("--port") + 1] == "8081"


def test_activate_ollama_direct_evicts_previous_tag() -> None:
    calls: list[tuple[str, str, dict[str, Any] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, str(request.url), body))
        return httpx.Response(200, json={"data": [{"id": "ok"}]})

    cfg = _make_config()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        mgr = RuntimeManager(http_client=client)
        mgr.activate_ollama(cfg, "model-a", check_health=False)
        assert mgr.active_ollama_tag == "model-a"
        assert calls == []

        # Re-activating the same tag does NOT evict.
        mgr.activate_ollama(cfg, "model-a", check_health=False)
        assert calls == []

        # Switching to a different tag evicts model-a first.
        mgr.activate_ollama(cfg, "model-b", check_health=True)
        assert mgr.active_ollama_tag == "model-b"

    assert calls == [
        (
            "POST",
            "http://127.0.0.1:11434/api/generate",
            {"model": "model-a", "prompt": "", "keep_alive": 0},
        ),
        ("GET", "http://127.0.0.1:11434/v1/models", None),
    ]
