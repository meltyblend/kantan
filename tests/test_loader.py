"""Unit and integration tests for post-download model naming and `/load` command handlers."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import httpx
from rich.console import Console

from kantan.config import KantanConfig
from kantan.inference.bestfit import run_bestfit
from kantan.inference.loader import (
    load_model_command,
    prompt_and_register_model,
    remove_model_alias_command,
    rename_model_command,
    render_registered_models,
    unload_model_command,
)
from kantan.inference.model_registry import ModelRegistry
from kantan.inference.models import (
    ActivationResult,
    DownloadPlan,
    DownloadResult,
    GPUInfo,
    HardwareProfile,
    InstalledModel,
    LocalSourceKind,
    RegisteredModel,
    RuntimeBackend,
    RuntimeInfo,
)
from kantan.inference.runtime_mgr import RuntimeManager


def _rtx_4070_super_hw() -> HardwareProfile:
    """Return a synthetic RTX 4070 SUPER hardware profile for offline tests."""
    return HardwareProfile(
        platform="win32",
        cpu_cores=16,
        ram_total_mb=32768,
        ram_available_mb=22528,
        gpus=[
            GPUInfo(
                index=0,
                name="NVIDIA GeForce RTX 4070 SUPER",
                vendor="nvidia",
                vram_total_mb=12282,
                vram_free_mb=10342,
                driver_version="566.03",
            )
        ],
        disk_free_bytes=120 * 1024**3,
        disk_path="C:\\Users\\test\\.kantan\\models",
        runtimes={
            "ollama": RuntimeInfo(
                name="ollama",
                installed=True,
                running=True,
                executable="ollama.exe",
                endpoint_url="http://127.0.0.1:11434/v1",
            ),
            "llama_server": RuntimeInfo(
                name="llama_server",
                installed=True,
                running=False,
                executable="llama-server.exe",
                endpoint_url="http://127.0.0.1:8080/v1",
            ),
        },
    )


def _make_ollama_mock_client(
    available_tags: list[str],
    recorded_requests: list[tuple[str, str, dict[str, object] | None]],
) -> httpx.Client:
    """Build an offline mock httpx.Client simulating Ollama `/v1/models` and `/api/generate`."""

    def handler(request: httpx.Request) -> httpx.Response:
        body: dict[str, object] | None = None
        if request.content:
            body = json.loads(request.content.decode("utf-8"))
        recorded_requests.append((request.method, str(request.url), body))

        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": tag} for tag in available_tags]},
            )
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": tag, "model": tag} for tag in available_tags]},
            )
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404, json={"error": "not found"})

    return httpx.Client(transport=httpx.MockTransport(handler))


def _write_fake_ollama_manifest(models_root: Path, model_name: str, tag: str) -> None:
    """Create an offline Ollama library manifest file so `verify_artifact_exists` finds it."""
    manifest_file = (
        models_root / "manifests" / "registry.ollama.ai" / "library" / model_name / tag
    )
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    manifest_file.write_text("{}", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. prompt_and_register_model tests
# ---------------------------------------------------------------------------


def test_prompt_and_register_custom_name_accepted_and_saved(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    console = Console(record=True, width=100)
    answers = iter(["fast"])

    saved = prompt_and_register_model(
        reg,
        backend="ollama",
        model_id="gemma3-4b",
        display_name="Gemma 3 4B",
        ollama_tag="gemma3:4b",
        quantization="Q4_K_M",
        console=console,
        input_fn=lambda _prompt: next(answers),
    )

    assert saved is not None
    assert saved.name == "fast"
    assert saved.ollama_tag == "gemma3:4b"
    assert saved.quantization == "Q4_K_M"
    assert reg.get("fast") is not None
    rendered = console.export_text()
    assert "Saved as fast" in rendered
    assert "/load fast" in rendered


def test_prompt_and_register_blank_enter_accepts_suggested_default(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    console = Console(record=True, width=100)
    seen_prompts: list[str] = []

    def fake_input(prompt: str) -> str:
        seen_prompts.append(prompt)
        return ""

    saved = prompt_and_register_model(
        reg,
        backend="ollama",
        model_id="gemma3-4b",
        display_name="Gemma 3 4B",
        ollama_tag="gemma3:4b",
        quantization="Q4_K_M",
        console=console,
        input_fn=fake_input,
        set_default=True,
    )

    assert saved is not None
    assert saved.name == "gemma3-4b"
    assert len(seen_prompts) == 1
    assert "press Enter for 'gemma3-4b'" in seen_prompts[0]
    default_entry = reg.get_default()
    assert default_entry is not None
    assert default_entry.name == "gemma3-4b"


def test_prompt_and_register_eof_accepts_suggested_and_ctrl_c_cancels(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    console = Console(record=True, width=100)

    def raise_eof(_prompt: str) -> str:
        raise EOFError

    saved = prompt_and_register_model(
        reg,
        backend="ollama",
        model_id="gemma3-4b",
        display_name="Gemma 3 4B",
        ollama_tag="gemma3:4b",
        console=console,
        input_fn=raise_eof,
    )
    assert saved is not None
    assert saved.name == "gemma3-4b"

    def raise_interrupt(_prompt: str) -> str:
        raise KeyboardInterrupt

    cancelled = prompt_and_register_model(
        reg,
        backend="ollama",
        model_id="qwen2.5-vl-7b",
        display_name="Qwen 2.5 VL 7B",
        ollama_tag="qwen2.5vl:7b",
        console=console,
        input_fn=raise_interrupt,
    )
    assert cancelled is None
    assert reg.get("qwen2.5-vl-7b") is None


def test_prompt_and_register_rejects_case_insensitive_duplicate_and_reprompts(
    tmp_path: Path,
) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    reg.register(
        RegisteredModel(
            name="gemma",
            backend="ollama",
            model_id="gemma3-4b",
            display_name="Gemma 3 4B",
            ollama_tag="gemma3:4b",
        )
    )
    console = Console(record=True, width=110)
    answers = iter(["Gemma", "GEMMA", "gemma-vision"])

    saved = prompt_and_register_model(
        reg,
        backend="ollama",
        model_id="gemma3-12b",
        display_name="Gemma 3 12B",
        ollama_tag="gemma3:12b",
        console=console,
        input_fn=lambda _p: next(answers),
    )

    assert saved is not None
    assert saved.name == "gemma-vision"
    text = console.export_text()
    assert "A model named 'gemma' already exists (Gemma 3 4B)" in text
    assert len(reg.list_models()) == 2


def test_prompt_and_register_rejects_reserved_and_invalid_names_and_reprompts(
    tmp_path: Path,
) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    console = Console(record=True, width=110)
    answers = iter(["unload", "list", "bad name!", "vision-pro"])

    saved = prompt_and_register_model(
        reg,
        backend="ollama",
        model_id="qwen2.5-vl-7b",
        display_name="Qwen 2.5 VL 7B",
        ollama_tag="qwen2.5vl:7b",
        console=console,
        input_fn=lambda _p: next(answers),
    )

    assert saved is not None
    assert saved.name == "vision-pro"
    text = console.export_text()
    assert "reserved" in text.lower()
    assert "Invalid model name" in text


def test_prompt_and_register_second_same_family_suggests_unique_defaults(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    console = Console(record=True, width=100)

    first = prompt_and_register_model(
        reg,
        backend="ollama",
        model_id="gemma3-4b",
        display_name="Gemma 3 4B",
        ollama_tag="gemma3:4b",
        quantization="Q4_K_M",
        console=console,
        input_fn=lambda _p: "",
    )
    assert first is not None
    assert first.name == "gemma3-4b"

    second = prompt_and_register_model(
        reg,
        backend="gguf",
        model_id="gemma3-4b",
        display_name="Gemma 3 4B",
        gguf_path=str(tmp_path / "gemma3-4b-q4_k_m.gguf"),
        quantization="Q4_K_M",
        console=console,
        input_fn=lambda _p: "",
    )
    assert second is not None
    assert second.name == "gemma3-4b-q4_k_m"

    third = prompt_and_register_model(
        reg,
        backend="gguf",
        model_id="gemma3-4b",
        display_name="Gemma 3 4B",
        gguf_path=str(tmp_path / "gemma3-4b-alt.gguf"),
        quantization="Q4_K_M",
        console=console,
        input_fn=lambda _p: "",
    )
    assert third is not None
    assert third.name == "gemma3-4b-2"


def test_prompt_and_register_existing_artifact_returns_without_prompting(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    reg.register(
        RegisteredModel(
            name="daily",
            backend="ollama",
            model_id="gemma3-4b",
            display_name="Gemma 3 4B",
            ollama_tag="gemma3:4b",
        )
    )
    console = Console(record=True, width=100)
    prompt_called = False

    def should_not_prompt(_p: str) -> str:
        nonlocal prompt_called
        prompt_called = True
        return "other"

    existing = prompt_and_register_model(
        reg,
        backend="ollama",
        model_id="gemma3-4b",
        display_name="Gemma 3 4B",
        ollama_tag="gemma3:4b",
        console=console,
        input_fn=should_not_prompt,
    )

    assert prompt_called is False
    assert existing is not None
    assert existing.name == "daily"
    assert "Model is already named 'daily'." in console.export_text()


# ---------------------------------------------------------------------------
# 2. render_registered_models & /load list tests
# ---------------------------------------------------------------------------


def test_load_bare_and_list_render_empty_guidance_and_table(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    rt_mgr = RuntimeManager()

    empty_console = Console(record=True, width=110)
    res_empty = load_model_command(
        cfg,
        "",
        registry=reg,
        runtime_manager=rt_mgr,
        console=empty_console,
        probe_network=False,
    )
    assert res_empty is None
    empty_text = empty_console.export_text()
    assert "No named models yet." in empty_text
    assert "/bestfit" in empty_text
    assert "/bestfit local" in empty_text

    reg.register(
        RegisteredModel(
            name="fast",
            backend="ollama",
            model_id="gemma3-4b",
            display_name="Gemma 3 4B",
            ollama_tag="gemma3:4b",
            quantization="Q4_K_M",
        )
    )
    reg.mark_loaded("fast", set_default=True)
    cfg.active_alias = "fast"

    table_console = Console(record=True, width=110)
    res_list = load_model_command(
        cfg,
        "list",
        registry=reg,
        runtime_manager=rt_mgr,
        console=table_console,
        probe_network=False,
    )
    assert res_list is None
    table_text = table_console.export_text()
    assert "fast" in table_text
    assert "Gemma 3 4B" in table_text
    assert "ollama" in table_text
    assert "Q4_K_M" in table_text
    assert "Active" in table_text
    assert "Default" in table_text

    direct_console = Console(record=True, width=110)
    render_registered_models(reg, cfg, direct_console)
    assert "fast" in direct_console.export_text()


# ---------------------------------------------------------------------------
# 3. /load <name> for Ollama, GGUF, missing, stale artifact, unnamed fallback
# ---------------------------------------------------------------------------


def test_load_ollama_evicts_old_warms_gpu_and_updates_config(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    ollama_models_dir = tmp_path / "ollama_models"
    _write_fake_ollama_manifest(ollama_models_dir, "gemma3", "4b")
    _write_fake_ollama_manifest(ollama_models_dir, "qwen2.5vl", "7b")
    monkeypatch.setenv("OLLAMA_MODELS", str(ollama_models_dir))

    reg = ModelRegistry(tmp_path / "model_registry.json")
    reg.register(
        RegisteredModel(
            name="old-vlm",
            backend="ollama",
            model_id="qwen2.5-vl-7b",
            display_name="Qwen 2.5 VL 7B",
            ollama_tag="qwen2.5vl:7b",
            quantization="Q4_K_M",
        )
    )
    reg.register(
        RegisteredModel(
            name="fast",
            backend="ollama",
            model_id="gemma3-4b",
            display_name="Gemma 3 4B",
            ollama_tag="gemma3:4b",
            quantization="Q4_K_M",
        )
    )

    recorded: list[tuple[str, str, dict[str, object] | None]] = []
    client = _make_ollama_mock_client(["qwen2.5vl:7b", "gemma3:4b"], recorded)
    rt_mgr = RuntimeManager(http_client=client)
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")

    # Pre-activate old-vlm so loading "fast" must evict qwen2.5vl:7b first
    rt_mgr.activate_ollama(cfg, "qwen2.5vl:7b", check_health=False)
    cfg.active_alias = "old-vlm"

    # Mock verify_artifact_exists to return True offline even when probe_network=True
    monkeypatch.setattr(
        reg,
        "verify_artifact_exists",
        lambda entry, probe_ollama=True, **_kw: (True, f"Verified {entry.ollama_tag}"),
    )

    console = Console(record=True, width=110)
    act = load_model_command(
        cfg,
        "FAST --default",
        registry=reg,
        runtime_manager=rt_mgr,
        console=console,
        probe_network=True,
    )

    client.close()

    assert act is not None
    assert act.ok is True
    assert cfg.active_alias == "fast"
    assert cfg.model == "gemma3:4b"
    assert cfg.base_url == "http://127.0.0.1:11434/v1"

    # Verify old model eviction (keep_alive: 0) AND new model warm-up (keep_alive: "15m")
    gen_payloads = [
        body
        for method, url, body in recorded
        if method == "POST" and "/api/generate" in url
    ]
    assert any(
        p and p.get("model") == "qwen2.5vl:7b" and p.get("keep_alive") == 0
        for p in gen_payloads
    )
    assert any(
        p and p.get("model") == "gemma3:4b" and p.get("keep_alive") == "15m"
        for p in gen_payloads
    )

    default_entry = reg.get_default()
    assert default_entry is not None
    assert default_entry.name == "fast"
    loaded_entry = reg.get("fast")
    assert loaded_entry is not None and loaded_entry.last_loaded_at is not None

    text = console.export_text()
    assert "Model Loaded" in text
    assert "fast" in text
    assert "Ready! Start chatting at the > prompt." in text


def test_load_gguf_via_runtime_manager_and_handles_missing_server_binary(tmp_path: Path) -> None:
    gguf_file = tmp_path / "models" / "qwen-vl-Q4_K_M.gguf"
    mmproj_file = tmp_path / "models" / "mmproj-f16.gguf"
    gguf_file.parent.mkdir(parents=True, exist_ok=True)
    gguf_file.write_bytes(b"GGUF")
    mmproj_file.write_bytes(b"GGUF")

    reg = ModelRegistry(tmp_path / "model_registry.json")
    reg.register(
        RegisteredModel(
            name="local-qwen",
            backend="gguf",
            model_id="qwen2.5-vl-7b",
            display_name="Qwen 2.5 VL 7B",
            gguf_path=str(gguf_file),
            mmproj_path=str(mmproj_file),
            quantization="Q4_K_M",
            context_tokens=16384,
            gpu_layers=-1,
        )
    )

    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    rt_mgr = RuntimeManager()

    def fake_load_registered(
        config: KantanConfig,
        entry: RegisteredModel,
        *,
        warm_ollama: bool = True,
        start_llama_server: bool = True,
    ) -> ActivationResult:
        assert start_llama_server is True
        config.base_url = "http://127.0.0.1:8080/v1"
        config.model = gguf_file.stem
        config.active_alias = entry.name
        return ActivationResult(
            ok=True,
            backend="gguf",
            base_url="http://127.0.0.1:8080/v1",
            model_name=gguf_file.stem,
            managed_server_pid=4242,
            detail="llama-server ready (PID 4242)",
        )

    rt_mgr.load_registered_model = MagicMock(side_effect=fake_load_registered)

    console = Console(record=True, width=110)
    act = load_model_command(
        cfg,
        "local-qwen",
        registry=reg,
        runtime_manager=rt_mgr,
        console=console,
        probe_network=False,
    )

    assert act is not None
    assert act.ok is True
    assert act.managed_server_pid == 4242
    assert cfg.active_alias == "local-qwen"
    assert cfg.base_url == "http://127.0.0.1:8080/v1"
    text = console.export_text()
    assert "Model Loaded" in text
    assert "4242" in text
    assert "Ready! Start chatting at the > prompt." in text

    # Also verify failure panel includes manual launch command when llama-server is missing
    rt_mgr.load_registered_model = MagicMock(
        return_value=ActivationResult(
            ok=False,
            backend="gguf",
            base_url="http://127.0.0.1:8080/v1",
            model_name=gguf_file.stem,
            launch_command=["llama-server", "--host", "127.0.0.1", "-m", str(gguf_file)],
            detail="llama-server not found on PATH.",
        )
    )
    err_console = Console(record=True, width=110)
    err_act = load_model_command(
        cfg,
        "local-qwen",
        registry=reg,
        runtime_manager=rt_mgr,
        console=err_console,
        probe_network=False,
    )
    assert err_act is not None and err_act.ok is False
    err_text = err_console.export_text()
    assert "llama-server not found on PATH." in err_text
    assert "llama-server --host 127.0.0.1" in err_text


def test_load_missing_model_shows_error_and_lists_existing_names(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    reg.register(
        RegisteredModel(
            name="gemma-fast",
            backend="ollama",
            model_id="gemma3-4b",
            display_name="Gemma 3 4B",
            ollama_tag="gemma3:4b",
        )
    )
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    rt_mgr = RuntimeManager()
    console = Console(record=True, width=110)

    act = load_model_command(
        cfg,
        "does-not-exist",
        registry=reg,
        runtime_manager=rt_mgr,
        console=console,
        probe_network=False,
        discover_local_fn=lambda *_args: [],
    )

    assert act is None
    text = console.export_text()
    assert "No saved model named 'does-not-exist'." in text
    assert "gemma-fast" in text


def test_load_stale_gguf_artifact_prompts_and_removes_on_yes(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    gguf_file = tmp_path / "models" / "deleted-model.gguf"
    gguf_file.parent.mkdir(parents=True, exist_ok=True)
    gguf_file.write_bytes(b"GGUF")

    reg = ModelRegistry(tmp_path / "model_registry.json")
    reg.register(
        RegisteredModel(
            name="stale-gguf",
            backend="gguf",
            model_id="stale-7b",
            display_name="Stale 7B",
            gguf_path=str(gguf_file),
        )
    )
    # Delete GGUF artifact externally
    gguf_file.unlink()

    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    cfg.active_alias = "stale-gguf"
    rt_mgr = RuntimeManager()

    # First decline removal ("n") -> alias remains
    console_keep = Console(record=True, width=110)
    res_keep = load_model_command(
        cfg,
        "stale-gguf",
        registry=reg,
        runtime_manager=rt_mgr,
        console=console_keep,
        input_fn=lambda _p: "n",
        probe_network=False,
    )
    assert res_keep is None
    assert reg.get("stale-gguf") is not None
    assert "Model artifact missing:" in console_keep.export_text()

    # Now confirm removal ("y") via console.input to also verify [y/N] brackets are escaped
    console_rm = Console(record=True, width=110)
    seen_prompts: list[str] = []

    def fake_console_input(prompt: str = "") -> str:
        console_rm.print(prompt, end="")
        seen_prompts.append(prompt)
        return "y"

    monkeypatch.setattr(console_rm, "input", fake_console_input)

    res_rm = load_model_command(
        cfg,
        "stale-gguf",
        registry=reg,
        runtime_manager=rt_mgr,
        console=console_rm,
        probe_network=False,
    )
    assert res_rm is None
    assert reg.get("stale-gguf") is None
    assert cfg.active_alias is None
    rm_text = console_rm.export_text()
    assert "[y/N]" in rm_text
    assert "Removed stale alias stale-gguf" in rm_text


def test_load_fallback_unnamed_local_model_register_and_skip_flows(tmp_path: Path) -> None:
    gguf_file = tmp_path / "models" / "Qwen2.5-VL-7B-Q4_K_M.gguf"
    gguf_file.parent.mkdir(parents=True, exist_ok=True)
    gguf_file.write_bytes(b"GGUF")

    unnamed_local = InstalledModel(
        id="gguf:qwen2.5-vl-7b",
        display_name="Qwen 2.5 VL 7B",
        backend="gguf",
        source=LocalSourceKind.KANTAN,
        gguf_path=str(gguf_file),
        quantization="Q4_K_M",
        size_bytes=4 * 1024**3,
        has_vision=True,
    )

    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    rt_mgr = RuntimeManager()

    def fake_load(
        config: KantanConfig,
        entry: RegisteredModel,
        *,
        warm_ollama: bool = True,
        start_llama_server: bool = True,
    ) -> ActivationResult:
        config.base_url = "http://127.0.0.1:8080/v1"
        config.model = gguf_file.stem
        config.active_alias = entry.name
        return ActivationResult(
            ok=True,
            backend="gguf",
            base_url="http://127.0.0.1:8080/v1",
            model_name=gguf_file.stem,
            managed_server_pid=9001,
            detail="Ready",
        )

    rt_mgr.load_registered_model = MagicMock(side_effect=fake_load)

    # Branch 1: user declines registering, model still loads cleanly
    reg_skip = ModelRegistry(tmp_path / "reg_skip.json")
    console_skip = Console(record=True, width=110)
    act_skip = load_model_command(
        cfg,
        "Qwen2.5-VL-7B-Q4_K_M",
        registry=reg_skip,
        runtime_manager=rt_mgr,
        console=console_skip,
        input_fn=lambda _p: "n",
        probe_network=False,
        discover_local_fn=lambda *_args: [unnamed_local],
    )
    assert act_skip is not None and act_skip.ok is True
    assert reg_skip.list_models() == []
    assert cfg.active_alias is None
    assert "Found unnamed local model 'Qwen 2.5 VL 7B'." in console_skip.export_text()

    # Branch 2: user chooses to name it -> registered AND loaded under new alias
    reg_save = ModelRegistry(tmp_path / "reg_save.json")
    console_save = Console(record=True, width=110)
    answers = iter(["y", "my-qwen"])
    act_save = load_model_command(
        cfg,
        "Qwen2.5-VL-7B-Q4_K_M",
        registry=reg_save,
        runtime_manager=rt_mgr,
        console=console_save,
        input_fn=lambda _p: next(answers),
        probe_network=False,
        discover_local_fn=lambda *_args: [unnamed_local],
    )
    assert act_save is not None and act_save.ok is True
    assert cfg.active_alias == "my-qwen"
    saved = reg_save.get("my-qwen")
    assert saved is not None
    assert saved.gguf_path == str(gguf_file)
    assert saved.last_loaded_at is not None


# ---------------------------------------------------------------------------
# 4. /unload, /rename, /remove tests
# ---------------------------------------------------------------------------


def test_unload_model_command_clears_active_alias_and_evicts_vram(tmp_path: Path) -> None:
    recorded: list[tuple[str, str, dict[str, object] | None]] = []
    client = _make_ollama_mock_client(["gemma3:4b"], recorded)
    rt_mgr = RuntimeManager(http_client=client)
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    rt_mgr.activate_ollama(cfg, "gemma3:4b", check_health=False)
    cfg.active_alias = "fast"

    console = Console(record=True, width=100)
    msg = unload_model_command(cfg, rt_mgr, console)
    client.close()

    assert "Unloaded gemma3:4b from VRAM." in msg
    assert cfg.active_alias is None
    assert rt_mgr.active_ollama_tag is None
    assert "Unloaded gemma3:4b from VRAM." in console.export_text()

    # Also test dispatching via load_model_command("unload")
    reg = ModelRegistry(tmp_path / "model_registry.json")
    console2 = Console(record=True, width=100)
    res = load_model_command(
        cfg,
        "unload",
        registry=reg,
        runtime_manager=rt_mgr,
        console=console2,
        probe_network=False,
    )
    assert res is None
    assert "No active local model to unload." in console2.export_text()


def test_rename_model_command_success_duplicate_and_missing(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    reg.register(
        RegisteredModel(
            name="fast",
            backend="ollama",
            model_id="gemma3-4b",
            display_name="Gemma 3 4B",
            ollama_tag="gemma3:4b",
        )
    )
    reg.register(
        RegisteredModel(
            name="smart",
            backend="ollama",
            model_id="qwen2.5-vl-7b",
            display_name="Qwen 2.5 VL 7B",
            ollama_tag="qwen2.5vl:7b",
        )
    )
    reg.mark_loaded("fast", set_default=True)

    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    cfg.active_alias = "fast"
    console = Console(record=True, width=110)

    # Duplicate rename rejected (case-insensitive)
    dup = rename_model_command("fast", "SMART", registry=reg, config=cfg, console=console)
    assert dup is None
    assert cfg.active_alias == "fast"
    assert "already exists" in console.export_text()

    # Missing source rejected cleanly
    missing = rename_model_command("ghost", "newname", registry=reg, config=cfg, console=console)
    assert missing is None
    assert "not registered" in console.export_text()

    # Valid rename succeeds and updates active_alias + default_model
    updated = rename_model_command("fast", "turbo", registry=reg, config=cfg, console=console)
    assert updated is not None
    assert updated.name == "turbo"
    assert cfg.active_alias == "turbo"
    assert reg.get("fast") is None
    assert reg.get("turbo") is not None
    default_entry = reg.get_default()
    assert default_entry is not None and default_entry.name == "turbo"

    # Dispatch via load_model_command("rename turbo speed")
    rt_mgr = RuntimeManager()
    load_model_command(
        cfg,
        "rename turbo speed",
        registry=reg,
        runtime_manager=rt_mgr,
        console=console,
        probe_network=False,
    )
    assert reg.get("speed") is not None
    assert cfg.active_alias == "speed"


def test_remove_model_alias_keeps_disk_files_and_clears_active_alias(tmp_path: Path) -> None:
    gguf_file = tmp_path / "models" / "keep-me.gguf"
    gguf_file.parent.mkdir(parents=True, exist_ok=True)
    gguf_file.write_bytes(b"GGUF-WEIGHTS")

    reg = ModelRegistry(tmp_path / "model_registry.json")
    reg.register(
        RegisteredModel(
            name="keep-file",
            backend="gguf",
            model_id="keep-7b",
            display_name="Keep 7B",
            gguf_path=str(gguf_file),
        )
    )
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    cfg.active_alias = "keep-file"
    console = Console(record=True, width=110)

    ok = remove_model_alias_command("keep-file", registry=reg, config=cfg, console=console)
    assert ok is True
    assert reg.get("keep-file") is None
    assert cfg.active_alias is None
    assert gguf_file.is_file()  # Disk weights MUST remain untouched!
    text = console.export_text()
    assert "Removed alias keep-file" in text
    assert "not deleted" in text.lower()

    # Removing again returns False gracefully
    ok_again = remove_model_alias_command("keep-file", registry=reg, config=cfg, console=console)
    assert ok_again is False
    assert "No saved model named 'keep-file'." in console.export_text()


# ---------------------------------------------------------------------------
# 5. End-to-end /bestfit -> download -> naming -> /load <name> flow
# ---------------------------------------------------------------------------


def test_end_to_end_bestfit_download_name_with_duplicate_rejection_then_load(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    # Pre-register an unrelated model named "taken" so duplicate rejection is exercised
    reg.register(
        RegisteredModel(
            name="taken",
            backend="ollama",
            model_id="other-model",
            display_name="Other Model",
            ollama_tag="other:latest",
        )
    )

    cfg = KantanConfig(
        data_dir=tmp_path / ".kantan",
        models_dir=tmp_path / "models",
        base_url="http://127.0.0.1:8080/v1",
        model="local-vlm",
    )

    downloaded_tags: list[str] = []

    def fake_download(plan: DownloadPlan, _console: Console | None) -> DownloadResult:
        tag = plan.ollama_tag or "gemma3:4b"
        downloaded_tags.append(tag)
        return DownloadResult(
            ok=True,
            backend="ollama",
            model_id=plan.model_id,
            ollama_tag=tag,
            bytes_downloaded=plan.total_bytes,
        )

    # Prompts during /bestfit:
    # 1) Pick #1 in non-TTY picker
    # 2) Confirm download "y"
    # 3) Naming prompt: try duplicate "TAKEN" (rejected) -> reserved "list" (rejected) -> "fast"
    answers = iter(["1", "y", "TAKEN", "list", "fast"])
    console = Console(record=True, width=110)

    recorded: list[tuple[str, str, dict[str, object] | None]] = []
    client = _make_ollama_mock_client(
        ["qwen2.5vl:7b", "gemma3:4b", "gemma3:12b", "qwen2.5vl:3b", "llama3.2-vision:11b"],
        recorded,
    )
    rt_mgr = RuntimeManager(http_client=client)

    act = run_bestfit(
        cfg,
        backend=RuntimeBackend.OLLAMA,
        save_env=False,
        probe_network=False,
        console=console,
        runtime_manager=rt_mgr,
        registry=reg,
        prompt_name=True,
        input_fn=lambda _p="": next(answers),
        probe_hardware_fn=lambda *_args: _rtx_4070_super_hw(),
        discover_local_fn=lambda *_args: [],
        download_fn=fake_download,
    )

    assert act is not None and act.ok is True
    assert len(downloaded_tags) == 1
    assert cfg.active_alias == "fast"
    saved = reg.get("fast")
    assert saved is not None
    assert saved.ollama_tag == downloaded_tags[0]

    bestfit_text = console.export_text()
    assert "A model named 'taken' already exists" in bestfit_text
    assert "reserved" in bestfit_text.lower()
    assert "Saved as fast" in bestfit_text

    # Unload, then reload via `/load fast` and confirm full activation
    unload_console = Console(record=True, width=100)
    unload_model_command(cfg, rt_mgr, unload_console)
    assert cfg.active_alias is None

    monkeypatch.setattr(
        reg,
        "verify_artifact_exists",
        lambda entry, probe_ollama=True, **_kw: (True, "Available"),
    )
    load_console = Console(record=True, width=110)
    reloaded = load_model_command(
        cfg,
        "fast",
        registry=reg,
        runtime_manager=rt_mgr,
        console=load_console,
        probe_network=True,
    )
    client.close()

    assert reloaded is not None and reloaded.ok is True
    assert cfg.active_alias == "fast"
    assert cfg.model == downloaded_tags[0]
    assert cfg.base_url == "http://127.0.0.1:11434/v1"
    load_text = load_console.export_text()
    assert "Model Loaded" in load_text
    assert "Ready! Start chatting at the > prompt." in load_text


def test_bestfit_local_names_unnamed_gguf_once_and_skips_duplicate_prompt(tmp_path: Path) -> None:
    gguf_file = tmp_path / "models" / "my-vlm-Q4_K_M.gguf"
    gguf_file.parent.mkdir(parents=True, exist_ok=True)
    gguf_file.write_bytes(b"GGUF")

    local_gguf = InstalledModel(
        id="gguf:my-vlm",
        display_name="My Custom VLM 7B",
        backend="gguf",
        source=LocalSourceKind.KANTAN,
        gguf_path=str(gguf_file),
        quantization="Q4_K_M",
        params_b=7.0,
        size_bytes=4 * 1024**3,
        has_vision=True,
    )

    reg = ModelRegistry(tmp_path / "model_registry.json")
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")

    # First run: pick #1, decline auto-start llama-server ('n'), name it "custom-vlm"
    answers1 = iter(["1", "n", "custom-vlm"])
    console1 = Console(record=True, width=110)
    act1 = run_bestfit(
        cfg,
        local_only=True,
        save_env=False,
        probe_network=False,
        console=console1,
        registry=reg,
        prompt_name=True,
        input_fn=lambda _p="": next(answers1),
        probe_hardware_fn=lambda *_args: _rtx_4070_super_hw(),
        discover_local_fn=lambda *_args: [local_gguf],
    )
    assert act1 is not None and act1.ok is True
    assert cfg.active_alias == "custom-vlm"
    assert reg.get("custom-vlm") is not None

    # Second run on same artifact: only pick #1 and 'n' (NO naming prompt consumed!)
    answers2 = iter(["1", "n"])
    console2 = Console(record=True, width=110)
    act2 = run_bestfit(
        cfg,
        local_only=True,
        save_env=False,
        probe_network=False,
        console=console2,
        registry=reg,
        prompt_name=True,
        input_fn=lambda _p="": next(answers2),
        probe_hardware_fn=lambda *_args: _rtx_4070_super_hw(),
        discover_local_fn=lambda *_args: [local_gguf],
    )
    assert act2 is not None and act2.ok is True
    assert cfg.active_alias == "custom-vlm"
    assert "Model is already named 'custom-vlm'." in console2.export_text()


def test_load_help_and_malformed_subcommands(tmp_path: Path) -> None:
    reg = ModelRegistry(tmp_path / "model_registry.json")
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    rt_mgr = RuntimeManager()

    help_console = Console(record=True, width=110)
    assert (
        load_model_command(
            cfg,
            "help",
            registry=reg,
            runtime_manager=rt_mgr,
            console=help_console,
            probe_network=False,
        )
        is None
    )
    help_text = help_console.export_text()
    assert "Kantan /load Commands" in help_text
    assert "/load rename" in help_text
    assert "/load remove" in help_text

    bad_rename_console = Console(record=True, width=110)
    assert (
        load_model_command(
            cfg,
            "rename onlyone",
            registry=reg,
            runtime_manager=rt_mgr,
            console=bad_rename_console,
            probe_network=False,
        )
        is None
    )
    assert "Usage: /load rename" in bad_rename_console.export_text()

    bad_remove_console = Console(record=True, width=110)
    assert (
        load_model_command(
            cfg,
            "remove",
            registry=reg,
            runtime_manager=rt_mgr,
            console=bad_remove_console,
            probe_network=False,
        )
        is None
    )
    assert "Usage: /load remove" in bad_remove_console.export_text()

