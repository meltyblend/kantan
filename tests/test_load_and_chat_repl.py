"""End-to-end integration tests for /load + Claude Code-style Conversational CUA REPL."""

from pathlib import Path
from typing import Any

import httpx
from PIL import Image
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.console import Console
from typer.testing import CliRunner

from kantan.agent.chat_session import ChatSession
from kantan.cli import app
from kantan.config import KantanConfig
from kantan.inference.loader import (
    load_model_command,
    rename_model_command,
    unload_model_command,
)
from kantan.inference.model_registry import ModelRegistry
from kantan.inference.models import RegisteredModel
from kantan.inference.runtime_mgr import RuntimeManager
from kantan.os_adapter.base import MonitorInfo, WindowInfo
from kantan.repl import KantanShell, SlashCommandCompleter
from kantan.types import StepTelemetry


class _FakeOS:
    platform_name = "test"

    def list_monitors(self) -> list[MonitorInfo]:
        return [MonitorInfo(index=0, left=0, top=0, width=1920, height=1080, scale_factor=1.0)]

    def capture_monitor(self, monitor_index: int = 0) -> tuple[Image.Image, MonitorInfo]:
        img = Image.new("RGB", (1920, 1080), color=(40, 80, 140))
        return img, self.list_monitors()[0]

    def active_window(self) -> WindowInfo:
        return WindowInfo(
            title="Windows Terminal", left=0, top=0, width=1920, height=1080, pid=1234
        )

    def click(self, x: int, y: int, button: str = "left", clicks: int = 1) -> None:
        pass

    def move_mouse(self, x: int, y: int) -> None:
        pass

    def scroll(self, x: int, y: int, delta_y: int) -> None:
        pass

    def type_text(self, text: str) -> None:
        pass

    def hotkey(self, keys: list[str]) -> None:
        pass

    def keep_awake(self) -> Any:
        from contextlib import nullcontext

        return nullcontext()


class _ScriptedStreamingVLM:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[list[dict[str, Any]]] = []

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        on_token: Any = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> tuple[str, StepTelemetry]:
        self.calls.append(messages)
        reply = self._replies.pop(0)
        if on_token is not None:
            on_token(reply)
        return reply, StepTelemetry(latency_ms=42.0, prompt_tokens=150, completion_tokens=40)


def test_dynamic_load_and_rename_slash_completions() -> None:
    completer = SlashCommandCompleter(
        model_names_fn=lambda: [
            ("fast", "Gemma 3 4B Vision (ollama · Q8_0)"),
            ("smart", "Qwen3-VL 8B (ollama · Q5_K_M)"),
        ]
    )
    event = CompleteEvent()

    load_items = [c.text for c in completer.get_completions(Document("/load "), event)]
    assert "fast" in load_items
    assert "smart" in load_items
    assert "list" in load_items
    assert "unload" in load_items

    filtered = [c.text for c in completer.get_completions(Document("/load fa"), event)]
    assert filtered == ["fast"]

    rename_items = [c.text for c in completer.get_completions(Document("/rename s"), event)]
    assert rename_items == ["smart"]

    all_cmds = [c.text for c in completer.get_completions(Document("/"), event)]
    for expected in ("/load", "/unload", "/rename", "/new", "/compact", "/context", "/screen"):
        assert expected in all_cmds


def test_full_load_then_conversational_cua_repl_flow(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Demo Repo\nKantan local CUA.\n", encoding="utf-8")

    cfg = KantanConfig(
        data_dir=tmp_path / ".kantan",
        workspace_dir=tmp_path,
        models_dir=tmp_path / "models",
    )
    registry = ModelRegistry(tmp_path / ".kantan" / "model_registry.json")
    registry.register(
        RegisteredModel(
            name="fast",
            backend="ollama",
            model_id="gemma3-4b",
            display_name="Gemma 3 4B Vision",
            ollama_tag="gemma3:4b-it-q8_0",
            quantization="Q8_0",
        )
    )

    # Mock Ollama HTTP endpoints for health, tags, warm-up, and unload
    def ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "gemma3:4b-it-q8_0"}]})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "gemma3:4b-it-q8_0"}]})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(ollama_handler))
    rt_mgr = RuntimeManager(http_client=http_client)
    console = Console(record=True, width=100)

    vlm = _ScriptedStreamingVLM(
        [
            "Hey! I'm Kantan. How can I help you today?",
            '```tool\n{"action": "READ_FILE", "args": {"path": "README.md"}}\n```',
            "README.md describes **Demo Repo**, a Kantan local CUA.",
            "I see Windows Terminal open on your screen!",
        ]
    )
    session = ChatSession(config=cfg, os_adapter=_FakeOS(), vlm_client=vlm, console=console)

    shell = KantanShell(
        config=cfg,
        run_task_fn=lambda *_args: None,
        doctor_fn=lambda *_args: None,
        history_fn=lambda *_args: None,
        clean_fn=lambda *_args: None,
        chat_fn=lambda _c, text, screen, mode, dry, verb: session.send_message(
            text, attach_screen=screen, mode=mode, dry_run=dry, verbose=verb
        ),
        load_fn=lambda c, arg: load_model_command(
            c, arg, registry=registry, runtime_manager=rt_mgr, console=console, probe_network=True
        ),
        unload_fn=lambda c: unload_model_command(c, rt_mgr, console),
        rename_fn=lambda c, old, new: rename_model_command(
            old, new, registry=registry, config=c, console=console
        ),
        new_chat_fn=session.reset,
        compact_fn=session.compact,
        context_stats_fn=session.context_stats,
        model_names_fn=lambda: [(m.name, m.display_name) for m in registry.list_models()],
        cleanup_fn=lambda: (session.close(), rt_mgr.stop_managed_server()),
        console=console,
        user_logo_file=tmp_path / "logo.txt",
    )

    # 1. Load model by custom alias
    assert shell.handle_line("/load fast") is True
    assert cfg.active_alias == "fast"
    assert cfg.model == "gemma3:4b-it-q8_0"
    assert cfg.base_url == "http://127.0.0.1:11434/v1"

    # 2. Pure conversational greeting (0 tool calls, 0 screenshots)
    assert shell.handle_line("hello") is True
    assert session.turn_count == 1
    assert isinstance(vlm.calls[0][-1]["content"], str)  # text-only, no image attached!

    # 3. File tool turn (READ_FILE -> natural Markdown reply)
    assert shell.handle_line("what does README.md say?") is True
    assert session.turn_count == 2
    assert "Demo Repo" in console.export_text()

    # 4. /context, /screen, /compact, /rename, /verbose, /new, /unload
    assert shell.handle_line("/context") is True
    assert shell.handle_line("/screen what is open?") is True
    # Confirm image was attached on /screen
    assert isinstance(vlm.calls[-1][-1]["content"], list)

    assert shell.handle_line("/compact") is True
    assert shell.handle_line("/rename fast gemma") is True
    assert cfg.active_alias == "gemma"
    assert registry.get("gemma") is not None

    assert shell.handle_line("/verbose on") is True
    assert cfg.verbose is True
    assert shell.handle_line("/verbose off") is True
    assert cfg.verbose is False

    assert shell.handle_line("/new") is True
    assert session.turn_count == 0

    assert shell.handle_line("/unload") is True
    assert cfg.active_alias is None

    assert shell.handle_line("/exit") is False
    http_client.close()


def test_cli_load_command_lists_models(tmp_path: Path, monkeypatch: Any) -> None:
    reg_path = tmp_path / "model_registry.json"
    reg = ModelRegistry(reg_path)
    reg.register(
        RegisteredModel(
            name="gemma",
            backend="ollama",
            model_id="gemma3-4b",
            display_name="Gemma 3 4B Vision",
            ollama_tag="gemma3:4b-it-q8_0",
            quantization="Q8_0",
        )
    )
    monkeypatch.setattr("kantan.cli._build_registry", lambda _cfg: reg)

    runner = CliRunner()
    res = runner.invoke(app, ["load"])
    assert res.exit_code == 0
    assert "gemma" in res.output
    assert "Gemma 3 4B Vision" in res.output
