"""End-to-end integration tests for the /bestfit orchestrator, REPL, and Typer CLI."""

from pathlib import Path
from unittest.mock import MagicMock

from rich.console import Console
from typer.testing import CliRunner

from kantan.cli import app
from kantan.config import KantanConfig
from kantan.inference.bestfit import _prompt_yes_no, parse_bestfit_repl_arg, run_bestfit
from kantan.inference.models import (
    DownloadPlan,
    DownloadResult,
    FitCandidate,
    GPUInfo,
    HardwareProfile,
    InstalledModel,
    LocalSourceKind,
    RuntimeBackend,
    RuntimeInfo,
)
from kantan.inference.runtime_mgr import RuntimeManager


def _rtx_4070_super_hw(disk_free_gb: int = 120) -> HardwareProfile:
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
        disk_free_bytes=disk_free_gb * 1024**3,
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


def test_parse_bestfit_repl_arg() -> None:
    assert parse_bestfit_repl_arg("") == ("default", None)
    assert parse_bestfit_repl_arg("hardware") == ("hardware", None)
    assert parse_bestfit_repl_arg("hw") == ("hardware", None)
    assert parse_bestfit_repl_arg("local") == ("local", None)
    assert parse_bestfit_repl_arg("installed") == ("local", None)
    assert parse_bestfit_repl_arg("help") == ("help", None)
    assert parse_bestfit_repl_arg("search qwen2.5") == ("search", "qwen2.5")
    mode, msg = parse_bestfit_repl_arg("search")
    assert mode == "usage_error"
    assert msg is not None and "/bestfit search" in msg
    assert parse_bestfit_repl_arg("ui-tars") == ("search", "ui-tars")


def test_bestfit_hardware_only_renders_summary(tmp_path: Path) -> None:
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    console = Console(record=True, width=110)

    res = run_bestfit(
        cfg,
        hardware_only=True,
        probe_network=False,
        console=console,
        probe_hardware_fn=lambda *_args: _rtx_4070_super_hw(),
    )
    assert res is None
    text = console.export_text()
    assert "RTX 4070 SUPER" in text
    assert "ollama" in text.lower()


def test_bestfit_download_confirm_activate_and_save_env(tmp_path: Path) -> None:
    cfg = KantanConfig(
        data_dir=tmp_path / ".kantan",
        models_dir=tmp_path / "models",
        base_url="http://127.0.0.1:8080/v1",
        model="local-vlm",
    )
    env_file = tmp_path / ".kantan" / ".env"
    env_file.parent.mkdir(parents=True, exist_ok=True)
    env_file.write_text("# User comment\nKANTAN_API_KEY=secret-123\n", encoding="utf-8")

    console = Console(record=True, width=110)
    downloaded_plans: list[DownloadPlan] = []

    def _fake_download(plan: DownloadPlan, _console: Console | None) -> DownloadResult:
        downloaded_plans.append(plan)
        return DownloadResult(
            ok=True,
            backend="ollama",
            model_id=plan.model_id,
            ollama_tag=plan.ollama_tag,
            bytes_downloaded=plan.total_bytes,
        )

    # Prompts: 1) model #1 in non-TTY picker, 2) confirm download Y, 3) save .env y
    answers = iter(["1", "y", "y"])
    rt_mgr = RuntimeManager()
    rt_mgr.activate_ollama = MagicMock(wraps=rt_mgr.activate_ollama)

    act = run_bestfit(
        cfg,
        backend=RuntimeBackend.OLLAMA,
        probe_network=False,
        console=console,
        runtime_manager=rt_mgr,
        input_fn=lambda _p="": next(answers),
        env_path=env_file,
        probe_hardware_fn=lambda *_args: _rtx_4070_super_hw(),
        discover_local_fn=lambda *_args: [],
        download_fn=_fake_download,
    )

    assert len(downloaded_plans) == 1
    assert downloaded_plans[0].backend == "ollama"
    assert act is not None
    assert act.ok is True
    assert cfg.base_url == "http://127.0.0.1:11434/v1"
    assert cfg.model == downloaded_plans[0].ollama_tag

    # Verify .env was safely updated while preserving KANTAN_API_KEY and comments
    saved_text = env_file.read_text(encoding="utf-8")
    assert "# User comment" in saved_text
    assert "KANTAN_API_KEY=secret-123" in saved_text
    assert "KANTAN_BASE_URL=http://127.0.0.1:11434/v1" in saved_text
    assert f"KANTAN_MODEL={cfg.model}" in saved_text


def test_bestfit_decline_confirmation_skips_download(tmp_path: Path) -> None:
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    console = Console(record=True, width=110)
    download_called = False

    def _should_not_run(plan: DownloadPlan, _console: Console | None) -> DownloadResult:
        nonlocal download_called
        download_called = True
        return DownloadResult(ok=True, backend=plan.backend, model_id=plan.model_id)

    answers = iter(["1", "n"])
    act = run_bestfit(
        cfg,
        probe_network=False,
        console=console,
        input_fn=lambda _p="": next(answers),
        probe_hardware_fn=lambda *_args: _rtx_4070_super_hw(),
        discover_local_fn=lambda *_args: [],
        download_fn=_should_not_run,
    )
    assert act is None
    assert download_called is False
    assert "Download cancelled." in console.export_text()


def test_bestfit_blocks_download_when_disk_space_too_low(tmp_path: Path) -> None:
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    console = Console(record=True, width=110)
    download_called = False

    def _should_not_run(plan: DownloadPlan, _console: Console | None) -> DownloadResult:
        nonlocal download_called
        download_called = True
        return DownloadResult(ok=True, backend=plan.backend, model_id=plan.model_id)

    answers = iter(["1"])
    act = run_bestfit(
        cfg,
        probe_network=False,
        console=console,
        input_fn=lambda _p="": next(answers),
        probe_hardware_fn=lambda *_args: _rtx_4070_super_hw(disk_free_gb=1),
        discover_local_fn=lambda *_args: [],
        download_fn=_should_not_run,
    )
    assert act is None
    assert download_called is False
    assert "Insufficient free disk space" in console.export_text()


def test_bestfit_search_too_big_surfaces_installed_similar_and_skips_download(
    tmp_path: Path,
) -> None:
    cfg = KantanConfig(
        data_dir=tmp_path / ".kantan",
        models_dir=tmp_path / "models",
        allow_hf_search=False,
    )
    console = Console(record=True, width=110)

    installed_7b = InstalledModel(
        id="ollama:qwen2.5vl:7b",
        display_name="qwen2.5vl:7b",
        backend="ollama",
        source=LocalSourceKind.OLLAMA,
        ollama_tag="qwen2.5vl:7b",
        quantization="Q4_K_M",
        params_b=7.0,
        size_bytes=int(5.2 * 1024**3),
        has_vision=True,
        family="qwen2.5-vl",
    )

    captured_candidates: list[FitCandidate] = []
    download_called = False

    def _pick_installed(**kwargs: object) -> tuple[FitCandidate, str] | None:
        cands = kwargs["candidates"]
        assert isinstance(cands, list)
        captured_candidates.extend(cands)
        for cand in cands:
            if cand.is_installed:
                return cand, "ollama"
        return None

    def _should_not_download(plan: DownloadPlan, _console: Console | None) -> DownloadResult:
        nonlocal download_called
        download_called = True
        return DownloadResult(ok=True, backend=plan.backend, model_id=plan.model_id)

    act = run_bestfit(
        cfg,
        search_query="qwen2.5-vl-72b",
        probe_network=False,
        save_env=False,
        console=console,
        probe_hardware_fn=lambda *_args: _rtx_4070_super_hw(),
        discover_local_fn=lambda *_args: [installed_7b],
        picker_fn=_pick_installed,
        download_fn=_should_not_download,
    )

    assert download_called is False
    assert any(c.model.id == "qwen2.5-vl-72b" and not c.fits for c in captured_candidates)
    assert any(c.is_similar_suggestion and c.fits for c in captured_candidates)
    assert act is not None
    assert cfg.model == "qwen2.5vl:7b"
    assert cfg.base_url == "http://127.0.0.1:11434/v1"


def test_bestfit_local_activates_existing_gguf_manual_command(tmp_path: Path) -> None:
    gguf_file = tmp_path / "models" / "my-vlm-Q4_K_M.gguf"
    mmproj_file = tmp_path / "models" / "mmproj-f16.gguf"
    gguf_file.parent.mkdir(parents=True, exist_ok=True)
    gguf_file.write_bytes(b"GGUF")
    mmproj_file.write_bytes(b"GGUF")

    local_gguf = InstalledModel(
        id="gguf:my-vlm",
        display_name="My Custom VLM 7B",
        backend="gguf",
        source=LocalSourceKind.KANTAN,
        gguf_path=str(gguf_file),
        mmproj_path=str(mmproj_file),
        quantization="Q4_K_M",
        params_b=7.0,
        size_bytes=int(4.8 * 1024**3),
        mmproj_size_bytes=int(0.6 * 1024**3),
        has_vision=True,
    )

    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    console = Console(record=True, width=110)

    # Pick #1, decline auto-start llama-server ('n'), decline saving .env ('n')
    answers = iter(["1", "n", "n"])
    act = run_bestfit(
        cfg,
        local_only=True,
        probe_network=False,
        console=console,
        input_fn=lambda _p="": next(answers),
        probe_hardware_fn=lambda *_args: _rtx_4070_super_hw(),
        discover_local_fn=lambda *_args: [local_gguf],
    )

    assert act is not None
    assert act.ok is True
    assert act.backend == "gguf"
    assert act.managed_server_pid is None
    assert "--mmproj" in act.launch_command
    assert "127.0.0.1" in act.launch_command
    assert cfg.base_url == "http://127.0.0.1:8080/v1"


def test_bestfit_local_empty_shows_helpful_message(tmp_path: Path) -> None:
    cfg = KantanConfig(data_dir=tmp_path / ".kantan", models_dir=tmp_path / "models")
    console = Console(record=True, width=110)

    act = run_bestfit(
        cfg,
        local_only=True,
        probe_network=False,
        console=console,
        probe_hardware_fn=lambda *_args: _rtx_4070_super_hw(),
        discover_local_fn=lambda *_args: [],
    )
    assert act is None
    assert "No local models detected" in console.export_text()


def test_cli_bestfit_hardware_subcommand(monkeypatch: object) -> None:
    runner = CliRunner()
    monkeypatch.setattr(
        "kantan.inference.bestfit.probe_hardware",
        lambda *_args, **_kwargs: _rtx_4070_super_hw(),
    )
    res = runner.invoke(app, ["bestfit", "hardware"])
    assert res.exit_code == 0
    assert "RTX 4070 SUPER" in res.output

    res_flag = runner.invoke(app, ["bestfit", "--hardware"])
    assert res_flag.exit_code == 0
    assert "RTX 4070 SUPER" in res_flag.output


def test_prompt_yes_no_escapes_brackets_and_reprompts_invalid(monkeypatch: object) -> None:
    console = Console(record=True, width=100)
    seen_prompts: list[str] = []
    answers = iter(["hello", "y"])

    def fake_input(prompt: str = "") -> str:
        console.print(prompt, end="")
        seen_prompts.append(prompt)
        return next(answers)

    monkeypatch.setattr(console, "input", fake_input)
    result = _prompt_yes_no(
        "Save defaults in C:\\Users\\test\\.kantan\\.env? [y/N]: ",
        default=False,
        console=console,
    )
    assert result is True
    assert len(seen_prompts) == 2
    rendered = console.export_text()
    assert "[y/N]" in rendered
    assert "Please enter 'y' or 'n'" in rendered
