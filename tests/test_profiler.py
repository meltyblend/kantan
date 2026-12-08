"""Unit tests for kantan.inference.profiler."""

import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from kantan.inference import profiler
from kantan.inference.models import GPUInfo, HardwareProfile, RuntimeInfo


def test_parse_nvidia_smi_single_and_multi_gpu() -> None:
    single = "NVIDIA GeForce RTX 4090, 24564, 22100, 560.94\n"
    gpus = profiler._parse_nvidia_smi_output(single)
    assert len(gpus) == 1
    assert gpus[0].index == 0
    assert gpus[0].name == "NVIDIA GeForce RTX 4090"
    assert gpus[0].vendor == "nvidia"
    assert gpus[0].vram_total_mb == 24564
    assert gpus[0].vram_free_mb == 22100
    assert gpus[0].driver_version == "560.94"
    assert gpus[0].is_unified is False

    multi = (
        "NVIDIA RTX 4090, 24576, 20000, 565.00\n"
        "NVIDIA RTX 3090, 24576, 23000, 565.00\n"
        "NVIDIA A100-SXM4-80GB, 81920.0, [N/A], N/A\n"
    )
    multi_gpus = profiler._parse_nvidia_smi_output(multi)
    assert len(multi_gpus) == 3
    assert [g.index for g in multi_gpus] == [0, 1, 2]
    assert multi_gpus[1].name == "NVIDIA RTX 3090"
    assert multi_gpus[2].vram_total_mb == 81920
    assert multi_gpus[2].vram_free_mb == 0
    assert multi_gpus[2].driver_version is None


def test_parse_proc_meminfo_standard_and_fallback() -> None:
    meminfo = (
        "MemTotal:       32874496 kB\n"
        "MemFree:         4194304 kB\n"
        "MemAvailable:   21495808 kB\n"
        "Buffers:          524288 kB\n"
        "Cached:         12582912 kB\n"
    )
    total_mb, avail_mb = profiler._parse_proc_meminfo(meminfo)
    assert total_mb == 32874496 // 1024
    assert avail_mb == 21495808 // 1024

    legacy_meminfo = (
        "MemTotal:       16777216 kB\n"
        "MemFree:         2097152 kB\n"
        "Buffers:         1048576 kB\n"
        "Cached:          4194304 kB\n"
    )
    total_mb_2, avail_mb_2 = profiler._parse_proc_meminfo(legacy_meminfo)
    assert total_mb_2 == 16384
    assert avail_mb_2 == (2097152 + 1048576 + 4194304) // 1024


def test_parse_vm_stat_and_rocm_smi() -> None:
    vm_stat_out = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               100000.\n"
        "Pages active:                             200000.\n"
        "Pages inactive:                           150000.\n"
        "Pages speculative:                         12144.\n"
    )
    avail_mb = profiler._parse_vm_stat(vm_stat_out, total_mb=32768)
    expected_mb = ((100000 + 150000 + 12144) * 16384) // (1024 * 1024)
    assert avail_mb == expected_mb

    rocm_json = (
        '{"card0": {"Card series": "AMD Radeon RX 7900 XTX", '
        '"VRAM Total Memory (B)": "25753026560", '
        '"VRAM Total Used Memory (B)": "2147483648"}}'
    )
    amd_gpus = profiler._parse_rocm_smi_json(rocm_json)
    assert len(amd_gpus) == 1
    assert amd_gpus[0].vendor == "amd"
    assert amd_gpus[0].name == "AMD Radeon RX 7900 XTX"
    assert amd_gpus[0].vram_total_mb == 25753026560 // (1024 * 1024)
    assert amd_gpus[0].vram_free_mb == (25753026560 - 2147483648) // (1024 * 1024)


def test_cpu_only_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(profiler.sys, "platform", "linux")
    monkeypatch.setattr(profiler.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(profiler, "_detect_system_ram", lambda: (16384, 10240))
    monkeypatch.setattr(
        profiler.subprocess,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(FileNotFoundError("no gpu cli")),
    )
    monkeypatch.setattr(profiler, "_safe_which", lambda exe: None)

    profile = profiler.probe_hardware(models_dir=tmp_path, probe_network=False)
    assert profile.gpus == []
    assert profile.has_gpu is False
    assert profile.is_unified_memory is False
    assert profile.ram_total_mb == 16384
    assert profile.ram_available_mb == 10240
    assert "CPU only" in profile.primary_gpu_name
    assert set(profile.runtimes.keys()) == {"ollama", "llama_server", "lm_studio"}
    assert all(not rt.running for rt in profile.runtimes.values())


@pytest.mark.parametrize(
    ("ram_total_mb", "ram_avail_mb", "expected_ratio"),
    [
        (24576, 16384, 0.66),  # 24 GiB <= 36 GiB -> 66%
        (65536, 49152, 0.75),  # 64 GiB > 36 GiB -> 75%
    ],
)
def test_apple_silicon_unified_memory_budget(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ram_total_mb: int,
    ram_avail_mb: int,
    expected_ratio: float,
) -> None:
    monkeypatch.setattr(profiler.sys, "platform", "darwin")
    monkeypatch.setattr(profiler.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(profiler, "_detect_system_ram", lambda: (ram_total_mb, ram_avail_mb))

    def fake_run_cmd(args: list[str], timeout: float = 3.0) -> str | None:
        if args == ["sysctl", "-n", "machdep.cpu.brand_string"]:
            return "Apple M3 Max\n"
        return None

    monkeypatch.setattr(profiler, "_run_cmd", fake_run_cmd)
    monkeypatch.setattr(profiler, "_safe_which", lambda exe: None)

    profile = profiler.probe_hardware(models_dir=tmp_path, probe_network=False)
    assert profile.is_unified_memory is True
    assert len(profile.gpus) == 1
    gpu = profile.gpus[0]
    assert gpu.vendor == "apple"
    assert gpu.name == "Apple M3 Max"
    assert gpu.is_unified is True
    assert gpu.vram_total_mb == int(ram_total_mb * expected_ratio)
    assert gpu.vram_free_mb == int(ram_avail_mb * expected_ratio)
    assert profile.unified_wired_budget_gb == round((ram_total_mb / 1024.0) * expected_ratio, 2)


def test_disk_headroom_walks_up_from_nonexistent_child(tmp_path: Path) -> None:
    missing_child = tmp_path / "does" / "not" / "exist" / "yet"
    free_bytes, disk_path = profiler._detect_disk_space(missing_child)
    assert free_bytes > 0
    assert Path(disk_path) == tmp_path


def test_probe_hardware_network_runtimes_and_custom_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(profiler.sys, "platform", "linux")
    monkeypatch.setattr(profiler.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(profiler, "_detect_system_ram", lambda: (32768, 24576))
    monkeypatch.setattr(
        profiler,
        "_run_cmd",
        lambda args, timeout=3.0: (
            "NVIDIA GeForce RTX 4080, 16384, 15000, 560.70\n"
            if args and args[0] == "nvidia-smi"
            else None
        ),
    )
    monkeypatch.setattr(
        profiler,
        "_safe_which",
        lambda exe: f"/usr/bin/{exe}" if exe in {"ollama", "llama-server"} else None,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://127.0.0.1:11434/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5vl:7b"}]})
        if url == "http://127.0.0.1:8080/v1/models":
            return httpx.Response(200, json={"data": [{"id": "local-vlm"}]})
        if url == "http://127.0.0.1:9999/v1/models":
            return httpx.Response(200, json={"data": [{"id": "remote-vlm"}]})
        raise httpx.ConnectError("connection refused", request=request)

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def fake_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(profiler.httpx, "Client", fake_client)

    profile = profiler.probe_hardware(
        models_dir=tmp_path,
        base_url="http://127.0.0.1:9999/v1",
        probe_network=True,
    )
    assert profile.has_gpu is True
    assert profile.runtimes["ollama"].running is True
    assert profile.runtimes["ollama"].running_models == ["qwen2.5vl:7b"]
    assert profile.runtimes["llama_server"].running is True
    assert profile.runtimes["llama_server"].running_models == ["local-vlm"]
    assert profile.runtimes["lm_studio"].running is False
    assert "custom" in profile.runtimes
    assert profile.runtimes["custom"].running is True
    assert profile.runtimes["custom"].running_models == ["remote-vlm"]

    # Default URL should NOT add a redundant "custom" runtime entry
    profile_default = profiler.probe_hardware(
        models_dir=tmp_path,
        base_url="http://127.0.0.1:8080/v1",
        probe_network=False,
    )
    assert "custom" not in profile_default.runtimes


def test_format_hardware_summary_variants() -> None:
    gpu_profile = HardwareProfile(
        platform="win32/amd64",
        cpu_cores=16,
        ram_total_mb=32768,
        ram_available_mb=24576,
        gpus=[
            GPUInfo(
                index=0,
                name="NVIDIA RTX 4090",
                vendor="nvidia",
                vram_total_mb=24576,
                vram_free_mb=22528,
            ),
            GPUInfo(
                index=1,
                name="NVIDIA RTX 4090",
                vendor="nvidia",
                vram_total_mb=24576,
                vram_free_mb=22528,
            ),
        ],
        disk_free_bytes=200 * (1024**3),
        runtimes={
            "ollama": RuntimeInfo(name="ollama", installed=True, running=True),
            "llama_server": RuntimeInfo(name="llama_server", installed=True, running=False),
        },
    )
    summary = profiler.format_hardware_summary(gpu_profile)
    assert "\n" not in summary
    assert "NVIDIA RTX 4090 (+1 more)" in summary
    assert "48.0 GB VRAM" in summary
    assert "RAM 32.0 GB" in summary
    assert "Disk 200.0 GB free" in summary
    assert "ollama (running)" in summary
    assert "llama-server" in summary

    apple_profile = HardwareProfile(
        platform="darwin/arm64",
        cpu_cores=14,
        ram_total_mb=65536,
        ram_available_mb=49152,
        is_unified_memory=True,
        gpus=[
            GPUInfo(
                index=0,
                name="Apple M3 Max",
                vendor="apple",
                vram_total_mb=49152,
                vram_free_mb=36864,
                is_unified=True,
            )
        ],
        disk_free_bytes=500 * (1024**3),
    )
    apple_summary = profiler.format_hardware_summary(apple_profile)
    assert "\n" not in apple_summary
    assert "Apple M3 Max" in apple_summary
    assert "64.0 GB Unified" in apple_summary
    assert "48.0 GB GPU budget" in apple_summary

    cpu_profile = HardwareProfile(
        platform="linux/x86_64",
        cpu_cores=8,
        ram_total_mb=16384,
        ram_available_mb=8192,
        disk_free_bytes=40 * (1024**3),
    )
    cpu_summary = profiler.format_hardware_summary(cpu_profile)
    assert "\n" not in cpu_summary
    assert "CPU only (8 cores)" in cpu_summary
    assert "Runtimes: none" in cpu_summary


def test_permission_error_resilience(monkeypatch: pytest.MonkeyPatch) -> None:
    def raise_perm(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("sandbox denied")

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: raise_perm()))
    monkeypatch.setattr(Path, "exists", raise_perm)
    monkeypatch.setattr(shutil, "disk_usage", raise_perm)
    monkeypatch.setattr(shutil, "which", raise_perm)
    monkeypatch.setattr(subprocess, "run", raise_perm)
    monkeypatch.setattr(profiler, "_detect_windows_registry_gpus", lambda: [])
    monkeypatch.setattr(profiler.httpx, "Client", raise_perm)

    profile = profiler.probe_hardware(models_dir=None, base_url="http://127.0.0.1:9000/v1")
    assert isinstance(profile, HardwareProfile)
    assert profile.gpus == []
    assert profile.disk_free_bytes == 0
    assert all(not rt.running for rt in profile.runtimes.values())
