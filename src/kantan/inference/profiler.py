"""Hardware profiler for RAM, GPU/VRAM, disk headroom, and local inference runtimes."""

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from kantan.inference.models import MIB_PER_GIB, GPUInfo, HardwareProfile, RuntimeInfo

OLLAMA_API_URL = "http://127.0.0.1:11434"
OLLAMA_OPENAI_URL = "http://127.0.0.1:11434/v1"
LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1"
LM_STUDIO_URL = "http://127.0.0.1:1234/v1"

_SUBPROCESS_TIMEOUT_S = 3.0
_LOCAL_CONNECT_TIMEOUT_S = 0.25
_LOCAL_READ_TIMEOUT_S = 1.0
_NETWORK_PROBE_TIMEOUT_S = 1.5
_BYTES_PER_MIB = 1024 * 1024
_DEFAULT_PORTS = {11434, 8080, 1234}
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}


class _MemoryStatusEx(ctypes.Structure):
    """Win32 MEMORYSTATUSEX structure for GlobalMemoryStatusEx."""

    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _run_cmd(args: list[str], timeout: float = _SUBPROCESS_TIMEOUT_S) -> str | None:
    """Run a short read-only subprocess safely without invoking a shell."""
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _safe_which(executable: str) -> str | None:
    """Resolve an executable on PATH without raising on restricted filesystems."""
    try:
        return shutil.which(executable)
    except OSError:
        return None


def _parse_int_mb(raw: str) -> int:
    """Parse an integer or float MiB value from CLI tool output."""
    cleaned = raw.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "NONE", "UNKNOWN"}:
        return 0
    try:
        return max(0, int(float(cleaned)))
    except ValueError:
        return 0


def _parse_proc_meminfo(content: str) -> tuple[int, int]:
    """Parse Linux /proc/meminfo text and return (ram_total_mb, ram_available_mb)."""
    values_kb: dict[str, int] = {}
    for line in content.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            values_kb[key.strip()] = int(parts[0])
        except ValueError:
            continue

    total_kb = values_kb.get("MemTotal", 0)
    if "MemAvailable" in values_kb:
        avail_kb = values_kb["MemAvailable"]
    else:
        avail_kb = (
            values_kb.get("MemFree", 0)
            + values_kb.get("Buffers", 0)
            + values_kb.get("Cached", 0)
        )
    total_mb = max(0, total_kb // 1024)
    avail_mb = min(total_mb, max(0, avail_kb // 1024)) if total_mb else max(0, avail_kb // 1024)
    return total_mb, avail_mb


def _parse_vm_stat(content: str, total_mb: int) -> int:
    """Estimate available RAM in MiB from macOS `vm_stat` output."""
    page_size = 4096
    page_match = re.search(r"page size of (\d+) bytes", content)
    if page_match:
        try:
            page_size = int(page_match.group(1))
        except ValueError:
            page_size = 4096

    pages: dict[str, int] = {}
    for line in content.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        digits = val.strip().rstrip(".")
        if digits.isdigit():
            pages[key.strip().lower()] = int(digits)

    avail_pages = (
        pages.get("pages free", 0)
        + pages.get("pages inactive", 0)
        + pages.get("pages speculative", 0)
    )
    if avail_pages <= 0:
        return int(total_mb * 0.7) if total_mb > 0 else 0
    avail_mb = (avail_pages * page_size) // _BYTES_PER_MIB
    return min(total_mb, max(0, avail_mb)) if total_mb > 0 else max(0, avail_mb)


def _detect_windows_ram() -> tuple[int, int]:
    """Read physical RAM totals on Windows via ctypes GlobalMemoryStatusEx."""
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return 0, 0
    try:
        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return 0, 0
        total_mb = int(stat.ullTotalPhys // _BYTES_PER_MIB)
        avail_mb = int(stat.ullAvailPhys // _BYTES_PER_MIB)
        return max(0, total_mb), min(max(0, total_mb), max(0, avail_mb))
    except (AttributeError, OSError, ValueError):
        return 0, 0


def _detect_macos_ram() -> tuple[int, int]:
    """Read physical RAM totals on macOS via sysctl and vm_stat."""
    raw_total = _run_cmd(["sysctl", "-n", "hw.memsize"])
    total_mb = 0
    if raw_total:
        try:
            total_mb = max(0, int(raw_total.strip()) // _BYTES_PER_MIB)
        except ValueError:
            total_mb = 0

    vm_out = _run_cmd(["vm_stat"])
    if vm_out:
        avail_mb = _parse_vm_stat(vm_out, total_mb)
    else:
        avail_mb = int(total_mb * 0.7) if total_mb > 0 else 0
    return total_mb, avail_mb


def _detect_linux_ram() -> tuple[int, int]:
    """Read physical RAM totals on Linux from /proc/meminfo."""
    try:
        content = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0, 0
    return _parse_proc_meminfo(content)


def _detect_system_ram() -> tuple[int, int]:
    """Detect (ram_total_mb, ram_available_mb) for the current operating system."""
    if sys.platform == "win32":
        return _detect_windows_ram()
    if sys.platform == "darwin":
        return _detect_macos_ram()
    if sys.platform.startswith("linux"):
        return _detect_linux_ram()
    return 0, 0


def _parse_nvidia_smi_output(output: str) -> list[GPUInfo]:
    """Parse CSV output from `nvidia-smi --query-gpu=... --format=csv,noheader,nounits`."""
    gpus: list[GPUInfo] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 3:
            continue
        name = parts[0]
        if not name:
            continue
        vram_total_mb = _parse_int_mb(parts[1])
        vram_free_mb = _parse_int_mb(parts[2])
        if vram_total_mb > 0 and vram_free_mb > vram_total_mb:
            vram_free_mb = vram_total_mb
        driver_raw = parts[3] if len(parts) >= 4 else ""
        driver_version = (
            driver_raw
            if driver_raw and driver_raw.upper() not in {"N/A", "[N/A]", "NONE"}
            else None
        )
        gpus.append(
            GPUInfo(
                index=len(gpus),
                name=name,
                vendor="nvidia",
                vram_total_mb=vram_total_mb,
                vram_free_mb=vram_free_mb,
                driver_version=driver_version,
                is_unified=False,
            )
        )
    return gpus


def _detect_nvidia_gpus() -> list[GPUInfo]:
    """Detect NVIDIA GPUs via nvidia-smi without invoking a shell."""
    output = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if not output:
        return []
    return _parse_nvidia_smi_output(output)


def _parse_rocm_smi_json(output: str) -> list[GPUInfo]:
    """Parse JSON output from `rocm-smi --showproductname --showmeminfo vram --json`."""
    try:
        payload = json.loads(output)
    except ValueError:
        return []
    if not isinstance(payload, dict):
        return []

    gpus: list[GPUInfo] = []
    for card_key, info in sorted(payload.items()):
        if not isinstance(info, dict):
            continue
        lowered = {str(k).lower(): v for k, v in info.items()}
        name = str(
            lowered.get("card series")
            or lowered.get("card model")
            or lowered.get("product name")
            or card_key
        ).strip()
        total_raw = lowered.get("vram total memory (b)")
        used_raw = lowered.get("vram total used memory (b)", 0)
        try:
            total_bytes = int(float(str(total_raw))) if total_raw is not None else 0
            used_bytes = int(float(str(used_raw))) if used_raw is not None else 0
        except ValueError:
            continue
        if total_bytes <= 0:
            continue
        total_mb = total_bytes // _BYTES_PER_MIB
        free_mb = max(0, (total_bytes - used_bytes) // _BYTES_PER_MIB)
        gpus.append(
            GPUInfo(
                index=len(gpus),
                name=name or f"AMD GPU {len(gpus)}",
                vendor="amd",
                vram_total_mb=total_mb,
                vram_free_mb=min(total_mb, free_mb),
                is_unified=False,
            )
        )
    return gpus


def _detect_amd_rocm_gpus() -> list[GPUInfo]:
    """Detect AMD GPUs via rocm-smi when installed."""
    if not _safe_which("rocm-smi"):
        return []
    output = _run_cmd(["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"])
    if not output:
        return []
    return _parse_rocm_smi_json(output)


def _detect_apple_silicon_gpu(ram_total_mb: int, ram_available_mb: int) -> list[GPUInfo]:
    """Build a unified-memory GPUInfo entry for Apple Silicon Macs."""
    brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    chip_name = brand.strip() if brand and brand.strip() else "Apple Silicon"
    ram_total_gb = ram_total_mb / MIB_PER_GIB
    ratio = 0.66 if ram_total_gb <= 36.0 else 0.75
    vram_total_mb = max(0, int(ram_total_mb * ratio))
    vram_free_mb = min(vram_total_mb, max(0, int(ram_available_mb * ratio)))
    return [
        GPUInfo(
            index=0,
            name=chip_name,
            vendor="apple",
            vram_total_mb=vram_total_mb,
            vram_free_mb=vram_free_mb,
            is_unified=True,
        )
    ]


def _infer_gpu_vendor(name: str) -> Literal["nvidia", "amd", "intel", "apple", "unknown"]:
    """Infer GPU vendor literal from adapter display name."""
    lower = name.lower()
    if "nvidia" in lower or "geforce" in lower or "quadro" in lower or "rtx" in lower:
        return "nvidia"
    if "amd" in lower or "radeon" in lower or "firepro" in lower:
        return "amd"
    if "intel" in lower or "arc" in lower or "uhd" in lower or "iris" in lower:
        return "intel"
    if "apple" in lower:
        return "apple"
    return "unknown"


def _parse_registry_memory_bytes(value: Any) -> int:
    """Convert a Windows registry VRAM value (QWORD, DWORD, or REG_BINARY) to bytes."""
    if isinstance(value, int):
        return value if value > 0 else 0
    if isinstance(value, (bytes, bytearray)) and len(value) in {4, 8}:
        return int.from_bytes(value, byteorder="little", signed=False)
    return 0


def _detect_windows_registry_gpus() -> list[GPUInfo]:
    """Safely read non-NVIDIA display adapters from the Windows registry as fallback."""
    if sys.platform != "win32":
        return []
    try:
        import winreg
    except ImportError:
        return []

    class_path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    gpus: list[GPUInfo] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_path) as class_key:
            subkey_index = 0
            while True:
                try:
                    subkey_name = winreg.EnumKey(class_key, subkey_index)
                except OSError:
                    break
                subkey_index += 1
                if not subkey_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(class_key, subkey_name) as adapter_key:
                        name, _ = winreg.QueryValueEx(adapter_key, "DriverDesc")
                        if not isinstance(name, str) or not name.strip():
                            continue
                        lower_name = name.lower()
                        if "microsoft basic" in lower_name or "indirect display" in lower_name:
                            continue
                        vendor = _infer_gpu_vendor(name)
                        if vendor == "nvidia":
                            continue

                        vram_bytes = 0
                        for reg_key in (
                            "HardwareInformation.qwMemorySize",
                            "HardwareInformation.MemorySize",
                        ):
                            try:
                                raw_val, _ = winreg.QueryValueEx(adapter_key, reg_key)
                                vram_bytes = _parse_registry_memory_bytes(raw_val)
                                if vram_bytes > 0:
                                    break
                            except OSError:
                                continue

                        if vram_bytes <= 0:
                            continue

                        driver_version: str | None = None
                        try:
                            raw_ver, _ = winreg.QueryValueEx(adapter_key, "DriverVersion")
                            if isinstance(raw_ver, str) and raw_ver.strip():
                                driver_version = raw_ver.strip()
                        except OSError:
                            pass

                        total_mb = vram_bytes // _BYTES_PER_MIB
                        gpus.append(
                            GPUInfo(
                                index=len(gpus),
                                name=name.strip(),
                                vendor=vendor,
                                vram_total_mb=total_mb,
                                vram_free_mb=int(total_mb * 0.85),
                                driver_version=driver_version,
                                is_unified=False,
                            )
                        )
                except OSError:
                    continue
    except OSError:
        return []
    return gpus


def _detect_gpus(ram_total_mb: int, ram_available_mb: int) -> tuple[list[GPUInfo], bool]:
    """Detect GPUs and return (gpu_list, is_unified_memory)."""
    machine = platform.machine().lower()
    if sys.platform == "darwin" and machine in {"arm64", "aarch64"}:
        return _detect_apple_silicon_gpu(ram_total_mb, ram_available_mb), True

    nvidia_gpus = _detect_nvidia_gpus()
    if nvidia_gpus:
        return nvidia_gpus, False

    rocm_gpus = _detect_amd_rocm_gpus()
    if rocm_gpus:
        return rocm_gpus, False

    if sys.platform == "win32":
        win_gpus = _detect_windows_registry_gpus()
        if win_gpus:
            return win_gpus, False

    return [], False


def _detect_disk_space(models_dir: Path | None) -> tuple[int, str]:
    """Measure free disk space at models_dir or its nearest existing ancestor."""
    if models_dir is not None:
        target = models_dir
    else:
        try:
            target = Path.home() / ".kantan" / "models"
        except (OSError, RuntimeError):
            try:
                target = Path.cwd()
            except OSError:
                return 0, ""

    try:
        candidate = target.expanduser()
    except (OSError, RuntimeError):
        candidate = target

    if not candidate.is_absolute():
        try:
            candidate = Path.cwd() / candidate
        except OSError:
            pass

    current = candidate
    visited: set[str] = set()
    while str(current) not in visited:
        visited.add(str(current))
        try:
            if current.exists():
                usage = shutil.disk_usage(current)
                return int(usage.free), str(current)
        except OSError:
            pass
        parent = current.parent
        if parent == current:
            break
        current = parent

    try:
        fallback = Path.cwd()
        usage = shutil.disk_usage(fallback)
        return int(usage.free), str(fallback)
    except OSError:
        return 0, str(target)


def _is_default_runtime_url(base_url: str) -> bool:
    """Return True if base_url targets one of the built-in default local runtime ports."""
    try:
        parsed = urlparse(base_url.strip())
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    port = parsed.port
    return host in _LOCAL_HOSTS and port in _DEFAULT_PORTS


def _probe_ollama_tags(client: httpx.Client) -> tuple[bool, list[str], str]:
    """Probe Ollama's GET /api/tags endpoint."""
    try:
        resp = client.get(f"{OLLAMA_API_URL}/api/tags")
        resp.raise_for_status()
        payload = resp.json()
    except (httpx.HTTPError, OSError, ValueError):
        return False, [], "not running"

    models: list[str] = []
    raw_models = payload.get("models", []) if isinstance(payload, dict) else []
    if isinstance(raw_models, list):
        for item in raw_models:
            if isinstance(item, dict):
                name = item.get("name") or item.get("model")
                if isinstance(name, str) and name.strip():
                    models.append(name.strip())
    detail = f"running ({len(models)} model(s))" if models else "running"
    return True, models, detail


def _probe_openai_models(client: httpx.Client, url: str) -> tuple[bool, list[str], str]:
    """Probe an OpenAI-compatible GET <url>/models endpoint."""
    models_url = f"{url.rstrip('/')}/models"
    try:
        resp = client.get(models_url)
        resp.raise_for_status()
        payload = resp.json()
    except (httpx.HTTPError, OSError, ValueError):
        return False, [], "not running"

    models: list[str] = []
    if isinstance(payload, dict):
        entries = payload.get("data")
        if not isinstance(entries, list):
            entries = payload.get("models")
        if isinstance(entries, list):
            for item in entries:
                if isinstance(item, dict):
                    model_id = item.get("id") or item.get("name") or item.get("model")
                    if isinstance(model_id, str) and model_id.strip():
                        models.append(model_id.strip())
    detail = f"running ({len(models)} model(s))" if models else "running"
    return True, models, detail


def _timeout_for_url(url: str) -> httpx.Timeout:
    """Use a fast connect timeout on loopback ports to avoid Windows TCP SYN retry stalls."""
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
    return httpx.Timeout(_NETWORK_PROBE_TIMEOUT_S)


def _probe_runtimes(
    base_url: str | None = None,
    probe_network: bool = True,
) -> dict[str, RuntimeInfo]:
    """Probe installed CLI binaries and local HTTP endpoints concurrently."""
    ollama_exe = _safe_which("ollama")
    llama_exe = _safe_which("llama-server")
    lms_exe = _safe_which("lms")

    runtimes: dict[str, RuntimeInfo] = {
        "ollama": RuntimeInfo(
            name="ollama",
            installed=bool(ollama_exe),
            running=False,
            executable=ollama_exe,
            endpoint_url=OLLAMA_OPENAI_URL,
            detail="installed" if ollama_exe else "not installed",
        ),
        "llama_server": RuntimeInfo(
            name="llama_server",
            installed=bool(llama_exe),
            running=False,
            executable=llama_exe,
            endpoint_url=LLAMA_SERVER_URL,
            detail="installed" if llama_exe else "not installed",
        ),
        "lm_studio": RuntimeInfo(
            name="lm_studio",
            installed=bool(lms_exe),
            running=False,
            executable=lms_exe,
            endpoint_url=LM_STUDIO_URL,
            detail="installed" if lms_exe else "not detected",
        ),
    }

    custom_url: str | None = None
    if base_url and base_url.strip() and not _is_default_runtime_url(base_url):
        custom_url = base_url.strip().rstrip("/")
        runtimes["custom"] = RuntimeInfo(
            name="custom",
            installed=False,
            running=False,
            endpoint_url=custom_url,
            detail="not probed" if not probe_network else "not running",
        )

    if not probe_network:
        return runtimes

    tasks: list[tuple[str, str | None]] = [
        ("ollama", None),
        ("llama_server", LLAMA_SERVER_URL),
        ("lm_studio", LM_STUDIO_URL),
    ]
    if custom_url is not None:
        tasks.append(("custom", custom_url))

    local_only = (
        custom_url is None
        or _timeout_for_url(custom_url).connect == _LOCAL_CONNECT_TIMEOUT_S
    )
    client_timeout = (
        httpx.Timeout(
            connect=_LOCAL_CONNECT_TIMEOUT_S,
            read=_LOCAL_READ_TIMEOUT_S,
            write=0.5,
            pool=0.5,
        )
        if local_only
        else httpx.Timeout(_NETWORK_PROBE_TIMEOUT_S)
    )

    try:
        with httpx.Client(timeout=client_timeout) as shared_client:
            def _run_ollama() -> tuple[str, bool, list[str], str]:
                ok, models, detail = _probe_ollama_tags(shared_client)
                return ("ollama", ok, models, detail)

            def _run_openai(key: str, url: str) -> tuple[str, bool, list[str], str]:
                ok, models, detail = _probe_openai_models(shared_client, url)
                return (key, ok, models, detail)

            with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                futures = [
                    pool.submit(_run_ollama)
                    if url is None
                    else pool.submit(_run_openai, key, url)
                    for key, url in tasks
                ]
                for fut in futures:
                    key, ok, models, detail = fut.result()
                    if key == "custom":
                        runtimes["custom"].running = ok
                        runtimes["custom"].installed = ok
                        runtimes["custom"].running_models = models
                        runtimes["custom"].detail = detail
                    elif ok:
                        runtimes[key].running = True
                        runtimes[key].installed = True
                        runtimes[key].running_models = models
                        runtimes[key].detail = detail
    except (httpx.HTTPError, OSError, ValueError):
        pass

    return runtimes


def probe_hardware(
    models_dir: Path | None = None,
    base_url: str | None = None,
    probe_network: bool = True,
) -> HardwareProfile:
    """Inspect local CPU, RAM, GPUs, disk headroom, and available inference runtimes."""
    machine = platform.machine().lower() or "unknown"
    plat_label = f"{sys.platform}/{machine}"
    cpu_cores = os.cpu_count() or 1
    ram_total_mb, ram_available_mb = _detect_system_ram()
    disk_free_bytes, disk_path = _detect_disk_space(models_dir)

    if probe_network:
        with ThreadPoolExecutor(max_workers=2) as pool:
            gpu_fut = pool.submit(_detect_gpus, ram_total_mb, ram_available_mb)
            rt_fut = pool.submit(_probe_runtimes, base_url, True)
            gpus, is_unified_memory = gpu_fut.result()
            runtimes = rt_fut.result()
    else:
        gpus, is_unified_memory = _detect_gpus(ram_total_mb, ram_available_mb)
        runtimes = _probe_runtimes(base_url=base_url, probe_network=False)

    return HardwareProfile(
        platform=plat_label,
        cpu_cores=cpu_cores,
        ram_total_mb=ram_total_mb,
        ram_available_mb=ram_available_mb,
        gpus=gpus,
        is_unified_memory=is_unified_memory,
        disk_free_bytes=disk_free_bytes,
        disk_path=disk_path,
        runtimes=runtimes,
    )


def format_hardware_summary(profile: HardwareProfile) -> str:
    """Format a concise single-line hardware and runtime summary for the TUI header."""
    parts: list[str] = []

    if profile.is_unified_memory and profile.gpus:
        parts.append(
            f"{profile.primary_gpu_name} "
            f"({profile.ram_total_gb:.1f} GB Unified, "
            f"~{profile.unified_wired_budget_gb:.1f} GB GPU budget)"
        )
        parts.append(f"{profile.cpu_cores} cores")
    elif profile.has_gpu:
        parts.append(
            f"{profile.primary_gpu_name} "
            f"({profile.total_vram_gb:.1f} GB VRAM, {profile.free_vram_gb:.1f} GB free)"
        )
        parts.append(
            f"RAM {profile.ram_total_gb:.1f} GB ({profile.ram_available_gb:.1f} GB free)"
        )
    else:
        parts.append(f"CPU only ({profile.cpu_cores} cores)")
        parts.append(
            f"RAM {profile.ram_total_gb:.1f} GB ({profile.ram_available_gb:.1f} GB free)"
        )

    parts.append(f"Disk {profile.disk_free_gb:.1f} GB free")

    runtime_labels: list[str] = []
    for key, rt in profile.runtimes.items():
        label = key.replace("_", "-")
        if rt.running:
            runtime_labels.append(f"{label} (running)")
        elif rt.installed:
            runtime_labels.append(label)

    parts.append(f"Runtimes: {', '.join(runtime_labels) if runtime_labels else 'none'}")
    return " | ".join(parts).replace("\n", " ").replace("\r", " ")
