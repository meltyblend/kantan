"""Unit tests for kantan.inference.gguf_meta and kantan.inference.local_models."""

import json
import os
import struct
from pathlib import Path
from typing import Any

import httpx
import pytest

from kantan.inference import gguf_meta, local_models
from kantan.inference.gguf_meta import (
    parse_params_from_name,
    parse_quant_from_name,
    read_gguf_metadata,
)
from kantan.inference.local_models import discover_local_models
from kantan.inference.models import LocalSourceKind

# GGUF type constants for synthetic binary builders
_T_UINT8 = 0
_T_UINT32 = 4
_T_FLOAT32 = 6
_T_BOOL = 7
_T_STRING = 8
_T_ARRAY = 9
_T_UINT64 = 10


def _pack_gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_kv_string(key: str, value: str) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<I", _T_STRING) + _pack_gguf_string(value)


def _pack_kv_u32(key: str, value: int) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<II", _T_UINT32, value)


def _pack_kv_bool(key: str, value: bool) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<IB", _T_BOOL, 1 if value else 0)


def _pack_kv_f32(key: str, value: float) -> bytes:
    return _pack_gguf_string(key) + struct.pack("<If", _T_FLOAT32, value)


def _pack_kv_string_array(key: str, items: list[str]) -> bytes:
    body = b"".join(_pack_gguf_string(item) for item in items)
    return _pack_gguf_string(key) + struct.pack("<IIQ", _T_ARRAY, _T_STRING, len(items)) + body


def _pack_kv_float_array(key: str, items: list[float]) -> bytes:
    body = b"".join(struct.pack("<f", item) for item in items)
    return _pack_gguf_string(key) + struct.pack("<IIQ", _T_ARRAY, _T_FLOAT32, len(items)) + body


def _build_gguf_v3(kv_blobs: list[bytes], version: int = 3, tensor_count: int = 12) -> bytes:
    """Build a valid synthetic binary GGUF v2/v3 file with trailing dummy tensor payload."""
    header = b"GGUF" + struct.pack("<IQQ", version, tensor_count, len(kv_blobs))
    return header + b"".join(kv_blobs) + b"\x00" * 64


def _write_model_gguf(
    path: Path,
    *,
    arch: str = "qwen2",
    name: str = "Qwen2.5-VL-7B-Instruct",
    basename: str = "qwen2.5-vl-7b",
    file_type: int = 15,
    size_label: str = "7B",
    context_length: int = 32768,
    block_count: int = 28,
    kv_heads: int = 4,
) -> Path:
    kv_blobs = [
        _pack_kv_string("general.architecture", arch),
        _pack_kv_string("general.name", name),
        _pack_kv_string("general.basename", basename),
        # Insert large arrays BEFORE remaining metadata to prove array skipping works cleanly
        _pack_kv_string_array("tokenizer.ggml.tokens", [f"tok_{i}" for i in range(256)]),
        _pack_kv_float_array("tokenizer.ggml.scores", [float(i) * 0.1 for i in range(256)]),
        _pack_kv_bool("tokenizer.ggml.add_bos_token", True),
        _pack_kv_f32("general.quantization_version", 2.0),
        _pack_kv_u32("general.file_type", file_type),
        _pack_kv_string("general.size_label", size_label),
        _pack_kv_u32(f"{arch}.context_length", context_length),
        _pack_kv_u32(f"{arch}.block_count", block_count),
        _pack_kv_u32(f"{arch}.attention.head_count_kv", kv_heads),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_build_gguf_v3(kv_blobs))
    return path


def _write_mmproj_gguf(
    path: Path,
    *,
    arch: str = "clip",
    basename: str = "qwen2.5-vl-7b",
    file_type: int = 30,
) -> Path:
    kv_blobs = [
        _pack_kv_string("general.architecture", arch),
        _pack_kv_string("general.basename", basename),
        _pack_kv_float_array("clip.vision.image_mean", [0.48145466, 0.4578275, 0.40821073]),
        _pack_kv_u32("general.file_type", file_type),
        _pack_kv_u32(f"{arch}.block_count", 32),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_build_gguf_v3(kv_blobs))
    return path


def _isolate_env(monkeypatch: pytest.MonkeyPatch, fake_home: Path) -> None:
    """Isolate filesystem discovery from the host user's real directories."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("LOCALAPPDATA", str(fake_home / "AppData" / "Local"))
    monkeypatch.setenv("HF_HOME", str(fake_home / ".cache" / "huggingface"))
    monkeypatch.delenv("OLLAMA_MODELS", raising=False)


def test_read_gguf_metadata_model_and_mmproj_with_arrays(tmp_path: Path) -> None:
    model_file = _write_model_gguf(tmp_path / "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf")
    meta = read_gguf_metadata(model_file)

    assert meta.parsed_from_header is True
    assert meta.version == 3
    assert meta.architecture == "qwen2"
    assert meta.name == "Qwen2.5-VL-7B-Instruct"
    assert meta.basename == "qwen2.5-vl-7b"
    assert meta.quantization == "Q4_K_M"
    assert meta.size_label == "7B"
    assert meta.context_length == 32768
    assert meta.block_count == 28
    assert meta.kv_head_count == 4
    assert meta.is_mmproj is False
    assert meta.size_bytes == model_file.stat().st_size

    mmproj_file = _write_mmproj_gguf(tmp_path / "mmproj-BF16.gguf")
    mm_meta = read_gguf_metadata(mmproj_file)
    assert mm_meta.parsed_from_header is True
    assert mm_meta.architecture == "clip"
    assert mm_meta.quantization == "BF16"
    assert mm_meta.block_count == 32
    assert mm_meta.is_mmproj is True


def test_read_gguf_metadata_corrupt_and_truncated_fallback(tmp_path: Path) -> None:
    bad_magic = tmp_path / "UI-TARS-1.5-7B-Q5_K_M.gguf"
    bad_magic.write_bytes(b"NOT_GGUF_DATA_AT_ALL_1234567890")
    meta_bad = read_gguf_metadata(bad_magic)
    assert meta_bad.parsed_from_header is False
    assert meta_bad.size_bytes == bad_magic.stat().st_size
    assert meta_bad.quantization == "Q5_K_M"
    assert meta_bad.is_mmproj is False

    truncated_mmproj = tmp_path / "mmproj-model-f16.gguf"
    # Valid header claiming 10 KV entries, but truncated immediately
    truncated_mmproj.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 10) + b"\x05\x00")
    meta_trunc = read_gguf_metadata(truncated_mmproj)
    assert meta_trunc.parsed_from_header is False
    assert meta_trunc.size_bytes == truncated_mmproj.stat().st_size
    assert meta_trunc.quantization == "F16"
    assert meta_trunc.is_mmproj is True


def test_parse_quant_and_params_helpers() -> None:
    assert parse_quant_from_name("Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf") == "Q4_K_M"
    assert parse_quant_from_name("gemma-3-12b-iq4_xs.gguf") == "IQ4_XS"
    assert parse_quant_from_name("mmproj-fp16.gguf") == "F16"
    assert parse_quant_from_name("model-BF16.gguf") == "BF16"
    assert parse_quant_from_name("llama3.2:latest") is None

    assert parse_params_from_name("Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf") == 7.0
    assert parse_params_from_name("Qwen3-VL-30B-A3B-Q4_K_M.gguf") == 30.0
    assert parse_params_from_name("Mixtral-8x7B-v0.1.gguf") == 56.0
    assert parse_params_from_name("SmolVLM-500M-Instruct.gguf") == 0.5
    assert parse_params_from_name("8.3B") == 8.3
    assert parse_params_from_name("mmproj-model-f16.gguf") is None


def test_kantan_manifest_discovery_validates_gguf_existence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_env(monkeypatch, tmp_path / "home")
    models_dir = tmp_path / "kantan_models"

    valid_dir = models_dir / "qwen25-vl-7b"
    gguf_file = _write_model_gguf(valid_dir / "Qwen2.5-VL-7B-Q4_K_M.gguf")
    mmproj_file = _write_mmproj_gguf(valid_dir / "mmproj-BF16.gguf")
    (valid_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model_id": "qwen2.5-vl-7b",
                "display_name": "Qwen2.5-VL 7B",
                "gguf_path": str(gguf_file),
                "mmproj_path": str(mmproj_file),
                "hf_repo": "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
                "sha256": "sha256:deadbeef",
            }
        ),
        encoding="utf-8",
    )

    # Stale manifest referencing a deleted GGUF must be skipped
    stale_dir = models_dir / "deleted-model"
    stale_dir.mkdir(parents=True)
    (stale_dir / "manifest.json").write_text(
        json.dumps({"model_id": "stale", "gguf_path": str(stale_dir / "missing.gguf")}),
        encoding="utf-8",
    )

    # Also pass valid_dir in extra_dirs to confirm Kantan entry wins deduplication
    found = discover_local_models(
        models_dir=models_dir,
        extra_dirs=[valid_dir],
        probe_network=False,
    )
    assert len(found) == 1
    model = found[0]
    assert model.id == "qwen2.5-vl-7b"
    assert model.source == LocalSourceKind.KANTAN
    assert model.backend == "gguf"
    assert model.gguf_path == str(gguf_file)
    assert model.mmproj_path == str(mmproj_file)
    assert model.has_vision is True
    assert model.quantization == "Q4_K_M"
    assert model.params_b == 7.0
    assert model.context_length == 32768
    assert model.sha256 == "deadbeef"
    assert model.hf_repo == "unsloth/Qwen2.5-VL-7B-Instruct-GGUF"


def test_gguf_directory_sibling_mmproj_pairing_shards_and_part_skip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    fake_home = tmp_path / "home"
    _isolate_env(monkeypatch, fake_home)

    # Multi-model folder with matching named mmproj siblings + ignored .part file
    extra_dir = tmp_path / "custom_ggufs"
    _write_model_gguf(
        extra_dir / "qwen2.5-vl-7b-Q4_K_M.gguf",
        name="Qwen2.5-VL-7B",
        basename="qwen2.5-vl-7b",
    )
    qwen_mm = _write_mmproj_gguf(
        extra_dir / "qwen2.5-vl-7b-mmproj-f16.gguf",
        basename="qwen2.5-vl-7b",
        file_type=1,
    )
    _write_model_gguf(
        extra_dir / "ui-tars-7b-Q4_K_M.gguf",
        name="UI-TARS-7B",
        basename="ui-tars-7b",
    )
    tars_mm = _write_mmproj_gguf(
        extra_dir / "ui-tars-7b-mmproj-BF16.gguf",
        basename="ui-tars-7b",
        file_type=30,
    )
    # Incomplete .part download must be skipped
    (extra_dir / "partial-model.gguf.part").write_bytes(b"incomplete")

    # Single-model HF cache folder with generic mmproj + sharded GGUF
    hf_snap = (
        fake_home
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Qwen--Qwen2.5-VL-32B-GGUF"
        / "snapshots"
        / "rev123"
    )
    shard1 = _write_model_gguf(
        hf_snap / "Qwen2.5-VL-32B-Q4_K_M-00001-of-00002.gguf",
        name="Qwen2.5-VL-32B",
        size_label="32B",
    )
    shard2 = hf_snap / "Qwen2.5-VL-32B-Q4_K_M-00002-of-00002.gguf"
    shard2.write_bytes(b"\x00" * 512)
    hf_mm = _write_mmproj_gguf(hf_snap / "mmproj-F16.gguf", basename="", file_type=1)

    # Too-deep GGUF (depth 5 inside extra_dir) must be skipped
    deep_file = extra_dir / "a" / "b" / "c" / "d" / "e" / "too-deep-7b-Q4_K_M.gguf"
    _write_model_gguf(deep_file, name="TooDeep")

    found = discover_local_models(
        models_dir=tmp_path / "empty_kantan",
        extra_dirs=[extra_dir],
        probe_network=False,
    )

    by_name = {m.display_name: m for m in found}
    assert set(by_name.keys()) == {"Qwen2.5-VL-7B", "UI-TARS-7B", "Qwen2.5-VL-32B"}

    assert by_name["Qwen2.5-VL-7B"].mmproj_path == str(qwen_mm)
    assert by_name["Qwen2.5-VL-7B"].has_vision is True
    assert by_name["UI-TARS-7B"].mmproj_path == str(tars_mm)
    assert by_name["UI-TARS-7B"].has_vision is True

    hf_model = by_name["Qwen2.5-VL-32B"]
    assert hf_model.source == LocalSourceKind.HF_CACHE
    assert hf_model.hf_repo == "Qwen/Qwen2.5-VL-32B-GGUF"
    assert hf_model.mmproj_path == str(hf_mm)
    assert hf_model.size_bytes == shard1.stat().st_size + 512
    assert hf_model.has_vision is True


def test_ollama_http_api_tags_and_ps_and_openai_endpoints(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_env(monkeypatch, tmp_path / "home")
    extra_dir = tmp_path / "ggufs"
    local_gguf = _write_model_gguf(extra_dir / "Qwen2.5-VL-7B-Q4_K_M.gguf")

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "http://127.0.0.1:11434/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen2.5vl:7b",
                            "size": 5_900_000_000,
                            "digest": "abc123",
                            "details": {
                                "family": "qwen25vl",
                                "families": ["qwen25vl", "clip"],
                                "parameter_size": "8.3B",
                                "quantization_level": "Q4_K_M",
                            },
                        },
                        {
                            "name": "llama3.2:3b",
                            "size": 2_000_000_000,
                            "digest": "def456",
                            "details": {
                                "family": "llama",
                                "families": ["llama"],
                                "parameter_size": "3.2B",
                                "quantization_level": "Q4_K_M",
                            },
                        },
                    ]
                },
            )
        if url == "http://127.0.0.1:11434/api/ps":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5vl:7b", "size_vram": 6_100_000_000}]},
            )
        if url == "http://127.0.0.1:8080/v1/models":
            return httpx.Response(200, json={"data": [{"id": local_gguf.name}]})
        if url == "http://127.0.0.1:9001/v1/models":
            return httpx.Response(200, json={"data": [{"id": "remote-qwen2.5-vl-72b"}]})
        raise httpx.ConnectError("refused", request=request)

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def fake_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(local_models.httpx, "Client", fake_client)

    found = discover_local_models(
        models_dir=tmp_path / "empty_kantan",
        extra_dirs=[extra_dir],
        base_url="http://127.0.0.1:9001/v1",
        probe_network=True,
    )

    by_id = {m.id: m for m in found}
    qwen_ollama = by_id["ollama:qwen2.5vl:7b"]
    assert qwen_ollama.backend == "ollama"
    assert qwen_ollama.source == LocalSourceKind.OLLAMA
    assert qwen_ollama.has_vision is True
    assert qwen_ollama.is_running is True
    assert qwen_ollama.in_vram is True
    assert qwen_ollama.params_b == 8.3
    assert qwen_ollama.quantization == "Q4_K_M"

    llama_ollama = by_id["ollama:llama3.2:3b"]
    assert llama_ollama.has_vision is False
    assert llama_ollama.is_running is False
    assert llama_ollama.in_vram is False

    # Existing local GGUF matched by llama-server /v1/models should be marked running
    matched_gguf = by_id[f"custom_dir:{local_gguf.stem}"]
    assert matched_gguf.is_running is True
    assert matched_gguf.endpoint_url == "http://127.0.0.1:8080/v1"

    # Unknown running model on custom base_url should be added as RUNNING_ENDPOINT
    remote = by_id["endpoint:http://127.0.0.1:9001/v1:remote-qwen2.5-vl-72b"]
    assert remote.backend == "endpoint"
    assert remote.source == LocalSourceKind.RUNNING_ENDPOINT
    assert remote.is_running is True
    assert remote.has_vision is True
    assert remote.params_b == 72.0


def test_ollama_offline_manifest_discovery(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _isolate_env(monkeypatch, tmp_path / "home")
    ollama_models = tmp_path / "ollama_models"
    monkeypatch.setenv("OLLAMA_MODELS", str(ollama_models))

    llava_manifest = (
        ollama_models / "manifests" / "registry.ollama.ai" / "library" / "llava" / "7b"
    )
    llava_manifest.parent.mkdir(parents=True)
    llava_manifest.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": "sha256:aaa111",
                        "size": 4_100_000_000,
                    },
                    {
                        "mediaType": "application/vnd.ollama.image.projector",
                        "digest": "sha256:bbb222",
                        "size": 620_000_000,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    text_manifest = (
        ollama_models / "manifests" / "registry.ollama.ai" / "library" / "llama3.2" / "3b"
    )
    text_manifest.parent.mkdir(parents=True)
    text_manifest.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "layers": [
                    {
                        "mediaType": "application/vnd.ollama.image.model",
                        "digest": "sha256:ccc333",
                        "size": 2_000_000_000,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    # Simulate Ollama HTTP API unreachable -> falls back to manifest files
    def refusing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    transport = httpx.MockTransport(refusing_handler)
    real_client = httpx.Client

    def fake_client(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(local_models.httpx, "Client", fake_client)

    found = discover_local_models(models_dir=tmp_path / "empty_kantan", probe_network=True)
    by_tag = {m.ollama_tag: m for m in found}

    assert set(by_tag.keys()) == {"llava:7b", "llama3.2:3b"}
    assert by_tag["llava:7b"].has_vision is True
    assert by_tag["llava:7b"].size_bytes == 4_100_000_000
    assert by_tag["llava:7b"].mmproj_size_bytes == 620_000_000
    assert by_tag["llava:7b"].sha256 == "aaa111"
    assert by_tag["llava:7b"].params_b == 7.0

    assert by_tag["llama3.2:3b"].has_vision is False
    assert by_tag["llama3.2:3b"].size_bytes == 2_000_000_000
    assert by_tag["llama3.2:3b"].mmproj_size_bytes == 0


def test_permission_error_safety_across_discovery_and_gguf_reader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def raise_perm(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("access denied by Windows sandbox")

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: raise_perm()))
    monkeypatch.setattr(os, "scandir", raise_perm)
    monkeypatch.setattr(local_models.httpx, "Client", raise_perm)

    found = discover_local_models(
        models_dir=tmp_path / "denied_models",
        extra_dirs=[tmp_path / "denied_extra"],
        probe_network=True,
    )
    assert found == []

    # Also verify read_gguf_metadata gracefully handles PermissionError on stat/open
    locked = tmp_path / "Qwen2.5-VL-7B-Q4_K_M.gguf"
    monkeypatch.setattr(Path, "stat", raise_perm)
    monkeypatch.setattr(Path, "open", raise_perm)
    meta = gguf_meta.read_gguf_metadata(locked)
    assert meta.parsed_from_header is False
    assert meta.size_bytes == 0
    assert meta.quantization == "Q4_K_M"
