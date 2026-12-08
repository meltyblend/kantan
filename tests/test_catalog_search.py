"""Unit tests for curated VLM catalog loading, fuzzy/similarity search, and HF GGUF search."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from kantan.inference.catalog import (
    installed_to_catalog_model,
    load_curated_catalog,
    match_installed_to_catalog,
    normalize_query,
    search_huggingface_gguf,
    search_models,
)
from kantan.inference.fit import NO_VISION_WARNING, rank_search_results
from kantan.inference.models import (
    GIB,
    FitTier,
    GPUInfo,
    HardwareProfile,
    InstalledModel,
    LocalSourceKind,
    ModelSource,
)

EXPECTED_CURATED_IDS = {
    "qwen2.5-vl-3b",
    "qwen2.5-vl-7b",
    "qwen2.5-vl-32b",
    "qwen2.5-vl-72b",
    "ui-tars-1.5-7b",
    "qwen3-vl-4b",
    "qwen3-vl-8b",
    "qwen3-vl-30b-a3b",
    "gemma3-4b",
    "gemma3-12b",
    "gemma3-27b",
    "minicpm-v-2.6-8b",
    "llama3.2-vision-11b",
    "smolvlm2-2.2b",
}


def _rtx_4070_super() -> HardwareProfile:
    return HardwareProfile(
        platform="win32",
        cpu_cores=16,
        ram_total_mb=32768,
        ram_available_mb=24576,
        gpus=[
            GPUInfo(
                index=0,
                name="NVIDIA GeForce RTX 4070 SUPER",
                vendor="nvidia",
                vram_total_mb=12288,
                vram_free_mb=10342,
            )
        ],
        disk_free_bytes=120 * GIB,
    )


def test_curated_catalog_schema_and_variants() -> None:
    catalog = load_curated_catalog()
    by_id = {m.id: m for m in catalog}
    assert set(by_id) == EXPECTED_CURATED_IDS
    assert len(catalog) == 14

    expected_quants = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M"]
    for model in catalog:
        assert model.source == ModelSource.CURATED
        assert model.has_vision is True
        assert model.description
        assert model.num_layers > 0
        assert model.kv_heads > 0
        assert model.head_dim > 0
        assert model.mmproj_gb > 0

        quants = [v.quant for v in model.variants]
        assert quants == expected_quants
        weights = [v.weights_gb for v in model.variants]
        assert weights == sorted(weights, reverse=True)
        bpws = [v.bits_per_weight for v in model.variants]
        assert bpws == sorted(bpws, reverse=True)

        if model.hf_repo is not None:
            assert model.mmproj_filename is not None
            assert all(v.gguf_filename for v in model.variants)
        else:
            assert all(v.gguf_filename is None for v in model.variants)

    assert by_id["llama3.2-vision-11b"].hf_repo is None
    assert by_id["llama3.2-vision-11b"].ollama_tag == "llama3.2-vision:11b"
    assert by_id["ui-tars-1.5-7b"].ollama_tag is None
    assert by_id["smolvlm2-2.2b"].ollama_tag is None
    assert by_id["qwen3-vl-30b-a3b"].is_moe is True
    assert by_id["qwen3-vl-30b-a3b"].params_b == 30.5
    assert by_id["qwen3-vl-30b-a3b"].active_params_b == 3.3


def test_load_curated_catalog_list_format(tmp_path: Path) -> None:
    custom = tmp_path / "custom_catalog.json"
    sample = [
        {
            "id": "demo-vlm-4b",
            "name": "Demo VLM 4B",
            "family": "Demo",
            "params_b": 4.0,
            "variants": [{"quant": "Q4_K_M", "weights_gb": 2.4}],
        }
    ]
    custom.write_text(json.dumps(sample), encoding="utf-8")
    loaded = load_curated_catalog(custom)
    assert len(loaded) == 1
    assert loaded[0].id == "demo-vlm-4b"


def test_normalize_query_and_installed_matching() -> None:
    assert normalize_query("Qwen2.5-VL:7B") == "qwen25vl7b"
    assert normalize_query("UI_TARS 1.5 - 7B") == "uitars157b"

    catalog = load_curated_catalog()
    by_id = {m.id: m for m in catalog}

    inst_7b = InstalledModel(
        id="ollama:qwen2.5vl:7b",
        display_name="qwen2.5vl:7b",
        backend="ollama",
        source=LocalSourceKind.OLLAMA,
        ollama_tag="qwen2.5vl:7b",
        size_bytes=int(4.7 * GIB),
        has_vision=True,
    )
    assert match_installed_to_catalog(by_id["qwen2.5-vl-7b"], [inst_7b]) == inst_7b
    assert match_installed_to_catalog(by_id["qwen2.5-vl-72b"], [inst_7b]) is None

    inst_repo = InstalledModel(
        id="local:uitars",
        display_name="UI-TARS custom",
        backend="gguf",
        source=LocalSourceKind.KANTAN,
        hf_repo="mradermacher/UI-TARS-1.5-7B-GGUF",
        gguf_path="C:/models/UI-TARS-1.5-7B.Q6_K.gguf",
        mmproj_path="C:/models/mmproj-UI-TARS-1.5-7B-f16.gguf",
        size_bytes=int(6.25 * GIB),
        mmproj_size_bytes=int(0.72 * GIB),
        has_vision=True,
    )
    assert match_installed_to_catalog(by_id["ui-tars-1.5-7b"], [inst_repo]) == inst_repo

    # Match by SHA-256 and by normalized family + params
    sha_model = by_id["qwen2.5-vl-3b"].model_copy(
        update={
            "variants": [
                by_id["qwen2.5-vl-3b"].variants[0].model_copy(update={"gguf_sha256": "e" * 64}),
                *by_id["qwen2.5-vl-3b"].variants[1:],
            ]
        }
    )
    inst_sha = InstalledModel(
        id="local:sha-match",
        display_name="renamed-model.gguf",
        backend="gguf",
        source=LocalSourceKind.CUSTOM_DIR,
        sha256="E" * 64,
        has_vision=True,
    )
    assert match_installed_to_catalog(sha_model, [inst_sha]) == inst_sha

    inst_family = InstalledModel(
        id="local:fam-match",
        display_name="custom-gemma-vision",
        backend="gguf",
        source=LocalSourceKind.LM_STUDIO,
        family="gemma-3",
        params_b=12.0,
        has_vision=True,
    )
    assert match_installed_to_catalog(by_id["gemma3-12b"], [inst_family]) == inst_family

    # Searching also finds unmatched local-only installed models
    local_only = InstalledModel(
        id="local:my-custom-cua-9b",
        display_name="MyCustomCUA 9B Vision",
        backend="gguf",
        source=LocalSourceKind.CUSTOM_DIR,
        gguf_path="D:/models/MyCustomCUA-9B-Q4_K_M.gguf",
        mmproj_path="D:/models/mmproj-MyCustomCUA-f16.gguf",
        size_bytes=int(5.4 * GIB),
        mmproj_size_bytes=int(0.6 * GIB),
        has_vision=True,
    )
    direct_local, _, _ = search_models(
        "MyCustomCUA",
        catalog,
        installed=[local_only],
        allow_hf_search=False,
    )
    assert direct_local
    assert direct_local[0][0].id == "local:my-custom-cua-9b"
    assert direct_local[0][0].source == ModelSource.LOCAL_ONLY

    # Custom installed model conversion preserves vision vs text-only metadata
    converted = installed_to_catalog_model(inst_repo)
    assert converted.source == ModelSource.LOCAL_ONLY
    assert converted.has_vision is True
    assert converted.variants[0].quant == "Q6_K"
    assert converted.mmproj_gb == pytest.approx(0.72, abs=0.02)

    text_inst = InstalledModel(
        id="local:custom-llama-8b",
        display_name="Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf",
        backend="gguf",
        source=LocalSourceKind.CUSTOM_DIR,
        gguf_path="D:/gguf/Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf",
        size_bytes=int(5.6 * GIB),
        has_vision=False,
    )
    converted_text = installed_to_catalog_model(text_inst)
    assert converted_text.has_vision is False
    assert converted_text.mmproj_gb == 0.0
    assert converted_text.variants[0].quant == "Q5_K_M"


def test_fuzzy_and_substring_catalog_queries() -> None:
    catalog = load_curated_catalog()

    direct_uitars, _, note = search_models("uitars", catalog, allow_hf_search=False)
    assert note is None
    assert direct_uitars
    assert direct_uitars[0][0].id == "ui-tars-1.5-7b"

    direct_qwen25, _, _ = search_models("qwen25vl", catalog, allow_hf_search=False)
    qwen25_ids = {m.id for m, _ in direct_qwen25}
    assert {"qwen2.5-vl-3b", "qwen2.5-vl-7b", "qwen2.5-vl-32b", "qwen2.5-vl-72b"}.issubset(
        qwen25_ids
    )

    direct_gemma, _, _ = search_models("gemma", catalog, allow_hf_search=False)
    gemma_ids = {m.id for m, _ in direct_gemma}
    assert gemma_ids == {"gemma3-4b", "gemma3-12b", "gemma3-27b"}

    # Typo query should still find UI-TARS via SequenceMatcher fuzzy matching
    direct_typo, _, _ = search_models("uitras", catalog, allow_hf_search=False)
    assert any(m.id == "ui-tars-1.5-7b" for m, _ in direct_typo)


def test_too_big_search_appends_fitting_similar_alternatives() -> None:
    catalog = load_curated_catalog()
    hw = _rtx_4070_super()

    candidates, hf_note = rank_search_results(
        "qwen2.5-vl-72b",
        hw,
        catalog,
        allow_hf_search=False,
    )
    assert hf_note is None

    direct = [c for c in candidates if not c.is_similar_suggestion]
    similar = [c for c in candidates if c.is_similar_suggestion]

    assert len(direct) == 1
    assert direct[0].model.id == "qwen2.5-vl-72b"
    assert direct[0].fit_tier == FitTier.TOO_BIG
    assert "short by" in direct[0].fit_reason.lower()

    assert 1 <= len(similar) <= 5
    assert all(c.fit_tier in (FitTier.PERFECT, FitTier.GOOD) for c in similar)
    assert all(c.model.has_vision for c in similar)
    assert similar[0].model.id == "qwen2.5-vl-7b"
    assert "Qwen2.5-VL family" in similar[0].match_reason


def test_unknown_query_returns_fitting_similar_alternatives() -> None:
    catalog = load_curated_catalog()
    hw = _rtx_4070_super()

    candidates, _ = rank_search_results(
        "nonexistent-vlm-xyz-999",
        hw,
        catalog,
        allow_hf_search=False,
    )
    assert candidates
    assert all(c.is_similar_suggestion for c in candidates)
    assert len(candidates) <= 5
    assert all(c.fit_tier in (FitTier.PERFECT, FitTier.GOOD) for c in candidates)


def test_huggingface_gguf_search_with_and_without_mmproj_and_tree_fallback() -> None:
    seen_requests: list[httpx.Request] = []
    sha_vlm_q4 = "a" * 64
    sha_mmproj = "b" * 64
    sha_tree_q4 = "c" * 64

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.path == "/api/models":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "community/InternVL3-8B-GGUF",
                        "downloads": 12450,
                        "tags": ["gguf", "vision", "license:apache-2.0"],
                        "siblings": [
                            {
                                "rfilename": "InternVL3-8B-Q4_K_M.gguf",
                                "size": int(4.92 * GIB),
                                "lfs": {"sha256": sha_vlm_q4, "size": int(4.92 * GIB)},
                            },
                            {
                                "rfilename": "InternVL3-8B-Q8_0.gguf",
                                "size": int(8.35 * GIB),
                                "lfs": {"sha256": "d" * 64, "size": int(8.35 * GIB)},
                            },
                            {
                                "rfilename": "mmproj-InternVL3-8B-f16.gguf",
                                "size": int(0.68 * GIB),
                                "lfs": {"sha256": sha_mmproj, "size": int(0.68 * GIB)},
                            },
                        ],
                    },
                    {
                        # Missing sizes on siblings -> triggers /tree/main fallback; NO mmproj
                        "id": "community/PureText-7B-GGUF",
                        "downloads": 5200,
                        "tags": ["gguf"],
                        "siblings": [
                            {"rfilename": "PureText-7B-Q4_K_M.gguf"},
                        ],
                    },
                ],
            )
        if request.url.path == "/api/models/community/PureText-7B-GGUF/tree/main":
            return httpx.Response(
                200,
                json=[
                    {
                        "type": "file",
                        "path": "PureText-7B-Q4_K_M.gguf",
                        "size": int(4.4 * GIB),
                        "lfs": {"oid": sha_tree_q4, "size": int(4.4 * GIB)},
                    }
                ],
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as client:
        models, err = search_huggingface_gguf("internvl", limit=5, client=client)

    assert err is None
    assert len(models) == 2

    # Check query parameters passed to Hugging Face models API
    first_req = seen_requests[0]
    assert first_req.url.params["search"] == "internvl"
    assert first_req.url.params["filter"] == "gguf"
    assert first_req.url.params["sort"] == "downloads"
    assert first_req.url.params["direction"] == "-1"
    assert first_req.url.params["full"] == "true"

    vlm = models[0]
    assert vlm.source == ModelSource.HF_COMMUNITY
    assert vlm.hf_repo == "community/InternVL3-8B-GGUF"
    assert vlm.has_vision is True
    assert vlm.mmproj_filename == "mmproj-InternVL3-8B-f16.gguf"
    assert vlm.mmproj_sha256 == sha_mmproj
    assert vlm.mmproj_gb == pytest.approx(0.68, abs=0.02)
    q4 = next(v for v in vlm.variants if v.quant == "Q4_K_M")
    assert q4.gguf_filename == "InternVL3-8B-Q4_K_M.gguf"
    assert q4.gguf_sha256 == sha_vlm_q4
    assert q4.size_bytes == int(4.92 * GIB)
    assert q4.weights_gb == pytest.approx(4.92, abs=0.02)

    text_only = models[1]
    assert text_only.source == ModelSource.HF_COMMUNITY
    assert text_only.has_vision is False
    assert text_only.mmproj_filename is None
    assert text_only.mmproj_gb == 0.0
    assert text_only.variants[0].gguf_sha256 == sha_tree_q4
    assert text_only.variants[0].size_bytes == int(4.4 * GIB)

    # Scoring the HF results applies [No Vision] warning to the repo lacking mmproj
    hw = _rtx_4070_super()
    catalog = load_curated_catalog()
    with httpx.Client(transport=transport) as client:
        scored, note = rank_search_results(
            "internvl",
            hw,
            catalog,
            allow_hf_search=True,
            hf_client=client,
        )
    assert note is None
    text_cand = next(c for c in scored if c.model.hf_repo == "community/PureText-7B-GGUF")
    vlm_cand = next(c for c in scored if c.model.hf_repo == "community/InternVL3-8B-GGUF")
    assert NO_VISION_WARNING in text_cand.warnings
    assert NO_VISION_WARNING not in vlm_cand.warnings
    assert vlm_cand.score > text_cand.score + 30


def test_huggingface_search_deduplicates_curated_repo() -> None:
    catalog = load_curated_catalog()

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=[
                {
                    "id": "Qwen/Qwen2.5-VL-7B-Instruct-GGUF",
                    "siblings": [
                        {
                            "rfilename": "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
                            "size": int(4.68 * GIB),
                        },
                        {
                            "rfilename": "mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf",
                            "size": int(0.72 * GIB),
                        },
                    ],
                }
            ],
        )

    with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
        direct, _, note = search_models(
            "qwen2.5-vl-7b",
            catalog,
            allow_hf_search=True,
            hf_client=client,
        )

    assert note is None
    repos = [m.hf_repo for m, _ in direct if m.hf_repo]
    assert repos.count("Qwen/Qwen2.5-VL-7B-Instruct-GGUF") == 1
    assert direct[0][0].source == ModelSource.CURATED


def test_huggingface_search_graceful_offline_fallback() -> None:
    catalog = load_curated_catalog()
    hw = _rtx_4070_super()

    def _offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("DNS resolution failed", request=request)

    def _server_error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable", request=request)

    with httpx.Client(transport=httpx.MockTransport(_offline_handler)) as client:
        hf_models, err = search_huggingface_gguf("uitars", client=client)
        assert hf_models == []
        assert err is not None
        assert "Hugging Face search unavailable" in err

        ranked, note = rank_search_results(
            "uitars",
            hw,
            catalog,
            allow_hf_search=True,
            hf_client=client,
        )
        assert note is not None
        assert "Hugging Face search unavailable" in note
        assert any(c.model.id == "ui-tars-1.5-7b" for c in ranked)

    with httpx.Client(transport=httpx.MockTransport(_server_error_handler)) as client:
        hf_models_503, err_503 = search_huggingface_gguf("internvl", client=client)
        assert hf_models_503 == []
        assert err_503 is not None
        assert "Hugging Face search unavailable" in err_503
