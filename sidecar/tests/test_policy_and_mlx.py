"""Tests for commercial-safe license guard and Apple Silicon MLX model manager."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from conftest import rpc_request

from kb_sidecar.errors import ERR_CAPABILITY_UNAVAILABLE, ERR_LICENSE_POLICY, LicensePolicyError
from kb_sidecar.mlx_models import MlxModelManager
from kb_sidecar.policy import validate_license


@pytest.mark.parametrize(
    "blocked_target",
    [
        "ColQwen2.5",
        "vidore/colqwen2.5-v0.2",
        "colqwen2_5-base",
        "jina-embeddings-v4",
        "jinaai/jina-reranker-v3",
        "jina-reranker-v3.5",
        "marker",
        "marker-pdf",
        "surya-ocr",
        "mineru",
        "opendatalab/mineru",
        "magic-pdf",
    ],
)
def test_license_guard_rejects_restricted_targets_by_default(blocked_target: str) -> None:
    with pytest.raises(LicensePolicyError) as exc_info:
        validate_license(blocked_target)
    assert exc_info.value.code == ERR_LICENSE_POLICY
    assert exc_info.value.data is not None
    assert exc_info.value.data["kind"] == "license_policy_violation"

    # Explicit opt-in override must allow it
    validate_license(blocked_target, allow_non_commercial=True)


@pytest.mark.parametrize(
    "allowed_target",
    [
        "Qwen/Qwen3-Embedding-0.6B",
        "mlx-community/Qwen3-Embedding-4B-4bit",
        "mlx-community/Qwen3-Reranker-4B-4bit",
        "Qwen/Qwen3-VL-Embedding-2B",
        "MongoDB/voyage-4-nano",
        "BAAI/bge-reranker-v2-m3",
        "ColModernVBERT",
        "vidore/colSmol-256M",
        "docling",
        "crawl4ai",
    ],
)
def test_license_guard_permits_commercial_safe_targets(allowed_target: str) -> None:
    validate_license(allowed_target)


def test_license_guard_enforced_over_unix_socket_rpc(sidecar_socket: Path) -> None:
    # Blocked models on embed & rerank
    resp_colqwen = rpc_request(
        sidecar_socket,
        "embed",
        {"model": "vidore/ColQwen2.5-v0.2", "texts": ["hello"], "is_query": True},
        req_id=10,
    )
    assert resp_colqwen["error"]["code"] == ERR_LICENSE_POLICY
    assert resp_colqwen["error"]["data"]["kind"] == "license_policy_violation"

    resp_jina_emb = rpc_request(
        sidecar_socket,
        "embed",
        {"model": "jinaai/jina-embeddings-v4", "texts": ["hello"]},
        req_id=11,
    )
    assert resp_jina_emb["error"]["code"] == ERR_LICENSE_POLICY

    resp_jina_rr = rpc_request(
        sidecar_socket,
        "rerank",
        {"model": "jina-reranker-v3.5", "query": "q", "documents": ["d1"]},
        req_id=12,
    )
    assert resp_jina_rr["error"]["code"] == ERR_LICENSE_POLICY

    # Blocked ETL engines on parse_document
    for bad_engine in ("marker", "mineru"):
        resp_etl = rpc_request(
            sidecar_socket,
            "parse_document",
            {"path": "/tmp/does-not-matter.pdf", "format": "pdf", "engine": bad_engine},
            req_id=13,
        )
        assert resp_etl["error"]["code"] == ERR_LICENSE_POLICY

    # With allow_non_commercial=True, license gate passes and reaches MLX availability check
    # (in default etl+dev env without mlx installed, returns CAPABILITY_UNAVAILABLE rather than LICENSE_POLICY).
    health = rpc_request(sidecar_socket, "health", req_id=14)["result"]
    if not health["capabilities"]["mlx"]:
        resp_override = rpc_request(
            sidecar_socket,
            "embed",
            {
                "model": "jina-embeddings-v4",
                "texts": ["hello"],
                "allow_non_commercial": True,
            },
            req_id=15,
        )
        assert resp_override["error"]["code"] == ERR_CAPABILITY_UNAVAILABLE

        resp_qwen = rpc_request(
            sidecar_socket,
            "embed",
            {
                "model": "mlx-community/Qwen3-Embedding-4B-4bit",
                "texts": ["architecture record"],
                "dimensions": 512,
                "is_query": False,
            },
            req_id=16,
        )
        assert resp_qwen["error"]["code"] == ERR_CAPABILITY_UNAVAILABLE
        assert resp_qwen["error"]["data"]["capability"] == "mlx"


def test_mlx_manager_embed_rerank_and_evict_with_mock_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Qwen3 query formatting, MRL truncation+L2 norm, reranker softmax, and cache eviction."""
    clear_cache_calls: list[bool] = []
    seen_embed_texts: list[list[str]] = []

    fake_mx = types.ModuleType("mlx.core")

    class _FakeScalar:
        def __init__(self, value: float) -> None:
            self._v = value

        def item(self) -> float:
            return self._v

    class _FakeLogitRow:
        def __init__(self, values: list[float]) -> None:
            self._values = values

        def __getitem__(self, idx: int) -> _FakeScalar:
            return _FakeScalar(self._values[idx])

    class _FakeLogits:
        def __init__(self, last_row: list[float]) -> None:
            self._row = _FakeLogitRow(last_row)

        def __getitem__(self, key: Any) -> _FakeLogitRow:
            return self._row

    fake_mx.array = lambda x: x  # type: ignore[attr-defined]
    fake_mx.clear_cache = lambda: clear_cache_calls.append(True)  # type: ignore[attr-defined]

    fake_mlx_pkg = types.ModuleType("mlx")
    fake_mlx_pkg.core = fake_mx  # type: ignore[attr-defined]

    fake_mlx_emb = types.ModuleType("mlx_embeddings")

    class _FakeEmbedOutput:
        def __init__(self, rows: list[list[float]]) -> None:
            self.text_embeds = rows

    def _fake_emb_load(model_id: str) -> tuple[str, str]:
        return (f"emb-model:{model_id}", "emb-tok")

    def _fake_emb_generate(model_obj: Any, tokenizer: Any, *, texts: list[str]) -> _FakeEmbedOutput:
        seen_embed_texts.append(list(texts))
        return _FakeEmbedOutput([[3.0, 4.0, 100.0, 200.0] for _ in texts])

    fake_mlx_emb.load = _fake_emb_load  # type: ignore[attr-defined]
    fake_mlx_emb.generate = _fake_emb_generate  # type: ignore[attr-defined]

    fake_mlx_lm = types.ModuleType("mlx_lm")

    class _FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            if text == "yes":
                return [1]
            if text == "no":
                return [0]
            # Signal relevance based on the <Document> segment only
            doc_segment = text.split("<Document>:", 1)[-1].lower()
            return [2] if "ivf_rq" in doc_segment else [3]

    class _FakeRerankModel:
        def __call__(self, arr: list[list[int]]) -> _FakeLogits:
            # token [2] -> strong yes; token [3] -> strong no
            if arr[0] == [2]:
                return _FakeLogits([-2.0, 4.0])  # no=-2, yes=4 -> high prob
            return _FakeLogits([3.0, -3.0])  # no=3, yes=-3 -> low prob

    fake_mlx_lm.load = lambda model_id: (_FakeRerankModel(), _FakeTokenizer())  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_embeddings", fake_mlx_emb)
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setattr("kb_sidecar.mlx_models.is_mlx_available", lambda: True)
    monkeypatch.setattr(
        "kb_sidecar.mlx_models.importlib.util.find_spec",
        lambda name: object() if name in {"mlx", "mlx_embeddings", "mlx_lm"} else None,
    )

    mgr = MlxModelManager()

    # 1. Embed with Qwen3 query prompt + MRL truncation to dim=2 + L2 normalization (3,4 -> 0.6,0.8)
    emb_res = mgr.embed(
        model="mlx-community/Qwen3-Embedding-4B-4bit",
        texts=["how does outbox work?"],
        dimensions=2,
        is_query=True,
    )
    assert emb_res["model"] == "mlx-community/Qwen3-Embedding-4B-4bit"
    assert emb_res["dimensions"] == 2
    assert len(emb_res["vectors"]) == 1
    assert math.isclose(emb_res["vectors"][0][0], 0.6, rel_tol=1e-6)
    assert math.isclose(emb_res["vectors"][0][1], 0.8, rel_tol=1e-6)
    assert seen_embed_texts[0][0].startswith("Instruct:")
    assert "Query: how does outbox work?" in seen_embed_texts[0][0]

    # 2. Rerank via Qwen3-Reranker causal yes/no scoring + descending sort + top_n
    rr_res = mgr.rerank(
        model="mlx-community/Qwen3-Reranker-4B-4bit",
        query="LanceDB quantization",
        documents=["unrelated cooking recipe", "LanceDB uses IVF_RQ quantization"],
        top_n=2,
    )
    assert rr_res["model"] == "mlx-community/Qwen3-Reranker-4B-4bit"
    assert len(rr_res["scores"]) == 2
    assert rr_res["scores"][0]["index"] == 1
    assert rr_res["scores"][0]["score"] > 0.99
    assert rr_res["scores"][1]["index"] == 0
    assert rr_res["scores"][1]["score"] < 0.01

    rr_top1 = mgr.rerank(
        model="mlx-community/Qwen3-Reranker-4B-4bit",
        query="LanceDB quantization",
        documents=["unrelated cooking recipe", "LanceDB uses IVF_RQ quantization"],
        top_n=1,
    )
    assert len(rr_top1["scores"]) == 1
    assert rr_top1["scores"][0]["index"] == 1

    assert sorted(mgr.loaded_models()) == [
        "mlx-community/Qwen3-Embedding-4B-4bit",
        "mlx-community/Qwen3-Reranker-4B-4bit",
    ]

    # 3. Evict drops all models and clears MLX Metal cache
    evicted = mgr.evict_all()
    assert evicted == [
        "mlx-community/Qwen3-Embedding-4B-4bit",
        "mlx-community/Qwen3-Reranker-4B-4bit",
    ]
    assert mgr.loaded_models() == []
    assert len(clear_cache_calls) == 1
