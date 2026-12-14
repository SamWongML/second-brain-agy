"""Apple Silicon MLX model manager for Qwen3-Embedding and Qwen3-Reranker.

Design invariants:
- Pure lazy imports: never imports `mlx`, `mlx_embeddings`, or `mlx_lm` at module load time
  so baseline sidecar startup stays instant and low-RSS.
- Commercial-safe license guard is enforced before checking backend availability or loading.
- Full eviction (`evict_all`) drops all model/tokenizer references, runs `gc.collect()`, and
  clears the MLX Metal allocator cache (`mlx.core.clear_cache()`).
"""

from __future__ import annotations

import gc
import importlib.util
import math
import sys
import threading
from typing import Any

from kb_sidecar.errors import (
    CapabilityUnavailableError,
    InvalidParamsError,
    ModelError,
    SidecarRpcError,
)
from kb_sidecar.policy import validate_license

_QWEN3_QUERY_INSTRUCT = (
    "Given a technical search query, retrieve relevant engineering documentation "
    "and architecture records"
)

_QWEN3_RERANK_SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and the "
    'Instruct provided. Note that the answer can only be "yes" or "no".'
)


def is_mlx_available() -> bool:
    """Return True if Apple Silicon MLX and either mlx-embeddings or mlx-lm are importable."""
    if importlib.util.find_spec("mlx") is None:
        return False
    return (
        importlib.util.find_spec("mlx_embeddings") is not None
        or importlib.util.find_spec("mlx_lm") is not None
    )


def _format_qwen3_query(text: str) -> str:
    if text.startswith("Instruct:"):
        return text
    return f"Instruct: {_QWEN3_QUERY_INSTRUCT}\nQuery: {text}"


def _format_qwen3_rerank_prompt(query: str, document: str) -> str:
    return (
        f"<|im_start|>system\n{_QWEN3_RERANK_SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n<Instruct>: {_QWEN3_QUERY_INSTRUCT}\n"
        f"<Query>: {query}\n<Document>: {document}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def _l2_normalize(vec: list[float]) -> list[float]:
    norm_sq = sum(v * v for v in vec)
    if norm_sq <= 0.0:
        return vec
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [v * inv_norm for v in vec]


def _truncate_and_normalize(
    vectors: list[list[float]],
    dimensions: int | None,
) -> tuple[list[list[float]], int]:
    if not vectors:
        return [], int(dimensions or 0)

    out: list[list[float]] = []
    for raw in vectors:
        vec = [float(x) for x in raw]
        if dimensions is not None and dimensions < len(vec):
            vec = vec[:dimensions]
        out.append(_l2_normalize(vec))
    return out, len(out[0])


def _extract_embedding_rows(output: Any) -> list[list[float]]:
    """Extract a 2D list of floats from mlx_embeddings generate/forward outputs."""
    candidate = output
    for attr in ("text_embeds", "embeddings", "pooler_output", "last_hidden_state"):
        if hasattr(candidate, attr):
            value = getattr(candidate, attr)
            if value is not None:
                candidate = value
                break

    if hasattr(candidate, "tolist"):
        rows = candidate.tolist()
    else:
        rows = list(candidate)

    if not rows:
        return []
    # Handle 1D vector for single text input
    if isinstance(rows[0], (int, float)):
        return [[float(x) for x in rows]]
    # Handle 3D [batch, seq, hidden] by taking last token (Qwen3 EOS pooling)
    if isinstance(rows[0], list) and rows[0] and isinstance(rows[0][0], list):
        return [[float(x) for x in seq[-1]] for seq in rows]
    return [[float(x) for x in row] for row in rows]


def _clear_mlx_cache() -> None:
    """Clear MLX Metal memory cache if mlx.core was imported in this process."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return
    clear_fn = getattr(mx, "clear_cache", None)
    if callable(clear_fn):
        clear_fn()
        return
    metal_mod = getattr(mx, "metal", None)
    metal_clear = getattr(metal_mod, "clear_cache", None) if metal_mod is not None else None
    if callable(metal_clear):
        metal_clear()


class MlxModelManager:
    """Thread-safe lazy loader & evictor for Apple Silicon MLX embedding/reranker models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._embedders: dict[str, tuple[Any, Any]] = {}
        self._rerankers: dict[str, tuple[str, Any, Any]] = {}

    def loaded_models(self) -> list[str]:
        with self._lock:
            names = set(self._embedders.keys()) | set(self._rerankers.keys())
            return sorted(names)

    def evict_all(self) -> list[str]:
        """Drop all loaded MLX models and reclaim Metal/Python memory."""
        with self._lock:
            evicted = sorted(set(self._embedders.keys()) | set(self._rerankers.keys()))
            self._embedders.clear()
            self._rerankers.clear()

        gc.collect()
        _clear_mlx_cache()
        return evicted

    def _get_or_load_embedder(self, model_id: str) -> tuple[Any, Any]:
        with self._lock:
            cached = self._embedders.get(model_id)
            if cached is not None:
                return cached

        if importlib.util.find_spec("mlx_embeddings") is None:
            raise CapabilityUnavailableError(
                "mlx",
                "Install Apple Silicon MLX support with `uv sync --extra mlx`.",
            )

        try:
            import mlx_embeddings  # type: ignore[import-not-found]

            loaded = mlx_embeddings.load(model_id)
            if not isinstance(loaded, tuple) or len(loaded) < 2:
                raise ModelError(
                    model_id,
                    "Unexpected return value from mlx_embeddings.load()",
                )
            model_obj, tokenizer = loaded[0], loaded[1]
        except CapabilityUnavailableError:
            raise
        except ModelError:
            raise
        except Exception as exc:
            raise ModelError(model_id, f"Failed to load MLX embedding model: {exc}") from exc

        with self._lock:
            self._embedders[model_id] = (model_obj, tokenizer)
        return model_obj, tokenizer

    def _get_or_load_reranker(self, model_id: str) -> tuple[str, Any, Any]:
        with self._lock:
            cached = self._rerankers.get(model_id)
            if cached is not None:
                return cached

        lower = model_id.lower()
        prefer_lm = "qwen3" in lower and "rerank" in lower

        if prefer_lm and importlib.util.find_spec("mlx_lm") is not None:
            try:
                import mlx_lm  # type: ignore[import-not-found]

                loaded = mlx_lm.load(model_id)
                model_obj, tokenizer = loaded[0], loaded[1]
                entry = ("mlx_lm", model_obj, tokenizer)
            except Exception as exc:
                raise ModelError(model_id, f"Failed to load MLX reranker via mlx_lm: {exc}") from exc
        elif importlib.util.find_spec("mlx_embeddings") is not None:
            try:
                import mlx_embeddings  # type: ignore[import-not-found]

                loaded = mlx_embeddings.load(model_id)
                model_obj, tokenizer = loaded[0], loaded[1]
                entry = ("mlx_embeddings", model_obj, tokenizer)
            except Exception as exc:
                raise ModelError(
                    model_id,
                    f"Failed to load MLX reranker via mlx_embeddings: {exc}",
                ) from exc
        elif importlib.util.find_spec("mlx_lm") is not None:
            try:
                import mlx_lm  # type: ignore[import-not-found]

                loaded = mlx_lm.load(model_id)
                model_obj, tokenizer = loaded[0], loaded[1]
                entry = ("mlx_lm", model_obj, tokenizer)
            except Exception as exc:
                raise ModelError(model_id, f"Failed to load MLX reranker via mlx_lm: {exc}") from exc
        else:
            raise CapabilityUnavailableError(
                "mlx",
                "Install Apple Silicon MLX support with `uv sync --extra mlx`.",
            )

        with self._lock:
            self._rerankers[model_id] = entry
        return entry

    def embed(
        self,
        *,
        model: str,
        texts: list[str],
        dimensions: int | None = None,
        is_query: bool = False,
        allow_non_commercial: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(model, str) or not model.strip():
            raise InvalidParamsError("`model` must be a non-empty string", field="model")
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise InvalidParamsError("`texts` must be a list of strings", field="texts")
        if dimensions is not None:
            if isinstance(dimensions, bool) or not isinstance(dimensions, int) or dimensions <= 0:
                raise InvalidParamsError(
                    "`dimensions` must be a positive integer or null",
                    field="dimensions",
                )
        if not isinstance(is_query, bool):
            raise InvalidParamsError("`is_query` must be a boolean", field="is_query")

        validate_license(model, allow_non_commercial=allow_non_commercial)

        if not is_mlx_available():
            raise CapabilityUnavailableError(
                "mlx",
                "Install Apple Silicon MLX support with `uv sync --extra mlx`.",
            )

        if not texts:
            return {
                "vectors": [],
                "dimensions": int(dimensions or 0),
                "model": model,
            }

        prepared = (
            [_format_qwen3_query(t) for t in texts]
            if (is_query and "qwen3" in model.lower())
            else list(texts)
        )

        model_obj, tokenizer = self._get_or_load_embedder(model)
        try:
            import mlx_embeddings  # type: ignore[import-not-found]

            output = mlx_embeddings.generate(model_obj, tokenizer, texts=prepared)
            raw_rows = _extract_embedding_rows(output)
            vectors, actual_dim = _truncate_and_normalize(raw_rows, dimensions)
        except SidecarRpcError:
            raise
        except Exception as exc:
            raise ModelError(model, f"MLX embedding inference failed: {exc}") from exc

        return {
            "vectors": vectors,
            "dimensions": actual_dim,
            "model": model,
        }

    def rerank(
        self,
        *,
        model: str,
        query: str,
        documents: list[str],
        top_n: int | None = None,
        allow_non_commercial: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(model, str) or not model.strip():
            raise InvalidParamsError("`model` must be a non-empty string", field="model")
        if not isinstance(query, str):
            raise InvalidParamsError("`query` must be a string", field="query")
        if not isinstance(documents, list) or not all(isinstance(d, str) for d in documents):
            raise InvalidParamsError("`documents` must be a list of strings", field="documents")
        if top_n is not None:
            if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n <= 0:
                raise InvalidParamsError(
                    "`top_n` must be a positive integer or null",
                    field="top_n",
                )

        validate_license(model, allow_non_commercial=allow_non_commercial)

        if not is_mlx_available():
            raise CapabilityUnavailableError(
                "mlx",
                "Install Apple Silicon MLX support with `uv sync --extra mlx`.",
            )

        if not documents:
            return {"scores": [], "model": model}

        backend, model_obj, tokenizer = self._get_or_load_reranker(model)
        try:
            if backend == "mlx_lm":
                scored = self._score_qwen3_lm(model_obj, tokenizer, query, documents)
            else:
                scored = self._score_cross_encoder(model_obj, tokenizer, query, documents)
        except Exception as exc:
            raise ModelError(model, f"MLX rerank inference failed: {exc}") from exc

        scored.sort(key=lambda item: (-item["score"], item["index"]))
        if top_n is not None:
            scored = scored[:top_n]

        return {
            "scores": scored,
            "model": model,
        }

    @staticmethod
    def _score_qwen3_lm(
        model_obj: Any,
        tokenizer: Any,
        query: str,
        documents: list[str],
    ) -> list[dict[str, Any]]:
        import mlx.core as mx  # type: ignore[import-not-found]

        yes_ids = tokenizer.encode("yes", add_special_tokens=False)
        no_ids = tokenizer.encode("no", add_special_tokens=False)
        if not yes_ids or not no_ids:
            raise RuntimeError("Tokenizer could not resolve 'yes'/'no' token IDs for Qwen3-Reranker")
        yes_id = yes_ids[-1]
        no_id = no_ids[-1]

        results: list[dict[str, Any]] = []
        for idx, doc in enumerate(documents):
            prompt = _format_qwen3_rerank_prompt(query, doc)
            token_ids = tokenizer.encode(prompt)
            input_arr = mx.array([token_ids])
            logits = model_obj(input_arr)
            last_logits = logits[0, -1, :]
            yes_logit = float(last_logits[yes_id].item())
            no_logit = float(last_logits[no_id].item())
            # Numerically stable 2-class softmax P(yes | yes, no)
            max_l = max(yes_logit, no_logit)
            exp_yes = math.exp(yes_logit - max_l)
            exp_no = math.exp(no_logit - max_l)
            prob = exp_yes / (exp_yes + exp_no)
            results.append({"index": idx, "score": float(prob)})
        return results

    @staticmethod
    def _score_cross_encoder(
        model_obj: Any,
        tokenizer: Any,
        query: str,
        documents: list[str],
    ) -> list[dict[str, Any]]:
        import mlx_embeddings  # type: ignore[import-not-found]

        pairs = [f"{query}\n{doc}" for doc in documents]
        output = mlx_embeddings.generate(model_obj, tokenizer, texts=pairs)
        rows = _extract_embedding_rows(output)
        results: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            raw_score = float(row[0]) if row else 0.0
            prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, raw_score))))
            results.append({"index": idx, "score": prob})
        return results

