# `kb` — Next-Generation Second Brain & Multi-Hop RAG Backend (Late-2026 SOTA)

Pure Rust 1.94 single-writer daemon and CLI implementing a Markdown/Git-canonical Second Brain with `>2`-hop structural retrieval, dual-era MCP (`2026-07-28` + `2025-11-25`), `gemini-decision-1` reranking with client spend circuit breakers, local `EmbeddingGemma 2` (Ollama MLX) + isolated `LocalReranker` failover, and a 3-state Obsidian 1.15.1 co-editing protocol.

## Workspace Architecture

- [`crates/kb-core`](crates/kb-core): Pure-Rust spec-exact BLAKE3, flat Obsidian-native YAML lossless editor, Markdown/ToC/wikilink/callout/`kb:auto` parser, code-aware FTS5 pre-tokenizer (`code_tokens`), fail-closed policy validation, `.kb/spend.sqlite` circuit breaker (`$8.00` soft / `$9.50` hard / `$2.00` 10-min burst / HTTP `402` `billing_paused`), and `.kb/telemetry.sqlite`.
- [`crates/kb-store`](crates/kb-store): `RetrievalStore` trait + unified bundled SQLite WAL store (weighted FTS5 `symbols`/`code_tokens`/`prose`, `vec_chunks` + `vec_triples` `int8` shortlist + exact `f32` cosine rescore, optional `KB_SQLITE_VEC_PATH` extension hook), lock-free `ArcSwap<GraphSnapshot { FrozenCsr, DeltaOverlay }>` with pre-PPR bi-temporal masking (`valid_until < as_of`) and `1 / deg(v)^0.6` hub normalization, real Tree-sitter `cAST` chunker/symbol extractor (Rust/TS/TSX/Python/Go), `GIT_OPTIONAL_LOCKS=0` co-change mining & worktree-safe lock detection, 3-state Obsidian 1.15.1 writer + `.kb/write_wal.sqlite` + 5 s write-loop breaker, and FSEvents debounced watcher.
- [`crates/kb-models`](crates/kb-models): Ollama `EmbeddingGemma 2` client (official asymmetric task prompts, MRL truncation + L2 re-normalization, FP16 ban + NaN guard, `wakeup_budget_ms = 3000`), `gemini-decision-1` `POST /v1beta/decisions` client (pointwise parallel fan-out + same-doc `m<=4` micro-batching, corrected upper/lower-tail early-exit gate, bimodal variance detection, prompt-injection quarantine, complete 4-path failover matrix), `LocalReranker` (`llama-server --cache-ram 0` `mxbai-rerank-large-v2-seq`, `zerank-1-small-ONNX` zELO worker, logistic calibration parity, headless Ollama `/v1/systemone` `kev:4b-q4_K_M` gate, fail-closed `CC-BY-NC-4.0` license guard), and selective prose claim extraction (`gemini-3.1-flash-lite` + 512-token windowed `GLiNER2.5`-compatible local fallback + `wiki/_graph_overrides.yaml`).
- [`crates/kb-engine`](crates/kb-engine): Stage 0 pre-router -> Tier 0 -> Tier 1 (`vec_triples` `Query-to-Triple` + CSR PPR + 1-RTT rerank) -> Tier 2 (Recognition Memory + Hop-2 PPR + Phase 2b gate, hard ceiling `<= 3` cloud RTTs), PageIndex L1 `mode="tree"`, L0/L1/L2 progressive disclosure, bounded frontier handles (`ppr_next <= 5`, `l1_toc <= 5`, `lsp_hints <= 4`), universal `job_id` background jobs, and mental-model epistemic boundaries.
- [`crates/kb-mcp`](crates/kb-mcp): Dual-era MCP `2026-07-28` (stateless `server/discover`, `ttlMs` + `cacheScope: "private"`, optional `SEP-2663` `io.modelcontextprotocol/tasks`) + `2025-11-25` (`initialize` + `Mcp-Session-Id`) over `127.0.0.1` Streamable HTTP (DNS-rebinding `Host`/`Origin` guard, `X-Accel-Buffering: no`, `500ms` SSE keep-alive, close-to-cancel `CancellationToken`) + `stdio`, exposing 6 flat union-free tools (`kb_query`, `kb_read`, `kb_graph`, `kb_write`, `kb_ingest`, `kb_admin`) and dual `kb://` resources.
- [`crates/kb-cli`](crates/kb-cli): `kb` binary + Phase-0 empirical verification harness (`kb bench`).

## Quick Start

```bash
# Build & verify everything
cargo test --workspace
cargo clippy --workspace --all-targets
cargo fmt --check

# Initialize a vault and run Phase-0 empirical checks + 30-query benchmark
cargo run -p kb-cli -- --vault /path/to/vault init
cargo run -p kb-cli -- --vault /path/to/vault bench

# Start single-writer daemon + FSEvents watcher + 127.0.0.1 MCP server
cargo run -p kb-cli -- --vault /path/to/vault serve --port 3741

# Or connect CLI coding agents over stdio
cargo run -p kb-cli -- --vault /path/to/vault stdio --proxy-url http://127.0.0.1:3741
```
