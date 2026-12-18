use std::io::Write;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tempfile::TempDir;

fn kb_bin() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_BIN_EXE_kb"))
}

fn meta_2026() -> Value {
    json!({
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {}
    })
}

fn parse_lock_url(lock_text: &str) -> Option<String> {
    lock_text
        .lines()
        .find_map(|line| line.trim().strip_prefix("url=").map(str::to_string))
}

#[test]
fn cli_full_vault_lifecycle_promote_ingest_sidecar_stdio_and_bench() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path();

    // 1. kb init
    let init = Command::new(kb_bin())
        .args(["--vault", vault.to_str().unwrap(), "init"])
        .output()
        .unwrap();
    assert!(
        init.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&init.stderr)
    );
    let init_json: Value = serde_json::from_slice(&init.stdout).unwrap();
    assert_eq!(init_json["initialized"], true);
    assert_eq!(init_json["active_tier"], "tier_a_local_candle");
    assert_eq!(init_json["storage_backend"], "lancedb");

    assert!(vault.join("raw").is_dir());
    assert!(vault.join("wiki").is_dir());
    assert!(vault.join("proposed").is_dir());
    assert!(!vault.join("repos").exists());
    assert!(vault.join("wiki/_graph_overrides.yaml").is_file());
    assert!(vault.join(".kb/local_only.ignore").is_file());
    let kb_toml = std::fs::read_to_string(vault.join("kb.toml")).unwrap();
    assert!(kb_toml.contains("enabled = false"));
    assert!(kb_toml.contains("paid_tier_verified = false"));
    assert!(kb_toml.contains("commercial_safe"));

    // 2. kb write (stage_proposal + create wiki note linking to proposal)
    let w1 = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "write",
            "--action",
            "stage_proposal",
            "--path",
            "proposed/draft-rag.md",
            "--title",
            "Draft Multi-Hop RAG",
            "--content",
            "# Multi-Hop\nUses sparse push-PPR and standalone lance_outbox.\n",
        ])
        .output()
        .unwrap();
    assert!(
        w1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&w1.stderr)
    );

    let w2 = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "write",
            "--action",
            "create",
            "--path",
            "wiki/index-note.md",
            "--title",
            "Architecture Hub",
            "--content",
            "# Hub\nSee [[draft-rag]] for retrieval.\n\n```md\n[[draft-rag]]\n```\n",
        ])
        .output()
        .unwrap();
    assert!(
        w2.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&w2.stderr)
    );

    // 3. Human-only CLI promotion: proposed/draft-rag.md -> wiki/multihop-rag.md
    //    Must rewrite [[draft-rag]] -> [[multihop-rag]] OUTSIDE code fence only!
    let prom = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "promote",
            "proposed/draft-rag.md",
            "wiki/multihop-rag.md",
        ])
        .output()
        .unwrap();
    assert!(
        prom.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&prom.stderr)
    );
    let hub_text = std::fs::read_to_string(vault.join("wiki/index-note.md")).unwrap();
    assert!(hub_text.contains("See [[multihop-rag]] for retrieval."));
    assert!(hub_text.contains("```md\n[[draft-rag]]\n```"));

    // 3b. Phase 1 `kb ingest` (`local_markdown` alias & `llms_txt`) stamps untrusted_external
    let ing_md = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "ingest",
            "--source-kind",
            "local_markdown",
            "--target-name",
            "upstream-guide.md",
            "--title",
            "Upstream Guide",
            "--content",
            "# Upstream\nExternal reference markdown.\n",
            "--library",
            "rmcp",
            "--version-range",
            ">=3.0.0, <4.0.0",
        ])
        .output()
        .unwrap();
    assert!(
        ing_md.status.success(),
        "kb ingest local_markdown failed; stderr: {}",
        String::from_utf8_lossy(&ing_md.stderr)
    );
    let ingested_raw = std::fs::read_to_string(vault.join("raw/upstream-guide.md")).unwrap();
    assert!(ingested_raw.contains("trust_tier: untrusted_external"));

    let ing_llms = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "ingest",
            "--source-kind",
            "llms_txt",
            "--target-name",
            "rmcp-llms.md",
            "--title",
            "RMCP llms.txt",
            "--content",
            "# rmcp\n> Official Rust MCP SDK 3.13.0\n- StreamableHttpService\n",
            "--library",
            "rmcp",
        ])
        .output()
        .unwrap();
    assert!(
        ing_llms.status.success(),
        "kb ingest llms_txt failed; stderr: {}",
        String::from_utf8_lossy(&ing_llms.stderr)
    );

    // 3c. `kb sidecar status` & `kb sidecar stop` (non-spawning, pure-Rust baseline)
    let sc_status = Command::new(kb_bin())
        .args(["--vault", vault.to_str().unwrap(), "sidecar", "status"])
        .output()
        .unwrap();
    assert!(
        sc_status.status.success(),
        "kb sidecar status failed; stderr: {}",
        String::from_utf8_lossy(&sc_status.stderr)
    );
    let sc_json: Value = serde_json::from_slice(&sc_status.stdout).unwrap();
    assert_eq!(sc_json["enabled"], false);
    assert_eq!(sc_json["running"], false);

    let sc_stop = Command::new(kb_bin())
        .args(["--vault", vault.to_str().unwrap(), "sidecar", "stop"])
        .output()
        .unwrap();
    assert!(sc_stop.status.success());
    let sc_stop_json: Value = serde_json::from_slice(&sc_stop.stdout).unwrap();
    assert_eq!(sc_stop_json["status"], "already_stopped");

    // 4. kb reindex, kb query, kb graph
    let reidx = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "reindex",
        ])
        .output()
        .unwrap();
    assert!(
        reidx.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&reidx.stderr)
    );

    let q = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "query",
            "sparse push-PPR standalone lance_outbox",
            "--local-only",
        ])
        .output()
        .unwrap();
    assert!(
        q.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&q.stderr)
    );
    let q_json: Value = serde_json::from_slice(&q.stdout).unwrap();
    assert!(
        q_json["hits"]
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h["path"] == "wiki/multihop-rag.md")
    );

    let gr = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "graph",
            "doc:wiki/index-note.md",
            "--direction",
            "out",
            "--hops",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        gr.status.success(),
        "kb graph failed; stderr: {}",
        String::from_utf8_lossy(&gr.stderr)
    );
    let gr_text = String::from_utf8_lossy(&gr.stdout);
    assert!(
        gr_text.contains("wiki/multihop-rag.md"),
        "expected promoted wikilink target in `kb graph` output: {gr_text}"
    );

    // 5. kb read via kb:// URI
    let rd = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "read",
            "kb://doc/wiki/multihop-rag.md",
            "--view",
            "frontmatter",
        ])
        .output()
        .unwrap();
    assert!(
        rd.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&rd.stderr)
    );
    let rd_json: Value = serde_json::from_slice(&rd.stdout).unwrap();
    assert_eq!(rd_json["content"]["status"], "active");
    assert_eq!(rd_json["hash"].as_str().unwrap().len(), 64);

    // 6. kb stdio real process pipe test (official rmcp 3.13.0 MCP 2026-07-28 inline lifecycle)
    let mut child = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "stdio",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        let meta = meta_2026();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": { "_meta": meta }
            })
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "_meta": meta,
                    "name": "kb_admin",
                    "arguments": { "action": "verify_policy" }
                }
            })
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "_meta": meta,
                    "name": "kb_traverse",
                    "arguments": {
                        "seed_ids": ["doc:wiki/index-note.md"],
                        "direction": "out",
                        "hops": 2
                    }
                }
            })
        )
        .unwrap();
    }
    let stdio_out = child.wait_with_output().unwrap();
    assert!(
        stdio_out.status.success(),
        "kb stdio failed: stderr={}",
        String::from_utf8_lossy(&stdio_out.stderr)
    );
    let stdio_str = String::from_utf8(stdio_out.stdout).unwrap();
    let stdio_replies: Vec<Value> = stdio_str
        .lines()
        .filter_map(|line| serde_json::from_str::<Value>(line.trim()).ok())
        .collect();
    assert_eq!(
        stdio_replies.len(),
        3,
        "expected 3 JSON-RPC replies, got:\n{stdio_str}"
    );
    let by_id = |id: i64| {
        stdio_replies
            .iter()
            .find(|v| v["id"].as_i64() == Some(id))
            .expect("missing reply id")
            .clone()
    };

    let discover_rpc = by_id(1);
    assert!(discover_rpc["result"]["capabilities"]["tools"].is_object());
    assert_eq!(discover_rpc["result"]["cacheScope"], "private");

    let policy_rpc = by_id(2);
    assert_eq!(policy_rpc["result"]["isError"], false);
    let policy_text = policy_rpc["result"]["content"][0]["text"].as_str().unwrap();
    let policy_inner: Value = serde_json::from_str(policy_text).unwrap();
    assert_eq!(policy_inner["passed"], true);

    let graph_rpc = by_id(3);
    assert_eq!(graph_rpc["result"]["isError"], false);
    let graph_text = graph_rpc["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        graph_text.contains("wiki/multihop-rag.md"),
        "expected promoted wikilink target in kb_traverse output: {graph_text}"
    );

    // 7. kb bench --regression (quality eval moved to `kb eval`)
    let bench = Command::new(kb_bin())
        .args(["--vault", vault.to_str().unwrap(), "bench", "--regression"])
        .output()
        .unwrap();
    assert!(
        bench.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let bench_json: Value = serde_json::from_slice(&bench.stdout).unwrap();
    assert_eq!(
        bench_json["storage_graph_regression"]["dual_plane_outbox_delete_filter_passed"],
        true
    );
    assert_eq!(
        bench_json["storage_graph_regression"]["lance_safe_retention_floor_passed"],
        true
    );
    assert_eq!(
        bench_json["storage_graph_regression"]["mcp_schema_union_free_passed"],
        true
    );
    assert_eq!(
        bench_json["storage_graph_regression"]["markdown_ast_zero_bisect_passed"],
        true
    );

    // 8. Phase 2 4-tier CLI subcommands: kb search, kb outline, kb traverse, kb hot-core, kb gaps
    let search_out = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "search",
            "sparse push-PPR standalone lance_outbox",
        ])
        .output()
        .unwrap();
    assert!(
        search_out.status.success(),
        "kb search failed: {}",
        String::from_utf8_lossy(&search_out.stderr)
    );
    let search_json: Value = serde_json::from_slice(&search_out.stdout).unwrap();
    assert!(
        search_json["cards"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["path"] == "wiki/multihop-rag.md"),
        "expected wiki/multihop-rag.md in kb search cards: {search_json}"
    );

    let outline_out = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "outline",
            "wiki/multihop-rag.md",
        ])
        .output()
        .unwrap();
    assert!(
        outline_out.status.success(),
        "kb outline failed: {}",
        String::from_utf8_lossy(&outline_out.stderr)
    );
    let outline_json: Value = serde_json::from_slice(&outline_out.stdout).unwrap();
    assert_eq!(outline_json["path"], "wiki/multihop-rag.md");

    let trav_out = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "traverse",
            "doc:wiki/index-note.md",
            "--direction",
            "out",
            "--hops",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        trav_out.status.success(),
        "kb traverse failed: {}",
        String::from_utf8_lossy(&trav_out.stderr)
    );
    assert!(String::from_utf8_lossy(&trav_out.stdout).contains("wiki/multihop-rag.md"));

    let hot_core_out = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "hot-core",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        hot_core_out.status.success(),
        "kb hot-core failed: {}",
        String::from_utf8_lossy(&hot_core_out.stderr)
    );
    let hc_json: Value = serde_json::from_slice(&hot_core_out.stdout).unwrap();
    assert_eq!(hc_json["uri"], "kb://standards/hot-core");
    assert_eq!(hc_json["etag"].as_str().unwrap().len(), 64);

    let gaps_out = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "gaps",
            "--window-days",
            "30",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        gaps_out.status.success(),
        "kb gaps failed: {}",
        String::from_utf8_lossy(&gaps_out.stderr)
    );
    let gaps_json: Value = serde_json::from_slice(&gaps_out.stdout).unwrap();
    assert_eq!(gaps_json["window_days"], 30);
}

#[test]
fn cli_daemon_lock_local_read_and_clear_billing_paused_end_to_end() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path();

    // 1. Initialize vault + create a local_only secret doc
    let init = Command::new(kb_bin())
        .args(["--vault", vault.to_str().unwrap(), "init"])
        .output()
        .unwrap();
    assert!(init.status.success());

    std::fs::create_dir_all(vault.join("secrets")).unwrap();
    std::fs::write(
        vault.join("secrets/api-notes.md"),
        "---\ntitle: Secret API\nstatus: active\n---\n# Secret\nLOCAL_HUMAN_ONLY_SECRET_123\n",
    )
    .unwrap();

    // 2. Reindex so secrets/api-notes.md is indexed, then verify local human CLI `kb read` AND `kb query` CAN access it
    let reidx_sec = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "reindex",
        ])
        .output()
        .unwrap();
    assert!(reidx_sec.status.success());

    let cli_q_sec = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "query",
            "LOCAL_HUMAN_ONLY_SECRET_123",
            "--mode",
            "lexical",
            "--local-only",
        ])
        .output()
        .unwrap();
    assert!(cli_q_sec.status.success());
    assert!(
        String::from_utf8_lossy(&cli_q_sec.stdout).contains("secrets/api-notes.md"),
        "local CLI `kb query` (LocalCli) must allow local_only docs locally"
    );

    let rd = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "read",
            "secrets/api-notes.md",
            "--view",
            "full",
        ])
        .output()
        .unwrap();
    assert!(
        rd.status.success(),
        "local CLI `kb read` must allow local_only docs; stderr: {}",
        String::from_utf8_lossy(&rd.stderr)
    );
    let rd_str = String::from_utf8_lossy(&rd.stdout);
    assert!(rd_str.contains("LOCAL_HUMAN_ONLY_SECRET_123"));

    // 3. Trip HTTP 402 billing_paused in `.kb/spend.sqlite` and verify `kb spend --clear-billing-paused` clears it!
    {
        let ledger =
            kb_core::SpendLedger::open(&vault.join(".kb/spend.sqlite"), 8.0, 9.5, 2.0).unwrap();
        ledger.trip_billing_paused("HTTP 402 test").unwrap();
        assert!(ledger.status().unwrap().billing_paused);
    }
    let spend_before = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "spend",
        ])
        .output()
        .unwrap();
    assert!(spend_before.status.success());
    let before_json: Value = serde_json::from_slice(&spend_before.stdout).unwrap();
    assert_eq!(before_json["billing_paused"], true);

    let spend_clear = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "spend",
            "--clear-billing-paused",
        ])
        .output()
        .unwrap();
    assert!(
        spend_clear.status.success(),
        "kb spend --clear-billing-paused failed; stderr: {}",
        String::from_utf8_lossy(&spend_clear.stderr)
    );
    let clear_json: Value = serde_json::from_slice(&spend_clear.stdout).unwrap();
    assert_eq!(clear_json["billing_paused"], false);

    // 4. Multi-process `.kb/daemon.lock`: hold exclusive lock via standalone `kb stdio`
    let mut stdio_child = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "stdio",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let stdin = stdio_child.stdin.as_mut().unwrap();
        let meta = meta_2026();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "server/discover",
                "params": { "_meta": meta }
            })
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "_meta": meta,
                    "name": "kb_read",
                    "arguments": { "target": "secrets/api-notes.md" }
                }
            })
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "_meta": meta,
                    "name": "kb_search",
                    "arguments": {
                        "query": "LOCAL_HUMAN_ONLY_SECRET_123"
                    }
                }
            })
        )
        .unwrap();
        stdin.flush().unwrap();
    }

    // Wait until `.kb/daemon.lock` records THIS `kb stdio` child's PID so we know it holds the flock!
    let expected_pid = format!("pid={}", stdio_child.id());
    let lock_path = vault.join(".kb/daemon.lock");
    let mut lock_ready = false;
    for _ in 0..250 {
        if let Ok(text) = std::fs::read_to_string(&lock_path)
            && text.contains(&expected_pid)
        {
            lock_ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        lock_ready,
        "kb stdio ({expected_pid}) should have acquired .kb/daemon.lock"
    );

    // While locked: mutating `kb reindex` MUST fail naming daemon.lock and suggesting --proxy-url!
    let locked_reindex = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "reindex",
        ])
        .output()
        .unwrap();
    assert!(
        !locked_reindex.status.success(),
        "concurrent kb reindex must fail while kb stdio holds daemon.lock"
    );
    let stderr = String::from_utf8_lossy(&locked_reindex.stderr);
    assert!(
        stderr.contains("daemon.lock") && stderr.contains("--proxy-url"),
        "lock error should name daemon.lock and suggest --proxy-url, got: {stderr}"
    );

    // While locked by non-HTTP `kb stdio`: read-only `kb status` MUST still succeed!
    let status_while_locked = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "status",
        ])
        .output()
        .unwrap();
    assert!(
        status_while_locked.status.success(),
        "read-only kb status must succeed while kb stdio holds daemon.lock; stderr: {}",
        String::from_utf8_lossy(&status_while_locked.stderr)
    );

    // Close stdin so `kb stdio` exits cleanly and releases `.kb/daemon.lock`
    drop(stdio_child.stdin.take());
    let stdio_out = stdio_child.wait_with_output().unwrap();
    assert!(stdio_out.status.success());
    let stdio_stdout = String::from_utf8_lossy(&stdio_out.stdout);
    assert!(
        stdio_stdout.contains("POLICY_PRIVACY_BLOCKED"),
        "MCP kb_read over stdio must reject secrets/api-notes.md: {stdio_stdout}"
    );
    assert!(
        !stdio_stdout.contains("LOCAL_HUMAN_ONLY_SECRET_123"),
        "MCP kb_search over stdio MUST NOT leak local_only content: {stdio_stdout}"
    );

    // After release: `kb reindex` MUST now succeed!
    let unlocked_reindex = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "reindex",
        ])
        .output()
        .unwrap();
    assert!(
        unlocked_reindex.status.success(),
        "kb reindex must succeed after daemon.lock release; stderr: {}",
        String::from_utf8_lossy(&unlocked_reindex.stderr)
    );
}

#[test]
fn cli_live_serve_daemon_proxies_read_only_commands_and_auto_proxies_stdio() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path();

    assert!(
        Command::new(kb_bin())
            .args(["--vault", vault.to_str().unwrap(), "init"])
            .status()
            .unwrap()
            .success()
    );

    std::fs::create_dir_all(vault.join("secrets")).unwrap();
    std::fs::write(
        vault.join("secrets/serve-secret.md"),
        "---\ntitle: Serve Secret\nstatus: active\n---\n# Private\nLIVE_SERVE_PROXY_SECRET_777\n",
    )
    .unwrap();
    std::fs::write(
        vault.join("wiki/serve-public.md"),
        "---\ntitle: Serve Public\nstatus: active\ndomain: transport\n---\n# Public\nLIVE_SERVE_PUBLIC_MARKER_888\n",
    )
    .unwrap();

    assert!(
        Command::new(kb_bin())
            .args([
                "--vault",
                vault.to_str().unwrap(),
                "--offline-embedder",
                "reindex",
            ])
            .status()
            .unwrap()
            .success()
    );

    // Spawn live `kb serve --port 0` (ephemeral loopback port).
    let serve_child = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "serve",
            "--port",
            "0",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // Ensure child is always cleaned up if an assertion fails below.
    struct ChildKillGuard(Option<std::process::Child>);
    impl Drop for ChildKillGuard {
        fn drop(&mut self) {
            if let Some(mut c) = self.0.take() {
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }
    let serve_pid = serve_child.id();
    let mut serve_guard = ChildKillGuard(Some(serve_child));

    // Wait for `.kb/daemon.lock` to publish `url=http://127.0.0.1:<port>` and `.kb/daemon.token`.
    let lock_path = vault.join(".kb/daemon.lock");
    let token_path = vault.join(".kb/daemon.token");
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut daemon_url = None;
    while Instant::now() < deadline {
        if let Ok(lock_txt) = std::fs::read_to_string(&lock_path)
            && lock_txt.contains(&format!("pid={serve_pid}"))
            && let Some(url) = parse_lock_url(&lock_txt)
            && token_path.is_file()
        {
            daemon_url = Some(url);
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    let daemon_url = daemon_url.expect("kb serve did not publish loopback url & daemon.token");
    assert!(daemon_url.starts_with("http://127.0.0.1:"));

    // 0. Lightweight `kb health` hits `GET /health` on the live daemon!
    let health_out = Command::new(kb_bin())
        .args(["--vault", vault.to_str().unwrap(), "health"])
        .output()
        .unwrap();
    assert!(
        health_out.status.success(),
        "kb health failed: {}",
        String::from_utf8_lossy(&health_out.stderr)
    );
    let health_json: Value = serde_json::from_slice(&health_out.stdout).unwrap();
    assert_eq!(health_json["status"], "ok");
    assert_eq!(health_json["pid"], serve_pid);
    assert_eq!(health_json["daemon_proxy"], true);

    // 1. Read-only `kb query` auto-proxies via `/daemon/proxy` (LocalCli allows local_only!)
    let q_out = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "query",
            "LIVE_SERVE_PROXY_SECRET_777",
            "--mode",
            "lexical",
            "--local-only",
        ])
        .output()
        .unwrap();
    assert!(
        q_out.status.success(),
        "proxied kb query failed: {}",
        String::from_utf8_lossy(&q_out.stderr)
    );
    assert!(String::from_utf8_lossy(&q_out.stdout).contains("secrets/serve-secret.md"));

    // 2. Read-only `kb read`, `kb status`, `kb spend`, `kb conflicts` all proxy cleanly
    let rd_out = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "read",
            "secrets/serve-secret.md",
            "--view",
            "full",
        ])
        .output()
        .unwrap();
    assert!(
        rd_out.status.success(),
        "proxied kb read failed: {}",
        String::from_utf8_lossy(&rd_out.stderr)
    );
    assert!(String::from_utf8_lossy(&rd_out.stdout).contains("LIVE_SERVE_PROXY_SECRET_777"));

    for cmd in ["status", "spend", "conflicts", "hot-core", "gaps"] {
        let out = Command::new(kb_bin())
            .args(["--vault", vault.to_str().unwrap(), cmd])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "proxied `kb {cmd}` failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let proxied_search = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "search",
            "LIVE_SERVE_PUBLIC_MARKER_888",
        ])
        .output()
        .unwrap();
    assert!(
        proxied_search.status.success(),
        "proxied kb search failed: {}",
        String::from_utf8_lossy(&proxied_search.stderr)
    );
    assert!(String::from_utf8_lossy(&proxied_search.stdout).contains("wiki/serve-public.md"));

    let proxied_outline = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "outline",
            "wiki/serve-public.md",
        ])
        .output()
        .unwrap();
    assert!(
        proxied_outline.status.success(),
        "proxied kb outline failed: {}",
        String::from_utf8_lossy(&proxied_outline.stderr)
    );
    assert!(String::from_utf8_lossy(&proxied_outline.stdout).contains("wiki/serve-public.md"));

    // 2b. Prove CLI genuinely hits `/daemon/proxy` with Bearer auth (not silent direct fallback):
    //     temporarily swap `.kb/daemon.token` to an invalid token -> MUST fail closed with UNAUTHORIZED!
    let saved_token = std::fs::read_to_string(&token_path).unwrap();
    std::fs::write(&token_path, "invalid-token-for-auth-proof\n").unwrap();
    let bad_tok_status = Command::new(kb_bin())
        .args(["--vault", vault.to_str().unwrap(), "status"])
        .output()
        .unwrap();
    std::fs::write(&token_path, &saved_token).unwrap();
    assert!(
        !bad_tok_status.status.success(),
        "kb status must fail closed with UNAUTHORIZED when daemon.token is invalid"
    );
    let bad_tok_err = String::from_utf8_lossy(&bad_tok_status.stderr);
    assert!(
        bad_tok_err.contains("UNAUTHORIZED"),
        "expected UNAUTHORIZED from /daemon/proxy, got: {bad_tok_err}"
    );

    // 3. Mutating `kb reindex` MUST fail while `kb serve` holds `.kb/daemon.lock`
    let locked_reidx = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "reindex",
        ])
        .output()
        .unwrap();
    assert!(!locked_reidx.status.success());
    let reidx_err = String::from_utf8_lossy(&locked_reidx.stderr);
    assert!(
        reidx_err.contains("daemon.lock") && reidx_err.contains(&daemon_url),
        "expected lock error naming daemon.lock and bound url `{daemon_url}`, got: {reidx_err}"
    );

    // 4. `kb stdio` (WITHOUT `--proxy-url`) auto-detects live `kb serve` and proxies MCP cleanly,
    //    while enforcing `CallerContext::McpAgent` privacy closure!
    let mut stdio_proxy = Command::new(kb_bin())
        .args(["--vault", vault.to_str().unwrap(), "stdio"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = stdio_proxy.stdin.as_mut().unwrap();
        let meta = meta_2026();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "_meta": meta,
                    "name": "kb_search",
                    "arguments": { "query": "LIVE_SERVE_PUBLIC_MARKER_888" }
                }
            })
        )
        .unwrap();
        writeln!(
            stdin,
            "{}",
            json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "_meta": meta,
                    "name": "kb_search",
                    "arguments": { "query": "LIVE_SERVE_PROXY_SECRET_777" }
                }
            })
        )
        .unwrap();
    }
    let proxy_out = stdio_proxy.wait_with_output().unwrap();
    assert!(
        proxy_out.status.success(),
        "auto-proxied kb stdio failed: {}",
        String::from_utf8_lossy(&proxy_out.stderr)
    );
    let proxy_stdout = String::from_utf8_lossy(&proxy_out.stdout);
    assert!(
        proxy_stdout.contains("wiki/serve-public.md"),
        "expected public hit over auto-proxied stdio: {proxy_stdout}"
    );
    assert!(
        !proxy_stdout.contains("LIVE_SERVE_PROXY_SECRET_777")
            && !proxy_stdout.contains("secrets/serve-secret.md"),
        "auto-proxied MCP stdio MUST NOT leak local_only secret: {proxy_stdout}"
    );

    // 5. Gracefully terminate `kb serve` with SIGTERM -> cleans up `.kb/daemon.token` & releases lock!
    #[cfg(unix)]
    {
        // SAFETY: `serve_pid` is a child process spawned and owned by this test.
        unsafe {
            libc::kill(serve_pid as libc::pid_t, libc::SIGTERM);
        }
    }
    let mut child = serve_guard.0.take().unwrap();
    let status = child.wait().unwrap();
    assert!(
        status.success(),
        "kb serve should exit cleanly on SIGTERM, got: {status}"
    );
    assert!(
        !token_path.exists(),
        ".kb/daemon.token must be removed on clean kb serve shutdown"
    );

    // 6. After shutdown, direct embedded `kb status` and `kb reindex` succeed cleanly!
    let direct_status = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "status",
        ])
        .output()
        .unwrap();
    assert!(
        direct_status.status.success(),
        "direct fallback kb status failed after daemon exit: {}",
        String::from_utf8_lossy(&direct_status.stderr)
    );
}

#[test]
fn cli_phase2_eval_check_gates_and_compare_v1_passes_all_hard_floors() {
    let mut cmd = Command::new(kb_bin());
    #[cfg(not(debug_assertions))]
    cmd.args(["eval", "--check-gates", "--compare-v1", "--json"]);
    #[cfg(debug_assertions)]
    cmd.args(["eval", "--compare-v1", "--json"]);

    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "kb eval --compare-v1 failed!\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    #[cfg(not(debug_assertions))]
    assert_eq!(report["all_gates_passed"], true);
    let gates = report["gate_checks"].as_array().unwrap();
    for g in gates {
        let name = g["gate"].as_str().unwrap_or("");
        if cfg!(debug_assertions) && name == "p95 Latency (ms)" {
            continue;
        }
        assert_eq!(g["passed"], true, "Phase 2 hard gate `{name}` failed: {g}");
    }
    assert!(report["summary"]["queries_total"].as_u64().unwrap() >= 250);
    assert_eq!(report["summary"]["superseded_leaked_queries"], 0);
    assert_eq!(report["summary"]["privacy_leaked_queries"], 0);
    assert_eq!(report["summary"]["live_race_pre_edit_indexed"], true);
    assert_eq!(report["summary"]["live_race_post_sweep_read_blocked"], true);
    assert!(
        report["v1_comparison"]["ndcg_at_5_lift"].as_f64().unwrap() > 0.20,
        "v2 must beat v1 baseline by > 20 pts NDCG@5: {}",
        report["v1_comparison"]
    );
}
