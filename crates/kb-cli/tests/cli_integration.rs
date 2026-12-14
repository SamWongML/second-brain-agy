use std::io::Write;
use std::process::{Command, Stdio};

use tempfile::TempDir;

fn kb_bin() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_BIN_EXE_kb"))
}

#[test]
fn cli_full_vault_lifecycle_promote_stdio_and_bench() {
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
    assert!(vault.join("raw").is_dir());
    assert!(vault.join("wiki").is_dir());
    assert!(vault.join("proposed").is_dir());
    assert!(!vault.join("repos").exists());
    assert!(vault.join("wiki/_graph_overrides.yaml").is_file());
    assert!(vault.join(".kb/local_only.ignore").is_file());
    let kb_toml = std::fs::read_to_string(vault.join("kb.toml")).unwrap();
    assert!(kb_toml.contains("enabled = false"));
    assert!(kb_toml.contains("paid_tier_verified = false"));
    assert!(kb_toml.contains("api_key_keychain_service = \"kb-gemini-api-key\""));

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
            "# Multi-Hop\nUses dual-node CSR PPR and vec_triples.\n",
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

    // 4. kb reindex & kb query (--mode hybrid, --mode tree, --local-only)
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
            "dual-node CSR PPR vec_triples",
            "--local-only",
        ])
        .output()
        .unwrap();
    assert!(
        q.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&q.stderr)
    );
    let q_json: serde_json::Value = serde_json::from_slice(&q.stdout).unwrap();
    assert!(
        q_json["hits"]
            .as_array()
            .unwrap()
            .iter()
            .any(|h| h["path"] == "wiki/multihop-rag.md")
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
    let rd_json: serde_json::Value = serde_json::from_slice(&rd.stdout).unwrap();
    assert_eq!(rd_json["content"]["status"], "active");
    assert_eq!(rd_json["hash"].as_str().unwrap().len(), 64);

    // 6. kb stdio real process pipe test (MCP 2026-07-28 server/discover + verify_policy + kb_graph wikilink expansion)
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
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"server/discover","params":{{}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"kb_admin","arguments":{{"action":"verify_policy"}}}}}}"#
        )
        .unwrap();
        // Verify promoted wikilink edges persisted across process restarts!
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"kb_graph","arguments":{{"seed_ids":["doc:wiki/index-note.md"],"direction":"out","hops":2}}}}}}"#
        )
        .unwrap();
    }
    let stdio_out = child.wait_with_output().unwrap();
    assert!(stdio_out.status.success());
    let stdio_str = String::from_utf8(stdio_out.stdout).unwrap();
    let stdio_lines: Vec<&str> = stdio_str.lines().collect();
    assert_eq!(stdio_lines.len(), 3);
    let discover_rpc: serde_json::Value = serde_json::from_str(stdio_lines[0]).unwrap();
    assert_eq!(discover_rpc["result"]["protocolVersion"], "2026-07-28");
    let policy_rpc: serde_json::Value = serde_json::from_str(stdio_lines[1]).unwrap();
    assert_eq!(policy_rpc["result"]["isError"], false);
    let policy_text = policy_rpc["result"]["content"][0]["text"].as_str().unwrap();
    let policy_inner: serde_json::Value = serde_json::from_str(policy_text).unwrap();
    assert_eq!(policy_inner["passed"], true);
    let graph_rpc: serde_json::Value = serde_json::from_str(stdio_lines[2]).unwrap();
    assert_eq!(graph_rpc["result"]["isError"], false);
    let graph_text = graph_rpc["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        graph_text.contains("wiki/multihop-rag.md"),
        "expected promoted wikilink target in kb_graph output: {graph_text}"
    );

    // 7. kb bench --regression --rerank-ab
    let bench = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "bench",
            "--regression",
            "--rerank-ab",
        ])
        .output()
        .unwrap();
    assert!(
        bench.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&bench.stderr)
    );
    let bench_json: serde_json::Value = serde_json::from_slice(&bench.stdout).unwrap();
    assert_eq!(
        bench_json["storage_graph_regression"]["sqlite_vec_delete_update_filter_passed"],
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
    assert!(
        bench_json["storage_graph_regression"]
            .get("cast_parse_avg_us")
            .is_none(),
        "cast_parse_avg_us must be removed from RegressionBenchReport"
    );
    assert_eq!(bench_json["rerank_ab_30q"]["queries_evaluated"], 30);
    assert!(
        bench_json["rerank_ab_30q"]["process_rss_mib"]
            .as_f64()
            .is_some_and(|rss| rss > 0.0)
    );
    assert!(
        bench_json["rerank_ab_30q"]["baseline_rrf_ndcg10"]
            .as_f64()
            .unwrap()
            >= 0.85
    );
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
    let before_json: serde_json::Value = serde_json::from_slice(&spend_before.stdout).unwrap();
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
    let clear_json: serde_json::Value = serde_json::from_slice(&spend_clear.stdout).unwrap();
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

    // Send a ping and wait for its reply so we know `kb stdio` has acquired `.kb/daemon.lock`!
    {
        let stdin = stdio_child.stdin.as_mut().unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":1,"method":"ping","params":{{}}}}"#
        )
        .unwrap();
        stdin.flush().unwrap();
        // Also verify MCP `kb_read` AND `kb_query` over stdio STILL block `secrets/api-notes.md`!
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"kb_read","arguments":{{"target":"secrets/api-notes.md"}}}}}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"kb_query","arguments":{{"query":"LOCAL_HUMAN_ONLY_SECRET_123","mode":"lexical","local_only":true}}}}}}"#
        )
        .unwrap();
        stdin.flush().unwrap();
    }

    // Wait until `.kb/daemon.lock` records THIS `kb stdio` child's PID so we know it holds the flock!
    let expected_pid = format!("pid={}", stdio_child.id());
    let lock_path = vault.join(".kb/daemon.lock");
    let mut lock_ready = false;
    for _ in 0..200 {
        if let Ok(text) = std::fs::read_to_string(&lock_path)
            && text.contains(&expected_pid)
        {
            lock_ready = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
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

    // While locked: read-only `kb status` MUST still succeed!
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
        "read-only kb status must succeed while daemon.lock is held; stderr: {}",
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
        "MCP kb_query over stdio MUST NOT leak local_only content: {stdio_stdout}"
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
