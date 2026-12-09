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
    assert!(vault.join("repos").is_dir());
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

    // 6. kb import-scip
    let scip_file = vault.join("scip_sample.json");
    std::fs::write(
        &scip_file,
        r#"[{"src_symbol":"GraphSnapshot::run","dst_symbol":"FrozenCsr::out_edges","kind":"calls"}]"#,
    )
    .unwrap();
    let scip = Command::new(kb_bin())
        .args([
            "--vault",
            vault.to_str().unwrap(),
            "--offline-embedder",
            "import-scip",
            scip_file.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        scip.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&scip.stderr)
    );

    // 7. kb stdio real process pipe test (MCP 2026-07-28 server/discover + tools/list)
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
        // Verify SCIP edges imported by previous one-shot `kb import-scip` process persisted across restarts!
        writeln!(
            stdin,
            r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"kb_graph","arguments":{{"seed_ids":["GraphSnapshot::run"],"direction":"out","hops":1}}}}}}"#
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
    assert!(graph_text.contains("FrozenCsr::out_edges"));

    // 8. kb bench --regression --rerank-ab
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
