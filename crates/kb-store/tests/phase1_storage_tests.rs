//! Comprehensive Phase 1 Storage & Graph Cutover integration tests.
//!
//! Exercises `kb-store` exclusively through its public API (double-verifying Guardrail #3:
//! zero `arrow` or `lancedb` types appear anywhere in `kb-store`'s public surface).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use chrono::Utc;
use kb_core::taxonomy::version_range_bounds;
use kb_core::{
    AuthorityTier, DocStatus, LocalOnlyPrivacyFence, MIN_LANCE_COMPACTION_RETENTION_SECS, OutboxOp,
    OutboxTableKind, PrivacyLevel, StorageConfig, TemporalConflictKind, TrustTier, blake3_hex,
};
use kb_store::search_trait::SearchFilter as V2SearchFilter;
use kb_store::{
    AnnSynonymyConfig, CatalogChunkManifest, CatalogDocument, CatalogDocumentBundle,
    CatalogHeading, CatalogLink, CatalogSqliteStore, EdgeKind, GraphEdgeInput, IVF_RQ_MIN_ROWS,
    IndexChunkDoc, IndexClaimRecord, IndexVectorRecord, LanceSearchIndex, LiveGraph,
    McpTrajectoryEvent, NodeKind, SearchIndex, StagedCatalogChunk, discover_ann_synonymy_edges,
};
use tempfile::TempDir;

#[allow(clippy::too_many_arguments)]
fn make_catalog_doc(
    doc_id: &str,
    rel_path: &str,
    title: &str,
    status: DocStatus,
    privacy: PrivacyLevel,
    authority_tier: AuthorityTier,
    library: Option<&str>,
    version_range: Option<&str>,
    supersedes: Vec<&str>,
) -> CatalogDocument {
    let bounds = version_range.and_then(|v| version_range_bounds(v).ok());
    let now = Utc::now().timestamp();
    CatalogDocument {
        doc_id: doc_id.to_string(),
        rel_path: rel_path.to_string(),
        title: title.to_string(),
        doc_type: "adr".to_string(),
        authority_tier,
        status,
        superseded_by: None,
        trust_tier: TrustTier::TrustedLocal,
        privacy,
        pinned: authority_tier == AuthorityTier::CanonicalStandard,
        domain: Some("platform".to_string()),
        scope: Some("backend".to_string()),
        library: library.map(str::to_string),
        version_range: version_range.map(str::to_string),
        version_min_num: bounds.map(|b| b.version_min_num),
        version_max_num: bounds.map(|b| b.version_max_num),
        tags: vec!["phase1".to_string()],
        applies_to: vec![],
        supersedes: supersedes.into_iter().map(str::to_string).collect(),
        source_url: None,
        valid_from_epoch: None,
        valid_until_epoch: None,
        ingested_at_epoch: now,
        content_hash: blake3_hex(format!("{doc_id}:{title}").as_bytes()),
        chunk_merkle_root: String::new(),
        token_count: 120,
        l0_abstract: format!("Abstract for {title}"),
        updated_at: now,
    }
}

fn make_staged_chunk(
    doc: &CatalogDocument,
    chunk_id: &str,
    chunk_idx: usize,
    body: &str,
    title_headings_tags: &str,
    ident_tokens: &str,
    space_id: &str,
) -> StagedCatalogChunk {
    let chunk_hash = blake3_hex(format!("{title_headings_tags}\n{body}").as_bytes());
    let now = Utc::now().timestamp();
    let manifest = CatalogChunkManifest {
        chunk_id: chunk_id.to_string(),
        doc_id: doc.doc_id.clone(),
        parent_heading_id: Some(format!("{}#root", doc.doc_id)),
        chunk_idx,
        section_breadcrumb: format!("{} > Overview", doc.title),
        line_start: 1,
        line_end: 10,
        byte_start: 0,
        byte_end: body.len(),
        token_count: 40,
        is_atomic_block: false,
        is_pinned_callout: false,
        chunk_hash: chunk_hash.clone(),
        embedding_space_id: Some(space_id.to_string()),
        updated_at: now,
    };
    let staged_doc = IndexChunkDoc {
        chunk_id: chunk_id.to_string(),
        doc_id: doc.doc_id.clone(),
        rel_path: doc.rel_path.clone(),
        section_id: format!("{}#root", doc.doc_id),
        chunk_hash,
        title_headings_tags: title_headings_tags.to_string(),
        ident_tokens: ident_tokens.to_string(),
        body: body.to_string(),
        privacy: doc.privacy,
        status: doc.status,
        trust_tier: doc.trust_tier,
        doc_type: doc.doc_type.clone(),
        authority_tier: doc.authority_tier,
        domain: doc.domain.clone(),
        scope: doc.scope.clone(),
        library: doc.library.clone(),
        version_range: doc.version_range.clone(),
        version_min_num: doc.version_min_num,
        version_max_num: doc.version_max_num,
        valid_from_epoch: doc.valid_from_epoch,
        valid_until_epoch: doc.valid_until_epoch,
        is_pinned_callout: false,
    };
    StagedCatalogChunk {
        manifest,
        staged_doc: Some(staged_doc),
    }
}

fn make_basis_vec(dim: usize, hot_idx: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim];
    v[hot_idx % dim] = 1.0;
    v
}

#[tokio::test]
async fn crash_kill_delete_replays_surviving_tombstones_with_zero_ghosts() {
    let tmp = TempDir::new().unwrap();
    let catalog_path = tmp.path().join(".kb/catalog.db");
    let lance_dir = tmp.path().join(".kb/search.lance");
    let space = "qwen3_06b_mrl512";

    let doc_alpha = make_catalog_doc(
        "doc-alpha",
        "wiki/alpha.md",
        "Alpha Ghost Canary",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );
    let doc_beta = make_catalog_doc(
        "doc-beta",
        "wiki/beta.md",
        "Beta Control Note",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );

    let alpha_c0 = make_staged_chunk(
        &doc_alpha,
        "doc-alpha#c0",
        0,
        "UniqueAlphaCanaryToken distributed lease failover design.",
        "Alpha Ghost Canary",
        "UniqueAlphaCanaryToken",
        space,
    );
    let alpha_c1 = make_staged_chunk(
        &doc_alpha,
        "doc-alpha#c1",
        1,
        "Secondary chunk containing UniqueAlphaCanaryToken details.",
        "Alpha Ghost Canary Section Two",
        "UniqueAlphaCanaryToken",
        space,
    );
    let beta_c0 = make_staged_chunk(
        &doc_beta,
        "doc-beta#c0",
        0,
        "BetaSurvivingControlToken storage specification.",
        "Beta Control Note",
        "BetaSurvivingControlToken",
        space,
    );

    // Phase 1: Commit upserts and flush into LanceDB.
    {
        let catalog = CatalogSqliteStore::open(&catalog_path, 4).unwrap();
        let lance = LanceSearchIndex::open_default(&lance_dir).await.unwrap();

        catalog
            .upsert_document_bundle(&CatalogDocumentBundle {
                doc: doc_alpha.clone(),
                chunks: vec![alpha_c0.clone(), alpha_c1.clone()],
                headings: vec![],
                links: vec![],
                embedding_space_id: Some(space.to_string()),
            })
            .unwrap();
        catalog
            .upsert_document_bundle(&CatalogDocumentBundle {
                doc: doc_beta.clone(),
                chunks: vec![beta_c0.clone()],
                headings: vec![],
                links: vec![],
                embedding_space_id: Some(space.to_string()),
            })
            .unwrap();

        let pending = catalog.fetch_pending_outbox(100).unwrap();
        assert_eq!(pending.len(), 6); // 3 chunks * (FTS + Vec)

        let mut fts_batch = Vec::new();
        let mut vec_batch = Vec::new();
        let mut ack_ids = Vec::new();
        for row in &pending {
            assert!(catalog.is_outbox_entry_fresh(&row.entry).unwrap());
            let doc_payload = row.parse_staged_chunk_doc().unwrap().unwrap();
            match row.entry.table_kind {
                OutboxTableKind::ChunksFts => fts_batch.push(doc_payload),
                OutboxTableKind::ChunksVec => {
                    let v = if row.entry.doc_id == "doc-alpha" {
                        make_basis_vec(8, 0)
                    } else {
                        make_basis_vec(8, 1)
                    };
                    vec_batch.push(IndexVectorRecord::from_chunk_doc(&doc_payload, space, v));
                }
                _ => {}
            }
            ack_ids.push(row.entry.outbox_id);
        }
        lance.upsert_fts_chunks(&fts_batch).await.unwrap();
        lance.upsert_vec_chunks(space, &vec_batch).await.unwrap();
        catalog.ack_outbox_ids(&ack_ids).unwrap();
        assert_eq!(catalog.stats().pending_outbox_count, 0);

        // Verify alpha is searchable before delete.
        let fts_before = lance
            .search_fts("UniqueAlphaCanaryToken", &V2SearchFilter::default(), 10)
            .await
            .unwrap();
        assert_eq!(fts_before.len(), 2);
        let vec_before = lance
            .search_vec(
                space,
                &make_basis_vec(8, 0),
                &V2SearchFilter::default(),
                10,
                false,
            )
            .await
            .unwrap();
        assert!(vec_before.iter().any(|h| h.doc_id == "doc-alpha"));

        // Phase 2: Delete `doc-alpha` in SQLite (writes standalone `lance_outbox(op='delete')`).
        assert!(catalog.delete_document_by_id("doc-alpha").unwrap());

        // SIMULATE HARD CRASH BEFORE RECONCILER RUNS: drop both stores immediately!
    }

    // Phase 3: Reopen after simulated crash; tombstones MUST have survived (NO CASCADE WIPE!).
    let catalog = CatalogSqliteStore::open(&catalog_path, 4).unwrap();
    let lance = LanceSearchIndex::open_default(&lance_dir).await.unwrap();

    assert!(catalog.get_document_by_id("doc-alpha").unwrap().is_none());
    assert!(catalog.list_doc_chunks("doc-alpha").unwrap().is_empty());

    let tombstones = catalog.fetch_pending_outbox(100).unwrap();
    assert!(
        tombstones.iter().any(|r| {
            r.entry.doc_id == "doc-alpha"
                && r.entry.op == OutboxOp::Delete
                && r.entry.table_kind == OutboxTableKind::ChunksFts
                && r.is_doc_level_delete()
        }),
        "FTS delete tombstone MUST survive crash without cascade wipe: {tombstones:?}"
    );
    assert!(
        tombstones.iter().any(|r| {
            r.entry.doc_id == "doc-alpha"
                && r.entry.op == OutboxOp::Delete
                && r.entry.table_kind == OutboxTableKind::ChunksVec
                && r.entry.embedding_space_id.as_deref() == Some(space)
                && r.is_doc_level_delete()
        }),
        "Vec delete tombstone MUST survive crash without cascade wipe: {tombstones:?}"
    );

    // Replay surviving outbox tombstones against LanceDB and call checkout_latest().
    let mut ack_ids = Vec::new();
    for row in &tombstones {
        assert!(catalog.is_outbox_entry_fresh(&row.entry).unwrap());
        if row.entry.op == OutboxOp::Delete {
            match row.entry.table_kind {
                OutboxTableKind::ChunksFts => {
                    lance.delete_fts_by_doc_id(&row.entry.doc_id).await.unwrap();
                }
                OutboxTableKind::ChunksVec => {
                    let sp = row.entry.embedding_space_id.as_deref().unwrap_or(space);
                    lance
                        .delete_vec_by_doc_id(sp, &row.entry.doc_id)
                        .await
                        .unwrap();
                }
                OutboxTableKind::ClaimsVec => {
                    let sp = row.entry.embedding_space_id.as_deref().unwrap_or(space);
                    lance
                        .delete_claims_by_doc_id(sp, &row.entry.doc_id)
                        .await
                        .unwrap();
                }
                OutboxTableKind::VisualPages => {}
            }
        }
        ack_ids.push(row.entry.outbox_id);
    }
    lance.checkout_latest().await.unwrap();
    catalog.ack_outbox_ids(&ack_ids).unwrap();

    // Assert ZERO ghosts in BOTH `chunks_fts_v2` AND `chunks_vec__*`!
    let fts_after = lance
        .search_fts("UniqueAlphaCanaryToken", &V2SearchFilter::default(), 10)
        .await
        .unwrap();
    assert!(
        fts_after.is_empty(),
        "expected 0 FTS ghost hits after crash recovery, got {fts_after:?}"
    );
    let vec_after = lance
        .search_vec(
            space,
            &make_basis_vec(8, 0),
            &V2SearchFilter::default(),
            10,
            false,
        )
        .await
        .unwrap();
    assert!(
        vec_after.iter().all(|h| h.doc_id != "doc-alpha"),
        "expected 0 vector ghost hits for doc-alpha after crash recovery, got {vec_after:?}"
    );
    // Control document `doc-beta` remains completely intact!
    let beta_fts = lance
        .search_fts("BetaSurvivingControlToken", &V2SearchFilter::default(), 10)
        .await
        .unwrap();
    assert_eq!(beta_fts.len(), 1);
    assert_eq!(beta_fts[0].doc_id, "doc-beta");
}

#[test]
fn guardrail1_outbox_chunk_hash_staleness_rejects_superseded_rapid_edits() {
    let catalog = CatalogSqliteStore::open_in_memory(4).unwrap();
    let space = "qwen3_06b_mrl512";

    // Rapid edit v1
    let doc_v1 = make_catalog_doc(
        "doc-rapid",
        "wiki/rapid.md",
        "Rapid Note",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );
    let chunk_v1 = make_staged_chunk(
        &doc_v1,
        "doc-rapid#c0",
        0,
        "Version 1 initial body text.",
        "Rapid Note",
        "",
        space,
    );
    let v1_hash = chunk_v1.manifest.chunk_hash.clone();
    catalog
        .upsert_document_bundle(&CatalogDocumentBundle {
            doc: doc_v1,
            chunks: vec![chunk_v1],
            headings: vec![],
            links: vec![],
            embedding_space_id: Some(space.to_string()),
        })
        .unwrap();

    // Rapid edit v2 on the EXACT same chunk_id BEFORE reconciler runs!
    let doc_v2 = make_catalog_doc(
        "doc-rapid",
        "wiki/rapid.md",
        "Rapid Note",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );
    let chunk_v2 = make_staged_chunk(
        &doc_v2,
        "doc-rapid#c0",
        0,
        "Version 2 updated body text after rapid save.",
        "Rapid Note",
        "",
        space,
    );
    let v2_hash = chunk_v2.manifest.chunk_hash.clone();
    assert_ne!(v1_hash, v2_hash);

    catalog
        .upsert_document_bundle(&CatalogDocumentBundle {
            doc: doc_v2,
            chunks: vec![chunk_v2],
            headings: vec![],
            links: vec![],
            embedding_space_id: Some(space.to_string()),
        })
        .unwrap();

    let rows = catalog.fetch_pending_outbox(20).unwrap();
    assert_eq!(rows.len(), 4); // v1 (FTS+Vec) + v2 (FTS+Vec)

    let mut stale_count = 0usize;
    let mut fresh_count = 0usize;
    for row in &rows {
        let is_fresh = catalog.is_outbox_entry_fresh(&row.entry).unwrap();
        if row.entry.chunk_hash.as_deref() == Some(v1_hash.as_str()) {
            assert!(!is_fresh, "superseded v1 outbox entry MUST be marked stale");
            stale_count += 1;
        } else if row.entry.chunk_hash.as_deref() == Some(v2_hash.as_str()) {
            assert!(is_fresh, "latest v2 outbox entry MUST be marked fresh");
            let staged = row.parse_staged_chunk_doc().unwrap().unwrap();
            assert!(staged.body.contains("Version 2 updated"));
            fresh_count += 1;
        }
    }
    assert_eq!(stale_count, 2);
    assert_eq!(fresh_count, 2);

    // If the document is deleted mid-flight, v2 upserts ALSO become stale while delete tombstones remain fresh!
    assert!(catalog.delete_document_by_id("doc-rapid").unwrap());
    let rows_after_delete = catalog.fetch_pending_outbox(20).unwrap();
    for row in &rows_after_delete {
        let fresh = catalog.is_outbox_entry_fresh(&row.entry).unwrap();
        match row.entry.op {
            OutboxOp::Upsert => assert!(!fresh, "upsert for deleted doc must be stale"),
            OutboxOp::Delete => assert!(fresh, "delete tombstone must always remain fresh"),
            OutboxOp::UpdatePrivacy => assert!(fresh),
        }
    }
}

#[test]
fn r2d2_concurrent_reader_pool_succeeds_under_active_writer_transactions() {
    let tmp = TempDir::new().unwrap();
    let catalog_path = tmp.path().join(".kb/catalog.db");
    let catalog = Arc::new(CatalogSqliteStore::open(&catalog_path, 6).unwrap());
    assert_eq!(catalog.read_pool_size(), 6);
    assert_eq!(
        catalog.read_pool_state().0,
        1,
        "r2d2 pool should open only min_idle=1 read conn at boot to keep parked RSS low"
    );

    // Seed baseline documents.
    for i in 0..10 {
        let id = format!("seed-{i}");
        let doc = make_catalog_doc(
            &id,
            &format!("wiki/seed-{i}.md"),
            &format!("Seed {i}"),
            DocStatus::Active,
            PrivacyLevel::Standard,
            AuthorityTier::DecisionRecord,
            None,
            None,
            vec![],
        );
        let ch = make_staged_chunk(
            &doc,
            &format!("{id}#c0"),
            0,
            "Concurrent WAL reader seed content.",
            "Seed",
            "",
            "qwen3_06b_mrl512",
        );
        catalog
            .upsert_document_bundle(&CatalogDocumentBundle {
                doc,
                chunks: vec![ch],
                headings: vec![],
                links: vec![],
                embedding_space_id: Some("qwen3_06b_mrl512".into()),
            })
            .unwrap();
    }

    let writer_done = Arc::new(AtomicBool::new(false));
    let mut reader_handles = Vec::new();
    for reader_idx in 0..6 {
        let cat = Arc::clone(&catalog);
        let done = Arc::clone(&writer_done);
        reader_handles.push(thread::spawn(move || {
            let mut reads = 0usize;
            while !done.load(Ordering::Acquire) || reads < 40 {
                let target = format!("seed-{}", (reads + reader_idx) % 10);
                let doc = cat.get_document_by_id(&target).unwrap();
                assert!(doc.is_some());
                let chunks = cat.list_doc_chunks(&target).unwrap();
                assert_eq!(chunks.len(), 1);
                let _ = cat.get_conflicts_for_doc_ids(&[target], true).unwrap();
                reads += 1;
                if reads >= 200 && done.load(Ordering::Acquire) {
                    break;
                }
            }
            reads
        }));
    }

    // Active writer performing rapid upserts, updates, and deletes concurrently.
    for i in 0..40 {
        let id = format!("live-{i}");
        let doc = make_catalog_doc(
            &id,
            &format!("wiki/live-{i}.md"),
            &format!("Live {i}"),
            DocStatus::Active,
            PrivacyLevel::Standard,
            AuthorityTier::ArchitectureSpec,
            None,
            None,
            vec![],
        );
        let ch = make_staged_chunk(
            &doc,
            &format!("{id}#c0"),
            0,
            &format!("Writer tx iteration {i}"),
            "Live",
            "",
            "qwen3_06b_mrl512",
        );
        catalog
            .upsert_document_bundle(&CatalogDocumentBundle {
                doc,
                chunks: vec![ch],
                headings: vec![],
                links: vec![],
                embedding_space_id: Some("qwen3_06b_mrl512".into()),
            })
            .unwrap();
        if i % 3 == 0 {
            assert!(catalog.delete_document_by_id(&id).unwrap());
        }
    }
    writer_done.store(true, Ordering::Release);

    for handle in reader_handles {
        let reads = handle.join().expect("reader thread panicked");
        assert!(reads >= 40);
    }

    // Verify atomic in-memory counters match ground-truth SQLite counts identically!
    let cached = catalog.stats();
    let refreshed = catalog.refresh_counters().unwrap();
    assert_eq!(cached, refreshed);
}

#[test]
fn materialized_temporal_conflicts_o1_lookup_and_atomic_stats_accuracy() {
    let tmp = TempDir::new().unwrap();
    let catalog = CatalogSqliteStore::open(&tmp.path().join("catalog.db"), 4).unwrap();
    let now = Utc::now().timestamp();

    let adr_old = make_catalog_doc(
        "doc-adr-001",
        "wiki/adr-001.md",
        "ADR-001 Old Storage",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        Some("lancedb"),
        Some(">=0.30.0, <0.40.0"),
        vec![],
    );
    let adr_new = make_catalog_doc(
        "doc-adr-002",
        "wiki/adr-002.md",
        "ADR-002 New Storage",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        Some("lancedb"),
        Some("0.41.x"),
        vec!["[[adr-001]]"],
    );

    let mk_bundle = |doc: &CatalogDocument, chunk_id: &str| CatalogDocumentBundle {
        doc: doc.clone(),
        chunks: vec![make_staged_chunk(
            doc,
            chunk_id,
            0,
            "Storage ADR body.",
            &doc.title,
            "",
            "qwen3_06b_mrl512",
        )],
        headings: vec![CatalogHeading {
            section_id: format!("{}#overview", doc.doc_id),
            doc_id: doc.doc_id.clone(),
            parent_section_id: None,
            level: 1,
            title: "Overview".into(),
            breadcrumb: "Overview".into(),
            line_start: 1,
            line_end: 10,
            byte_start: 0,
            byte_end: 50,
            token_count: 20,
        }],
        links: vec![CatalogLink {
            link_id: format!("link-{}", doc.doc_id),
            source_doc_id: doc.doc_id.clone(),
            target_key: "doc-adr-001".into(),
            edge_kind: "supersedes".into(),
            weight: 1.0,
            evidence_span: None,
            valid_from_epoch: None,
            valid_until_epoch: None,
            source_privacy: doc.privacy,
            created_at: now,
        }],
        embedding_space_id: Some("qwen3_06b_mrl512".into()),
    };

    catalog
        .upsert_document_bundle(&mk_bundle(&adr_old, "doc-adr-001#c0"))
        .unwrap();
    catalog
        .upsert_document_bundle(&mk_bundle(&adr_new, "doc-adr-002#c0"))
        .unwrap();

    // O(1) indexed lookup by doc_id immediately finds `ActiveSupersedesActive`!
    let conflicts = catalog
        .get_conflicts_for_doc_ids(&["doc-adr-001".into()], true)
        .unwrap();
    assert_eq!(conflicts.len(), 1);
    assert_eq!(
        conflicts[0].conflict_kind,
        TemporalConflictKind::ActiveSupersedesActive
    );

    // Add two active overlapping policy docs for `rmcp` -> materializes `OverlappingVersionPolicy`.
    let pol_a = make_catalog_doc(
        "doc-pol-a",
        "wiki/pol-a.md",
        "RMCP Policy A",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::CanonicalStandard,
        Some("rmcp"),
        Some("3.x"),
        vec![],
    );
    let pol_b = make_catalog_doc(
        "doc-pol-b",
        "wiki/pol-b.md",
        "RMCP Policy B",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::CanonicalStandard,
        Some("rmcp"),
        Some(">=3.5.0, <4.0.0"),
        vec![],
    );
    catalog
        .upsert_document_bundle(&mk_bundle(&pol_a, "doc-pol-a#c0"))
        .unwrap();
    catalog
        .upsert_document_bundle(&mk_bundle(&pol_b, "doc-pol-b#c0"))
        .unwrap();

    let pol_conflicts = catalog
        .get_conflicts_for_doc_ids(&["doc-pol-a".into()], true)
        .unwrap();
    assert_eq!(pol_conflicts.len(), 1);
    assert_eq!(
        pol_conflicts[0].conflict_kind,
        TemporalConflictKind::OverlappingVersionPolicy
    );

    // Verify O(1) atomic stats match exact SQL counts across all 6 counters!
    let stats_now = catalog.stats();
    assert_eq!(stats_now.doc_count, 4);
    assert_eq!(stats_now.chunk_count, 4);
    assert_eq!(stats_now.heading_count, 4);
    assert_eq!(stats_now.link_count, 4);
    assert_eq!(stats_now.conflict_count, 2);
    assert_eq!(stats_now, catalog.refresh_counters().unwrap());

    // Privacy sweep upgrades `wiki/pol-b.md` to LocalOnly -> hides conflict from MCP (`exclude_local_only = true`)!
    let fence = LocalOnlyPrivacyFence::from_str_with_defaults("wiki/pol-b.md\n");
    let sweep = catalog
        .reconcile_privacy_with_fence(&fence, &["qwen3_06b_mrl512".into()])
        .unwrap();
    assert_eq!(sweep.upgraded_to_local_only, vec!["wiki/pol-b.md"]);
    assert!(
        catalog
            .get_conflicts_for_doc_ids(&["doc-pol-a".into()], true)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        catalog
            .get_conflicts_for_doc_ids(&["doc-pol-a".into()], false)
            .unwrap()
            .len(),
        1
    );

    // Mark `adr_old` as Superseded -> clears `ActiveSupersedesActive` conflict automatically!
    let mut adr_old_superseded = adr_old.clone();
    adr_old_superseded.status = DocStatus::Superseded;
    catalog
        .upsert_document_bundle(&mk_bundle(&adr_old_superseded, "doc-adr-001#c0"))
        .unwrap();
    assert!(
        catalog
            .get_conflicts_for_doc_ids(&["doc-adr-001".into()], false)
            .unwrap()
            .is_empty()
    );
    assert_eq!(catalog.stats().conflict_count, 1);
    assert_eq!(catalog.stats(), catalog.refresh_counters().unwrap());

    // Verify `mcp_trajectories` write + read round-trip.
    let ev_id = catalog
        .record_mcp_trajectory(&McpTrajectoryEvent {
            event_id: None,
            session_id: "sess-1".into(),
            ts_epoch: now,
            tool_name: "kb_search".into(),
            query_hash: Some("hash123".into()),
            query_norm_redacted: Some("storage adr".into()),
            crag_verdict: Some("high".into()),
            top_doc_ids: vec!["doc-adr-002".into()],
            opened_doc_id: None,
            opened_section_id: None,
            latency_ms: 18,
            tokens_returned: 640,
            degraded_reason: None,
        })
        .unwrap();
    assert!(ev_id > 0);
    let recent = catalog.list_recent_trajectories(5).unwrap();
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0].tool_name, "kb_search");
    assert_eq!(recent[0].top_doc_ids, vec!["doc-adr-002"]);
}

#[tokio::test]
async fn space_partitioned_vector_tables_isolate_spaces_and_support_fetch_vectors() {
    let tmp = TempDir::new().unwrap();
    let lance = LanceSearchIndex::open_default(&tmp.path().join("search.lance"))
        .await
        .unwrap();

    let space_a = "qwen3_06b_mrl512";
    let space_b = "voyage4_mrl512";

    let doc = make_catalog_doc(
        "doc-1",
        "wiki/shared.md",
        "Shared Doc",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );
    let chunk = make_staged_chunk(
        &doc,
        "doc-1#c0",
        0,
        "Space isolation test chunk.",
        "Shared Doc",
        "",
        space_a,
    )
    .staged_doc
    .unwrap();

    // Upsert 8-dim vector into space A and 16-dim vector into space B under the SAME chunk_id!
    let vec_a = make_basis_vec(8, 2);
    let vec_b = make_basis_vec(16, 7);
    lance
        .upsert_vec_chunks(
            space_a,
            &[IndexVectorRecord::from_chunk_doc(
                &chunk,
                space_a,
                vec_a.clone(),
            )],
        )
        .await
        .unwrap();
    lance
        .upsert_vec_chunks(
            space_b,
            &[IndexVectorRecord::from_chunk_doc(
                &chunk,
                space_b,
                vec_b.clone(),
            )],
        )
        .await
        .unwrap();

    let spaces = lance.list_vec_spaces().await.unwrap();
    assert_eq!(spaces, vec![space_a.to_string(), space_b.to_string()]);

    // Dimension mismatch into existing space MUST fail closed!
    let bad_dim = lance
        .upsert_vec_chunks(
            space_a,
            &[IndexVectorRecord::from_chunk_doc(
                &chunk,
                space_a,
                make_basis_vec(16, 0),
            )],
        )
        .await;
    assert!(bad_dim.is_err());

    // Search space A without vectors vs with vectors.
    let hits_no_vec = lance
        .search_vec(space_a, &vec_a, &V2SearchFilter::default(), 5, false)
        .await
        .unwrap();
    assert_eq!(hits_no_vec.len(), 1);
    assert_eq!(hits_no_vec[0].embedding_space_id, space_a);
    assert!(hits_no_vec[0].vector.is_none());
    assert!((hits_no_vec[0].score - 1.0).abs() < 1e-4);

    let hits_with_vec = lance
        .search_vec(space_b, &vec_b, &V2SearchFilter::default(), 5, true)
        .await
        .unwrap();
    assert_eq!(hits_with_vec.len(), 1);
    assert_eq!(hits_with_vec[0].embedding_space_id, space_b);
    assert_eq!(hits_with_vec[0].vector.as_deref(), Some(vec_b.as_slice()));

    // Stage-4 selective `fetch_vectors` returns exact vectors per space.
    let fetched = lance
        .fetch_vectors(space_b, &["doc-1#c0".to_string()])
        .await
        .unwrap();
    assert_eq!(fetched.get("doc-1#c0"), Some(&vec_b));

    // Deleting from space A leaves space B completely untouched!
    lance.delete_vec_by_doc_id(space_a, "doc-1").await.unwrap();
    assert!(
        lance
            .search_vec(space_a, &vec_a, &V2SearchFilter::default(), 5, false)
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        lance
            .search_vec(space_b, &vec_b, &V2SearchFilter::default(), 5, false)
            .await
            .unwrap()
            .len(),
        1
    );
}

#[tokio::test]
async fn exact_semver_post_filter_and_live_privacy_fence_post_filter() {
    let tmp = TempDir::new().unwrap();
    let lance = LanceSearchIndex::open_default(&tmp.path().join("search.lance"))
        .await
        .unwrap();
    let space = "qwen3_06b_mrl512";

    let docs = vec![
        (
            make_catalog_doc(
                "doc-3x",
                "wiki/rmcp-3x.md",
                "RMCP Stable 3.x",
                DocStatus::Active,
                PrivacyLevel::Standard,
                AuthorityTier::ArchitectureSpec,
                Some("rmcp"),
                Some(">=3.0.0, <4.0.0"),
                vec![],
            ),
            "SemverTestToken rmcp stable guide",
            make_basis_vec(8, 0),
        ),
        (
            make_catalog_doc(
                "doc-rc",
                "wiki/rmcp-rc.md",
                "RMCP Prerelease RC",
                DocStatus::Active,
                PrivacyLevel::Standard,
                AuthorityTier::ArchitectureSpec,
                Some("rmcp"),
                Some(">=3.8.0-rc.1, <3.9.0"),
                vec![],
            ),
            "SemverTestToken rmcp prerelease rc notes",
            make_basis_vec(8, 0),
        ),
        (
            make_catalog_doc(
                "doc-union",
                "wiki/next-union.md",
                "NextJS Union 14 or 16",
                DocStatus::Active,
                PrivacyLevel::Standard,
                AuthorityTier::ArchitectureSpec,
                Some("nextjs"),
                Some("14.x || 16.x"),
                vec![],
            ),
            "SemverTestToken nextjs union range guide",
            make_basis_vec(8, 1),
        ),
        (
            make_catalog_doc(
                "doc-live-secret",
                "wiki/newly-fenced.md",
                "Newly Fenced Doc",
                DocStatus::Active,
                PrivacyLevel::Standard,
                AuthorityTier::CanonicalStandard,
                Some("rmcp"),
                Some(">=3.0.0, <4.0.0"),
                vec![],
            ),
            "SemverTestToken confidential internal token",
            make_basis_vec(8, 0),
        ),
    ];

    let mut fts_docs = Vec::new();
    let mut vec_recs = Vec::new();
    for (doc, body, vec) in &docs {
        let staged = make_staged_chunk(
            doc,
            &format!("{}#c0", doc.doc_id),
            0,
            body,
            &doc.title,
            "SemverTestToken",
            space,
        )
        .staged_doc
        .unwrap();
        vec_recs.push(IndexVectorRecord::from_chunk_doc(
            &staged,
            space,
            vec.clone(),
        ));
        fts_docs.push(staged);
    }
    lance.upsert_fts_chunks(&fts_docs).await.unwrap();
    lance.upsert_vec_chunks(space, &vec_recs).await.unwrap();

    // 1. Compound union gap test: `14.x || 16.x` SQL bounds span `14..=16`, so `15.2.0` passes SQL
    //    pre-filter, and exact Rust `semver::VersionReq` post-filter MUST reject `15.2.0`!
    let f_gap = V2SearchFilter {
        library: Some("nextjs".into()),
        ..Default::default()
    }
    .with_version_query("15.2.0")
    .unwrap();
    assert!(
        lance
            .search_fts("SemverTestToken", &f_gap, 10)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        lance
            .search_vec(space, &make_basis_vec(8, 1), &f_gap, 10, false)
            .await
            .unwrap()
            .is_empty()
    );

    // `14.5.0` and `16.1.0` MUST match `doc-union`!
    for ver in ["14.5.0", "16.1.0"] {
        let f_ok = V2SearchFilter {
            library: Some("nextjs".into()),
            ..Default::default()
        }
        .with_version_query(ver)
        .unwrap();
        assert_eq!(
            lance
                .search_fts("SemverTestToken", &f_ok, 10)
                .await
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            lance
                .search_vec(space, &make_basis_vec(8, 1), &f_ok, 10, false)
                .await
                .unwrap()
                .len(),
            1
        );
    }

    // 2. Prerelease bound test: `3.8.0-rc.1` MUST match `>=3.8.0-rc.1, <3.9.0` (`doc-rc`)
    //    and MUST NOT match `>=3.0.0, <4.0.0` (`doc-3x` or `doc-live-secret`)!
    let f_rc = V2SearchFilter {
        library: Some("rmcp".into()),
        ..Default::default()
    }
    .with_version_query("3.8.0-rc.1")
    .unwrap();
    let fts_rc = lance
        .search_fts("SemverTestToken", &f_rc, 10)
        .await
        .unwrap();
    assert_eq!(fts_rc.len(), 1);
    assert_eq!(fts_rc[0].doc_id, "doc-rc");
    let vec_rc = lance
        .search_vec(space, &make_basis_vec(8, 0), &f_rc, 10, false)
        .await
        .unwrap();
    assert_eq!(vec_rc.len(), 1);
    assert_eq!(vec_rc[0].doc_id, "doc-rc");

    // 3. Live `.kb/local_only.ignore` privacy post-filter closes race window BEFORE LanceDB sweep!
    let live_fence = Arc::new(LocalOnlyPrivacyFence::from_str_with_defaults(
        "wiki/newly-fenced.md\n",
    ));
    let f_live = V2SearchFilter {
        library: Some("rmcp".into()),
        ..Default::default()
    }
    .with_version_query("3.8.2")
    .unwrap()
    .with_live_privacy_fence(live_fence);
    let fts_live = lance
        .search_fts("SemverTestToken", &f_live, 10)
        .await
        .unwrap();
    assert!(fts_live.iter().all(|h| h.doc_id != "doc-live-secret"));
    assert!(fts_live.iter().any(|h| h.doc_id == "doc-3x"));
    let vec_live = lance
        .search_vec(space, &make_basis_vec(8, 0), &f_live, 10, false)
        .await
        .unwrap();
    assert!(vec_live.iter().all(|h| h.doc_id != "doc-live-secret"));
    assert!(vec_live.iter().any(|h| h.doc_id == "doc-3x"));

    // 4. Persisted `update_privacy_for_doc` mutates LanceDB rows directly + `checkout_latest()`.
    lance
        .update_privacy_for_doc("doc-live-secret", PrivacyLevel::LocalOnly, &[space.into()])
        .await
        .unwrap();
    let f_sql_only = V2SearchFilter {
        library: Some("rmcp".into()),
        exclude_local_only: true,
        ..Default::default()
    }
    .with_version_query("3.8.2")
    .unwrap();
    assert!(
        lance
            .search_fts("SemverTestToken", &f_sql_only, 10)
            .await
            .unwrap()
            .iter()
            .all(|h| h.doc_id != "doc-live-secret")
    );
    assert!(
        lance
            .search_vec(space, &make_basis_vec(8, 0), &f_sql_only, 10, false)
            .await
            .unwrap()
            .iter()
            .all(|h| h.doc_id != "doc-live-secret")
    );
}

#[tokio::test]
async fn ann_claim_synonymy_discovery_and_sparse_push_ppr_graph_integration() {
    let tmp = TempDir::new().unwrap();
    let lance = LanceSearchIndex::open_default(&tmp.path().join("search.lance"))
        .await
        .unwrap();
    let space = "qwen3_06b_mrl512";

    let mk_claim = |id: &str,
                    subj: &str,
                    pred: &str,
                    obj: &str,
                    privacy: PrivacyLevel,
                    status: DocStatus,
                    vec: Vec<f32>| IndexClaimRecord {
        claim_id: id.to_string(),
        doc_id: format!("doc-{id}"),
        rel_path: format!("wiki/{id}.md"),
        subject: subj.to_string(),
        predicate: pred.to_string(),
        object: obj.to_string(),
        evidence_span: None,
        privacy,
        status,
        valid_from_epoch: None,
        valid_until_epoch: None,
        vector: vec,
    };

    let claims = vec![
        // True semantic synonyms (cosine ~0.995 >= 0.88) -> MUST emit Synonymy edge!
        mk_claim(
            "c1",
            "VectorIndex",
            "uses",
            "IVF_RQ",
            PrivacyLevel::Standard,
            DocStatus::Active,
            vec![1.0, 0.0, 0.0, 0.0],
        ),
        mk_claim(
            "c2",
            "EmbeddingStore",
            "uses",
            "RaBitQ",
            PrivacyLevel::Standard,
            DocStatus::Active,
            vec![0.995, 0.1, 0.0, 0.0],
        ),
        // Contradicted pair with identical vectors -> MUST NOT emit Synonymy!
        mk_claim(
            "c3",
            "AuthModel",
            "contradicts",
            "OAuthModel",
            PrivacyLevel::Standard,
            DocStatus::Active,
            vec![0.0, 1.0, 0.0, 0.0],
        ),
        mk_claim(
            "c4",
            "OAuthModel",
            "uses",
            "JWT",
            PrivacyLevel::Standard,
            DocStatus::Active,
            vec![0.0, 1.0, 0.0, 0.0],
        ),
        // Conflicting version numbers with identical vectors -> MUST NOT emit Synonymy!
        mk_claim(
            "c5",
            "CacheV1",
            "uses",
            "Memory",
            PrivacyLevel::Standard,
            DocStatus::Active,
            vec![0.0, 0.0, 1.0, 0.0],
        ),
        mk_claim(
            "c6",
            "CacheV2",
            "uses",
            "NVMe",
            PrivacyLevel::Standard,
            DocStatus::Active,
            vec![0.0, 0.0, 1.0, 0.0],
        ),
        // LocalOnly claim -> MUST NOT emit global Synonymy!
        mk_claim(
            "c7",
            "SecretVault",
            "uses",
            "HSM",
            PrivacyLevel::LocalOnly,
            DocStatus::Active,
            vec![0.0, 0.0, 0.0, 1.0],
        ),
        mk_claim(
            "c8",
            "PrivateVault",
            "uses",
            "HSM",
            PrivacyLevel::LocalOnly,
            DocStatus::Active,
            vec![0.0, 0.0, 0.0, 1.0],
        ),
        // Proposed claim -> MUST NOT emit global Synonymy!
        mk_claim(
            "c9",
            "DraftAlias",
            "uses",
            "Spec",
            PrivacyLevel::Standard,
            DocStatus::Proposed,
            vec![1.0, 0.0, 0.0, 0.0],
        ),
    ];

    lance.upsert_claims(space, &claims).await.unwrap();
    let syn_edges =
        discover_ann_synonymy_edges(&lance, space, &claims, AnnSynonymyConfig::default())
            .await
            .unwrap();

    assert_eq!(
        syn_edges.len(),
        1,
        "expected exactly 1 ANN synonymy edge: {syn_edges:?}"
    );
    let edge = &syn_edges[0];
    assert_eq!(edge.kind, EdgeKind::Synonymy);
    assert!(
        (edge.src_key == "ent:embeddingstore" && edge.dst_key == "ent:vectorindex")
            || (edge.src_key == "ent:vectorindex" && edge.dst_key == "ent:embeddingstore")
    );

    // Feed discovered ANN synonymy edge + typed R&D edges into LiveGraph and run sparse push-PPR!
    let mut all_edges = syn_edges;
    all_edges.push(GraphEdgeInput {
        src_key: "doc:pm-01".into(),
        src_kind: NodeKind::Document,
        src_label: "PM-01".into(),
        src_path: Some("wiki/pm-01.md".into()),
        dst_key: "ent:vectorindex".into(),
        dst_kind: NodeKind::Entity,
        dst_label: "vectorindex".into(),
        dst_path: None,
        kind: EdgeKind::PostmortemOf,
        weight: 1.0,
        valid_from_epoch: None,
        valid_until_epoch: None,
        source_doc_path: Some("wiki/pm-01.md".into()),
    });
    let graph = LiveGraph::new(128);
    graph.rebuild_from_edges(all_edges);
    let snap = graph.snapshot();
    let seed = snap.get_node_id("doc:pm-01").unwrap();
    let ppr = snap.sparse_push_ppr(&[(seed, 1.0)], None, 0.15, 1e-4, 10);
    assert!(ppr.iter().any(|(m, _)| m.key == "ent:embeddingstore"));
}

#[tokio::test]
async fn safe_compaction_clamps_retention_floor_and_builds_ivf_rq_index() {
    let tmp = TempDir::new().unwrap();
    let cfg = StorageConfig::default();
    assert_eq!(cfg.ivf_rq_bits_for_count(1_000), 4);
    assert_eq!(cfg.ivf_rq_bits_for_count(500_000), 1);

    let lance = LanceSearchIndex::open(&tmp.path().join("search.lance"), cfg)
        .await
        .unwrap();
    let space = "qwen3_06b_mrl512";

    // Insert >= IVF_RQ_MIN_ROWS (256) vectors across 2 batches to exercise compaction + IVF_RQ training.
    let total = IVF_RQ_MIN_ROWS + 16;
    let mut fts_batch = Vec::with_capacity(total);
    let mut vec_batch = Vec::with_capacity(total);
    let dim = 16usize;

    for i in 0..total {
        let doc = make_catalog_doc(
            &format!("doc-{i}"),
            &format!("wiki/d-{i}.md"),
            &format!("Doc {i}"),
            DocStatus::Active,
            PrivacyLevel::Standard,
            AuthorityTier::ArchitectureSpec,
            None,
            None,
            vec![],
        );
        let staged = make_staged_chunk(
            &doc,
            &format!("doc-{i}#c0"),
            0,
            &format!("Chunk body number {i} for compaction test."),
            &format!("Doc {i}"),
            "",
            space,
        )
        .staged_doc
        .unwrap();

        // Spread deterministic normalized vectors across 16D space so k-means converges cleanly.
        let mut v = vec![0.0f32; dim];
        let angle = (i as f32) * 0.137;
        v[i % dim] = 0.8 + 0.1 * angle.sin();
        v[(i + 3) % dim] = 0.4 + 0.1 * angle.cos();
        v[(i + 7) % dim] = 0.2;
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        for x in &mut v {
            *x /= norm;
        }
        vec_batch.push(IndexVectorRecord::from_chunk_doc(&staged, space, v));
        fts_batch.push(staged);
    }

    let mid = total / 2;
    lance.upsert_fts_chunks(&fts_batch[..mid]).await.unwrap();
    lance.upsert_fts_chunks(&fts_batch[mid..]).await.unwrap();
    lance
        .upsert_vec_chunks(space, &vec_batch[..mid])
        .await
        .unwrap();
    lance
        .upsert_vec_chunks(space, &vec_batch[mid..])
        .await
        .unwrap();

    // Passing `0` seconds MUST clamp strictly to `>= 600s` (NEVER `0s`)!
    let stats_clamped = lance.optimize_safe(0).await.unwrap();
    assert_eq!(
        stats_clamped.effective_retention_secs,
        MIN_LANCE_COMPACTION_RETENTION_SECS
    );
    assert!(stats_clamped.effective_retention_secs >= 600);
    assert!(stats_clamped.tables_optimized >= 2);

    // Passing `1200` seconds preserves values above the 600s floor.
    let stats_custom = lance.optimize_safe(1200).await.unwrap();
    assert_eq!(stats_custom.effective_retention_secs, 1200);

    // Explicit IVF_RQ index build/refresh succeeds and accurate search finds exact vector #0!
    assert!(lance.ensure_ivf_rq_index(space).await.unwrap());
    let hits = lance
        .search_vec(
            space,
            &vec_batch[0].vector,
            &V2SearchFilter::default(),
            5,
            false,
        )
        .await
        .unwrap();
    assert!(!hits.is_empty());
    assert_eq!(hits[0].chunk_id, "doc-0#c0");
    assert!(hits[0].score > 0.95);
}

#[tokio::test]
async fn bm25f_combined_fields_boosts_title_above_ident_above_body_and_handles_edge_queries() {
    let tmp = TempDir::new().unwrap();
    let lance = LanceSearchIndex::open_default(&tmp.path().join("search.lance"))
        .await
        .unwrap();
    let space = "qwen3_06b_mrl512";

    let filler = "distributed consensus replication storage engine";
    let d_title = make_catalog_doc(
        "doc-title",
        "wiki/title-match.md",
        "Title Match",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );
    let d_ident = make_catalog_doc(
        "doc-ident",
        "wiki/ident-match.md",
        "Ident Match",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );
    let d_body = make_catalog_doc(
        "doc-body",
        "wiki/body-match.md",
        "Body Match",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );

    let c_title = make_staged_chunk(
        &d_title,
        "doc-title#c0",
        0,
        filler,
        "QuorumFence architecture overview",
        filler,
        space,
    )
    .staged_doc
    .unwrap();
    let c_ident = make_staged_chunk(
        &d_ident,
        "doc-ident#c0",
        0,
        filler,
        "Standard architecture overview",
        "QuorumFence quorum fence",
        space,
    )
    .staged_doc
    .unwrap();
    let c_body = make_staged_chunk(
        &d_body,
        "doc-body#c0",
        0,
        "QuorumFence details inside plain body prose",
        "Standard architecture overview",
        filler,
        space,
    )
    .staged_doc
    .unwrap();

    lance
        .upsert_fts_chunks(&[c_body, c_ident, c_title])
        .await
        .unwrap();

    let hits = lance
        .search_fts("QuorumFence", &V2SearchFilter::default(), 10)
        .await
        .unwrap();
    assert_eq!(hits.len(), 3, "expected all 3 BM25F chunks to match");
    assert_eq!(hits[0].doc_id, "doc-title");
    assert_eq!(hits[1].doc_id, "doc-ident");
    assert_eq!(hits[2].doc_id, "doc-body");
    assert!(
        hits[0].score > hits[1].score && hits[1].score > hits[2].score,
        "expected strict BM25F boost ordering title(3.0) > ident(1.5) > body(1.0), got {:?}",
        hits.iter()
            .map(|h| (&h.doc_id, h.score))
            .collect::<Vec<_>>()
    );

    // Edge-case queries MUST succeed cleanly without panicking or erroring.
    for edge_q in [
        "",
        "   ",
        "O'Reilly rmcp::ErrorData --no-verify",
        "NonExistentSentinelToken999",
    ] {
        let res = lance
            .search_fts(edge_q, &V2SearchFilter::default(), 10)
            .await;
        assert!(res.is_ok(), "FTS query `{edge_q}` failed: {res:?}");
    }
}

#[tokio::test]
async fn dual_handle_checkout_latest_propagates_upserts_deletes_and_privacy_updates() {
    let tmp = TempDir::new().unwrap();
    let lance_dir = tmp.path().join("search.lance");
    let space = "qwen3_06b_mrl512";

    let writer = LanceSearchIndex::open_default(&lance_dir).await.unwrap();
    let reader = LanceSearchIndex::open_default(&lance_dir).await.unwrap();

    let doc_a = make_catalog_doc(
        "doc-a",
        "wiki/a.md",
        "Doc A",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );
    let doc_b = make_catalog_doc(
        "doc-b",
        "wiki/b.md",
        "Doc B",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );

    let c_a_v1 = make_staged_chunk(
        &doc_a,
        "doc-a#c0",
        0,
        "CheckoutVisibilityToken initial body v1",
        "Doc A",
        "CheckoutVisibilityToken",
        space,
    )
    .staged_doc
    .unwrap();
    let c_b = make_staged_chunk(
        &doc_b,
        "doc-b#c0",
        0,
        "CheckoutVisibilityToken removable body",
        "Doc B",
        "CheckoutVisibilityToken",
        space,
    )
    .staged_doc
    .unwrap();

    writer
        .upsert_fts_chunks(&[c_a_v1.clone(), c_b.clone()])
        .await
        .unwrap();
    writer
        .upsert_vec_chunks(
            space,
            &[
                IndexVectorRecord::from_chunk_doc(&c_a_v1, space, make_basis_vec(8, 0)),
                IndexVectorRecord::from_chunk_doc(&c_b, space, make_basis_vec(8, 1)),
            ],
        )
        .await
        .unwrap();

    // Warm reader handle's table cache on v1 snapshot.
    let initial_hits = reader
        .search_fts("CheckoutVisibilityToken", &V2SearchFilter::default(), 10)
        .await
        .unwrap();
    assert_eq!(initial_hits.len(), 2);
    let initial_vecs = reader
        .search_vec(
            space,
            &make_basis_vec(8, 1),
            &V2SearchFilter::default(),
            10,
            false,
        )
        .await
        .unwrap();
    assert!(initial_vecs.iter().any(|h| h.doc_id == "doc-b"));

    // Mutate through writer handle: update doc-a body, delete doc-b, and flip doc-a privacy.
    let c_a_v2 = make_staged_chunk(
        &doc_a,
        "doc-a#c0",
        0,
        "CheckoutVisibilityToken updated body v2",
        "Doc A",
        "CheckoutVisibilityToken",
        space,
    )
    .staged_doc
    .unwrap();
    writer.upsert_fts_chunks(&[c_a_v2]).await.unwrap();
    writer.delete_fts_by_doc_id("doc-b").await.unwrap();
    writer.delete_vec_by_doc_id(space, "doc-b").await.unwrap();
    writer
        .update_privacy_for_doc("doc-a", PrivacyLevel::LocalOnly, &[space.into()])
        .await
        .unwrap();

    // Reader calls `checkout_latest()` -> must immediately observe all committed mutations!
    reader.checkout_latest().await.unwrap();

    let bodies = reader
        .fetch_fts_bodies(&["doc-a#c0".into(), "doc-b#c0".into()])
        .await
        .unwrap();
    assert_eq!(
        bodies.get("doc-a#c0").map(String::as_str),
        Some("CheckoutVisibilityToken updated body v2")
    );
    assert!(!bodies.contains_key("doc-b#c0"));

    let mcp_filter = V2SearchFilter {
        exclude_local_only: true,
        ..Default::default()
    };
    assert!(
        reader
            .search_fts("CheckoutVisibilityToken", &mcp_filter, 10)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        reader
            .search_vec(space, &make_basis_vec(8, 0), &mcp_filter, 10, false)
            .await
            .unwrap()
            .is_empty()
    );
    // Unfiltered local reader still sees doc-a (LocalOnly) and 0 ghosts for deleted doc-b.
    let local_hits = reader
        .search_fts("CheckoutVisibilityToken", &V2SearchFilter::default(), 10)
        .await
        .unwrap();
    assert_eq!(local_hits.len(), 1);
    assert_eq!(local_hits[0].doc_id, "doc-a");
    assert_eq!(local_hits[0].privacy, PrivacyLevel::LocalOnly);
}

#[test]
fn guardrail1_rapid_v1_v2_v1_dedup_and_midflight_move_staging_vs_byte_range_fallback() {
    let tmp = TempDir::new().unwrap();
    let vault_root = tmp.path();
    std::fs::create_dir_all(vault_root.join("wiki")).unwrap();
    let catalog = CatalogSqliteStore::open(&vault_root.join(".kb/catalog.db"), 4).unwrap();
    let space = "qwen3_06b_mrl512";

    // Part A: Rapid v1 -> v2 -> v1 edit cycle before reconciler runs.
    let doc_base = make_catalog_doc(
        "doc-flip",
        "wiki/flip.md",
        "Flip Note",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );
    let c_v1 = make_staged_chunk(
        &doc_base,
        "doc-flip#c0",
        0,
        "Original v1 text",
        "Flip Note",
        "",
        space,
    );
    let c_v2 = make_staged_chunk(
        &doc_base,
        "doc-flip#c0",
        0,
        "Intermediate v2 text",
        "Flip Note",
        "",
        space,
    );
    let c_v1_again = make_staged_chunk(
        &doc_base,
        "doc-flip#c0",
        0,
        "Original v1 text",
        "Flip Note",
        "",
        space,
    );
    for chunk in [c_v1, c_v2, c_v1_again] {
        catalog
            .upsert_document_bundle(&CatalogDocumentBundle {
                doc: doc_base.clone(),
                chunks: vec![chunk],
                headings: vec![],
                links: vec![],
                embedding_space_id: Some(space.to_string()),
            })
            .unwrap();
    }

    let pending = catalog.fetch_pending_outbox(20).unwrap();
    assert_eq!(pending.len(), 6); // 3 saves * (FTS + Vec)
    // Only the final 2 rows (outbox_ids 5 & 6) may be fresh; earlier v1 rows (1 & 2) are superseded!
    let fresh_ids: Vec<i64> = pending
        .iter()
        .filter(|r| catalog.is_outbox_entry_fresh(&r.entry).unwrap())
        .map(|r| r.entry.outbox_id)
        .collect();
    assert_eq!(
        fresh_ids,
        vec![pending[4].entry.outbox_id, pending[5].entry.outbox_id]
    );

    // Part B: Transient staged payload succeeds even when the source file does not exist / moved mid-flight!
    let resolved_staged = catalog
        .resolve_outbox_chunk_doc(&pending[4], vault_root)
        .unwrap()
        .expect("staged outbox payload must resolve even if file moved mid-flight");
    assert_eq!(resolved_staged.body, "Original v1 text");
    // Stale earlier v1 row returns Ok(None) via resolve_outbox_chunk_doc.
    assert!(
        catalog
            .resolve_outbox_chunk_doc(&pending[0], vault_root)
            .unwrap()
            .is_none()
    );
    catalog
        .ack_outbox_ids(
            &pending
                .iter()
                .map(|r| r.entry.outbox_id)
                .collect::<Vec<_>>(),
        )
        .unwrap();

    // Part C: Unstaged (`staged_doc: None`) canonical byte-range fallback from disk + safe mid-flight move/edit!
    let disk_content =
        "# Byte Range Doc\n\nSection body referencing ECONNRESET and McpSessionId.\n";
    let file_path = vault_root.join("wiki/byte-range.md");
    std::fs::write(&file_path, disk_content).unwrap();
    let slice_start = disk_content.find("Section body").unwrap();
    let slice_end = disk_content.len();

    let mut disk_doc = make_catalog_doc(
        "doc-disk",
        "wiki/byte-range.md",
        "Byte Range Doc",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::ArchitectureSpec,
        None,
        None,
        vec![],
    );
    disk_doc.content_hash = blake3_hex(disk_content.as_bytes());
    let unstaged_chunk = StagedCatalogChunk {
        manifest: CatalogChunkManifest {
            chunk_id: "doc-disk#c0".into(),
            doc_id: disk_doc.doc_id.clone(),
            parent_heading_id: Some("doc-disk#h1".into()),
            chunk_idx: 0,
            section_breadcrumb: "Byte Range Doc > Overview".into(),
            line_start: 3,
            line_end: 3,
            byte_start: slice_start,
            byte_end: slice_end,
            token_count: 12,
            is_atomic_block: false,
            is_pinned_callout: false,
            chunk_hash: blake3_hex(&disk_content.as_bytes()[slice_start..slice_end]),
            embedding_space_id: Some(space.to_string()),
            updated_at: Utc::now().timestamp(),
        },
        staged_doc: None,
    };
    catalog
        .upsert_document_bundle(&CatalogDocumentBundle {
            doc: disk_doc,
            chunks: vec![unstaged_chunk],
            headings: vec![],
            links: vec![],
            embedding_space_id: Some(space.to_string()),
        })
        .unwrap();

    let disk_rows = catalog.fetch_pending_outbox(10).unwrap();
    assert_eq!(disk_rows.len(), 2);
    assert!(disk_rows[0].staged_payload_json.is_none());

    // Intact file on disk -> resolves cleanly via canonical byte range!
    let resolved_disk = catalog
        .resolve_outbox_chunk_doc(&disk_rows[0], vault_root)
        .unwrap()
        .expect("unstaged outbox row should resolve from canonical disk byte range");
    assert!(resolved_disk.body.contains("ECONNRESET"));
    assert!(
        resolved_disk
            .ident_tokens
            .to_ascii_lowercase()
            .contains("mcp")
    );

    // Mid-flight content mutation -> hash mismatch returns Ok(None) safely (zero corrupt slice).
    std::fs::write(&file_path, "Completely rewritten shorter file").unwrap();
    assert!(
        catalog
            .resolve_outbox_chunk_doc(&disk_rows[0], vault_root)
            .unwrap()
            .is_none()
    );

    // Mid-flight file move/delete -> returns Ok(None) cleanly (zero I/O error).
    std::fs::remove_file(&file_path).unwrap();
    assert!(
        catalog
            .resolve_outbox_chunk_doc(&disk_rows[0], vault_root)
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn search_index_trait_object_list_vec_spaces_fetch_fts_bodies_and_empty_optimize_safe() {
    let tmp = TempDir::new().unwrap();
    let lance = LanceSearchIndex::open_default(&tmp.path().join("search.lance"))
        .await
        .unwrap();
    let idx: &dyn SearchIndex = &lance;

    // Empty store `optimize_safe(0)` must still succeed and enforce `>= 600s`.
    let empty_stats = idx.optimize_safe(0).await.unwrap();
    assert_eq!(
        empty_stats.effective_retention_secs,
        MIN_LANCE_COMPACTION_RETENTION_SECS
    );
    assert_eq!(empty_stats.tables_optimized, 0);
    assert!(idx.list_vec_spaces().await.unwrap().is_empty());
    assert!(
        idx.fetch_fts_bodies(&["missing#c0".into()])
            .await
            .unwrap()
            .is_empty()
    );

    let doc = make_catalog_doc(
        "doc-trait",
        "wiki/trait.md",
        "Trait Object Doc",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );
    let c0 = make_staged_chunk(
        &doc,
        "doc-trait#c0",
        0,
        "Exact FTS body returned via SearchIndex::fetch_fts_bodies",
        "Trait Object Doc",
        "",
        "qwen3_06b_mrl512",
    )
    .staged_doc
    .unwrap();

    idx.upsert_fts_chunks(std::slice::from_ref(&c0))
        .await
        .unwrap();
    idx.upsert_vec_chunks(
        "voyage4_mrl512",
        &[IndexVectorRecord::from_chunk_doc(
            &c0,
            "voyage4_mrl512",
            make_basis_vec(8, 3),
        )],
    )
    .await
    .unwrap();
    idx.upsert_vec_chunks(
        "qwen3_06b_mrl512",
        &[IndexVectorRecord::from_chunk_doc(
            &c0,
            "qwen3_06b_mrl512",
            make_basis_vec(8, 1),
        )],
    )
    .await
    .unwrap();

    assert_eq!(
        idx.list_vec_spaces().await.unwrap(),
        vec!["qwen3_06b_mrl512".to_string(), "voyage4_mrl512".to_string()]
    );
    let bodies = idx
        .fetch_fts_bodies(&["doc-trait#c0".into(), "nonexistent#c9".into()])
        .await
        .unwrap();
    assert_eq!(bodies.len(), 1);
    assert_eq!(
        bodies.get("doc-trait#c0").map(String::as_str),
        Some("Exact FTS body returned via SearchIndex::fetch_fts_bodies")
    );
}

#[test]
fn catalog_sqlite_batch_readers_incoming_links_and_user_version_2() {
    let tmp = TempDir::new().unwrap();
    let catalog = CatalogSqliteStore::open(&tmp.path().join(".kb/catalog.db"), 4).unwrap();
    assert_eq!(catalog.schema_version().unwrap(), 2);

    let now = Utc::now().timestamp();
    let mut doc_long = make_catalog_doc(
        "doc-long",
        "wiki/long-spec.md",
        "Long Spec",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::ArchitectureSpec,
        None,
        None,
        vec![],
    );
    doc_long.token_count = 1500;

    let mut doc_secret_long = make_catalog_doc(
        "doc-secret",
        "secrets/private-spec.md",
        "Private Spec",
        DocStatus::Active,
        PrivacyLevel::LocalOnly,
        AuthorityTier::ArchitectureSpec,
        None,
        None,
        vec![],
    );
    doc_secret_long.token_count = 2000;

    let mut doc_proposed = make_catalog_doc(
        "doc-prop",
        "proposed/draft-spec.md",
        "Draft Spec",
        DocStatus::Proposed,
        PrivacyLevel::Standard,
        AuthorityTier::Scratch,
        None,
        None,
        vec![],
    );
    doc_proposed.token_count = 1800;

    for (doc, target) in [
        (&doc_long, "doc-target"),
        (&doc_secret_long, "doc-long"),
        (&doc_proposed, "doc-long"),
    ] {
        let ch = make_staged_chunk(
            doc,
            &format!("{}#c0", doc.doc_id),
            0,
            "Batch reader test body.",
            &doc.title,
            "",
            "qwen3_06b_mrl512",
        );
        catalog
            .upsert_document_bundle(&CatalogDocumentBundle {
                doc: doc.clone(),
                chunks: vec![ch],
                headings: vec![CatalogHeading {
                    section_id: format!("{}#h1", doc.doc_id),
                    doc_id: doc.doc_id.clone(),
                    parent_section_id: None,
                    level: 1,
                    title: "Architecture".into(),
                    breadcrumb: "Architecture".into(),
                    line_start: 1,
                    line_end: 20,
                    byte_start: 0,
                    byte_end: 100,
                    token_count: 200,
                }],
                links: vec![CatalogLink {
                    link_id: format!("lnk-{}", doc.doc_id),
                    source_doc_id: doc.doc_id.clone(),
                    target_key: target.into(),
                    edge_kind: "markdown_link".into(),
                    weight: 1.0,
                    evidence_span: None,
                    valid_from_epoch: None,
                    valid_until_epoch: None,
                    source_privacy: doc.privacy,
                    created_at: now,
                }],
                embedding_space_id: Some("qwen3_06b_mrl512".into()),
            })
            .unwrap();
    }

    // Batch document & chunk manifest lookups
    let docs_map = catalog
        .get_documents_by_ids(&["doc-long".into(), "doc-secret".into(), "missing".into()])
        .unwrap();
    assert_eq!(docs_map.len(), 2);
    assert_eq!(docs_map["doc-long"].rel_path, "wiki/long-spec.md");

    let manifests = catalog
        .get_chunk_manifests(&["doc-long#c0".into(), "doc-prop#c0".into()])
        .unwrap();
    assert_eq!(manifests.len(), 2);
    assert_eq!(manifests["doc-long#c0"].doc_id, "doc-long");

    // Long docs ToC enforces `exclude_local_only` and `include_proposed`.
    let toc_mcp = catalog.list_long_docs_toc(1000, true, false, 10).unwrap();
    assert_eq!(toc_mcp.len(), 1);
    assert_eq!(toc_mcp[0].0.doc_id, "doc-long");
    assert_eq!(toc_mcp[0].1.len(), 1);

    let toc_all = catalog.list_long_docs_toc(1000, false, true, 10).unwrap();
    assert_eq!(toc_all.len(), 3);

    // Incoming link lookup finds both docs linking to `doc-long`.
    let incoming = catalog.list_incoming_links(&["doc-long".into()]).unwrap();
    assert_eq!(incoming.len(), 2);
}

#[tokio::test]
async fn empty_after_full_delete_and_bulk_fts_auto_index_refresh() {
    let tmp = TempDir::new().unwrap();
    let lance = LanceSearchIndex::open_default(&tmp.path().join("search.lance"))
        .await
        .unwrap();
    let space = "qwen3_06b_mrl512";

    // 1. Insert 1 doc into FTS, Vec, and Claims, then delete ALL rows -> tables exist with 0 rows.
    let doc = make_catalog_doc(
        "doc-ephemeral",
        "wiki/ephemeral.md",
        "Ephemeral Doc",
        DocStatus::Active,
        PrivacyLevel::Standard,
        AuthorityTier::DecisionRecord,
        None,
        None,
        vec![],
    );
    let chunk = make_staged_chunk(
        &doc,
        "doc-ephemeral#c0",
        0,
        "EphemeralOnlyToken body text.",
        "Ephemeral Doc",
        "EphemeralOnlyToken",
        space,
    )
    .staged_doc
    .unwrap();
    let claim = IndexClaimRecord {
        claim_id: "cl-eph".into(),
        doc_id: doc.doc_id.clone(),
        rel_path: doc.rel_path.clone(),
        subject: "Ephemeral".into(),
        predicate: "uses".into(),
        object: "Lance".into(),
        evidence_span: None,
        privacy: PrivacyLevel::Standard,
        status: DocStatus::Active,
        valid_from_epoch: None,
        valid_until_epoch: None,
        vector: make_basis_vec(8, 0),
    };

    lance
        .upsert_fts_chunks(std::slice::from_ref(&chunk))
        .await
        .unwrap();
    lance
        .upsert_vec_chunks(
            space,
            &[IndexVectorRecord::from_chunk_doc(
                &chunk,
                space,
                make_basis_vec(8, 0),
            )],
        )
        .await
        .unwrap();
    lance.upsert_claims(space, &[claim]).await.unwrap();

    lance.delete_fts_by_doc_id(&doc.doc_id).await.unwrap();
    lance
        .delete_vec_by_doc_id(space, &doc.doc_id)
        .await
        .unwrap();
    lance
        .delete_claims_by_doc_id(space, &doc.doc_id)
        .await
        .unwrap();

    // Queries against 0-live-row existing tables must return empty without per-query count_rows().
    assert!(
        lance
            .search_fts("EphemeralOnlyToken", &V2SearchFilter::default(), 10)
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        lance
            .search_vec(
                space,
                &make_basis_vec(8, 0),
                &V2SearchFilter::default(),
                10,
                false
            )
            .await
            .unwrap()
            .is_empty()
    );
    assert!(
        lance
            .search_claim_neighbors(space, &make_basis_vec(8, 0), 5, 0.5)
            .await
            .unwrap()
            .is_empty()
    );

    // 2. Bulk multi-batch FTS upserts crossing FTS_AUTO_INDEX_THRESHOLD (4096) + explicit refresh_fts_index().
    let total = kb_store::FTS_AUTO_INDEX_THRESHOLD + 256;
    let mut batch = Vec::with_capacity(1024);
    for i in 0..total {
        let d = make_catalog_doc(
            &format!("bulk-{i}"),
            &format!("wiki/bulk-{i}.md"),
            &format!("Bulk Doc {i}"),
            DocStatus::Active,
            PrivacyLevel::Standard,
            AuthorityTier::ArchitectureSpec,
            None,
            None,
            vec![],
        );
        let body = if i == total - 1 {
            "NeedleTailBulkToken verified after incremental auto-index."
        } else {
            "Standard bulk architecture note for BM25F inverted index coverage."
        };
        let staged = make_staged_chunk(
            &d,
            &format!("bulk-{i}#c0"),
            0,
            body,
            &d.title,
            if i == total - 1 {
                "NeedleTailBulkToken"
            } else {
                ""
            },
            space,
        )
        .staged_doc
        .unwrap();
        batch.push(staged);
        if batch.len() >= 1024 || i + 1 == total {
            lance.upsert_fts_chunks(&batch).await.unwrap();
            batch.clear();
        }
    }

    assert!(lance.refresh_fts_index().await.unwrap());
    let hits = lance
        .search_fts("NeedleTailBulkToken", &V2SearchFilter::default(), 5)
        .await
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].doc_id, format!("bulk-{}", total - 1));
}
