//! Phase 2 Catalog, Link Traversal, Hot-Core CAG, and Behavioral Trajectory Analytics tests.

use chrono::Utc;
use kb_core::{
    AuthorityTier, DocStatus, LocalOnlyPrivacyFence, PrivacyLevel, TrustTier, blake3_hex,
};
use kb_store::{
    CatalogDocument, CatalogDocumentBundle, CatalogHeading, CatalogLink, CatalogSqliteStore,
    EdgeKind, LOW_CONVERSION_MIN_IMPRESSIONS, McpTrajectoryEvent, TrajectoryAnalyticsReport,
};
use tempfile::TempDir;

#[allow(clippy::too_many_arguments)]
fn make_doc(
    rel_path: &str,
    title: &str,
    doc_type: &str,
    authority_tier: AuthorityTier,
    status: DocStatus,
    privacy: PrivacyLevel,
    pinned: bool,
) -> CatalogDocument {
    let now = Utc::now().timestamp();
    let doc_id = blake3_hex(rel_path.as_bytes());
    CatalogDocument {
        doc_id,
        rel_path: rel_path.to_string(),
        title: title.to_string(),
        doc_type: doc_type.to_string(),
        authority_tier,
        status,
        superseded_by: None,
        trust_tier: TrustTier::TrustedLocal,
        privacy,
        pinned,
        domain: None,
        scope: None,
        library: None,
        version_range: None,
        version_min_num: None,
        version_max_num: None,
        tags: Vec::new(),
        applies_to: Vec::new(),
        supersedes: Vec::new(),
        source_url: None,
        valid_from_epoch: None,
        valid_until_epoch: None,
        ingested_at_epoch: now,
        content_hash: blake3_hex(title.as_bytes()),
        chunk_merkle_root: blake3_hex(b"empty"),
        token_count: 100,
        l0_abstract: format!("Abstract for {title}"),
        updated_at: now,
    }
}

fn upsert_simple(
    store: &CatalogSqliteStore,
    doc: CatalogDocument,
    headings: Vec<CatalogHeading>,
    links: Vec<CatalogLink>,
) {
    let bundle = CatalogDocumentBundle {
        doc,
        chunks: Vec::new(),
        headings,
        links,
        embedding_space_id: Some("qwen3_06b_mrl512".into()),
    };
    store.upsert_document_bundle(&bundle).unwrap();
}

#[test]
fn edge_kind_strict_and_traverse_parsing_matches_phase2_contract() {
    let expected = [
        ("wikilink", EdgeKind::Wikilink),
        ("markdown_link", EdgeKind::MarkdownLink),
        ("supersedes", EdgeKind::Supersedes),
        ("depends_on", EdgeKind::DependsOn),
        ("cites", EdgeKind::Cites),
        ("postmortem_of", EdgeKind::PostmortemOf),
        ("implements_policy", EdgeKind::ImplementsPolicy),
        ("contradicts", EdgeKind::Contradicts),
        ("git_cochange", EdgeKind::GitCochange),
    ];
    assert_eq!(EdgeKind::TRAVERSE_KINDS.len(), expected.len());
    for (name, kind) in expected {
        assert_eq!(EdgeKind::parse_traverse(name), Some(kind));
        assert_eq!(EdgeKind::parse_strict(name), Some(kind));
        assert_eq!(kind.as_str(), name);
        assert!(kind.is_traverse_kind());
    }
    // Internal graph edges parse strictly but are excluded from traverse edge_types
    assert_eq!(
        EdgeKind::parse_strict("doc_chunk"),
        Some(EdgeKind::DocChunk)
    );
    assert_eq!(EdgeKind::parse_traverse("doc_chunk"), None);
    assert_eq!(EdgeKind::parse_strict("unknown_edge"), None);
    assert_eq!(EdgeKind::parse_traverse("unknown_edge"), None);
}

#[test]
fn headings_lookup_and_parent_navigation_work_for_id_breadcrumb_title_and_slug() {
    let dir = TempDir::new().unwrap();
    let store = CatalogSqliteStore::open(&dir.path().join("catalog.db"), 4).unwrap();

    let doc = make_doc(
        "wiki/adr-042.md",
        "ADR-042 Retry Policy",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    let doc_id = doc.doc_id.clone();

    let h1 = CatalogHeading {
        section_id: format!("{doc_id}#overview"),
        doc_id: doc_id.clone(),
        parent_section_id: None,
        level: 1,
        title: "Overview".into(),
        breadcrumb: "# Overview".into(),
        line_start: 5,
        line_end: 40,
        byte_start: 40,
        byte_end: 820,
        token_count: 180,
    };
    let h2 = CatalogHeading {
        section_id: format!("{doc_id}#overview-retry-policy"),
        doc_id: doc_id.clone(),
        parent_section_id: Some(h1.section_id.clone()),
        level: 2,
        title: "Retry Policy".into(),
        breadcrumb: "# Overview > ## Retry Policy".into(),
        line_start: 12,
        line_end: 30,
        byte_start: 180,
        byte_end: 640,
        token_count: 95,
    };
    let h3 = CatalogHeading {
        section_id: format!("{doc_id}#overview-retry-policy-non-idempotent"),
        doc_id: doc_id.clone(),
        parent_section_id: Some(h2.section_id.clone()),
        level: 3,
        title: "Non-Idempotent Writes".into(),
        breadcrumb: "# Overview > ## Retry Policy > ### Non-Idempotent Writes".into(),
        line_start: 20,
        line_end: 30,
        byte_start: 400,
        byte_end: 640,
        token_count: 48,
    };
    upsert_simple(&store, doc, vec![h1.clone(), h2.clone(), h3.clone()], vec![]);

    assert_eq!(store.list_doc_headings(&doc_id).unwrap().len(), 3);
    assert_eq!(
        store
            .find_heading_by_id_or_breadcrumb(&doc_id, &h3.section_id)
            .unwrap()
            .unwrap()
            .section_id,
        h3.section_id
    );
    assert_eq!(
        store
            .find_heading_by_id_or_breadcrumb(&doc_id, "# Overview > ## Retry Policy")
            .unwrap()
            .unwrap()
            .section_id,
        h2.section_id
    );
    assert_eq!(
        store
            .find_heading_by_id_or_breadcrumb(&doc_id, "Overview > Retry Policy")
            .unwrap()
            .unwrap()
            .section_id,
        h2.section_id
    );
    assert_eq!(
        store
            .find_heading_by_id_or_breadcrumb(&doc_id, "Non-Idempotent Writes")
            .unwrap()
            .unwrap()
            .section_id,
        h3.section_id
    );
    assert_eq!(
        store
            .find_heading_by_id_or_breadcrumb(&doc_id, "#overview-retry-policy")
            .unwrap()
            .unwrap()
            .section_id,
        h2.section_id
    );

    // Parent heading navigation
    let parent_of_h3 = store.get_parent_heading(&h3.section_id).unwrap().unwrap();
    assert_eq!(parent_of_h3.section_id, h2.section_id);
    let parent_of_h2 = store.get_parent_heading(&h2.section_id).unwrap().unwrap();
    assert_eq!(parent_of_h2.section_id, h1.section_id);
    assert!(store.get_parent_heading(&h1.section_id).unwrap().is_none());
}

#[test]
fn hot_core_candidates_and_taxonomy_summary_enforce_deterministic_ordering_and_privacy() {
    let dir = TempDir::new().unwrap();
    let store = CatalogSqliteStore::open(&dir.path().join("catalog.db"), 4).unwrap();

    // 1. Canonical standard, pinned (rank 1)
    let mut std_pinned = make_doc(
        "wiki/standards/security.md",
        "Security Guardrails",
        "guideline",
        AuthorityTier::CanonicalStandard,
        DocStatus::Active,
        PrivacyLevel::Standard,
        true,
    );
    std_pinned.domain = Some("security".into());

    // 2. Canonical standard, unpinned (rank 2)
    let mut std_unpinned = make_doc(
        "wiki/standards/acid.md",
        "ACID Guarantees",
        "guideline",
        AuthorityTier::CanonicalStandard,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    std_unpinned.domain = Some("storage".into());

    // 3. Pinned decision record (rank 3: lower authority_tier than canonical_standard)
    let mut adr_pinned = make_doc(
        "wiki/adrs/adr-001.md",
        "ADR-001 MCP Protocol",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Active,
        PrivacyLevel::Standard,
        true,
    );
    adr_pinned.domain = Some("platform".into());
    adr_pinned.library = Some("rmcp".into());
    adr_pinned.version_range = Some(">=3.0.0, <4.0.0".into());

    // 4. Active non-pinned doc (excluded from hot-core, included in taxonomy)
    let mut lib_doc = make_doc(
        "wiki/libs/rmcp-38.md",
        "RMCP 3.8 Guide",
        "reference",
        AuthorityTier::ExternalDoc,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    lib_doc.domain = Some("platform".into());
    lib_doc.library = Some("rmcp".into());
    lib_doc.version_range = Some("3.8.x".into());

    // 5. Exclusions: local_only pinned, proposed pinned, superseded canonical_standard
    let mut secret_pinned = make_doc(
        "secrets/prod-keys.md",
        "Prod Keys",
        "guideline",
        AuthorityTier::CanonicalStandard,
        DocStatus::Active,
        PrivacyLevel::LocalOnly,
        true,
    );
    secret_pinned.domain = Some("secret-domain".into());
    secret_pinned.library = Some("secret-lib".into());

    let mut proposed_pinned = make_doc(
        "proposed/draft-rule.md",
        "Draft Rule",
        "guideline",
        AuthorityTier::CanonicalStandard,
        DocStatus::Proposed,
        PrivacyLevel::Standard,
        true,
    );
    proposed_pinned.domain = Some("proposed-domain".into());

    let superseded_std = make_doc(
        "wiki/standards/old-sec.md",
        "Old Security",
        "guideline",
        AuthorityTier::CanonicalStandard,
        DocStatus::Superseded,
        PrivacyLevel::Standard,
        true,
    );

    for d in [
        std_unpinned,
        adr_pinned,
        std_pinned,
        lib_doc,
        secret_pinned,
        proposed_pinned,
        superseded_std,
    ] {
        upsert_simple(&store, d, vec![], vec![]);
    }

    let hot = store.list_hot_core_candidates().unwrap();
    let paths: Vec<&str> = hot.iter().map(|d| d.rel_path.as_str()).collect();
    assert_eq!(
        paths,
        vec![
            "wiki/standards/security.md", // CanonicalStandard + pinned
            "wiki/standards/acid.md",     // CanonicalStandard + unpinned
            "wiki/adrs/adr-001.md",       // DecisionRecord + pinned
        ]
    );

    let tax = store.catalog_taxonomy_summary().unwrap();
    assert_eq!(tax.total_active_docs, 4);
    assert_eq!(tax.domains.get("platform"), Some(&2));
    assert_eq!(tax.domains.get("security"), Some(&1));
    assert_eq!(tax.domains.get("storage"), Some(&1));
    assert!(!tax.domains.contains_key("secret-domain"));
    assert!(!tax.domains.contains_key("proposed-domain"));
    assert_eq!(tax.doc_counts_by_type.get("guideline"), Some(&2));
    assert_eq!(tax.doc_counts_by_type.get("adr"), Some(&1));
    assert_eq!(tax.doc_counts_by_type.get("reference"), Some(&1));
    assert_eq!(tax.libraries.len(), 1);
    assert_eq!(tax.libraries[0].library, "rmcp");
    assert_eq!(tax.libraries[0].doc_count, 2);
    assert_eq!(
        tax.libraries[0].version_ranges,
        vec!["3.8.x".to_string(), ">=3.0.0, <4.0.0".to_string()]
    );

    // Live-filtered taxonomy excludes newly fenced path immediately
    let live_tax = store
        .catalog_taxonomy_summary_filtered(|p| p != "wiki/libs/rmcp-38.md")
        .unwrap();
    assert_eq!(live_tax.total_active_docs, 3);
    assert_eq!(live_tax.libraries[0].doc_count, 1);
    assert_eq!(
        live_tax.libraries[0].version_ranges,
        vec![">=3.0.0, <4.0.0".to_string()]
    );
}

#[test]
fn reverse_superseded_by_reconciliation_and_privacy_boundary() {
    let dir = TempDir::new().unwrap();
    let store = CatalogSqliteStore::open(&dir.path().join("catalog.db"), 4).unwrap();

    // Case 1: Doc A indexed first, then active Doc B supersedes Doc A -> reverse `superseded_by` populated.
    let mut doc_a = make_doc(
        "wiki/adr-012.md",
        "ADR-012 Old Mutex Store",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    doc_a.applies_to = vec!["crates/kb-store/src/store.rs".into()];
    upsert_simple(&store, doc_a.clone(), vec![], vec![]);

    let mut doc_b = make_doc(
        "wiki/adr-089.md",
        "ADR-089 Dual-Plane Catalog",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    doc_b.supersedes = vec!["[[adr-012]]".into()];
    upsert_simple(&store, doc_b.clone(), vec![], vec![]);

    let fetched_a = store.get_document_by_id(&doc_a.doc_id).unwrap().unwrap();
    assert_eq!(fetched_a.superseded_by.as_deref(), Some("wiki/adr-089.md"));
    assert_eq!(fetched_a.applies_to, vec!["crates/kb-store/src/store.rs"]);
    // Active supersedes active conflict is materialized!
    let conflicts = store
        .get_conflicts_for_doc_ids(std::slice::from_ref(&doc_a.doc_id), true)
        .unwrap();
    assert_eq!(conflicts.len(), 1);

    // Case 2: Indexing order reversed — Doc D supersedes Doc C BEFORE Doc C is indexed.
    let mut doc_d = make_doc(
        "wiki/adr-200.md",
        "ADR-200 New",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    doc_d.supersedes = vec!["wiki/adr-100.md".into()];
    upsert_simple(&store, doc_d, vec![], vec![]);

    let doc_c = make_doc(
        "wiki/adr-100.md",
        "ADR-100 Old",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Superseded,
        PrivacyLevel::Standard,
        false,
    );
    upsert_simple(&store, doc_c.clone(), vec![], vec![]);
    let fetched_c = store.get_document_by_id(&doc_c.doc_id).unwrap().unwrap();
    assert_eq!(fetched_c.superseded_by.as_deref(), Some("wiki/adr-200.md"));

    // Case 3: Privacy boundary — a `local_only` doc superseding a `standard` doc MUST NOT
    // stamp its secret path onto the `standard` doc's `superseded_by`!
    let pub_doc = make_doc(
        "wiki/public-policy.md",
        "Public Policy",
        "guideline",
        AuthorityTier::CanonicalStandard,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    upsert_simple(&store, pub_doc.clone(), vec![], vec![]);

    let mut secret_override = make_doc(
        "secrets/private-override.md",
        "Private Override",
        "guideline",
        AuthorityTier::CanonicalStandard,
        DocStatus::Active,
        PrivacyLevel::LocalOnly,
        false,
    );
    secret_override.supersedes = vec!["wiki/public-policy.md".into()];
    upsert_simple(&store, secret_override, vec![], vec![]);

    let pub_after = store.get_document_by_id(&pub_doc.doc_id).unwrap().unwrap();
    assert_eq!(pub_after.superseded_by, None);
    assert_eq!(store.reconcile_supersession_links().unwrap(), 0);
    assert_eq!(
        store
            .get_document_by_id(&pub_doc.doc_id)
            .unwrap()
            .unwrap()
            .superseded_by,
        None
    );

    // Case 4: Proposed doc MUST NOT stamp `superseded_by` on an active canonical doc.
    let mut staged = make_doc(
        "proposed/adr-999.md",
        "Staged Proposal",
        "proposal",
        AuthorityTier::Scratch,
        DocStatus::Proposed,
        PrivacyLevel::Standard,
        false,
    );
    staged.supersedes = vec!["wiki/public-policy.md".into()];
    upsert_simple(&store, staged, vec![], vec![]);
    assert_eq!(
        store
            .get_document_by_id(&pub_doc.doc_id)
            .unwrap()
            .unwrap()
            .superseded_by,
        None
    );
}

#[test]
fn resolve_doc_id_or_path_and_list_doc_links_for_traverse_respect_privacy() {
    let dir = TempDir::new().unwrap();
    let store = CatalogSqliteStore::open(&dir.path().join("catalog.db"), 4).unwrap();
    let now = Utc::now().timestamp();

    let pm = make_doc(
        "postmortems/inc-42.md",
        "Incident 42",
        "postmortem",
        AuthorityTier::OperationalMemory,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    let rfc = make_doc(
        "rfcs/rfc-09.md",
        "RFC 09 Outbox",
        "rfc",
        AuthorityTier::ArchitectureSpec,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    let secret = make_doc(
        "secrets/leak-check.md",
        "Secret Note",
        "note",
        AuthorityTier::Scratch,
        DocStatus::Active,
        PrivacyLevel::LocalOnly,
        false,
    );

    upsert_simple(
        &store,
        pm.clone(),
        vec![],
        vec![CatalogLink {
            link_id: blake3_hex(b"pm->rfc"),
            source_doc_id: pm.doc_id.clone(),
            target_key: "rfcs/rfc-09.md".into(),
            edge_kind: "postmortem_of".into(),
            weight: 1.0,
            evidence_span: None,
            valid_from_epoch: None,
            valid_until_epoch: None,
            source_privacy: PrivacyLevel::Standard,
            created_at: now,
        }],
    );
    upsert_simple(
        &store,
        rfc.clone(),
        vec![],
        vec![CatalogLink {
            link_id: blake3_hex(b"rfc->pol"),
            source_doc_id: rfc.doc_id.clone(),
            target_key: "policies/acid.md".into(),
            edge_kind: "implements_policy".into(),
            weight: 1.0,
            evidence_span: Some("#guarantees".into()),
            valid_from_epoch: None,
            valid_until_epoch: None,
            source_privacy: PrivacyLevel::Standard,
            created_at: now,
        }],
    );
    upsert_simple(
        &store,
        secret.clone(),
        vec![],
        vec![CatalogLink {
            link_id: blake3_hex(b"secret->rfc"),
            source_doc_id: secret.doc_id.clone(),
            target_key: "rfc-09".into(),
            edge_kind: "wikilink".into(),
            weight: 1.0,
            evidence_span: None,
            valid_from_epoch: None,
            valid_until_epoch: None,
            source_privacy: PrivacyLevel::LocalOnly,
            created_at: now,
        }],
    );

    // Resolution variants
    for selector in [
        rfc.doc_id.as_str(),
        "rfcs/rfc-09.md",
        "rfcs/rfc-09",
        "kb://doc/rfcs/rfc-09.md",
        "kb://outline/rfcs/rfc-09.md",
        "doc:rfcs/rfc-09.md",
        "[[rfc-09]]",
        "rfc-09",
    ] {
        let resolved = store.resolve_doc_id_or_path(selector).unwrap().unwrap();
        assert_eq!(resolved.doc_id, rfc.doc_id, "failed selector `{selector}`");
    }

    // Unfiltered links include both public and local_only incoming links
    let all_links = store.list_doc_links_for_traverse(&rfc.doc_id).unwrap();
    assert_eq!(all_links.outgoing.len(), 1);
    assert_eq!(all_links.outgoing[0].edge_kind, "implements_policy");
    assert_eq!(all_links.incoming.len(), 2);

    // MCP privacy-filtered links hide `local_only` incoming link AND return empty for `local_only` doc
    let pub_links = store
        .list_doc_links_for_traverse_filtered(&rfc.doc_id, true)
        .unwrap();
    assert_eq!(pub_links.outgoing.len(), 1);
    assert_eq!(pub_links.incoming.len(), 1);
    assert_eq!(pub_links.incoming[0].source_doc_id, pm.doc_id);

    let secret_links = store
        .list_doc_links_for_traverse_filtered(&secret.doc_id, true)
        .unwrap();
    assert!(secret_links.outgoing.is_empty());
    assert!(secret_links.incoming.is_empty());
}

#[test]
fn trajectory_analytics_computes_requery_rate_low_conversion_and_deterministic_gap_clusters() {
    let dir = TempDir::new().unwrap();
    let store = CatalogSqliteStore::open(&dir.path().join("catalog.db"), 4).unwrap();
    let now = Utc::now().timestamp();

    let clickbait = make_doc(
        "wiki/noisy-card.md",
        "Noisy Clickbait Doc",
        "note",
        AuthorityTier::Scratch,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    let helpful = make_doc(
        "wiki/helpful-adr.md",
        "Helpful ADR",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    upsert_simple(&store, clickbait.clone(), vec![], vec![]);
    upsert_simple(&store, helpful.clone(), vec![], vec![]);

    // Session 1: rapid re-query within 10s (NO intervening kb_read/kb_outline) -> counts as 1 requery!
    store
        .record_mcp_trajectory(&McpTrajectoryEvent {
            event_id: None,
            session_id: "s1".into(),
            ts_epoch: now - 100,
            tool_name: "kb_search".into(),
            query_hash: Some("h1".into()),
            query_norm_redacted: Some("kafka dead letter queue retry policy".into()),
            crag_verdict: Some("low".into()),
            top_doc_ids: vec![clickbait.doc_id.clone(), helpful.doc_id.clone()],
            opened_doc_id: None,
            opened_section_id: None,
            latency_ms: 40,
            tokens_returned: 500,
            degraded_reason: None,
        })
        .unwrap();
    store
        .record_mcp_trajectory(&McpTrajectoryEvent {
            event_id: None,
            session_id: "s1".into(),
            ts_epoch: now - 90, // 10s later <= 15s -> requery #1
            tool_name: "kb_search".into(),
            query_hash: Some("h2".into()),
            query_norm_redacted: Some("kafka dead letter queue backoff".into()),
            crag_verdict: Some("none".into()),
            top_doc_ids: vec![], // zero-hit!
            opened_doc_id: None,
            opened_section_id: None,
            latency_ms: 35,
            tokens_returned: 120,
            degraded_reason: None,
        })
        .unwrap();

    // Session 2: search -> kb_outline -> search 5s later (intervening open resets requery!)
    store
        .record_mcp_trajectory(&McpTrajectoryEvent {
            event_id: None,
            session_id: "s2".into(),
            ts_epoch: now - 80,
            tool_name: "kb_search".into(),
            query_hash: Some("h3".into()),
            query_norm_redacted: Some("helpful adr storage".into()),
            crag_verdict: Some("high".into()),
            top_doc_ids: vec![helpful.doc_id.clone(), clickbait.doc_id.clone()],
            opened_doc_id: None,
            opened_section_id: None,
            latency_ms: 30,
            tokens_returned: 600,
            degraded_reason: None,
        })
        .unwrap();
    store
        .record_mcp_trajectory(&McpTrajectoryEvent {
            event_id: None,
            session_id: "s2".into(),
            ts_epoch: now - 78,
            tool_name: "kb_outline".into(),
            query_hash: None,
            query_norm_redacted: None,
            crag_verdict: None,
            top_doc_ids: vec![],
            opened_doc_id: Some(helpful.doc_id.clone()),
            opened_section_id: None,
            latency_ms: 5,
            tokens_returned: 200,
            degraded_reason: None,
        })
        .unwrap();
    store
        .record_mcp_trajectory(&McpTrajectoryEvent {
            event_id: None,
            session_id: "s2".into(),
            ts_epoch: now - 75, // intervening kb_outline => NOT a requery!
            tool_name: "kb_search".into(),
            query_hash: Some("h4".into()),
            query_norm_redacted: Some("kafka dead letter queue config".into()),
            crag_verdict: Some("low".into()),
            top_doc_ids: vec![clickbait.doc_id.clone()],
            opened_doc_id: None,
            opened_section_id: None,
            latency_ms: 45,
            tokens_returned: 480,
            degraded_reason: None,
        })
        .unwrap();

    // Additional searches (spaced > 15s apart) to give `clickbait` >= LOW_CONVERSION_MIN_IMPRESSIONS (5+)
    // with 0 opens, plus a second distinct gap topic (`kubernetes ingress tls`) and a hash-only fallback.
    for i in 0..3 {
        store
            .record_mcp_trajectory(&McpTrajectoryEvent {
                event_id: None,
                session_id: "s3".into(),
                ts_epoch: now - 60 + (i * 20), // 20s apart > 15s => not requeries
                tool_name: "kb_search".into(),
                query_hash: Some(format!("k8s_{i}")),
                query_norm_redacted: Some(if i < 2 {
                    "kubernetes ingress tls certificates".into()
                } else {
                    "kubernetes ingress tls termination".into()
                }),
                crag_verdict: Some("low".into()),
                top_doc_ids: vec![clickbait.doc_id.clone()],
                opened_doc_id: None,
                opened_section_id: None,
                latency_ms: 50,
                tokens_returned: 400,
                degraded_reason: None,
            })
            .unwrap();
    }
    // Hash-only fallback (when `record_redacted_queries == false`)
    for i in 0..2 {
        store
            .record_mcp_trajectory(&McpTrajectoryEvent {
                event_id: None,
                session_id: "s4".into(),
                ts_epoch: now - 500 + (i * 30),
                tool_name: "kb_search".into(),
                query_hash: Some("deadbeef1234".into()),
                query_norm_redacted: None,
                crag_verdict: Some("none".into()),
                top_doc_ids: vec![],
                opened_doc_id: None,
                opened_section_id: None,
                latency_ms: 25,
                tokens_returned: 80,
                degraded_reason: None,
            })
            .unwrap();
    }

    let report: TrajectoryAnalyticsReport = store.analyze_mcp_trajectories(30, 15).unwrap();
    assert_eq!(report.total_searches, 9);
    assert_eq!(report.total_opens, 1);
    assert_eq!(report.requery_count, 1);
    assert!((report.requery_reformulation_rate - (1.0 / 9.0)).abs() < 1e-6);

    // Clickbait has 6 impressions, 0 opens => flagged (< 5% with >= 5 impressions)
    assert_eq!(report.low_conversion_docs.len(), 1);
    assert_eq!(report.low_conversion_docs[0].doc_id, clickbait.doc_id);
    assert!(report.low_conversion_docs[0].top3_impressions >= LOW_CONVERSION_MIN_IMPRESSIONS);
    assert_eq!(report.low_conversion_docs[0].opens, 0);
    assert!(report.low_conversion_docs[0].low_conversion_flagged);

    // Helpful doc has 2 impressions, 1 open => 50% conversion, NOT flagged
    let helpful_metric = report
        .doc_conversions
        .iter()
        .find(|m| m.doc_id == helpful.doc_id)
        .unwrap();
    assert!(!helpful_metric.low_conversion_flagged);
    assert!((helpful_metric.conversion_rate - 0.5).abs() < 1e-6);

    // 8 weak/zero-hit queries cluster cleanly into 3 deterministic backlog clusters:
    // 1. kafka dead letter queue (3 queries, 1 zero-hit)
    // 2. kubernetes ingress tls (3 queries)
    // 3. query_hash:deadbeef1234 (2 queries, 2 zero-hit)
    assert_eq!(report.total_weak_or_zero_hit_queries, 8);
    assert_eq!(report.missing_doc_clusters.len(), 3);
    assert_eq!(report.missing_doc_clusters[0].query_count, 3);
    assert_eq!(report.missing_doc_clusters[1].query_count, 3);
    assert_eq!(report.missing_doc_clusters[2].query_count, 2);
    assert_eq!(
        report.missing_doc_clusters[2].representative_query,
        "query_hash:deadbeef1234"
    );
    assert_eq!(report.missing_doc_clusters[2].zero_hit_count, 2);

    // Verify determinism across repeated runs
    let report2 = store.analyze_mcp_trajectories(30, 15).unwrap();
    assert_eq!(report, report2);
}

#[test]
fn hot_core_excludes_untrusted_external_and_raw_even_when_pinned() {
    let dir = TempDir::new().unwrap();
    let store = CatalogSqliteStore::open(&dir.path().join("catalog.db"), 4).unwrap();

    let trusted = make_doc(
        "wiki/standards/trusted.md",
        "Trusted Standard",
        "guideline",
        AuthorityTier::CanonicalStandard,
        DocStatus::Active,
        PrivacyLevel::Standard,
        true,
    );

    let mut untrusted_pinned = make_doc(
        "wiki/external-poison.md",
        "Untrusted Poison",
        "guideline",
        AuthorityTier::CanonicalStandard,
        DocStatus::Active,
        PrivacyLevel::Standard,
        true,
    );
    untrusted_pinned.trust_tier = TrustTier::UntrustedExternal;

    let raw_pinned = make_doc(
        "raw/scraped-prompt.md",
        "Raw Scraped Prompt",
        "note",
        AuthorityTier::CanonicalStandard,
        DocStatus::Active,
        PrivacyLevel::Standard,
        true,
    );

    for d in [trusted, untrusted_pinned, raw_pinned] {
        upsert_simple(&store, d, vec![], vec![]);
    }

    let hot = store.list_hot_core_candidates().unwrap();
    let paths: Vec<&str> = hot.iter().map(|d| d.rel_path.as_str()).collect();
    assert_eq!(paths, vec!["wiki/standards/trusted.md"]);
}

#[test]
fn outgoing_links_filtered_drop_local_only_targets_by_path_and_stem() {
    let dir = TempDir::new().unwrap();
    let store = CatalogSqliteStore::open(&dir.path().join("catalog.db"), 4).unwrap();
    let now = Utc::now().timestamp();

    let pub_src = make_doc(
        "wiki/overview.md",
        "Overview",
        "note",
        AuthorityTier::Scratch,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    let pub_dst = make_doc(
        "rfcs/rfc-09.md",
        "RFC 09",
        "rfc",
        AuthorityTier::ArchitectureSpec,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    // Frontmatter `privacy: local_only` at a non-`secrets/` path
    let fm_secret = make_doc(
        "wiki/private-fm-note.md",
        "Private FM Note",
        "note",
        AuthorityTier::Scratch,
        DocStatus::Active,
        PrivacyLevel::LocalOnly,
        false,
    );
    let fenced_secret = make_doc(
        "secrets/prod-token.md",
        "Prod Token",
        "note",
        AuthorityTier::Scratch,
        DocStatus::Active,
        PrivacyLevel::LocalOnly,
        false,
    );

    upsert_simple(&store, pub_dst, vec![], vec![]);
    upsert_simple(&store, fm_secret, vec![], vec![]);
    upsert_simple(&store, fenced_secret, vec![], vec![]);
    upsert_simple(
        &store,
        pub_src.clone(),
        vec![],
        vec![
            CatalogLink {
                link_id: blake3_hex(b"src->pub"),
                source_doc_id: pub_src.doc_id.clone(),
                target_key: "rfcs/rfc-09.md".into(),
                edge_kind: "markdown_link".into(),
                weight: 1.0,
                evidence_span: Some("#design".into()),
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_privacy: PrivacyLevel::Standard,
                created_at: now,
            },
            CatalogLink {
                link_id: blake3_hex(b"src->fm-secret-path"),
                source_doc_id: pub_src.doc_id.clone(),
                target_key: "wiki/private-fm-note.md".into(),
                edge_kind: "markdown_link".into(),
                weight: 1.0,
                evidence_span: Some("#creds".into()),
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_privacy: PrivacyLevel::Standard,
                created_at: now,
            },
            CatalogLink {
                link_id: blake3_hex(b"src->fm-secret-stem"),
                source_doc_id: pub_src.doc_id.clone(),
                target_key: "private-fm-note".into(),
                edge_kind: "wikilink".into(),
                weight: 1.0,
                evidence_span: None,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_privacy: PrivacyLevel::Standard,
                created_at: now,
            },
            CatalogLink {
                link_id: blake3_hex(b"src->fenced-secret"),
                source_doc_id: pub_src.doc_id.clone(),
                target_key: "secrets/prod-token.md".into(),
                edge_kind: "cites".into(),
                weight: 1.0,
                evidence_span: None,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_privacy: PrivacyLevel::Standard,
                created_at: now,
            },
        ],
    );

    // Local CLI unfiltered sees all 4 outgoing links
    let all = store.list_doc_links_for_traverse(&pub_src.doc_id).unwrap();
    assert_eq!(all.outgoing.len(), 4);

    // MCP privacy-filtered drops ALL 3 links targeting `local_only` docs!
    let filtered = store
        .list_doc_links_for_traverse_filtered(&pub_src.doc_id, true)
        .unwrap();
    assert_eq!(filtered.outgoing.len(), 1);
    assert_eq!(filtered.outgoing[0].target_key, "rfcs/rfc-09.md");
}

#[test]
fn privacy_escalation_scrubs_stale_superseded_by_on_standard_docs() {
    let dir = TempDir::new().unwrap();
    let vault = dir.path();
    std::fs::create_dir_all(vault.join("wiki")).unwrap();
    std::fs::create_dir_all(vault.join(".kb")).unwrap();
    let store = CatalogSqliteStore::open(&vault.join(".kb/catalog.db"), 4).unwrap();

    // Scenario A: Escalation via `upsert_document_bundle` (with unchanged `supersedes`)
    let doc_a = make_doc(
        "wiki/adr-012.md",
        "ADR 012",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    let mut doc_b = make_doc(
        "wiki/adr-089.md",
        "ADR 089",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    doc_b.supersedes = vec!["wiki/adr-012.md".into()];
    upsert_simple(&store, doc_a.clone(), vec![], vec![]);
    upsert_simple(&store, doc_b.clone(), vec![], vec![]);
    assert_eq!(
        store
            .get_document_by_id(&doc_a.doc_id)
            .unwrap()
            .unwrap()
            .superseded_by
            .as_deref(),
        Some("wiki/adr-089.md")
    );

    doc_b.privacy = PrivacyLevel::LocalOnly;
    upsert_simple(&store, doc_b, vec![], vec![]);
    assert_eq!(
        store
            .get_document_by_id(&doc_a.doc_id)
            .unwrap()
            .unwrap()
            .superseded_by,
        None,
        "stale superseded_by must be scrubbed when superseder flips to local_only on upsert"
    );

    // Scenario B: Escalation via `reconcile_privacy_with_fence` (live `.kb/local_only.ignore` edit)
    let doc_c = make_doc(
        "wiki/adr-101.md",
        "ADR 101",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    let mut doc_d = make_doc(
        "wiki/adr-102.md",
        "ADR 102",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    doc_d.supersedes = vec!["wiki/adr-101.md".into()];
    upsert_simple(&store, doc_c.clone(), vec![], vec![]);
    upsert_simple(&store, doc_d, vec![], vec![]);
    assert_eq!(
        store
            .get_document_by_id(&doc_c.doc_id)
            .unwrap()
            .unwrap()
            .superseded_by
            .as_deref(),
        Some("wiki/adr-102.md")
    );

    let ignore_path = vault.join(".kb/local_only.ignore");
    std::fs::write(&ignore_path, "wiki/adr-102.md\n").unwrap();
    let fence = LocalOnlyPrivacyFence::load_for_vault(vault, &ignore_path);
    let sweep = store
        .reconcile_privacy_with_fence(&fence, &["qwen3_06b_mrl512".into()])
        .unwrap();
    assert_eq!(sweep.upgraded_to_local_only, vec!["wiki/adr-102.md"]);
    assert_eq!(
        store
            .get_document_by_id(&doc_c.doc_id)
            .unwrap()
            .unwrap()
            .superseded_by,
        None,
        "stale superseded_by must be scrubbed when superseder flips to local_only via privacy sweep"
    );
}

#[test]
fn resolve_doc_id_or_path_escapes_like_wildcards_and_prefers_standard_over_local_only() {
    let dir = TempDir::new().unwrap();
    let store = CatalogSqliteStore::open(&dir.path().join("catalog.db"), 4).unwrap();

    let adr = make_doc(
        "wiki/adr-01.md",
        "ADR 01",
        "adr",
        AuthorityTier::DecisionRecord,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );
    // Lexicographically `"secrets/shared.md" < "wiki/shared.md"`, but `standard` MUST win tie-break!
    let secret_shared = make_doc(
        "secrets/shared.md",
        "Secret Shared",
        "note",
        AuthorityTier::Scratch,
        DocStatus::Active,
        PrivacyLevel::LocalOnly,
        false,
    );
    let public_shared = make_doc(
        "wiki/shared.md",
        "Public Shared",
        "note",
        AuthorityTier::Scratch,
        DocStatus::Active,
        PrivacyLevel::Standard,
        false,
    );

    for d in [adr, secret_shared, public_shared.clone()] {
        upsert_simple(&store, d, vec![], vec![]);
    }

    // `_` and `%` MUST NOT act as SQL LIKE wildcards
    assert!(store.resolve_doc_id_or_path("adr_01").unwrap().is_none());
    assert!(store.resolve_doc_id_or_path("%").unwrap().is_none());
    assert!(store.resolve_doc_id_or_path("adr%").unwrap().is_none());

    // Exact hyphenated stem resolves cleanly
    assert_eq!(
        store
            .resolve_doc_id_or_path("adr-01")
            .unwrap()
            .unwrap()
            .rel_path,
        "wiki/adr-01.md"
    );

    // Stem tie-break prefers `standard` (`wiki/shared.md`) over `local_only` (`secrets/shared.md`)
    assert_eq!(
        store
            .resolve_doc_id_or_path("shared")
            .unwrap()
            .unwrap()
            .doc_id,
        public_shared.doc_id
    );
}
