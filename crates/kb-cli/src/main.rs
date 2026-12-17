mod bench;
mod daemon_proxy;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};
use kb_core::{CallerContext, KbConfig, QueryMode, ReadView};
use kb_engine::{
    AdminRequest, BrainEngine, GraphRequest, IngestRequest, QueryRequest, ReadRequest, WriteRequest,
};
use kb_mcp::{
    DaemonProxyRequest, HttpServerConfig, serve_stdio, serve_stdio_pipes, serve_stdio_proxy,
    spawn_http_server,
};
use kb_models::SidecarClient;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::EnvFilter;

use crate::daemon_proxy::{DaemonLock, DaemonProbe, DaemonProxyClient, ProxyAttempt};

#[derive(Parser)]
#[command(
    name = "kb",
    version,
    about = "Second Brain & Multi-Hop RAG Rust Daemon (Phase 1: LanceDB + Candle/Metal + rmcp 3.x)"
)]
struct Cli {
    /// Vault root directory (defaults to current directory or $KB_VAULT)
    #[arg(long, env = "KB_VAULT", default_value = ".")]
    vault: PathBuf,

    /// Use deterministic pure-Rust hash embedder instead of live Tier A Candle/Metal or Tier B/C models
    #[arg(long, env = "KB_OFFLINE_EMBEDDER", default_value_t = false)]
    offline_embedder: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum SidecarCommands {
    /// Inspect sidecar configuration and whether `.kb/sidecar.sock` is currently running (never spawns)
    Status,

    /// Run JSON-RPC `health` against the sidecar (lazy-spawns if enabled unless `--no-spawn` is set)
    Health {
        /// Refuse to lazy-spawn the sidecar if it is not already running
        #[arg(long, default_value_t = false)]
        no_spawn: bool,
    },

    /// Ask a running sidecar to evict models, unlink `.kb/sidecar.sock`, and exit cleanly
    Stop,

    /// Evict loaded MLX models and cached Docling converters in a running sidecar without stopping it
    Evict,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize vault layout (raw/, wiki/, proposed/, kb.toml, _graph_overrides.yaml, .kb/local_only.ignore)
    Init,

    /// Run single-writer daemon + FSEvents watcher + 127.0.0.1 rmcp 3.x Streamable HTTP server (/mcp, /health, /daemon/proxy)
    Serve {
        /// Optional loopback host override (127.0.0.1 | localhost | ::1)
        #[arg(long)]
        host: Option<String>,
        /// Optional port override (0 selects an ephemeral loopback port)
        #[arg(long)]
        port: Option<u16>,
    },

    /// Run official rmcp 3.x MCP over stdio (auto-proxies to active `kb serve` or explicit `--proxy-url`)
    Stdio {
        /// Explicit loopback HTTP URL of a running `kb serve` daemon (e.g. http://127.0.0.1:3741)
        #[arg(long)]
        proxy_url: Option<String>,
        /// Use `rmcp::transport::io::stdio_pipes()` instead of default `stdio()`
        #[arg(long, default_value_t = false)]
        pipes: bool,
    },

    /// Full incremental reindex from canonical Markdown, AST chunking, BLAKE3 Merkle CDC, LanceDB outbox, and _graph_overrides.yaml
    Reindex,

    /// Compact CSR DeltaOverlay, SQLite WAL (TRUNCATE), LanceDB fragments (>=10m retention), and ANN synonymy
    Compact,

    /// Human-only promotion from proposed/ to wiki/ (status: active + AST-safe wikilink rewrite)
    Promote {
        proposed_path: String,
        target_wiki_path: String,
    },

    /// Execute a multi-hop hybrid + sparse push-PPR query (auto-proxies when `kb serve` holds daemon.lock)
    Query {
        query: String,
        #[arg(long, default_value = "auto")]
        mode: String,
        #[arg(long, default_value_t = 2)]
        max_hops: usize,
        #[arg(long, default_value_t = 8)]
        limit: usize,
        #[arg(long, default_value_t = 2500)]
        token_budget: usize,
        #[arg(long)]
        trust_filter: Option<String>,
        #[arg(long)]
        as_of: Option<String>,
        #[arg(long)]
        domain: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long)]
        library: Option<String>,
        #[arg(long)]
        version_range: Option<String>,
        #[arg(long = "doc-type")]
        doc_types: Vec<String>,
        #[arg(long)]
        authority_min: Option<String>,
        #[arg(long = "tag")]
        tags: Vec<String>,
        #[arg(long, default_value_t = false)]
        local_only: bool,
        #[arg(long, default_value_t = false)]
        include_proposed: bool,
    },

    /// Read a vault path or kb:// URI and print content + blake3 hash (auto-proxies when `kb serve` holds daemon.lock)
    Read {
        target: String,
        #[arg(long, default_value = "snippet")]
        view: String,
        #[arg(long)]
        section: Option<String>,
        #[arg(long)]
        line_start: Option<usize>,
        #[arg(long)]
        line_end: Option<usize>,
    },

    /// Expand 1-2 structural graph hops from seed node keys or vault paths
    #[command(visible_alias = "traverse")]
    Graph {
        /// Up to 5 seed node keys (e.g. doc:wiki/note.md) or vault-relative paths
        #[arg(required = true)]
        seed_ids: Vec<String>,
        /// Traversal direction: out | in | both
        #[arg(long, default_value = "both")]
        direction: String,
        /// Optional edge kind filters (repeatable: wikilink, markdown_link, supersedes, depends_on, cites, ...)
        #[arg(long = "edge-type")]
        edge_types: Vec<String>,
        /// Hop depth (1 or 2)
        #[arg(long, default_value_t = 1)]
        hops: usize,
        /// Optional ISO-8601 date (YYYY-MM-DD) for bi-temporal edge masking
        #[arg(long)]
        as_of: Option<String>,
    },

    /// Write/patch a Markdown note with Obsidian-safe 3-state protocol + BLAKE3 CAS
    Write {
        #[arg(long)]
        action: String,
        #[arg(long)]
        path: String,
        #[arg(long)]
        content: Option<String>,
        #[arg(long)]
        section: Option<String>,
        #[arg(long)]
        if_match_hash: Option<String>,
        #[arg(long)]
        title: Option<String>,
        #[arg(long = "type")]
        doc_type: Option<String>,
        #[arg(long)]
        status: Option<String>,
        #[arg(long)]
        privacy: Option<String>,
        #[arg(long = "tag")]
        tags: Option<Vec<String>>,
        #[arg(long)]
        valid_from: Option<String>,
        #[arg(long)]
        valid_until: Option<String>,
        #[arg(long)]
        domain: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long)]
        library: Option<String>,
        #[arg(long)]
        version_range: Option<String>,
        #[arg(long)]
        source_url: Option<String>,
    },

    /// Ingest local Markdown/files, PDF/Office docs (Docling), web clips/URLs (Crawl4AI), or llms.txt into raw/
    Ingest {
        /// Source kind: local_file | local_markdown | pdf_text | pdf_doc | office_doc | web_clip | web_url | llms_txt
        #[arg(long)]
        source_kind: String,
        #[arg(long)]
        target_name: String,
        #[arg(long)]
        source_path: Option<String>,
        #[arg(long)]
        content: Option<String>,
        #[arg(long)]
        source_url: Option<String>,
        #[arg(long)]
        title: Option<String>,
        #[arg(long)]
        privacy: Option<String>,
        #[arg(long = "tag")]
        tags: Vec<String>,
        #[arg(long)]
        domain: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long)]
        library: Option<String>,
        #[arg(long)]
        version_range: Option<String>,
    },

    /// Manage the optional lazy-spawned `uv` Python sidecar (MLX, Docling, Crawl4AI)
    Sidecar {
        #[command(subcommand)]
        action: SidecarCommands,
    },

    /// Show daemon health, index stats, and graph counts (auto-proxies when `kb serve` holds daemon.lock)
    Status,

    /// Probe lightweight daemon `/health` endpoint when `kb serve` is active, or direct engine health otherwise
    Health,

    /// Show .kb/spend.sqlite monthly usage and circuit breaker status (read-only auto-proxies when `kb serve` holds daemon.lock)
    Spend {
        /// Clear a tripped HTTP 402 billing_paused circuit breaker after topping up Prepay funds
        #[arg(long, default_value_t = false)]
        clear_billing_paused: bool,
    },

    /// List deterministic temporal conflicts (auto-proxies when `kb serve` holds daemon.lock)
    Conflicts {
        #[arg(long)]
        as_of: Option<String>,
    },

    /// Run fail-closed policy, commercial-license, storage safety, and privacy fence verification
    VerifyPolicy,

    /// Run Phase 1 empirical verification & benchmark harness (host check, LanceDB/SQLite/CSR regression, 30-query eval, 100K latency gate)
    Bench {
        #[arg(long, default_value_t = false)]
        check_host: bool,
        #[arg(long, default_value_t = false)]
        regression: bool,
        #[arg(long, default_value_t = false)]
        rerank_ab: bool,
        /// Also attempt live configured neural reranker (Tier A/B/C) during `--rerank-ab`
        #[arg(long, default_value_t = false)]
        live_rerank: bool,
        /// Run synthetic 100K-chunk Phase 1 LanceDB IVF_RQ + BM25F + push-PPR latency benchmark (exit gate: p95 <= 150ms)
        #[arg(long, default_value_t = false)]
        scale_100k: bool,
        /// Chunk count override for `--scale-100k` (default: 100000)
        #[arg(long, default_value_t = 100_000)]
        chunks: usize,
        /// Timed query count for `--scale-100k` (default: 30)
        #[arg(long, default_value_t = 30)]
        queries: usize,
        /// Vector dimensionality for `--scale-100k` (default: 512)
        #[arg(long, default_value_t = 512)]
        dim: usize,
    },
}

fn parse_query_mode(mode: &str) -> Result<QueryMode> {
    match mode {
        "auto" => Ok(QueryMode::Auto),
        "lexical" | "fast" => Ok(QueryMode::Lexical),
        "hybrid" => Ok(QueryMode::Hybrid),
        "tree" => Ok(QueryMode::Tree),
        other => anyhow::bail!(
            "unsupported --mode `{other}`: expected auto | lexical | fast | hybrid | tree"
        ),
    }
}

fn parse_read_view(view: &str) -> Result<ReadView> {
    match view {
        "snippet" | "section" | "lines" => Ok(ReadView::Snippet),
        "toc" | "outline" => Ok(ReadView::Toc),
        "full" => Ok(ReadView::Full),
        "frontmatter" => Ok(ReadView::Frontmatter),
        "claims" => Ok(ReadView::Claims),
        other => anyhow::bail!(
            "unsupported --view `{other}`: expected snippet | section | lines | toc | outline | full | frontmatter | claims"
        ),
    }
}

fn normalize_ingest_source_kind(raw: &str) -> Result<String> {
    let norm = raw.trim().to_ascii_lowercase();
    match norm.as_str() {
        "local_file" | "local_markdown" => Ok("local_file".to_string()),
        "web_clip" | "pdf_text" | "pdf_doc" | "office_doc" | "web_url" | "llms_txt" => Ok(norm),
        other => anyhow::bail!(
            "unsupported --source-kind `{other}`: expected local_file | local_markdown | pdf_text | pdf_doc | office_doc | web_clip | web_url | llms_txt"
        ),
    }
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        let ctrl_c = tokio::signal::ctrl_c();
        if let Some(ref mut term) = sigterm {
            tokio::select! {
                _ = ctrl_c => {}
                _ = term.recv() => {}
            }
        } else {
            let _ = ctrl_c.await;
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[tokio::main(worker_threads = 4)]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Init => {
            let cfg = BrainEngine::init_vault(&cli.vault)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "initialized": true,
                    "vault_root": cfg.vault_root,
                    "active_tier": cfg.inference.active_tier,
                    "embedder_model": cfg.inference.tier_a.embed_model,
                    "reranker_model": cfg.inference.tier_a.rerank_model,
                    "embedding_space_id": cfg.inference.effective_embedding_space_id(),
                    "storage_backend": cfg.storage.backend,
                    "sidecar_enabled": cfg.sidecar.enabled,
                    "server": format!("http://{}:{}/mcp", cfg.server.host, cfg.server.port)
                }))?
            );
        }

        Commands::Serve { host, port } => {
            let mut cfg = KbConfig::load_or_default(&cli.vault)?;
            if let Some(h) = host {
                cfg.server.host = h;
            }
            if let Some(p) = port {
                cfg.server.port = p;
            }
            let mut lock = DaemonLock::acquire(&cfg, "serve")?;
            let engine = BrainEngine::open_async(cfg.clone(), cli.offline_embedder).await?;
            let _watcher = engine.spawn_background_services()?;

            let ct = CancellationToken::new();
            let http_cfg = HttpServerConfig::from_kb_config(&cfg).with_cancellation_token(ct);
            let running = spawn_http_server(engine.clone(), http_cfg).await?;
            lock.set_http_endpoint(running.addr)?;

            tracing::info!(
                mcp_url = %running.mcp_url(),
                base_url = %running.base_url(),
                "kb serve daemon ready"
            );

            wait_for_shutdown_signal().await;
            tracing::info!("shutdown signal received; stopping kb serve daemon cleanly");
            engine.shutdown();
            running.shutdown().await?;
        }

        Commands::Stdio { proxy_url, pipes } => {
            if let Some(url) = proxy_url {
                serve_stdio_proxy(&url).await?;
            } else {
                let cfg = KbConfig::load_or_default(&cli.vault)?;
                if let DaemonProbe::ActiveHttpDaemon { base_url, .. } =
                    daemon_proxy::probe_active_daemon(&cfg).await?
                {
                    tracing::info!(
                        base_url = %base_url,
                        "detected active kb serve daemon; forwarding stdio via HTTP proxy"
                    );
                    serve_stdio_proxy(&base_url).await?;
                } else {
                    let _lock = DaemonLock::acquire(&cfg, "stdio")?;
                    let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
                    if pipes {
                        serve_stdio_pipes(engine).await?;
                    } else {
                        serve_stdio(engine).await?;
                    }
                }
            }
        }

        Commands::Reindex => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let _lock = DaemonLock::acquire(&cfg, "reindex")?;
            let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
            let summary = engine.reindex_all().await?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }

        Commands::Compact => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let _lock = DaemonLock::acquire(&cfg, "compact")?;
            let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
            let report = engine.compact().await?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }

        Commands::Promote {
            proposed_path,
            target_wiki_path,
        } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let _lock = DaemonLock::acquire(&cfg, "promote")?;
            let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
            let (outcome, rewritten) = engine
                .promote_proposal(&proposed_path, &target_wiki_path)
                .await?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "promoted": true,
                    "outcome": outcome,
                    "wikilinks_rewritten": rewritten
                }))?
            );
        }

        Commands::Query {
            query,
            mode,
            max_hops,
            limit,
            token_budget,
            trust_filter,
            as_of,
            domain,
            scope,
            library,
            version_range,
            doc_types,
            authority_min,
            tags,
            local_only,
            include_proposed,
        } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let parsed_mode = parse_query_mode(&mode)?;
            let req = QueryRequest {
                query,
                mode: parsed_mode,
                max_hops,
                limit,
                token_budget,
                trust_filter,
                as_of,
                domain,
                scope,
                library,
                version_range,
                doc_types,
                authority_min,
                tags,
                local_only,
                include_proposed,
                ..Default::default()
            };
            match daemon_proxy::try_proxy_read_only(&cfg, &DaemonProxyRequest::Query(req.clone()))
                .await?
            {
                ProxyAttempt::Proxied(val) => {
                    println!("{}", serde_json::to_string_pretty(&val)?);
                }
                ProxyAttempt::FallbackDirect => {
                    let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
                    let resp = engine.kb_query(&req, CallerContext::LocalCli).await?;
                    println!("{}", serde_json::to_string_pretty(&resp)?);
                }
            }
        }

        Commands::Read {
            target,
            view,
            section,
            line_start,
            line_end,
        } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let parsed_view = parse_read_view(&view)?;
            let req = ReadRequest {
                target,
                view: parsed_view,
                section,
                line_start,
                line_end,
            };
            match daemon_proxy::try_proxy_read_only(&cfg, &DaemonProxyRequest::Read(req.clone()))
                .await?
            {
                ProxyAttempt::Proxied(val) => {
                    println!("{}", serde_json::to_string_pretty(&val)?);
                }
                ProxyAttempt::FallbackDirect => {
                    let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
                    let resp = engine.kb_read_local(&req)?;
                    println!("{}", serde_json::to_string_pretty(&resp)?);
                }
            }
        }

        Commands::Graph {
            seed_ids,
            direction,
            edge_types,
            hops,
            as_of,
        } => {
            if !matches!(direction.as_str(), "out" | "in" | "both") {
                anyhow::bail!("unsupported --direction `{direction}`: expected out | in | both");
            }
            if !(1..=2).contains(&hops) {
                anyhow::bail!("--hops must be 1 or 2 (got {hops})");
            }
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
            let resp = engine.kb_graph(&GraphRequest {
                seed_ids,
                direction,
                edge_types,
                hops,
                as_of,
            })?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }

        Commands::Write {
            action,
            path,
            content,
            section,
            if_match_hash,
            title,
            doc_type,
            status,
            privacy,
            tags,
            valid_from,
            valid_until,
            domain,
            scope,
            library,
            version_range,
            source_url,
        } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let _lock = DaemonLock::acquire(&cfg, "write")?;
            let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
            let resp = engine
                .kb_write(
                    &WriteRequest {
                        action,
                        path,
                        content,
                        section,
                        if_match_hash,
                        unset_fields: vec![],
                        title,
                        doc_type,
                        status,
                        trust_tier: None,
                        pinned: None,
                        privacy,
                        tags,
                        valid_from,
                        valid_until,
                        supersedes: None,
                        depends_on: None,
                        domain,
                        scope,
                        library,
                        version_range,
                        source_url,
                    },
                    false, // Human CLI invocation
                )
                .await?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }

        Commands::Ingest {
            source_kind,
            target_name,
            source_path,
            content,
            source_url,
            title,
            privacy,
            tags,
            domain,
            scope,
            library,
            version_range,
        } => {
            let normalized_kind = normalize_ingest_source_kind(&source_kind)?;
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let _lock = DaemonLock::acquire(&cfg, "ingest")?;
            let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
            let resp = engine
                .kb_ingest(
                    &IngestRequest {
                        source_kind: normalized_kind,
                        target_name,
                        content,
                        source_path,
                        source_url,
                        title,
                        privacy,
                        tags,
                        domain,
                        scope,
                        library,
                        version_range,
                    },
                    false, // Human CLI invocation
                )
                .await?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }

        Commands::Sidecar { action } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let client = SidecarClient::new(
                cfg.sidecar.clone(),
                cfg.policy.clone(),
                cfg.vault_root.clone(),
            )?;
            match action {
                SidecarCommands::Status => {
                    let socket_exists = client.socket_path().exists();
                    let health = client.clone().with_auto_spawn(false).health().await.ok();
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "enabled": cfg.sidecar.enabled,
                            "socket_path": client.socket_path(),
                            "socket_exists": socket_exists,
                            "running": health.is_some(),
                            "idle_timeout_secs": cfg.sidecar.idle_timeout_secs,
                            "uv_path": cfg.sidecar.uv_path,
                            "health": health,
                        }))?
                    );
                }
                SidecarCommands::Health { no_spawn } => {
                    let allow_spawn = cfg.sidecar.enabled && !no_spawn;
                    let health = client.with_auto_spawn(allow_spawn).health().await?;
                    println!("{}", serde_json::to_string_pretty(&health)?);
                }
                SidecarCommands::Stop => {
                    let resp = client.with_auto_spawn(false).shutdown().await?;
                    println!("{}", serde_json::to_string_pretty(&resp)?);
                }
                SidecarCommands::Evict => {
                    let resp = client.with_auto_spawn(false).evict_models().await?;
                    println!("{}", serde_json::to_string_pretty(&resp)?);
                }
            }
        }

        Commands::Status => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            match daemon_proxy::try_proxy_read_only(&cfg, &DaemonProxyRequest::Status).await? {
                ProxyAttempt::Proxied(val) => {
                    println!("{}", serde_json::to_string_pretty(&val)?);
                }
                ProxyAttempt::FallbackDirect => {
                    let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
                    let res = engine
                        .kb_admin(&AdminRequest {
                            action: "status".into(),
                            job_id: None,
                            as_of: None,
                        })
                        .await?;
                    println!("{}", serde_json::to_string_pretty(&res)?);
                }
            }
        }

        Commands::Health => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            if let DaemonProbe::ActiveHttpDaemon {
                base_url, token, ..
            } = daemon_proxy::probe_active_daemon(&cfg).await?
            {
                let client = DaemonProxyClient::new(&base_url, token)?;
                let health = client.health().await?;
                println!("{}", serde_json::to_string_pretty(&health)?);
            } else {
                let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
                let res = engine
                    .kb_admin(&AdminRequest {
                        action: "health".into(),
                        job_id: None,
                        as_of: None,
                    })
                    .await?;
                println!("{}", serde_json::to_string_pretty(&res)?);
            }
        }

        Commands::Spend {
            clear_billing_paused,
        } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            if !clear_billing_paused
                && let ProxyAttempt::Proxied(val) =
                    daemon_proxy::try_proxy_read_only(&cfg, &DaemonProxyRequest::Spend).await?
            {
                println!("{}", serde_json::to_string_pretty(&val)?);
                return Ok(());
            }
            let _lock = if clear_billing_paused {
                Some(DaemonLock::acquire(&cfg, "spend --clear-billing-paused")?)
            } else {
                None
            };
            let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
            let action = if clear_billing_paused {
                "clear_billing_paused"
            } else {
                "spend"
            };
            let res = engine
                .kb_admin(&AdminRequest {
                    action: action.into(),
                    job_id: None,
                    as_of: None,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }

        Commands::Conflicts { as_of } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            match daemon_proxy::try_proxy_read_only(
                &cfg,
                &DaemonProxyRequest::Conflicts {
                    as_of: as_of.clone(),
                },
            )
            .await?
            {
                ProxyAttempt::Proxied(val) => {
                    println!("{}", serde_json::to_string_pretty(&val)?);
                }
                ProxyAttempt::FallbackDirect => {
                    let engine = BrainEngine::open_async(cfg, cli.offline_embedder).await?;
                    let res = engine
                        .kb_admin(&AdminRequest {
                            action: "conflicts".into(),
                            job_id: None,
                            as_of,
                        })
                        .await?;
                    println!("{}", serde_json::to_string_pretty(&res)?);
                }
            }
        }

        Commands::VerifyPolicy => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let report = cfg.verify_policy_report();
            println!("{}", serde_json::to_string_pretty(&report)?);
            if !report.passed {
                std::process::exit(2);
            }
        }

        Commands::Bench {
            check_host,
            regression,
            rerank_ab,
            live_rerank,
            scale_100k,
            chunks,
            queries,
            dim,
        } => {
            let run_default = !check_host && !regression && !rerank_ab && !scale_100k;
            let cfg = bench::ensure_vault_config(&cli.vault)?;
            let mut out = serde_json::Map::new();
            if run_default || check_host {
                out.insert(
                    "host_check".to_string(),
                    serde_json::to_value(bench::run_host_check(&cfg))?,
                );
            }
            if run_default || regression {
                out.insert(
                    "storage_graph_regression".to_string(),
                    serde_json::to_value(bench::run_storage_and_graph_regression().await?)?,
                );
            }
            if run_default || rerank_ab {
                out.insert(
                    "rerank_ab_30q".to_string(),
                    serde_json::to_value(
                        bench::run_rerank_ab_golden_set(&cfg, live_rerank).await?,
                    )?,
                );
            }
            if scale_100k {
                out.insert(
                    "scale_100k".to_string(),
                    serde_json::to_value(
                        bench::run_scale_latency_bench(chunks, queries, dim).await?,
                    )?,
                );
            }
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::Value::Object(out))?
            );
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ingest_source_kind_normalization_accepts_phase1_formats() {
        assert_eq!(
            normalize_ingest_source_kind("local_markdown").unwrap(),
            "local_file"
        );
        assert_eq!(
            normalize_ingest_source_kind("local_file").unwrap(),
            "local_file"
        );
        for kind in [
            "pdf_doc",
            "office_doc",
            "web_url",
            "llms_txt",
            "web_clip",
            "pdf_text",
        ] {
            assert_eq!(normalize_ingest_source_kind(kind).unwrap(), kind);
        }
        assert!(normalize_ingest_source_kind("repo_snapshot").is_err());
    }

    #[test]
    fn read_view_parser_supports_phase1_aliases() {
        assert_eq!(parse_read_view("section").unwrap(), ReadView::Snippet);
        assert_eq!(parse_read_view("lines").unwrap(), ReadView::Snippet);
        assert_eq!(parse_read_view("outline").unwrap(), ReadView::Toc);
        assert_eq!(parse_read_view("full").unwrap(), ReadView::Full);
        assert!(parse_read_view("bogus").is_err());
    }
}
