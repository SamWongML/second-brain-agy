mod bench;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use clap::{Parser, Subcommand};
use kb_core::{CallerContext, KbConfig, QueryMode, ReadView};
use kb_engine::{
    AdminRequest, BrainEngine, IngestRequest, QueryRequest, ReadRequest, WriteRequest,
};
use kb_mcp::{HttpMcpServer, McpDispatcher, serve_stdio, serve_stdio_proxy};
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "kb",
    version,
    about = "Next-Generation Second Brain & Multi-Hop RAG Rust Daemon (Late-2026 SOTA)"
)]
struct Cli {
    /// Vault root directory (defaults to current directory or $KB_VAULT)
    #[arg(long, env = "KB_VAULT", default_value = ".")]
    vault: PathBuf,

    /// Use deterministic pure-Rust offline embedder instead of live Ollama MLX
    #[arg(long, env = "KB_OFFLINE_EMBEDDER", default_value_t = false)]
    offline_embedder: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize vault layout (raw/, wiki/, proposed/, kb.toml, _graph_overrides.yaml)
    Init,

    /// Run single-writer daemon + FSEvents watcher + 127.0.0.1 Dual-Era MCP Streamable HTTP server
    Serve {
        #[arg(long)]
        port: Option<u16>,
    },

    /// Run MCP over stdio (standalone or thin HTTP proxy via --proxy-url)
    Stdio {
        #[arg(long)]
        proxy_url: Option<String>,
    },

    /// Full reindex from canonical Markdown, AST chunking, BLAKE3 Merkle CDC, and _graph_overrides.yaml
    Reindex,

    /// Compact in-memory CSR DeltaOverlay and SQLite WAL (TRUNCATE)
    Compact,

    /// Human-only promotion from proposed/ to wiki/ (status: active + AST-safe wikilink rewrite)
    Promote {
        proposed_path: String,
        target_wiki_path: String,
    },

    /// Execute a multi-hop hybrid + CSR PPR query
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
        as_of: Option<String>,
        #[arg(long)]
        domain: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long)]
        library: Option<String>,
        #[arg(long)]
        version_range: Option<String>,
        #[arg(long, default_value_t = false)]
        local_only: bool,
        #[arg(long, default_value_t = false)]
        include_proposed: bool,
    },

    /// Read a vault path or kb:// URI and print content + blake3 hash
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

    /// Write/patch a Markdown note with Obsidian-safe 3-state protocol + CAS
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
        #[arg(long)]
        status: Option<String>,
        #[arg(long)]
        domain: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long)]
        library: Option<String>,
        #[arg(long)]
        version_range: Option<String>,
    },

    /// Ingest a local file, web clip, or PDF text into raw/
    Ingest {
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
        #[arg(long)]
        domain: Option<String>,
        #[arg(long)]
        scope: Option<String>,
        #[arg(long)]
        library: Option<String>,
        #[arg(long)]
        version_range: Option<String>,
    },

    /// Show daemon health, index stats, and graph counts
    Status,

    /// Show .kb/spend.sqlite monthly usage and circuit breaker status
    Spend {
        /// Clear a tripped HTTP 402 billing_paused circuit breaker after topping up Prepay funds
        #[arg(long, default_value_t = false)]
        clear_billing_paused: bool,
    },

    /// List deterministic temporal conflicts (superseded/deprecated/expired notes)
    Conflicts {
        #[arg(long)]
        as_of: Option<String>,
    },

    /// Run fail-closed policy, billing, FP16, and commercial-license verification
    VerifyPolicy,

    /// Run Phase-0 empirical verification & benchmark harness (host check, SQLite/CSR regression, 30-query A/B)
    Bench {
        #[arg(long, default_value_t = false)]
        check_host: bool,
        #[arg(long, default_value_t = false)]
        regression: bool,
        #[arg(long, default_value_t = false)]
        rerank_ab: bool,
    },
}

struct DaemonLock {
    _file: std::fs::File,
}

impl DaemonLock {
    fn acquire(cfg: &KbConfig, command: &str) -> Result<Self> {
        let kb_dir = cfg.kb_dir();
        std::fs::create_dir_all(&kb_dir)?;
        let lock_path = kb_dir.join("daemon.lock");
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;

        #[cfg(unix)]
        {
            use std::io::{Seek, SeekFrom, Write};
            use std::os::unix::io::AsRawFd;

            // SAFETY: `file` is a valid open file descriptor for the duration of this call.
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::WouldBlock
                    || err.raw_os_error() == Some(libc::EWOULDBLOCK)
                {
                    let holder_raw = std::fs::read_to_string(&lock_path).unwrap_or_default();
                    let holder_summary = holder_raw
                        .lines()
                        .map(str::trim)
                        .filter(|l| !l.is_empty())
                        .collect::<Vec<_>>()
                        .join(", ");
                    let holder_info = if holder_summary.is_empty() {
                        "unknown holder".to_string()
                    } else {
                        holder_summary
                    };
                    anyhow::bail!(
                        "vault lock `{}` is already held ({holder_info}); only one writer/daemon process may access this vault at a time. If `kb serve` is running, connect via `kb stdio --proxy-url http://{}:{}`",
                        lock_path.display(),
                        cfg.server.host,
                        cfg.server.port,
                    );
                }
                return Err(err.into());
            }

            file.set_len(0)?;
            file.seek(SeekFrom::Start(0))?;
            writeln!(file, "pid={}", std::process::id())?;
            writeln!(file, "command={command}")?;
            file.flush()?;
        }

        Ok(Self { _file: file })
    }
}

#[tokio::main]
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
                    "embedder_model": cfg.embedder.model,
                    "server": format!("http://{}:{}/mcp", cfg.server.host, cfg.server.port)
                }))?
            );
        }

        Commands::Serve { port } => {
            let mut cfg = KbConfig::load_or_default(&cli.vault)?;
            if let Some(p) = port {
                cfg.server.port = p;
            }
            let _lock = DaemonLock::acquire(&cfg, "serve")?;
            let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
            let _watcher = engine.spawn_background_services()?;
            let dispatcher = Arc::new(McpDispatcher::new(engine));
            let http = HttpMcpServer::new(dispatcher);
            http.listen_and_serve().await?;
        }

        Commands::Stdio { proxy_url } => {
            if let Some(url) = proxy_url {
                serve_stdio_proxy(&url).await?;
            } else {
                let cfg = KbConfig::load_or_default(&cli.vault)?;
                let _lock = DaemonLock::acquire(&cfg, "stdio")?;
                let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
                let dispatcher = Arc::new(McpDispatcher::new(engine));
                serve_stdio(dispatcher).await?;
            }
        }

        Commands::Reindex => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let _lock = DaemonLock::acquire(&cfg, "reindex")?;
            let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
            let summary = engine.reindex_all().await?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }

        Commands::Compact => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let _lock = DaemonLock::acquire(&cfg, "compact")?;
            let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
            let delta = engine.compact_sync()?;
            println!(
                "{}",
                serde_json::to_string_pretty(&serde_json::json!({
                    "compacted": true,
                    "delta_edges_compacted": delta
                }))?
            );
        }

        Commands::Promote {
            proposed_path,
            target_wiki_path,
        } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let _lock = DaemonLock::acquire(&cfg, "promote")?;
            let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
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
            as_of,
            domain,
            scope,
            library,
            version_range,
            local_only,
            include_proposed,
        } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
            let parsed_mode = match mode.as_str() {
                "auto" => QueryMode::Auto,
                "lexical" | "fast" => QueryMode::Lexical,
                "hybrid" => QueryMode::Hybrid,
                "tree" => QueryMode::Tree,
                other => anyhow::bail!(
                    "unsupported --mode `{other}`: expected auto | lexical | fast | hybrid | tree"
                ),
            };
            let resp = engine
                .kb_query(
                    &QueryRequest {
                        query,
                        mode: parsed_mode,
                        max_hops,
                        limit,
                        token_budget,
                        as_of,
                        domain,
                        scope,
                        library,
                        version_range,
                        local_only,
                        include_proposed,
                        ..Default::default()
                    },
                    CallerContext::LocalCli,
                )
                .await?;
            println!("{}", serde_json::to_string_pretty(&resp)?);
        }

        Commands::Read {
            target,
            view,
            section,
            line_start,
            line_end,
        } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
            let parsed_view = match view.as_str() {
                "snippet" => ReadView::Snippet,
                "toc" => ReadView::Toc,
                "full" => ReadView::Full,
                "frontmatter" => ReadView::Frontmatter,
                "claims" => ReadView::Claims,
                other => anyhow::bail!(
                    "unsupported --view `{other}`: expected snippet | toc | full | frontmatter | claims"
                ),
            };
            let resp = engine.kb_read_local(&ReadRequest {
                target,
                view: parsed_view,
                section,
                line_start,
                line_end,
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
            status,
            domain,
            scope,
            library,
            version_range,
        } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let _lock = DaemonLock::acquire(&cfg, "write")?;
            let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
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
                        doc_type: None,
                        status,
                        trust_tier: None,
                        pinned: None,
                        privacy: None,
                        tags: None,
                        valid_from: None,
                        valid_until: None,
                        supersedes: None,
                        depends_on: None,
                        domain,
                        scope,
                        library,
                        version_range,
                        source_url: None,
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
            domain,
            scope,
            library,
            version_range,
        } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let _lock = DaemonLock::acquire(&cfg, "ingest")?;
            let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
            let resp = engine
                .kb_ingest(
                    &IngestRequest {
                        source_kind,
                        target_name,
                        content,
                        source_path,
                        source_url,
                        title,
                        privacy,
                        tags: vec![],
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

        Commands::Status => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
            let res = engine
                .kb_admin(&AdminRequest {
                    action: "status".into(),
                    job_id: None,
                    as_of: None,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&res)?);
        }

        Commands::Spend {
            clear_billing_paused,
        } => {
            let cfg = KbConfig::load_or_default(&cli.vault)?;
            let _lock = if clear_billing_paused {
                Some(DaemonLock::acquire(&cfg, "spend --clear-billing-paused")?)
            } else {
                None
            };
            let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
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
            let engine = BrainEngine::open(cfg, cli.offline_embedder)?;
            let res = engine
                .kb_admin(&AdminRequest {
                    action: "conflicts".into(),
                    job_id: None,
                    as_of,
                })
                .await?;
            println!("{}", serde_json::to_string_pretty(&res)?);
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
        } => {
            let run_all = !check_host && !regression && !rerank_ab;
            let cfg = bench::ensure_vault_config(&cli.vault)?;
            let mut out = serde_json::Map::new();
            if run_all || check_host {
                out.insert(
                    "host_check".to_string(),
                    serde_json::to_value(bench::run_host_check(&cfg))?,
                );
            }
            if run_all || regression {
                out.insert(
                    "storage_graph_regression".to_string(),
                    serde_json::to_value(bench::run_storage_and_graph_regression()?)?,
                );
            }
            if run_all || rerank_ab {
                out.insert(
                    "rerank_ab_30q".to_string(),
                    serde_json::to_value(bench::run_rerank_ab_golden_set(&cfg).await?)?,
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
    use tempfile::TempDir;

    #[test]
    fn daemon_lock_blocks_second_exclusive_holder_and_releases_on_drop() {
        let dir = TempDir::new().unwrap();
        let cfg = BrainEngine::init_vault(dir.path()).unwrap();

        let first = DaemonLock::acquire(&cfg, "serve").expect("first lock should succeed");
        let second_err = match DaemonLock::acquire(&cfg, "reindex") {
            Ok(_) => panic!("second lock must fail while first lock is held"),
            Err(e) => e,
        };
        let msg = second_err.to_string();
        assert!(
            msg.contains("daemon.lock")
                && msg.contains(&format!("pid={}", std::process::id()))
                && msg.contains("--proxy-url"),
            "unexpected lock contention error message: {msg}"
        );

        drop(first);

        let third = DaemonLock::acquire(&cfg, "reindex")
            .expect("lock acquisition must succeed after first guard is dropped");
        drop(third);
    }
}
