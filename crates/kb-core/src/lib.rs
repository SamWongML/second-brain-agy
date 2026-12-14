pub mod blake3;
pub mod config;
pub mod error;
pub mod frontmatter;
pub mod markdown;
pub mod privacy;
pub mod spend;
pub mod telemetry;
pub mod tokens;
pub mod types;

pub use blake3::{Blake3Hasher, blake3_bytes, blake3_hex};
pub use config::{
    CloudConfig, EmbedderConfig, KbConfig, LocalRerankerConfig, LocalRerankerProvider,
    PolicyConfig, PolicyVerificationReport, ServerConfig, StorageConfig, WriterConfig,
    is_banned_fp16_model, is_valid_keychain_service_name, lookup_macos_keychain_secret,
    resolve_cloud_api_key, resolve_cloud_api_key_fast,
};
pub use error::{KbError, KbResult};
pub use frontmatter::{
    FlatYamlValue, parse_frontmatter, patch_frontmatter_lossless, render_frontmatter,
    split_frontmatter,
};
pub use markdown::{
    AUTO_FENCE_END, AUTO_FENCE_START, ParsedMarkdown, extract_section, parse_atx_heading,
    parse_markdown, patch_auto_fence, patch_section, rewrite_wikilinks_safe,
};
pub use privacy::{
    DEFAULT_LOCAL_ONLY_IGNORE_CONTENT, DEFAULT_LOCAL_ONLY_PATTERNS, LocalOnlyPrivacyFence,
};
pub use spend::{SpendLedger, SpendStatus};
pub use telemetry::{QueryTelemetryEvent, TelemetryStore};
pub use tokens::{
    canonical_vault_rel_path, estimate_tokens, is_forbidden_config_or_override_path,
    is_markdown_path, is_repo_path, normalize_vault_path, pretokenize_code, resolve_vault_path,
    truncate_to_token_budget, validate_mcp_read_path, validate_mcp_write_path,
};
pub use types::*;
