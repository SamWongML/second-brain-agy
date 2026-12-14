//! Shared internal privacy-fence and non-blocking API key resolution helpers for `kb-models`.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use kb_core::{
    LocalOnlyPrivacyFence, TierCConfig, lookup_macos_keychain_secret, resolve_voyage_api_key_fast,
};

pub(crate) fn infer_vault_root_from_ignore_path(path: &Path) -> Option<PathBuf> {
    let parent = path.parent()?;
    if parent.file_name().and_then(|n| n.to_str()) == Some(".kb") {
        let root = parent.parent()?;
        if root.as_os_str().is_empty() {
            Some(PathBuf::from("."))
        } else {
            Some(root.to_path_buf())
        }
    } else {
        None
    }
}

pub(crate) fn load_effective_privacy_fence<'a>(
    privacy_fence: &'a LocalOnlyPrivacyFence,
    privacy_fence_path: Option<&Path>,
    vault_root: Option<&Path>,
) -> Cow<'a, LocalOnlyPrivacyFence> {
    if let Some(path) = privacy_fence_path {
        let fallback_root = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let root = vault_root.unwrap_or(fallback_root);
        Cow::Owned(LocalOnlyPrivacyFence::load_for_vault(root, path))
    } else if let Some(root) = vault_root {
        Cow::Owned(privacy_fence.clone().with_vault_root(root))
    } else {
        Cow::Borrowed(privacy_fence)
    }
}

/// Resolve Voyage AI API key without blocking async executors: checks in-memory override and
/// environment variable first, only offloading macOS Keychain lookup to `spawn_blocking`.
pub(crate) async fn resolve_voyage_api_key_async(
    config: &TierCConfig,
    api_key_override: Option<&str>,
) -> Option<String> {
    if let Some(key) = resolve_voyage_api_key_fast(config, api_key_override) {
        return Some(key);
    }
    let service = config
        .api_key_keychain_service
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())?
        .to_string();
    tokio::task::spawn_blocking(move || lookup_macos_keychain_secret(&service))
        .await
        .ok()
        .flatten()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}
