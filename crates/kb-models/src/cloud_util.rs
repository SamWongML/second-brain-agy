//! Shared internal privacy-fence and non-blocking API key resolution helpers for `kb-models`.

use std::collections::HashMap;
use std::io::ErrorKind;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};
use std::time::SystemTime;

use arc_swap::{ArcSwap, Guard};
use kb_core::{
    LocalOnlyPrivacyFence, TierCConfig, lookup_macos_keychain_secret, resolve_voyage_api_key_fast,
};
use parking_lot::RwLock;

const MAX_PRIVACY_FENCE_CACHE_ENTRIES: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
enum FileFingerprint {
    Missing,
    Present {
        len: u64,
        modified: Option<SystemTime>,
        #[cfg(unix)]
        dev: u64,
        #[cfg(unix)]
        ino: u64,
        #[cfg(unix)]
        mode: u32,
        #[cfg(unix)]
        mtime: i64,
        #[cfg(unix)]
        mtime_nsec: i64,
        #[cfg(unix)]
        ctime: i64,
        #[cfg(unix)]
        ctime_nsec: i64,
    },
}

struct CachedFenceEntry {
    fingerprint: FileFingerprint,
    fence: Arc<LocalOnlyPrivacyFence>,
}

type FenceCacheKey = (PathBuf, PathBuf);

static PRIVACY_FENCE_CACHE: LazyLock<RwLock<HashMap<FenceCacheKey, CachedFenceEntry>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

#[cfg(test)]
static DISK_RELOAD_COUNTS: LazyLock<parking_lot::Mutex<HashMap<PathBuf, usize>>> =
    LazyLock::new(|| parking_lot::Mutex::new(HashMap::new()));

#[cfg(test)]
pub(crate) fn disk_reload_count(path: &Path) -> usize {
    DISK_RELOAD_COUNTS.lock().get(path).copied().unwrap_or(0)
}

/// Resolved privacy fence snapshot returned without unnecessary cloning or disk reads.
pub(crate) enum EffectivePrivacyFence<'a> {
    Shared(Guard<Arc<LocalOnlyPrivacyFence>>),
    Cached(Arc<LocalOnlyPrivacyFence>),
    Borrowed(&'a LocalOnlyPrivacyFence),
}

impl Deref for EffectivePrivacyFence<'_> {
    type Target = LocalOnlyPrivacyFence;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Shared(guard) => guard,
            Self::Cached(arc) => arc,
            Self::Borrowed(r) => r,
        }
    }
}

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

fn stat_fingerprint(path: &Path) -> Option<FileFingerprint> {
    match std::fs::metadata(path) {
        Ok(meta) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                Some(FileFingerprint::Present {
                    len: meta.len(),
                    modified: meta.modified().ok(),
                    dev: meta.dev(),
                    ino: meta.ino(),
                    mode: meta.mode(),
                    mtime: meta.mtime(),
                    mtime_nsec: meta.mtime_nsec(),
                    ctime: meta.ctime(),
                    ctime_nsec: meta.ctime_nsec(),
                })
            }
            #[cfg(not(unix))]
            {
                Some(FileFingerprint::Present {
                    len: meta.len(),
                    modified: meta.modified().ok(),
                })
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Some(FileFingerprint::Missing),
        Err(_) => None,
    }
}

fn load_from_disk_tracked(root: &Path, ignore_path: &Path) -> LocalOnlyPrivacyFence {
    #[cfg(test)]
    {
        let mut counts = DISK_RELOAD_COUNTS.lock();
        *counts.entry(ignore_path.to_path_buf()).or_insert(0) += 1;
    }
    LocalOnlyPrivacyFence::load_for_vault(root, ignore_path)
}

fn load_cached_vault_privacy_fence(root: &Path, ignore_path: &Path) -> Arc<LocalOnlyPrivacyFence> {
    let key = (ignore_path.to_path_buf(), root.to_path_buf());
    let Some(fp_before) = stat_fingerprint(ignore_path) else {
        // Unexpected metadata error (e.g. EACCES on `.kb/`): evict any stale cached entry
        // and fall through to fail-closed loading without caching.
        PRIVACY_FENCE_CACHE.write().remove(&key);
        return Arc::new(load_from_disk_tracked(root, ignore_path));
    };

    {
        let cache = PRIVACY_FENCE_CACHE.read();
        if let Some(entry) = cache.get(&key)
            && entry.fingerprint == fp_before
        {
            return Arc::clone(&entry.fence);
        }
    }

    let loaded = Arc::new(load_from_disk_tracked(root, ignore_path));
    let fp_after = stat_fingerprint(ignore_path);
    let mut cache = PRIVACY_FENCE_CACHE.write();
    if loaded.is_fail_closed_all() {
        // Never cache fail-closed error states so fixing syntax/permissions takes effect immediately.
        cache.remove(&key);
    } else if fp_after.as_ref() == Some(&fp_before) {
        if cache.len() >= MAX_PRIVACY_FENCE_CACHE_ENTRIES && !cache.contains_key(&key) {
            cache.clear();
        }
        cache.insert(
            key,
            CachedFenceEntry {
                fingerprint: fp_before,
                fence: Arc::clone(&loaded),
            },
        );
    }
    loaded
}

pub(crate) fn load_effective_privacy_fence<'a>(
    shared_privacy_fence: Option<&Arc<ArcSwap<LocalOnlyPrivacyFence>>>,
    privacy_fence: &'a LocalOnlyPrivacyFence,
    privacy_fence_path: Option<&Path>,
    vault_root: Option<&Path>,
) -> EffectivePrivacyFence<'a> {
    if let Some(shared) = shared_privacy_fence {
        return EffectivePrivacyFence::Shared(shared.load());
    }
    if let Some(path) = privacy_fence_path {
        let fallback_root = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let root = vault_root.unwrap_or(fallback_root);
        EffectivePrivacyFence::Cached(load_cached_vault_privacy_fence(root, path))
    } else if let Some(root) = vault_root {
        EffectivePrivacyFence::Cached(Arc::new(privacy_fence.clone().with_vault_root(root)))
    } else {
        EffectivePrivacyFence::Borrowed(privacy_fence)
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

#[cfg(test)]
mod tests {
    use tempfile::TempDir;

    use super::*;

    fn reload_count(path: &Path) -> usize {
        DISK_RELOAD_COUNTS.lock().get(path).copied().unwrap_or(0)
    }

    #[test]
    fn path_based_privacy_fence_caches_until_file_changes() {
        let dir = TempDir::new().unwrap();
        let ignore_path = dir.path().join(".kb").join("local_only.ignore");
        std::fs::create_dir_all(ignore_path.parent().unwrap()).unwrap();
        let fallback = LocalOnlyPrivacyFence::builtin_defaults();

        // Missing file is cached cleanly (only 1 load across repeated calls).
        let f0 =
            load_effective_privacy_fence(None, &fallback, Some(&ignore_path), Some(dir.path()));
        assert!(f0.is_local_only("secrets/key.md"));
        assert!(!f0.is_local_only("custom-secret/a.md"));
        assert_eq!(reload_count(&ignore_path), 1);

        for _ in 0..8 {
            let f =
                load_effective_privacy_fence(None, &fallback, Some(&ignore_path), Some(dir.path()));
            assert!(!f.is_local_only("custom-secret/a.md"));
        }
        assert_eq!(
            reload_count(&ignore_path),
            1,
            "missing ignore file should remain cached with zero additional reloads"
        );

        // Creating the file invalidates the Missing cache entry and loads once.
        std::fs::write(&ignore_path, "custom-secret/**\n").unwrap();
        let f1 =
            load_effective_privacy_fence(None, &fallback, Some(&ignore_path), Some(dir.path()));
        assert!(f1.is_local_only("custom-secret/a.md"));
        assert!(!f1.is_local_only("another-secret/b.md"));
        assert_eq!(reload_count(&ignore_path), 2);

        for _ in 0..10 {
            let f =
                load_effective_privacy_fence(None, &fallback, Some(&ignore_path), Some(dir.path()));
            assert!(f.is_local_only("custom-secret/a.md"));
        }
        assert_eq!(
            reload_count(&ignore_path),
            2,
            "unchanged ignore file should hit cache without re-reading disk or recompiling GlobSet"
        );

        // Updating file content (size/mtime change) invalidates cache immediately.
        std::fs::write(&ignore_path, "custom-secret/**\nanother-secret/**\n").unwrap();
        let f2 =
            load_effective_privacy_fence(None, &fallback, Some(&ignore_path), Some(dir.path()));
        assert!(f2.is_local_only("custom-secret/a.md"));
        assert!(f2.is_local_only("another-secret/b.md"));
        assert_eq!(reload_count(&ignore_path), 3);

        // Corrupt ignore file fails closed and is never cached stale.
        std::fs::write(&ignore_path, "[unclosed-glob\n").unwrap();
        let f3 =
            load_effective_privacy_fence(None, &fallback, Some(&ignore_path), Some(dir.path()));
        assert!(f3.is_fail_closed_all());
        assert!(f3.is_local_only("wiki/public.md"));
        assert_eq!(reload_count(&ignore_path), 4);

        // Fixing the corrupt file immediately recovers.
        std::fs::write(&ignore_path, "another-secret/**\n").unwrap();
        let f4 =
            load_effective_privacy_fence(None, &fallback, Some(&ignore_path), Some(dir.path()));
        assert!(!f4.is_fail_closed_all());
        assert!(!f4.is_local_only("wiki/public.md"));
        assert!(f4.is_local_only("another-secret/b.md"));
        assert_eq!(reload_count(&ignore_path), 5);
    }

    #[test]
    fn shared_arc_swap_fence_bypasses_disk_entirely() {
        let dir = TempDir::new().unwrap();
        let ignore_path = dir.path().join(".kb").join("local_only.ignore");
        std::fs::create_dir_all(ignore_path.parent().unwrap()).unwrap();
        // Deliberately write invalid glob on disk; shared ArcSwap must NOT read disk at all.
        std::fs::write(&ignore_path, "[unclosed-glob-never-read\n").unwrap();

        let shared = Arc::new(ArcSwap::from_pointee(
            LocalOnlyPrivacyFence::from_str_with_defaults("phase-a/**\n"),
        ));
        let fallback = LocalOnlyPrivacyFence::builtin_defaults();

        let f1 = load_effective_privacy_fence(
            Some(&shared),
            &fallback,
            Some(&ignore_path),
            Some(dir.path()),
        );
        assert!(!f1.is_fail_closed_all());
        assert!(f1.is_local_only("phase-a/doc.md"));
        assert!(!f1.is_local_only("phase-b/doc.md"));
        assert_eq!(
            reload_count(&ignore_path),
            0,
            "shared ArcSwap privacy fence must perform zero disk reads"
        );

        shared.store(Arc::new(LocalOnlyPrivacyFence::from_str_with_defaults(
            "phase-b/**\n",
        )));
        let f2 = load_effective_privacy_fence(
            Some(&shared),
            &fallback,
            Some(&ignore_path),
            Some(dir.path()),
        );
        assert!(!f2.is_local_only("phase-a/doc.md"));
        assert!(f2.is_local_only("phase-b/doc.md"));
        assert_eq!(reload_count(&ignore_path), 0);
    }
}
