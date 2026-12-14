//! Lazy-loading, idle-evicting, memory-pressure-aware model holder for Tier A Candle models.
//!
//! Guarantees:
//! - Zero model weights loaded at daemon startup (`is_loaded() == false` -> ~15–25 MiB parked RSS).
//! - Single-flight async cold loading (`load_gate`) prevents thundering-herd duplicate loads.
//! - Automatic drop after `idle_eviction` (default 120s) when `active_ops == 0`, never evicting
//!   mid-inference.
//! - Explicit `evict_now()`, `evict_if_idle()`, background Tokio idle reaper, and macOS VM
//!   memory-pressure drop hook (`kern.memorystatus_vm_pressure_level`).

use std::ops::Deref;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use kb_core::{KbError, KbResult};
use parking_lot::RwLock;
use tokio::sync::Mutex as AsyncMutex;
use tokio_util::sync::CancellationToken;

/// System memory pressure classification (mapped from macOS `kern.memorystatus_vm_pressure_level`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPressureLevel {
    Normal,
    Warning,
    Critical,
}

/// Query current macOS VM memory pressure level via `sysctlbyname("kern.memorystatus_vm_pressure_level")`.
///
/// XNU defines `NOTE_VM_PRESSURE_NORMAL = 1`, `NOTE_VM_PRESSURE_WARNING = 2`,
/// `NOTE_VM_PRESSURE_CRITICAL = 4`. Returns [`MemoryPressureLevel::Normal`] on non-macOS platforms
/// or if the sysctl cannot be read.
#[cfg(target_os = "macos")]
pub fn current_system_memory_pressure() -> MemoryPressureLevel {
    let mut level: libc::c_int = 1;
    let mut size: libc::size_t = std::mem::size_of::<libc::c_int>();
    let name = c"kern.memorystatus_vm_pressure_level";
    // SAFETY: `name` is a valid NUL-terminated C string; `level` and `size` point to valid
    // stack storage matching `size`. No pointers are retained after `sysctlbyname` returns.
    let rc = unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            (&mut level as *mut libc::c_int).cast::<libc::c_void>(),
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return MemoryPressureLevel::Normal;
    }
    if level >= 4 {
        MemoryPressureLevel::Critical
    } else if level >= 2 {
        MemoryPressureLevel::Warning
    } else {
        MemoryPressureLevel::Normal
    }
}

#[cfg(not(target_os = "macos"))]
pub fn current_system_memory_pressure() -> MemoryPressureLevel {
    MemoryPressureLevel::Normal
}

struct IdleSlotInner<T: ?Sized> {
    name: String,
    slot: RwLock<Option<Arc<T>>>,
    load_gate: AsyncMutex<()>,
    origin: Instant,
    /// Monotonic milliseconds since `origin` when the model was last acquired or released.
    last_used_ms: AtomicU64,
    /// Idle eviction timeout in milliseconds (`0` disables timed auto-eviction).
    idle_eviction_ms: AtomicU64,
    /// Number of currently executing inference calls holding an [`ActiveModelGuard`].
    active_ops: AtomicUsize,
    load_count: AtomicU64,
    eviction_count: AtomicU64,
    memory_pressure_evictions: AtomicU64,
    pressure_observed: AtomicBool,
}

/// RAII guard pinning a loaded model for the duration of one inference call while preventing
/// timed idle eviction mid-inference and refreshing `last_used_ms` on drop.
pub struct ActiveModelGuard<T: ?Sized> {
    inner: Arc<IdleSlotInner<T>>,
    model: Arc<T>,
}

impl<T: ?Sized> ActiveModelGuard<T> {
    pub fn model(&self) -> &Arc<T> {
        &self.model
    }
}

impl<T: ?Sized> Deref for ActiveModelGuard<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

impl<T: ?Sized> Drop for ActiveModelGuard<T> {
    fn drop(&mut self) {
        self.inner.touch_now();
        self.inner.active_ops.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Cloneable handle to a lazy-loaded, idle-evicting model slot.
pub struct IdleModelSlot<T: ?Sized + Send + Sync + 'static> {
    inner: Arc<IdleSlotInner<T>>,
}

impl<T: ?Sized + Send + Sync + 'static> Clone for IdleModelSlot<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T: ?Sized> IdleSlotInner<T> {
    fn now_ms(&self) -> u64 {
        let ms = self.origin.elapsed().as_millis();
        u64::try_from(ms).unwrap_or(u64::MAX).max(1)
    }

    fn touch_now(&self) {
        self.last_used_ms.store(self.now_ms(), Ordering::Release);
    }
}

impl<T: ?Sized + Send + Sync + 'static> IdleModelSlot<T> {
    pub fn new(name: impl Into<String>, idle_eviction: Duration) -> Self {
        let ms = u64::try_from(idle_eviction.as_millis()).unwrap_or(u64::MAX);
        Self {
            inner: Arc::new(IdleSlotInner {
                name: name.into(),
                slot: RwLock::new(None),
                load_gate: AsyncMutex::new(()),
                origin: Instant::now(),
                last_used_ms: AtomicU64::new(0),
                idle_eviction_ms: AtomicU64::new(ms),
                active_ops: AtomicUsize::new(0),
                load_count: AtomicU64::new(0),
                eviction_count: AtomicU64::new(0),
                memory_pressure_evictions: AtomicU64::new(0),
                pressure_observed: AtomicBool::new(false),
            }),
        }
    }

    /// True if model weights are currently resident in memory.
    pub fn is_loaded(&self) -> bool {
        self.inner.slot.read().is_some()
    }

    /// Number of cold loads performed over this slot's lifetime.
    pub fn load_count(&self) -> u64 {
        self.inner.load_count.load(Ordering::Acquire)
    }

    /// Number of evictions (idle, explicit, or memory-pressure) that dropped resident weights.
    pub fn eviction_count(&self) -> u64 {
        self.inner.eviction_count.load(Ordering::Acquire)
    }

    /// Number of evictions triggered specifically by memory pressure.
    pub fn memory_pressure_evictions(&self) -> u64 {
        self.inner.memory_pressure_evictions.load(Ordering::Acquire)
    }

    /// Configured idle-eviction duration (`Duration::ZERO` disables timed eviction).
    pub fn idle_eviction(&self) -> Duration {
        Duration::from_millis(self.inner.idle_eviction_ms.load(Ordering::Acquire))
    }

    /// Update the idle-eviction timeout dynamically.
    pub fn set_idle_eviction(&self, timeout: Duration) {
        let ms = u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX);
        self.inner.idle_eviction_ms.store(ms, Ordering::Release);
    }

    /// Elapsed duration since the model was last used, or `None` if not loaded.
    pub fn idle_elapsed(&self) -> Option<Duration> {
        if !self.is_loaded() {
            return None;
        }
        let last = self.inner.last_used_ms.load(Ordering::Acquire);
        if last == 0 {
            return Some(Duration::ZERO);
        }
        let now = self.inner.now_ms();
        Some(Duration::from_millis(now.saturating_sub(last)))
    }

    /// Acquire the loaded model, lazily running `loader` on a blocking worker thread if absent.
    pub async fn get_or_load<F>(&self, loader: F) -> KbResult<ActiveModelGuard<T>>
    where
        F: FnOnce() -> KbResult<Arc<T>> + Send + 'static,
    {
        // Fast path: already loaded.
        if let Some(model) = self.try_acquire_loaded() {
            return Ok(model);
        }

        // Single-flight cold load.
        let _gate = self.inner.load_gate.lock().await;
        if let Some(model) = self.try_acquire_loaded() {
            return Ok(model);
        }

        let loaded = tokio::task::spawn_blocking(loader)
            .await
            .map_err(|e| KbError::Internal(format!("model loader task panicked: {e}")))??;

        let mut guard = self.inner.slot.write();
        self.inner.active_ops.fetch_add(1, Ordering::AcqRel);
        self.inner.touch_now();
        self.inner.load_count.fetch_add(1, Ordering::AcqRel);
        *guard = Some(Arc::clone(&loaded));
        drop(guard);

        Ok(ActiveModelGuard {
            inner: Arc::clone(&self.inner),
            model: loaded,
        })
    }

    fn try_acquire_loaded(&self) -> Option<ActiveModelGuard<T>> {
        let guard = self.inner.slot.read();
        let model = guard.as_ref().map(Arc::clone)?;
        self.inner.active_ops.fetch_add(1, Ordering::AcqRel);
        self.inner.touch_now();
        drop(guard);
        Some(ActiveModelGuard {
            inner: Arc::clone(&self.inner),
            model,
        })
    }

    /// Evict the resident model if `active_ops == 0` and idle duration `>= idle_eviction`.
    /// Returns `true` if a resident model was dropped.
    pub fn evict_if_idle(&self) -> bool {
        let timeout_ms = self.inner.idle_eviction_ms.load(Ordering::Acquire);
        if timeout_ms == 0 {
            return false;
        }
        if self.inner.active_ops.load(Ordering::Acquire) > 0 {
            return false;
        }
        let last = self.inner.last_used_ms.load(Ordering::Acquire);
        if last == 0 {
            return false;
        }
        let elapsed = self.inner.now_ms().saturating_sub(last);
        if elapsed < timeout_ms {
            return false;
        }

        let mut guard = self.inner.slot.write();
        if self.inner.active_ops.load(Ordering::Acquire) > 0 {
            return false;
        }
        let last_recheck = self.inner.last_used_ms.load(Ordering::Acquire);
        if self.inner.now_ms().saturating_sub(last_recheck) < timeout_ms {
            return false;
        }
        if let Some(dropped) = guard.take() {
            drop(guard);
            drop(dropped);
            self.inner.last_used_ms.store(0, Ordering::Release);
            self.inner.eviction_count.fetch_add(1, Ordering::AcqRel);
            tracing::info!(
                model = %self.inner.name,
                idle_ms = elapsed,
                "evicted idle Tier A model weights to reclaim RAM"
            );
            true
        } else {
            false
        }
    }

    /// Immediately drop the slot's reference to any resident model weights.
    /// Returns `true` if a loaded model was evicted.
    pub fn evict_now(&self) -> bool {
        let dropped = self.inner.slot.write().take();
        if let Some(model) = dropped {
            drop(model);
            self.inner.last_used_ms.store(0, Ordering::Release);
            self.inner.eviction_count.fetch_add(1, Ordering::AcqRel);
            tracing::info!(
                model = %self.inner.name,
                "evicted Tier A model weights immediately"
            );
            true
        } else {
            false
        }
    }

    /// macOS / daemon memory-pressure drop hook: immediately drops resident weights and records
    /// a memory-pressure eviction so parked RSS returns to baseline (`<= 25 MiB`).
    pub fn on_memory_pressure(&self) -> bool {
        self.inner.pressure_observed.store(true, Ordering::Release);
        let evicted = self.evict_now();
        if evicted {
            self.inner
                .memory_pressure_evictions
                .fetch_add(1, Ordering::AcqRel);
            tracing::warn!(
                model = %self.inner.name,
                "dropped resident model weights under system memory pressure"
            );
        }
        evicted
    }

    /// Poll macOS VM memory pressure and evict under Warning (when no inference is in-flight)
    /// or immediately under Critical pressure.
    pub fn check_system_memory_pressure(&self) -> bool {
        match current_system_memory_pressure() {
            MemoryPressureLevel::Normal => {
                self.inner.pressure_observed.store(false, Ordering::Release);
                false
            }
            MemoryPressureLevel::Warning => {
                if self.inner.active_ops.load(Ordering::Acquire) == 0 && self.is_loaded() {
                    self.on_memory_pressure()
                } else {
                    false
                }
            }
            MemoryPressureLevel::Critical => {
                if self.is_loaded() {
                    self.on_memory_pressure()
                } else {
                    false
                }
            }
        }
    }

    /// Spawn a background Tokio reaper task that periodically calls [`Self::evict_if_idle`]
    /// and [`Self::check_system_memory_pressure`] until `cancel` is triggered.
    pub fn spawn_idle_reaper(&self, cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
        let slot = self.clone();
        tokio::spawn(async move {
            loop {
                let timeout = slot.idle_eviction();
                let poll = if timeout.is_zero() {
                    Duration::from_secs(5)
                } else {
                    (timeout / 4).clamp(Duration::from_millis(10), Duration::from_secs(5))
                };
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    _ = tokio::time::sleep(poll) => {
                        slot.evict_if_idle();
                        slot.check_system_memory_pressure();
                    }
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DropTracker {
        dropped: Arc<AtomicBool>,
    }

    impl Drop for DropTracker {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::SeqCst);
        }
    }

    #[tokio::test]
    async fn lazy_load_idle_evict_and_drop_weights() {
        let slot: IdleModelSlot<DropTracker> =
            IdleModelSlot::new("test-model", Duration::from_millis(50));
        assert!(!slot.is_loaded());
        assert_eq!(slot.load_count(), 0);

        let dropped = Arc::new(AtomicBool::new(false));
        let dropped_flag = Arc::clone(&dropped);
        {
            let _guard = slot
                .get_or_load(move || {
                    Ok(Arc::new(DropTracker {
                        dropped: dropped_flag,
                    }))
                })
                .await
                .unwrap();
            assert!(slot.is_loaded());
            // Cannot evict while an operation holds the guard
            tokio::time::sleep(Duration::from_millis(70)).await;
            assert!(!slot.evict_if_idle());
            assert!(slot.is_loaded());
        }

        // Guard dropped -> last_used refreshed, so immediate check does not evict yet
        assert!(!slot.evict_if_idle());
        assert!(slot.is_loaded());

        // Wait past 50ms idle eviction window -> drops weights cleanly
        tokio::time::sleep(Duration::from_millis(70)).await;
        assert!(slot.evict_if_idle());
        assert!(!slot.is_loaded());
        assert!(dropped.load(Ordering::SeqCst));
        assert_eq!(slot.load_count(), 1);
        assert_eq!(slot.eviction_count(), 1);
    }

    #[tokio::test]
    async fn background_reaper_and_memory_pressure_evict_weights() {
        let slot: IdleModelSlot<DropTracker> =
            IdleModelSlot::new("reaper-test", Duration::from_millis(50));
        let cancel = CancellationToken::new();
        let handle = slot.spawn_idle_reaper(cancel.clone());

        let dropped1 = Arc::new(AtomicBool::new(false));
        let d1 = Arc::clone(&dropped1);
        {
            let _g = slot
                .get_or_load(move || Ok(Arc::new(DropTracker { dropped: d1 })))
                .await
                .unwrap();
            assert!(slot.is_loaded());
        }

        // Wait for background reaper to evict automatically (via idle timeout or host VM pressure)
        let deadline = Instant::now() + Duration::from_secs(2);
        while slot.is_loaded() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(
            !slot.is_loaded(),
            "background reaper should evict idle slot"
        );
        assert!(dropped1.load(Ordering::SeqCst));

        // Stop reaper before testing explicit memory-pressure hook deterministically
        cancel.cancel();
        let _ = handle.await;

        // Reload and test immediate memory pressure drop hook
        let before_mp = slot.memory_pressure_evictions();
        let dropped2 = Arc::new(AtomicBool::new(false));
        let d2 = Arc::clone(&dropped2);
        {
            let _g = slot
                .get_or_load(move || Ok(Arc::new(DropTracker { dropped: d2 })))
                .await
                .unwrap();
            assert!(slot.is_loaded());
        }
        assert!(slot.on_memory_pressure());
        assert!(!slot.is_loaded());
        assert!(dropped2.load(Ordering::SeqCst));
        assert_eq!(slot.memory_pressure_evictions(), before_mp + 1);
    }

    #[tokio::test]
    async fn concurrent_cold_loads_deduplicate_to_single_factory_call() {
        let slot: IdleModelSlot<usize> =
            IdleModelSlot::new("single-flight", Duration::from_secs(60));
        let loads = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let s = slot.clone();
            let l = Arc::clone(&loads);
            handles.push(tokio::spawn(async move {
                let guard = s
                    .get_or_load(move || {
                        std::thread::sleep(Duration::from_millis(30));
                        let n = l.fetch_add(1, Ordering::SeqCst) + 1;
                        Ok(Arc::new(n))
                    })
                    .await
                    .unwrap();
                *guard
            }));
        }
        let mut results = Vec::new();
        for h in handles {
            results.push(h.await.unwrap());
        }
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(slot.load_count(), 1);
        assert!(results.into_iter().all(|v| v == 1));
    }
}
