//! Shared test-only helpers.
//!
//! Parallel tests run in one process, so a temp path keyed only by
//! `std::process::id()` (or a fixed name, or wall-clock seconds) collides
//! whenever two tests — or a test and a stale leftover from a previous
//! run — use the same name. That was the source of the parallel
//! tmp-path flakes in the full suite. Every test temp path must go
//! through [`unique_temp_path`], which mixes pid, a process-wide atomic
//! counter, and nanosecond time, so concurrent calls never collide.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

/// Unique path under the system temp dir for tests. `name` may carry an
/// extension (`"fixture.ckpt"`); uniqueness is inserted before it so
/// extension checks keep working. The path is not created.
pub(crate) fn unique_temp_path(name: &str) -> PathBuf {
    let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let (stem, extension) = match name.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() && !ext.is_empty() && !ext.contains('/') => {
            (stem, format!(".{ext}"))
        }
        _ => (name, String::new()),
    };
    std::env::temp_dir().join(format!(
        "{stem}-{}-{id}-{nanos}{extension}",
        std::process::id()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn unique_temp_paths_never_collide_in_parallel() {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                std::thread::spawn(|| {
                    (0..64)
                        .map(|_| unique_temp_path("keim-collision-fixture.ckpt"))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut seen = HashSet::new();
        for handle in handles {
            for path in handle.join().unwrap() {
                assert!(path.to_string_lossy().ends_with(".ckpt"));
                assert!(seen.insert(path), "duplicate temp path");
            }
        }
        assert_eq!(seen.len(), 8 * 64);
    }
}
