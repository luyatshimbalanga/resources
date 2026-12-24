// SPDX-License-Identifier: GPL-3.0-or-later
use super::{AmdxdnaDrmGetInfo, DRM_AMDXDNA_GET_INFO, DRM_COMMAND_BASE, DRM_IOCTL_BASE, iowr};
use anyhow::{Result, ensure};
use std::{collections::HashMap, fs::File, os::fd::AsRawFd, path::Path, time::Instant};

// Linux uapi/drm/amdxdna_accel.h: AMDXDNA_QUERY_HW_CONTEXTS.
const QUERY_HW_CONTEXTS: u32 = 5;
#[repr(C)]
#[derive(Default, Clone, Copy)]
struct HardwareContext {
    id: u32,
    start_column: u32,
    columns: u32,
    pad: u32,
    pid: i64,
    submissions: u64,
    completions: u64,
    migrations: u64,
    preemptions: u64,
    errors: u64,
}
const _: () = assert!(size_of::<HardwareContext>() == 64);

fn contexts(path: &Path) -> Result<Vec<HardwareContext>> {
    let file = File::open(path)?;
    let mut rows = vec![HardwareContext::default(); 512];
    let capacity = size_of_val(rows.as_slice());
    let mut request = AmdxdnaDrmGetInfo {
        param: QUERY_HW_CONTEXTS,
        buffer_size: capacity as u32,
        buffer: rows.as_mut_ptr() as u64,
    };
    let code = iowr::<AmdxdnaDrmGetInfo>(DRM_IOCTL_BASE, DRM_COMMAND_BASE + DRM_AMDXDNA_GET_INFO);
    // SAFETY: request and the initialized, aligned vector remain valid for
    // this synchronous read. The kernel receives the exact byte capacity.
    if unsafe { libc::ioctl(file.as_raw_fd(), code, &mut request) } < 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    let bytes = request.buffer_size as usize;
    ensure!(
        bytes <= capacity && bytes.is_multiple_of(size_of::<HardwareContext>()),
        "invalid context array"
    );
    rows.truncate(bytes / size_of::<HardwareContext>());
    Ok(rows)
}

#[derive(Default, Debug)]
pub(super) struct Tracker {
    previous: Option<(Instant, HashMap<(i64, u32), u64>)>,
}

impl Tracker {
    pub(super) fn read(&mut self, path: &Path) -> Result<Option<f64>> {
        let rows = contexts(path).inspect_err(|_| self.previous = None)?;
        Ok(self.sample(Instant::now(), &rows))
    }

    fn sample(&mut self, now: Instant, rows: &[HardwareContext]) -> Option<f64> {
        let next: HashMap<_, _> = rows
            .iter()
            .filter(|r| r.pid > 0)
            .map(|r| ((r.pid, r.id), r.completions))
            .collect();
        let (then, prev) = self.previous.replace((now, next))?;
        let secs = now.checked_duration_since(then)?.as_secs_f64();
        if secs == 0.0 {
            return None;
        }
        // A new context has no baseline. Never turn its lifetime count into a spike.
        let delta: f64 = rows
            .iter()
            .filter_map(|r| r.completions.checked_sub(*prev.get(&(r.pid, r.id))?))
            .map(|d| d as f64)
            .sum();
        Some(delta / secs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    fn row(pid: i64, id: u32, completions: u64) -> HardwareContext {
        HardwareContext {
            pid,
            id,
            completions,
            ..Default::default()
        }
    }
    #[test]
    fn sums_contexts_and_scales_by_elapsed_time() {
        let mut t = Tracker::default();
        let a = Instant::now();
        assert_eq!(t.sample(a, &[row(1, 1, 7), row(1, 2, 2)]), None);
        assert_eq!(
            t.sample(
                a + Duration::from_millis(500),
                &[row(1, 1, 10), row(1, 2, 3)]
            ),
            Some(8.)
        );
    }
    #[test]
    fn handles_pid_reuse_context_churn_resets_and_idle() {
        let mut t = Tracker::default();
        let a = Instant::now();
        t.sample(a, &[row(1, 1, 7), row(2, 1, 900), row(3, 1, 30)]);
        assert_eq!(
            t.sample(
                a + Duration::from_secs(1),
                &[row(1, 1, 1), row(4, 1, 500), row(3, 1, 33)]
            ),
            Some(3.)
        );
        assert_eq!(t.sample(a + Duration::from_secs(2), &[]), Some(0.));
        assert_eq!(t.sample(a + Duration::from_secs(2), &[]), None);
    }
    #[test]
    fn missing_device_drops_baseline() {
        let mut t = Tracker::default();
        t.sample(Instant::now(), &[row(1, 1, 77)]);
        assert!(t.read(Path::new("/dev/null")).is_err());
        assert_eq!(t.sample(Instant::now(), &[row(1, 1, 90)]), None);
    }
}
