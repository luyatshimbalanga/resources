use std::collections::HashMap;
use std::ffi::CStr;
use std::mem::MaybeUninit;
use std::ops::ControlFlow;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

use log::trace;

use crate::gpu_usage::GpuIdentifier;
use crate::pci_slot::PciSlot;

use super::DrmUsageStats;
use super::parse::record_parsed_fdinfo;

/// Character device majors used by DRM (`/dev/dri`) and accel (`/dev/accel`).
pub(super) const DRM_CHAR_MAJOR: u32 = 226;
const ACCEL_CHAR_MAJOR: u32 = 261;

/// Buffer size for `getdents64` directory reads on `/proc/<pid>/fd`.
const DIRENT_BUF_SIZE: usize = 4096;
/// Prefix buffer for `readlinkat` on `/proc/<pid>/fd/<n>`.
const LINK_BUF_SIZE: usize = 256;
/// Typical kernel `fdinfo` files are a few hundred bytes to ~2 KiB.
const FDINFO_STACK_BUF_SIZE: usize = 4096;
/// Upper bound when falling back to heap allocation for unusually large `fdinfo` files.
const FDINFO_MAX_SIZE: usize = 256 * 1024;

/// Reusable scratch buffers shared across processes during one `/proc` scan so that
/// non-DRM processes allocate nothing on the heap and do not re-initialize large stack
/// buffers on every process.
pub struct FdinfoScratch {
    dirent_buf: [u8; DIRENT_BUF_SIZE],
    link_buf: [u8; LINK_BUF_SIZE],
    stack_buf: [u8; FDINFO_STACK_BUF_SIZE],
    overflow_buf: Vec<u8>,
    rdev_gpu_cache: HashMap<(u32, u32), GpuIdentifier>,
}

impl Default for FdinfoScratch {
    fn default() -> Self {
        Self {
            dirent_buf: [0u8; DIRENT_BUF_SIZE],
            link_buf: [0u8; LINK_BUF_SIZE],
            stack_buf: [0u8; FDINFO_STACK_BUF_SIZE],
            overflow_buf: Vec::new(),
            rdev_gpu_cache: HashMap::new(),
        }
    }
}

#[inline]
fn retry_eintr(mut op: impl FnMut() -> libc::c_int) -> libc::c_int {
    loop {
        let ret = op();
        if ret < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return ret;
    }
}

#[inline]
fn retry_eintr_isize(mut op: impl FnMut() -> isize) -> isize {
    loop {
        let ret = op();
        if ret < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return ret;
    }
}

fn open_dir_cstr(path: &CStr) -> Option<OwnedFd> {
    let fd = retry_eintr(|| {
        // SAFETY: `path` is a NUL-terminated C string.
        unsafe {
            libc::open(
                path.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        }
    });
    if fd < 0 {
        None
    } else {
        // SAFETY: `fd` is a newly opened, valid file descriptor.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }
}

#[cfg(test)]
fn open_dir_at(dir_fd: RawFd, name: &CStr) -> Option<OwnedFd> {
    let fd = retry_eintr(|| {
        // SAFETY: `dir_fd` is an open directory FD and `name` is a NUL-terminated C string.
        unsafe {
            libc::openat(
                dir_fd,
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        }
    });
    if fd < 0 {
        None
    } else {
        // SAFETY: `fd` is a newly opened, valid file descriptor.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }
}

/// Iterate entries of an open directory FD via `getdents64` using a caller-provided
/// buffer, avoiding glibc `fdopendir`'s 32 KiB per-process heap allocation.
fn for_each_dir_entry(
    dir_fd: RawFd,
    buf: &mut [u8; DIRENT_BUF_SIZE],
    mut f: impl FnMut(&CStr) -> ControlFlow<()>,
) {
    loop {
        let n = loop {
            // SAFETY: `dir_fd` is a valid open directory FD and `buf` is valid writable memory.
            let ret =
                unsafe { libc::syscall(libc::SYS_getdents64, dir_fd, buf.as_mut_ptr(), buf.len()) };
            if ret < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break ret;
        };
        if n <= 0 {
            break;
        }
        let n = n as usize;
        let mut offset = 0usize;
        // Linux `struct linux_dirent64` layout:
        // d_ino (u64, 0..8), d_off (i64, 8..16), d_reclen (u16, 16..18), d_type (u8, 18), d_name (19..)
        while offset + 19 < n {
            let reclen = u16::from_ne_bytes([buf[offset + 16], buf[offset + 17]]) as usize;
            if reclen < 20 || offset + reclen > n {
                break;
            }
            let name_region = &buf[offset + 19..offset + reclen];
            if let Ok(name) = CStr::from_bytes_until_nul(name_region)
                && f(name).is_break()
            {
                return;
            }
            offset += reclen;
        }
    }
}

/// Whether `mode` and device `major` describe a DRM or accel character device.
#[inline]
#[must_use]
fn is_drm_device(mode: u32, major: u32) -> bool {
    (mode & libc::S_IFMT) == libc::S_IFCHR && matches!(major, DRM_CHAR_MAJOR | ACCEL_CHAR_MAJOR)
}

/// Filter `/proc/<pid>/fd/<n>` symlink targets purely in memory before touching `fstatat`.
///
/// `readlinkat` on `/proc/<pid>/fd/<n>` resolves `d_path` strictly from kernel dcache
/// without invoking the target filesystem's `->getattr()`. Restricting `fstatat` to
/// `/dev/...` candidates prevents hangs on disconnected FUSE (`gvfsd-fuse`, `sshfs`),
/// 9p, or NFS mounts and skips sockets, pipes, anon_inodes, regular files, and common
/// non-DRM devices in a single syscall. Because `libdrm` and standard Linux container
/// runtimes expose DRM and accel device nodes under `/dev/...`, non-`/dev/` targets
/// (such as private `mknod` nodes outside `/dev`) are intentionally skipped rather than
/// falling back to opening `/proc/<pid>/fdinfo/<fd>` on every regular file FD each tick.
#[inline]
#[must_use]
fn should_stat_fd_target(target: &[u8]) -> bool {
    if !target.starts_with(b"/dev/") {
        return false;
    }
    if target.starts_with(b"/dev/shm/") || target.starts_with(b"/dev/pts/") {
        return false;
    }
    !matches!(
        target,
        b"/dev/null"
            | b"/dev/zero"
            | b"/dev/full"
            | b"/dev/urandom"
            | b"/dev/random"
            | b"/dev/tty"
            | b"/dev/ptmx"
    )
}

/// Classify an open FD entry relative to `/proc/<pid>/fd` without heap allocation,
/// returning `(rdev_major, rdev_minor)` for DRM/accel character devices.
fn classify_drm_fd(
    fd_dir_fd: RawFd,
    name: &CStr,
    link_buf: &mut [u8; LINK_BUF_SIZE],
) -> Option<(u32, u32)> {
    let link_len = retry_eintr_isize(|| {
        // SAFETY: `fd_dir_fd` is an open directory FD, `name` is NUL-terminated,
        // and `link_buf` is valid writable memory.
        unsafe {
            libc::readlinkat(
                fd_dir_fd,
                name.as_ptr(),
                link_buf.as_mut_ptr().cast::<libc::c_char>(),
                link_buf.len(),
            )
        }
    });
    if link_len <= 0 {
        return None;
    }
    let target = &link_buf[..link_len as usize];
    if !should_stat_fd_target(target) {
        return None;
    }

    let mut st: MaybeUninit<libc::stat> = MaybeUninit::uninit();
    let ret = retry_eintr(|| {
        // SAFETY: `fd_dir_fd` is an open directory FD, `name` is NUL-terminated,
        // and `st` points to writable `libc::stat` storage.
        unsafe { libc::fstatat(fd_dir_fd, name.as_ptr(), st.as_mut_ptr(), 0) }
    });
    if ret != 0 {
        return None;
    }

    // SAFETY: `fstatat` succeeded and initialized `st`.
    let st = unsafe { st.assume_init() };
    #[allow(clippy::unnecessary_cast)]
    let rdev = st.st_rdev as libc::dev_t;
    let major = libc::major(rdev);
    let minor = libc::minor(rdev);
    #[allow(clippy::unnecessary_cast)]
    let mode = st.st_mode as u32;
    is_drm_device(mode, major).then_some((major, minor))
}

fn parse_card_enumerator(name: &str) -> Option<usize> {
    name.strip_prefix("card")?.parse::<usize>().ok()
}

/// Resolve a non-PCI DRM device `(major, minor)` to the `cardN` enumerator used by
/// `Gpu::get_gpus()`, so multi-DRM SoCs (e.g. Raspberry Pi `card0=vc4`, `card1=v3d`)
/// match their GPU page and keep per-device `drm-client-id` namespaces distinct.
fn resolve_rdev_gpu_identifier(major: u32, minor: u32) -> GpuIdentifier {
    let drm_dir = format!("/sys/dev/char/{major}:{minor}/device/drm");
    if let Ok(entries) = std::fs::read_dir(drm_dir) {
        let mut best: Option<usize> = None;
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str()
                && let Some(card_num) = parse_card_enumerator(name)
            {
                best = Some(best.map_or(card_num, |prev| prev.min(card_num)));
            }
        }
        if let Some(card_num) = best {
            return GpuIdentifier::Enumerator(card_num);
        }
    }

    if major == DRM_CHAR_MAJOR && minor < 64 {
        GpuIdentifier::Enumerator(minor as usize)
    } else {
        GpuIdentifier::default()
    }
}

pub(super) fn resolve_gpu_identifier(
    pci_slot: Option<PciSlot>,
    rdev: Option<(u32, u32)>,
    cache: &mut HashMap<(u32, u32), GpuIdentifier>,
) -> GpuIdentifier {
    if let Some(slot) = pci_slot {
        return GpuIdentifier::PciSlot(slot);
    }
    let Some((major, minor)) = rdev else {
        return GpuIdentifier::default();
    };
    *cache
        .entry((major, minor))
        .or_insert_with(|| resolve_rdev_gpu_identifier(major, minor))
}

/// Read `/proc/<pid>/fdinfo/<fd>` into `stack_buf` (falling back to `overflow_buf` only
/// if the file fills `stack_buf`). Files exceeding `FDINFO_MAX_SIZE` are rejected rather
/// than parsed truncated.
fn read_fdinfo_at<'a>(
    fdinfo_dir_fd: RawFd,
    name: &CStr,
    stack_buf: &'a mut [u8; FDINFO_STACK_BUF_SIZE],
    overflow_buf: &'a mut Vec<u8>,
) -> Option<&'a str> {
    let raw_fd = retry_eintr(|| {
        // SAFETY: `fdinfo_dir_fd` is an open directory FD and `name` is a NUL-terminated C string.
        unsafe {
            libc::openat(
                fdinfo_dir_fd,
                name.as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC,
            )
        }
    });
    if raw_fd < 0 {
        return None;
    }
    // SAFETY: `raw_fd` is a newly opened valid file descriptor.
    let file_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

    let mut total = 0usize;
    while total < stack_buf.len() {
        let dst = &mut stack_buf[total..];
        // SAFETY: `file_fd` is open and `dst` is valid writable memory of length `dst.len()`.
        let n = unsafe { libc::read(file_fd.as_raw_fd(), dst.as_mut_ptr().cast(), dst.len()) };
        if n > 0 {
            total += n as usize;
        } else if n == 0 {
            return std::str::from_utf8(&stack_buf[..total]).ok();
        } else if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        } else {
            return None;
        }
    }

    overflow_buf.clear();
    overflow_buf.extend_from_slice(&stack_buf[..total]);
    let mut eof = false;
    while overflow_buf.len() < FDINFO_MAX_SIZE {
        let remaining = FDINFO_MAX_SIZE - overflow_buf.len();
        let to_read = remaining.min(stack_buf.len());
        // SAFETY: `file_fd` is open and `stack_buf[..to_read]` is valid writable memory.
        let n = unsafe { libc::read(file_fd.as_raw_fd(), stack_buf.as_mut_ptr().cast(), to_read) };
        if n > 0 {
            overflow_buf.extend_from_slice(&stack_buf[..n as usize]);
        } else if n == 0 {
            eof = true;
            break;
        } else if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        } else {
            return None;
        }
    }

    if !eof {
        // Probe one more byte to distinguish an exact `FDINFO_MAX_SIZE` file from truncation.
        let mut probe = [0u8; 1];
        loop {
            // SAFETY: `file_fd` is open and `probe` is 1 byte of valid writable memory.
            let n = unsafe { libc::read(file_fd.as_raw_fd(), probe.as_mut_ptr().cast(), 1) };
            if n == 0 {
                break;
            } else if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            } else {
                return None;
            }
        }
    }

    std::str::from_utf8(overflow_buf).ok()
}

#[inline]
fn parse_ascii_usize(bytes: &[u8]) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    let mut value = 0usize;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(usize::from(b - b'0'))?;
    }
    Some(value)
}

/// Format `/proc/<pid>/<subdir>\0` directly on the stack to avoid heap allocation per process.
fn format_proc_subdir<'a>(
    pid: libc::pid_t,
    subdir: &[u8],
    buf: &'a mut [u8; 40],
) -> Option<&'a CStr> {
    if pid <= 0 {
        return None;
    }

    let prefix = b"/proc/";
    let mut pos = prefix.len();
    buf[..pos].copy_from_slice(prefix);

    let mut digits = [0u8; 20];
    let mut digit_count = 0usize;
    let mut n = pid as u64;
    while n > 0 {
        digits[digit_count] = b'0' + (n % 10) as u8;
        n /= 10;
        digit_count += 1;
    }
    for i in (0..digit_count).rev() {
        buf[pos] = digits[i];
        pos += 1;
    }

    buf[pos] = b'/';
    pos += 1;
    if pos + subdir.len() + 1 > buf.len() {
        return None;
    }
    buf[pos..pos + subdir.len()].copy_from_slice(subdir);
    pos += subdir.len();
    buf[pos] = 0;

    CStr::from_bytes_with_nul(&buf[..=pos]).ok()
}

#[must_use]
pub fn collect_drm_usage_stats(pid: libc::pid_t, scratch: &mut FdinfoScratch) -> DrmUsageStats {
    let mut fd_path_buf = [0u8; 40];
    let Some(fd_path) = format_proc_subdir(pid, b"fd", &mut fd_path_buf) else {
        return DrmUsageStats::default();
    };
    let Some(fd_dir_fd) = open_dir_cstr(fd_path) else {
        return DrmUsageStats::default();
    };

    collect_drm_usage_stats_from_fd_dir(
        pid,
        fd_dir_fd,
        scratch,
        || {
            let mut fdinfo_path_buf = [0u8; 40];
            let fdinfo_path = format_proc_subdir(pid, b"fdinfo", &mut fdinfo_path_buf)?;
            open_dir_cstr(fdinfo_path)
        },
        classify_drm_fd,
    )
}

fn collect_drm_usage_stats_from_fd_dir(
    pid: libc::pid_t,
    fd_dir_fd: OwnedFd,
    scratch: &mut FdinfoScratch,
    mut open_fdinfo_dir: impl FnMut() -> Option<OwnedFd>,
    mut classify_fd: impl FnMut(RawFd, &CStr, &mut [u8; LINK_BUF_SIZE]) -> Option<(u32, u32)>,
) -> DrmUsageStats {
    let fd_dir_raw = fd_dir_fd.as_raw_fd();
    let mut fdinfo_dir: Option<OwnedFd> = None;
    let mut stats = DrmUsageStats::default();

    let FdinfoScratch {
        dirent_buf,
        link_buf,
        stack_buf,
        overflow_buf,
        rdev_gpu_cache,
    } = scratch;

    for_each_dir_entry(fd_dir_raw, dirent_buf, |name| {
        let name_bytes = name.to_bytes();
        if !name_bytes.first().is_some_and(u8::is_ascii_digit) {
            return ControlFlow::Continue(());
        }

        let Some(rdev) = classify_fd(fd_dir_raw, name, link_buf) else {
            return ControlFlow::Continue(());
        };

        let fdinfo_raw = if let Some(ref dir) = fdinfo_dir {
            dir.as_raw_fd()
        } else {
            let Some(dir) = open_fdinfo_dir() else {
                return ControlFlow::Break(());
            };
            let raw = dir.as_raw_fd();
            fdinfo_dir = Some(dir);
            raw
        };

        let Some(fd_num) = parse_ascii_usize(name_bytes) else {
            return ControlFlow::Continue(());
        };

        let Some(content) = read_fdinfo_at(fdinfo_raw, name, stack_buf, overflow_buf) else {
            trace!("couldn't read fdinfo for {pid}/{fd_num}, skipping…");
            return ControlFlow::Continue(());
        };

        record_parsed_fdinfo(pid, fd_num, Some(rdev), content, rdev_gpu_cache, &mut stats);
        ControlFlow::Continue(())
    });

    stats
}

#[cfg(test)]
fn collect_drm_usage_stats_from_path(
    pid: libc::pid_t,
    proc_dir: &std::path::Path,
    classify_fd: impl FnMut(RawFd, &CStr, &mut [u8; LINK_BUF_SIZE]) -> Option<(u32, u32)>,
) -> DrmUsageStats {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let Ok(c_path) = CString::new(proc_dir.as_os_str().as_bytes()) else {
        return DrmUsageStats::default();
    };
    let Some(pid_dir) = open_dir_cstr(&c_path) else {
        return DrmUsageStats::default();
    };
    let Some(fd_dir_fd) = open_dir_at(pid_dir.as_raw_fd(), c"fd") else {
        return DrmUsageStats::default();
    };
    let mut scratch = FdinfoScratch::default();
    collect_drm_usage_stats_from_fd_dir(
        pid,
        fd_dir_fd,
        &mut scratch,
        || open_dir_at(pid_dir.as_raw_fd(), c"fdinfo"),
        classify_fd,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;

    use crate::npu_usage::NpuUsageStats;

    #[test]
    fn drm_and_accel_devices_are_classified_by_mode_and_major() {
        assert!(is_drm_device(0o20_666, DRM_CHAR_MAJOR));
        assert!(is_drm_device(0o20_666, ACCEL_CHAR_MAJOR));
        assert!(!is_drm_device(0o20_666, 1));
        assert!(!is_drm_device(0o100_644, DRM_CHAR_MAJOR));
    }

    #[test]
    fn fd_target_prefilter_skips_non_dev_and_common_non_drm_nodes() {
        assert!(should_stat_fd_target(b"/dev/dri/renderD128"));
        assert!(should_stat_fd_target(b"/dev/dri/card0"));
        assert!(should_stat_fd_target(b"/dev/renderD128"));
        assert!(should_stat_fd_target(b"/dev/accel/accel0"));
        assert!(should_stat_fd_target(b"/dev/dri/renderD128 (deleted)"));

        assert!(!should_stat_fd_target(b"socket:[12345]"));
        assert!(!should_stat_fd_target(b"pipe:[12345]"));
        assert!(!should_stat_fd_target(b"anon_inode:[eventfd]"));
        assert!(!should_stat_fd_target(b"/run/user/1000/gvfs/sftp:host=x/a"));
        assert!(!should_stat_fd_target(b"/mnt/9p/project/dev/file.rs"));
        assert!(!should_stat_fd_target(b"/dev/null"));
        assert!(!should_stat_fd_target(b"/dev/shm/wayland-0"));
        assert!(!should_stat_fd_target(b"/dev/pts/3"));
    }

    #[test]
    fn format_proc_subdir_rejects_interior_nul() {
        let mut buf = [0u8; 40];
        assert!(format_proc_subdir(123, b"fd\0evil", &mut buf).is_none());
        assert_eq!(
            format_proc_subdir(123, b"fd", &mut buf).unwrap(),
            c"/proc/123/fd"
        );
    }

    #[test]
    fn parse_card_enumerator_extracts_card_index() {
        assert_eq!(parse_card_enumerator("card0"), Some(0));
        assert_eq!(parse_card_enumerator("card1"), Some(1));
        assert_eq!(parse_card_enumerator("card12"), Some(12));
        assert_eq!(parse_card_enumerator("renderD128"), None);
        assert_eq!(parse_card_enumerator("card0-HDMI-A-1"), None);
    }

    struct ProcFixture(PathBuf);
    impl ProcFixture {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "resources-fdinfo-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&path).unwrap();
            std::fs::create_dir(path.join("fdinfo")).unwrap();
            std::fs::create_dir(path.join("fd")).unwrap();
            Self(path)
        }
    }
    impl Drop for ProcFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn skips_broken_links_and_handles_large_and_oversized_fdinfo() {
        let fixture = ProcFixture::new();
        let padding = "ignored-key:\t".to_owned() + &"x".repeat(5000) + "\n";
        let large_xe = format!(
            "{padding}drm-driver:\txe\ndrm-client-id:\t99\ndrm-pdev:\t0000:00:02.0\n\
             drm-cycles-rcs:\t500\ndrm-total-cycles-rcs:\t1000\n"
        );
        std::fs::write(fixture.0.join("fdinfo/10"), large_xe).unwrap();
        symlink(
            "/dev/dri/resources-test-missing-render-node",
            fixture.0.join("fd/10"),
        )
        .unwrap();

        let oversized = format!(
            "drm-driver:\txe\ndrm-client-id:\t100\ndrm-pdev:\t0000:01:00.0\npadding:\t{}\n",
            "x".repeat(FDINFO_MAX_SIZE)
        );
        std::fs::write(fixture.0.join("fdinfo/12"), oversized).unwrap();
        symlink("/dev/null", fixture.0.join("fd/12")).unwrap();

        let npu = "\
drm-driver:\tamdxdna_accel_driver
drm-client-id:\t5
drm-pdev:\t0000:c4:00.1
drm-engine-npu-amdxdna:\t250000 ns
drm-total-memory:\t32 MiB
";
        std::fs::write(fixture.0.join("fdinfo/11"), npu).unwrap();
        symlink("/dev/null", fixture.0.join("fd/11")).unwrap();

        // Production classifier must skip broken/non-DRM symlinks without reading fdinfo.
        assert!(
            collect_drm_usage_stats_from_path(1234, &fixture.0, classify_drm_fd)
                .gpu
                .is_empty()
        );

        let stats = collect_drm_usage_stats_from_path(1234, &fixture.0, |_, _, _| {
            Some((DRM_CHAR_MAJOR, 0))
        });
        assert_eq!(stats.gpu.len(), 1);
        assert_eq!(stats.npu.len(), 1);
        let NpuUsageStats::AmdxdnaStats {
            usage_ns,
            mem_bytes,
        } = *stats.npu.values().next().unwrap();
        assert_eq!(usage_ns, 250_000);
        assert_eq!(mem_bytes, 32 * 1024 * 1024);
    }
}
