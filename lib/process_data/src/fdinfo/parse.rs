use std::collections::HashMap;
use std::str::FromStr;

use log::trace;

use crate::gpu_usage::{EngineCycles, EngineNs, GpuClientId, GpuDriverStats, GpuIdentifier};
use crate::npu_usage::{AMDXDNA_BUSY_FIELDS, AMDXDNA_MEMORY_FIELDS, NpuUsageStats};
use crate::pci_slot::PciSlot;

use super::DrmUsageStats;
use super::scan::resolve_gpu_identifier;

#[inline]
fn parse_drm_u64(value: &str) -> Option<u64> {
    value.split_ascii_whitespace().next()?.parse::<u64>().ok()
}

#[inline]
fn parse_drm_u32(value: &str) -> Option<u32> {
    value.split_ascii_whitespace().next()?.parse::<u32>().ok()
}

#[inline]
fn parse_drm_ns(value: &str) -> Option<u64> {
    let mut parts = value.split_ascii_whitespace();
    let num = parts.next()?.parse::<u64>().ok()?;
    match parts.next() {
        None | Some("ns") => Some(num),
        Some(_) => None,
    }
}

#[inline]
fn parse_drm_mem_bytes(value: &str) -> Option<u64> {
    let mut parts = value.split_ascii_whitespace();
    let num = parts.next()?.parse::<u64>().ok()?;
    let multiplier = match parts.next() {
        None | Some("B") => 1u64,
        Some("KiB") => 1024,
        Some("MiB") => 1024 * 1024,
        Some("GiB") => 1024 * 1024 * 1024,
        Some("TiB") => 1024 * 1024 * 1024 * 1024,
        Some(_) => return None,
    };
    Some(num.saturating_mul(multiplier))
}

/// Accumulates memory region stats preferring `drm-resident-*` (actual resident bytes,
/// matching `igt-gpu-tools` RSS/VRSS), falling back to `drm-memory-*` (amdgpu legacy)
/// and then `drm-total-*` when `resident` is not emitted.
#[derive(Default, Clone, Copy)]
struct MemAccumulator {
    has_any: bool,
    has_resident: bool,
    resident: u64,
    has_legacy: bool,
    legacy: u64,
    total: u64,
}

impl MemAccumulator {
    fn add_resident(&mut self, bytes: u64) {
        self.has_any = true;
        self.has_resident = true;
        self.resident = self.resident.saturating_add(bytes);
    }

    fn add_legacy(&mut self, bytes: u64) {
        self.has_any = true;
        self.has_legacy = true;
        self.legacy = self.legacy.saturating_add(bytes);
    }

    fn add_total(&mut self, bytes: u64) {
        self.has_any = true;
        self.total = self.total.saturating_add(bytes);
    }

    fn resolve(self) -> u64 {
        if self.has_resident {
            self.resident
        } else if self.has_legacy {
            self.legacy
        } else {
            self.total
        }
    }

    fn resolve_if_present(self) -> Option<u64> {
        self.has_any.then(|| self.resolve())
    }
}

#[derive(Default)]
struct ParsedDrmFdinfo<'a> {
    driver: Option<&'a str>,
    client_id: Option<u64>,
    pdev: Option<&'a str>,

    // Engine busy times (ns)
    engine_gfx_ns: u64,
    engine_render_ns: u64,
    engine_compute_ns: u64,
    engine_csd_ns: u64,
    engine_enc_ns: u64,
    engine_dec_ns: u64,
    engine_video_ns: u64,
    engine_npu_amdxdna_ns: u64,

    // Engine cycles (Xe); Option distinguishes omitted fields from real zero values.
    cycles_rcs: Option<u64>,
    total_cycles_rcs: Option<u64>,
    cycles_ccs: Option<u64>,
    total_cycles_ccs: Option<u64>,
    cycles_vcs: Option<u64>,
    total_cycles_vcs: Option<u64>,

    // Engine capacities (0 means absent -> normalized to 1)
    cap_gfx: u32,
    cap_render: u32,
    cap_compute: u32,
    cap_csd: u32,
    cap_enc: u32,
    cap_dec: u32,
    cap_video: u32,
    cap_rcs: u32,
    cap_ccs: u32,
    cap_vcs: u32,

    // Memory regions separated into dedicated VRAM vs host/shared memory
    mem_amdgpu_vram: MemAccumulator,
    mem_amdgpu_gtt: MemAccumulator,
    mem_i915_local: MemAccumulator,
    mem_system: MemAccumulator,
    mem_xe_vram: MemAccumulator,
    mem_xe_gtt: MemAccumulator,
    mem_memory: MemAccumulator,
    // amdxdna's internal and external allocations, absent in drivers before 2026-03
    mem_amdxdna_alloc: Option<u64>,
}

impl ParsedDrmFdinfo<'_> {
    fn record_mem_region(&mut self, region: &str, bytes: u64, kind: MemStatKind) {
        let apply = |acc: &mut MemAccumulator| match kind {
            MemStatKind::Resident => acc.add_resident(bytes),
            MemStatKind::Legacy => acc.add_legacy(bytes),
            MemStatKind::Total => acc.add_total(bytes),
        };

        if region == "memory" {
            apply(&mut self.mem_memory);
        } else if region == "gtt" {
            apply(&mut self.mem_xe_gtt);
            apply(&mut self.mem_amdgpu_gtt);
        } else if region.starts_with("vram") {
            apply(&mut self.mem_xe_vram);
            if region == "vram" {
                apply(&mut self.mem_amdgpu_vram);
            }
        } else if region.starts_with("local") {
            apply(&mut self.mem_i915_local);
        } else if region.starts_with("system") {
            apply(&mut self.mem_system);
        }
    }
}

#[derive(Clone, Copy)]
enum MemStatKind {
    Resident,
    Legacy,
    Total,
}

fn parse_drm_fdinfo(content: &str) -> ParsedDrmFdinfo<'_> {
    let mut parsed = ParsedDrmFdinfo::default();

    for line in content.lines() {
        let Some((raw_key, raw_value)) = line.trim_start().split_once(':') else {
            continue;
        };
        let key = raw_key.trim_end();
        let value = raw_value.trim();

        if AMDXDNA_BUSY_FIELDS.contains(&key) {
            if let Some(ns) = parse_drm_ns(value) {
                parsed.engine_npu_amdxdna_ns = ns;
            }
            continue;
        }
        if AMDXDNA_MEMORY_FIELDS.contains(&key) {
            if let Some(bytes) = parse_drm_mem_bytes(value) {
                let alloc = parsed.mem_amdxdna_alloc.get_or_insert(0);
                *alloc = alloc.saturating_add(bytes);
            }
            continue;
        }

        let Some(drm_key) = key.strip_prefix("drm-") else {
            continue;
        };

        match drm_key {
            "driver" => parsed.driver = Some(value),
            "client-id" => parsed.client_id = parse_drm_u64(value),
            "pdev" => parsed.pdev = Some(value),
            _ if drm_key.starts_with("engine-capacity-") => {
                let engine = &drm_key["engine-capacity-".len()..];
                if let Some(cap) = parse_drm_u32(value) {
                    match engine {
                        "gfx" => parsed.cap_gfx = cap,
                        "render" => parsed.cap_render = cap,
                        "compute" => parsed.cap_compute = cap,
                        "csd" => parsed.cap_csd = cap,
                        "enc" => parsed.cap_enc = cap,
                        "dec" => parsed.cap_dec = cap,
                        "video" => parsed.cap_video = cap,
                        "rcs" => parsed.cap_rcs = cap,
                        "ccs" => parsed.cap_ccs = cap,
                        "vcs" => parsed.cap_vcs = cap,
                        _ => {}
                    }
                }
            }
            _ if drm_key.starts_with("engine-") => {
                let engine = &drm_key["engine-".len()..];
                if let Some(ns) = parse_drm_ns(value) {
                    match engine {
                        "gfx" => parsed.engine_gfx_ns = ns,
                        "render" => parsed.engine_render_ns = ns,
                        "compute" => parsed.engine_compute_ns = ns,
                        "csd" => parsed.engine_csd_ns = ns,
                        "enc" => parsed.engine_enc_ns = ns,
                        "dec" => parsed.engine_dec_ns = ns,
                        "video" => parsed.engine_video_ns = ns,
                        _ => {}
                    }
                }
            }
            _ if drm_key.starts_with("cycles-") => {
                let engine = &drm_key["cycles-".len()..];
                if let Some(cycles) = parse_drm_u64(value) {
                    match engine {
                        "rcs" => parsed.cycles_rcs = Some(cycles),
                        "ccs" => parsed.cycles_ccs = Some(cycles),
                        "vcs" => parsed.cycles_vcs = Some(cycles),
                        _ => {}
                    }
                }
            }
            _ if drm_key.starts_with("total-cycles-") => {
                let engine = &drm_key["total-cycles-".len()..];
                if let Some(cycles) = parse_drm_u64(value) {
                    match engine {
                        "rcs" => parsed.total_cycles_rcs = Some(cycles),
                        "ccs" => parsed.total_cycles_ccs = Some(cycles),
                        "vcs" => parsed.total_cycles_vcs = Some(cycles),
                        _ => {}
                    }
                }
            }
            _ if drm_key.starts_with("resident-") => {
                let region = &drm_key["resident-".len()..];
                if let Some(bytes) = parse_drm_mem_bytes(value) {
                    parsed.record_mem_region(region, bytes, MemStatKind::Resident);
                }
            }
            _ if drm_key.starts_with("total-") => {
                let region = &drm_key["total-".len()..];
                if let Some(bytes) = parse_drm_mem_bytes(value) {
                    parsed.record_mem_region(region, bytes, MemStatKind::Total);
                }
            }
            _ if drm_key.starts_with("memory-") => {
                let region = &drm_key["memory-".len()..];
                if matches!(region, "gtt" | "vram")
                    && let Some(bytes) = parse_drm_mem_bytes(value)
                {
                    parsed.record_mem_region(region, bytes, MemStatKind::Legacy);
                }
            }
            _ => {}
        }
    }

    parsed
}

pub(super) fn record_parsed_fdinfo(
    pid: libc::pid_t,
    fd_num: usize,
    rdev: Option<(u32, u32)>,
    content: &str,
    rdev_gpu_cache: &mut HashMap<(u32, u32), GpuIdentifier>,
    stats: &mut DrmUsageStats,
) {
    let parsed = parse_drm_fdinfo(content);
    let Some(driver) = parsed.driver else {
        return;
    };

    let pci_slot = parsed.pdev.and_then(|field| PciSlot::from_str(field).ok());

    if driver == "amdxdna_accel_driver" {
        let npu_slot = pci_slot.unwrap_or_default();
        let npu_stats = NpuUsageStats::AmdxdnaStats {
            usage_ns: parsed.engine_npu_amdxdna_ns,
            mem_bytes: parsed
                .mem_amdxdna_alloc
                .unwrap_or_else(|| parsed.mem_memory.resolve()),
        };
        trace!("Successfully got NPU statistics from fdinfo {pid}/{fd_num}");
        stats
            .npu
            .entry(npu_slot)
            .and_modify(|existing| *existing = existing.greater(&npu_stats))
            .or_insert(npu_stats);
        return;
    }

    // Per kernel drm-usage-stats.rst and igt_parse_drm_fdinfo, `drm-client-id` is
    // mandatory for identifying distinct vs duplicated DRM file descriptions.
    let Some(client_id) = parsed.client_id else {
        return;
    };

    let gpu_stats = match driver {
        "amdgpu" => {
            let vram = parsed.mem_amdgpu_vram.resolve_if_present();
            let gtt = parsed.mem_amdgpu_gtt.resolve();
            Some(GpuDriverStats::AmdgpuStats {
                gfx: EngineNs::new(parsed.engine_gfx_ns, parsed.cap_gfx),
                compute: EngineNs::new(parsed.engine_compute_ns, parsed.cap_compute),
                enc: EngineNs::new(parsed.engine_enc_ns, parsed.cap_enc),
                dec: EngineNs::new(parsed.engine_dec_ns, parsed.cap_dec),
                mem_bytes: vram.unwrap_or(0).saturating_add(gtt),
                vram_bytes: vram,
            })
        }
        "i915" => {
            let local = parsed.mem_i915_local.resolve_if_present();
            let system = parsed.mem_system.resolve();
            Some(GpuDriverStats::I915Stats {
                render: EngineNs::new(parsed.engine_render_ns, parsed.cap_render),
                compute: EngineNs::new(parsed.engine_compute_ns, parsed.cap_compute),
                video: EngineNs::new(parsed.engine_video_ns, parsed.cap_video),
                mem_bytes: local.unwrap_or(0).saturating_add(system),
                vram_bytes: local,
            })
        }
        "v3d" => Some(GpuDriverStats::V3dStats {
            render: EngineNs::new(parsed.engine_render_ns, parsed.cap_render),
            compute: EngineNs::new(parsed.engine_csd_ns, parsed.cap_csd),
            mem_bytes: parsed.mem_memory.resolve(),
        }),
        "xe" => {
            let vram = parsed.mem_xe_vram.resolve_if_present();
            let gtt = parsed.mem_xe_gtt.resolve();
            let system = parsed.mem_system.resolve();
            Some(GpuDriverStats::XeStats {
                render: parsed
                    .cycles_rcs
                    .zip(parsed.total_cycles_rcs)
                    .map(|(busy, total)| EngineCycles::new(busy, total, parsed.cap_rcs)),
                compute: parsed
                    .cycles_ccs
                    .zip(parsed.total_cycles_ccs)
                    .map(|(busy, total)| EngineCycles::new(busy, total, parsed.cap_ccs)),
                video: parsed
                    .cycles_vcs
                    .zip(parsed.total_cycles_vcs)
                    .map(|(busy, total)| EngineCycles::new(busy, total, parsed.cap_vcs)),
                mem_bytes: vram.unwrap_or(0).saturating_add(gtt).saturating_add(system),
                vram_bytes: vram,
            })
        }
        _ => None,
    };

    if let Some(driver_stats) = gpu_stats {
        let gpu_id = resolve_gpu_identifier(pci_slot, rdev, rdev_gpu_cache);
        trace!("Successfully got GPU statistics from fdinfo {pid}/{fd_num}");
        stats
            .gpu
            .entry(gpu_id)
            .or_default()
            .insert_client(GpuClientId::Drm(client_id), driver_stats);
    }
}

#[cfg(test)]
mod tests {
    use super::super::scan::DRM_CHAR_MAJOR;
    use super::*;

    fn record_test(pid: libc::pid_t, fd_num: usize, content: &str, stats: &mut DrmUsageStats) {
        let mut cache = HashMap::new();
        record_parsed_fdinfo(pid, fd_num, None, content, &mut cache, stats);
    }

    #[test]
    fn parses_memory_units_and_xe_gtt_vram_and_capacities() {
        let content = "\
drm-driver:\txe
drm-client-id:\t42
drm-pdev:\t0000:00:02.0
drm-cycles-rcs:\t100
drm-total-cycles-rcs:\t1000
drm-cycles-ccs:\t200
drm-total-cycles-ccs:\t1000
drm-engine-capacity-ccs:\t4
drm-cycles-vcs:\t300
drm-total-cycles-vcs:\t1000
drm-engine-capacity-vcs:\t2
drm-total-system:\t512 MiB
drm-total-gtt:\t10 KiB
drm-total-vram0:\t2 MiB
drm-total-vram1:\t1 GiB
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 5, content, &mut stats);

        let gpu = stats.gpu.values().next().unwrap();
        let GpuDriverStats::XeStats {
            render,
            compute,
            video,
            mem_bytes,
            vram_bytes,
        } = gpu.clients[&GpuClientId::Drm(42)].driver_stats
        else {
            panic!();
        };

        assert_eq!(render, Some(EngineCycles::new(100, 1000, 1)));
        assert_eq!(compute, Some(EngineCycles::new(200, 1000, 4)));
        assert_eq!(video, Some(EngineCycles::new(300, 1000, 2)));
        assert_eq!(vram_bytes, Some(2 * 1024 * 1024 + 1024 * 1024 * 1024));
        assert_eq!(
            mem_bytes,
            512 * 1024 * 1024 + 10 * 1024 + 2 * 1024 * 1024 + 1024 * 1024 * 1024
        );
        assert_eq!(gpu.vram_usage(), 2 * 1024 * 1024 + 1024 * 1024 * 1024);

        let integrated = "\
drm-driver:\txe
drm-client-id:\t43
drm-pdev:\t0000:00:02.0
drm-cycles-rcs:\t10
drm-total-cycles-rcs:\t100
drm-total-system:\t256 MiB
drm-resident-system:\t64 MiB
drm-total-gtt:\t32 MiB
drm-resident-gtt:\t16 MiB
";
        let mut integrated_stats = DrmUsageStats::default();
        record_test(1000, 6, integrated, &mut integrated_stats);
        let integrated_gpu = integrated_stats.gpu.values().next().unwrap();
        let GpuDriverStats::XeStats {
            mem_bytes,
            vram_bytes,
            ..
        } = integrated_gpu.clients[&GpuClientId::Drm(43)].driver_stats
        else {
            panic!();
        };
        assert_eq!(vram_bytes, None);
        assert_eq!(mem_bytes, (64 + 16) * 1024 * 1024);
        assert_eq!(integrated_gpu.vram_usage(), (64 + 16) * 1024 * 1024);
    }

    #[test]
    fn xe_distinguishes_omitted_engine_cycles_from_zero() {
        let content = "\
drm-driver:\txe
drm-client-id:\t43
drm-pdev:\t0000:00:02.0
drm-cycles-rcs:\t0
drm-total-cycles-rcs:\t1000
drm-cycles-ccs:\t50
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 6, content, &mut stats);

        let gpu = stats.gpu.values().next().unwrap();
        let GpuDriverStats::XeStats {
            render,
            compute,
            video,
            ..
        } = gpu.clients[&GpuClientId::Drm(43)].driver_stats
        else {
            panic!();
        };

        assert_eq!(render, Some(EngineCycles::new(0, 1000, 1)));
        // Missing total-cycles or missing both keys must remain None.
        assert_eq!(compute, None);
        assert_eq!(video, None);
    }

    #[test]
    fn parses_i915_engines_capacities_resident_memory_and_discrete_vram() {
        let content = "\
drm-driver:\ti915
drm-client-id:\t7
drm-pdev:\t0000:00:02.0
drm-engine-render:\t500000000 ns
drm-engine-compute:\t800000000 ns
drm-engine-capacity-compute:\t4
drm-engine-video:\t200000000 ns
drm-engine-capacity-video:\t2
drm-total-local0:\t256 MiB
drm-resident-local0:\t128 MiB
drm-total-system0:\t8192 KiB
drm-resident-system0:\t4096 KiB
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 3, content, &mut stats);

        let gpu = stats.gpu.values().next().unwrap();
        let GpuDriverStats::I915Stats {
            render,
            compute,
            video,
            mem_bytes,
            vram_bytes,
        } = gpu.clients[&GpuClientId::Drm(7)].driver_stats
        else {
            panic!();
        };

        assert_eq!(render, EngineNs::new(500_000_000, 1));
        assert_eq!(compute, EngineNs::new(800_000_000, 4));
        assert_eq!(video, EngineNs::new(200_000_000, 2));
        assert_eq!(vram_bytes, Some(128 * 1024 * 1024));
        assert_eq!(mem_bytes, 128 * 1024 * 1024 + 4096 * 1024);
        assert_eq!(gpu.vram_usage(), 128 * 1024 * 1024);
    }

    #[test]
    fn parses_v3d_render_and_compute_csd_with_rdev_fallback() {
        let content = "\
drm-driver:\tv3d
drm-client-id:\t11
drm-engine-render:\t300000000 ns
drm-engine-csd:\t600000000 ns
drm-engine-capacity-csd:\t2
drm-total-memory:\t64 MiB
drm-resident-memory:\t32 MiB
";
        let mut stats = DrmUsageStats::default();
        let mut cache = HashMap::from([((DRM_CHAR_MAJOR, 128), GpuIdentifier::Enumerator(1))]);
        record_parsed_fdinfo(
            1000,
            4,
            Some((DRM_CHAR_MAJOR, 128)),
            content,
            &mut cache,
            &mut stats,
        );

        let gpu = stats.gpu.get(&GpuIdentifier::Enumerator(1)).unwrap();
        let GpuDriverStats::V3dStats {
            render,
            compute,
            mem_bytes,
        } = gpu.clients[&GpuClientId::Drm(11)].driver_stats
        else {
            panic!();
        };
        assert_eq!(render, EngineNs::new(300_000_000, 1));
        assert_eq!(compute, EngineNs::new(600_000_000, 2));
        assert_eq!(mem_bytes, 32 * 1024 * 1024);
    }

    #[test]
    fn distinct_clients_survive_duplicates_deduplicate_and_missing_client_id_is_rejected() {
        let make = |client: Option<u64>, busy: u64| {
            let mut s = format!(
                "drm-driver:\txe\ndrm-pdev:\t0000:00:02.0\ndrm-cycles-rcs:\t{busy}\ndrm-total-cycles-rcs:\t10000\n"
            );
            if let Some(c) = client {
                s.push_str(&format!("drm-client-id:\t{c}\n"));
            }
            s
        };
        let mut stats = DrmUsageStats::default();
        record_test(43997, 274, &make(Some(263), 0), &mut stats);
        record_test(43997, 304, &make(Some(266), 8000), &mut stats);
        record_test(43997, 305, &make(Some(266), 8001), &mut stats);
        record_test(43997, 1, &make(None, 1), &mut stats);
        record_test(43997, 2, &make(None, 2), &mut stats);
        record_test(43997, 3, &make(Some(0), 3), &mut stats);

        let gpu = stats.gpu.values().next().unwrap();
        assert_eq!(gpu.clients.len(), 3);
        let GpuDriverStats::XeStats { render, .. } =
            gpu.clients[&GpuClientId::Drm(266)].driver_stats
        else {
            panic!();
        };
        assert_eq!(render, Some(EngineCycles::new(8000, 10000, 1)));
    }

    #[test]
    fn parses_amdgpu_prefers_resident_and_avoids_double_counting_legacy_and_total() {
        let resident = "\
drm-driver:\tamdgpu
drm-client-id:\t1
drm-pdev:\t0000:03:00.0
drm-engine-gfx:\t100 ns
drm-memory-vram:\t128 MiB
drm-memory-gtt:\t32 MiB
drm-total-vram:\t128 MiB
drm-total-gtt:\t32 MiB
drm-resident-vram:\t64 MiB
drm-resident-gtt:\t16 MiB
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 4, resident, &mut stats);
        let gpu = stats.gpu.values().next().unwrap();
        assert_eq!(gpu.mem(), Some(80 * 1024 * 1024));
        assert_eq!(gpu.vram_usage(), 64 * 1024 * 1024);

        let legacy = "\
drm-driver:\tamdgpu
drm-client-id:\t2
drm-pdev:\t0000:03:00.0
drm-engine-gfx:\t100 ns
drm-memory-vram:\t64 MiB
drm-memory-gtt:\t16 MiB
drm-total-vram:\t64 MiB
drm-total-gtt:\t16 MiB
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 4, legacy, &mut stats);
        assert_eq!(
            stats.gpu.values().next().unwrap().mem(),
            Some(80 * 1024 * 1024)
        );

        let modern = "\
drm-driver:\tamdgpu
drm-client-id:\t3
drm-pdev:\t0000:03:00.0
drm-engine-gfx:\t100 ns
drm-total-vram:\t1 GiB
drm-total-gtt:\t256 MiB
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 4, modern, &mut stats);
        assert_eq!(
            stats.gpu.values().next().unwrap().mem(),
            Some(1024 * 1024 * 1024 + 256 * 1024 * 1024)
        );
    }

    fn npu_stats(content: &str) -> NpuUsageStats {
        let mut stats = DrmUsageStats::default();
        record_test(1000, 3, content, &mut stats);
        *stats.npu.values().next().unwrap()
    }

    #[test]
    fn parses_amdxdna_busy_time_and_allocations() {
        let stats = npu_stats(
            "drm-driver:\tamdxdna_accel_driver\n\
             drm-pdev:\t0000:c5:00.1\n\
             drm-engine-amdxdna_accel_driver:\t1075280385 ns\n\
             amdxdna_accel_driver-heap-alloc:\t524 KiB\n\
             amdxdna_accel_driver-internal-alloc:\t65540 KiB\n\
             amdxdna_accel_driver-external-alloc:\t53 MiB\n\
             drm-total-memory:\t120320 KiB\n\
             drm-shared-memory:\t0\n",
        );
        assert_eq!(
            stats,
            NpuUsageStats::AmdxdnaStats {
                usage_ns: 1_075_280_385,
                mem_bytes: (65540 << 10) + (53 << 20),
            }
        );
    }

    #[test]
    fn parses_legacy_amdxdna_busy_time_and_total_memory() {
        let stats = npu_stats(
            "drm-driver:\tamdxdna_accel_driver\n\
             drm-pdev:\t0000:c5:00.1\n\
             drm-engine-npu-amdxdna:\t5000 ns\n\
             drm-total-memory:\t64 MiB\n\
             drm-shared-memory:\t0\n",
        );
        assert_eq!(
            stats,
            NpuUsageStats::AmdxdnaStats {
                usage_ns: 5000,
                mem_bytes: 64 << 20,
            }
        );
    }
}
