use std::collections::{BTreeMap, HashSet};
use std::fmt::Display;

use serde::{Deserialize, Serialize};

use crate::ProcessData;
use crate::pci_slot::PciSlot;
use crate::units::{IntegerPercentage, cycles_delta_to_usage_fraction, ns_delta_to_usage_fraction};
use crate::util::monotonic_as_nanos;

#[derive(Debug, Clone, Hash, PartialEq, Eq, Serialize, Deserialize, Copy, PartialOrd, Ord)]
pub enum GpuIdentifier {
    PciSlot(PciSlot),
    Enumerator(usize),
}

impl Default for GpuIdentifier {
    fn default() -> Self {
        GpuIdentifier::Enumerator(0)
    }
}

impl Display for GpuIdentifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuIdentifier::PciSlot(pci_slot) => write!(f, "{pci_slot}"),
            GpuIdentifier::Enumerator(enumerator) => write!(f, "{enumerator}"),
        }
    }
}

/// Identity of one GPU client, scoped to a GPU.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord)]
pub enum GpuClientId {
    /// Mandatory `drm-client-id` from DRM fdinfo. Assigned from a monotonic kernel
    /// counter, identifying one open `struct drm_file` without reuse.
    Drm(u64),
    /// Gauge-style per-process statistics (NVML), where no per-client identity exists.
    Process(libc::pid_t),
}

/// Nanosecond-based engine busy counter paired with its `drm-engine-capacity-*` value.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord)]
pub struct EngineNs {
    pub busy_ns: u64,
    pub capacity: u32,
}

impl Default for EngineNs {
    fn default() -> Self {
        Self {
            busy_ns: 0,
            capacity: 1,
        }
    }
}

impl EngineNs {
    #[must_use]
    pub const fn new(busy_ns: u64, capacity: u32) -> Self {
        Self {
            busy_ns,
            capacity: if capacity == 0 { 1 } else { capacity },
        }
    }

    #[must_use]
    pub fn fraction(self, old: Self, elapsed_ns: u64) -> f32 {
        ns_delta_to_usage_fraction(self.busy_ns, old.busy_ns, elapsed_ns, self.capacity)
            .unwrap_or_default()
    }

    fn retain_high_water(&mut self, old: Self) {
        self.busy_ns = self.busy_ns.max(old.busy_ns);
    }
}

/// Cycle-based engine busy/total counters paired with `drm-engine-capacity-*` (Xe).
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord)]
pub struct EngineCycles {
    pub busy_cycles: u64,
    pub total_cycles: u64,
    pub capacity: u32,
}

impl Default for EngineCycles {
    fn default() -> Self {
        Self {
            busy_cycles: 0,
            total_cycles: 0,
            capacity: 1,
        }
    }
}

impl EngineCycles {
    #[must_use]
    pub const fn new(busy_cycles: u64, total_cycles: u64, capacity: u32) -> Self {
        Self {
            busy_cycles,
            total_cycles,
            capacity: if capacity == 0 { 1 } else { capacity },
        }
    }

    #[must_use]
    pub fn fraction(self, old: Self) -> f32 {
        cycles_delta_to_usage_fraction(
            self.busy_cycles,
            old.busy_cycles,
            self.total_cycles,
            old.total_cycles,
            self.capacity,
        )
        .unwrap_or_default()
    }

    /// Keep busy counters monotonic within one client while the reference clock
    /// advances. A backwards reference clock (e.g. GPU reset / suspend) starts a
    /// fresh baseline instead of carrying stale high-water marks across epochs.
    fn retain_high_water(&mut self, old: Self) {
        if self.total_cycles >= old.total_cycles {
            self.busy_cycles = self.busy_cycles.max(old.busy_cycles);
        }
    }
}

/// Preserve the last valid cycle sample when the kernel temporarily omits an engine's
/// cycle fields (e.g. Xe unable to wake an engine), while still applying high-water
/// protection and clock-reset detection when both samples are present.
fn retain_cycles_high_water(new: &mut Option<EngineCycles>, old: Option<EngineCycles>) {
    match (new, old) {
        (Some(curr), Some(prev)) => curr.retain_high_water(prev),
        (slot @ None, Some(prev)) => *slot = Some(prev),
        _ => {}
    }
}

/// One observation of a client, timestamped in nanoseconds on `CLOCK_MONOTONIC`.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuClientSnapshot {
    pub driver_stats: GpuDriverStats,
    pub timestamp_ns: u64,
}

impl GpuClientSnapshot {
    pub fn retain_busy_high_water(&mut self, id: GpuClientId, old: &Self) {
        if !matches!(id, GpuClientId::Drm(_)) || self.timestamp_ns < old.timestamp_ns {
            return;
        }
        self.driver_stats.retain_busy_high_water(&old.driver_stats);
    }

    /// Keep the first complete observation of a client within the same scan tick,
    /// while allowing a subsequent observation of the same client to populate Xe
    /// engine cycle fields that were transiently omitted (`None`) on the first read.
    pub fn merge_same_tick(&mut self, other: &Self) {
        let had_no_cycles = self.driver_stats.xe_has_no_cycles();
        if self.driver_stats.fill_missing_cycles(&other.driver_stats) && had_no_cycles {
            self.timestamp_ns = other.timestamp_ns;
        }
    }
}

/// The distinct clients observed for one GPU during one scan.
#[derive(Debug, Clone, Default, Hash, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuClientSnapshots {
    pub clients: BTreeMap<GpuClientId, GpuClientSnapshot>,
}

impl GpuClientSnapshots {
    #[must_use]
    pub fn from_client(id: GpuClientId, driver_stats: GpuDriverStats) -> Self {
        let mut snapshots = Self::default();
        snapshots.insert_client(id, driver_stats);
        snapshots
    }

    pub fn insert_client(&mut self, id: GpuClientId, driver_stats: GpuDriverStats) {
        // Keep one complete sample per client. Repeated FD observations of the same
        // client must not add load or mix counters from different reads, except to
        // fill in Xe engine cycles that were omitted on an earlier read in this tick.
        match self.clients.entry(id) {
            std::collections::btree_map::Entry::Vacant(slot) => {
                slot.insert(GpuClientSnapshot {
                    driver_stats,
                    timestamp_ns: monotonic_as_nanos(),
                });
            }
            std::collections::btree_map::Entry::Occupied(mut slot) => {
                if slot.get().driver_stats.xe_has_missing_cycles() {
                    let had_no_cycles = slot.get().driver_stats.xe_has_no_cycles();
                    if slot
                        .get_mut()
                        .driver_stats
                        .fill_missing_cycles(&driver_stats)
                        && had_no_cycles
                    {
                        slot.get_mut().timestamp_ns = monotonic_as_nanos();
                    }
                }
            }
        }
    }

    pub fn merge_observation(&mut self, id: GpuClientId, sample: GpuClientSnapshot) {
        self.clients
            .entry(id)
            .and_modify(|existing| existing.merge_same_tick(&sample))
            .or_insert(sample);
    }

    pub fn retain_busy_high_water(&mut self, old: &Self) {
        for (id, sample) in &mut self.clients {
            if let Some(previous) = old.clients.get(id) {
                sample.retain_busy_high_water(*id, previous);
            }
        }
    }

    /// Usage of all clients of this GPU, relative to `old`.
    #[must_use]
    pub fn fractions(&self, old: &Self) -> GpuFractions {
        let mut totals = EngineFractions::default();
        for (id, sample) in &self.clients {
            if let Some(fractions) = client_fractions(sample, old.clients.get(id)) {
                totals.add_assign(fractions);
            }
        }

        totals.into_gpu_fractions(false)
    }

    /// Total GPU memory across this GPU's distinct clients (duplicate FDs for the
    /// same `drm-client-id` are already deduplicated in `clients`).
    #[must_use]
    pub fn mem(&self) -> Option<u64> {
        let mut has_mem = false;
        let mut total = 0u64;
        for sample in self.clients.values() {
            if let Some(mem) = sample.driver_stats.mem() {
                has_mem = true;
                total = total.saturating_add(mem);
            }
        }
        has_mem.then_some(total)
    }

    /// Device-wide VRAM usage fallback across distinct clients.
    ///
    /// On discrete GPUs that expose dedicated VRAM regions (`local*` on i915,
    /// `vram*` on xe/amdgpu, or NVML VRAM), only device-local VRAM is summed so
    /// host system/GTT allocations are not counted against discrete `total_vram`.
    /// On integrated/UMA GPUs with no dedicated VRAM region, falls back to total
    /// GPU memory (`system*` / `gtt` / `memory`).
    #[must_use]
    pub fn vram_usage(&self) -> u64 {
        let mut has_dedicated_vram = false;
        let mut dedicated_vram = 0u64;
        let mut total_mem = 0u64;
        for sample in self.clients.values() {
            if let Some(vram) = sample.driver_stats.vram() {
                has_dedicated_vram = true;
                dedicated_vram = dedicated_vram.saturating_add(vram);
            }
            if let Some(mem) = sample.driver_stats.mem() {
                total_mem = total_mem.saturating_add(mem);
            }
        }
        if has_dedicated_vram {
            dedicated_vram
        } else {
            total_mem
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct GpuFractions {
    pub gfx: f32,
    pub enc: f32,
    pub dec: f32,
}

impl GpuFractions {
    #[must_use]
    pub fn clamped(self) -> Self {
        Self {
            gfx: self.gfx.clamp(0.0, 1.0),
            enc: self.enc.clamp(0.0, 1.0),
            dec: self.dec.clamp(0.0, 1.0),
        }
    }
}

/// Combined per-process or per-app GPU utilization and deduplicated memory usage.
#[derive(Debug, Default, Clone, Copy)]
pub struct GpuUsageSummary {
    pub fractions: GpuFractions,
    pub mem_bytes: u64,
}

#[derive(Debug, Default, Clone, Copy)]
struct EngineFractions {
    render: f32,
    compute: f32,
    enc: f32,
    dec: f32,
}

impl EngineFractions {
    fn add_assign(&mut self, other: Self) {
        self.render += other.render;
        self.compute += other.compute;
        self.enc += other.enc;
        self.dec += other.dec;
    }

    fn into_gpu_fractions(self, combine_media: bool) -> GpuFractions {
        let render = self.render.clamp(0.0, 1.0);
        let compute = self.compute.clamp(0.0, 1.0);
        let mut enc = self.enc.clamp(0.0, 1.0);
        let mut dec = self.dec.clamp(0.0, 1.0);
        if combine_media {
            let media = enc.max(dec);
            enc = media;
            dec = media;
        }
        GpuFractions {
            // Render and compute are distinct engine classes sharing one graphics
            // metric in the UI. Taking the busiest engine class after per-engine
            // client aggregation keeps i915, xe, amdgpu, and v3d consistent and
            // avoids double-counting concurrent 3D + async-compute workloads.
            gfx: render.max(compute),
            enc,
            dec,
        }
    }
}

fn client_fractions(
    sample: &GpuClientSnapshot,
    previous: Option<&GpuClientSnapshot>,
) -> Option<EngineFractions> {
    // NVML reports an instantaneous utilization gauge rather than a cumulative counter.
    if let GpuDriverStats::NvidiaStats {
        gfx_percentage,
        enc_percentage,
        dec_percentage,
        ..
    } = sample.driver_stats
    {
        return Some(EngineFractions {
            render: gfx_percentage.fraction(),
            compute: 0.0,
            enc: enc_percentage.fraction(),
            dec: dec_percentage.fraction(),
        });
    }

    let previous = previous?;
    if sample.timestamp_ns < previous.timestamp_ns {
        return None;
    }
    let elapsed_ns = sample.timestamp_ns.saturating_sub(previous.timestamp_ns);

    Some(match (&sample.driver_stats, &previous.driver_stats) {
        (
            GpuDriverStats::AmdgpuStats {
                gfx: new_gfx,
                compute: new_compute,
                enc: new_enc,
                dec: new_dec,
                ..
            },
            GpuDriverStats::AmdgpuStats {
                gfx: old_gfx,
                compute: old_compute,
                enc: old_enc,
                dec: old_dec,
                ..
            },
        ) => EngineFractions {
            render: new_gfx.fraction(*old_gfx, elapsed_ns),
            compute: new_compute.fraction(*old_compute, elapsed_ns),
            enc: new_enc.fraction(*old_enc, elapsed_ns),
            dec: new_dec.fraction(*old_dec, elapsed_ns),
        },
        (
            GpuDriverStats::I915Stats {
                render: new_render,
                compute: new_compute,
                video: new_video,
                ..
            },
            GpuDriverStats::I915Stats {
                render: old_render,
                compute: old_compute,
                video: old_video,
                ..
            },
        ) => {
            let video = new_video.fraction(*old_video, elapsed_ns);
            EngineFractions {
                render: new_render.fraction(*old_render, elapsed_ns),
                compute: new_compute.fraction(*old_compute, elapsed_ns),
                // Resources treats Intel media engines as combined encode/decode.
                enc: video,
                dec: video,
            }
        }
        (
            GpuDriverStats::V3dStats {
                render: new_render,
                compute: new_compute,
                ..
            },
            GpuDriverStats::V3dStats {
                render: old_render,
                compute: old_compute,
                ..
            },
        ) => EngineFractions {
            render: new_render.fraction(*old_render, elapsed_ns),
            compute: new_compute.fraction(*old_compute, elapsed_ns),
            ..Default::default()
        },
        (
            GpuDriverStats::PanthorStats { gfx: new_gfx, .. },
            GpuDriverStats::PanthorStats { gfx: old_gfx, .. },
        ) => EngineFractions {
            render: new_gfx.fraction(*old_gfx, elapsed_ns),
            ..Default::default()
        },
        (
            GpuDriverStats::XeStats {
                render: new_render,
                compute: new_compute,
                video: new_video,
                ..
            },
            GpuDriverStats::XeStats {
                render: old_render,
                compute: old_compute,
                video: old_video,
                ..
            },
        ) => {
            // Engine utilization is delta(busy_cycles) / (delta(total_cycles) * capacity).
            // Total-cycle counters are timing references and must not be summed across clients.
            let engine_fraction = |new: Option<EngineCycles>, old: Option<EngineCycles>| {
                new.zip(old).map(|(n, o)| n.fraction(o)).unwrap_or_default()
            };
            let video = engine_fraction(*new_video, *old_video);
            EngineFractions {
                render: engine_fraction(*new_render, *old_render),
                compute: engine_fraction(*new_compute, *old_compute),
                // Resources treats Intel Xe media engines as combined encode/decode.
                enc: video,
                dec: video,
            }
        }
        _ => return None,
    })
}

/// Aggregates client snapshots across processes or GPUs, counting each client once
/// for both utilization and memory.
#[derive(Default)]
pub struct GpuUsageAccumulator {
    seen: HashSet<(GpuIdentifier, GpuClientId)>,
    engines: BTreeMap<GpuIdentifier, EngineFractions>,
    combined_media: HashSet<GpuIdentifier>,
    mem_bytes: u64,
}

impl GpuUsageAccumulator {
    pub fn add(
        &mut self,
        gpu: GpuIdentifier,
        new: &GpuClientSnapshots,
        old: &GpuClientSnapshots,
        combine_media: bool,
    ) {
        for (id, sample) in &new.clients {
            self.add_client(gpu, *id, sample, old.clients.get(id), combine_media);
        }
    }

    pub fn add_client(
        &mut self,
        gpu: GpuIdentifier,
        id: GpuClientId,
        sample: &GpuClientSnapshot,
        previous: Option<&GpuClientSnapshot>,
        combine_media: bool,
    ) {
        if !self.seen.insert((gpu, id)) {
            return; // Shared file descriptors are reported by several processes.
        }
        if combine_media {
            self.combined_media.insert(gpu);
        }
        if let Some(mem) = sample.driver_stats.mem() {
            self.mem_bytes = self.mem_bytes.saturating_add(mem);
        }
        if let Some(fractions) = client_fractions(sample, previous) {
            self.engines.entry(gpu).or_default().add_assign(fractions);
        }
    }

    #[must_use]
    pub fn fractions(&self) -> GpuFractions {
        let mut result = GpuFractions::default();
        for (gpu, engines) in &self.engines {
            let gpu_fractions = engines.into_gpu_fractions(self.combined_media.contains(gpu));
            result.gfx += gpu_fractions.gfx;
            result.enc += gpu_fractions.enc;
            result.dec += gpu_fractions.dec;
        }
        result
    }

    #[must_use]
    pub fn mem_bytes(&self) -> u64 {
        self.mem_bytes
    }

    #[must_use]
    pub fn summary(&self) -> GpuUsageSummary {
        GpuUsageSummary {
            fractions: self.fractions().clamped(),
            mem_bytes: self.mem_bytes,
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct GpuUsageTable {
    current: BTreeMap<GpuIdentifier, GpuClientSnapshots>,
    last: BTreeMap<GpuIdentifier, GpuClientSnapshots>,
    combined_media: Vec<GpuIdentifier>,
}

impl GpuUsageTable {
    #[must_use]
    pub fn new(combined_media: Vec<GpuIdentifier>) -> Self {
        Self {
            current: BTreeMap::new(),
            last: BTreeMap::new(),
            combined_media,
        }
    }

    fn is_combined_media(&self, gpu: GpuIdentifier) -> bool {
        self.combined_media.contains(&gpu)
    }

    pub fn merge_tick(&mut self, data: &[ProcessData]) {
        let mut current: BTreeMap<GpuIdentifier, GpuClientSnapshots> = BTreeMap::new();

        for process_data in data {
            for (gpu, stats) in &process_data.gpu_usage_stats {
                let gpu_entry = current.entry(*gpu).or_default();
                for (&client_id, &sample) in &stats.clients {
                    gpu_entry.merge_observation(client_id, sample);
                }
            }
        }

        for (gpu, entry) in &mut current {
            if let Some(previous) = self.current.get(gpu) {
                entry.retain_busy_high_water(previous);
            }
        }

        self.last = std::mem::take(&mut self.current);
        self.current = current;
    }

    #[must_use]
    pub fn fractions(&self, gpu: GpuIdentifier) -> GpuFractions {
        let Some(current) = self.current.get(&gpu) else {
            return GpuFractions::default();
        };
        let empty = GpuClientSnapshots::default();
        let last = self.last.get(&gpu).unwrap_or(&empty);
        let mut fractions = current.fractions(last).clamped();
        if self.is_combined_media(gpu) {
            let media = fractions.enc.max(fractions.dec);
            fractions.enc = media;
            fractions.dec = media;
        }
        fractions
    }

    pub fn accumulate(
        &self,
        gpu_stats: &BTreeMap<GpuIdentifier, GpuClientSnapshots>,
        usage: &mut GpuUsageAccumulator,
    ) {
        for (gpu, snapshots) in gpu_stats {
            let Some(current) = self.current.get(gpu) else {
                continue;
            };
            let combine_media = self.is_combined_media(*gpu);
            let last = self.last.get(gpu);
            for client_id in snapshots.clients.keys() {
                if let Some(new) = current.clients.get(client_id) {
                    let old = last.and_then(|gpu_old| gpu_old.clients.get(client_id));
                    usage.add_client(*gpu, *client_id, new, old, combine_media);
                }
            }
        }
    }

    #[must_use]
    pub fn vram(&self, gpu: GpuIdentifier) -> u64 {
        self.current
            .get(&gpu)
            .map_or(0, GpuClientSnapshots::vram_usage)
    }
}

/// Raw driver statistics: cumulative counters and instantaneous gauges.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord)]
pub enum GpuDriverStats {
    AmdgpuStats {
        gfx: EngineNs,
        compute: EngineNs,
        enc: EngineNs,
        dec: EngineNs,
        mem_bytes: u64,
        vram_bytes: Option<u64>,
    },
    I915Stats {
        render: EngineNs,
        compute: EngineNs,
        video: EngineNs,
        mem_bytes: u64,
        vram_bytes: Option<u64>,
    },
    NvidiaStats {
        gfx_percentage: IntegerPercentage,
        enc_percentage: IntegerPercentage,
        dec_percentage: IntegerPercentage,
        mem_bytes: u64,
    },
    V3dStats {
        render: EngineNs,
        compute: EngineNs,
        mem_bytes: u64,
    },
    PanthorStats {
        gfx: EngineNs,
        mem_bytes: u64,
    },
    XeStats {
        render: Option<EngineCycles>,
        compute: Option<EngineCycles>,
        video: Option<EngineCycles>,
        mem_bytes: u64,
        vram_bytes: Option<u64>,
    },
}

impl GpuDriverStats {
    #[must_use]
    pub fn mem(&self) -> Option<u64> {
        match self {
            Self::AmdgpuStats { mem_bytes, .. }
            | Self::NvidiaStats { mem_bytes, .. }
            | Self::V3dStats { mem_bytes, .. }
            | Self::PanthorStats { mem_bytes, .. }
            | Self::XeStats { mem_bytes, .. }
            | Self::I915Stats { mem_bytes, .. } => Some(*mem_bytes),
        }
    }

    /// Device-local VRAM bytes when the driver reports dedicated VRAM regions
    /// (`local*` on i915, `vram*` on xe/amdgpu, or NVML VRAM). `None` on
    /// integrated/UMA GPUs that only expose host/shared memory regions.
    #[must_use]
    pub fn vram(&self) -> Option<u64> {
        match self {
            Self::AmdgpuStats { vram_bytes, .. }
            | Self::I915Stats { vram_bytes, .. }
            | Self::XeStats { vram_bytes, .. } => *vram_bytes,
            Self::NvidiaStats { mem_bytes, .. } => Some(*mem_bytes),
            Self::V3dStats { .. } | Self::PanthorStats { .. } => None,
        }
    }

    fn xe_has_missing_cycles(&self) -> bool {
        matches!(
            self,
            Self::XeStats { render: None, .. }
                | Self::XeStats { compute: None, .. }
                | Self::XeStats { video: None, .. }
        )
    }

    fn xe_has_no_cycles(&self) -> bool {
        matches!(
            self,
            Self::XeStats {
                render: None,
                compute: None,
                video: None,
                ..
            }
        )
    }

    /// Fill `None` Xe engine slots from another observation of the same client
    /// within the same scan tick. Returns `true` if any slot was populated.
    fn fill_missing_cycles(&mut self, other: &Self) -> bool {
        let (
            Self::XeStats {
                render,
                compute,
                video,
                ..
            },
            Self::XeStats {
                render: other_render,
                compute: other_compute,
                video: other_video,
                ..
            },
        ) = (self, other)
        else {
            return false;
        };

        let mut changed = false;
        if render.is_none() && other_render.is_some() {
            *render = *other_render;
            changed = true;
        }
        if compute.is_none() && other_compute.is_some() {
            *compute = *other_compute;
            changed = true;
        }
        if video.is_none() && other_video.is_some() {
            *video = *other_video;
            changed = true;
        }
        changed
    }

    /// Keep busy counters monotonic within one client, without mixing clock samples.
    fn retain_busy_high_water(&mut self, old: &Self) {
        match (self, old) {
            (
                Self::AmdgpuStats {
                    gfx,
                    compute,
                    enc,
                    dec,
                    ..
                },
                Self::AmdgpuStats {
                    gfx: old_gfx,
                    compute: old_compute,
                    enc: old_enc,
                    dec: old_dec,
                    ..
                },
            ) => {
                gfx.retain_high_water(*old_gfx);
                compute.retain_high_water(*old_compute);
                enc.retain_high_water(*old_enc);
                dec.retain_high_water(*old_dec);
            }
            (
                Self::I915Stats {
                    render,
                    compute,
                    video,
                    ..
                },
                Self::I915Stats {
                    render: old_render,
                    compute: old_compute,
                    video: old_video,
                    ..
                },
            ) => {
                render.retain_high_water(*old_render);
                compute.retain_high_water(*old_compute);
                video.retain_high_water(*old_video);
            }
            (
                Self::V3dStats {
                    render, compute, ..
                },
                Self::V3dStats {
                    render: old_render,
                    compute: old_compute,
                    ..
                },
            ) => {
                render.retain_high_water(*old_render);
                compute.retain_high_water(*old_compute);
            }
            (
                Self::PanthorStats { gfx, .. },
                Self::PanthorStats { gfx: old_gfx, .. },
            ) => gfx.retain_high_water(*old_gfx),
            (
                Self::XeStats {
                    render,
                    compute,
                    video,
                    ..
                },
                Self::XeStats {
                    render: old_render,
                    compute: old_compute,
                    video: old_video,
                    ..
                },
            ) => {
                retain_cycles_high_water(render, *old_render);
                retain_cycles_high_water(compute, *old_compute);
                retain_cycles_high_water(video, *old_video);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    fn xe(render: u64, compute: u64, total: u64) -> GpuDriverStats {
        GpuDriverStats::XeStats {
            render: Some(EngineCycles::new(render, total, 1)),
            compute: Some(EngineCycles::new(compute, total, 1)),
            video: Some(EngineCycles::new(0, total, 1)),
            mem_bytes: 0,
            vram_bytes: None,
        }
    }

    fn samples(rows: &[(u64, GpuDriverStats)], timestamp_ms: u64) -> GpuClientSnapshots {
        GpuClientSnapshots {
            clients: rows
                .iter()
                .map(|(id, driver_stats)| {
                    (
                        GpuClientId::Drm(*id),
                        GpuClientSnapshot {
                            driver_stats: *driver_stats,
                            timestamp_ns: timestamp_ms * MS,
                        },
                    )
                })
                .collect(),
        }
    }

    fn assert_fraction(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 0.00001,
            "{actual} != {expected}"
        );
    }

    #[test]
    fn active_client_survives_idle_clients() {
        let old = samples(
            &[
                (263, xe(0, 0, 1_526_476_827_990)),
                (265, xe(0, 0, 1_526_476_833_406)),
                (266, xe(1_567_766_235, 0, 1_526_476_837_237)),
                (267, xe(1_379, 0, 1_526_476_850_747)),
            ],
            0,
        );
        let new = samples(
            &[
                (263, xe(0, 0, 1_526_515_372_448)),
                (265, xe(0, 0, 1_526_515_378_162)),
                (266, xe(1_585_206_254, 0, 1_526_515_381_674)),
                (267, xe(1_379, 0, 1_526_515_395_868)),
            ],
            2007,
        );
        assert_fraction(new.fractions(&old).gfx, 17_440_019.0 / 38_544_437.0);
    }

    #[test]
    fn xe_engine_capacity_normalizes_compute_and_media() {
        let old = samples(
            &[(
                1,
                GpuDriverStats::XeStats {
                    render: Some(EngineCycles::new(0, 1000, 1)),
                    compute: Some(EngineCycles::new(0, 1000, 4)),
                    video: Some(EngineCycles::new(0, 1000, 2)),
                    mem_bytes: 0,
                    vram_bytes: None,
                },
            )],
            0,
        );
        // 1 of 4 compute engines busy (100/100 cycles -> 25%),
        // 1 of 2 vcs engines busy (100/100 -> 50%).
        let new = samples(
            &[(
                1,
                GpuDriverStats::XeStats {
                    render: Some(EngineCycles::new(0, 1100, 1)),
                    compute: Some(EngineCycles::new(100, 1100, 4)),
                    video: Some(EngineCycles::new(100, 1100, 2)),
                    mem_bytes: 0,
                    vram_bytes: None,
                },
            )],
            1000,
        );
        let fracs = new.fractions(&old);
        assert_fraction(fracs.gfx, 0.25);
        assert_fraction(fracs.enc, 0.5);
        assert_fraction(fracs.dec, 0.5);
    }

    #[test]
    fn xe_missing_cycles_preserve_last_valid_baseline_on_recovery() {
        let tick1 = samples(&[(1, xe(1000, 0, 10000))], 1000);
        // Tick 2: kernel omitted cycle fields (e.g. engine could not be woken).
        let mut tick2 = samples(
            &[(
                1,
                GpuDriverStats::XeStats {
                    render: None,
                    compute: None,
                    video: None,
                    mem_bytes: 0,
                    vram_bytes: None,
                },
            )],
            2000,
        );
        tick2.retain_busy_high_water(&tick1);
        assert_fraction(tick2.fractions(&tick1).gfx, 0.0);

        // Tick 3: cycle fields return; delta must be computed against tick 1 (80/200 = 40%),
        // NOT against zero (1080/10200 = 10.59%).
        let mut tick3 = samples(&[(1, xe(1080, 0, 10200))], 3000);
        tick3.retain_busy_high_water(&tick2);
        assert_fraction(tick3.fractions(&tick2).gfx, 0.4);
    }

    #[test]
    fn xe_initial_missing_cycles_establish_baseline_on_first_valid_sample() {
        let tick1 = samples(
            &[(
                1,
                GpuDriverStats::XeStats {
                    render: None,
                    compute: None,
                    video: None,
                    mem_bytes: 0,
                    vram_bytes: None,
                },
            )],
            1000,
        );
        let mut tick2 = samples(&[(1, xe(1080, 0, 10200))], 2000);
        tick2.retain_busy_high_water(&tick1);
        assert_fraction(tick2.fractions(&tick1).gfx, 0.0);

        let mut tick3 = samples(&[(1, xe(1120, 0, 10300))], 3000);
        tick3.retain_busy_high_water(&tick2);
        assert_fraction(tick3.fractions(&tick2).gfx, 0.4);
    }

    #[test]
    fn xe_same_tick_merge_prefers_present_cycles_over_omitted_ones() {
        let omitted = GpuDriverStats::XeStats {
            render: None,
            compute: None,
            video: None,
            mem_bytes: 4096,
            vram_bytes: Some(4096),
        };
        let valid = xe(1080, 0, 10200);
        let mut snapshots = GpuClientSnapshots::default();
        snapshots.merge_observation(
            GpuClientId::Drm(7),
            GpuClientSnapshot {
                driver_stats: omitted,
                timestamp_ns: 1000 * MS,
            },
        );
        snapshots.merge_observation(
            GpuClientId::Drm(7),
            GpuClientSnapshot {
                driver_stats: valid,
                timestamp_ns: 1005 * MS,
            },
        );
        let merged = snapshots.clients[&GpuClientId::Drm(7)];
        assert_eq!(merged.timestamp_ns, 1005 * MS);
        let GpuDriverStats::XeStats { render, .. } = merged.driver_stats else {
            panic!();
        };
        assert_eq!(render, Some(EngineCycles::new(1080, 10200, 1)));
    }

    #[test]
    fn i915_uses_capacity_and_max_across_render_and_compute() {
        let old = samples(
            &[(
                1,
                GpuDriverStats::I915Stats {
                    render: EngineNs::new(0, 1),
                    compute: EngineNs::new(0, 4),
                    video: EngineNs::new(0, 2),
                    mem_bytes: 0,
                    vram_bytes: None,
                },
            )],
            1000,
        );
        let new = samples(
            &[(
                1,
                GpuDriverStats::I915Stats {
                    render: EngineNs::new(400_000_000, 1),
                    compute: EngineNs::new(2_000_000_000, 4), // 2s / (1s * 4) = 0.5
                    video: EngineNs::new(600_000_000, 2),     // 0.3
                    mem_bytes: 0,
                    vram_bytes: None,
                },
            )],
            2000,
        );
        let fracs = new.fractions(&old);
        assert_fraction(fracs.gfx, 0.5);
        assert_fraction(fracs.enc, 0.3);
        assert_fraction(fracs.dec, 0.3);
    }

    #[test]
    fn vram_usage_separates_discrete_vram_from_host_memory_and_falls_back_on_igpu() {
        let discrete = samples(
            &[
                (
                    1,
                    GpuDriverStats::I915Stats {
                        render: EngineNs::default(),
                        compute: EngineNs::default(),
                        video: EngineNs::default(),
                        mem_bytes: 200,
                        vram_bytes: Some(128),
                    },
                ),
                (
                    2,
                    GpuDriverStats::I915Stats {
                        render: EngineNs::default(),
                        compute: EngineNs::default(),
                        video: EngineNs::default(),
                        mem_bytes: 100,
                        vram_bytes: Some(64),
                    },
                ),
            ],
            1000,
        );
        assert_eq!(discrete.mem(), Some(300));
        assert_eq!(discrete.vram_usage(), 192);

        let integrated = samples(
            &[(
                1,
                GpuDriverStats::I915Stats {
                    render: EngineNs::default(),
                    compute: EngineNs::default(),
                    video: EngineNs::default(),
                    mem_bytes: 256,
                    vram_bytes: None,
                },
            )],
            1000,
        );
        assert_eq!(integrated.mem(), Some(256));
        assert_eq!(integrated.vram_usage(), 256);
    }

    #[test]
    fn independent_clients_add_usage_without_adding_clock_denominators() {
        let old = samples(
            &[
                (1, xe(1000, 0, 1000)),
                (2, xe(0, 0, 1000)),
                (3, xe(0, 0, 1000)),
            ],
            0,
        );
        let new = samples(
            &[
                (1, xe(1060, 0, 1100)),
                (2, xe(20, 0, 1100)),
                (3, xe(0, 0, 1100)),
            ],
            1000,
        );
        assert_fraction(new.fractions(&old).gfx, 0.8);
    }

    #[test]
    fn per_client_and_per_gpu_jitter_are_clamped_before_multi_gpu_sum() {
        let old = samples(&[(1, xe(0, 0, 100)), (2, xe(0, 0, 100))], 0);
        let new = samples(&[(1, xe(120, 0, 200)), (2, xe(30, 0, 200))], 1000);
        assert_fraction(new.fractions(&old).gfx, 1.0);

        let mut acc = GpuUsageAccumulator::default();
        acc.add(GpuIdentifier::Enumerator(0), &new, &old, false);
        acc.add(GpuIdentifier::Enumerator(1), &new, &old, false);
        assert_fraction(acc.fractions().gfx, 2.0);
        assert_fraction(acc.fractions().clamped().gfx, 1.0);
    }

    #[test]
    fn duplicates_across_processes_count_once_and_gpu_ids_remain_distinct() {
        let old = samples(&[(1, xe(0, 0, 100))], 0);
        let new = samples(&[(1, xe(60, 0, 200))], 1000);
        let mut usage = GpuUsageAccumulator::default();
        usage.add(GpuIdentifier::Enumerator(0), &new, &old, false);
        usage.add(GpuIdentifier::Enumerator(0), &new, &old, false);
        assert_fraction(usage.fractions().gfx, 0.6);
        usage.add(GpuIdentifier::Enumerator(1), &new, &old, false);
        assert_fraction(usage.fractions().gfx, 1.2);
    }

    #[test]
    fn render_and_compute_are_combined_after_client_aggregation() {
        let old_a = samples(&[(1, xe(0, 0, 100))], 0);
        let new_a = samples(&[(1, xe(60, 0, 200))], 1000);
        let old_b = samples(&[(2, xe(0, 0, 100))], 0);
        let new_b = samples(&[(2, xe(0, 60, 200))], 1000);
        let mut usage = GpuUsageAccumulator::default();
        usage.add(GpuIdentifier::default(), &new_a, &old_a, false);
        usage.add(GpuIdentifier::default(), &new_b, &old_b, false);
        assert_fraction(usage.fractions().gfx, 0.6);
    }

    #[test]
    fn client_turnover_does_not_create_spikes_or_hide_surviving_load() {
        let old = samples(&[(1, xe(10000, 0, 100)), (2, xe(100, 0, 100))], 0);
        let new = samples(&[(2, xe(180, 0, 200)), (3, xe(9000, 0, 200))], 1000);
        assert_fraction(new.fractions(&old).gfx, 0.8);
    }

    #[test]
    fn busy_counter_regression_does_not_double_count_recovery() {
        let old = samples(&[(1, xe(100, 0, 1000))], 0);
        let mut regressed = samples(&[(1, xe(90, 0, 1100))], 1000);
        regressed.retain_busy_high_water(&old);
        assert_fraction(regressed.fractions(&old).gfx, 0.0);
        let mut recovered = samples(&[(1, xe(110, 0, 1200))], 2000);
        recovered.retain_busy_high_water(&regressed);
        assert_fraction(recovered.fractions(&regressed).gfx, 0.1);
    }

    #[test]
    fn gpu_clock_reset_starts_a_new_baseline() {
        let old = samples(&[(1, xe(1000, 0, 2000))], 0);
        let mut reset = samples(&[(1, xe(10, 0, 100))], 1000);
        reset.retain_busy_high_water(&old);
        assert_fraction(reset.fractions(&old).gfx, 0.0);
        let mut next = samples(&[(1, xe(60, 0, 200))], 2000);
        next.retain_busy_high_water(&reset);
        assert_fraction(next.fractions(&reset).gfx, 0.5);
    }

    #[test]
    fn ns_clients_keep_separate_lifetimes_and_sampling_intervals() {
        let stats = |n| GpuDriverStats::I915Stats {
            render: EngineNs::new(n, 1),
            compute: EngineNs::default(),
            video: EngineNs::default(),
            mem_bytes: 0,
            vram_bytes: None,
        };
        let old = samples(
            &[(1, stats(100_000_000_000)), (2, stats(10_000_000_000))],
            1000,
        );
        let new = samples(
            &[(1, stats(100_020_000_000)), (2, stats(10_800_000_000))],
            2000,
        );
        assert_fraction(new.fractions(&old).gfx, 0.82);
    }

    #[test]
    fn combined_media_engines_are_combined_at_fraction_level_without_hiding_activity() {
        let stats = |enc_ns, enc_cap, dec_ns, dec_cap| GpuDriverStats::AmdgpuStats {
            gfx: EngineNs::default(),
            compute: EngineNs::default(),
            enc: EngineNs::new(enc_ns, enc_cap),
            dec: EngineNs::new(dec_ns, dec_cap),
            mem_bytes: 0,
            vram_bytes: None,
        };
        let old = samples(
            &[
                (1, stats(1_000_000_000, 2, 200_000_000, 1)),
                (2, stats(0, 2, 0, 2)),
            ],
            1000,
        );
        let new = samples(
            &[
                (1, stats(1_000_000_000, 2, 700_000_000, 1)),
                (2, stats(600_000_000, 2, 0, 2)),
            ],
            2000,
        );
        let mut usage = GpuUsageAccumulator::default();
        usage.add(GpuIdentifier::Enumerator(0), &new, &old, true);
        assert_fraction(usage.fractions().enc, 0.5);
        assert_fraction(usage.fractions().dec, 0.5);
    }

    #[test]
    fn nvidia_and_v3d_fractions_and_equal_timestamp_gauge_work() {
        let nv_old = GpuClientSnapshots {
            clients: BTreeMap::from([(
                GpuClientId::Process(42),
                GpuClientSnapshot {
                    driver_stats: GpuDriverStats::NvidiaStats {
                        gfx_percentage: IntegerPercentage::try_new(10).unwrap(),
                        enc_percentage: IntegerPercentage::try_new(20).unwrap(),
                        dec_percentage: IntegerPercentage::try_new(30).unwrap(),
                        mem_bytes: 1024,
                    },
                    timestamp_ns: 1000 * MS,
                },
            )]),
        };
        let nv_new = GpuClientSnapshots {
            clients: BTreeMap::from([(
                GpuClientId::Process(42),
                GpuClientSnapshot {
                    driver_stats: GpuDriverStats::NvidiaStats {
                        gfx_percentage: IntegerPercentage::try_new(45).unwrap(),
                        enc_percentage: IntegerPercentage::try_new(15).unwrap(),
                        dec_percentage: IntegerPercentage::try_new(60).unwrap(),
                        mem_bytes: 2048,
                    },
                    timestamp_ns: 1000 * MS,
                },
            )]),
        };
        let nv_fracs = nv_new.fractions(&nv_old);
        assert_fraction(nv_fracs.gfx, 0.45);
        assert_fraction(nv_fracs.enc, 0.15);
        assert_fraction(nv_fracs.dec, 0.60);

        let v3d_old = samples(
            &[(
                1,
                GpuDriverStats::V3dStats {
                    render: EngineNs::new(100_000_000, 2),
                    compute: EngineNs::new(0, 1),
                    mem_bytes: 4096,
                },
            )],
            1000,
        );
        let v3d_new = samples(
            &[(
                1,
                GpuDriverStats::V3dStats {
                    render: EngineNs::new(900_000_000, 2),
                    compute: EngineNs::new(600_000_000, 1),
                    mem_bytes: 8192,
                },
            )],
            2000,
        );
        assert_fraction(v3d_new.fractions(&v3d_old).gfx, 0.6);

        let panthor_old = samples(
            &[(
                1,
                GpuDriverStats::PanthorStats {
                    gfx: EngineNs::new(100_000_000, 1),
                    mem_bytes: 4096,
                },
            )],
            1000,
        );
        let panthor_new = samples(
            &[(
                1,
                GpuDriverStats::PanthorStats {
                    gfx: EngineNs::new(700_000_000, 1),
                    mem_bytes: 8192,
                },
            )],
            2000,
        );
        assert_fraction(panthor_new.fractions(&panthor_old).gfx, 0.6);
    }

    #[test]
    fn duplicate_observations_keep_the_first_complete_sample() {
        let mut snapshots = GpuClientSnapshots::default();
        snapshots.insert_client(GpuClientId::Drm(7), xe(100, 0, 1000));
        let first_timestamp = snapshots.clients[&GpuClientId::Drm(7)].timestamp_ns;
        snapshots.insert_client(GpuClientId::Drm(7), xe(200, 0, 2000));
        let sample = &snapshots.clients[&GpuClientId::Drm(7)];
        assert_eq!(sample.driver_stats, xe(100, 0, 1000));
        assert_eq!(sample.timestamp_ns, first_timestamp);
    }

    #[test]
    fn first_tick_nvidia_gauge_reports_immediately_while_new_drm_client_is_zero() {
        let empty = GpuClientSnapshots::default();
        let nv_snap = GpuClientSnapshot {
            driver_stats: GpuDriverStats::NvidiaStats {
                gfx_percentage: IntegerPercentage::try_new(80).unwrap(),
                enc_percentage: IntegerPercentage::try_new(25).unwrap(),
                dec_percentage: IntegerPercentage::try_new(50).unwrap(),
                mem_bytes: 4096,
            },
            timestamp_ns: 1000 * MS,
        };
        let nv_new = GpuClientSnapshots {
            clients: BTreeMap::from([(GpuClientId::Process(42), nv_snap)]),
        };
        let nv_fracs = nv_new.fractions(&empty);
        assert_fraction(nv_fracs.gfx, 0.80);
        assert_fraction(nv_fracs.enc, 0.25);
        assert_fraction(nv_fracs.dec, 0.50);

        let drm_new = samples(&[(7, xe(500, 0, 1000))], 1000);
        let drm_fracs = drm_new.fractions(&empty);
        assert_fraction(drm_fracs.gfx, 0.0);
        assert_fraction(drm_fracs.enc, 0.0);
        assert_fraction(drm_fracs.dec, 0.0);

        let mut acc = GpuUsageAccumulator::default();
        acc.add(GpuIdentifier::Enumerator(0), &nv_new, &empty, false);
        acc.add(GpuIdentifier::Enumerator(1), &drm_new, &empty, false);
        let acc_fracs = acc.fractions();
        assert_fraction(acc_fracs.gfx, 0.80);
        assert_fraction(acc_fracs.enc, 0.25);
        assert_fraction(acc_fracs.dec, 0.50);
        assert_eq!(acc.mem_bytes(), 4096);

        let mut direct_acc = GpuUsageAccumulator::default();
        direct_acc.add_client(
            GpuIdentifier::Enumerator(0),
            GpuClientId::Process(42),
            &nv_snap,
            None,
            false,
        );
        direct_acc.add_client(
            GpuIdentifier::Enumerator(1),
            GpuClientId::Drm(7),
            &drm_new.clients[&GpuClientId::Drm(7)],
            None,
            false,
        );
        let direct_fracs = direct_acc.fractions();
        assert_fraction(direct_fracs.gfx, 0.80);
        assert_fraction(direct_fracs.enc, 0.25);
        assert_fraction(direct_fracs.dec, 0.50);
    }

    fn table_process(
        pid: libc::pid_t,
        gpu: GpuIdentifier,
        clients: &[(u64, GpuDriverStats, u64)],
    ) -> ProcessData {
        let mut snapshots = GpuClientSnapshots::default();
        for &(id, driver_stats, timestamp_ms) in clients {
            snapshots.clients.insert(
                GpuClientId::Drm(id),
                GpuClientSnapshot {
                    driver_stats,
                    timestamp_ns: timestamp_ms * MS,
                },
            );
        }
        ProcessData {
            pid,
            comm: format!("proc-{pid}"),
            gpu_usage_stats: BTreeMap::from([(gpu, snapshots)]),
            ..Default::default()
        }
    }

    fn xe_client(
        render: u64,
        total: u64,
        mem_bytes: u64,
        vram_bytes: Option<u64>,
    ) -> GpuDriverStats {
        GpuDriverStats::XeStats {
            render: Some(EngineCycles::new(render, total, 1)),
            compute: None,
            video: None,
            mem_bytes,
            vram_bytes,
        }
    }

    fn amd_client(enc_ns: u64, dec_ns: u64) -> GpuDriverStats {
        GpuDriverStats::AmdgpuStats {
            gfx: EngineNs::default(),
            compute: EngineNs::default(),
            enc: EngineNs::new(enc_ns, 1),
            dec: EngineNs::new(dec_ns, 1),
            mem_bytes: 0,
            vram_bytes: None,
        }
    }

    #[test]
    fn table_rolls_ticks_and_deduplicates_shared_clients() {
        let gpu = GpuIdentifier::Enumerator(0);
        let mut table = GpuUsageTable::default();

        let tick1 = vec![
            table_process(1, gpu, &[(7, xe_client(100, 1000, 4096, Some(128)), 1000)]),
            table_process(2, gpu, &[(7, xe_client(120, 1000, 4096, Some(128)), 1000)]),
        ];
        table.merge_tick(&tick1);

        assert_fraction(table.fractions(gpu).gfx, 0.0);
        assert_eq!(table.vram(gpu), 128);
        let mut usage = GpuUsageAccumulator::default();
        table.accumulate(&tick1[0].gpu_usage_stats, &mut usage);
        table.accumulate(&tick1[1].gpu_usage_stats, &mut usage);
        assert_eq!(usage.mem_bytes(), 4096);
        assert_fraction(usage.fractions().gfx, 0.0);

        let tick2 = vec![
            table_process(1, gpu, &[(7, xe_client(600, 2000, 4096, Some(128)), 2000)]),
            table_process(2, gpu, &[(7, xe_client(600, 2000, 4096, Some(128)), 2000)]),
        ];
        table.merge_tick(&tick2);
        assert_fraction(table.fractions(gpu).gfx, 0.5);
        let mut usage = GpuUsageAccumulator::default();
        table.accumulate(&tick2[0].gpu_usage_stats, &mut usage);
        table.accumulate(&tick2[1].gpu_usage_stats, &mut usage);
        assert_eq!(usage.mem_bytes(), 4096);

        let tick3 = vec![table_process(
            1,
            gpu,
            &[(7, xe_client(500, 3000, 4096, Some(128)), 3000)],
        )];
        table.merge_tick(&tick3);
        assert_fraction(table.fractions(gpu).gfx, 0.0);
    }

    #[test]
    fn table_combines_media_only_for_listed_gpus() {
        let gpu = GpuIdentifier::Enumerator(0);
        let tick1 = vec![table_process(
            1,
            gpu,
            &[(5, amd_client(1_000_000_000, 200_000_000), 1000)],
        )];
        let tick2 = vec![table_process(
            1,
            gpu,
            &[(5, amd_client(1_000_000_000, 700_000_000), 2000)],
        )];

        let mut combined = GpuUsageTable::new(vec![gpu]);
        combined.merge_tick(&tick1);
        combined.merge_tick(&tick2);
        let fractions = combined.fractions(gpu);
        assert_fraction(fractions.enc, 0.5);
        assert_fraction(fractions.dec, 0.5);

        let mut plain = GpuUsageTable::default();
        plain.merge_tick(&tick1);
        plain.merge_tick(&tick2);
        let fractions = plain.fractions(gpu);
        assert_fraction(fractions.enc, 0.0);
        assert_fraction(fractions.dec, 0.5);
    }
}
