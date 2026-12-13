mod parse;
mod scan;

pub use scan::{FdinfoScratch, collect_drm_usage_stats};

use std::collections::BTreeMap;

use crate::gpu_usage::{GpuClientSnapshots, GpuIdentifier};
use crate::npu_usage::NpuUsageStats;
use crate::pci_slot::PciSlot;

#[derive(Debug, Default)]
pub struct DrmUsageStats {
    pub gpu: BTreeMap<GpuIdentifier, GpuClientSnapshots>,
    pub npu: BTreeMap<PciSlot, NpuUsageStats>,
}
