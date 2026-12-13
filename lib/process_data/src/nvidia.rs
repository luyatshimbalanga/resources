use std::collections::{BTreeMap, HashMap};
use std::str::FromStr;

use anyhow::{Context, Result};
use lazy_regex::Lazy;
use log::{debug, warn};
use nvml_wrapper::enums::device::UsedGpuMemory;
use nvml_wrapper::error::NvmlError;
use nvml_wrapper::struct_wrappers::device::{ProcessInfo, ProcessUtilizationSample};
use nvml_wrapper::{Device, Nvml};

use crate::gpu_usage::{GpuClientId, GpuClientSnapshots, GpuDriverStats, GpuIdentifier};
use crate::pci_slot::PciSlot;
use crate::units::IntegerPercentage;
use crate::util::unix_as_millis;

static NVML: Lazy<Result<Nvml, NvmlError>> = Lazy::new(|| {
    debug!("Initializing connection to NVML…");
    Nvml::init().inspect_err(|err| warn!("Unable to connect to NVML: {err}"))
});

static NVML_DEVICES: Lazy<Vec<(PciSlot, Device)>> = Lazy::new(|| {
    let Ok(nvml) = NVML.as_ref() else {
        return Vec::new();
    };

    debug!("Looking for NVIDIA devices…");
    let device_count = nvml.device_count().unwrap_or(0);
    let mut return_vec = Vec::with_capacity(device_count as usize);
    for i in 0..device_count {
        let Ok(gpu) = nvml.device_by_index(i) else {
            continue;
        };
        let Ok(pci_slot) = gpu.pci_info().map(|pci_info| pci_info.bus_id) else {
            continue;
        };
        let Ok(pci_slot) = PciSlot::from_str(&pci_slot) else {
            continue;
        };
        debug!(
            "Found {} at {}",
            gpu.name().unwrap_or("N/A".into()),
            pci_slot
        );
        return_vec.push((pci_slot, gpu));
    }
    return_vec
});

#[derive(Debug, Default)]
pub struct NvidiaSnapshot {
    process_stats: HashMap<PciSlot, Vec<ProcessUtilizationSample>>,
    process_infos: HashMap<PciSlot, Vec<ProcessInfo>>,
}

fn sanitize_nvml_util(value: u32) -> u8 {
    if value <= 100 { value as u8 } else { 0 }
}

impl NvidiaSnapshot {
    #[must_use]
    pub fn new() -> Self {
        let mut process_stats = HashMap::with_capacity(NVML_DEVICES.len());
        let mut process_infos = HashMap::with_capacity(NVML_DEVICES.len());

        for (pci_slot, gpu) in NVML_DEVICES.iter() {
            process_stats.insert(
                *pci_slot,
                gpu.process_utilization_stats(
                    unix_as_millis()
                        .saturating_mul(1000)
                        .saturating_sub(5_000_000),
                )
                .unwrap_or_default(),
            );

            let mut comp_gfx_stats = gpu.running_graphics_processes().unwrap_or_default();
            comp_gfx_stats.extend(gpu.running_compute_processes().unwrap_or_default());
            process_infos.insert(*pci_slot, comp_gfx_stats);
        }

        Self {
            process_stats,
            process_infos,
        }
    }

    fn gpu_stats_for_slot(
        &self,
        pid: libc::pid_t,
        pci_slot: PciSlot,
    ) -> Result<Option<GpuClientSnapshots>> {
        let Ok(target_pid) = u32::try_from(pid) else {
            return Ok(None);
        };

        let this_process_stats = self
            .process_stats
            .get(&pci_slot)
            .context("couldn't find GPU with this PCI slot")?
            .iter()
            .filter(|process| process.pid == target_pid)
            .max_by_key(|stats| stats.timestamp)
            .map(|stats| {
                (
                    sanitize_nvml_util(stats.sm_util),
                    sanitize_nvml_util(stats.enc_util),
                    sanitize_nvml_util(stats.dec_util),
                )
            });

        let mut has_mem_info = false;
        let this_process_mem_stats: u64 = self
            .process_infos
            .get(&pci_slot)
            .context("couldn't find GPU with this PCI slot")?
            .iter()
            .filter(|process| process.pid == target_pid)
            .map(|stats| {
                has_mem_info = true;
                match stats.used_gpu_memory {
                    UsedGpuMemory::Unavailable => 0,
                    UsedGpuMemory::Used(bytes) => bytes,
                }
            })
            .sum();

        if this_process_stats.is_none() && !has_mem_info {
            return Ok(None);
        }

        let (gfx, enc, dec) = this_process_stats.unwrap_or_default();
        Ok(Some(GpuClientSnapshots::from_client(
            GpuClientId::Process(pid),
            GpuDriverStats::NvidiaStats {
                gfx_percentage: IntegerPercentage::try_new(gfx)?,
                mem_bytes: this_process_mem_stats,
                enc_percentage: IntegerPercentage::try_new(enc)?,
                dec_percentage: IntegerPercentage::try_new(dec)?,
            },
        )))
    }

    #[must_use]
    pub fn gpu_usage_stats_all(
        &self,
        pid: libc::pid_t,
    ) -> BTreeMap<GpuIdentifier, GpuClientSnapshots> {
        let mut return_map = BTreeMap::new();

        for (pci_slot, _) in NVML_DEVICES.iter() {
            if let Ok(Some(stats)) = self.gpu_stats_for_slot(pid, *pci_slot) {
                return_map.insert(GpuIdentifier::PciSlot(*pci_slot), stats);
            }
        }

        return_map
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn util_sample(
        pid: u32,
        timestamp: u64,
        sm_util: u32,
        enc_util: u32,
        dec_util: u32,
    ) -> ProcessUtilizationSample {
        ProcessUtilizationSample {
            pid,
            timestamp,
            sm_util,
            mem_util: 0,
            enc_util,
            dec_util,
        }
    }

    fn proc_info(pid: u32, used_gpu_memory: UsedGpuMemory) -> ProcessInfo {
        ProcessInfo {
            pid,
            used_gpu_memory,
            gpu_instance_id: None,
            compute_instance_id: None,
        }
    }

    fn test_slot() -> PciSlot {
        PciSlot::from_str("0000:01:00.0").unwrap()
    }

    #[test]
    fn multiple_samples_pick_latest_timestamp_without_summing() {
        let slot = test_slot();
        let snapshot = NvidiaSnapshot {
            process_stats: HashMap::from([(
                slot,
                vec![
                    util_sample(42, 1_000, 20, 10, 5),
                    util_sample(42, 3_000, 40, 15, 25),
                    util_sample(42, 2_000, 75, 30, 50),
                    util_sample(99, 9_000, 90, 90, 90),
                    util_sample(7, 100, 40, 0, 0),
                    util_sample(7, 300, 40, 0, 0),
                    util_sample(7, 200, 40, 0, 0),
                ],
            )]),
            process_infos: HashMap::from([(
                slot,
                vec![proc_info(42, UsedGpuMemory::Used(128 * 1024 * 1024))],
            )]),
        };

        let stats42 = snapshot.gpu_stats_for_slot(42, slot).unwrap().unwrap();
        let GpuDriverStats::NvidiaStats {
            gfx_percentage,
            enc_percentage,
            dec_percentage,
            mem_bytes,
        } = stats42.clients[&GpuClientId::Process(42)].driver_stats
        else {
            panic!();
        };
        assert_eq!(gfx_percentage.into_inner(), 40);
        assert_eq!(enc_percentage.into_inner(), 15);
        assert_eq!(dec_percentage.into_inner(), 25);
        assert_eq!(mem_bytes, 128 * 1024 * 1024);

        let stats7 = snapshot.gpu_stats_for_slot(7, slot).unwrap().unwrap();
        let GpuDriverStats::NvidiaStats {
            gfx_percentage: gfx7,
            ..
        } = stats7.clients[&GpuClientId::Process(7)].driver_stats
        else {
            panic!();
        };
        assert_eq!(gfx7.into_inner(), 40);
    }

    #[test]
    fn sentinel_utilization_above_100_maps_to_zero_without_dropping_valid_fields() {
        let slot = test_slot();
        let snapshot = NvidiaSnapshot {
            process_stats: HashMap::from([(
                slot,
                vec![
                    util_sample(42, 1_000, 65, u32::MAX, 101),
                    util_sample(43, 1_000, 100, 0, 0),
                ],
            )]),
            process_infos: HashMap::from([(
                slot,
                vec![proc_info(42, UsedGpuMemory::Used(256 * 1024 * 1024))],
            )]),
        };

        let stats = snapshot.gpu_stats_for_slot(42, slot).unwrap().unwrap();
        let GpuDriverStats::NvidiaStats {
            gfx_percentage,
            enc_percentage,
            dec_percentage,
            mem_bytes,
        } = stats.clients[&GpuClientId::Process(42)].driver_stats
        else {
            panic!();
        };
        assert_eq!(gfx_percentage.into_inner(), 65);
        assert_eq!(enc_percentage.into_inner(), 0);
        assert_eq!(dec_percentage.into_inner(), 0);
        assert_eq!(mem_bytes, 256 * 1024 * 1024);

        let stats100 = snapshot.gpu_stats_for_slot(43, slot).unwrap().unwrap();
        let GpuDriverStats::NvidiaStats {
            gfx_percentage: gfx100,
            ..
        } = stats100.clients[&GpuClientId::Process(43)].driver_stats
        else {
            panic!();
        };
        assert_eq!(gfx100.into_inner(), 100);
    }

    #[test]
    fn absent_pid_returns_none() {
        let slot = test_slot();
        let snapshot = NvidiaSnapshot {
            process_stats: HashMap::from([(slot, vec![util_sample(42, 1_000, 50, 0, 0)])]),
            process_infos: HashMap::from([(
                slot,
                vec![proc_info(42, UsedGpuMemory::Used(64 * 1024))],
            )]),
        };

        assert_eq!(snapshot.gpu_stats_for_slot(1234, slot).unwrap(), None);
        assert_eq!(snapshot.gpu_stats_for_slot(-1, slot).unwrap(), None);
    }
}
