use super::{AdapterIdentity, Kmt, KMTQAITYPE_UMDRIVERPRIVATE};
use crate::{Error, Result};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GpuTopology {
    pub shader_engines: u32,
    pub shader_arrays: u32,
    pub render_backends: u32,
    pub enabled_render_backends: u64,
    pub gb_addr_config: u32,
    pub cu_masks: [[u16; 2]; 6],
}

impl GpuTopology {
    pub(super) fn query(adapter: u32, identity: &AdapterIdentity) -> Result<Self> {
        let mut basic = [0u8; 3008];
        let mut gpu = [0u8; 17248];
        Kmt::query(adapter, KMTQAITYPE_UMDRIVERPRIVATE, &mut basic)?;
        Kmt::query(adapter, KMTQAITYPE_UMDRIVERPRIVATE, &mut gpu)?;
        let read =
            |data: &[u8], at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
        if read(&basic, 2444) != identity.device_id
            || read(&gpu, 4960) != identity.device_id
            || read(&basic, 2448) != read(&gpu, 4964)
            || read(&basic, 2452) != read(&gpu, 4968)
        {
            return Err(Error::unsupported(
                "AMD topology records do not match the selected adapter",
            ));
        }
        let shader_engines = read(&gpu, 5568);
        let shader_arrays = read(&gpu, 5576);
        if !(1..=6).contains(&shader_engines)
            || !(1..=2).contains(&shader_arrays)
            || read(&gpu, 5700) != 2
        {
            return Err(Error::unsupported(
                "AMD topology has an unsupported shader-engine or WGP layout",
            ));
        }
        let mut cu_masks = [[0u16; 2]; 6];
        for se in 0..shader_engines as usize {
            for sa in 0..shader_arrays as usize {
                let at = 5732 + (se * 2 + sa) * 2;
                let wgps = u16::from_le_bytes(gpu[at..at + 2].try_into().unwrap());
                if wgps & !0xff != 0 {
                    return Err(Error::unsupported(
                        "AMD topology CU mask exceeds its 16-bit CP field",
                    ));
                }
                for wgp in 0..8 {
                    if wgps & (1 << wgp) != 0 {
                        cu_masks[se][sa] |= 3 << (wgp * 2);
                    }
                }
            }
        }
        if cu_masks.iter().flatten().all(|mask| *mask == 0) {
            return Err(Error::unsupported(
                "AMD topology reports no enabled compute units",
            ));
        }
        Ok(Self {
            shader_engines,
            shader_arrays,
            render_backends: read(&basic, 2992),
            enabled_render_backends: u64::from(read(&basic, 3000))
                | u64::from(read(&basic, 3004)) << 32,
            gb_addr_config: read(&gpu, 5472),
            cu_masks,
        })
    }

    pub fn compute_mask(&self, se: usize) -> u32 {
        self.cu_masks
            .get(se)
            .map_or(0, |masks| u32::from(masks[0]) | u32::from(masks[1]) << 16)
    }
}
