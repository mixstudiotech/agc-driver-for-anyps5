//! The host instruction set guest shaders are translated for.

use shader::TargetIsa;

/// gfx11.5, the Radeon 8060S (gfx1151): the target of the CPU path and of any adapter whose GFX
/// IP version is unknown.
pub const DEFAULT_TARGET: TargetIsa = TargetIsa::Gfx115;

/// GFX IP versions (major, minor, stepping) of adapters known by PCI ID. The WDDM transport
/// reports no GFX IP version, so it is looked up here.
const KNOWN_ADAPTERS: &[(u32, u32, (u32, u32, u32))] = &[
    // Radeon 8060S (Strix Halo), gfx1151: AMD 1002:1586 on mix.
    (0x1002, 0x1586, (11, 5, 1)),
    (0x1002, 0x7550, (12, 0, 1)),
];

/// The GFX IP version of a known adapter.
pub fn gfx_ip_for_device(vendor_id: u32, device_id: u32) -> Option<(u32, u32, u32)> {
    KNOWN_ADAPTERS
        .iter()
        .find(|&&(vendor, device, _)| vendor == vendor_id && device == device_id)
        .map(|&(_, _, gfx_ip)| gfx_ip)
}

/// The target for a GFX IP version, or [`DEFAULT_TARGET`] when it is unknown or has none.
pub fn target_for_gfx_ip(gfx_ip: Option<(u32, u32, u32)>) -> TargetIsa {
    gfx_ip
        .and_then(|(major, minor, stepping)| TargetIsa::from_gfx_ip(major, minor, stepping))
        .unwrap_or(DEFAULT_TARGET)
}

/// The target for an opened WDDM adapter, by PCI ID.
#[cfg(feature = "wddm")]
pub fn host_target(identity: &crate::AdapterIdentity) -> TargetIsa {
    target_for_gfx_ip(gfx_ip_for_device(identity.vendor_id, identity.device_id))
}

/// The target for an opened amdgpu device, from the GC version IP discovery reports, else by
/// PCI ID. Not from the GFX IP block version: that is 11.0 for every gfx11 part, the 8060S
/// (gfx1151) included.
#[cfg(feature = "libdrm-amdgpu")]
pub fn host_target(identity: &crate::AdapterIdentity) -> TargetIsa {
    let discovered = Some(identity.gc_ip).filter(|&(major, ..)| major != 0);
    target_for_gfx_ip(discovered.or_else(|| gfx_ip_for_device(identity.vendor_id, identity.device_id)))
}

/// Immutable inputs for the queue images. The backend retains the adapter and its LUID.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GpuProperties {
    pub host: crate::agc::cmd::HostGeneration,
    pub shader_engines: u32,
    pub render_backend_mask: u64,
    pub compute_masks: [u32; 8],
    pub gb_addr_config: u32,
}

impl GpuProperties {
    /// The legacy offline gfx1151 fixture. Real WDDM queues use the queried topology.
    pub const GFX1151: Self = Self {
        host: crate::agc::cmd::HostGeneration::Gfx115,
        shader_engines: 2,
        render_backend_mask: 0xff,
        compute_masks: [u32::MAX, u32::MAX, 0, 0, 0, 0, 0, 0],
        gb_addr_config: 0,
    };

    pub fn validate(&self) -> crate::Result<()> {
        let se = self.shader_engines as usize;
        if !(1..=8).contains(&se) || self.render_backend_mask == 0
            || self.render_backend_mask >> 53 != 0
            || self.compute_masks[..se].contains(&0)
            || self.compute_masks[se..].iter().any(|&mask| mask != 0)
        {
            return Err(crate::Error::unsupported("invalid active SE, CU or RB mask for queue state"));
        }
        Ok(())
    }

    #[cfg(all(feature = "wddm", target_os = "windows"))]
    pub fn query(device: &crate::backend::wddm::Device) -> crate::Result<Self> {
        let topology = device.topology()?;
        let properties = Self {
            host: crate::agc::cmd::HostGeneration::for_isa(host_target(device.identity())),
            shader_engines: topology.shader_engines,
            render_backend_mask: topology.enabled_render_backends,
            compute_masks: std::array::from_fn(|se| topology.compute_mask(se)),
            gb_addr_config: topology.gb_addr_config,
        };
        properties.validate()?;
        Ok(properties)
    }

    #[cfg(all(feature = "libdrm-amdgpu", target_os = "linux"))]
    pub fn query(device: &crate::backend::libdrm_amdgpu::Device) -> crate::Result<Self> {
        if host_target(device.identity()) != TargetIsa::Gfx115 {
            return Err(crate::Error::unsupported("gfx12 requires amdgpu queue topology discovery"));
        }
        Ok(Self::GFX1151)
    }
}
