//! WDDM map-to-Zero operations for guest PRT holes.

use super::*;

impl GuestWindow {
    /// Restores explicitly registered guest PRT pages to nonresident Zero PTEs inside the
    /// already reserved guest window. This does not reserve a second, overlapping VA range.
    pub fn sparse_zero(&self, device: &mut Device, address: u64, bytes: u64) -> Result<()> {
        if bytes == 0
            || address % GUEST_PAGE_BYTES != 0
            || bytes % GUEST_PAGE_BYTES != 0
            || address < self.base()
            || address
                .checked_add(bytes)
                .is_none_or(|end| end > self.end())
        {
            return Err(Error::invalid(
                "sparse Zero mapping is outside whole guest pages",
            ));
        }
        if !Rc::ptr_eq(&self.sparse_reservation().inner.session, &device.session) {
            return Err(Error::invalid(
                "sparse guest window belongs to another device",
            ));
        }
        device.session.healthy()?;
        if !self.overlapping(address, bytes).is_empty() {
            return Err(Error::invalid(
                "sparse Zero mapping overlaps a live guest import",
            ));
        }
        let mut map = D3DDDI_MAPGPUVIRTUALADDRESS {
            hPagingQueue: device.session.paging,
            BaseAddress: address,
            SizeInPages: bytes / GPU_PAGE_BYTES as u64,
            ..Default::default()
        };
        map.Protection.Anonymous.Value = 1 << 2;
        Kmt::status(
            unsafe { D3DKMTMapGpuVirtualAddress(&mut map) },
            "MapGpuVirtualAddress(guest sparse Zero)",
        )?;
        if map.VirtualAddress != address {
            device
                .session
                .poison("guest sparse Zero mapping changed virtual address");
            return Err(Error::new(
                ErrorKind::DeviceLost,
                "guest sparse Zero mapping changed virtual address",
            ));
        }
        device.pending_paging = device.pending_paging.max(map.PagingFenceValue);
        // A hole's mirror reads zero too.
        self.sparse_zero_mirror(device, address, bytes)?;
        // The batches queued from now on wait for it on the GPU (D153).
        device.defer_paging();
        Ok(())
    }
}
