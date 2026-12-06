//! A queue's waiting stubs to the kernel as one batch (PLAN.html §9): the device thread never
//! executes the commands a stub chains to. Only a leading driver-owned display dependency is
//! checked before admission, so its wait does not occupy the engine D3D12 needs to release it.
use super::*;

impl HostDevice {
    /// Hands the queue's waiting stubs to the kernel as one batch: its preamble, the state its
    /// first main IB replays, then the stubs. True when more stubs are due at once.
    pub(super) fn flush(&mut self, queue: Queue, now: Instant) -> Result<bool> {
        if !self.queues.device.available(queue) {
            return Ok(false);
        }
        // The verified WDDM KMD has eight IB slots. Reserve one for the preamble and one for
        // first-batch state/main CP replay, retaining complete state setup at every batch boundary.
        #[cfg(all(feature = "wddm", target_os = "windows"))]
        const MAX_STUBS: usize = 6;
        #[cfg(not(all(feature = "wddm", target_os = "windows")))]
        const MAX_STUBS: usize = 60;
        #[cfg_attr(not(feature = "capture"), allow(unused_mut))]
        let mut stubs: Vec<Stub> = self.hosts[&queue].next_stubs().take(MAX_STUBS).collect();
        if queue == Queue::Graphics {
            let packets = HostPackets::new(self.consts);
            let mut access = GuestAccess::new(self.arena.clone());
            for (index, stub) in stubs.iter().enumerate() {
                const WORDS: usize = 9;
                if stub.dwords < WORDS as u32 || stub.address & 3 != 0
                    || !access.accessible(stub.address, (WORDS * 4) as u64, false)
                {
                    continue;
                }
                // SAFETY: a submitted, readable and aligned command prefix, checked above.
                let words = unsafe { std::slice::from_raw_parts(stub.address as *const u32, WORDS) };
                if let Some(slot) = packets.leading_display_wait(words) {
                    // A previous batch can still claim the slot at its EOP. Observe it only
                    // after those batches retire, and never batch a later display wait with it.
                    let admitted = if index != 0 { index }
                        else if self.hosts[&queue].running() || self.display.rendering_wait_value(slot) != Some(0) { 0 }
                        else { 1 };
                    stubs.truncate(admitted);
                    break;
                }
            }
        }
        // A frame snapshot ends its batches at the title's flips, and lets nothing past the
        // flip that ended its frame.
        #[cfg(feature = "capture")]
        let (cut, mut flip) = match &mut self.snapshot {
            Some(snapshot) => {
                let (admitted, cut) = snapshot.admit(queue, stubs.len(), now);
                stubs.truncate(admitted);
                (cut, false)
            }
            None => (false, false),
        };
        if stubs.is_empty() {
            return Ok(false);
        }
        #[cfg(feature = "capture")]
        if cut {
            for (idx, _stub) in stubs.iter().enumerate() {
                if self.snapshot.as_mut().is_some_and(|snapshot| snapshot.flips(queue, idx, _stub.address, _stub.dwords, &self.arena)) {
                    flip = true;
                    stubs.truncate(idx + 1);
                    break;
                }
            }
        }
        let mut profile_sample = self.profile.as_ref().map(|profile| profile.begin_batch());
        #[cfg(all(feature = "wddm", target_os = "windows"))]
        if self.low_memory.synchronize(&mut self.queues.device, &*self.arena)? {
            self.queues.residency.driver_memory_changed();
        }
        let residents = self.queues.residency.prepare(&mut self.queues.device, crate::residency::Reach {
            ranges: &[],
            computed_addresses: true,
        })?;
        self.queues.residency.protect(&residents)?;
        if !self.frame.flush_pending(&mut self.queues)? {
            return Err(Error::new(ErrorKind::Busy, "native texture page conversion remains pending"));
        }
        match self.frame.sync_rendered(&self.surfaces.rendered, &mut self.queues) {
            Ok(()) => {}
            // A batch on the GPU may be waiting in its IB for this one while it holds the texture
            // mirror the promotion waits for (D123): past the hold limit the batch goes without
            // it, and a later batch makes the promotion (B118).
            Err(error) if error.kind == ErrorKind::Busy && self.held_for(queue, now) >= super::HOLD_LIMIT => {
                crate::diag!("[agc] {queue:?}: a batch goes without its render-target promotion after {:?}: {}", self.held_for(queue, now), error.message);
            }
            Err(error) => return Err(error),
        }
        if let Some(sample) = &mut profile_sample { sample.mark(0); }

        let first = self.hosts[&queue].first();
        let packets = HostPackets::new(self.consts);
        let mut images = Vec::with_capacity(stubs.len() + 4);
        let mut tessellation = None;
        let preamble = match queue {
            Queue::Graphics => {
                let mut state = Vec::new();
                if first {
                    state.extend(self.graphics.first_batch(
                        &self.config,
                        self.consts,
                        self.sdk_version,
                    )?);
                    state.extend(
                        self.graphics
                            .keep_scratch(self.graphics_scratch, self.graphics_compute_scratch)?,
                    );
                }
                let rings = crate::agc::driver::Driver::get().tessellation.rings();
                if self.tessellation.needs(rings) {
                    state.extend(
                        self.graphics
                            .keep(self.consts, &self.tessellation_pairs(rings))?,
                    );
                    tessellation = Some(rings);
                }
                state.extend(self.graphics.replay());
                images.push(pad(state));
                self.graphics.preamble().to_vec()
            }
            _ => {
                let state = &self.compute[&queue];
                if first {
                    images.push(pad(state.first_batch().to_vec()));
                }
                state.preamble().to_vec()
            }
        };
        let stub_images = self.hosts[&queue].images_for(&packets, &stubs)?;
        let total_dwords: u32 = stubs.iter().map(|s| s.dwords).fold(0u32, u32::saturating_add);
        images.extend(stub_images);
        if let Some(sample) = &mut profile_sample { sample.mark(1); }
        let footprint = self.profile.as_ref().map(|_| (
            images.len(), images.iter().map(Vec::len).sum::<usize>(), preamble.len(),
        ));

        #[allow(unused_mut)]
        let mut memory: Vec<_> = self
            .memory
            .iter()
            .chain([self.frame.report_buffer()])
            .collect();
        #[cfg(all(feature = "wddm", target_os = "windows"))]
        memory.extend(self.low_memory.buffers());
        let targets = self
            .queues
            .residency
            .shared_targets_with(&self.queues.device, &residents, &memory)
            .cloned()?;
        self.frame
            .wait_for_textures(&mut self.queues.device, QueueKind::from(queue))?;
        if let Some(sample) = &mut profile_sample { sample.mark(2); }
        let mut submit = || {
            self.queues
                .device
                .queue_images_after(QueueKind::from(queue), &preamble, &images, &targets)
        };
        let serial = if let Some(rings) = tessellation {
            self.tessellation.submit(rings, submit)?
        } else {
            submit()?
        };
        if let Some(sample) = &mut profile_sample { sample.mark(3); }
        #[cfg(feature = "capture")]
        if let Some(snapshot) = &mut self.snapshot {
            let (device, hosts, translator) = (&self.queues.device, &self.hosts, &self.programs.programs);
            let batch = || crate::gpu::agc::snapshot::file::Batch {
                queue: QueueKind::from(queue).into(),
                serial,
                preamble: preamble.clone(),
                images: images.clone(),
                stubs: stubs.iter().map(|stub| (stub.address, stub.dwords)).collect(),
                flip,
                completed: hosts.keys().map(|&host| (QueueKind::from(host).into(), device.completed_on(QueueKind::from(host)))).collect(),
                buffers: Vec::new(),
            };
            snapshot.flushed(queue, stubs.len(), flip, batch, || translator.translations(), self.copies, &self.arena);
        }
        self.hosts
            .get_mut(&queue)
            .expect("active queue")
            .submitted(stubs.len(), serial, now, Instant::now())?;
        // The queue's buffers went: whatever held them is over.
        self.holds.remove(&queue);
        self.queues
            .residency
            .retain_logical(queue, serial, &residents)?;
        self.queues
            .residency
            .queued(&residents, crate::residency::Submission { queue, serial });
        if let (Some(profile), Some(sample), Some((ibs, words, preamble))) =
            (&mut self.profile, profile_sample, footprint)
        {
            profile.batch(sample, total_dwords, ibs, words, preamble);
        }
        Ok(self.hosts[&queue].due(now))
    }
}
