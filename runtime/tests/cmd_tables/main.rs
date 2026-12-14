//! Indirect LOAD packets over CPU memory, with the generated register map.

use agcdrv::agc::{
    cmd::{
        patch::{Patcher, SCE_AGC_ERROR_PACKET_MISMATCH},
        tables::{CopyUsage, TableConverter, TableMemory},
        DeviceConstants, HostGeneration,
    },
    ShaderRegister,
};
use agcdrv::amd::defs::{
    gfx10, gfx115,
    host_map::{Bank, Class},
};
use agcdrv::gpu::agc::surface::RenderedImages;
use agcdrv::ir::RegisterBank::{self, Context, Shader, UserConfig};
use agcdrv::Result;
use std::sync::{Barrier, Mutex};

mod render_targets;
mod gfx12;
mod ring;
mod tessellation;

const COPY_BASE: u64 = 0x20_0000_0000;
const COPY_STRIDE: u64 = 0x20_000;
const SH_DROP: ShaderRegister = pair(0x280, 0xfedc_ba98);
const GS_OUT_PRIM: u32 = dword(Context, gfx10::VGT_GS_OUT_PRIM_TYPE::OFFSET);
const HOST_GS_OUT_PRIM: u32 = dword(UserConfig, gfx115::VGT_GS_OUT_PRIM_TYPE::OFFSET);
const CX_PAIR: ShaderRegister = pair(dword(Context, gfx10::CB_COLOR0_BASE::OFFSET), 0xabcd);
const NOP_SLOT: [u32; 3] = [0xc001_1000, 0, 0];
/// Dwords of a context LOAD: the packet, one companion slot and room for a read-modify-write of
/// each colour slot's FDCC_CONTROL.
const CONTEXT_LOAD: usize = 5 + 3 + 8 * 4;
/// The read-modify-writes of a table that leaves them nothing: one NOP.
const NO_COMPANION: [u32; 32] = {
    let mut words = [0; 32];
    words[0] = 0xc01e_1000;
    words
};

#[derive(Default)]
struct Memory {
    copies: Mutex<Vec<Box<[ShaderRegister]>>>,
}

impl TableMemory for Memory {
    fn store_pairs(&self, pairs: &[ShaderRegister]) -> Result<u64> {
        let mut copies = self.copies.lock().unwrap();
        let address = COPY_BASE + copies.len() as u64 * COPY_STRIDE;
        copies.push(pairs.into());
        Ok(address)
    }
}

impl Memory {
    fn stored(&self, address: u64) -> Vec<ShaderRegister> {
        assert_eq!((address - COPY_BASE) % COPY_STRIDE, 0);
        self.copies.lock().unwrap()[((address - COPY_BASE) / COPY_STRIDE) as usize].to_vec()
    }
}

fn constants() -> DeviceConstants {
    DeviceConstants {
        host: HostGeneration::Gfx115,
        shader_engines: 2,
        null_pixel_program: 0x12_3456_7800,
        graphics_tmpring_size: 0,
        gds: 0,
        restore_slot: 0,
        display_slots: 0,
        interrupts: 0,
        breadcrumbs: 0,
        context_ops: Default::default(),
        reset_registers: Box::new([]),
    }
}

const fn pair(offset: u32, value: u32) -> ShaderRegister {
    ShaderRegister { offset, value }
}

const fn dword(bank: RegisterBank, byte_offset: u32) -> u32 {
    byte_offset / 4 - bank.base()
}

fn record(tables: &TableConverter<'_>, bank: RegisterBank, pairs: &[ShaderRegister]) -> Vec<u32> {
    // A context LOAD has a companion slot for VGT_GS_OUT_PRIM_TYPE (D84) and room for the
    // read-modify-writes of FDCC_CONTROL (D112).
    let dwords = if bank == Context { CONTEXT_LOAD as u32 } else { 5 };
    assert_eq!(tables.size(bank), dwords);
    let mut packet = vec![u32::MAX; dwords as usize];
    // SAFETY: pairs is an initialized guest table, disjoint from the packet.
    unsafe { tables.write(bank, pairs.as_ptr() as u64, pairs.len() as u32, &mut packet) }.unwrap();
    packet
}

fn table_address(packet: &[u32]) -> u64 {
    u64::from(packet[1] & !3) | (u64::from(packet[2]) << 32)
}

/// The read-modify-writes after a context LOAD and its slot: the register, the bits, their values.
fn companions(packet: &[u32]) -> Vec<[u32; 3]> {
    let mut region = &packet[8..];
    let mut found = Vec::new();
    while let Some(&header) = region.first() {
        let dwords = (header >> 16 & 0x3fff) as usize + 2;
        if header & 0xff00 == 0x5100 {
            assert_eq!(dwords, 4, "CONTEXT_REG_RMW");
            found.push([region[1], region[2], region[3]]);
        } else {
            assert_eq!(header & 0xff00, 0x1000, "a NOP fills the rest: {header:#x}");
        }
        region = &region[dwords..];
    }
    found
}

#[test]
fn state_buffer_append_converts_each_new_pair_once() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let patcher = Patcher::new(&tables);
    let mut chunk = [ShaderRegister::default(); 4];
    let address = chunk.as_mut_ptr() as u64;
    let mut packet = [0; 5];

    // The SDK can first record an empty sentinel, then bind its scratch chunk.
    // SAFETY: no table bytes are read with count zero.
    unsafe { tables.write(Shader, 8, 0, &mut packet) }.unwrap();
    assert_eq!(packet, [0xc003_6300, 8, 0, 0x8000_0000, 0]);
    unsafe { patcher.indirect_set_address(&mut packet, Shader, address) }.unwrap();

    let scratch = dword(Shader, gfx10::COMPUTE_TMPRING_SIZE::OFFSET);
    chunk[..2].copy_from_slice(&[SH_DROP, pair(scratch, 0x3005)]);
    // SAFETY: the StateBuffer has initialized these two entries and owns the chunk.
    unsafe { patcher.indirect_add_registers(&mut packet, Shader, 2) }.unwrap();
    let first = pair(scratch, 0xc003); // a second conversion would change this again
    assert_eq!(chunk[..2], [first; 2]);
    assert_eq!(packet[4], 2);

    let next = pair(0xc, 0x1234_5678);
    chunk[2..].copy_from_slice(&[SH_DROP, next]);
    let before = packet;
    // A bad count is detected before reading or changing the table.
    assert!(unsafe { patcher.indirect_add_registers(&mut packet, Shader, 0x3fff) }.is_err());
    assert_eq!(packet, before);
    assert_eq!(chunk[2], SH_DROP);
    // SAFETY: the next two entries have been copied into the private tail.
    unsafe { patcher.indirect_add_registers(&mut packet, Shader, 2) }.unwrap();
    assert_eq!(chunk, [first, first, first, next]);
    assert_eq!(table_address(&packet), address);
    assert_eq!(packet[4], 4);
    assert_eq!(tables.copy_usage(), CopyUsage::default());
}

#[test]
fn equal_caller_tables_share_an_immutable_copy() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let guest = [SH_DROP, pair(0x82, 0x8765_4321), SH_DROP];
    let other = guest;
    let barrier = Barrier::new(2);
    let (first, second) = std::thread::scope(|scope| {
        let a = scope.spawn(|| {
            barrier.wait();
            record(&tables, Shader, &guest)
        });
        let b = scope.spawn(|| {
            barrier.wait();
            record(&tables, Shader, &other)
        });
        (a.join().unwrap(), b.join().unwrap())
    });
    assert_eq!(first, second);
    assert_eq!(record(&tables, Shader, &guest), first);
    assert_eq!(guest, [SH_DROP, pair(0x82, 0x8765_4321), SH_DROP]);
    assert_eq!(guest, other);
    assert_eq!(table_address(&first), COPY_BASE);
    assert_eq!(memory.stored(COPY_BASE), [pair(0x88, 0x8765_4321); 3]);
    assert_eq!(
        tables.copy_usage(),
        CopyUsage {
            tables: 1,
            bytes: 24
        }
    );
}

#[test]
fn pass_and_object_pairs_keep_the_original_address() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let guest = [pair(0xc, 0x1234_5678), pair(0xa, 0x8765_4321)];
    let map = consts.host.register_map();
    assert_eq!(
        map.get(Bank::Shader, guest[0].offset).unwrap().class(),
        Class::Pass
    );
    assert_eq!(
        map.get(Bank::Shader, guest[1].offset).unwrap().class(),
        Class::Object
    );
    let packet = record(&tables, Shader, &guest);
    assert_eq!(table_address(&packet), guest.as_ptr() as u64);
    assert_eq!(tables.copy_usage(), CopyUsage::default());
}

#[test]
fn discarded_pairs_use_a_verified_hole_or_an_adjacent_write() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let map = consts.host.register_map();

    let packet = record(&tables, Shader, &[SH_DROP; 2]);
    let copy = memory.stored(table_address(&packet));
    let hole = copy[0].offset;
    assert!(map.bank(Bank::Shader).holes.contains(hole));
    assert_eq!(map.get(Bank::Shader, hole).unwrap().class(), Class::Drop);
    assert_eq!(copy, [pair(hole, 0); 2]);

    // The REJECT value fails its acceptance rule. Index type is dropped (D82), while
    // primitive type still gets its gfx11.5 conversion and fills both discarded slots.
    let index_type = dword(UserConfig, gfx10::VGT_INDEX_TYPE::OFFSET);
    let primitive_type = dword(UserConfig, gfx10::VGT_PRIMITIVE_TYPE::OFFSET);
    let gradients = 0x383;
    assert_eq!(
        map.get(Bank::UserConfig, gradients).unwrap().class(),
        Class::Reject
    );
    let guest = [
        pair(gradients, 0),
        pair(index_type, 1),
        pair(primitive_type, 7),
    ];
    let packet = record(&tables, UserConfig, &guest);
    assert_eq!(packet[0], 0xc003_6400);
    assert_eq!(
        memory.stored(table_address(&packet)),
        [pair(primitive_type, 17); 3]
    );

    // The companion writes the last occurrence and converts its value to the host field.
    let guest = [pair(GS_OUT_PRIM, 2), CX_PAIR, pair(GS_OUT_PRIM, 0xffff_ffc3)];
    let packet = record(&tables, Context, &guest);
    assert_eq!(packet[0], 0xc003_9f00);
    assert_eq!(memory.stored(table_address(&packet)), [CX_PAIR; 3]);
    assert_eq!(packet[5..8], [0xc001_7900, HOST_GS_OUT_PRIM, 3]);
    let usage = tables.copy_usage();
    assert_eq!(record(&tables, Context, &guest), packet);
    assert_eq!(tables.copy_usage(), usage);
}

#[test]
fn state_buffer_append_updates_only_slots_written_by_the_tail() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let patcher = Patcher::new(&tables);
    let mut chunk = [pair(GS_OUT_PRIM, 2), CX_PAIR, pair(GS_OUT_PRIM, 3)];
    let address = chunk.as_mut_ptr() as u64;
    let mut packet = [u32::MAX; CONTEXT_LOAD];
    // SAFETY: the zero-count reservation does not read the chunk.
    unsafe { tables.write(Context, address, 0, &mut packet) }.unwrap();
    assert_eq!(packet[4], 0);
    assert_eq!(packet[5..8], NOP_SLOT);
    assert_eq!(packet[8..], NO_COMPANION);
    patcher.set_packet_predication(&mut packet, true).unwrap();

    // SAFETY: each pair is initialized and the StateBuffer exclusively owns the chunk.
    unsafe { patcher.indirect_add_registers(&mut packet, Context, 1) }.unwrap();
    assert_eq!(packet[4], 1);
    assert_eq!(packet[5..8], [0xc001_7901, HOST_GS_OUT_PRIM, 2]);
    let hole = chunk[0].offset;
    assert!(consts.host.register_map().bank(Bank::Context).holes.contains(hole));
    assert_eq!(chunk[0].value, 0);

    unsafe { patcher.indirect_add_registers(&mut packet, Context, 1) }.unwrap();
    assert_eq!(packet[5..8], [0xc001_7901, HOST_GS_OUT_PRIM, 2]);
    unsafe { patcher.indirect_add_registers(&mut packet, Context, 1) }.unwrap();
    assert_eq!(packet[4], 3);
    assert_eq!(packet[5..8], [0xc001_7901, HOST_GS_OUT_PRIM, 3]);
    assert_eq!(chunk, [pair(hole, 0), CX_PAIR, CX_PAIR]);
    assert_eq!(tables.copy_usage(), CopyUsage::default());
}

#[test]
fn caller_context_slot_tracks_the_effective_prefix_and_address() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let patcher = Patcher::new(&tables);
    let guest = [CX_PAIR, pair(GS_OUT_PRIM, 3)];
    let full = record(&tables, Context, &guest);
    let mut packet = full.clone();
    assert_eq!(packet[5..8], [0xc001_7900, HOST_GS_OUT_PRIM, 3]);

    // SAFETY: the converted copy retains both original pairs, including after a shrink.
    for count in [1, 0] {
        unsafe { patcher.indirect_set_num_registers(&mut packet, Context, count) }.unwrap();
        assert_eq!(packet[4], count);
        assert_eq!(packet[5..8], NOP_SLOT);
        unsafe { patcher.indirect_set_num_registers(&mut packet, Context, 2) }.unwrap();
        assert_eq!(packet, full);
    }
    assert!(unsafe { patcher.indirect_set_num_registers(&mut packet, Context, 3) }.is_err());
    assert_eq!(packet, full);

    // PA_SC_FSR_ENABLE = 0 is accepted by its REJECT rule and therefore dropped silently.
    let replacement = [CX_PAIR, pair(0xf0, 0)];
    let without = record(&tables, Context, &replacement);
    assert_eq!(without[5..8], NOP_SLOT);
    assert_eq!(memory.stored(table_address(&without)), [CX_PAIR; 2]);
    // SAFETY: the replacement is a readable two-pair caller table.
    unsafe { patcher.indirect_set_address(&mut packet, Context, replacement.as_ptr() as u64) }
        .unwrap();
    assert_eq!(packet, without);
}

#[test]
fn indexed_guest_pairs_keep_their_context_companion_and_shader_writes() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let context = [pair(CX_PAIR.offset | 0x1000_0000, CX_PAIR.value), pair(GS_OUT_PRIM | 0x1000_0000, 3)];
    let original = context;
    let packet = record(&tables, Context, &context);
    assert_eq!(packet[5..8], [0xc001_7900, HOST_GS_OUT_PRIM, 3]);
    assert_eq!(context, original);
    let guest = [pair(0xc, 1), pair(0x1000_0000, 0), pair(0x1000_000d, 2)];
    let packet = record(&tables, Shader, &guest);
    let translated = memory.stored(table_address(&packet));
    assert_eq!(translated, [pair(0xc, 1), pair(0xc, 1), pair(0xd, 2)]);
    assert_eq!(guest[1].offset, 0x1000_0000);
}

#[test]
fn shader_array_is_converted_at_registration_and_survives_address_reuse() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let mut guest = [pair(0x82, 0x1234_5678)];
    let address = guest.as_ptr() as u64;
    tables.register_shader(Shader, address, &guest).unwrap();
    tables.register_shader(Shader, address, &guest).unwrap();
    assert_eq!(
        tables.copy_usage(),
        CopyUsage {
            tables: 1,
            bytes: 8
        }
    );

    let bound = record(&tables, Shader, &guest);
    assert_eq!(
        memory.stored(table_address(&bound)),
        [pair(0x88, 0x1234_5678)]
    );
    assert_eq!(guest, [pair(0x82, 0x1234_5678)]);
    assert_eq!(
        tables.copy_usage(),
        CopyUsage {
            tables: 1,
            bytes: 8
        }
    );
    guest[0] = pair(0xc, 0x1234_5678);
    assert_eq!(table_address(&record(&tables, Shader, &guest)), address);
}

/// Ghost of Yotei keeps some shader arrays at addresses that are not dword-aligned. No LOAD can
/// name such an array, so there is nothing to register, and creating the shader goes on.
#[test]
fn a_shader_array_no_load_can_name_is_not_registered() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let guest = [pair(0x82, 0x1234_5678)];
    let unaligned = guest.as_ptr() as u64 + 2;
    tables.register_shader(Shader, unaligned, &guest).unwrap();
    assert_eq!(tables.copy_usage(), CopyUsage { tables: 0, bytes: 0 });
}

#[test]
fn set_count_and_address_use_caller_contents() {
    let consts = constants();
    let memory = Memory::default();
    let rendered = RenderedImages::default();
    let tables = TableConverter::new(&consts, &memory, &rendered);
    let patcher = Patcher::new(&tables);
    let guest = [SH_DROP, pair(0x82, 0x7654_3210)];
    let mut packet = record(&tables, Shader, &guest[..0]);
    let full = record(&tables, Shader, &guest);

    // SAFETY: the pointer was recorded as a zero-count table, but both pairs are readable.
    unsafe { patcher.indirect_set_num_registers(&mut packet, Shader, 2) }.unwrap();
    assert_eq!(packet, full);

    // Keep the converted table immutable. Its leading DROP needs a hole when it is alone.
    unsafe { patcher.indirect_set_num_registers(&mut packet, Shader, 1) }.unwrap();
    let converted = memory.stored(table_address(&packet));
    assert_eq!(converted.len(), 1);
    assert_eq!(converted[0].value, 0);
    assert!(consts
        .host
        .register_map()
        .bank(Bank::Shader)
        .holes
        .contains(converted[0].offset));
    unsafe { patcher.indirect_set_num_registers(&mut packet, Shader, 2) }.unwrap();
    assert_eq!(packet, full);
    assert!(unsafe { patcher.indirect_set_num_registers(&mut packet, Shader, 3) }.is_err());
    assert_eq!(packet, full);

    let replacement = [pair(0xc, 7), pair(0xd, 8)];
    let address = replacement.as_ptr() as u64;
    // SAFETY: replacement contains two immutable, readable guest pairs.
    unsafe { patcher.indirect_set_address(&mut packet, Shader, address) }.unwrap();
    assert_eq!(packet, record(&tables, Shader, &replacement));
    assert_eq!(guest, [SH_DROP, pair(0x82, 0x7654_3210)]);
    let error = unsafe { patcher.indirect_set_address(&mut packet, Context, address) }.unwrap_err();
    assert_eq!(error.code(), SCE_AGC_ERROR_PACKET_MISMATCH);
}
