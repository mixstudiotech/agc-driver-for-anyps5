//! AMD hardware definitions generated from Mesa (decisions D16, D17): the PS5 guest's gfx10, the
//! RDNA3.5 (gfx11.5) and gfx12 hosts, their resource descriptors, and PM4 packets. They
//! live in their own crate so that the crates using them do not regenerate them on every build.
//!
//! Each register module has `OFFSET` (the byte address Mesa's `mm` names) and its fields;
//! `pkt3` holds the type-3 opcodes, `pkt3::dwords` the packet dwords `pkt3.json` describes, and
//! `sid` the other constants and field macros of `sid.h`, under Mesa's names. `cp_gfx11` and
//! `cp_gfx12` are AMD's CP packet tables for the two hosts: per CP engine and packet, its
//! opcode, fields ([`PacketField`]) and enums. `shadowed_gfx115` and `shadowed_gfx12` are the
//! register ranges ([`RegisterRange`]) the CP register shadow restores on the two hosts.

/// A register, descriptor or packet field: `width` bits from bit `shift`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Field {
    pub shift: u32,
    pub width: u32,
}

impl Field {
    pub const fn new(shift: u32, width: u32) -> Self {
        Self { shift, width }
    }

    /// The field's bits in place.
    pub const fn mask(self) -> u32 {
        (((1u64 << self.width) - 1) << self.shift) as u32
    }

    /// The field's value in `word`.
    pub const fn get(self, word: u32) -> u32 {
        (word & self.mask()) >> self.shift
    }

    /// `value` in place, bits beyond the field's width dropped.
    pub const fn put(self, value: u32) -> u32 {
        ((value as u64) << self.shift) as u32 & self.mask()
    }

    /// `word` with the field set to `value`.
    pub const fn set(self, word: u32, value: u32) -> u32 {
        (word & !self.mask()) | self.put(value)
    }
}

/// A field of a packet dword (dword 0 is the header).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PacketField {
    pub dword: u32,
    pub field: Field,
}

impl PacketField {
    pub const fn new(dword: u32, shift: u32, width: u32) -> Self {
        Self { dword, field: Field::new(shift, width) }
    }

    /// `value` in the field of `packet`, bits beyond the field's width dropped.
    pub fn set(self, packet: &mut [u32], value: u32) {
        let word = &mut packet[self.dword as usize];
        *word = self.field.set(*word, value);
    }

    /// The field's value in `packet`.
    pub fn get(self, packet: &[u32]) -> u32 {
        self.field.get(packet[self.dword as usize])
    }
}

/// How each guest gfx10 register reaches a host generation (decisions D51), generated from
/// Mesa's register databases and the class list `pm4-proc/agc/register_classes.json`: for every
/// dword of the context, SH and user-config banks its class, its host register and the rule that
/// converts its value. The runtime's `gpu::agc::registers` implements the hooks.
pub mod conversion {
    /// A register bank as the tables index it.
    #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, PartialOrd, Ord)]
    pub enum Bank {
        Context,
        Shader,
        UserConfig,
    }

    impl Bank {
        pub const ALL: [Bank; 3] = [Bank::Context, Bank::Shader, Bank::UserConfig];

        /// The dwords the tables cover.
        pub const fn dwords(self) -> u32 {
            match self {
                Bank::Context | Bank::Shader => 0x400,
                Bank::UserConfig => 0x2000,
            }
        }

        const fn from_bits(bits: u32) -> Self {
            match bits {
                0 => Bank::Context,
                1 => Bank::Shader,
                _ => Bank::UserConfig,
            }
        }
    }

    /// The conversion classes of decisions D51.
    #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
    pub enum Class {
        /// Unchanged, at the same offset.
        Pass,
        /// Unchanged, at another offset.
        Move,
        /// The value through a field rule: a hook or a field program.
        Field,
        /// One guest register, several host registers.
        Split,
        /// The guest register owns some bits of a host register (`CONTEXT_REG_RMW`).
        Merge,
        /// A surface's base or swizzle mode: the mirror bit (D51 point 1).
        Addr,
        /// A host value the shader object carries (D52), at the host's offset.
        Object,
        /// Nothing on the host, nothing lost.
        Drop,
        /// Handled by a conversion of its own.
        Guest,
        /// Not decided yet: reported when written, nothing written.
        Pending,
    }

    impl Class {
        pub const ALL: [Class; 10] = [
            Class::Pass,
            Class::Move,
            Class::Field,
            Class::Split,
            Class::Merge,
            Class::Addr,
            Class::Object,
            Class::Drop,
            Class::Guest,
            Class::Pending,
        ];

        pub const fn name(self) -> &'static str {
            match self {
                Class::Pass => "PASS",
                Class::Move => "MOVE",
                Class::Field => "FIELD",
                Class::Split => "SPLIT",
                Class::Merge => "MERGE",
                Class::Addr => "ADDR",
                Class::Object => "OBJECT",
                Class::Drop => "DROP",
                Class::Guest => "GUEST",
                Class::Pending => "PENDING",
            }
        }
    }

    /// What converts a register's value.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum Rule {
        None,
        /// A conversion of the runtime: `Hook::ALL[index]`.
        Hook(u16),
        /// A field program: `PROGRAMS[index]`.
        Program(u16),
    }

    /// One guest register on one host: class [3:0], host bank [5:4], host dword [18:6], rule
    /// kind [19] and rule index plus one [31:20].
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct Conversion(pub u32);

    impl Conversion {
        pub const fn class(self) -> Class {
            Class::ALL[(self.0 & 0xf) as usize]
        }

        /// The host register's bank.
        pub const fn bank(self) -> Bank {
            Bank::from_bits(self.0 >> 4 & 3)
        }

        /// The host register's dword in its bank.
        pub const fn dword(self) -> u32 {
            self.0 >> 6 & 0x1fff
        }

        pub const fn rule(self) -> Rule {
            match self.0 >> 20 {
                0 => Rule::None,
                index if self.0 & 1 << 19 != 0 => Rule::Program(index as u16 - 1),
                index => Rule::Hook(index as u16 - 1),
            }
        }
    }

    /// A guest field `width` bits wide at `from`, at host bit `to`.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct FieldMove {
        pub from: u8,
        pub to: u8,
        pub width: u8,
    }

    /// A field program: the bits that stay, and the fields that move.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct FieldProgram {
        pub keep: u32,
        pub moves: &'static [FieldMove],
    }

    impl FieldProgram {
        pub const fn apply(&self, value: u32) -> u32 {
            let mut out = value & self.keep;
            let mut index = 0;
            while index < self.moves.len() {
                let field = self.moves[index];
                let bits = ((1u64 << field.width) - 1) as u32;
                out |= ((value >> field.from) & bits) << field.to;
                index += 1;
            }
            out
        }
    }

    /// Whether every bit of `count` from `first` is set: one or two masked words and whole ones.
    fn all_set(bits: &[u64], first: u32, count: u32) -> bool {
        let end = first as u64 + count as u64;
        if count == 0 || end > bits.len() as u64 * 64 {
            return count == 0;
        }
        let (head_word, tail_word) = ((first / 64) as usize, ((end - 1) / 64) as usize);
        let head = !0u64 << (first % 64);
        let tail = !0u64 >> (63 - (end - 1) % 64);
        if head_word == tail_word {
            return bits[head_word] & head & tail == head & tail;
        }
        bits[head_word] & head == head
            && bits[tail_word] & tail == tail
            && bits[head_word + 1..tail_word].iter().all(|&word| word == !0)
    }

    /// One bank's conversions: an entry per dword, and bitmaps of the dwords that pass unchanged
    /// and of those a title may fill in after recording (the host packet is laid out as the
    /// guest's: PASS, and OBJECT at the guest's offset).
    pub struct BankConversions {
        pub entries: &'static [u32],
        pub pass: &'static [u64],
        pub in_place: &'static [u64],
    }

    impl BankConversions {
        pub fn get(&self, dword: u32) -> Option<Conversion> {
            self.entries.get(dword as usize).map(|&word| Conversion(word))
        }

        /// Whether the `count` registers from `first` all pass unchanged.
        pub fn passes(&self, first: u32, count: u32) -> bool {
            all_set(self.pass, first, count)
        }

        /// Whether a title may fill the `count` registers from `first` in after recording.
        pub fn in_place(&self, first: u32, count: u32) -> bool {
            all_set(self.in_place, first, count)
        }
    }

    /// How the guest registers reach one host: per bank, the conversions and how many registers
    /// each class has, and the PENDING registers with why.
    pub struct HostConversions {
        pub banks: [BankConversions; 3],
        pub counts: [[u32; 10]; 3],
        pub pending: &'static [(Bank, u16, &'static str)],
    }

    impl HostConversions {
        pub fn bank(&self, bank: Bank) -> &BankConversions {
            &self.banks[bank as usize]
        }

        pub fn get(&self, bank: Bank, dword: u32) -> Option<Conversion> {
            self.bank(bank).get(dword)
        }

        /// The guest registers of `bank` in `class`.
        pub fn count(&self, bank: Bank, class: Class) -> u32 {
            self.counts[bank as usize][class as usize]
        }
    }

    pm4_proc::register_conversions!(in crate::conversion);

    /// The name of guest register `dword` of `bank`, PS5-only ones by the class list.
    pub fn name(bank: Bank, dword: u32) -> Option<&'static str> {
        NAMES
            .binary_search_by(|&(at_bank, at, _)| (at_bank, u32::from(at)).cmp(&(bank, dword)))
            .ok()
            .map(|index| NAMES[index].2)
    }
}

/// Registers in a row (Mesa's `ac_reg_range`): `size` bytes of them from byte address `offset`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RegisterRange {
    pub offset: u32,
    pub size: u32,
}

impl RegisterRange {
    pub const fn new(offset: u32, size: u32) -> Self {
        Self { offset, size }
    }

    /// The byte address after the last register.
    pub const fn end(self) -> u32 {
        self.offset + self.size
    }

    /// Whether the register at byte address `offset` is in the range.
    pub const fn contains(self, offset: u32) -> bool {
        offset >= self.offset && offset < self.end()
    }
}

pm4_proc::cp_packets!(gfx11 in crate);
pm4_proc::cp_packets!(gfx12 in crate);
pm4_proc::registers!(gfx10 in crate);
pm4_proc::registers!(gfx115 in crate);
pm4_proc::registers!(gfx12 in crate);
pm4_proc::registers!(gfx10_rsrc in crate);
pm4_proc::registers!(gfx115_rsrc in crate);
pm4_proc::registers!(gfx12_rsrc in crate);
pm4_proc::packets!(in crate);
pm4_proc::shadowed_ranges!(gfx115 in crate);
pm4_proc::shadowed_ranges!(gfx12 in crate);

/// The register maps for direct host PM4 recording.
pub mod host_map {
    pub use crate::conversion::{Bank, PROGRAMS};

    /// A dword offset relative to the start of its register bank.
    #[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
    pub struct Register {
        pub bank: Bank,
        pub dword: u16,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum Class {
        /// Same value at the same offset.
        Pass,
        /// Same value at a different offset or bank.
        Move,
        /// Single-value conversion by a field program or pure hook.
        Field,
        /// Host value provided by a shader object at creation.
        Object,
        /// Host state initialized by the queue. Guest writes are discarded.
        Driver,
        /// Discard the guest write.
        Drop,
        /// Accept a value or predicate without a host write.
        Reject,
        /// Awaiting a mapping decision for this host.
        Pending,
    }

    impl Class {
        pub const ALL: [Self; 8] =
            [Self::Pass, Self::Move, Self::Field, Self::Object, Self::Driver, Self::Drop, Self::Reject, Self::Pending];

        pub const fn name(self) -> &'static str {
            ["PASS", "MOVE", "FIELD", "OBJECT", "DRIVER", "DROP", "REJECT", "PENDING"][self as usize]
        }

        /// Whether recording a guest write may program the host register.
        pub const fn guest_owned(self) -> bool {
            matches!(self, Self::Pass | Self::Move | Self::Field | Self::Object)
        }
    }

    /// A REJECT entry accepts values for which `guest & mask == value` and emits no write.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct AcceptedValue {
        pub mask: u32,
        pub value: u32,
    }

    impl AcceptedValue {
        pub const fn accepts(self, guest: u32) -> bool {
            guest & self.mask == self.value
        }
    }

    /// ORs the mirror window bit into the high part of a surface address.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct MirrorAddress {
        pub mask: u32,
    }

    impl MirrorAddress {
        pub const fn apply(self, guest: u32) -> u32 {
            guest | self.mask
        }
    }

    /// Gfx11.5 surface mode conversions. All fields come from one register value.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum SurfaceMode {
        Color,
        Depth,
        Stencil,
    }

    impl SurfaceMode {
        pub const fn apply(self, value: u32) -> u32 {
            use crate::{gfx10 as guest, gfx115 as host};
            match self {
                Self::Color => {
                    use guest::CB_COLOR0_ATTRIB3 as src;
                    use host::CB_COLOR0_ATTRIB3 as dst;
                    let mode = src::COLOR_SW_MODE.get(value) as usize;
                    let map = if src::RESOURCE_TYPE.get(value) == 2 {
                        &GFX115_COLOR_SWIZZLE_3D
                    } else {
                        &GFX115_COLOR_SWIZZLE_2D
                    };
                    let keep = src::MIP0_DEPTH.mask()
                        | src::META_LINEAR.mask()
                        | src::RESOURCE_TYPE.mask()
                        | src::DCC_PIPE_ALIGNED.mask();
                    (value & keep) | dst::COLOR_SW_MODE.put(map[mode] as u32)
                }
                Self::Depth => {
                    use host::DB_Z_INFO as dst;
                    // The host keeps the title's HTILE (D111), so TILE_SURFACE_ENABLE and the
                    // plane and clear fields stay the title's. gfx11 iterates every depth and
                    // stencil surface in 256-byte blocks (Mesa `ac_init_gfx9_ds_surface`).
                    let host = value | dst::ITERATE_256.mask();
                    if guest::DB_Z_INFO::FORMAT.get(value) == 0 {
                        dst::NUM_SAMPLES.set(host, 3)
                    } else {
                        dst::SW_MODE.set(host, GFX115_DEPTH_SWIZZLE)
                    }
                }
                Self::Stencil => {
                    use host::DB_STENCIL_INFO as dst;
                    let host = value | dst::ITERATE_256.mask();
                    if guest::DB_STENCIL_INFO::FORMAT.get(value) == 0 {
                        host
                    } else {
                        dst::SW_MODE.set(host, GFX115_DEPTH_SWIZZLE)
                    }
                }
            }
        }
    }

    /// IDs for single-value conversions. Shader engine counts, scratch budgets and the null
    /// pixel program address are device constants supplied by the encoder.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum PureHook {
        DbRenderControl,
        Gfx12Exports,
        Gfx12DepthView,
        DbCountControl,
        DbRenderOverride,
        DbShaderControl,
        HardwareScreenOffset,
        SpiPsInputCntl,
        SpiPsInControl,
        CbColorControl,
        PaScShaderControl,
        PaClVsOutCntl,
        PaSuLineStippleCntl,
        PaScModeCntl0,
        VgtDrawPayloadCntl,
        VgtTfParam,
        VgtGsOutPrimType,
        CbColorInfo,
        CbColorAttrib,
        CbColorFdccControl,
        CbColorDccBase,
        DbHtileSurface,
        GeMultiPrimIbResetEn,
        GeCntl,
        VgtHsOffchipParam,
        VgtTfRingSize,
        PaClNggCntl,
        ScissorTl,
        GsInstanceCnt,
        GeometryMaxOutput,
        GeometryNggSubgroup,
        GeometryPositionFormat,
        VgtShaderStagesEn,
        VgtPrimitiveType,
        VgtIndexType,
        /// Blend factor conversion of CB_BLENDn_CONTROL only.
        CbBlendFactors,
        MirrorAddress(MirrorAddress),
        SurfaceMode(SurfaceMode),
        ScratchGraphics,
        ScratchCompute,
        PixelProgramLo,
        PixelProgramHi,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub enum Rule {
        None,
        /// Index into [`PROGRAMS`].
        Program(u16),
        Hook(PureHook),
        Accept(AcceptedValue),
        /// Explicit initial value in the driver's default image.
        Default(u32),
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct Flags {
        /// The game can fill this value in after recording.
        pub late_fill: bool,
        /// Index to place in the SET_UCONFIG_REG_INDEX header. Zero uses a plain SET.
        pub uconfig_index: u8,
        /// The host slot is included in the queue's shadow LOAD ranges.
        pub shadowed: bool,
        /// Also needs indexed replay in the CP restore slot (VGT_INDEX_TYPE).
        pub cp_replay: bool,
    }

    /// A dense table word. Zero marks an unnamed guest offset. The remaining layout is class
    /// plus one [3:0], host bank [5:4], host dword [18:6], index [20:19], late fill [21],
    /// shadowed [22], CP replay [23], rule index [31:24].
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct Entry(u32);

    impl Entry {
        const EMPTY: Self = Self(0);

        const fn new(class: Class, host: Register, rule: u8, flags: Flags) -> Self {
            Self(
                (class as u32 + 1)
                    | (host.bank as u32) << 4
                    | (host.dword as u32) << 6
                    | (flags.uconfig_index as u32) << 19
                    | (flags.late_fill as u32) << 21
                    | (flags.shadowed as u32) << 22
                    | (flags.cp_replay as u32) << 23
                    | (rule as u32) << 24,
            )
        }

        pub const fn class(self) -> Class {
            Class::ALL[(self.0 & 0xf) as usize - 1]
        }

        /// The mapped or driver-owned register, or the original slot for DROP, REJECT and
        /// PENDING. Use [`Self::target`] to find where recording may write.
        pub const fn host(self) -> Register {
            Register { bank: Bank::ALL[(self.0 >> 4 & 3) as usize], dword: (self.0 >> 6 & 0x1fff) as u16 }
        }

        pub const fn target(self) -> Option<Register> {
            if self.class().guest_owned() {
                Some(self.host())
            } else {
                None
            }
        }

        pub fn rule(self) -> Rule {
            RULES[(self.0 >> 24) as usize]
        }

        pub const fn flags(self) -> Flags {
            Flags {
                late_fill: self.0 & (1 << 21) != 0,
                uconfig_index: (self.0 >> 19 & 3) as u8,
                shadowed: self.0 & (1 << 22) != 0,
                cp_replay: self.0 & (1 << 23) != 0,
            }
        }
    }

    /// Dword offsets as bits in consecutive 64-bit words.
    #[derive(Clone, Copy, Debug)]
    pub struct Bitmap(pub &'static [u64]);

    impl Bitmap {
        pub fn contains(self, dword: u32) -> bool {
            self.0.get((dword / 64) as usize).is_some_and(|word| word & (1 << (dword % 64)) != 0)
        }

        /// Whether every bit for the nonempty range is set.
        pub fn all_set(self, first: u32, count: u32) -> bool {
            let Some(last) = count.checked_sub(1).and_then(|offset| first.checked_add(offset)) else { return false };
            let (start, end) = ((first / 64) as usize, (last / 64) as usize);
            if end >= self.0.len() {
                return false;
            }
            let head = u64::MAX << (first % 64);
            let tail = u64::MAX >> (63 - last % 64);
            if start == end {
                let mask = head & tail;
                return self.0[start] & mask == mask;
            }
            self.0[start] & head == head
                && self.0[end] & tail == tail
                && self.0[start + 1..end].iter().all(|&word| word == u64::MAX)
        }
    }

    pub struct BankMap {
        entries: &'static [Entry],
        /// Host slots with no register in the Mesa database.
        pub holes: Bitmap,
        /// Guest slots the game may fill after recording.
        pub late_fill: Bitmap,
        /// Identity targets and DROP at host holes, excluding indexed writes.
        set: Bitmap,
    }

    impl BankMap {
        pub fn get(&self, dword: u32) -> Option<Entry> {
            self.entries.get(dword as usize).copied().filter(|entry| *entry != Entry::EMPTY)
        }
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct SetRun {
        pub first: Register,
        /// Nonzero selects SET_UCONFIG_REG_INDEX.
        pub uconfig_index: u8,
    }

    /// CP engines that list an opcode. Valid packet fields may differ per engine.
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    pub struct PacketEngines(u8);

    impl PacketEngines {
        pub const fn pfp(self) -> bool {
            self.0 & 1 != 0
        }
        pub const fn me(self) -> bool {
            self.0 & 2 != 0
        }
        pub const fn mec(self) -> bool {
            self.0 & 4 != 0
        }
        pub const fn graphics(self) -> bool {
            self.pfp() || self.me()
        }
    }

    pub struct HostMap {
        banks: [BankMap; 3],
        names: &'static [(Register, &'static str)],
        packet_engines: &'static [u8; 256],
        /// Guest slots whose mappings are undecided, with the reason.
        pub pending: &'static [(Register, &'static str)],
        /// Guest-owned slots absent from the LOAD ranges, including those restored by CP replay.
        pub unshadowed: &'static [Register],
    }

    impl HostMap {
        pub fn bank(&self, bank: Bank) -> &BankMap {
            &self.banks[bank as usize]
        }

        pub fn get(&self, bank: Bank, dword: u32) -> Option<Entry> {
            self.bank(bank).get(dword)
        }

        /// The first host register of a single SH/uconfig SET. The caller writes zero in any
        /// DROP holes. Indexed uconfig registers take their own packet.
        pub fn set_run(&self, bank: Bank, first: u32, count: u32) -> Option<SetRun> {
            if bank == Bank::Context {
                return None;
            }
            let table = self.bank(bank);
            let host = Register { bank, dword: u16::try_from(first).ok()? };
            if table.set.all_set(first, count) {
                return Some(SetRun { first: host, uconfig_index: 0 });
            }
            let entry = table.get(first)?;
            let moved = entry.host();
            if count != 0 && entry.class() == Class::Move && moved.bank == bank && moved != host {
                let consecutive = (0..count).all(|i| {
                    first.checked_add(i).and_then(|at| table.get(at)).is_some_and(|next| {
                        next.class() == Class::Move && next.flags().uconfig_index == 0
                            && next.host().bank == bank
                            && u32::from(next.host().dword) == u32::from(moved.dword) + i
                    })
                });
                if consecutive {
                    return Some(SetRun { first: moved, uconfig_index: 0 });
                }
            }
            if count == 1 {
                let index = entry.flags().uconfig_index;
                if index != 0 && entry.target() == Some(host) {
                    return Some(SetRun { first: host, uconfig_index: index });
                }
            }
            None
        }

        pub fn name(&self, register: Register) -> Option<&'static str> {
            let index = self.names.binary_search_by_key(&register, |&(at, _)| at).ok()?;
            Some(self.names[index].1)
        }

        pub fn packet_engines(&self, opcode: u32) -> PacketEngines {
            PacketEngines(self.packet_engines.get(opcode as usize).copied().unwrap_or(0))
        }
    }

    pm4_proc::host_register_maps!(in crate::host_map);
}
