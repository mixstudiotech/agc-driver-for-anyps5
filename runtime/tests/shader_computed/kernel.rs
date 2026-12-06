pub const BASE: u64 = 0x1_2345_0000;
pub const END: u32 = 0xbf81_0000;
pub const MARK: u32 = 0x5a17_c0de;

pub fn mov(dst: u8, src: u8) -> u32 {
    0xbe80_0300 | u32::from(dst) << 16 | u32::from(src)
}
pub fn literal(words: &mut Vec<u32>, dst: u8, value: u32) {
    words.extend([mov(dst, 255), value]);
}

pub struct Kernel {
    pub words: Vec<u32>,
    pub offset: u64,
    pub return_pc: u64,
    pub marker: u8,
    pub callee: u32,
}

impl Kernel {
    pub fn new(source: u8, destination: u8) -> Self {
        Self::at(source, destination, BASE)
    }

    pub fn at(source: u8, destination: u8, base: u64) -> Self {
        let marker = if destination == 104 { 102 } else { 104 };
        let mut words = vec![mov(105, 105), 0x7e0a_0305, 0]; // v_mov_b32 v5,v5; conditional static entry
        let getpc = words.len();
        words.extend([
            0xbe80_1f00 | u32::from(source) << 16,
            0x8000_0000 | u32::from(source) << 16 | 12 << 8 | u32::from(source),
            0x8200_0000 | u32::from(source + 1) << 16 | 13 << 8 | u32::from(source + 1),
            0xbf06_800e, // s_cmp_eq_u32 s14,0
            0xbe80_2100 | u32::from(destination) << 16 | u32::from(source),
        ]);
        let return_pc = base + words.len() as u64 * 4;
        let finish = words.len();
        words.push(0);
        let callee = words.len() as u32 * 4;
        literal(&mut words, marker, MARK);
        words.push(0xbe80_2000 | u32::from(destination));
        let end = words.len();
        words.push(END);
        words[2] = 0xbf85_0000 | ((callee / 4 - 3) & 0xffff);
        words[finish] = 0xbf82_0000 | ((end - finish - 1) as u32 & 0xffff);
        let anchor = base + (getpc as u64 + 1) * 4;
        Self {
            words,
            offset: base + u64::from(callee) - anchor,
            return_pc,
            marker,
            callee,
        }
    }
}
