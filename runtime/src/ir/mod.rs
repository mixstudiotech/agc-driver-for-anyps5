pub const SHADER_REGISTER_BASE: u32 = 0x2c00;
pub const CONTEXT_REGISTER_BASE: u32 = 0xa000;
pub const UCONFIG_REGISTER_BASE: u32 = 0xc000;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub enum RegisterBank {
    Shader,
    Context,
    UserConfig,
}

impl RegisterBank {
    pub const fn base(self) -> u32 {
        match self {
            Self::Shader => SHADER_REGISTER_BASE,
            Self::Context => CONTEXT_REGISTER_BASE,
            Self::UserConfig => UCONFIG_REGISTER_BASE,
        }
    }

    pub const fn set_opcode(self) -> u32 {
        match self {
            Self::Shader => 0x76,
            Self::Context => 0x69,
            Self::UserConfig => 0x79,
        }
    }

    pub const fn size(self) -> u32 {
        match self {
            Self::Shader | Self::Context => 0x400,
            Self::UserConfig => 0x4000,
        }
    }
}
