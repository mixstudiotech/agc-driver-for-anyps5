use super::*;

/// The park translates for every target and keeps the four user SGPRs it reads: the word's
/// address, the ticket and the time limit.
#[test]
fn the_park_translates_with_its_user_sgprs() -> Result<()> {
    for target in shader::TargetIsa::ALL {
        let artifact = compile(target)?;
        assert_eq!(artifact.pgm_rsrc2 >> 1 & 0x1f, 4, "{target:?}");
        assert!(!artifact.code_bytes().is_empty(), "{target:?}");
    }
    Ok(())
}
