use super::*;

#[test]
fn recycling_a_state_chunk_forgets_the_previous_depth_clear() {
    let registry = Registry::default();
    let mut guest = [ShaderRegister::default(); 17];
    guest[0].offset = 0x10000010;
    guest[15].value = 1.0f32.to_bits();
    let converted = [ShaderRegister {
        offset: 5,
        value: 0,
    }; 17];
    assert!(capture(&guest[..16]).is_none());
    assert!(capture(&[guest, guest].concat()).is_none());
    registry.publish(0x20_0000_0000, 17, capture(&guest), &converted);
    let saved = *registry.0.read().unwrap().get(&0x20_0000_0000).unwrap();
    assert_eq!(saved.first, 17);
    assert_eq!(saved.guest, guest);
    assert_eq!(saved.host, converted);
    registry.publish(0x20_0000_0000, 0, None, &converted);
    assert!(registry.0.read().unwrap().is_empty());
}
