use super::*;

#[test]
fn literal_permissions_round_trip_and_old_snapshots_remain_unproven() {
    let record = TranslationRecord {
        host_address: 0x200000,
        request: ProgramRequest { guest_address: 0x10000, blob_address: 0x10000, blob_bytes: 64,
            stage: ShaderStage::Compute, wave_size: 64, guest_rsrc1: 0, guest_rsrc2: 0,
            pixel: None, link: LinkInputs::default(), attribute_ring: None,
            vertex_stage: VertexStage::EsGs, es_input: EsInput::Vertex, scratch_bytes_per_lane: 0 },
        dwords: 1, stub: false, regions: Vec::new(), second_half: None, link_cell: None,
        inline_data: Some(shader::InlineData { guest_address: 0x10000, host_address: 0x210000,
            bytes: 64, read_only: true }),
    };
    let mut out = Out(Vec::new());
    out.record(&record);
    let mut input = In(&out.0);
    let current = input.record(VERSION).unwrap();
    assert_eq!(current.inline_data, record.inline_data);
    assert_eq!(current.request.guest_address, record.request.guest_address);
    assert!(input.0.is_empty());
    // Version 3 has the same record prefix, without the final permission byte.
    out.0.pop();
    let mut input = In(&out.0);
    let old = input.record(3).unwrap().inline_data.unwrap();
    assert_eq!(old.host_address, 0x210000);
    assert_eq!(old.bytes, 64);
    assert!(!old.read_only, "an old capture must not invent a GPU permission proof");
    assert!(input.0.is_empty());
}
