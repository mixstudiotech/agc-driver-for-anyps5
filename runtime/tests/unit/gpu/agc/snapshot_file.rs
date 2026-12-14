use super::*;

#[test]
fn literal_permissions_round_trip_and_old_snapshots_remain_unproven() {
    let record = TranslationRecord {
        host_address: 0x200000,
        request: ProgramRequest { guest_address: 0x10000, blob_address: 0x10000, blob_bytes: 64,
            stage: ShaderStage::Compute, wave_size: 64, guest_rsrc1: 0, guest_rsrc2: 0,
            pixel: None, link: LinkInputs::default(),
            attribute_ring: Some(AttributeRing { address: 0x20_0000, bytes_per_se: 0x160000, shader_engines: 4 }),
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
    assert_eq!(current.request.attribute_ring.unwrap().shader_engines, 4);
    for es_input in [EsInput::Vertex, EsInput::Domain, EsInput::Geometry4, EsInput::Mesh1d] {
        let mut req = current.request.clone();
        req.stage = ShaderStage::Vertex;
        req.es_input = es_input;
        let mut encoded = Out(Vec::new());
        encoded.request(&req);
        let mut input = In(&encoded.0);
        assert_eq!(input.request(VERSION).unwrap().es_input, es_input);
        assert!(input.0.is_empty());
        let old = In(&encoded.0).request(5);
        if matches!(es_input, EsInput::Geometry4 | EsInput::Mesh1d) {
            assert!(old.is_err());
        } else {
            assert_eq!(old.unwrap().es_input, es_input);
        }
        let tag = encoded.0.len() - 5;
        encoded.0[tag] = u8::MAX;
        assert!(In(&encoded.0).request(VERSION).is_err());
    }
    // v4 ends the request with two stage bytes and a four-byte scratch count.
    let mut request = Out(Vec::new());
    request.request(&record.request);
    let engines = 8 + request.0.len() - 6 - 4;
    assert_eq!(&out.0[engines..engines + 4], &4u32.to_le_bytes());
    out.0.drain(engines..engines + 4);
    let mut input = In(&out.0);
    let v4 = input.record(4).unwrap();
    assert_eq!(v4.request.attribute_ring.unwrap().shader_engines, 2);
    assert_eq!(v4.inline_data, record.inline_data);
    assert!(input.0.is_empty());
    // Version 3 has the v4 record prefix, without the final permission byte.
    out.0.pop();
    let mut input = In(&out.0);
    let old = input.record(3).unwrap().inline_data.unwrap();
    assert_eq!(old.host_address, 0x210000);
    assert_eq!(old.bytes, 64);
    assert!(!old.read_only, "an old capture must not invent a GPU permission proof");
    assert!(input.0.is_empty());
}
