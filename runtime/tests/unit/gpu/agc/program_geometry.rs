#[test]
fn geometry_route_excludes_passthrough_mesh_and_unbounded_output() {
    use super::object::{geometry4, ESGS_ITEM, OUTPUT_LIMIT};
    use crate::agc::ShaderRegister;
    let mut cx = [
        ShaderRegister {
            offset: ESGS_ITEM,
            value: 4,
        },
        ShaderRegister {
            offset: OUTPUT_LIMIT,
            value: 256,
        },
    ];
    for route in [0x2000, 0x2030, 0x402030] {
        assert!(geometry4(route, &cx));
    }
    for route in [0, 0x2002000, 0x82030, 0x102030, 0x2008, 0x2105] {
        assert!(!geometry4(route, &cx));
    }
    assert!(!geometry4(0x2030, &cx[..1]));
    cx[1].value = 257;
    assert!(!geometry4(0x2030, &cx));
    cx[1].value = 64;
    cx[0].value = 8;
    assert!(!geometry4(0x2030, &cx));
}

#[test]
fn direct_mesh_requires_matching_layout_and_wave() {
    use super::object::{direct_mesh, GS_ONCHIP_CNTL};
    use crate::agc::ShaderRegister;
    for threads in [64, 256] {
        let mut cx = [
            ShaderRegister {
                offset: GS_ONCHIP_CNTL,
                value: 0x400801,
            },
            ShaderRegister {
                offset: 0x2d3,
                value: threads,
            },
            ShaderRegister {
                offset: 0x1ff,
                value: threads,
            },
            ShaderRegister {
                offset: 0x2ce,
                value: threads,
            },
        ];
        assert!(direct_mesh(0x82030, &cx, threads));
        for stages in [0x2030, 0x482030, 0x82020, 0x182030] {
            assert!(!direct_mesh(stages, &cx, threads));
        }
        for i in 0..cx.len() {
            cx[i].value ^= 1;
            assert!(!direct_mesh(0x82030, &cx, threads));
            cx[i].value ^= 1;
            assert!(!direct_mesh(0x82030, &cx[..i], threads));
        }
    }
}
