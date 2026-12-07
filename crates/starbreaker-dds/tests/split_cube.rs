//! Cubemaps. A standard DDS cube holds each face's whole mip chain in turn. A
//! split one's sibling files hold one mip each, all faces, and its base file
//! holds the remaining mips face after face. `DdsFile` keeps every cube mip as
//! its six faces in order, and writes cubes back out in the standard layout.

use std::collections::HashMap;

use starbreaker_dds::{DdsFile, FsSiblingReader, ReadSibling};

struct MemSiblings(HashMap<String, Vec<u8>>);

impl ReadSibling for MemSiblings {
    fn read_sibling(&self, suffix: &str) -> Option<Vec<u8>> {
        self.0.get(suffix).cloned()
    }
}

/// A BC6H cube header (DX10, TEXTURECUBE) of `size` x `size` with `mips` mips.
fn cube_header(size: u32, mips: u32) -> Vec<u8> {
    let mut out = b"DDS ".to_vec();
    let mut header = [0u32; 31];
    header[0] = 124;
    header[1] = 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000; // caps, height, width, pixelformat, mipmapcount
    header[2] = size;
    header[3] = size;
    header[6] = mips;
    header[18] = 32; // pixel format size
    header[19] = 0x4; // DDPF_FOURCC
    header[20] = u32::from_le_bytes(*b"DX10");
    header[26] = 0x1000 | 0x8 | 0x400000; // texture, complex, mipmap
    header[27] = 0xFE00; // cubemap, all six faces
    for value in header {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in [95u32, 3, 0x4, 1, 0] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

/// Bytes that say which face and mip they belong to.
fn block(face: usize, mip: usize, len: usize) -> Vec<u8> {
    vec![(face * 16 + mip) as u8; len]
}

#[test]
fn tail_mips_are_read_face_after_face() {
    // 16x16 BC6H: mip 0 = 256 bytes a face (in .1), mips 1 and 2 = 64 + 16 (in the base file).
    let sizes = [256usize, 64, 16];
    let mut base = cube_header(16, 3);
    for face in 0..6 {
        for (mip, &size) in sizes.iter().enumerate().skip(1) {
            base.extend(block(face, mip, size));
        }
    }
    let sibling: Vec<u8> = (0..6).flat_map(|face| block(face, 0, sizes[0])).collect();
    let reader = MemSiblings(HashMap::from([(".1".to_string(), sibling)]));

    let dds = DdsFile::from_split(&base, &reader).unwrap();

    assert_eq!(dds.mip_data.len(), 3);
    for (mip, &size) in sizes.iter().enumerate() {
        let expected: Vec<u8> = (0..6).flat_map(|face| block(face, mip, size)).collect();
        assert_eq!(
            dds.mip_data[mip], expected,
            "mip {mip} is not its six faces in order"
        );
    }
}

#[test]
fn a_cube_with_no_siblings_is_read_face_after_face() {
    let sizes = [64usize, 16];
    let mut base = cube_header(8, 2);
    for face in 0..6 {
        for (mip, &size) in sizes.iter().enumerate() {
            base.extend(block(face, mip, size));
        }
    }
    let dds = DdsFile::from_split(&base, &MemSiblings(HashMap::new())).unwrap();
    for (mip, &size) in sizes.iter().enumerate() {
        let expected: Vec<u8> = (0..6).flat_map(|face| block(face, mip, size)).collect();
        assert_eq!(dds.mip_data[mip], expected, "mip {mip}");
    }
}

/// A standard DDS cube: each face's whole mip chain in turn.
fn standard_cube(size: u32, sizes: &[usize]) -> Vec<u8> {
    let mut out = cube_header(size, sizes.len() as u32);
    for face in 0..6 {
        for (mip, &len) in sizes.iter().enumerate() {
            out.extend(block(face, mip, len));
        }
    }
    out
}

#[test]
fn a_standard_cube_is_read_face_after_face() {
    let sizes = [256usize, 64, 16];
    let dds = DdsFile::from_bytes(&standard_cube(16, &sizes)).unwrap();
    assert_eq!(dds.mip_data.len(), 3);
    for (mip, &size) in sizes.iter().enumerate() {
        let expected: Vec<u8> = (0..6).flat_map(|face| block(face, mip, size)).collect();
        assert_eq!(dds.mip_data[mip], expected, "mip {mip}");
    }
}

#[test]
fn a_cube_round_trips_as_a_standard_dds() {
    let file = standard_cube(16, &[256, 64, 16]);
    assert_eq!(DdsFile::from_bytes(&file).unwrap().to_dds(), file);

    // A split cube writes out as the same standard file.
    let mut base = cube_header(16, 3);
    for face in 0..6 {
        base.extend(block(face, 1, 64));
        base.extend(block(face, 2, 16));
    }
    let sibling: Vec<u8> = (0..6).flat_map(|face| block(face, 0, 256)).collect();
    let reader = MemSiblings(HashMap::from([(".1".to_string(), sibling)]));
    assert_eq!(DdsFile::from_split(&base, &reader).unwrap().to_dds(), file);
}

/// The Idris hangar look-dev probe: 256x256 BC6H, 7 mips; .4 .. .1 hold mips 0-3,
/// the base file's 2,016-byte tail holds mips 4-6 (256 + 64 + 16 bytes) per face.
/// Each mip is a wider blur of the same face, so a face's mean moves smoothly from
/// one mip to the next. Read mip-major, mips 4-6 of five faces hold other faces'
/// data, and the means jump (face 0: 0.036 at mip 4, 0.016 at mip 5).
#[test]
#[ignore = "requires extracted game data on disk"]
fn idris_probe_faces_stay_in_order_down_the_mips() {
    let path = "E:/06. Dev Projects/.recycle/2026-12-06/probehdr/Engine/EngineAssets/Textures/LookDevelopmentMode/envprobes/environmentprobe_idris_hangar_cm.dds";
    let base = std::fs::read(path).unwrap();
    let dds = DdsFile::from_split(&base, &FsSiblingReader::new(path)).unwrap();
    assert_eq!(dds.mip_data.len(), 7);

    let face_mean = |mip: usize, face: usize| -> f32 {
        let (w, h) = dds.dimensions(mip);
        let per_face = dds.mip_data[mip].len() / 6;
        let bytes = &dds.mip_data[mip][face * per_face..(face + 1) * per_face];
        let rgb = starbreaker_dds::decode::decode_bc6h_to_float_rgb(bytes, w, h).unwrap();
        rgb.iter().sum::<f32>() / rgb.len() as f32
    };
    for face in 0..6 {
        let (m3, m4, m5, m6) = (
            face_mean(3, face),
            face_mean(4, face),
            face_mean(5, face),
            face_mean(6, face),
        );
        println!("face {face}: mip3 {m3:.4} mip4 {m4:.4} mip5 {m5:.4} mip6 {m6:.4}");
        for (mip, previous, mean) in [(4, m3, m4), (5, m4, m5), (6, m5, m6)] {
            let step = mean / previous;
            assert!(
                (0.67..1.5).contains(&step),
                "face {face} mip {mip}: {mean:.4} after {previous:.4}"
            );
        }
    }
}
