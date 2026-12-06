//! The LayerBlend hue LUT, exported once per export root for the Blender add-on.
//!
//! `layerLib.cfib` `Layer_ApplyComplementWearAndHAL` shifts each layer's albedo
//! and reflectance through `Engine/EngineAssets/Textures/layerblendHueLUT.dds`,
//! an 8x8x16 uncompressed RGB volume (slices 0-7 for a positive hue shift, 8-15
//! for a negative one). The add-on samples it as an 8 x 128 PNG strip, slice `z`
//! in rows `8z .. 8z+7` from the top, which is the volume's own memory order.

use std::io::Cursor;

use starbreaker_p4k::MappedP4k;

/// p4k path of the shipped LUT.
pub(crate) const HUE_LUT_SOURCE: &str = r"Engine\EngineAssets\Textures\layerblendHueLUT.dds";
/// Export-root path the add-on reads (`runtime/hal_utils.py` `HUE_LUT_EXPORT_PATH`).
pub(crate) const HUE_LUT_EXPORT: &str = "Engine/EngineAssets/Textures/layerblendHueLUT.png";

const DDSD_DEPTH: u32 = 0x80_0000;
const DDPF_RGB: u32 = 0x40;

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(offset..offset + 4)?.try_into().ok()?))
}

/// Volume slices of a legacy 24-bit RGB DDS stacked into one PNG strip.
/// `None` for any other layout, so a changed LUT format is never guessed at.
pub(crate) fn hue_lut_strip_png(dds: &[u8]) -> Option<Vec<u8>> {
    if dds.get(0..4)? != b"DDS " || read_u32(dds, 4)? != 124 {
        return None;
    }
    let flags = read_u32(dds, 8)?;
    let (height, width) = (read_u32(dds, 12)?, read_u32(dds, 16)?);
    let depth = if flags & DDSD_DEPTH != 0 { read_u32(dds, 24)?.max(1) } else { 1 };
    let pixel_flags = read_u32(dds, 80)?;
    if pixel_flags & DDPF_RGB == 0 || read_u32(dds, 88)? != 24 {
        return None;
    }
    let masks = [read_u32(dds, 92)?, read_u32(dds, 96)?, read_u32(dds, 100)?];
    let shift = |mask: u32| match mask {
        0x00ff_0000 => Some(2),
        0x0000_ff00 => Some(1),
        0x0000_00ff => Some(0),
        _ => None,
    };
    let byte_of = [shift(masks[0])?, shift(masks[1])?, shift(masks[2])?];
    let texels = (width * height * depth) as usize;
    let payload = dds.get(128..128 + texels * 3)?;
    let rgb: Vec<u8> = payload
        .chunks_exact(3)
        .flat_map(|texel| byte_of.map(|index| texel[index]))
        .collect();
    let image = image::RgbImage::from_raw(width, height * depth, rgb)?;
    let mut png = Vec::new();
    image.write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png).ok()?;
    Some(png)
}

/// The LUT strip from the game's own p4k, or `None` when it is absent or unreadable.
pub(crate) fn read_hue_lut_strip(p4k: &MappedP4k) -> Option<Vec<u8>> {
    let entry = p4k.entry_case_insensitive(HUE_LUT_SOURCE)?;
    hue_lut_strip_png(&p4k.read(entry).ok()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume_dds(width: u32, height: u32, depth: u32, masks: [u32; 3], payload: &[u8]) -> Vec<u8> {
        let mut header = vec![0u32; 31];
        header[0] = 124;
        header[1] = 0x1 | 0x2 | 0x4 | 0x1000 | DDSD_DEPTH;
        header[2] = height;
        header[3] = width;
        header[5] = depth;
        header[18] = 32;
        header[19] = DDPF_RGB;
        header[21] = 24;
        header[22..25].copy_from_slice(&masks);
        let mut bytes = b"DDS ".to_vec();
        bytes.extend(header.iter().flat_map(|v| v.to_le_bytes()));
        bytes.extend_from_slice(payload);
        bytes
    }

    #[test]
    fn stacks_slices_top_down_and_swizzles_bgr() {
        // 1x1x2 volume stored BGR (red mask 0xff0000): slice 0 pure red, slice 1 pure blue.
        let dds = volume_dds(1, 1, 2, [0x00ff_0000, 0x0000_ff00, 0x0000_00ff], &[0, 0, 255, 255, 0, 0]);
        let png = hue_lut_strip_png(&dds).expect("strip");
        let image = image::load_from_memory(&png).unwrap().to_rgb8();
        assert_eq!((image.width(), image.height()), (1, 2));
        assert_eq!(image.get_pixel(0, 0).0, [255, 0, 0]);
        assert_eq!(image.get_pixel(0, 1).0, [0, 0, 255]);
    }

    #[test]
    fn refuses_compressed_or_unknown_layouts() {
        let mut dds = volume_dds(1, 1, 1, [0x00ff_0000, 0x0000_ff00, 0x0000_00ff], &[1, 2, 3]);
        dds[80..84].copy_from_slice(&0x4u32.to_le_bytes()); // DDPF_FOURCC
        assert!(hue_lut_strip_png(&dds).is_none());
        let short = volume_dds(8, 8, 16, [0x00ff_0000, 0x0000_ff00, 0x0000_00ff], &[0; 10]);
        assert!(hue_lut_strip_png(&short).is_none());
    }

    #[test]
    fn shipped_lut_is_an_8x128_strip_with_greys_on_the_diagonal() {
        let Some(p4k) = crate::test_p4k::p4k() else { return };
        let png = read_hue_lut_strip(p4k).expect("shipped LUT");
        let image = image::load_from_memory(&png).unwrap().to_rgb8();
        assert_eq!((image.width(), image.height()), (8, 128));
        // Slice z, row y, column x holds (x, y, z) / 7 at neutral: greys map to themselves.
        for i in 0..8u32 {
            let grey = ((i * 255 + 3) / 7) as u8; // round(i * 255 / 7)
            assert_eq!(image.get_pixel(i, i * 8 + i).0, [grey; 3]);
        }
    }
}
