use std::io::Write;

use crate::encoders::common::to_8bit_rgb_maybe_a;
use crate::{error::MagickError, image::Image, plan::Modifiers, wm_err, wm_try};
use image::DynamicImage;
use webpx::{EncoderConfig, Preset, Unstoppable};

fn build_webp_config(modifiers: &Modifiers) -> Result<EncoderConfig, MagickError> {
    // imagemagick signals that the image should be lossless with quality=100 or -define webp:lossless=true
    let lossless =
        modifiers.define_bool("webp:lossless")?.unwrap_or(modifiers.quality == Some(100.0));
    let quality = modifiers.quality.unwrap_or(75.0).clamp(0.0, 100.0) as f32;

    let mut config = EncoderConfig::new().quality(quality).lossless(lossless);

    if let Some(preset_str) = modifiers.define_str("webp:preset") {
        let preset = match preset_str.to_ascii_lowercase().as_str() {
            "default" => Preset::Default,
            "picture" => Preset::Picture,
            "photo" => Preset::Photo,
            "drawing" => Preset::Drawing,
            "icon" => Preset::Icon,
            "text" => Preset::Text,
            other => {
                return Err(wm_err!(
                    "unsupported webp:preset `{other}` (expected: default, picture, photo, drawing, icon, text)"
                ));
            }
        };
        config = config.preset(preset);
    }

    if let Some(method) = modifiers.define_u8("webp:method")? {
        if method > 6 {
            return Err(wm_err!("webp:method must be in 0..=6, got {method}"));
        }
        config = config.method(method);
    }

    if let Some(nl) = modifiers.define_u8("webp:near-lossless")? {
        if nl > 100 {
            return Err(wm_err!("webp:near-lossless must be in 0..=100, got {nl}"));
        }
        config = config.near_lossless(nl);
    }

    if let Some(aq) = modifiers.define_u8("webp:alpha-quality")? {
        if aq > 100 {
            return Err(wm_err!("webp:alpha-quality must be in 0..=100, got {aq}"));
        }
        config = config.alpha_quality(aq);
    }

    if let Some(exact) = modifiers.define_bool("webp:exact")? {
        config = config.exact(exact);
    }

    if let Some(sharp) = modifiers.define_bool("webp:sharp-yuv")? {
        config = config.sharp_yuv(sharp);
    }

    if let Some(size) = modifiers.define_usize("webp:target-size")? {
        config = config.target_size(size as u32);
    }

    if let Some(psnr) = modifiers.define_f32("webp:target-psnr")? {
        config = config.target_psnr(psnr);
    }

    if let Some(sns) = modifiers.define_u8("webp:sns-strength")? {
        if sns > 100 {
            return Err(wm_err!("webp:sns-strength must be in 0..=100, got {sns}"));
        }
        config = config.sns_strength(sns);
    }

    if let Some(fs) = modifiers.define_u8("webp:filter-strength")? {
        if fs > 100 {
            return Err(wm_err!("webp:filter-strength must be in 0..=100, got {fs}"));
        }
        config = config.filter_strength(fs);
    }

    if let Some(lm) = modifiers.define_bool("webp:low-memory")? {
        config = config.low_memory(lm);
    }

    Ok(config)
}

pub fn encode<W: Write>(
    image: &Image,
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    // Convert the image to Rgb(a)8, because those are the only formats the encoder supports
    let pixels = to_8bit_rgb_maybe_a(&image.pixels);
    let mut config = build_webp_config(modifiers)?;
    if let Some(icc) = image.icc.clone() {
        config = config.icc_profile(icc);
    }
    if let Some(exif) = image.exif.clone() {
        config = config.exif(exif);
    }
    if let Some(xmp) = image.xmp.clone() {
        config = config.xmp(xmp);
    }

    let webp = match pixels.as_ref() {
        DynamicImage::ImageRgb8(pixels) => {
            config.encode_rgb(pixels.as_raw(), pixels.width(), pixels.height(), Unstoppable)
        }
        DynamicImage::ImageRgba8(pixels) => {
            config.encode_rgba(pixels.as_raw(), pixels.width(), pixels.height(), Unstoppable)
        }
        _ => unreachable!("to_8bit_rgb_maybe_a only returns Rgb8 or Rgba8"),
    }
    .map_err(|e| wm_err!("WebP encoding failed: {e:?}"))?;

    wm_try!(writer.write_all(&webp));
    Ok(())
}

fn push_riff_chunk(out: &mut Vec<u8>, fourcc: &[u8; 4], payload: &[u8]) -> Result<(), MagickError> {
    let len = u32::try_from(payload.len()).map_err(|_| wm_err!("WebP chunk exceeds u32 length"))?;
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
        out.push(0);
    }
    Ok(())
}

/// Extracts `ALPH`, `VP8 `, and `VP8L` bitstream sub-chunks from a single-frame RIFF WebP buffer.
fn extract_webp_bitstream_chunks(webp: &[u8]) -> Result<(Vec<u8>, bool), MagickError> {
    if webp.len() < 12 || &webp[0..4] != b"RIFF" || &webp[8..12] != b"WEBP" {
        return Err(wm_err!("invalid single-frame WebP output from encoder"));
    }
    let mut subchunks = Vec::new();
    let mut has_alpha = false;
    let mut pos = 12usize;
    while pos + 8 <= webp.len() {
        let fourcc: [u8; 4] = webp[pos..pos + 4].try_into().unwrap();
        let len = u32::from_le_bytes(webp[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let data_start = pos + 8;
        let data_end =
            data_start.checked_add(len).ok_or_else(|| wm_err!("WebP chunk length overflow"))?;
        if data_end > webp.len() {
            return Err(wm_err!("truncated WebP chunk"));
        }
        if &fourcc == b"ALPH" {
            has_alpha = true;
            push_riff_chunk(&mut subchunks, &fourcc, &webp[data_start..data_end])?;
        } else if &fourcc == b"VP8 " || &fourcc == b"VP8L" {
            if &fourcc == b"VP8L" {
                has_alpha = true;
            }
            push_riff_chunk(&mut subchunks, &fourcc, &webp[data_start..data_end])?;
        }
        pos = data_end + (len & 1);
    }
    if subchunks.is_empty() {
        return Err(wm_err!("no VP8/VP8L bitstream found in WebP frame"));
    }
    Ok((subchunks, has_alpha))
}

fn write_u24_le(dst: &mut [u8], v: u32) {
    dst[0] = (v & 0xFF) as u8;
    dst[1] = ((v >> 8) & 0xFF) as u8;
    dst[2] = ((v >> 16) & 0xFF) as u8;
}

/// Encodes a sequence of frames into a spec-compliant animated WebP (`VP8X` + `ANIM` + `ANMF`).
pub fn encode_sequence<W: Write>(
    images: &[Image],
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    if images.is_empty() {
        return Err(wm_err!("no frames to encode as WebP"));
    }
    if images.len() == 1 {
        return encode(&images[0], writer, modifiers);
    }

    let base_cfg = build_webp_config(modifiers)?;
    let max_w = images.iter().map(|i| i.pixels.width()).max().unwrap_or(1).max(1);
    let max_h = images.iter().map(|i| i.pixels.height()).max().unwrap_or(1).max(1);
    if max_w > 0x0100_0000 || max_h > 0x0100_0000 {
        return Err(wm_err!("animated WebP dimensions exceed 24-bit maximum"));
    }

    let loop_count = modifiers
        .loop_count
        .or_else(|| images.first().and_then(|i| i.animation.loop_count))
        .unwrap_or(0);

    let mut frame_chunks: Vec<(Vec<u8>, u32)> = Vec::with_capacity(images.len());
    let mut any_alpha = false;

    for img in images {
        let rgba = img.pixels.to_rgba8();
        let canvas = if rgba.width() == max_w && rgba.height() == max_h {
            rgba
        } else {
            let mut c = image::RgbaImage::from_pixel(max_w, max_h, image::Rgba([0, 0, 0, 0]));
            image::imageops::replace(&mut c, &rgba, 0, 0);
            c
        };
        let cfg = base_cfg.clone();
        let frame_webp = cfg
            .encode_rgba(canvas.as_raw(), max_w, max_h, Unstoppable)
            .map_err(|e| wm_err!("WebP animation frame encoding failed: {e:?}"))?;
        let (subchunks, frame_alpha) = extract_webp_bitstream_chunks(&frame_webp)?;
        any_alpha |= frame_alpha;
        frame_chunks.push((subchunks, img.animation.delay_ms.max(1)));
    }

    let icc = images.first().and_then(|i| i.icc.as_deref());
    let exif = images.first().and_then(|i| i.exif.as_deref());
    let xmp = images.first().and_then(|i| i.xmp.as_deref());

    let mut body = Vec::new();

    // VP8X extended header (10 bytes)
    let mut vp8x = [0u8; 10];
    let mut flags = 0x02u8; // Animation bit
    if any_alpha {
        flags |= 0x10;
    }
    if icc.is_some() {
        flags |= 0x20;
    }
    if exif.is_some() {
        flags |= 0x08;
    }
    if xmp.is_some() {
        flags |= 0x04;
    }
    vp8x[0] = flags;
    write_u24_le(&mut vp8x[4..7], max_w - 1);
    write_u24_le(&mut vp8x[7..10], max_h - 1);
    push_riff_chunk(&mut body, b"VP8X", &vp8x)?;

    if let Some(icc_bytes) = icc {
        push_riff_chunk(&mut body, b"ICCP", icc_bytes)?;
    }

    // ANIM chunk (6 bytes): background BGRA + loop_count
    let mut anim = [0u8; 6];
    anim[4..6].copy_from_slice(&loop_count.to_le_bytes());
    push_riff_chunk(&mut body, b"ANIM", &anim)?;

    // ANMF chunk per frame
    for (subchunks, delay_ms) in frame_chunks {
        let mut anmf = Vec::with_capacity(16 + subchunks.len());
        let mut hdr = [0u8; 16];
        // Frame X/2 = 0, Frame Y/2 = 0
        write_u24_le(&mut hdr[6..9], max_w - 1);
        write_u24_le(&mut hdr[9..12], max_h - 1);
        write_u24_le(&mut hdr[12..15], delay_ms.min(0x00FF_FFFF));
        hdr[15] = 0x02; // Blending=1 (do not alpha-blend over canvas; replace), Disposal=0
        anmf.extend_from_slice(&hdr);
        anmf.extend_from_slice(&subchunks);
        push_riff_chunk(&mut body, b"ANMF", &anmf)?;
    }

    if let Some(exif_bytes) = exif {
        push_riff_chunk(&mut body, b"EXIF", exif_bytes)?;
    }
    if let Some(xmp_bytes) = xmp {
        push_riff_chunk(&mut body, b"XMP ", xmp_bytes)?;
    }

    let riff_size = u32::try_from(4 + body.len())
        .map_err(|_| wm_err!("animated WebP output exceeds 4 GiB RIFF limit"))?;
    wm_try!(writer.write_all(b"RIFF"));
    wm_try!(writer.write_all(&riff_size.to_le_bytes()));
    wm_try!(writer.write_all(b"WEBP"));
    wm_try!(writer.write_all(&body));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::image::InputProperties;
    use image::{ExtendedColorType, ImageFormat};

    fn image_with_metadata() -> Image {
        Image {
            format: Some(ImageFormat::WebP),
            exif: Some(vec![1, 2, 3]),
            xmp: Some(
                br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF></rdf:RDF></x:xmpmeta>"#.to_vec(),
            ),
            icc: Some(vec![4, 5, 6]),
            cicp: None,
            pixels: DynamicImage::new_rgba8(2, 2),
            properties: InputProperties {
                filename: "input.webp".into(),
                color_type: ExtendedColorType::Rgba8,
            },
            animation: Default::default(),
        }
    }

    #[test]
    fn embeds_metadata() {
        let image = image_with_metadata();
        let mut output = Vec::new();

        encode(&image, &mut output, &Modifiers::default()).unwrap();

        assert_eq!(webpx::get_exif(&output).unwrap(), image.exif);
        assert_eq!(webpx::get_xmp(&output).unwrap(), image.xmp);
        assert_eq!(webpx::get_icc_profile(&output).unwrap(), image.icc);
    }
}
