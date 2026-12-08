use std::borrow::Cow;
use std::io::Write;

use image::DynamicImage;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};

use crate::arg_parsers::{BitDepth, Density, DensityUnits};
use crate::cicp::Cicp;
use crate::encoders::common::{
    apply_bit_depth, optimize_pixel_format, optimize_pixel_format_and_precision, write_metadata,
};
use crate::plan::Modifiers;
use crate::wm_err;
use crate::{error::MagickError, image::Image, wm_try};

fn resolve_png_compression(
    modifiers: &Modifiers,
) -> Result<(CompressionType, FilterType), MagickError> {
    let (mut compression, mut filter) = quality_to_compression_parameters(modifiers.quality)?;

    if let Some(level) = modifiers.define_u8("png:compression-level")? {
        if level > 9 {
            return Err(wm_err!("png:compression-level must be in 0..=9, got {level}"));
        }
        compression = CompressionType::Level(level);
    }

    if let Some(filter_str) = modifiers.define_str("png:compression-filter") {
        filter = match filter_str.to_ascii_lowercase().as_str() {
            "0" | "none" | "nofilter" => FilterType::NoFilter,
            "1" | "sub" => FilterType::Sub,
            "2" | "up" => FilterType::Up,
            "3" | "avg" | "average" => FilterType::Avg,
            "4" | "paeth" => FilterType::Paeth,
            "5" | "adaptive" => FilterType::Adaptive,
            other => {
                return Err(wm_err!(
                    "unsupported png:compression-filter `{other}` (expected: none, sub, up, avg, paeth, adaptive)"
                ));
            }
        };
    }

    Ok((compression, filter))
}

fn build_phys_payload(density: Density, units: DensityUnits) -> [u8; 9] {
    let (px_x, px_y, unit_spec) = match units {
        DensityUnits::PixelsPerInch => (
            (f64::from(density.x) / 0.0254).round() as u32,
            (f64::from(density.y) / 0.0254).round() as u32,
            1u8,
        ),
        DensityUnits::PixelsPerCentimeter => {
            (u32::from(density.x) * 100, u32::from(density.y) * 100, 1u8)
        }
        DensityUnits::Undefined => (u32::from(density.x), u32::from(density.y), 0u8),
    };
    let mut payload = [0u8; 9];
    payload[0..4].copy_from_slice(&px_x.to_be_bytes());
    payload[4..8].copy_from_slice(&px_y.to_be_bytes());
    payload[8] = unit_spec;
    payload
}

/// Inserts `cICP` (when RGB cICP metadata is present) and/or `pHYs` (when `-density` is
/// requested) immediately after `IHDR`, before `PLTE`/`iCCP`/`IDAT` per PNG 3rd Edition.
fn write_png_with_ancillary<W: Write>(
    png_bytes: &[u8],
    cicp: Option<Cicp>,
    density: Option<(Density, DensityUnits)>,
    writer: &mut W,
) -> Result<(), MagickError> {
    let chunks = parse_png_chunks(png_bytes)?;
    wm_try!(writer.write_all(&PNG_SIGNATURE));
    let phys = density.map(|(d, u)| build_phys_payload(d, u));
    let mut wrote_after_ihdr = false;
    for (ctype, data) in chunks {
        if (&ctype == b"pHYs" && phys.is_some()) || (&ctype == b"cICP" && cicp.is_some()) {
            continue;
        }
        write_png_chunk(writer, &ctype, &data)?;
        if &ctype == b"IHDR" && !wrote_after_ihdr {
            if let Some(c) = cicp {
                write_png_chunk(writer, b"cICP", &c.to_bytes())?;
            }
            if let Some(ref phys_payload) = phys {
                write_png_chunk(writer, b"pHYs", phys_payload)?;
            }
            wrote_after_ihdr = true;
        }
    }
    Ok(())
}

pub fn encode<W: Write>(
    image: &Image,
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    let (compression, filter) = resolve_png_compression(modifiers)?;
    let requested_depth = match modifiers.define_u8("png:bit-depth")? {
        Some(8) => Some(BitDepth::U8),
        Some(16) => Some(BitDepth::U16),
        Some(other) => return Err(wm_err!("png:bit-depth must be 8 or 16, got {other}")),
        None => modifiers.depth,
    };

    // Apply explicit -depth first, then coerce f32 -> u16 (PNG doesn't store f32).
    let depth_adjusted = apply_bit_depth(&image.pixels, requested_depth);
    let pixels = coerce_pixel_format(&depth_adjusted);
    // Keep explicit 16-bit output intact instead of narrowing back to 8-bit.
    let pixels_to_write = if requested_depth == Some(BitDepth::U16) {
        optimize_pixel_format(&pixels)
    } else {
        optimize_pixel_format_and_precision(&pixels)
    };

    // PNG Third Edition requires cICP matrix coefficients == 0 (RGB).
    let png_cicp = image.cicp.filter(|c| c.matrix == 0);
    let density = modifiers.density.map(|d| (d, modifiers.units));

    if png_cicp.is_some() || density.is_some() {
        let mut buf = Vec::new();
        let mut encoder = PngEncoder::new_with_quality(&mut buf, compression, filter);
        write_metadata(&mut encoder, image);
        wm_try!(pixels_to_write.write_with_encoder(encoder));
        write_png_with_ancillary(&buf, png_cicp, density, writer)?;
    } else {
        let mut encoder = PngEncoder::new_with_quality(writer, compression, filter);
        write_metadata(&mut encoder, image);
        wm_try!(pixels_to_write.write_with_encoder(encoder));
    }
    Ok(())
}

// for documentation on conversion of quality to encoding parameters see
// https://www.imagemagick.org/script/command-line-options.php#quality
fn quality_to_compression_parameters(
    quality: Option<f64>,
) -> Result<(CompressionType, FilterType), MagickError> {
    if let Some(quality) = quality {
        if quality.is_sign_negative() {
            return Err(wm_err!("PNG quality cannot be negative"));
        }
        let quality = quality as u64;

        let compression = match quality / 10 {
            n @ 0..=9 => CompressionType::Level(n as u8),
            10.. => CompressionType::Level(9), // in imagemagick large values are treated as 9
        };
        let filter = match quality % 10 {
            0 => FilterType::NoFilter,
            1 => FilterType::Sub,
            2 => FilterType::Up,
            3 => FilterType::Avg,
            4 => FilterType::Paeth,
            // 7 is documented as MNG-only, in practice maps to 5 or 6?
            5..=7 => FilterType::Adaptive,
            // filters 8 and 9 override compression level selection
            8 => return Ok((CompressionType::Fast, FilterType::Adaptive)),
            // imagemagick uses filter=None here, but our Fast mode needs filtering
            // to deliver reasonable compression, so use the fastest filter instead
            9 => return Ok((CompressionType::Fast, FilterType::Up)),
            10.. => unreachable!(),
        };

        if filter == FilterType::NoFilter && compression == CompressionType::Fast {
            // CompressionType::Fast needs filtering for a reasonable compression ratio.
            // When using it, use the fastest filter instead of no filter at all.
            Ok((CompressionType::Fast, FilterType::Up))
        } else {
            Ok((compression, filter))
        }
    } else {
        // default is 75 as per https://legacy.imagemagick.org/script/command-line-options.php#quality
        Ok((CompressionType::Level(7), FilterType::Adaptive))
    }
}

/// Coerces f32 pixel data to u16, returns an unchanged DynamicImage otherwise
fn coerce_pixel_format(image: &DynamicImage) -> Cow<'_, DynamicImage> {
    use DynamicImage::*;
    match image {
        ImageRgb32F(_) => Cow::Owned(ImageRgb16(image.to_rgb16())),
        ImageRgba32F(_) => Cow::Owned(ImageRgba16(image.to_rgba16())),
        _ => Cow::Borrowed(image), // no-op
    }
}

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn write_png_chunk<W: Write>(
    writer: &mut W,
    chunk_type: &[u8; 4],
    data: &[u8],
) -> Result<(), MagickError> {
    let len = u32::try_from(data.len()).map_err(|_| wm_err!("PNG chunk exceeds u32 length"))?;
    wm_try!(writer.write_all(&len.to_be_bytes()));
    wm_try!(writer.write_all(chunk_type));
    wm_try!(writer.write_all(data));
    let crc = png_crc32(chunk_type, data);
    wm_try!(writer.write_all(&crc.to_be_bytes()));
    Ok(())
}

type PngChunk = ([u8; 4], Vec<u8>);

fn parse_png_chunks(png_bytes: &[u8]) -> Result<Vec<PngChunk>, MagickError> {
    if png_bytes.len() < 8 || png_bytes[..8] != PNG_SIGNATURE {
        return Err(wm_err!("invalid PNG header while building APNG"));
    }
    let mut chunks = Vec::new();
    let mut pos = 8usize;
    while pos + 12 <= png_bytes.len() {
        let len = u32::from_be_bytes(png_bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let ctype: [u8; 4] = png_bytes[pos + 4..pos + 8].try_into().unwrap();
        let data_start = pos + 8;
        let data_end =
            data_start.checked_add(len).ok_or_else(|| wm_err!("PNG chunk length overflow"))?;
        if data_end + 4 > png_bytes.len() {
            return Err(wm_err!("truncated PNG chunk while building APNG"));
        }
        chunks.push((ctype, png_bytes[data_start..data_end].to_vec()));
        pos = data_end + 4;
        if &ctype == b"IEND" {
            break;
        }
    }
    Ok(chunks)
}

fn make_fctl_payload(seq: u32, width: u32, height: u32, delay_ms: u32) -> [u8; 26] {
    let delay_num = delay_ms.min(u32::from(u16::MAX)) as u16;
    let delay_den = 1000u16;
    let mut buf = [0u8; 26];
    buf[0..4].copy_from_slice(&seq.to_be_bytes());
    buf[4..8].copy_from_slice(&width.to_be_bytes());
    buf[8..12].copy_from_slice(&height.to_be_bytes());
    // x_offset = 0, y_offset = 0
    buf[20..22].copy_from_slice(&delay_num.to_be_bytes());
    buf[22..24].copy_from_slice(&delay_den.to_be_bytes());
    buf[24] = 0; // APNG_DISPOSE_OP_NONE
    buf[25] = 0; // APNG_BLEND_OP_SOURCE (replace full canvas)
    buf
}

/// Encodes a sequence of frames as an Animated PNG (APNG).
pub fn encode_apng<W: Write>(
    images: &[Image],
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    if images.is_empty() {
        return Err(wm_err!("no frames to encode as APNG"));
    }
    if images.len() == 1 {
        return encode(&images[0], writer, modifiers);
    }

    let (compression, filter) = quality_to_compression_parameters(modifiers.quality)?;
    let max_w = images.iter().map(|i| i.pixels.width()).max().unwrap_or(1).max(1);
    let max_h = images.iter().map(|i| i.pixels.height()).max().unwrap_or(1).max(1);
    let num_plays = u32::from(
        modifiers
            .loop_count
            .or_else(|| images.first().and_then(|i| i.animation.loop_count))
            .unwrap_or(0),
    );

    let use_16bit = modifiers.depth == Some(BitDepth::U16)
        || (modifiers.depth != Some(BitDepth::U8)
            && crate::operations::pixel_format::BitPrecision::max_of(images.iter())
                != crate::operations::pixel_format::BitPrecision::U8);

    // Encode every frame uniformly as RGBA8 or RGBA16 at canvas dimensions so all frames share
    // the IHDR pixel format.
    let mut encoded_frames: Vec<(Vec<PngChunk>, u32)> = Vec::with_capacity(images.len());
    for (idx, img) in images.iter().enumerate() {
        let frame_img = if use_16bit {
            let rgba16 = img.pixels.to_rgba16();
            let canvas = if rgba16.width() == max_w && rgba16.height() == max_h {
                rgba16
            } else {
                let mut c = image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::from_pixel(
                    max_w,
                    max_h,
                    image::Rgba([0, 0, 0, 0]),
                );
                image::imageops::replace(&mut c, &rgba16, 0, 0);
                c
            };
            DynamicImage::ImageRgba16(canvas)
        } else {
            let rgba = img.pixels.to_rgba8();
            let canvas = if rgba.width() == max_w && rgba.height() == max_h {
                rgba
            } else {
                let mut c = image::RgbaImage::from_pixel(max_w, max_h, image::Rgba([0, 0, 0, 0]));
                image::imageops::replace(&mut c, &rgba, 0, 0);
                c
            };
            DynamicImage::ImageRgba8(canvas)
        };
        let mut frame_buf = Vec::new();
        let mut enc = PngEncoder::new_with_quality(&mut frame_buf, compression, filter);
        if idx == 0 {
            write_metadata(&mut enc, img);
        }
        wm_try!(frame_img.write_with_encoder(enc));
        let chunks = parse_png_chunks(&frame_buf)?;
        encoded_frames.push((chunks, img.animation.delay_ms.max(1)));
    }

    wm_try!(writer.write_all(&PNG_SIGNATURE));

    let (first_chunks, first_delay) = &encoded_frames[0];
    let ihdr = first_chunks
        .iter()
        .find(|(t, _)| t == b"IHDR")
        .ok_or_else(|| wm_err!("missing IHDR chunk in APNG frame 0"))?;
    write_png_chunk(writer, b"IHDR", &ihdr.1)?;

    // Preserve cICP chunk right after IHDR when frame 0 carries RGB cICP metadata.
    if let Some(c) = images.first().and_then(|i| i.cicp).filter(|c| c.matrix == 0) {
        write_png_chunk(writer, b"cICP", &c.to_bytes())?;
    }

    // Preserve ancillary metadata chunks from frame 0 (ICC, EXIF, XMP, etc.).
    for (ctype, data) in first_chunks {
        if ctype != b"IHDR" && ctype != b"cICP" && ctype != b"IDAT" && ctype != b"IEND" {
            write_png_chunk(writer, ctype, data)?;
        }
    }

    // Write acTL (animation control).
    let mut actl = [0u8; 8];
    let num_frames =
        u32::try_from(encoded_frames.len()).map_err(|_| wm_err!("too many frames for APNG"))?;
    actl[0..4].copy_from_slice(&num_frames.to_be_bytes());
    actl[4..8].copy_from_slice(&num_plays.to_be_bytes());
    write_png_chunk(writer, b"acTL", &actl)?;

    // Frame 0: fcTL(seq=0) + IDAT(s)
    let mut seq = 0u32;
    let fctl0 = make_fctl_payload(seq, max_w, max_h, *first_delay);
    seq += 1;
    write_png_chunk(writer, b"fcTL", &fctl0)?;
    for (ctype, data) in first_chunks {
        if ctype == b"IDAT" {
            write_png_chunk(writer, b"IDAT", data)?;
        }
    }

    // Subsequent frames: fcTL + fdAT(s)
    for (chunks, delay_ms) in &encoded_frames[1..] {
        let fctl = make_fctl_payload(seq, max_w, max_h, *delay_ms);
        seq += 1;
        write_png_chunk(writer, b"fcTL", &fctl)?;
        for (ctype, data) in chunks {
            if ctype == b"IDAT" {
                let mut fdat = Vec::with_capacity(4 + data.len());
                fdat.extend_from_slice(&seq.to_be_bytes());
                fdat.extend_from_slice(data);
                seq += 1;
                write_png_chunk(writer, b"fdAT", &fdat)?;
            }
        }
    }

    write_png_chunk(writer, b"IEND", &[])?;
    Ok(())
}
