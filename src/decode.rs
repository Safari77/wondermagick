use std::collections::HashSet;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::time::Instant;

use image::{Delay, DynamicImage, ImageFormat, ImageReader, ImageReaderOptions};

use crate::{
    arg_parsers::{FileFormat, FrameSelection, Location, ResourceLimits},
    error::MagickError,
    image::{FrameMeta, Image, InputProperties},
    wm_err, wm_try,
};

/// Decodes a single image (the first frame if the source is animated or multi-page).
#[cfg(test)]
pub fn decode(location: &Location, format: Option<FileFormat>) -> Result<Image, MagickError> {
    let mut frames =
        decode_all(location, format, None, &ResourceLimits::default(), Instant::now())?;
    frames.drain(..1).next().ok_or_else(|| wm_err!("decoded image contained no frames"))
}

/// Decodes all frames/pages from `location`, optionally filtering by `frame_select` and enforcing
/// `limits` (file size, dimensions, area, memory, frame count, and execution deadline).
pub fn decode_all(
    location: &Location,
    format: Option<FileFormat>,
    frame_select: Option<&FrameSelection>,
    limits: &ResourceLimits,
    start: Instant,
) -> Result<Vec<Image>, MagickError> {
    limits.check_deadline(start)?;

    let explicit_format = match format {
        Some(FileFormat::IgnoreFile) => return Ok(vec![blank_image(location)]),
        Some(FileFormat::Apng) => Some(ImageFormat::Png),
        Some(FileFormat::Jpeg2000) => {
            #[cfg(feature = "jpeg2000")]
            {
                let raw_bytes = read_location_bytes(location, limits)?;
                return Ok(vec![decode_jpeg2000(&raw_bytes, location, limits)?]);
            }
            #[cfg(not(feature = "jpeg2000"))]
            return Err(wm_err!("JPEG 2000 support is disabled at compile time"));
        }
        Some(FileFormat::Pdf) => {
            return Err(wm_err!(
                "PDF input decoding is not supported (multi-page PDF export only)"
            ));
        }
        Some(FileFormat::Format(fmt)) => Some(fmt),
        None => None,
    };

    let raw_bytes = read_location_bytes(location, limits)?;
    #[cfg(feature = "jpeg2000")]
    if explicit_format.is_none() && is_jpeg2000_bytes(&raw_bytes) {
        return Ok(vec![decode_jpeg2000(&raw_bytes, location, limits)?]);
    }

    let detected_format = match explicit_format {
        Some(fmt) => Some(fmt),
        None => {
            let mut probe = ImageReaderOptions::new(Cursor::new(raw_bytes.as_slice()));
            probe = wm_try!(probe.with_guessed_format());
            probe.format()
        }
    };

    let mut frames = match detected_format {
        #[cfg(feature = "tiff")]
        Some(ImageFormat::Tiff) => decode_tiff_pages(&raw_bytes, location, limits, start)?,
        #[cfg(feature = "png")]
        Some(ImageFormat::Png) => decode_png_or_apng(&raw_bytes, location, limits, start)?,
        _ => decode_reader_sequence(&raw_bytes, location, detected_format, limits, start)?,
    };

    if frames.is_empty() {
        return Err(wm_err!(
            "no image frames decoded from '{}'",
            location.to_filename().to_string_lossy()
        ));
    }

    if let Some(sel) = frame_select {
        let indices = sel.resolve(frames.len())?;
        limits.check_frame_count(indices.len())?;
        let mut selected = Vec::with_capacity(indices.len());
        for idx in indices {
            selected.push(frames[idx].clone());
        }
        frames = selected;
    }

    limits.check_deadline(start)?;
    Ok(frames)
}

fn read_location_bytes(
    location: &Location,
    limits: &ResourceLimits,
) -> Result<Vec<u8>, MagickError> {
    match location {
        Location::Path(path) => {
            if limits.max_file_size.is_some() {
                let meta = std::fs::metadata(path).map_err(|error| {
                    wm_err!("unable to open image '{}': {error}", path.display())
                })?;
                limits.check_file_size(meta.len())?;
            }
            let bytes = std::fs::read(path)
                .map_err(|error| wm_err!("unable to open image '{}': {error}", path.display()))?;
            limits.check_file_size(bytes.len() as u64)?;
            Ok(bytes)
        }
        Location::Stdio => {
            let mut buf = Vec::new();
            let stdin = std::io::stdin();
            if let Some(max) = limits.max_file_size {
                let mut limited = stdin.take(max.saturating_add(1));
                wm_try!(limited.read_to_end(&mut buf));
                limits.check_file_size(buf.len() as u64)?;
            } else {
                let mut stdin = stdin;
                wm_try!(stdin.read_to_end(&mut buf));
            }
            Ok(buf)
        }
    }
}

fn delay_to_ms(delay: Delay) -> u32 {
    let (numer, denom) = delay.numer_denom_ms();
    if denom == 0 {
        100
    } else {
        ((u64::from(numer) + u64::from(denom) / 2) / u64::from(denom)) as u32
    }
}

fn check_reader_layout(
    reader: &mut ImageReader<'_>,
    limits: &ResourceLimits,
) -> Result<(), MagickError> {
    if limits.max_width.is_some()
        || limits.max_height.is_some()
        || limits.max_area.is_some()
        || limits.max_memory.is_some()
    {
        let prepared = wm_try!(reader.peek_layout());
        let bpp = u64::from(prepared.layout.color.bytes_per_pixel());
        limits.check_dimensions(prepared.layout.width, prepared.layout.height, bpp)?;
    }
    Ok(())
}

/// Decodes one or more frames from `ImageReader`, preserving metadata, bit depth, and frame delays.
fn decode_reader_sequence(
    bytes: &[u8],
    location: &Location,
    format: Option<ImageFormat>,
    limits: &ResourceLimits,
    start: Instant,
) -> Result<Vec<Image>, MagickError> {
    let mut options = ImageReaderOptions::new(BufReader::new(Cursor::new(bytes)));
    let resolved_format = match format {
        Some(fmt) => {
            options.set_format(fmt);
            Some(fmt)
        }
        None => {
            options = wm_try!(options.with_guessed_format());
            options.format()
        }
    };
    options.limits(limits.to_image_limits());
    let mut reader = wm_try!(options.into_reader());
    check_reader_layout(&mut reader, limits)?;
    let filename = location.to_filename();

    if reader.animation_attributes().is_some() {
        let mut decoded_frames = Vec::new();
        for frame_res in reader.into_frames() {
            limits.check_deadline(start)?;
            limits.check_frame_count(decoded_frames.len() + 1)?;
            let frame = wm_try!(frame_res);
            decoded_frames.push(frame);
        }
        if decoded_frames.len() > 1 {
            #[cfg(feature = "webp")]
            let (exif, xmp, icc) = if resolved_format == Some(ImageFormat::WebP) {
                (
                    webpx::get_exif(bytes).ok().flatten(),
                    webpx::get_xmp(bytes).ok().flatten(),
                    webpx::get_icc_profile(bytes).ok().flatten(),
                )
            } else {
                (None, None, None)
            };
            #[cfg(not(feature = "webp"))]
            let (exif, xmp, icc) = (None, None, None);

            return Ok(decoded_frames
                .into_iter()
                .map(|frame| {
                    let delay_ms = delay_to_ms(frame.delay());
                    let pixels = DynamicImage::ImageRgba8(frame.into_buffer());
                    let color_type = pixels.color().into();
                    Image {
                        format: resolved_format,
                        exif: exif.clone(),
                        xmp: xmp.clone(),
                        icc: icc.clone(),
                        pixels,
                        properties: InputProperties { filename: filename.clone(), color_type },
                        animation: FrameMeta {
                            delay_ms: if delay_ms > 0 { delay_ms } else { 100 },
                            loop_count: Some(0),
                        },
                    }
                })
                .collect());
        }
        // Single-frame image inside an animated container: re-open cleanly to preserve native
        // bit depth, EXIF/XMP/ICC, and original_color_type.
        let mut opts = ImageReaderOptions::new(BufReader::new(Cursor::new(bytes)));
        if let Some(fmt) = resolved_format {
            opts.set_format(fmt);
        }
        opts.limits(limits.to_image_limits());
        reader = wm_try!(opts.into_reader());
        check_reader_layout(&mut reader, limits)?;
    }

    limits.check_frame_count(1)?;
    let (pixels, mut metadata) = wm_try!(reader.decode());
    let exif = metadata.exif_metadata().unwrap_or(None);
    let xmp = metadata.xmp_metadata().unwrap_or(None);
    let icc = metadata.icc_profile().unwrap_or(None);
    let color_type =
        metadata.attributes().original_color_type.unwrap_or_else(|| pixels.color().into());
    let delay_ms = metadata.attributes().delay.map(delay_to_ms).filter(|&ms| ms > 0).unwrap_or(100);
    Ok(vec![Image {
        format: resolved_format,
        exif,
        xmp,
        icc,
        pixels,
        properties: InputProperties { filename, color_type },
        animation: FrameMeta { delay_ms, loop_count: None },
    }])
}

/// Decodes all frames of an APNG if the PNG has an `acTL` chunk; otherwise falls back to
/// single-frame PNG decoding preserving native bit depth and metadata.
#[cfg(feature = "png")]
fn decode_png_or_apng(
    bytes: &[u8],
    location: &Location,
    limits: &ResourceLimits,
    start: Instant,
) -> Result<Vec<Image>, MagickError> {
    let mut decoder = image::codecs::png::PngDecoder::with_limits(
        BufReader::new(Cursor::new(bytes)),
        limits.to_image_limits(),
    );
    if !decoder.is_apng().unwrap_or(false) {
        return decode_reader_sequence(bytes, location, Some(ImageFormat::Png), limits, start);
    }
    let apng = wm_try!(decoder.apng());
    let mut apng_reader = ImageReader::from_decoder(Box::new(apng));
    let _ = apng_reader.set_limits(limits.to_image_limits());
    check_reader_layout(&mut apng_reader, limits)?;

    let mut decoded_frames = Vec::new();
    for frame_res in apng_reader.into_frames() {
        limits.check_deadline(start)?;
        limits.check_frame_count(decoded_frames.len() + 1)?;
        decoded_frames.push(wm_try!(frame_res));
    }
    if decoded_frames.len() <= 1 {
        return decode_reader_sequence(bytes, location, Some(ImageFormat::Png), limits, start);
    }
    // Extract container metadata (EXIF/XMP/ICC) from the still decoder pass.
    let base = decode_reader_sequence(bytes, location, Some(ImageFormat::Png), limits, start).ok();
    let exif = base.as_ref().and_then(|v| v.first()).and_then(|m| m.exif.clone());
    let xmp = base.as_ref().and_then(|v| v.first()).and_then(|m| m.xmp.clone());
    let icc = base.as_ref().and_then(|v| v.first()).and_then(|m| m.icc.clone());
    let filename = location.to_filename();

    Ok(decoded_frames
        .into_iter()
        .map(|frame| {
            let delay_ms = delay_to_ms(frame.delay());
            let pixels = DynamicImage::ImageRgba8(frame.into_buffer());
            let color_type = pixels.color().into();
            Image {
                format: Some(ImageFormat::Png),
                exif: exif.clone(),
                xmp: xmp.clone(),
                icc: icc.clone(),
                pixels,
                properties: InputProperties { filename: filename.clone(), color_type },
                animation: FrameMeta {
                    delay_ms: if delay_ms > 0 { delay_ms } else { 100 },
                    loop_count: Some(0),
                },
            }
        })
        .collect())
}

/// Walks the classic TIFF (version 42) IFD chain and returns the byte offset of each page's IFD.
#[cfg(feature = "tiff")]
fn collect_tiff_ifd_offsets(bytes: &[u8]) -> Option<(bool, Vec<u32>)> {
    if bytes.len() < 8 {
        return None;
    }
    let little_endian = match &bytes[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let slice: [u8; 2] = bytes.get(off..off + 2)?.try_into().ok()?;
        Some(if little_endian { u16::from_le_bytes(slice) } else { u16::from_be_bytes(slice) })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let slice: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
        Some(if little_endian { u32::from_le_bytes(slice) } else { u32::from_be_bytes(slice) })
    };

    // Classic TIFF magic = 42. Let BigTIFF (43) fall back to standard single-frame decode.
    if read_u16(2)? != 42 {
        return None;
    }

    let mut offsets = Vec::new();
    let mut visited = HashSet::new();
    let mut cur = read_u32(4)?;

    while cur != 0 && visited.insert(cur) && offsets.len() < 10_000 {
        let off = cur as usize;
        let num_entries = usize::from(read_u16(off)?);
        let next_ptr_off = off.checked_add(2)?.checked_add(num_entries.checked_mul(12)?)?;
        let next = read_u32(next_ptr_off)?;
        offsets.push(cur);
        cur = next;
    }

    Some((little_endian, offsets))
}

#[cfg(feature = "tiff")]
fn decode_tiff_pages(
    bytes: &[u8],
    location: &Location,
    limits: &ResourceLimits,
    start: Instant,
) -> Result<Vec<Image>, MagickError> {
    let Some((little_endian, offsets)) = collect_tiff_ifd_offsets(bytes) else {
        return decode_reader_sequence(bytes, location, Some(ImageFormat::Tiff), limits, start);
    };
    if offsets.len() <= 1 {
        return decode_reader_sequence(bytes, location, Some(ImageFormat::Tiff), limits, start);
    }

    limits.check_frame_count(offsets.len())?;

    // Decode each page by pointing the 8-byte TIFF header's first_ifd_offset to that page's IFD.
    let mut pages = Vec::with_capacity(offsets.len());
    for ifd_offset in offsets {
        limits.check_deadline(start)?;
        let off_bytes =
            if little_endian { ifd_offset.to_le_bytes() } else { ifd_offset.to_be_bytes() };
        let patched = PatchedTiffReader { data: bytes, header_patch: off_bytes, pos: 0 };
        let mut reader = ImageReaderOptions::new(BufReader::new(patched));
        reader.set_format(ImageFormat::Tiff);
        reader.limits(limits.to_image_limits());
        let mut reader = wm_try!(reader.into_reader());
        check_reader_layout(&mut reader, limits)?;
        let (pixels, mut metadata) = wm_try!(reader.decode());
        let exif = metadata.exif_metadata().unwrap_or(None);
        let xmp = metadata.xmp_metadata().unwrap_or(None);
        let icc = metadata.icc_profile().unwrap_or(None);
        let color_type =
            metadata.attributes().original_color_type.unwrap_or_else(|| pixels.color().into());
        pages.push(Image {
            format: Some(ImageFormat::Tiff),
            exif,
            xmp,
            icc,
            pixels,
            properties: InputProperties { filename: location.to_filename(), color_type },
            animation: FrameMeta::default(),
        });
    }
    Ok(pages)
}

/// Zero-copy `Read + Seek` view over a TIFF byte slice that overrides bytes `[4..8]`
/// (the first IFD offset) so `image`'s TIFF decoder decodes any chosen page directly.
#[cfg(feature = "tiff")]
struct PatchedTiffReader<'a> {
    data: &'a [u8],
    header_patch: [u8; 4],
    pos: usize,
}

#[cfg(feature = "tiff")]
impl Read for PatchedTiffReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.pos >= self.data.len() || buf.is_empty() {
            return Ok(0);
        }
        let avail = self.data.len() - self.pos;
        let n = buf.len().min(avail);
        buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
        for (i, dst) in buf[..n].iter_mut().enumerate() {
            let abs = self.pos + i;
            if (4..8).contains(&abs) {
                *dst = self.header_patch[abs - 4];
            }
        }
        self.pos += n;
        Ok(n)
    }
}

#[cfg(feature = "tiff")]
impl Seek for PatchedTiffReader<'_> {
    fn seek(&mut self, style: SeekFrom) -> std::io::Result<u64> {
        let new_pos: i64 = match style {
            SeekFrom::Start(n) => n as i64,
            SeekFrom::End(off) => (self.data.len() as i64).saturating_add(off),
            SeekFrom::Current(off) => (self.pos as i64).saturating_add(off),
        };
        if new_pos < 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid seek to negative position",
            ));
        }
        self.pos = new_pos as usize;
        Ok(self.pos as u64)
    }
}

#[cfg(feature = "jpeg2000")]
fn is_jpeg2000_bytes(bytes: &[u8]) -> bool {
    const JP2_MAGIC: &[u8] =
        &[0x00, 0x00, 0x00, 0x0C, 0x6A, 0x50, 0x20, 0x20, 0x0D, 0x0A, 0x87, 0x0A];
    const J2K_MAGIC: &[u8] = &[0xFF, 0x4F, 0xFF, 0x51];
    bytes.starts_with(JP2_MAGIC) || bytes.starts_with(J2K_MAGIC)
}

#[cfg(feature = "jpeg2000")]
fn decode_jpeg2000(
    bytes: &[u8],
    location: &Location,
    limits: &ResourceLimits,
) -> Result<Image, MagickError> {
    use hayro_jpeg2000::{ColorSpace, DecodeSettings, DecoderContext};

    let jp2 = hayro_jpeg2000::Image::new(bytes, &DecodeSettings::default())
        .map_err(|e| wm_err!("failed to parse JPEG 2000 image: {e:?}"))?;
    let w = jp2.width();
    let h = jp2.height();
    let has_alpha = jp2.has_alpha();
    let (icc, num_color) = match jp2.color_space() {
        ColorSpace::Gray => (None, 1u8),
        ColorSpace::RGB => (None, 3u8),
        ColorSpace::CMYK => (None, 4u8),
        ColorSpace::Unknown { num_channels } => (None, *num_channels),
        ColorSpace::Icc { profile, num_channels } => (Some(profile.clone()), *num_channels),
    };

    // Validate dimensions, pixel area, and estimated decoded footprint BEFORE decoding.
    let bpp = u64::from(num_color) + u64::from(has_alpha);
    limits.check_dimensions(w, h, bpp.max(1))?;
    limits.check_frame_count(1)?;

    let mut ctx = DecoderContext::default();
    let decoded =
        jp2.decode(&mut ctx).map_err(|e| wm_err!("failed to decode JPEG 2000 image: {e:?}"))?;
    let data = decoded.data_u8();

    let alloc_err = || wm_err!("failed to build image buffer from decoded JPEG 2000 bitmap");
    let pixels = match (num_color, has_alpha) {
        (1, false) => {
            DynamicImage::ImageLuma8(image::GrayImage::from_raw(w, h, data).ok_or_else(alloc_err)?)
        }
        (1, true) => DynamicImage::ImageLumaA8(
            image::GrayAlphaImage::from_raw(w, h, data).ok_or_else(alloc_err)?,
        ),
        (3, false) => {
            DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, data).ok_or_else(alloc_err)?)
        }
        (3, true) => {
            DynamicImage::ImageRgba8(image::RgbaImage::from_raw(w, h, data).ok_or_else(alloc_err)?)
        }
        (4, false) => {
            // Convert CMYK8 -> RGB8 cleanly.
            let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
            for px in data.as_chunks::<4>().0 {
                let c = f32::from(px[0]) / 255.0;
                let m = f32::from(px[1]) / 255.0;
                let y = f32::from(px[2]) / 255.0;
                let k = f32::from(px[3]) / 255.0;
                rgb.push((((1.0 - c) * (1.0 - k)) * 255.0).round().clamp(0.0, 255.0) as u8);
                rgb.push((((1.0 - m) * (1.0 - k)) * 255.0).round().clamp(0.0, 255.0) as u8);
                rgb.push((((1.0 - y) * (1.0 - k)) * 255.0).round().clamp(0.0, 255.0) as u8);
            }
            DynamicImage::ImageRgb8(image::RgbImage::from_raw(w, h, rgb).ok_or_else(alloc_err)?)
        }
        (4, true) => {
            // Convert CMYKA8 -> RGBA8 cleanly.
            let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for px in data.as_chunks::<5>().0 {
                let c = f32::from(px[0]) / 255.0;
                let m = f32::from(px[1]) / 255.0;
                let y = f32::from(px[2]) / 255.0;
                let k = f32::from(px[3]) / 255.0;
                rgba.push((((1.0 - c) * (1.0 - k)) * 255.0).round().clamp(0.0, 255.0) as u8);
                rgba.push((((1.0 - m) * (1.0 - k)) * 255.0).round().clamp(0.0, 255.0) as u8);
                rgba.push((((1.0 - y) * (1.0 - k)) * 255.0).round().clamp(0.0, 255.0) as u8);
                rgba.push(px[4]);
            }
            DynamicImage::ImageRgba8(image::RgbaImage::from_raw(w, h, rgba).ok_or_else(alloc_err)?)
        }
        (c, a) => {
            return Err(wm_err!(
                "unsupported JPEG 2000 channel layout (color_channels={c}, alpha={a})"
            ));
        }
    };

    let color_type = pixels.color().into();
    Ok(Image {
        format: None,
        exif: None,
        xmp: None,
        icc,
        pixels,
        properties: InputProperties { filename: location.to_filename(), color_type },
        animation: FrameMeta::default(),
    })
}

pub fn blank_image(location: &Location) -> Image {
    Image {
        format: None,
        exif: None,
        icc: None,
        xmp: None,
        pixels: DynamicImage::new_rgb8(1, 1),
        properties: InputProperties {
            filename: location.to_filename(),
            color_type: image::ExtendedColorType::Rgb8,
        },
        animation: FrameMeta::default(),
    }
}
