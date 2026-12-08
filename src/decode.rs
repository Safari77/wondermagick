use std::collections::HashSet;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::time::Instant;

use image::{Delay, DynamicImage, ImageFormat, ImageReader, ImageReaderOptions};

use crate::{
    arg_parsers::{
        Color, Density, DensityUnits, FileFormat, FrameSelection, Location, RawDecodeConfig,
        ResizeGeometry, ResourceLimits,
    },
    error::MagickError,
    image::{FrameMeta, Image, InputProperties},
    operations::ProfileIntent,
    wm_err, wm_try,
};

/// Input-time decode modifiers captured from CLI options preceding an input file.
#[derive(Debug, Default, Clone)]
pub struct DecodeOptions {
    #[cfg_attr(
        not(feature = "svg"),
        expect(dead_code, reason = "density is consumed by the SVG decoder")
    )]
    pub density: Option<Density>,
    #[cfg_attr(
        not(feature = "svg"),
        expect(dead_code, reason = "units is consumed by the SVG decoder")
    )]
    pub units: DensityUnits,
    #[cfg_attr(
        not(feature = "svg"),
        expect(dead_code, reason = "background is consumed by the SVG decoder")
    )]
    pub background: Option<Color>,
    /// Optional target resize geometry fused directly into vector rasterization (e.g. SVG).
    pub resize: Option<ResizeGeometry>,
    /// Rendering intent modifier (`-intent`), used as fallback for RAW ICC output profiles.
    #[cfg_attr(
        not(feature = "raw"),
        expect(dead_code, reason = "intent is consumed by the RAW decoder")
    )]
    pub intent: ProfileIntent,
    /// Camera RAW decode options (`-raw`, `-raw-preview`, `-define raw:...`).
    #[cfg_attr(
        not(feature = "raw"),
        expect(dead_code, reason = "raw options are consumed by the RAW decoder")
    )]
    pub raw: RawDecodeConfig,
}

/// Decoded image frames along with whether `DecodeOptions::resize` was already applied during decode.
#[derive(Debug)]
pub struct DecodedFrames {
    pub frames: Vec<Image>,
    pub resize_applied: bool,
}

/// Decodes a single image (the first frame if the source is animated or multi-page).
#[cfg(test)]
pub fn decode(location: &Location, format: Option<FileFormat>) -> Result<Image, MagickError> {
    let mut frames = decode_all(
        location,
        format,
        None,
        DecodeOptions::default(),
        &ResourceLimits::default(),
        Instant::now(),
    )?
    .frames;
    frames.drain(..1).next().ok_or_else(|| wm_err!("decoded image contained no frames"))
}

/// Decodes all frames/pages from `location`, optionally filtering by `frame_select` and enforcing
/// `limits` (file size, dimensions, area, memory, frame count, and execution deadline).
pub fn decode_all(
    location: &Location,
    format: Option<FileFormat>,
    frame_select: Option<&FrameSelection>,
    options: DecodeOptions,
    limits: &ResourceLimits,
    start: Instant,
) -> Result<DecodedFrames, MagickError> {
    limits.check_deadline(start)?;

    let raw_bytes = match format {
        Some(FileFormat::IgnoreFile) => {
            return Ok(DecodedFrames {
                frames: vec![blank_image(location)],
                resize_applied: false,
            });
        }
        Some(FileFormat::Pdf) => {
            return Err(wm_err!(
                "PDF input decoding is not supported (multi-page PDF export only)"
            ));
        }
        #[cfg(not(feature = "jpeg2000"))]
        Some(FileFormat::Jpeg2000) => {
            return Err(wm_err!("JPEG 2000 support is disabled at compile time"));
        }
        #[cfg(not(feature = "svg"))]
        Some(FileFormat::Svg) => {
            let _ = options;
            return Err(wm_err!("SVG support is disabled at compile time"));
        }
        #[cfg(not(feature = "raw"))]
        Some(FileFormat::Raw) => {
            let _ = options;
            return Err(wm_err!("RAW support is disabled at compile time"));
        }
        _ => read_location_bytes(location, limits)?,
    };

    let mut decoded = match format {
        #[cfg(feature = "jpeg2000")]
        Some(FileFormat::Jpeg2000) => DecodedFrames {
            frames: vec![decode_jpeg2000(&raw_bytes, location, limits)?],
            resize_applied: false,
        },
        #[cfg(feature = "svg")]
        Some(FileFormat::Svg) => DecodedFrames {
            frames: vec![decode_svg(&raw_bytes, location, &options, limits)?],
            resize_applied: options.resize.is_some(),
        },
        #[cfg(feature = "raw")]
        Some(FileFormat::Raw) => DecodedFrames {
            frames: vec![crate::raw_decode::decode_raw(
                &raw_bytes, location, &options, limits, start,
            )?],
            resize_applied: false,
        },
        _ => decode_auto(&raw_bytes, location, format, &options, limits, start)?,
    };

    if decoded.frames.is_empty() {
        return Err(wm_err!(
            "no image frames decoded from '{}'",
            location.to_filename().to_string_lossy()
        ));
    }

    if let Some(sel) = frame_select {
        let indices = sel.resolve(decoded.frames.len())?;
        limits.check_frame_count(indices.len())?;
        let mut selected = Vec::with_capacity(indices.len());
        for idx in indices {
            selected.push(decoded.frames[idx].clone());
        }
        decoded.frames = selected;
    }

    limits.check_deadline(start)?;
    Ok(decoded)
}

fn decode_auto(
    raw_bytes: &[u8],
    location: &Location,
    format: Option<FileFormat>,
    options: &DecodeOptions,
    limits: &ResourceLimits,
    start: Instant,
) -> Result<DecodedFrames, MagickError> {
    let explicit_format = match format {
        Some(FileFormat::Apng) => Some(ImageFormat::Png),
        Some(FileFormat::Format(fmt)) => Some(fmt),
        _ => None,
    };

    #[cfg(feature = "jpeg2000")]
    if explicit_format.is_none() && is_jpeg2000_bytes(raw_bytes) {
        return Ok(DecodedFrames {
            frames: vec![decode_jpeg2000(raw_bytes, location, limits)?],
            resize_applied: false,
        });
    }
    #[cfg(feature = "svg")]
    if explicit_format.is_none() && is_svg_input(location, raw_bytes) {
        return Ok(DecodedFrames {
            frames: vec![decode_svg(raw_bytes, location, options, limits)?],
            resize_applied: options.resize.is_some(),
        });
    }
    #[cfg(feature = "raw")]
    if explicit_format.is_none()
        && let Some(img) =
            crate::raw_decode::try_decode_raw_auto(raw_bytes, location, options, limits, start)?
    {
        return Ok(DecodedFrames { frames: vec![img], resize_applied: false });
    }
    #[cfg(not(any(feature = "svg", feature = "raw")))]
    let _ = options;

    let detected_format = match explicit_format {
        Some(fmt) => Some(fmt),
        None => {
            let mut probe = ImageReaderOptions::new(Cursor::new(raw_bytes));
            probe = wm_try!(probe.with_guessed_format());
            probe.format()
        }
    };

    let frames = match detected_format {
        #[cfg(feature = "tiff")]
        Some(ImageFormat::Tiff) => decode_tiff_pages(raw_bytes, location, limits, start)?,
        #[cfg(feature = "png")]
        Some(ImageFormat::Png) => decode_png_or_apng(raw_bytes, location, limits, start)?,
        _ => decode_reader_sequence(raw_bytes, location, detected_format, limits, start)?,
    };
    Ok(DecodedFrames { frames, resize_applied: false })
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

            let cicp = crate::cicp::detect_cicp(bytes, resolved_format, icc.as_deref());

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
                        cicp,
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
    let cicp = crate::cicp::detect_cicp(bytes, resolved_format, icc.as_deref());
    let color_type =
        metadata.attributes().original_color_type.unwrap_or_else(|| pixels.color().into());
    let delay_ms = metadata.attributes().delay.map(delay_to_ms).filter(|&ms| ms > 0).unwrap_or(100);
    Ok(vec![Image {
        format: resolved_format,
        exif,
        xmp,
        icc,
        cicp,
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
    let cicp = base
        .as_ref()
        .and_then(|v| v.first())
        .and_then(|m| m.cicp)
        .or_else(|| crate::cicp::detect_png_cicp(bytes, icc.as_deref()));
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
                cicp,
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
        let cicp = icc.as_deref().and_then(|p| crate::cicp::detect_cicp_from_icc(p, false));
        let color_type =
            metadata.attributes().original_color_type.unwrap_or_else(|| pixels.color().into());
        pages.push(Image {
            format: Some(ImageFormat::Tiff),
            exif,
            xmp,
            icc,
            cicp,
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
    let cicp = icc.as_deref().and_then(|p| crate::cicp::detect_cicp_from_icc(p, false));
    Ok(Image {
        format: None,
        exif: None,
        xmp: None,
        icc,
        cicp,
        pixels,
        properties: InputProperties { filename: location.to_filename(), color_type },
        animation: FrameMeta::default(),
    })
}

#[cfg(feature = "svg")]
fn shared_svg_fontdb() -> &'static std::sync::Arc<resvg::usvg::fontdb::Database> {
    static FONTDB: std::sync::OnceLock<std::sync::Arc<resvg::usvg::fontdb::Database>> =
        std::sync::OnceLock::new();
    FONTDB.get_or_init(|| {
        let mut db = resvg::usvg::fontdb::Database::new();
        db.load_system_fonts();
        std::sync::Arc::new(db)
    })
}

#[cfg(feature = "svg")]
fn svg_may_contain_text(bytes: &[u8]) -> bool {
    is_gzip_bytes(bytes)
        || bytes.windows(5).any(|w| w.eq_ignore_ascii_case(b"<text"))
        || bytes.windows(8).any(|w| w.eq_ignore_ascii_case(b"<!entity"))
}

#[cfg(feature = "svg")]
fn is_svg_input(location: &Location, bytes: &[u8]) -> bool {
    let has_svg_ext = matches!(
        location,
        Location::Path(path)
            if path.extension().is_some_and(|e| {
                e.eq_ignore_ascii_case("svg") || e.eq_ignore_ascii_case("svgz")
            })
    );
    has_svg_ext || is_svg_bytes(bytes) || is_gzip_bytes(bytes)
}

#[cfg(feature = "svg")]
fn is_svg_bytes(bytes: &[u8]) -> bool {
    let bytes = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let Some(first) = bytes.iter().position(|b| !b.is_ascii_whitespace()) else {
        return false;
    };
    let trimmed = &bytes[first..];
    if !trimmed.starts_with(b"<") {
        return false;
    }
    let window = &trimmed[..trimmed.len().min(8192)];
    window.windows(5).any(|w| {
        &w[0..4] == b"<svg" && matches!(w[4], b' ' | b'\t' | b'\r' | b'\n' | b'>' | b'/' | b':')
    })
}

#[cfg(feature = "svg")]
fn is_gzip_bytes(bytes: &[u8]) -> bool {
    // RFC 1952 gzip stream: 2-byte magic (0x1F 0x8B), compression method 8 (DEFLATE),
    // and minimum length of 18 bytes (10-byte header + 8-byte trailer).
    bytes.len() >= 18 && bytes.starts_with(&[0x1F, 0x8B, 0x08])
}

#[cfg(feature = "svg")]
fn decode_svg(
    bytes: &[u8],
    location: &Location,
    options: &DecodeOptions,
    limits: &ResourceLimits,
) -> Result<Image, MagickError> {
    const CSS_DEFAULT_DPI: f32 = 96.0;

    let mut usvg_opt = if svg_may_contain_text(bytes) {
        resvg::usvg::Options {
            fontdb: std::sync::Arc::clone(shared_svg_fontdb()),
            ..resvg::usvg::Options::default()
        }
    } else {
        resvg::usvg::Options::default()
    };
    // Prevent SVGs from reading arbitrary local files via external `<image href="...">`
    // while still supporting inline `data:` URIs.
    usvg_opt.image_href_resolver.resolve_string = Box::new(|_, _| None);

    let tree = resvg::usvg::Tree::from_data(bytes, &usvg_opt)
        .map_err(|e| wm_err!("failed to parse SVG image: {e}"))?;

    let (scale_x, scale_y) = match options.density {
        Some(density) => {
            let factor = match options.units {
                DensityUnits::PixelsPerCentimeter => 2.54 / CSS_DEFAULT_DPI,
                DensityUnits::PixelsPerInch | DensityUnits::Undefined => 1.0 / CSS_DEFAULT_DPI,
            };
            (f32::from(density.x) * factor, f32::from(density.y) * factor)
        }
        None => (1.0, 1.0),
    };

    let tree_size = tree.size();
    let raw_w = f64::from(tree_size.width()) * f64::from(scale_x);
    let raw_h = f64::from(tree_size.height()) * f64::from(scale_y);
    if !raw_w.is_finite() || !raw_h.is_finite() || raw_w <= 0.0 || raw_h <= 0.0 {
        return Err(wm_err!("SVG image has invalid or empty dimensions"));
    }

    let target_w_f = raw_w.round().max(1.0);
    let target_h_f = raw_h.round().max(1.0);
    if target_w_f > f64::from(u32::MAX) || target_h_f > f64::from(u32::MAX) {
        return Err(wm_err!("SVG target dimensions exceed supported range"));
    }
    // Range verified above: finite, >= 1.0, and <= u32::MAX.
    let base_w = target_w_f as u32;
    let base_h = target_h_f as u32;
    let (width, height) = match options.resize {
        Some(resize) => crate::operations::compute_dimensions_for_size(base_w, base_h, &resize),
        None => (base_w, base_h),
    };

    // Validate dimensions, pixel area, and estimated RGBA8 footprint BEFORE allocating pixmap.
    limits.check_dimensions(width, height, 4)?;
    limits.check_frame_count(1)?;

    let mut pixmap = resvg::tiny_skia::Pixmap::new(width, height)
        .ok_or_else(|| wm_err!("failed to allocate {width}x{height} pixmap for SVG"))?;

    if let Some(bg) = options.background {
        let [r, g, b, a] = bg.to_rgba8();
        pixmap.fill(resvg::tiny_skia::Color::from_rgba8(r, g, b, a));
    }

    let transform = resvg::tiny_skia::Transform::from_scale(
        width as f32 / tree_size.width(),
        height as f32 / tree_size.height(),
    );
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    let buf_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| wm_err!("SVG pixel buffer size overflow"))?;
    let mut rgba = Vec::with_capacity(buf_len);
    for px in pixmap.pixels() {
        let c = px.demultiply();
        rgba.extend_from_slice(&[c.red(), c.green(), c.blue(), c.alpha()]);
    }

    let pixels = DynamicImage::ImageRgba8(
        image::RgbaImage::from_raw(width, height, rgba)
            .ok_or_else(|| wm_err!("failed to build image buffer from rendered SVG"))?,
    );
    let color_type = pixels.color().into();

    Ok(Image {
        format: None,
        exif: None,
        xmp: None,
        icc: None,
        cicp: None,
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
        cicp: None,
        pixels: DynamicImage::new_rgb8(1, 1),
        properties: InputProperties {
            filename: location.to_filename(),
            color_type: image::ExtendedColorType::Rgb8,
        },
        animation: FrameMeta::default(),
    }
}

#[cfg(all(test, feature = "svg"))]
mod svg_tests {
    use super::*;

    /// Wraps `payload` (<= 65535 bytes) in a valid RFC 1952 gzip stream using a stored DEFLATE block.
    fn gzip_stored(payload: &[u8]) -> Vec<u8> {
        let len = u16::try_from(payload.len()).expect("test payload fits in one stored block");
        let nlen = !len;

        // Standard IEEE 802.3 CRC-32
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in payload {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
            }
        }
        crc = !crc;

        let mut out = Vec::with_capacity(10 + 5 + payload.len() + 8);
        // Gzip header: ID1, ID2, CM=DEFLATE, FLG=0, MTIME=0, XFL=0, OS=255
        out.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0x00, 0xFF]);
        // Stored DEFLATE final block: BFINAL=1, BTYPE=00
        out.push(0x01);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(payload);
        // Gzip trailer: CRC32 + ISIZE
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out
    }

    const SAMPLE_SVG: &str = concat!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="10">"#,
        r#"<rect x="0" y="0" width="10" height="10" fill="rgb(255,0,0)"/>"#,
        r#"<rect x="10" y="0" width="5" height="10" fill="rgb(0,255,0)" fill-opacity="0.5"/>"#,
        r#"</svg>"#,
    );

    #[test]
    fn detects_svg_bytes_and_rejects_non_svg() {
        assert!(is_svg_bytes(SAMPLE_SVG.as_bytes()));
        assert!(is_svg_bytes(
            b"\xEF\xBB\xBF  \n<?xml version=\"1.0\"?>\n<!-- hi --><svg width=\"1\" height=\"1\"/>"
        ));
        assert!(is_svg_bytes(b"<svg:svg xmlns:svg=\"http://www.w3.org/2000/svg\"/>"));
        assert!(!is_svg_bytes(b""));
        assert!(!is_svg_bytes(b"\x89PNG\r\n\x1a\n"));
        assert!(!is_svg_bytes(b"\xFF\xD8\xFF\xE0"));
        assert!(!is_svg_bytes(b"<html><body>not an svg</body></html>"));
        assert!(!is_svg_bytes(b"plain text mentioning <svg width=\"1\"/>"));
    }

    #[test]
    fn decodes_svg_with_straight_alpha_demultiplication() {
        let img = decode_svg(
            SAMPLE_SVG.as_bytes(),
            &Location::Path("sample.svg".into()),
            &DecodeOptions::default(),
            &ResourceLimits::default(),
        )
        .expect("SVG decode should succeed");

        let rgba = img.pixels.to_rgba8();
        assert_eq!((rgba.width(), rgba.height()), (20, 10));
        // Opaque red region
        assert_eq!(rgba.get_pixel(5, 5).0, [255, 0, 0, 255]);
        // Semi-transparent green must be unpremultiplied (green ~255, alpha ~128)
        let semi = rgba.get_pixel(12, 5).0;
        assert_eq!(semi[0], 0);
        assert!(semi[1] >= 250, "expected unpremultiplied green ~255, got {semi:?}");
        assert_eq!(semi[2], 0);
        assert!((126..=129).contains(&semi[3]), "expected alpha ~128, got {semi:?}");
        // Unpainted region remains transparent
        assert_eq!(rgba.get_pixel(18, 5).0, [0, 0, 0, 0]);
    }

    #[test]
    fn decodes_svg_with_density_units_and_background() {
        // 192x96 PPI => 2x width, 1x height; opaque blue background
        let opts = DecodeOptions {
            density: Some(Density { x: 192, y: 96 }),
            units: DensityUnits::PixelsPerInch,
            background: Some(Color::from_rgba8(10, 20, 240, 255)),
            ..DecodeOptions::default()
        };
        let img = decode_svg(
            SAMPLE_SVG.as_bytes(),
            &Location::Path("scaled.svg".into()),
            &opts,
            &ResourceLimits::default(),
        )
        .expect("scaled SVG decode should succeed");

        let rgba = img.pixels.to_rgba8();
        assert_eq!((rgba.width(), rgba.height()), (40, 10));
        assert_eq!(rgba.get_pixel(5, 5).0, [255, 0, 0, 255]);
        assert_eq!(rgba.get_pixel(38, 5).0, [10, 20, 240, 255]);

        // PixelsPerCentimeter: 96 PPCM => 96 * 2.54 / 96 = 2.54x scale
        let ppcm_opts = DecodeOptions {
            density: Some(Density { x: 96, y: 96 }),
            units: DensityUnits::PixelsPerCentimeter,
            ..DecodeOptions::default()
        };
        let ppcm_img = decode_svg(
            SAMPLE_SVG.as_bytes(),
            &Location::Path("metric.svg".into()),
            &ppcm_opts,
            &ResourceLimits::default(),
        )
        .expect("PPCM SVG decode should succeed");
        assert_eq!((ppcm_img.pixels.width(), ppcm_img.pixels.height()), (51, 25));
    }

    #[test]
    fn decodes_gzipped_svgz_via_extension_and_magic_bytes() {
        let svgz = gzip_stored(SAMPLE_SVG.as_bytes());
        assert!(is_gzip_bytes(&svgz));

        let dir = tempfile::tempdir().expect("tempdir");
        let no_ext_path = dir.path().join("vector_blob");
        std::fs::write(&no_ext_path, &svgz).expect("write svgz");

        let frames = decode_all(
            &Location::Path(no_ext_path),
            None,
            None,
            DecodeOptions::default(),
            &ResourceLimits::default(),
            Instant::now(),
        )
        .expect("extensionless SVGZ should auto-detect and decode")
        .frames;

        assert_eq!(frames.len(), 1);
        let rgba = frames[0].pixels.to_rgba8();
        assert_eq!((rgba.width(), rgba.height()), (20, 10));
        assert_eq!(rgba.get_pixel(5, 5).0, [255, 0, 0, 255]);
    }

    #[test]
    fn enforces_resource_limits_before_svg_rasterization() {
        let huge_svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="50000" height="50000"/>"#;
        let limits = ResourceLimits { max_width: Some(1024), ..ResourceLimits::default() };
        let err = decode_svg(
            huge_svg,
            &Location::Path("huge.svg".into()),
            &DecodeOptions::default(),
            &limits,
        )
        .expect_err("oversized SVG must be rejected by width limit");
        assert!(err.0.contains("width limit"), "unexpected error: {err}");
    }

    #[test]
    fn rejects_invalid_svg_and_blocks_external_file_href() {
        let bad = decode_svg(
            b"<svg><unclosed>",
            &Location::Path("bad.svg".into()),
            &DecodeOptions::default(),
            &ResourceLimits::default(),
        );
        assert!(bad.is_err());

        // Create a solid green PNG on disk and reference it from an SVG <image href="...">.
        let dir = tempfile::tempdir().expect("tempdir");
        let secret_png = dir.path().join("secret.png");
        let green = image::RgbImage::from_pixel(8, 8, image::Rgb([0, 255, 0]));
        green.save(&secret_png).expect("save secret.png");

        let svg_with_ext_ref = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><image href="{}" width="8" height="8"/></svg>"#,
            secret_png.display()
        );
        let img = decode_svg(
            svg_with_ext_ref.as_bytes(),
            &Location::Path(dir.path().join("ref.svg")),
            &DecodeOptions::default(),
            &ResourceLimits::default(),
        )
        .expect("SVG with ignored external href should still decode");

        // External file must NOT be loaded, so canvas stays transparent.
        assert_eq!(img.pixels.to_rgba8().get_pixel(4, 4).0, [0, 0, 0, 0]);
    }

    #[test]
    fn decodes_svg_directly_at_resize_geometry_with_sharp_vector_edges() {
        use std::str::FromStr;

        // 1. Geometry variants on 20x10 SVG
        let fit = decode_svg(
            SAMPLE_SVG.as_bytes(),
            &Location::Path("sample.svg".into()),
            &DecodeOptions {
                resize: Some(ResizeGeometry::from_str("200x200").unwrap()),
                ..DecodeOptions::default()
            },
            &ResourceLimits::default(),
        )
        .expect("fit resize should succeed");
        assert_eq!((fit.pixels.width(), fit.pixels.height()), (200, 100));

        let exact = decode_svg(
            SAMPLE_SVG.as_bytes(),
            &Location::Path("sample.svg".into()),
            &DecodeOptions {
                resize: Some(ResizeGeometry::from_str("100x100!").unwrap()),
                ..DecodeOptions::default()
            },
            &ResourceLimits::default(),
        )
        .expect("exact resize should succeed");
        assert_eq!((exact.pixels.width(), exact.pixels.height()), (100, 100));

        // Combined -density 192 (40x20) + 200% resize => 80x40
        let combo = decode_svg(
            SAMPLE_SVG.as_bytes(),
            &Location::Path("sample.svg".into()),
            &DecodeOptions {
                density: Some(Density { x: 192, y: 192 }),
                resize: Some(ResizeGeometry::from_str("200%").unwrap()),
                ..DecodeOptions::default()
            },
            &ResourceLimits::default(),
        )
        .expect("density + percent resize should succeed");
        assert_eq!((combo.pixels.width(), combo.pixels.height()), (80, 40));

        // 2. Vector sharpness: an 8x8 SVG with a sharp circle rendered at 256x256 must have a
        //    razor-sharp (<= 3px) transition across the boundary, unlike a blurry upscaled 8x8 bitmap.
        let circle_svg = concat!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8">"#,
            r#"<circle cx="4" cy="4" r="3" fill="rgb(255,0,0)"/>"#,
            r#"</svg>"#,
        );
        let crisp = decode_svg(
            circle_svg.as_bytes(),
            &Location::Path("circle.svg".into()),
            &DecodeOptions {
                background: Some(Color::WHITE),
                resize: Some(ResizeGeometry::from_str("256x256").unwrap()),
                ..DecodeOptions::default()
            },
            &ResourceLimits::default(),
        )
        .expect("vector-native 256x256 render should succeed");

        let rgba = crisp.pixels.to_rgba8();
        assert_eq!((rgba.width(), rgba.height()), (256, 256));
        // Scan right half of the horizontal midline (y = 128) from center (x = 128) to edge (x = 255).
        // Circle radius is 3/8 * 256 = 96px -> boundary at x = 224.
        let transition_pixels = (128..256)
            .filter(|&x| {
                let g = rgba.get_pixel(x, 128).0[1];
                g > 5 && g < 250
            })
            .count();
        assert!(
            transition_pixels <= 3,
            "expected razor-sharp vector edge (<=3 transition px), got {transition_pixels}"
        );
    }
}

#[cfg(test)]
mod cicp_decode_tests {
    use super::*;
    use crate::cicp::Cicp;
    use crate::plan::Modifiers;
    use image::{ImageBuffer, ImageEncoder};

    #[cfg(feature = "png")]
    #[test]
    fn decode_png_detects_cicp_chunk_and_iccp_fallback() {
        let dir = tempfile::tempdir().unwrap();

        // 1. PNG carrying an explicit cICP chunk (BT.2020 PQ, full range).
        let mut hdr_img = Image {
            format: Some(ImageFormat::Png),
            exif: None,
            xmp: None,
            icc: None,
            cicp: Some(Cicp::BT2020_PQ),
            pixels: DynamicImage::ImageRgb16(ImageBuffer::from_pixel(
                4,
                4,
                image::Rgb([32000u16, 20000, 10000]),
            )),
            properties: InputProperties {
                filename: "hdr.png".into(),
                color_type: image::ExtendedColorType::Rgb16,
            },
            animation: FrameMeta::default(),
        };
        let png_path = dir.path().join("hdr_cicp.png");
        crate::encode::encode(
            &mut hdr_img,
            &Location::Path(png_path.clone()),
            Some(FileFormat::Format(ImageFormat::Png)),
            &Modifiers::default(),
        )
        .unwrap();

        let decoded = decode(&Location::Path(png_path), None).unwrap();
        assert_eq!(decoded.cicp, Some(Cicp::BT2020_PQ));

        // 2. PNG with narrow-range cICP chunk (BT.2020 HLG, narrow range).
        let narrow = Cicp { primaries: 9, transfer: 18, matrix: 0, full_range: false };
        hdr_img.cicp = Some(narrow);
        let narrow_path = dir.path().join("hdr_narrow.png");
        crate::encode::encode(
            &mut hdr_img,
            &Location::Path(narrow_path.clone()),
            Some(FileFormat::Format(ImageFormat::Png)),
            &Modifiers::default(),
        )
        .unwrap();
        let decoded_narrow = decode(&Location::Path(narrow_path), None).unwrap();
        assert_eq!(decoded_narrow.cicp, Some(narrow));

        // 3. PNG with no cICP chunk but an iCCP chunk containing a BT.2020 PQ ICC v4.4 profile.
        let pq_icc = Cicp::BT2020_PQ.to_moxcms_profile().unwrap().encode().unwrap();
        let mut iccp_bytes = Vec::new();
        let mut png_enc = image::codecs::png::PngEncoder::new(&mut iccp_bytes);
        png_enc.set_icc_profile(pq_icc).unwrap();
        hdr_img.pixels.write_with_encoder(png_enc).unwrap();
        let iccp_path = dir.path().join("hdr_iccp.png");
        std::fs::write(&iccp_path, &iccp_bytes).unwrap();
        let decoded_iccp = decode(&Location::Path(iccp_path), None).unwrap();
        assert_eq!(decoded_iccp.cicp, Some(Cicp::BT2020_PQ));
    }

    #[cfg(feature = "jpeg")]
    #[test]
    fn decode_jpeg_detects_cicp_from_icc_and_matrix_trc() {
        let dir = tempfile::tempdir().unwrap();
        let rgb =
            DynamicImage::ImageRgb8(ImageBuffer::from_pixel(8, 8, image::Rgb([180u8, 120, 60])));

        // 1. JPEG with ICC v4.4 cicp tag (BT.2020 PQ).
        let pq_icc = Cicp::BT2020_PQ.to_moxcms_profile().unwrap().encode().unwrap();
        let mut jpg_bytes = Vec::new();
        let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg_bytes, 90);
        enc.set_icc_profile(pq_icc).unwrap();
        rgb.write_with_encoder(enc).unwrap();
        let jpg_path = dir.path().join("hdr_pq.jpg");
        std::fs::write(&jpg_path, &jpg_bytes).unwrap();

        let decoded = decode(&Location::Path(jpg_path), None).unwrap();
        assert_eq!(decoded.cicp, Some(Cicp::BT2020_PQ));
        // Direct raw-byte JPEG APP2 extraction without pre-extracted ICC must agree.
        assert_eq!(crate::cicp::detect_jpeg_cicp(&jpg_bytes, None), Some(Cicp::BT2020_PQ));

        // 2. JPEG with Display P3 ICC profile lacking an explicit cicp tag (matrix+TRC fallback).
        let mut p3_profile = moxcms::ColorProfile::new_display_p3();
        p3_profile.cicp = None;
        let p3_icc = p3_profile.encode().unwrap();
        let mut p3_jpg_bytes = Vec::new();
        let mut enc2 = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut p3_jpg_bytes, 90);
        enc2.set_icc_profile(p3_icc).unwrap();
        rgb.write_with_encoder(enc2).unwrap();
        let p3_path = dir.path().join("p3_no_cicp_tag.jpg");
        std::fs::write(&p3_path, &p3_jpg_bytes).unwrap();

        let decoded_p3 = decode(&Location::Path(p3_path), None).unwrap();
        assert_eq!(decoded_p3.cicp, Some(Cicp::DISPLAY_P3));
    }

    #[cfg(feature = "avif")]
    #[test]
    fn decode_avif_detects_cicp_from_real_and_nclx_patched_files() {
        let dir = tempfile::tempdir().unwrap();
        let rgb =
            DynamicImage::ImageRgb8(ImageBuffer::from_pixel(8, 8, image::Rgb([200u8, 120, 40])));

        let mut avif_bytes = Vec::new();
        let enc = image::codecs::avif::AvifEncoder::new_with_speed_quality(&mut avif_bytes, 10, 80);
        rgb.write_with_encoder(enc).unwrap();

        // 1. Real sRGB AVIF produced by AvifEncoder -> detects sRGB (1, 13, 0, true) from AV1 OBU.
        let srgb_path = dir.path().join("srgb.avif");
        std::fs::write(&srgb_path, &avif_bytes).unwrap();
        let decoded = decode(&Location::Path(srgb_path), None).unwrap();
        assert_eq!(decoded.cicp, Some(Cicp::SRGB));

        // 2. Real YCbCr BT.709-matrix AVIF produced by AvifEncoder -> sRGB primaries/transfer (1, 13)
        //    from AV1 OBU, normalized to RGB identity matrix=0 full_range=true after decode.
        let mut bt709_bytes = Vec::new();
        let enc709 =
            image::codecs::avif::AvifEncoder::new_with_speed_quality(&mut bt709_bytes, 10, 80)
                .with_colorspace(image::codecs::avif::ColorSpace::Bt709);
        rgb.write_with_encoder(enc709).unwrap();
        let bt709_path = dir.path().join("bt709.avif");
        std::fs::write(&bt709_path, &bt709_bytes).unwrap();
        let decoded709 = decode(&Location::Path(bt709_path), None).unwrap();
        assert_eq!(decoded709.cicp, Some(Cicp::SRGB));

        // 3. Real AVIF with an `nclx` colr box specifying BT.2020 PQ (9, 16, matrix=9, narrow).
        //    Verify `decode` detects `primaries=9, transfer=16, matrix=0, full_range=true`.
        let hdr_avif = inject_nclx_colr_into_avif(&avif_bytes, 9, 16, 9, false);
        let hdr_path = dir.path().join("hdr_pq.avif");
        std::fs::write(&hdr_path, &hdr_avif).unwrap();
        let decoded_hdr = decode(&Location::Path(hdr_path), None).unwrap();
        assert_eq!(decoded_hdr.cicp, Some(Cicp::BT2020_PQ));
    }

    /// Inserts a `colr` (`nclx`) property into an AVIF's `ipco` box, associates it with item 1
    /// in `ipma`, and shifts the `iloc` extent offset so the resulting file remains a valid AVIF
    /// decodable by `AvifDecoder`.
    #[cfg(feature = "avif")]
    fn inject_nclx_colr_into_avif(
        avif: &[u8],
        primaries: u16,
        transfer: u16,
        matrix: u16,
        full_range: bool,
    ) -> Vec<u8> {
        let mut colr = Vec::with_capacity(19);
        colr.extend_from_slice(&19u32.to_be_bytes());
        colr.extend_from_slice(b"colr");
        colr.extend_from_slice(b"nclx");
        colr.extend_from_slice(&primaries.to_be_bytes());
        colr.extend_from_slice(&transfer.to_be_bytes());
        colr.extend_from_slice(&matrix.to_be_bytes());
        colr.push(if full_range { 0x80 } else { 0x00 });

        let read_u32 = |buf: &[u8], off: usize| {
            u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as usize
        };
        let write_u32 = |buf: &mut [u8], off: usize, val: usize| {
            buf[off..off + 4].copy_from_slice(&(val as u32).to_be_bytes());
        };

        let find_box = |buf: &[u8], start: usize, end: usize, tag: &[u8; 4]| -> usize {
            let mut pos = start;
            while pos + 8 <= end {
                let sz = read_u32(buf, pos);
                if &buf[pos + 4..pos + 8] == tag {
                    return pos;
                }
                pos += sz;
            }
            panic!("missing ISO box {:?}", std::str::from_utf8(tag));
        };

        let mut out = avif.to_vec();
        let meta_pos = find_box(&out, 0, out.len(), b"meta");
        let meta_end = meta_pos + read_u32(&out, meta_pos);
        let iprp_pos = find_box(&out, meta_pos + 12, meta_end, b"iprp");
        let iprp_end = iprp_pos + read_u32(&out, iprp_pos);
        let ipco_pos = find_box(&out, iprp_pos + 8, iprp_end, b"ipco");
        let ipco_size = read_u32(&out, ipco_pos);
        let ipco_end = ipco_pos + ipco_size;

        // Count existing properties inside `ipco` to determine the 1-based index of our new `colr`.
        let mut prop_count = 0u8;
        let mut p = ipco_pos + 8;
        while p + 8 <= ipco_end {
            prop_count += 1;
            p += read_u32(&out, p);
        }
        let new_prop_index = prop_count + 1;

        // Insert `colr` at the end of `ipco` and grow `ipco`, `iprp`, `meta` by 19 bytes.
        out.splice(ipco_end..ipco_end, colr);
        let mut delta = 19usize;
        write_u32(&mut out, ipco_pos, ipco_size + delta);
        let new_iprp_size = read_u32(&out, iprp_pos) + delta;
        write_u32(&mut out, iprp_pos, new_iprp_size);
        let new_meta_size = read_u32(&out, meta_pos) + delta;
        write_u32(&mut out, meta_pos, new_meta_size);

        // Append `new_prop_index` to item 1's association list in `ipma` (version 0, flags 0).
        let ipma_pos = find_box(&out, iprp_pos + 8, iprp_pos + new_iprp_size, b"ipma");
        let ipma_size = read_u32(&out, ipma_pos);
        let assoc_count_pos = ipma_pos + 18; // header(8) + ver/flags(4) + entry_cnt(4) + item_id(2)
        let assoc_count = out[assoc_count_pos];
        out[assoc_count_pos] = assoc_count + 1;
        let insert_at = assoc_count_pos + 1 + usize::from(assoc_count);
        out.insert(insert_at, new_prop_index);
        delta += 1;
        write_u32(&mut out, ipma_pos, ipma_size + 1);
        write_u32(&mut out, iprp_pos, new_iprp_size + 1);
        write_u32(&mut out, meta_pos, new_meta_size + 1);

        // Update the `iloc` extent offset (file shifted by `delta` bytes before `mdat`).
        let meta_end = meta_pos + read_u32(&out, meta_pos);
        let iloc_pos = find_box(&out, meta_pos + 12, meta_end, b"iloc");
        let version = out[iloc_pos + 8];
        let offset_size = (out[iloc_pos + 12] >> 4) as usize;
        let length_size = (out[iloc_pos + 12] & 0x0F) as usize;
        let base_offset_size = (out[iloc_pos + 13] >> 4) as usize;
        let index_size =
            if version == 1 || version == 2 { (out[iloc_pos + 13] & 0x0F) as usize } else { 0 };
        let mut pos = iloc_pos + 14;
        let item_count = if version < 2 {
            let v = u16::from_be_bytes([out[pos], out[pos + 1]]) as usize;
            pos += 2;
            v
        } else {
            let v = read_u32(&out, pos);
            pos += 4;
            v
        };
        for _ in 0..item_count {
            pos += if version < 2 { 2 } else { 4 }; // item_id
            if version == 1 || version == 2 {
                pos += 2; // construction_method
            }
            pos += 2; // data_reference_index
            pos += base_offset_size;
            let ext_cnt = u16::from_be_bytes([out[pos], out[pos + 1]]) as usize;
            pos += 2;
            for _ in 0..ext_cnt {
                pos += index_size;
                if offset_size == 4 {
                    let old_off = read_u32(&out, pos);
                    write_u32(&mut out, pos, old_off + delta);
                } else if offset_size == 8 {
                    let old_off = u64::from_be_bytes(out[pos..pos + 8].try_into().unwrap());
                    out[pos..pos + 8].copy_from_slice(&(old_off + delta as u64).to_be_bytes());
                }
                pos += offset_size + length_size;
            }
        }

        out
    }
}
