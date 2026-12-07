use std::collections::HashSet;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::time::Instant;

use image::{Delay, DynamicImage, ImageFormat, ImageReader, ImageReaderOptions};

use crate::{
    arg_parsers::{
        Color, Density, DensityUnits, FileFormat, FrameSelection, Location, ResizeGeometry,
        ResourceLimits,
    },
    error::MagickError,
    image::{FrameMeta, Image, InputProperties},
    wm_err, wm_try,
};

/// Input-time decode modifiers captured from CLI options preceding an input file.
#[derive(Debug, Default, Clone, Copy)]
#[cfg_attr(
    not(feature = "svg"),
    expect(dead_code, reason = "decode options are currently consumed by the SVG decoder")
)]
pub struct DecodeOptions {
    pub density: Option<Density>,
    pub units: DensityUnits,
    pub background: Option<Color>,
    /// Optional target resize geometry fused directly into vector rasterization (e.g. SVG).
    pub resize: Option<ResizeGeometry>,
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
            frames: vec![decode_svg(&raw_bytes, location, options, limits)?],
            resize_applied: options.resize.is_some(),
        },
        _ => decode_auto(&raw_bytes, location, format, options, limits, start)?,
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
    options: DecodeOptions,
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
    #[cfg(not(feature = "svg"))]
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
    options: DecodeOptions,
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
            DecodeOptions::default(),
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
            resize: None,
        };
        let img = decode_svg(
            SAMPLE_SVG.as_bytes(),
            &Location::Path("scaled.svg".into()),
            opts,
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
            background: None,
            resize: None,
        };
        let ppcm_img = decode_svg(
            SAMPLE_SVG.as_bytes(),
            &Location::Path("metric.svg".into()),
            ppcm_opts,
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
            DecodeOptions::default(),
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
            DecodeOptions::default(),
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
            DecodeOptions::default(),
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
            DecodeOptions {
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
            DecodeOptions {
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
            DecodeOptions {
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
            DecodeOptions {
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
