use std::collections::HashSet;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};

use image::{Delay, DynamicImage, ImageFormat, ImageReader, ImageReaderOptions};

use crate::{
    arg_parsers::{FileFormat, FrameSelection, Location},
    error::MagickError,
    image::{FrameMeta, Image, InputProperties},
    wm_err, wm_try,
};

/// Decodes a single image (the first frame if the source is animated or multi-page).
#[cfg(test)]
pub fn decode(location: &Location, format: Option<FileFormat>) -> Result<Image, MagickError> {
    let mut frames = decode_all(location, format, None)?;
    frames.drain(..1).next().ok_or_else(|| wm_err!("decoded image contained no frames"))
}

/// Decodes all frames/pages from `location`, optionally filtering by `frame_select`.
///
/// Supports animated GIF, APNG, animated WebP, and multi-page TIFF natively while preserving
/// exact single-frame decoding (including EXIF/XMP/ICC metadata and extended bit depths) for
/// still images.
pub fn decode_all(
    location: &Location,
    format: Option<FileFormat>,
    frame_select: Option<&FrameSelection>,
) -> Result<Vec<Image>, MagickError> {
    let explicit_format = match format {
        Some(FileFormat::IgnoreFile) => return Ok(vec![blank_image(location)]),
        Some(FileFormat::Apng) => Some(ImageFormat::Png),
        Some(FileFormat::Format(fmt)) => Some(fmt),
        None => None,
    };

    let raw_bytes = read_location_bytes(location)?;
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
        Some(ImageFormat::Tiff) => decode_tiff_pages(&raw_bytes, location)?,
        #[cfg(feature = "png")]
        Some(ImageFormat::Png) => decode_png_or_apng(&raw_bytes, location)?,
        _ => decode_reader_sequence(&raw_bytes, location, detected_format)?,
    };

    if frames.is_empty() {
        return Err(wm_err!(
            "no image frames decoded from '{}'",
            location.to_filename().to_string_lossy()
        ));
    }

    if let Some(sel) = frame_select {
        let indices = sel.resolve(frames.len())?;
        let mut selected = Vec::with_capacity(indices.len());
        for idx in indices {
            selected.push(frames[idx].clone());
        }
        frames = selected;
    }

    Ok(frames)
}

fn read_location_bytes(location: &Location) -> Result<Vec<u8>, MagickError> {
    match location {
        Location::Path(path) => std::fs::read(path)
            .map_err(|error| wm_err!("unable to open image '{}': {error}", path.display())),
        Location::Stdio => {
            let mut buf = Vec::new();
            let mut stdin = std::io::stdin();
            wm_try!(stdin.read_to_end(&mut buf));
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

/// Decodes one or more frames from `ImageReader`, preserving metadata, bit depth, and frame delays.
fn decode_reader_sequence(
    bytes: &[u8],
    location: &Location,
    format: Option<ImageFormat>,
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
    // Disable the `image` crate's default decoding limits (notably the 512 MiB
    // `max_alloc` cap) so arbitrarily large images can be decoded.
    options.no_limits();
    let mut reader = wm_try!(options.into_reader());
    let filename = location.to_filename();

    if reader.animation_attributes().is_some() {
        let frames = wm_try!(reader.into_frames().collect_frames());
        if frames.len() > 1 {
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

            return Ok(frames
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
        opts.no_limits();
        reader = wm_try!(opts.into_reader());
    }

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
fn decode_png_or_apng(bytes: &[u8], location: &Location) -> Result<Vec<Image>, MagickError> {
    let mut decoder = image::codecs::png::PngDecoder::new(BufReader::new(Cursor::new(bytes)));
    if !decoder.is_apng().unwrap_or(false) {
        return decode_reader_sequence(bytes, location, Some(ImageFormat::Png));
    }
    let apng = wm_try!(decoder.apng());
    let mut apng_reader = ImageReader::from_decoder(Box::new(apng));
    let _ = apng_reader.set_limits(image::Limits::no_limits());
    let frames = wm_try!(apng_reader.into_frames().collect_frames());
    if frames.len() <= 1 {
        return decode_reader_sequence(bytes, location, Some(ImageFormat::Png));
    }
    // Extract container metadata (EXIF/XMP/ICC) from the still decoder pass.
    let base = decode_reader_sequence(bytes, location, Some(ImageFormat::Png)).ok();
    let exif = base.as_ref().and_then(|v| v.first()).and_then(|m| m.exif.clone());
    let xmp = base.as_ref().and_then(|v| v.first()).and_then(|m| m.xmp.clone());
    let icc = base.as_ref().and_then(|v| v.first()).and_then(|m| m.icc.clone());
    let filename = location.to_filename();

    Ok(frames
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
fn decode_tiff_pages(bytes: &[u8], location: &Location) -> Result<Vec<Image>, MagickError> {
    let Some((little_endian, offsets)) = collect_tiff_ifd_offsets(bytes) else {
        return decode_reader_sequence(bytes, location, Some(ImageFormat::Tiff));
    };
    if offsets.len() <= 1 {
        return decode_reader_sequence(bytes, location, Some(ImageFormat::Tiff));
    }

    // Decode each page by pointing the 8-byte TIFF header's first_ifd_offset to that page's IFD.
    let mut pages = Vec::with_capacity(offsets.len());
    for ifd_offset in offsets {
        let off_bytes =
            if little_endian { ifd_offset.to_le_bytes() } else { ifd_offset.to_be_bytes() };
        let patched = PatchedTiffReader { data: bytes, header_patch: off_bytes, pos: 0 };
        let mut reader = ImageReaderOptions::new(BufReader::new(patched));
        reader.set_format(ImageFormat::Tiff);
        reader.no_limits();
        let mut reader = wm_try!(reader.into_reader());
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
