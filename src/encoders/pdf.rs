//! Pure-Rust PDF 1.4 multi-page raster encoder.
//!
//! Supports single- and multi-page PDF output with:
//! - Automatic lossless 1-bit `/BitsPerComponent 1 /Filter /RunLengthDecode` encoding for
//!   binarized document scans (Wolf-Jolion / Sauvola / Phansalkar / Otsu output)
//! - Native `/Filter /DCTDecode` (JPEG) encoding for color and grayscale photos/scans
//! - Lossless 8-bit `/Filter /RunLengthDecode` and uncompressed modes
//! - Physical page sizing from `-density` / `-units` or standard paper presets
//!   (`-define pdf:page-size=fit|a4|letter|legal|a3|a5`, `pdf:margin=<pt>`,
//!   `pdf:orientation=auto|portrait|landscape`, `pdf:compression=auto|jpeg|rle|raw`,
//!   `pdf:title=...`, `pdf:author=...`).

use std::io::Write;

use image::{DynamicImage, ExtendedColorType};

use crate::{
    arg_parsers::{Color, DensityUnits},
    error::MagickError,
    image::Image,
    plan::Modifiers,
    wm_err, wm_try,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PdfCompression {
    Auto,
    Jpeg,
    Rle,
    Raw,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PdfPageSize {
    Fit,
    A3,
    A4,
    A5,
    Letter,
    Legal,
}

impl PdfPageSize {
    /// Portrait dimensions in PDF points (`1 pt = 1/72 inch`).
    fn portrait_points(self) -> Option<(f64, f64)> {
        match self {
            Self::Fit => None,
            Self::A3 => Some((841.89, 1190.55)),
            Self::A4 => Some((595.28, 841.89)),
            Self::A5 => Some((419.53, 595.28)),
            Self::Letter => Some((612.0, 792.0)),
            Self::Legal => Some((612.0, 1008.0)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PdfOrientation {
    Auto,
    Portrait,
    Landscape,
}

struct PdfOptions {
    compression: PdfCompression,
    page_size: PdfPageSize,
    orientation: PdfOrientation,
    margin_pt: f64,
    title: Option<String>,
    author: Option<String>,
    quality: u8,
    background: Color,
}

impl PdfOptions {
    fn from_modifiers(modifiers: &Modifiers) -> Result<Self, MagickError> {
        let compression = match modifiers.define_str("pdf:compression") {
            None => PdfCompression::Auto,
            Some(s) => match s.trim().to_ascii_lowercase().as_str() {
                "auto" => PdfCompression::Auto,
                "jpeg" | "jpg" | "dct" => PdfCompression::Jpeg,
                "rle" | "lossless" | "runlength" => PdfCompression::Rle,
                "raw" | "none" | "uncompressed" => PdfCompression::Raw,
                other => {
                    return Err(wm_err!(
                        "unsupported -define pdf:compression `{other}` (expected: auto, jpeg, rle, raw)"
                    ));
                }
            },
        };

        let page_size = match modifiers.define_str("pdf:page-size") {
            None => PdfPageSize::Fit,
            Some(s) => match s.trim().to_ascii_lowercase().as_str() {
                "fit" | "image" | "auto" => PdfPageSize::Fit,
                "a3" => PdfPageSize::A3,
                "a4" => PdfPageSize::A4,
                "a5" => PdfPageSize::A5,
                "letter" | "us-letter" => PdfPageSize::Letter,
                "legal" | "us-legal" => PdfPageSize::Legal,
                other => {
                    return Err(wm_err!(
                        "unsupported -define pdf:page-size `{other}` (expected: fit, a3, a4, a5, letter, legal)"
                    ));
                }
            },
        };

        let orientation = match modifiers.define_str("pdf:orientation") {
            None => PdfOrientation::Auto,
            Some(s) => match s.trim().to_ascii_lowercase().as_str() {
                "auto" => PdfOrientation::Auto,
                "portrait" => PdfOrientation::Portrait,
                "landscape" => PdfOrientation::Landscape,
                other => {
                    return Err(wm_err!(
                        "unsupported -define pdf:orientation `{other}` (expected: auto, portrait, landscape)"
                    ));
                }
            },
        };

        let margin_pt = match modifiers.define_f32("pdf:margin")? {
            Some(m) if m < 0.0 => return Err(wm_err!("-define pdf:margin must be non-negative")),
            Some(m) => f64::from(m),
            None => 0.0,
        };

        let quality = match modifiers.quality {
            Some(q) => q.round().clamp(1.0, 100.0) as u8,
            None => 85,
        };

        Ok(Self {
            compression,
            page_size,
            orientation,
            margin_pt,
            title: modifiers.define_str("pdf:title").map(str::to_owned),
            author: modifiers.define_str("pdf:author").map(str::to_owned),
            quality,
            background: modifiers.background.unwrap_or(Color::WHITE),
        })
    }
}

struct PreparedImageStream {
    width: u32,
    height: u32,
    color_space: &'static str,
    bits_per_component: u8,
    filter: Option<&'static str>,
    data: Vec<u8>,
}

/// Encodes one or more images as a multi-page PDF 1.4 document.
pub fn encode_sequence<W: Write>(
    images: &[Image],
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    if images.is_empty() {
        return Err(wm_err!("no images to encode to PDF"));
    }

    let opts = PdfOptions::from_modifiers(modifiers)?;
    let (dpi_x, dpi_y) = resolve_dpi(modifiers);

    let mut out = CountingWriter::new(writer);
    // PDF 1.4 header + binary comment bytes
    out.write_all(b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n")?;

    let page_count = images.len();
    let total_objs = 3 + page_count * 3;
    let mut offsets = vec![0usize; total_objs + 1];

    // Object 1: Catalog
    offsets[1] = out.pos;
    out.write_all(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")?;

    // Object 2: Pages root
    offsets[2] = out.pos;
    let mut kids = String::new();
    for i in 0..page_count {
        let page_id = 4 + i * 3;
        if i > 0 {
            kids.push(' ');
        }
        kids.push_str(&format!("{page_id} 0 R"));
    }
    out.write_all(
        format!("2 0 obj\n<< /Type /Pages /Kids [{kids}] /Count {page_count} >>\nendobj\n")
            .as_bytes(),
    )?;

    // Object 3: Document Info dictionary
    offsets[3] = out.pos;
    let mut info = String::from("3 0 obj\n<< /Creator (WonderMagick) /Producer (WonderMagick)");
    if let Some(title) = &opts.title {
        info.push_str(&format!(" /Title ({})", escape_pdf_string(title)));
    }
    if let Some(author) = &opts.author {
        info.push_str(&format!(" /Author ({})", escape_pdf_string(author)));
    }
    info.push_str(" >>\nendobj\n");
    out.write_all(info.as_bytes())?;

    // Emit each page: (page_id, img_id, content_id)
    for (i, image) in images.iter().enumerate() {
        let page_id = 4 + i * 3;
        let img_id = 5 + i * 3;
        let content_id = 6 + i * 3;

        let prepared = prepare_image_stream(&image.pixels, &opts)?;
        let (page_w, page_h, draw_x, draw_y, draw_w, draw_h) = compute_page_layout(
            prepared.width,
            prepared.height,
            dpi_x,
            dpi_y,
            opts.page_size,
            opts.orientation,
            opts.margin_pt,
        );

        // Page object
        offsets[page_id] = out.pos;
        let page_obj = format!(
            "{page_id} 0 obj\n\
             << /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.3} {page_h:.3}] \
             /Resources << /XObject << /Im0 {img_id} 0 R >> >> /Contents {content_id} 0 R >>\n\
             endobj\n"
        );
        out.write_all(page_obj.as_bytes())?;

        // Image XObject
        offsets[img_id] = out.pos;
        let filter_entry = match prepared.filter {
            Some(f) => format!(" /Filter /{f}"),
            None => String::new(),
        };
        let img_header = format!(
            "{img_id} 0 obj\n\
             << /Type /XObject /Subtype /Image /Width {} /Height {} \
             /ColorSpace /{} /BitsPerComponent {}{} /Length {} >>\n\
             stream\n",
            prepared.width,
            prepared.height,
            prepared.color_space,
            prepared.bits_per_component,
            filter_entry,
            prepared.data.len()
        );
        out.write_all(img_header.as_bytes())?;
        out.write_all(&prepared.data)?;
        out.write_all(b"\nendstream\nendobj\n")?;

        // Content stream drawing the image XObject at computed page layout
        offsets[content_id] = out.pos;
        let content =
            format!("q\n{draw_w:.3} 0 0 {draw_h:.3} {draw_x:.3} {draw_y:.3} cm\n/Im0 Do\nQ\n");
        let content_obj = format!(
            "{content_id} 0 obj\n<< /Length {} >>\nstream\n{content}endstream\nendobj\n",
            content.len()
        );
        out.write_all(content_obj.as_bytes())?;
    }

    // XRef table (strict 20-byte entries per ISO 32000-1 §7.5.4)
    let xref_offset = out.pos;
    out.write_all(format!("xref\n0 {}\n0000000000 65535 f \n", total_objs + 1).as_bytes())?;
    for &off in &offsets[1..=total_objs] {
        out.write_all(format!("{off:010} 00000 n \n").as_bytes())?;
    }

    // Trailer
    let trailer = format!(
        "trailer\n<< /Size {} /Root 1 0 R /Info 3 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
        total_objs + 1
    );
    out.write_all(trailer.as_bytes())?;
    Ok(())
}

/// Encodes a single image as a 1-page PDF document.
pub fn encode<W: Write>(
    image: &Image,
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    encode_sequence(std::slice::from_ref(image), writer, modifiers)
}

fn resolve_dpi(modifiers: &Modifiers) -> (f64, f64) {
    match modifiers.density {
        Some(d) => match modifiers.units {
            DensityUnits::PixelsPerCentimeter => (f64::from(d.x) * 2.54, f64::from(d.y) * 2.54),
            DensityUnits::PixelsPerInch | DensityUnits::Undefined => {
                (f64::from(d.x), f64::from(d.y))
            }
        },
        None => (72.0, 72.0),
    }
}

fn compute_page_layout(
    px_w: u32,
    px_h: u32,
    dpi_x: f64,
    dpi_y: f64,
    page_size: PdfPageSize,
    orientation: PdfOrientation,
    margin_pt: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let img_w_pt = (f64::from(px_w) * 72.0 / dpi_x).max(1.0);
    let img_h_pt = (f64::from(px_h) * 72.0 / dpi_y).max(1.0);

    let Some((base_w, base_h)) = page_size.portrait_points() else {
        // Fit: page wraps the image physical size plus optional margin
        let page_w = img_w_pt + 2.0 * margin_pt;
        let page_h = img_h_pt + 2.0 * margin_pt;
        return (page_w, page_h, margin_pt, margin_pt, img_w_pt, img_h_pt);
    };

    let (page_w, page_h) = match orientation {
        PdfOrientation::Portrait => (base_w, base_h),
        PdfOrientation::Landscape => (base_h, base_w),
        PdfOrientation::Auto => {
            if img_w_pt > img_h_pt {
                (base_h, base_w)
            } else {
                (base_w, base_h)
            }
        }
    };

    let avail_w = (page_w - 2.0 * margin_pt).max(1.0);
    let avail_h = (page_h - 2.0 * margin_pt).max(1.0);
    let scale = (avail_w / img_w_pt).min(avail_h / img_h_pt);
    let draw_w = img_w_pt * scale;
    let draw_h = img_h_pt * scale;
    let draw_x = (page_w - draw_w) * 0.5;
    let draw_y = (page_h - draw_h) * 0.5;

    (page_w, page_h, draw_x, draw_y, draw_w, draw_h)
}

fn prepare_image_stream(
    pixels: &DynamicImage,
    opts: &PdfOptions,
) -> Result<PreparedImageStream, MagickError> {
    let width = pixels.width();
    let height = pixels.height();
    if width == 0 || height == 0 {
        return Err(wm_err!("cannot embed zero-sized image in PDF"));
    }

    let is_gray = matches!(
        pixels,
        DynamicImage::ImageLuma8(_)
            | DynamicImage::ImageLumaA8(_)
            | DynamicImage::ImageLuma16(_)
            | DynamicImage::ImageLumaA16(_)
    );

    if is_gray {
        let gray = flatten_to_luma8(pixels, opts.background);
        let is_binary = gray.iter().all(|&v| v == 0 || v == 255);

        let chosen = match opts.compression {
            PdfCompression::Auto => {
                if is_binary {
                    PdfCompression::Rle
                } else if cfg!(feature = "jpeg") {
                    PdfCompression::Jpeg
                } else {
                    PdfCompression::Rle
                }
            }
            explicit => explicit,
        };

        match chosen {
            PdfCompression::Jpeg => encode_jpeg_stream(&gray, width, height, true, opts.quality),
            PdfCompression::Rle => {
                if is_binary {
                    let packed = pack_1bit_rows(&gray, width as usize, height as usize);
                    Ok(PreparedImageStream {
                        width,
                        height,
                        color_space: "DeviceGray",
                        bits_per_component: 1,
                        filter: Some("RunLengthDecode"),
                        data: encode_packbits_rle(&packed),
                    })
                } else {
                    Ok(PreparedImageStream {
                        width,
                        height,
                        color_space: "DeviceGray",
                        bits_per_component: 8,
                        filter: Some("RunLengthDecode"),
                        data: encode_packbits_rle(&gray),
                    })
                }
            }
            PdfCompression::Raw => {
                if is_binary {
                    Ok(PreparedImageStream {
                        width,
                        height,
                        color_space: "DeviceGray",
                        bits_per_component: 1,
                        filter: None,
                        data: pack_1bit_rows(&gray, width as usize, height as usize),
                    })
                } else {
                    Ok(PreparedImageStream {
                        width,
                        height,
                        color_space: "DeviceGray",
                        bits_per_component: 8,
                        filter: None,
                        data: gray,
                    })
                }
            }
            PdfCompression::Auto => unreachable!(),
        }
    } else {
        let rgb = flatten_to_rgb8(pixels, opts.background);
        let chosen = match opts.compression {
            PdfCompression::Auto => {
                if cfg!(feature = "jpeg") {
                    PdfCompression::Jpeg
                } else {
                    PdfCompression::Rle
                }
            }
            explicit => explicit,
        };

        match chosen {
            PdfCompression::Jpeg => encode_jpeg_stream(&rgb, width, height, false, opts.quality),
            PdfCompression::Rle => Ok(PreparedImageStream {
                width,
                height,
                color_space: "DeviceRGB",
                bits_per_component: 8,
                filter: Some("RunLengthDecode"),
                data: encode_packbits_rle(&rgb),
            }),
            PdfCompression::Raw => Ok(PreparedImageStream {
                width,
                height,
                color_space: "DeviceRGB",
                bits_per_component: 8,
                filter: None,
                data: rgb,
            }),
            PdfCompression::Auto => unreachable!(),
        }
    }
}

#[cfg(feature = "jpeg")]
fn encode_jpeg_stream(
    raw: &[u8],
    width: u32,
    height: u32,
    is_gray: bool,
    quality: u8,
) -> Result<PreparedImageStream, MagickError> {
    use image::ImageEncoder as _;

    let mut data = Vec::new();
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut data, quality);
    let color = if is_gray { ExtendedColorType::L8 } else { ExtendedColorType::Rgb8 };
    wm_try!(enc.write_image(raw, width, height, color));
    Ok(PreparedImageStream {
        width,
        height,
        color_space: if is_gray { "DeviceGray" } else { "DeviceRGB" },
        bits_per_component: 8,
        filter: Some("DCTDecode"),
        data,
    })
}

#[cfg(not(feature = "jpeg"))]
fn encode_jpeg_stream(
    _raw: &[u8],
    _width: u32,
    _height: u32,
    _is_gray: bool,
    _quality: u8,
) -> Result<PreparedImageStream, MagickError> {
    Err(wm_err!(
        "PDF JPEG compression requires the `jpeg` feature; use -define pdf:compression=rle"
    ))
}

fn flatten_to_luma8(pixels: &DynamicImage, bg: Color) -> Vec<u8> {
    let bg_l = (0.2126 * f64::from(bg.r) + 0.7152 * f64::from(bg.g) + 0.0722 * f64::from(bg.b))
        .round()
        .clamp(0.0, 255.0);
    match pixels {
        DynamicImage::ImageLuma8(buf) => buf.as_raw().clone(),
        DynamicImage::ImageLuma16(_) => pixels.to_luma8().into_raw(),
        DynamicImage::ImageLumaA8(buf) => buf
            .as_raw()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|px| {
                let a = f64::from(px[1]) / 255.0;
                (f64::from(px[0]) * a + bg_l * (1.0 - a)).round().clamp(0.0, 255.0) as u8
            })
            .collect(),
        _ => {
            let la = pixels.to_luma_alpha8();
            la.as_raw()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|px| {
                    let a = f64::from(px[1]) / 255.0;
                    (f64::from(px[0]) * a + bg_l * (1.0 - a)).round().clamp(0.0, 255.0) as u8
                })
                .collect()
        }
    }
}

fn flatten_to_rgb8(pixels: &DynamicImage, bg: Color) -> Vec<u8> {
    match pixels {
        DynamicImage::ImageRgb8(buf) => buf.as_raw().clone(),
        DynamicImage::ImageRgb16(_) | DynamicImage::ImageRgb32F(_) => pixels.to_rgb8().into_raw(),
        _ => {
            let rgba = pixels.to_rgba8();
            let mut out =
                Vec::with_capacity((rgba.width() as usize) * (rgba.height() as usize) * 3);
            let bg_r = f64::from(bg.r);
            let bg_g = f64::from(bg.g);
            let bg_b = f64::from(bg.b);
            for px in rgba.as_raw().as_chunks::<4>().0 {
                let a = f64::from(px[3]) / 255.0;
                let inv = 1.0 - a;
                out.push((f64::from(px[0]) * a + bg_r * inv).round().clamp(0.0, 255.0) as u8);
                out.push((f64::from(px[1]) * a + bg_g * inv).round().clamp(0.0, 255.0) as u8);
                out.push((f64::from(px[2]) * a + bg_b * inv).round().clamp(0.0, 255.0) as u8);
            }
            out
        }
    }
}

/// Packs 8-bit binary (`0` / `255`) grayscale pixels into 1-bit MSB-first PDF rows (byte-aligned per row).
fn pack_1bit_rows(gray: &[u8], width: usize, height: usize) -> Vec<u8> {
    let row_bytes = width.div_ceil(8);
    let mut packed = vec![0u8; row_bytes * height];
    for y in 0..height {
        let src_row = &gray[y * width..(y + 1) * width];
        let dst_row = &mut packed[y * row_bytes..(y + 1) * row_bytes];
        for (x, &v) in src_row.iter().enumerate() {
            if v >= 128 {
                dst_row[x >> 3] |= 0x80 >> (x & 7);
            }
        }
    }
    packed
}

/// Encodes raw bytes using PDF 1.4 `/RunLengthDecode` (PackBits RLE with `0x80` EOD marker).
fn encode_packbits_rle(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() / 2 + 16);
    let mut i = 0;
    let n = input.len();

    while i < n {
        // Check for a run of identical bytes (minimum length 3 to be worthwhile, or 2 at end)
        let mut run_len = 1;
        while i + run_len < n && run_len < 128 && input[i + run_len] == input[i] {
            run_len += 1;
        }
        if run_len >= 3 {
            out.push((257 - run_len) as u8);
            out.push(input[i]);
            i += run_len;
        } else {
            // Collect literal bytes until a run of >= 3 starts or 128 literals reached
            let lit_start = i;
            let mut lit_len = 0;
            while i < n && lit_len < 128 {
                if i + 2 < n && input[i] == input[i + 1] && input[i] == input[i + 2] {
                    break;
                }
                i += 1;
                lit_len += 1;
            }
            out.push((lit_len - 1) as u8);
            out.extend_from_slice(&input[lit_start..lit_start + lit_len]);
        }
    }

    // PDF RunLengthDecode end-of-data marker
    out.push(128);
    out
}

fn escape_pdf_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            c if c.is_ascii_graphic() || c == ' ' => out.push(c),
            _ => out.push('?'),
        }
    }
    out
}

struct CountingWriter<W: Write> {
    inner: W,
    pos: usize,
}

impl<W: Write> CountingWriter<W> {
    fn new(inner: W) -> Self {
        Self { inner, pos: 0 }
    }

    fn write_all(&mut self, buf: &[u8]) -> Result<(), MagickError> {
        wm_try!(self.inner.write_all(buf));
        self.pos += buf.len();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, Image, InputProperties};
    use image::{GrayImage, Luma, Rgb, RgbImage};
    use std::ffi::OsString;

    fn test_image(pixels: DynamicImage) -> Image {
        let color_type = pixels.color().into();
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels,
            properties: InputProperties { filename: OsString::from("page.png"), color_type },
            animation: FrameMeta::default(),
        }
    }

    #[test]
    fn packbits_rle_roundtrips_correctly() {
        let input = b"AAAAAAABBBCDDDDDDEEF";
        let encoded = encode_packbits_rle(input);
        assert_eq!(*encoded.last().unwrap(), 128);

        // Decode PDF RunLengthDecode stream to verify exact losslessness
        let mut decoded = Vec::new();
        let mut idx = 0;
        while idx < encoded.len() {
            let b = encoded[idx];
            idx += 1;
            if b == 128 {
                break;
            } else if b <= 127 {
                let len = usize::from(b) + 1;
                decoded.extend_from_slice(&encoded[idx..idx + len]);
                idx += len;
            } else {
                let len = 257 - usize::from(b);
                let val = encoded[idx];
                idx += 1;
                decoded.extend(std::iter::repeat_n(val, len));
            }
        }
        assert_eq!(decoded, input);
    }

    #[test]
    fn encodes_multipage_pdf_with_binary_1bit_rle_and_color_jpeg() {
        // Page 1: binary B&W scan -> should auto-select 1-bit RunLengthDecode
        let mut bw = GrayImage::from_pixel(32, 32, Luma([255]));
        for x in 4..28 {
            bw.put_pixel(x, 16, Luma([0]));
        }
        let page1 = test_image(DynamicImage::ImageLuma8(bw));

        // Page 2: color RGB image -> should auto-select DCTDecode (JPEG)
        let page2 =
            test_image(DynamicImage::ImageRgb8(RgbImage::from_pixel(40, 20, Rgb([30, 120, 210]))));

        let mut mods = Modifiers::default();
        mods.defines.insert("pdf:page-size".into(), "a4".into());
        mods.defines.insert("pdf:title".into(), "Scan Bundle".into());

        let mut pdf_bytes = Vec::new();
        encode_sequence(&[page1, page2], &mut pdf_bytes, &mods).unwrap();

        let text = String::from_utf8_lossy(&pdf_bytes);
        assert!(pdf_bytes.starts_with(b"%PDF-1.4\n"));
        assert!(text.contains("/Count 2"));
        assert!(text.contains("/Title (Scan Bundle)"));
        assert!(text.contains("/BitsPerComponent 1 /Filter /RunLengthDecode"));
        #[cfg(feature = "jpeg")]
        assert!(text.contains("/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode"));
        assert!(text.contains("xref\n0 10\n"));
        assert!(text.trim_end().ends_with("%%EOF"));
    }
}
