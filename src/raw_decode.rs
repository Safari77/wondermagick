//! Camera RAW decoding via `flashraw`.
//!
//! Defaults to 16-bit display-ready RGB (`OutputFormat::Rgb16`) with EXIF orientation and
//! `Tone::Standard` applied, mapping zero-copy into `DynamicImage::ImageRgb16`. Supports
//! extracting and orienting embedded JPEG/RGB previews (`-raw-preview` / `-raw preview=...`),
//! all `flashraw::DecodeOptions` controls, `ResourceLimits` enforcement, and EXIF/XMP/ICC
//! metadata preservation.
//!
//! Because `flashraw` manages output color spaces and emits authoritative ICC profiles
//! (`RawFrame::icc_profile`), wondermagick leaves `Image::cicp` as `None` for flashraw-decoded
//! frames instead of running heuristic cICP detection on top of them.

use std::path::Path;
use std::time::Instant;

use flashraw::{
    Backend, CameraProfile, ColorSpace, CorruptionPolicy, DecodeOptions as FlashRawDecodeOptions,
    Demosaic, FlashRaw, Highlights, Limits, NoiseReduction, Orientation as RawOrientation,
    OutputFormat, OutputProfile, PreviewEncoding, PreviewInfo, RawFormat, RawPixelData, Rect,
    RenderingIntent, Tone, WhiteBalanceMode,
    lens::{LensCorrectionOptions, LensCrop, LensPolicy, Resampling},
};
use image::{
    DynamicImage, GrayImage, ImageBuffer, Luma, Rgb, Rgb32FImage, RgbImage, Rgba, Rgba32FImage,
    RgbaImage, metadata::Orientation as ImageOrientation,
};

use crate::{
    arg_parsers::{
        Location, RAW_EXTENSIONS, RawBackend, RawCameraProfile, RawColorSpace, RawCorruptionPolicy,
        RawDecodeConfig, RawDemosaic, RawHighlights, RawLensCorrectionConfig, RawLensCrop,
        RawLensPolicy, RawLensResampling, RawLimitsConfig, RawNoiseReduction, RawOutputFormat,
        RawPreviewMode, RawRenderingIntent, RawTone, RawWhiteBalance, ResourceLimits,
    },
    decode::DecodeOptions,
    error::MagickError,
    image::{FrameMeta, Image, InputProperties},
    operations::ProfileIntent,
    wm_err,
};

/// Upper bound on auxiliary `.icc` / `.dcp` profile reads when `max_file_size` is unset.
const DEFAULT_MAX_PROFILE_BYTES: u64 = 64 * 1024 * 1024;

/// Returns `true` when `location` is a path with a known camera RAW file extension.
pub fn has_raw_extension(location: &Location) -> bool {
    let Location::Path(path) = location else {
        return false;
    };
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| RAW_EXTENSIONS.iter().any(|r| ext.eq_ignore_ascii_case(r)))
}

/// Returns `true` when `location` explicitly uses a `.tif` or `.tiff` extension.
pub fn has_tiff_extension(location: &Location) -> bool {
    let Location::Path(path) = location else {
        return false;
    };
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff"))
}

fn is_tiff_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && matches!(&bytes[..4], b"II\x2a\x00" | b"MM\x00\x2a" | b"II\x2b\x00" | b"MM\x00\x2b")
}

/// Attempts auto-detection and decoding of a RAW file when no explicit format prefix was given.
///
/// Returns `Ok(Some(image))` when the input is a RAW file decoded by `flashraw`, `Ok(None)` when
/// the bytes should be handled by standard image decoders (such as regular `.tif`/`.tiff` files),
/// or `Err` when a confirmed RAW file fails to open or decode.
pub fn try_decode_raw_auto(
    raw_bytes: &[u8],
    location: &Location,
    options: &DecodeOptions,
    limits: &ResourceLimits,
    start: Instant,
) -> Result<Option<Image>, MagickError> {
    if has_raw_extension(location) {
        return decode_raw(raw_bytes, location, options, limits, start).map(Some);
    }
    if has_tiff_extension(location) {
        return Ok(None);
    }

    let Some(detected) = flashraw::supports(raw_bytes) else {
        return Ok(None);
    };

    // Non-TIFF containers (CR3, CRW, RAF, RW2, ORF, MRW, X3F, IIQ, ...) and TIFF containers with
    // unambiguous RAW markers (DNG, CR2, Leaf MOS) are definitely RAW files.
    let unambiguous_raw = !is_tiff_magic(raw_bytes)
        || matches!(detected, RawFormat::Dng | RawFormat::Cr2 | RawFormat::Mos);
    if unambiguous_raw {
        return decode_raw(raw_bytes, location, options, limits, start).map(Some);
    }

    // Other TIFF-based containers with a camera Make tag might be regular RGB TIFF exports.
    // Probe with `FlashRaw::open_with`; if it is not a valid RAW container, fall through cleanly
    // to the standard TIFF decoder.
    let fl_limits = build_flashraw_limits(&options.raw.limits, limits);
    let Ok(raw) = FlashRaw::open_with(raw_bytes, fl_limits) else {
        return Ok(None);
    };
    decode_opened_raw(&raw, location, options, limits, start).map(Some)
}

/// Decodes a camera RAW file using `flashraw`.
pub fn decode_raw(
    raw_bytes: &[u8],
    location: &Location,
    options: &DecodeOptions,
    limits: &ResourceLimits,
    start: Instant,
) -> Result<Image, MagickError> {
    limits.check_deadline(start)?;
    let fl_limits = build_flashraw_limits(&options.raw.limits, limits);
    let raw = FlashRaw::open_with(raw_bytes, fl_limits)
        .map_err(|e| wm_err!("failed to open RAW image: {e}"))?;
    decode_opened_raw(&raw, location, options, limits, start)
}

fn decode_opened_raw(
    raw: &FlashRaw<'_>,
    location: &Location,
    options: &DecodeOptions,
    limits: &ResourceLimits,
    start: Instant,
) -> Result<Image, MagickError> {
    limits.check_deadline(start)?;
    limits.check_frame_count(1)?;

    let cfg = &options.raw;
    cfg.validate().map_err(|e| wm_err!("{}", e.message.unwrap_or_default()))?;

    if cfg.preview != RawPreviewMode::Off {
        return decode_embedded_preview(raw, location, cfg.preview, limits, start);
    }

    decode_sensor_frame(raw, location, options, limits, start)
}

fn decode_embedded_preview(
    raw: &FlashRaw<'_>,
    location: &Location,
    mode: RawPreviewMode,
    limits: &ResourceLimits,
    start: Instant,
) -> Result<Image, MagickError> {
    let preview = select_preview(raw, mode)?;

    // Pre-validate known preview dimensions before allocating the RGB buffer.
    if preview.width > 0 && preview.height > 0 {
        let (ow, oh) = oriented_dims(preview.width, preview.height, preview.orientation);
        limits.check_dimensions(ow, oh, 3)?;
    }

    let decoded = raw
        .decode_preview_rgb(preview)
        .map_err(|e| wm_err!("failed to decode embedded RAW preview: {e}"))?;
    limits.check_deadline(start)?;

    let (ow, oh) = oriented_dims(decoded.width, decoded.height, preview.orientation);
    limits.check_dimensions(ow, oh, 3)?;

    let rgb_buf = RgbImage::from_raw(decoded.width, decoded.height, decoded.rgb)
        .ok_or_else(|| wm_err!("failed to build image buffer from decoded RAW preview"))?;
    let mut pixels = DynamicImage::ImageRgb8(rgb_buf);
    apply_raw_orientation(&mut pixels, preview.orientation);

    let mut exif = raw.exif_bytes().map(ToOwned::to_owned);
    if let Some(ref mut exif_bytes) = exif {
        let _ = ImageOrientation::remove_from_exif_chunk(exif_bytes);
    }
    let xmp = raw.xmp_bytes().map(ToOwned::to_owned);
    let color_type = pixels.color().into();

    Ok(Image {
        format: None,
        exif,
        xmp,
        icc: None,
        cicp: None,
        pixels,
        properties: InputProperties { filename: location.to_filename(), color_type },
        animation: FrameMeta::default(),
    })
}

fn is_decodable_preview(p: &PreviewInfo) -> bool {
    matches!(p.encoding, PreviewEncoding::Jpeg | PreviewEncoding::Rgb8)
}

fn select_preview<'a>(
    raw: &'a FlashRaw<'_>,
    mode: RawPreviewMode,
) -> Result<&'a PreviewInfo, MagickError> {
    let previews = raw.previews();
    match mode {
        RawPreviewMode::Off => unreachable!("checked by caller"),
        RawPreviewMode::Largest => {
            if let Some(p) = raw.preview().filter(|p| is_decodable_preview(p)) {
                return Ok(p);
            }
            previews
                .iter()
                .filter(|p| is_decodable_preview(p))
                .max_by_key(|p| (u64::from(p.width) * u64::from(p.height), p.length))
                .ok_or_else(|| wm_err!("RAW file does not contain a decodable embedded preview"))
        }
        RawPreviewMode::Smallest => {
            if let Some(p) = raw.thumbnail().filter(|p| is_decodable_preview(p)) {
                return Ok(p);
            }
            previews
                .iter()
                .filter(|p| is_decodable_preview(p))
                .min_by_key(|p| (u64::from(p.width) * u64::from(p.height), p.length))
                .ok_or_else(|| wm_err!("RAW file does not contain a decodable embedded thumbnail"))
        }
        RawPreviewMode::Index(idx) => {
            let p = previews.get(idx).ok_or_else(|| {
                wm_err!(
                    "RAW preview index {idx} out of range (file has {} embedded preview(s))",
                    previews.len()
                )
            })?;
            if !is_decodable_preview(p) {
                return Err(wm_err!(
                    "RAW preview {idx} uses unsupported encoding {:?}",
                    p.encoding
                ));
            }
            Ok(p)
        }
    }
}

fn decode_sensor_frame(
    raw: &FlashRaw<'_>,
    location: &Location,
    options: &DecodeOptions,
    limits: &ResourceLimits,
    start: Instant,
) -> Result<Image, MagickError> {
    let cfg = &options.raw;
    let output_format = to_flashraw_output(cfg.output);
    let fl_limits = build_flashraw_limits(&cfg.limits, limits);

    // Pre-validate expected output dimensions against ResourceLimits before decoding.
    precheck_sensor_limits(raw, cfg, output_format, limits)?;

    let mut fl_opts = FlashRawDecodeOptions::new(output_format);
    fl_opts.backend = to_flashraw_backend(cfg.backend);
    fl_opts.allow_software_gpu = cfg.allow_software_gpu;
    fl_opts.threads = resolve_threads(cfg.threads, limits.max_threads);
    fl_opts.crop = cfg.crop;
    fl_opts.demosaic = to_flashraw_demosaic(cfg.demosaic);
    fl_opts.highlights = to_flashraw_highlights(cfg.highlights);
    fl_opts.tone = to_flashraw_tone(cfg.tone);
    fl_opts.white_balance = to_flashraw_wb(cfg.white_balance);
    fl_opts.white_balance_multipliers = cfg.white_balance_multipliers;
    fl_opts.noise_reduction = to_flashraw_nr(cfg.noise_reduction);
    fl_opts.luma_noise_reduction = cfg.luma_noise_reduction;
    fl_opts.chroma_noise_reduction = cfg.chroma_noise_reduction;
    fl_opts.chromatic_aberration = cfg.chromatic_aberration;
    fl_opts.apply_opcodes = cfg.apply_opcodes;
    fl_opts.lens_correction = cfg.lens_correction.map(to_flashraw_lens);
    fl_opts.apply_gain_table_map = cfg.apply_gain_table_map;
    fl_opts.limits = fl_limits;
    fl_opts.corruption_policy = to_flashraw_corruption(cfg.corruption_policy);
    fl_opts.exposure = cfg.exposure;
    fl_opts.black_point = cfg.black_point;
    fl_opts.white_point = cfg.white_point;
    fl_opts.preview_fallback = cfg.preview_fallback;
    fl_opts.color_space = to_flashraw_color_space(cfg.color_space);

    if let Some(ref icc_path) = cfg.output_profile {
        let icc_bytes = read_aux_profile_bytes(icc_path, limits, "ICC output profile")?;
        let intent = cfg
            .output_intent
            .map(to_flashraw_intent)
            .unwrap_or_else(|| profile_intent_to_flashraw(options.intent));
        fl_opts.output_profile = Some(
            OutputProfile::new(icc_bytes)
                .with_intent(intent)
                .with_black_point_compensation(cfg.black_point_compensation),
        );
    }

    if let Some(ref cp_source) = cfg.camera_profile {
        fl_opts.camera_profile = Some(match cp_source {
            RawCameraProfile::Embedded => raw.embedded_camera_profile().ok_or_else(|| {
                wm_err!("RAW file does not contain an embedded DNG camera profile")
            })?,
            RawCameraProfile::Path(dcp_path) => {
                let dcp_bytes = read_aux_profile_bytes(dcp_path, limits, "DNG camera profile")?;
                CameraProfile::from_dcp(&dcp_bytes).map_err(|e| {
                    wm_err!("failed to parse DNG camera profile '{}': {e}", dcp_path.display())
                })?
            }
        });
    }

    let frame = if let Some(tile_idx) = cfg.tile {
        raw.decode_tile(tile_idx, fl_opts)
    } else if let Some(region) = cfg.region {
        raw.decode_region(Rect::new(region.x, region.y, region.width, region.height), fl_opts)
    } else {
        raw.decode(fl_opts)
    }
    .map_err(|e| wm_err!("failed to decode RAW image: {e}"))?;

    limits.check_deadline(start)?;

    if cfg.stats {
        emit_decode_stats(raw, &frame);
    }

    let icc = frame.icc_profile().map(ToOwned::to_owned);
    let applies_orientation = frame.output.applies_orientation();
    let pixels = raw_frame_to_dynamic_image(frame.width, frame.height, frame.cpp, frame.data)?;
    let bpp = u64::from(pixels.color().bytes_per_pixel());
    limits.check_dimensions(pixels.width(), pixels.height(), bpp)?;

    let mut exif = raw.exif_bytes().map(ToOwned::to_owned);
    if applies_orientation && let Some(ref mut exif_bytes) = exif {
        // Orientation has already been baked into the decoded pixels by flashraw; clear the
        // EXIF Orientation tag so downstream encoders/viewers or `-auto-orient` do not rotate
        // the image a second time.
        let _ = ImageOrientation::remove_from_exif_chunk(exif_bytes);
    }
    let xmp = raw.xmp_bytes().map(ToOwned::to_owned);
    let color_type = pixels.color().into();

    // Intentionally leave `cicp: None`: flashraw already applies its configured output color
    // space / ICC profile and emits the authoritative ICC profile on `frame.icc_profile()`.
    // Avoiding heuristic `detect_cicp_from_icc` prevents PNG `cICP` from overriding flashraw's
    // exact ICC profile.
    Ok(Image {
        format: None,
        exif,
        xmp,
        icc,
        cicp: None,
        pixels,
        properties: InputProperties { filename: location.to_filename(), color_type },
        animation: FrameMeta::default(),
    })
}

fn emit_decode_stats(raw: &FlashRaw<'_>, frame: &flashraw::RawFrame) {
    let st = frame.stats();
    let stages: Vec<String> =
        st.stages.iter().map(|(stage, ms)| format!("{stage:?}={ms:.2}ms")).collect();
    eprintln!(
        "flashraw: format={} camera=\"{}\" output={} {}x{} backend=\"{}\" post={:?} \
         total={:.2}ms stages=[{}] warnings={}",
        raw.format(),
        frame.metadata.camera(),
        frame.output.name(),
        frame.width,
        frame.height,
        st.backend.decode,
        st.backend.postprocess,
        st.total_ms,
        stages.join(", "),
        frame.warnings.len(),
    );
}

fn precheck_sensor_limits(
    raw: &FlashRaw<'_>,
    cfg: &RawDecodeConfig,
    output: OutputFormat,
    limits: &ResourceLimits,
) -> Result<(), MagickError> {
    if limits.max_width.is_none()
        && limits.max_height.is_none()
        && limits.max_area.is_none()
        && limits.max_memory.is_none()
    {
        return Ok(());
    }

    let info = raw.frame_info();
    let full = Rect::full(info.width, info.height);
    let mut area = if let Some(tile_idx) = cfg.tile {
        let units = raw.units();
        units.get(tile_idx).map(|u| u.rect).unwrap_or(full)
    } else if let Some(r) = cfg.region {
        Rect::new(r.x, r.y, r.width, r.height).intersect(&full).unwrap_or(full)
    } else if output.is_rgb() && cfg.crop && !info.crop.is_empty() {
        info.crop
    } else {
        full
    };

    if output.is_rgb() && cfg.demosaic == RawDemosaic::HalfSize {
        area.width = area.width.div_ceil(2);
        area.height = area.height.div_ceil(2);
    }

    let (w, h) = if output.applies_orientation() {
        oriented_dims(area.width, area.height, info.orientation)
    } else {
        (area.width, area.height)
    };

    let bpp = match output.host_equivalent() {
        OutputFormat::Rgba8 => 4,
        OutputFormat::Rgb16 | OutputFormat::LinearRgb16 => 6,
        OutputFormat::LinearRgbF32 | OutputFormat::LinearRgbF16 => 12,
        OutputFormat::RawU16 => u64::from(info.cpp.max(1)) * 2,
        OutputFormat::RawF32 | OutputFormat::NormalizedF32 => {
            if info.cpp <= 1 {
                12
            } else {
                u64::from(info.cpp) * 4
            }
        }
        _ => 6,
    };

    limits.check_dimensions(w, h, bpp)
}

fn raw_frame_to_dynamic_image(
    width: u32,
    height: u32,
    cpp: u32,
    data: RawPixelData,
) -> Result<DynamicImage, MagickError> {
    let alloc_err = || wm_err!("failed to build image buffer from decoded RAW frame");
    match (data, cpp) {
        (RawPixelData::U16(v), 3) => Ok(DynamicImage::ImageRgb16(
            ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width, height, v).ok_or_else(alloc_err)?,
        )),
        (RawPixelData::U16(v), 1) => Ok(DynamicImage::ImageLuma16(
            ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width, height, v).ok_or_else(alloc_err)?,
        )),
        (RawPixelData::U16(v), 4) => Ok(DynamicImage::ImageRgba16(
            ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(width, height, v).ok_or_else(alloc_err)?,
        )),
        (RawPixelData::U8(v), 4) => Ok(DynamicImage::ImageRgba8(
            RgbaImage::from_raw(width, height, v).ok_or_else(alloc_err)?,
        )),
        (RawPixelData::U8(v), 3) => {
            Ok(DynamicImage::ImageRgb8(RgbImage::from_raw(width, height, v).ok_or_else(alloc_err)?))
        }
        (RawPixelData::U8(v), 1) => Ok(DynamicImage::ImageLuma8(
            GrayImage::from_raw(width, height, v).ok_or_else(alloc_err)?,
        )),
        (RawPixelData::F32(v), 3) => Ok(DynamicImage::ImageRgb32F(
            Rgb32FImage::from_raw(width, height, v).ok_or_else(alloc_err)?,
        )),
        (RawPixelData::F32(v), 4) => Ok(DynamicImage::ImageRgba32F(
            Rgba32FImage::from_raw(width, height, v).ok_or_else(alloc_err)?,
        )),
        (RawPixelData::F32(v), 1) => {
            // `DynamicImage` has no `Luma32F` variant; replicate single-channel sensor floats
            // into `Rgb32F` to preserve full unclipped floating-point precision.
            let len =
                v.len().checked_mul(3).ok_or_else(|| wm_err!("RAW float buffer size overflow"))?;
            let mut rgb = Vec::with_capacity(len);
            for sample in v {
                rgb.push(sample);
                rgb.push(sample);
                rgb.push(sample);
            }
            Ok(DynamicImage::ImageRgb32F(
                Rgb32FImage::from_raw(width, height, rgb).ok_or_else(alloc_err)?,
            ))
        }
        (RawPixelData::F16(bits), 3) => {
            // `DynamicImage` has no `Rgb16F` variant; widen IEEE 754 binary16 losslessly to f32.
            let rgb: Vec<f32> = bits.into_iter().map(f16_bits_to_f32).collect();
            Ok(DynamicImage::ImageRgb32F(
                Rgb32FImage::from_raw(width, height, rgb).ok_or_else(alloc_err)?,
            ))
        }
        (other, c) => {
            Err(wm_err!("unsupported RAW pixel buffer layout (cpp={c}, samples={})", other.len()))
        }
    }
}

/// Converts an IEEE 754 binary16 (half-precision float) bit pattern into `f32`.
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal binary16: normalize into binary32.
            let shift = mant.leading_zeros() - 21;
            let norm_mant = (mant << shift) & 0x03FF;
            let norm_exp = (127 - 14) - shift;
            sign | (norm_exp << 23) | (norm_mant << 13)
        }
    } else if exp == 31 {
        // Infinity or NaN (preserve quiet/payload bits).
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

fn oriented_dims(width: u32, height: u32, orientation: RawOrientation) -> (u32, u32) {
    if orientation.swaps_dimensions() { (height, width) } else { (width, height) }
}

fn apply_raw_orientation(pixels: &mut DynamicImage, orientation: RawOrientation) {
    if orientation == RawOrientation::Normal {
        return;
    }
    if let Ok(exif_val) = u8::try_from(orientation.exif())
        && let Some(img_orient) = ImageOrientation::from_exif(exif_val)
    {
        pixels.apply_orientation(img_orient);
    }
}

fn build_flashraw_limits(cfg: &RawLimitsConfig, limits: &ResourceLimits) -> Limits {
    let mut out = Limits::default();
    if let Some(s) = cfg.max_samples {
        out = out.with_max_samples(s);
    }
    if let Some(d) = cfg.max_dimension {
        out = out.with_max_dimension(d);
    }
    if let (Some(mw), Some(mh)) = (limits.max_width, limits.max_height) {
        let bound = mw.max(mh);
        out = out.with_max_dimension(out.max_dimension.min(bound));
    }
    let area = match (limits.max_area, cfg.max_output_pixels) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    if let Some(px) = area {
        out = out.with_max_output_pixels(px);
    }
    let mem = match (limits.max_memory, cfg.max_memory) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    if let Some(bytes) = mem {
        out = out.with_max_memory(bytes);
    }
    out
}

fn resolve_threads(requested: Option<usize>, max_threads: Option<usize>) -> Option<usize> {
    match (requested, max_threads) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

fn read_aux_profile_bytes(
    path: &Path,
    limits: &ResourceLimits,
    label: &str,
) -> Result<Vec<u8>, MagickError> {
    let cap = limits.max_file_size.unwrap_or(DEFAULT_MAX_PROFILE_BYTES);
    let meta = std::fs::metadata(path)
        .map_err(|e| wm_err!("unable to open {label} '{}': {e}", path.display()))?;
    if meta.len() > cap {
        return Err(wm_err!(
            "{label} '{}' size {} bytes exceeds limit of {cap} bytes",
            path.display(),
            meta.len()
        ));
    }
    let bytes = std::fs::read(path)
        .map_err(|e| wm_err!("unable to read {label} '{}': {e}", path.display()))?;
    if bytes.len() as u64 > cap {
        return Err(wm_err!(
            "{label} '{}' size {} bytes exceeds limit of {cap} bytes",
            path.display(),
            bytes.len()
        ));
    }
    Ok(bytes)
}

fn to_flashraw_backend(b: RawBackend) -> Backend {
    match b {
        RawBackend::Auto => Backend::Auto,
        RawBackend::Cpu => Backend::Cpu,
        RawBackend::CpuSimd => Backend::CpuSimd,
        RawBackend::Gpu => Backend::Gpu,
    }
}

fn to_flashraw_output(o: RawOutputFormat) -> OutputFormat {
    match o {
        RawOutputFormat::RawU16 => OutputFormat::RawU16,
        RawOutputFormat::RawF32 => OutputFormat::RawF32,
        RawOutputFormat::NormalizedF32 => OutputFormat::NormalizedF32,
        RawOutputFormat::LinearRgbF32 => OutputFormat::LinearRgbF32,
        RawOutputFormat::Rgba8 => OutputFormat::Rgba8,
        RawOutputFormat::Rgb16 => OutputFormat::Rgb16,
        RawOutputFormat::LinearRgb16 => OutputFormat::LinearRgb16,
        RawOutputFormat::LinearRgbF16 => OutputFormat::LinearRgbF16,
        RawOutputFormat::GpuRawU16 => OutputFormat::GpuRawU16,
        RawOutputFormat::GpuNormalizedF32 => OutputFormat::GpuNormalizedF32,
        RawOutputFormat::GpuLinearRgbF32 => OutputFormat::GpuLinearRgbF32,
        RawOutputFormat::GpuRgba8 => OutputFormat::GpuRgba8,
    }
}

fn to_flashraw_demosaic(d: RawDemosaic) -> Demosaic {
    match d {
        RawDemosaic::Bilinear => Demosaic::Bilinear,
        RawDemosaic::HalfSize => Demosaic::HalfSize,
        RawDemosaic::EdgeAware => Demosaic::EdgeAware,
        RawDemosaic::Ahd => Demosaic::Ahd,
        RawDemosaic::Ppg => Demosaic::Ppg,
        RawDemosaic::Rcd => Demosaic::Rcd,
        RawDemosaic::Auto => Demosaic::Auto,
    }
}

fn to_flashraw_highlights(h: RawHighlights) -> Highlights {
    match h {
        RawHighlights::Auto => Highlights::Auto,
        RawHighlights::Clip => Highlights::Clip,
        RawHighlights::Neutral => Highlights::Neutral,
        RawHighlights::Blend => Highlights::Blend,
        RawHighlights::Reconstruct => Highlights::Reconstruct,
    }
}

fn to_flashraw_tone(t: RawTone) -> Tone {
    match t {
        RawTone::Auto => Tone::Auto,
        RawTone::Linear => Tone::Linear,
        RawTone::Standard => Tone::Standard,
    }
}

fn to_flashraw_wb(w: RawWhiteBalance) -> WhiteBalanceMode {
    match w {
        RawWhiteBalance::AsShot => WhiteBalanceMode::AsShot,
        RawWhiteBalance::Auto => WhiteBalanceMode::Auto,
        RawWhiteBalance::Daylight => WhiteBalanceMode::Daylight,
    }
}

fn to_flashraw_nr(n: RawNoiseReduction) -> NoiseReduction {
    match n {
        RawNoiseReduction::Auto => NoiseReduction::Auto,
        RawNoiseReduction::Off => NoiseReduction::Off,
        RawNoiseReduction::Low => NoiseReduction::Low,
        RawNoiseReduction::Medium => NoiseReduction::Medium,
        RawNoiseReduction::High => NoiseReduction::High,
    }
}

fn to_flashraw_corruption(c: RawCorruptionPolicy) -> CorruptionPolicy {
    match c {
        RawCorruptionPolicy::Recover => CorruptionPolicy::Recover,
        RawCorruptionPolicy::Strict => CorruptionPolicy::Strict,
    }
}

fn to_flashraw_color_space(cs: RawColorSpace) -> ColorSpace {
    match cs {
        RawColorSpace::Srgb => ColorSpace::Srgb,
        RawColorSpace::DisplayP3 => ColorSpace::DisplayP3,
        RawColorSpace::AdobeRgb => ColorSpace::AdobeRgb,
        RawColorSpace::ProPhoto => ColorSpace::ProPhoto,
        RawColorSpace::Rec2020 => ColorSpace::Rec2020,
    }
}

fn to_flashraw_intent(i: RawRenderingIntent) -> RenderingIntent {
    match i {
        RawRenderingIntent::Perceptual => RenderingIntent::Perceptual,
        RawRenderingIntent::RelativeColorimetric => RenderingIntent::RelativeColorimetric,
        RawRenderingIntent::Saturation => RenderingIntent::Saturation,
        RawRenderingIntent::AbsoluteColorimetric => RenderingIntent::AbsoluteColorimetric,
    }
}

fn profile_intent_to_flashraw(i: ProfileIntent) -> RenderingIntent {
    match i {
        ProfileIntent::Perceptual => RenderingIntent::Perceptual,
        ProfileIntent::RelativeColorimetric => RenderingIntent::RelativeColorimetric,
        ProfileIntent::Saturation => RenderingIntent::Saturation,
        ProfileIntent::AbsoluteColorimetric => RenderingIntent::AbsoluteColorimetric,
    }
}

fn to_flashraw_lens(l: RawLensCorrectionConfig) -> LensCorrectionOptions {
    LensCorrectionOptions {
        policy: match l.policy {
            RawLensPolicy::Off => LensPolicy::Off,
            RawLensPolicy::Camera => LensPolicy::Camera,
            RawLensPolicy::On => LensPolicy::On,
        },
        distortion: l.distortion,
        chromatic_aberration: l.chromatic_aberration,
        vignetting: l.vignetting,
        distortion_strength: l.distortion_strength,
        chromatic_aberration_strength: l.chromatic_aberration_strength,
        vignetting_strength: l.vignetting_strength,
        crop: match l.crop {
            RawLensCrop::PreserveCanvas => LensCrop::PreserveCanvas,
            RawLensCrop::AutoCrop => LensCrop::AutoCrop,
            RawLensCrop::ExpandCanvas => LensCrop::ExpandCanvas,
        },
        resampling: match l.resampling {
            RawLensResampling::Bilinear => Resampling::Bilinear,
            RawLensResampling::Bicubic => Resampling::Bicubic,
            RawLensResampling::Lanczos3 => Resampling::Lanczos3,
        },
        allow_experimental: l.allow_experimental,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_to_f32_handles_normals_subnormals_zero_and_specials() {
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0xBC00), -1.0);
        assert_eq!(f16_bits_to_f32(0x3800), 0.5);
        assert_eq!(f16_bits_to_f32(0x7BFF), 65504.0);
        // Smallest positive subnormal: 2^-24
        assert!((f16_bits_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
        // Largest subnormal: 1023 * 2^-24
        assert!((f16_bits_to_f32(0x03FF) - 1023.0 * 2.0f32.powi(-24)).abs() < 1e-10);
        assert!(
            f16_bits_to_f32(0x7C00).is_infinite() && f16_bits_to_f32(0x7C00).is_sign_positive()
        );
        assert!(
            f16_bits_to_f32(0xFC00).is_infinite() && f16_bits_to_f32(0xFC00).is_sign_negative()
        );
        assert!(f16_bits_to_f32(0x7E00).is_nan());
    }

    /// Minimal TIFF/DNG writer for unit tests: builds a valid DNG 1.4 file with a 16-bit Bayer
    /// RGGB sensor (2 strips for tile testing), Rotate90 EXIF orientation, and two embedded JPEG
    /// previews (a 24x16 full preview in IFD0 and an 8x6 thumbnail in SubIFD1).
    fn build_synthetic_dng(sensor_w: u32, sensor_h: u32, orientation: u16) -> Vec<u8> {
        use image::codecs::jpeg::JpegEncoder;

        fn make_jpeg(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
            let img = RgbImage::from_pixel(w, h, Rgb(rgb));
            let mut buf = Vec::new();
            img.write_with_encoder(JpegEncoder::new_with_quality(&mut buf, 95))
                .expect("encode test preview JPEG");
            buf
        }

        // Distinct colors for full preview (red) vs thumbnail (blue) so selection is verifiable.
        let full_jpeg = make_jpeg(24, 16, [220, 30, 30]);
        let thumb_jpeg = make_jpeg(8, 6, [30, 30, 220]);

        // Uncompressed 16-bit Bayer RGGB sensor split into 2 strips.
        let half_h = sensor_h / 2;
        let mut strip0 = Vec::with_capacity((sensor_w * half_h * 2) as usize);
        let mut strip1 = Vec::with_capacity((sensor_w * (sensor_h - half_h) * 2) as usize);
        for y in 0..sensor_h {
            let dst = if y < half_h { &mut strip0 } else { &mut strip1 };
            for x in 0..sensor_w {
                // Mild gradient in Bayer domain (~4000..10000 out of 16383).
                let v = (4000 + ((x * 200 + y * 150) % 6000)) as u16;
                dst.extend_from_slice(&v.to_le_bytes());
            }
        }

        struct IfdEntry {
            tag: u16,
            ty: u16,
            count: u32,
            data: Vec<u8>,
        }

        fn push_entry(entries: &mut Vec<IfdEntry>, tag: u16, ty: u16, count: u32, data: Vec<u8>) {
            entries.push(IfdEntry { tag, ty, count, data });
        }

        fn write_ifd(buf: &mut Vec<u8>, mut entries: Vec<IfdEntry>) -> u32 {
            // Align IFD to 4 bytes.
            while !buf.len().is_multiple_of(4) {
                buf.push(0);
            }
            entries.sort_by_key(|e| e.tag);
            let ifd_offset = buf.len() as u32;
            let count = entries.len() as u16;
            let table_end = buf.len() + 2 + entries.len() * 12 + 4;
            let mut extra = Vec::new();
            buf.extend_from_slice(&count.to_le_bytes());
            for e in entries {
                buf.extend_from_slice(&e.tag.to_le_bytes());
                buf.extend_from_slice(&e.ty.to_le_bytes());
                buf.extend_from_slice(&e.count.to_le_bytes());
                if e.data.len() <= 4 {
                    let mut inline = [0u8; 4];
                    inline[..e.data.len()].copy_from_slice(&e.data);
                    buf.extend_from_slice(&inline);
                } else {
                    while !(table_end + extra.len()).is_multiple_of(4) {
                        extra.push(0);
                    }
                    let val_off = (table_end + extra.len()) as u32;
                    buf.extend_from_slice(&val_off.to_le_bytes());
                    extra.extend_from_slice(&e.data);
                }
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
            buf.extend_from_slice(&extra);
            ifd_offset
        }

        let mut buf = Vec::new();
        // Little-endian classic TIFF header; IFD0 offset patched at the end.
        buf.extend_from_slice(b"II\x2a\x00\x00\x00\x00\x00");

        let append_blob = |buf: &mut Vec<u8>, data: &[u8]| -> (u32, u32) {
            while !buf.len().is_multiple_of(4) {
                buf.push(0);
            }
            let off = buf.len() as u32;
            buf.extend_from_slice(data);
            (off, data.len() as u32)
        };

        let (full_jpg_off, full_jpg_len) = append_blob(&mut buf, &full_jpeg);
        let (thumb_jpg_off, thumb_jpg_len) = append_blob(&mut buf, &thumb_jpeg);
        let (s0_off, s0_len) = append_blob(&mut buf, &strip0);
        let (s1_off, s1_len) = append_blob(&mut buf, &strip1);

        // SubIFD 0: full-resolution CFA raw image (2 strips).
        let mut raw_ifd = Vec::new();
        push_entry(&mut raw_ifd, 254, 4, 1, 0u32.to_le_bytes().to_vec()); // NewSubfileType = 0
        push_entry(&mut raw_ifd, 256, 4, 1, sensor_w.to_le_bytes().to_vec());
        push_entry(&mut raw_ifd, 257, 4, 1, sensor_h.to_le_bytes().to_vec());
        push_entry(&mut raw_ifd, 258, 3, 1, 16u16.to_le_bytes().to_vec()); // BitsPerSample
        push_entry(&mut raw_ifd, 259, 3, 1, 1u16.to_le_bytes().to_vec()); // Compression = Uncompressed
        push_entry(&mut raw_ifd, 262, 3, 1, 32803u16.to_le_bytes().to_vec()); // Photometric = CFA
        let mut strip_offs = Vec::new();
        strip_offs.extend_from_slice(&s0_off.to_le_bytes());
        strip_offs.extend_from_slice(&s1_off.to_le_bytes());
        push_entry(&mut raw_ifd, 273, 4, 2, strip_offs);
        push_entry(&mut raw_ifd, 277, 3, 1, 1u16.to_le_bytes().to_vec()); // SamplesPerPixel = 1
        push_entry(&mut raw_ifd, 278, 4, 1, half_h.to_le_bytes().to_vec()); // RowsPerStrip
        let mut strip_lens = Vec::new();
        strip_lens.extend_from_slice(&s0_len.to_le_bytes());
        strip_lens.extend_from_slice(&s1_len.to_le_bytes());
        push_entry(&mut raw_ifd, 279, 4, 2, strip_lens);
        let mut cfa_dim = Vec::new();
        cfa_dim.extend_from_slice(&2u16.to_le_bytes());
        cfa_dim.extend_from_slice(&2u16.to_le_bytes());
        push_entry(&mut raw_ifd, 33421, 3, 2, cfa_dim); // CFARepeatPatternDim
        push_entry(&mut raw_ifd, 33422, 1, 4, vec![0, 1, 1, 2]); // CFAPattern = RGGB
        push_entry(&mut raw_ifd, 50714, 4, 1, 0u32.to_le_bytes().to_vec()); // BlackLevel = 0
        push_entry(&mut raw_ifd, 50717, 4, 1, 16383u32.to_le_bytes().to_vec()); // WhiteLevel
        let raw_ifd_off = write_ifd(&mut buf, raw_ifd);

        // SubIFD 1: smaller embedded JPEG thumbnail (8x6).
        let mut thumb_ifd = Vec::new();
        push_entry(&mut thumb_ifd, 254, 4, 1, 1u32.to_le_bytes().to_vec()); // NewSubfileType = 1
        push_entry(&mut thumb_ifd, 256, 4, 1, 8u32.to_le_bytes().to_vec());
        push_entry(&mut thumb_ifd, 257, 4, 1, 6u32.to_le_bytes().to_vec());
        push_entry(&mut thumb_ifd, 259, 3, 1, 7u16.to_le_bytes().to_vec()); // Compression = JPEG
        push_entry(&mut thumb_ifd, 262, 3, 1, 6u16.to_le_bytes().to_vec()); // YCbCr
        push_entry(&mut thumb_ifd, 273, 4, 1, thumb_jpg_off.to_le_bytes().to_vec());
        push_entry(&mut thumb_ifd, 279, 4, 1, thumb_jpg_len.to_le_bytes().to_vec());
        let thumb_ifd_off = write_ifd(&mut buf, thumb_ifd);

        // IFD0: DNG root metadata + full embedded JPEG preview (24x16) + SubIFDs.
        let mut ifd0 = Vec::new();
        push_entry(&mut ifd0, 254, 4, 1, 1u32.to_le_bytes().to_vec()); // NewSubfileType = 1
        push_entry(&mut ifd0, 256, 4, 1, 24u32.to_le_bytes().to_vec());
        push_entry(&mut ifd0, 257, 4, 1, 16u32.to_le_bytes().to_vec());
        push_entry(&mut ifd0, 259, 3, 1, 7u16.to_le_bytes().to_vec()); // JPEG
        push_entry(&mut ifd0, 262, 3, 1, 6u16.to_le_bytes().to_vec()); // YCbCr
        push_entry(&mut ifd0, 271, 2, 8, b"TestCam\0".to_vec()); // Make
        push_entry(&mut ifd0, 272, 2, 9, b"SynthDNG\0".to_vec()); // Model
        push_entry(&mut ifd0, 273, 4, 1, full_jpg_off.to_le_bytes().to_vec());
        push_entry(&mut ifd0, 274, 3, 1, orientation.to_le_bytes().to_vec());
        push_entry(&mut ifd0, 279, 4, 1, full_jpg_len.to_le_bytes().to_vec());
        let mut sub_ifds = Vec::new();
        sub_ifds.extend_from_slice(&raw_ifd_off.to_le_bytes());
        sub_ifds.extend_from_slice(&thumb_ifd_off.to_le_bytes());
        push_entry(&mut ifd0, 330, 4, 2, sub_ifds); // SubIFDs
        push_entry(&mut ifd0, 50706, 1, 4, vec![1, 4, 0, 0]); // DNGVersion 1.4.0.0
        // ColorMatrix1: identity XYZ->camera D65 (9 SRATIONALs).
        let mut cm1 = Vec::new();
        for &num in &[10000i32, 0, 0, 0, 10000, 0, 0, 0, 10000] {
            cm1.extend_from_slice(&num.to_le_bytes());
            cm1.extend_from_slice(&10000i32.to_le_bytes());
        }
        push_entry(&mut ifd0, 50721, 10, 9, cm1);
        let mut neutral = Vec::new();
        for _ in 0..3 {
            neutral.extend_from_slice(&1u32.to_le_bytes());
            neutral.extend_from_slice(&1u32.to_le_bytes());
        }
        push_entry(&mut ifd0, 50728, 5, 3, neutral); // AsShotNeutral
        push_entry(&mut ifd0, 50778, 3, 1, 21u16.to_le_bytes().to_vec()); // CalibrationIlluminant1 = D65

        let ifd0_off = write_ifd(&mut buf, ifd0);
        buf[4..8].copy_from_slice(&ifd0_off.to_le_bytes());
        buf
    }

    #[test]
    fn default_decodes_16bit_rgb16_oriented_with_icc_and_no_cicp() {
        let dng = build_synthetic_dng(16, 12, 6); // Orientation 6 = Rotate90
        let img = decode_raw(
            &dng,
            &Location::Path("photo.dng".into()),
            &DecodeOptions::default(),
            &ResourceLimits::default(),
            Instant::now(),
        )
        .expect("default DNG decode should succeed");

        // Default output is 16-bit display-ready RGB with Rotate90 already applied: 16x12 -> 12x16.
        assert!(matches!(img.pixels, DynamicImage::ImageRgb16(_)));
        assert_eq!((img.pixels.width(), img.pixels.height()), (12, 16));
        assert!(img.icc.as_ref().is_some_and(|b| !b.is_empty()), "flashraw should attach ICC");
        assert_eq!(img.cicp, None, "wondermagick must not run cICP detection on flashraw frames");

        // EXIF Orientation tag must have been normalized so `-auto-orient` does not rotate twice.
        if let Some(mut exif) = img.exif.clone() {
            assert!(
                matches!(
                    ImageOrientation::remove_from_exif_chunk(&mut exif),
                    None | Some(ImageOrientation::NoTransforms)
                ),
                "oriented display output must neutralize EXIF orientation tag"
            );
        }
    }

    #[test]
    fn decodes_embedded_jpeg_previews_largest_smallest_and_indexed() {
        let dng = build_synthetic_dng(16, 12, 6); // Rotate90 -> 24x16 becomes 16x24, 8x6 becomes 6x8

        let mut opts_largest = DecodeOptions::default();
        opts_largest.raw.preview = RawPreviewMode::Largest;
        let largest = decode_raw(
            &dng,
            &Location::Path("photo.dng".into()),
            &opts_largest,
            &ResourceLimits::default(),
            Instant::now(),
        )
        .expect("largest preview decode should succeed");
        assert!(matches!(largest.pixels, DynamicImage::ImageRgb8(_)));
        assert_eq!((largest.pixels.width(), largest.pixels.height()), (16, 24));
        assert_eq!(largest.cicp, None);
        let px_l = largest.pixels.to_rgb8().get_pixel(8, 12).0;
        assert!(px_l[0] > 180 && px_l[2] < 80, "expected red full preview, got {px_l:?}");

        let mut opts_smallest = DecodeOptions::default();
        opts_smallest.raw.preview = RawPreviewMode::Smallest;
        let smallest = decode_raw(
            &dng,
            &Location::Path("photo.dng".into()),
            &opts_smallest,
            &ResourceLimits::default(),
            Instant::now(),
        )
        .expect("smallest preview decode should succeed");
        assert_eq!((smallest.pixels.width(), smallest.pixels.height()), (6, 8));
        let px_s = smallest.pixels.to_rgb8().get_pixel(3, 4).0;
        assert!(px_s[2] > 180 && px_s[0] < 80, "expected blue thumbnail preview, got {px_s:?}");

        // Out-of-bounds index returns clean error.
        let mut opts_oob = DecodeOptions::default();
        opts_oob.raw.preview = RawPreviewMode::Index(99);
        assert!(
            decode_raw(
                &dng,
                &Location::Path("photo.dng".into()),
                &opts_oob,
                &ResourceLimits::default(),
                Instant::now(),
            )
            .is_err()
        );
    }

    #[test]
    fn decodes_all_host_output_formats_and_options() {
        let dng = build_synthetic_dng(16, 12, 6);

        let check = |output: RawOutputFormat, expected_dims: (u32, u32)| -> Image {
            let mut opts = DecodeOptions::default();
            opts.raw.output = output;
            let img = decode_raw(
                &dng,
                &Location::Path("photo.dng".into()),
                &opts,
                &ResourceLimits::default(),
                Instant::now(),
            )
            .unwrap_or_else(|e| panic!("output {output:?} failed: {e}"));
            assert_eq!((img.pixels.width(), img.pixels.height()), expected_dims, "{output:?}");
            assert_eq!(img.cicp, None, "{output:?}");
            img
        };

        assert!(matches!(
            check(RawOutputFormat::Rgb16, (12, 16)).pixels,
            DynamicImage::ImageRgb16(_)
        ));
        assert!(matches!(
            check(RawOutputFormat::Rgba8, (12, 16)).pixels,
            DynamicImage::ImageRgba8(_)
        ));
        // Linear and raw sensor outputs keep sensor orientation (16x12).
        assert!(matches!(
            check(RawOutputFormat::LinearRgb16, (16, 12)).pixels,
            DynamicImage::ImageRgb16(_)
        ));
        assert!(matches!(
            check(RawOutputFormat::LinearRgbF32, (16, 12)).pixels,
            DynamicImage::ImageRgb32F(_)
        ));
        assert!(matches!(
            check(RawOutputFormat::LinearRgbF16, (16, 12)).pixels,
            DynamicImage::ImageRgb32F(_)
        ));
        assert!(matches!(
            check(RawOutputFormat::RawU16, (16, 12)).pixels,
            DynamicImage::ImageLuma16(_)
        ));
        assert!(matches!(
            check(RawOutputFormat::RawF32, (16, 12)).pixels,
            DynamicImage::ImageRgb32F(_)
        ));
        assert!(matches!(
            check(RawOutputFormat::NormalizedF32, (16, 12)).pixels,
            DynamicImage::ImageRgb32F(_)
        ));

        // Verify exposure, demosaic, color-space, region, and tile options take effect.
        let mut base_opts = DecodeOptions::default();
        base_opts.raw.apply_spec("demosaic=half-size,tone=linear,color-space=display-p3").unwrap();
        let half = decode_raw(
            &dng,
            &Location::Path("photo.dng".into()),
            &base_opts,
            &ResourceLimits::default(),
            Instant::now(),
        )
        .unwrap();
        assert_eq!((half.pixels.width(), half.pixels.height()), (6, 8));

        let mut bright_opts = base_opts.clone();
        bright_opts.raw.apply_spec("exposure=1.5").unwrap();
        let bright = decode_raw(
            &dng,
            &Location::Path("photo.dng".into()),
            &bright_opts,
            &ResourceLimits::default(),
            Instant::now(),
        )
        .unwrap();
        let mean = |img: &Image| -> f64 {
            let raw = img.pixels.to_rgb16();
            raw.as_raw().iter().map(|&v| f64::from(v)).sum::<f64>() / raw.as_raw().len() as f64
        };
        assert!(mean(&bright) > mean(&half), "positive EV must brighten output");

        // Region & tile decodes.
        let mut reg_opts = DecodeOptions::default();
        reg_opts.raw.apply_spec("output=linear-rgb16,region=8x6+2+2").unwrap();
        let reg = decode_raw(
            &dng,
            &Location::Path("photo.dng".into()),
            &reg_opts,
            &ResourceLimits::default(),
            Instant::now(),
        )
        .unwrap();
        assert_eq!((reg.pixels.width(), reg.pixels.height()), (8, 6));

        let mut tile_opts = DecodeOptions::default();
        tile_opts.raw.apply_spec("output=linear-rgb16,tile=0").unwrap();
        let tile = decode_raw(
            &dng,
            &Location::Path("photo.dng".into()),
            &tile_opts,
            &ResourceLimits::default(),
            Instant::now(),
        )
        .unwrap();
        assert_eq!((tile.pixels.width(), tile.pixels.height()), (16, 6));
    }

    #[test]
    fn respects_resource_limits_and_does_not_hijack_regular_tiffs() {
        let dng = build_synthetic_dng(16, 12, 1);

        // Enforce width limit before decoding.
        let tight = ResourceLimits { max_width: Some(8), ..ResourceLimits::default() };
        let err = decode_raw(
            &dng,
            &Location::Path("photo.dng".into()),
            &DecodeOptions::default(),
            &tight,
            Instant::now(),
        )
        .expect_err("width limit must reject oversized RAW");
        assert!(err.0.contains("width limit"), "unexpected error: {err}");

        // Extensionless DNG auto-detects as RAW.
        let auto = try_decode_raw_auto(
            &dng,
            &Location::Path("camera_blob".into()),
            &DecodeOptions::default(),
            &ResourceLimits::default(),
            Instant::now(),
        )
        .expect("extensionless DNG should auto-detect")
        .expect("DNG must be claimed by flashraw");
        assert!(matches!(auto.pixels, DynamicImage::ImageRgb16(_)));

        // Regular .tif file must NOT be hijacked by flashraw auto-detection.
        let mut tiff_bytes = Vec::new();
        let rgb = RgbImage::from_pixel(4, 4, Rgb([10, 20, 30]));
        rgb.write_to(&mut std::io::Cursor::new(&mut tiff_bytes), image::ImageFormat::Tiff)
            .expect("encode regular TIFF");
        let skipped = try_decode_raw_auto(
            &tiff_bytes,
            &Location::Path("regular.tif".into()),
            &DecodeOptions::default(),
            &ResourceLimits::default(),
            Instant::now(),
        )
        .expect("regular TIFF probe must not error");
        assert!(skipped.is_none(), ".tif files must fall through to TIFF decoder");
    }
}
