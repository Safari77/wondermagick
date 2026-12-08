//! ICC color profile assignment, conversion (via `moxcms`), and selective stripping (`+profile`).

use std::path::{Path, PathBuf};

use image::{
    DynamicImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, RgbImage, Rgba, Rgba32FImage,
    RgbaImage,
};
use moxcms::{ColorProfile, DataColorSpace, Layout, RenderingIntent, TransformOptions};
use rayon::prelude::*;

use crate::{arg_parse_err::ArgParseErr, error::MagickError, image::Image, wm_err};

// -----------------------------------------------------------------------------
// Rendering intent modifier (-intent)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProfileIntent {
    #[default]
    Perceptual,
    RelativeColorimetric,
    Saturation,
    AbsoluteColorimetric,
}

impl ProfileIntent {
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "perceptual" => Ok(Self::Perceptual),
            "relative" | "relative-colorimetric" | "relative_colorimetric" => {
                Ok(Self::RelativeColorimetric)
            }
            "saturation" => Ok(Self::Saturation),
            "absolute" | "absolute-colorimetric" | "absolute_colorimetric" => {
                Ok(Self::AbsoluteColorimetric)
            }
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported rendering intent `{other}` (expected: perceptual, relative, saturation, absolute)"
            ))),
        }
    }

    fn to_moxcms(self) -> RenderingIntent {
        match self {
            Self::Perceptual => RenderingIntent::Perceptual,
            Self::RelativeColorimetric => RenderingIntent::RelativeColorimetric,
            Self::Saturation => RenderingIntent::Saturation,
            Self::AbsoluteColorimetric => RenderingIntent::AbsoluteColorimetric,
        }
    }
}

// -----------------------------------------------------------------------------
// -profile configuration
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuiltinProfile {
    Srgb,
    DisplayP3,
    AdobeRgb,
    Bt2020,
    ProPhotoRgb,
    Gray,
}

impl BuiltinProfile {
    fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "srgb" | "srgb.icc" | "srgb.icm" => Some(Self::Srgb),
            "display-p3" | "displayp3" | "p3" => Some(Self::DisplayP3),
            "adobe-rgb" | "adobergb" | "adobe1998" => Some(Self::AdobeRgb),
            "bt2020" | "rec2020" => Some(Self::Bt2020),
            "prophoto" | "prophoto-rgb" | "prophotorgb" => Some(Self::ProPhotoRgb),
            "gray" | "sgray" | "gray-srgb" => Some(Self::Gray),
            _ => None,
        }
    }

    fn build(&self) -> Result<(ColorProfile, Vec<u8>), MagickError> {
        let mut profile = match self {
            Self::Srgb => ColorProfile::new_srgb(),
            Self::DisplayP3 => ColorProfile::new_display_p3(),
            Self::AdobeRgb => ColorProfile::new_adobe_rgb(),
            Self::Bt2020 => ColorProfile::new_bt2020(),
            Self::ProPhotoRgb => ColorProfile::new_pro_photo_rgb(),
            Self::Gray => ColorProfile::new_gray_with_gamma(2.2),
        };
        if let Some(ref mut cicp) = profile.cicp {
            cicp.matrix_coefficients = moxcms::MatrixCoefficients::Identity;
            cicp.full_range = true;
        }
        let bytes = profile
            .encode()
            .map_err(|e| wm_err!("failed to encode built-in ICC profile {:?}: {e}", self))?;
        Ok((profile, bytes))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProfileSpec {
    Builtin(BuiltinProfile),
    File(PathBuf),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileConfig {
    pub spec: ProfileSpec,
    pub intent: ProfileIntent,
}

impl ProfileConfig {
    /// Parses a profile specification: either a built-in name (`srgb`, `display-p3`,
    /// `adobe-rgb`, `bt2020`, `prophoto`, `gray`) or a path to an `.icc`/`.icm` file
    /// (with optional `icc:` / `icm:` prefix).
    pub fn parse_arg(s: &str, intent: ProfileIntent) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("profile requires a built-in name or ICC file path"));
        }

        // If an actual file exists at the exact path, prefer loading it even if its name
        // happens to match a built-in alias (e.g. a local file named `srgb.icc`).
        let direct_path = Path::new(trimmed);
        if direct_path.exists() {
            return Ok(Self { spec: ProfileSpec::File(direct_path.to_path_buf()), intent });
        }

        let stripped = trimmed
            .strip_prefix("icc:")
            .or_else(|| trimmed.strip_prefix("ICC:"))
            .or_else(|| trimmed.strip_prefix("icm:"))
            .or_else(|| trimmed.strip_prefix("ICM:"))
            .unwrap_or(trimmed);

        if let Some(builtin) = BuiltinProfile::from_name(stripped) {
            return Ok(Self { spec: ProfileSpec::Builtin(builtin), intent });
        }

        Ok(Self { spec: ProfileSpec::File(PathBuf::from(stripped)), intent })
    }
}

// -----------------------------------------------------------------------------
// +profile selective profile stripping
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StripProfileConfig {
    pub strip_icc: bool,
    pub strip_exif: bool,
    pub strip_xmp: bool,
    pub strip_cicp: bool,
}

impl StripProfileConfig {
    /// Parses ImageMagick `+profile` selectors such as `*`, `icc`, `cicp`, `exif,xmp`, or `!icc,*`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "+profile requires a profile selector (e.g. '*', 'icc', 'cicp', '!icc,*')",
            ));
        }

        let mut strip_icc = false;
        let mut strip_exif = false;
        let mut strip_xmp = false;
        let mut strip_cicp = false;
        let mut keep_icc = false;
        let mut keep_exif = false;
        let mut keep_xmp = false;
        let mut keep_cicp = false;

        for token in trimmed.split(',') {
            let tok = token.trim();
            if tok.is_empty() {
                continue;
            }
            let (negated, name) = match tok.strip_prefix('!') {
                Some(rest) => (true, rest.trim().to_ascii_lowercase()),
                None => (false, tok.to_ascii_lowercase()),
            };
            match name.as_str() {
                "*" => {
                    if negated {
                        keep_icc = true;
                        keep_exif = true;
                        keep_xmp = true;
                        keep_cicp = true;
                    } else {
                        strip_icc = true;
                        strip_exif = true;
                        strip_xmp = true;
                        strip_cicp = true;
                    }
                }
                "icc" | "icm" => {
                    if negated {
                        keep_icc = true;
                    } else {
                        strip_icc = true;
                    }
                }
                "exif" => {
                    if negated {
                        keep_exif = true;
                    } else {
                        strip_exif = true;
                    }
                }
                "xmp" => {
                    if negated {
                        keep_xmp = true;
                    } else {
                        strip_xmp = true;
                    }
                }
                "cicp" => {
                    if negated {
                        keep_cicp = true;
                    } else {
                        strip_cicp = true;
                    }
                }
                // Silently accept other ImageMagick profile names (e.g. iptc, 8bim) as no-ops
                // since wondermagick does not store those metadata blocks.
                "iptc" | "8bim" | "app1" => {}
                other => {
                    return Err(ArgParseErr::with_msg(format!(
                        "unsupported profile selector `{other}` (expected: *, icc, icm, cicp, exif, xmp)"
                    )));
                }
            }
        }

        Ok(Self {
            strip_icc: strip_icc && !keep_icc,
            strip_exif: strip_exif && !keep_exif,
            strip_xmp: strip_xmp && !keep_xmp,
            strip_cicp: strip_cicp && !keep_cicp,
        })
    }
}

pub fn strip_profile(image: &mut Image, config: &StripProfileConfig) -> Result<(), MagickError> {
    if config.strip_icc {
        image.icc = None;
    }
    if config.strip_exif {
        image.exif = None;
    }
    if config.strip_xmp {
        image.xmp = None;
    }
    if config.strip_cicp {
        image.cicp = None;
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// -profile execution
// -----------------------------------------------------------------------------

fn load_target_profile(spec: &ProfileSpec) -> Result<(ColorProfile, Vec<u8>), MagickError> {
    match spec {
        ProfileSpec::Builtin(builtin) => builtin.build(),
        ProfileSpec::File(path) => {
            let bytes = std::fs::read(path)
                .map_err(|e| wm_err!("unable to read ICC profile '{}': {e}", path.display()))?;
            let profile = ColorProfile::new_from_slice(&bytes)
                .map_err(|e| wm_err!("invalid ICC profile '{}': {e}", path.display()))?;
            Ok((profile, bytes))
        }
    }
}

fn transform_rows_u8(
    src: &[u8],
    src_stride: usize,
    dst_stride: usize,
    width: usize,
    height: usize,
    transform: &(dyn moxcms::TransformExecutor<u8> + Send + Sync),
) -> Result<Vec<u8>, MagickError> {
    let mut dst = vec![0u8; width * height * dst_stride];
    let src_row_len = width * src_stride;
    let dst_row_len = width * dst_stride;

    dst.par_chunks_exact_mut(dst_row_len).zip(src.par_chunks_exact(src_row_len)).try_for_each(
        |(d_row, s_row)| {
            transform
                .transform(s_row, d_row)
                .map_err(|e| wm_err!("ICC color transform failed: {e}"))
        },
    )?;
    Ok(dst)
}

fn transform_rows_u16(
    src: &[u16],
    src_stride: usize,
    dst_stride: usize,
    width: usize,
    height: usize,
    transform: &(dyn moxcms::TransformExecutor<u16> + Send + Sync),
) -> Result<Vec<u16>, MagickError> {
    let mut dst = vec![0u16; width * height * dst_stride];
    let src_row_len = width * src_stride;
    let dst_row_len = width * dst_stride;

    dst.par_chunks_exact_mut(dst_row_len).zip(src.par_chunks_exact(src_row_len)).try_for_each(
        |(d_row, s_row)| {
            transform
                .transform(s_row, d_row)
                .map_err(|e| wm_err!("ICC color transform failed: {e}"))
        },
    )?;
    Ok(dst)
}

fn transform_rows_f32(
    src: &[f32],
    src_stride: usize,
    dst_stride: usize,
    width: usize,
    height: usize,
    transform: &(dyn moxcms::TransformExecutor<f32> + Send + Sync),
) -> Result<Vec<f32>, MagickError> {
    let mut dst = vec![0.0f32; width * height * dst_stride];
    let src_row_len = width * src_stride;
    let dst_row_len = width * dst_stride;

    dst.par_chunks_exact_mut(dst_row_len).zip(src.par_chunks_exact(src_row_len)).try_for_each(
        |(d_row, s_row)| {
            transform
                .transform(s_row, d_row)
                .map_err(|e| wm_err!("ICC color transform failed: {e}"))
        },
    )?;
    Ok(dst)
}

fn build_transform_options(config: &ProfileConfig) -> TransformOptions {
    TransformOptions {
        rendering_intent: config.intent.to_moxcms(),
        allow_use_cicp_transfer: true,
        ..TransformOptions::default()
    }
}

/// Applies ImageMagick `-profile` semantics:
/// - If the image has no embedded ICC profile yet, assigns the target profile without altering pixels.
/// - If the image already has an embedded ICC profile, converts pixel values from the embedded
///   profile into the target profile using `moxcms` and updates `image.icc`.
pub fn apply_profile(image: &mut Image, config: &ProfileConfig) -> Result<(), MagickError> {
    let (dst_profile, dst_bytes) = load_target_profile(&config.spec)?;

    let Some(src_bytes) = image.icc.as_deref() else {
        // No embedded profile yet: assign the profile without transforming pixels.
        image.cicp = crate::cicp::detect_cicp_from_icc(&dst_bytes, false);
        image.icc = Some(dst_bytes);
        return Ok(());
    };

    // Fast path: identical ICC byte payloads need no pixel conversion.
    if src_bytes == dst_bytes.as_slice() {
        return Ok(());
    }

    let src_profile = ColorProfile::new_from_slice(src_bytes)
        .map_err(|e| wm_err!("failed to parse embedded source ICC profile: {e}"))?;

    let src_is_gray = src_profile.color_space == DataColorSpace::Gray;
    let dst_is_gray = dst_profile.color_space == DataColorSpace::Gray;

    if !matches!(src_profile.color_space, DataColorSpace::Rgb | DataColorSpace::Gray) {
        return Err(wm_err!(
            "unsupported source ICC color space {:?} (supported: RGB, Gray)",
            src_profile.color_space
        ));
    }
    if !matches!(dst_profile.color_space, DataColorSpace::Rgb | DataColorSpace::Gray) {
        return Err(wm_err!(
            "unsupported destination ICC color space {:?} (supported: RGB, Gray)",
            dst_profile.color_space
        ));
    }

    // Align pixel buffer channels with the source profile's color space when needed
    // (e.g. a grayscale image carrying an sRGB ICC profile, or RGB pixels with a Gray ICC profile).
    match (&image.pixels, src_is_gray) {
        (DynamicImage::ImageLuma8(_), false) => {
            image.pixels = DynamicImage::ImageRgb8(image.pixels.to_rgb8());
        }
        (DynamicImage::ImageLumaA8(_), false) => {
            image.pixels = DynamicImage::ImageRgba8(image.pixels.to_rgba8());
        }
        (DynamicImage::ImageLuma16(_), false) => {
            image.pixels = DynamicImage::ImageRgb16(image.pixels.to_rgb16());
        }
        (DynamicImage::ImageLumaA16(_), false) => {
            image.pixels = DynamicImage::ImageRgba16(image.pixels.to_rgba16());
        }
        (DynamicImage::ImageRgb8(_), true) => {
            image.pixels = DynamicImage::ImageLuma8(image.pixels.to_luma8());
        }
        (DynamicImage::ImageRgba8(_), true) => {
            image.pixels = DynamicImage::ImageLumaA8(image.pixels.to_luma_alpha8());
        }
        (DynamicImage::ImageRgb16(_), true) => {
            image.pixels = DynamicImage::ImageLuma16(image.pixels.to_luma16());
        }
        (DynamicImage::ImageRgba16(_), true) => {
            image.pixels = DynamicImage::ImageLumaA16(image.pixels.to_luma_alpha16());
        }
        (DynamicImage::ImageRgb32F(_), true) => {
            image.pixels = DynamicImage::ImageLuma16(image.pixels.to_luma16());
        }
        (DynamicImage::ImageRgba32F(_), true) => {
            image.pixels = DynamicImage::ImageLumaA16(image.pixels.to_luma_alpha16());
        }
        _ => {}
    }

    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        image.cicp = crate::cicp::detect_cicp_from_icc(&dst_bytes, false);
        image.icc = Some(dst_bytes);
        return Ok(());
    }

    let opts = build_transform_options(config);
    let alloc_err = || wm_err!("failed to allocate ICC-converted output buffer");
    let tx_err = |e: moxcms::CmsError| wm_err!("failed to create ICC transform: {e}");

    let converted = match (&image.pixels, dst_is_gray) {
        // 8-bit source -> RGB/RGBA or Gray/GrayAlpha destination
        (DynamicImage::ImageRgb8(buf), false) => {
            let tx = src_profile
                .create_transform_8bit(Layout::Rgb, &dst_profile, Layout::Rgb, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u8(buf.as_raw(), 3, 3, width, height, tx.as_ref())?;
            DynamicImage::ImageRgb8(
                RgbImage::from_raw(width as u32, height as u32, raw).ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageRgb8(buf), true) => {
            let tx = src_profile
                .create_transform_8bit(Layout::Rgb, &dst_profile, Layout::Gray, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u8(buf.as_raw(), 3, 1, width, height, tx.as_ref())?;
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageRgba8(buf), false) => {
            let tx = src_profile
                .create_transform_8bit(Layout::Rgba, &dst_profile, Layout::Rgba, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u8(buf.as_raw(), 4, 4, width, height, tx.as_ref())?;
            DynamicImage::ImageRgba8(
                RgbaImage::from_raw(width as u32, height as u32, raw).ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageRgba8(buf), true) => {
            let tx = src_profile
                .create_transform_8bit(Layout::Rgba, &dst_profile, Layout::GrayAlpha, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u8(buf.as_raw(), 4, 2, width, height, tx.as_ref())?;
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageLuma8(buf), true) => {
            let tx = src_profile
                .create_transform_8bit(Layout::Gray, &dst_profile, Layout::Gray, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u8(buf.as_raw(), 1, 1, width, height, tx.as_ref())?;
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageLuma8(buf), false) => {
            let tx = src_profile
                .create_transform_8bit(Layout::Gray, &dst_profile, Layout::Rgb, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u8(buf.as_raw(), 1, 3, width, height, tx.as_ref())?;
            DynamicImage::ImageRgb8(
                RgbImage::from_raw(width as u32, height as u32, raw).ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageLumaA8(buf), true) => {
            let tx = src_profile
                .create_transform_8bit(Layout::GrayAlpha, &dst_profile, Layout::GrayAlpha, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u8(buf.as_raw(), 2, 2, width, height, tx.as_ref())?;
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageLumaA8(buf), false) => {
            let tx = src_profile
                .create_transform_8bit(Layout::GrayAlpha, &dst_profile, Layout::Rgba, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u8(buf.as_raw(), 2, 4, width, height, tx.as_ref())?;
            DynamicImage::ImageRgba8(
                RgbaImage::from_raw(width as u32, height as u32, raw).ok_or_else(alloc_err)?,
            )
        }

        // 16-bit source -> RGB/RGBA or Gray/GrayAlpha destination
        (DynamicImage::ImageRgb16(buf), false) => {
            let tx = src_profile
                .create_transform_16bit(Layout::Rgb, &dst_profile, Layout::Rgb, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u16(buf.as_raw(), 3, 3, width, height, tx.as_ref())?;
            DynamicImage::ImageRgb16(
                ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageRgb16(buf), true) => {
            let tx = src_profile
                .create_transform_16bit(Layout::Rgb, &dst_profile, Layout::Gray, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u16(buf.as_raw(), 3, 1, width, height, tx.as_ref())?;
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageRgba16(buf), false) => {
            let tx = src_profile
                .create_transform_16bit(Layout::Rgba, &dst_profile, Layout::Rgba, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u16(buf.as_raw(), 4, 4, width, height, tx.as_ref())?;
            DynamicImage::ImageRgba16(
                ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageRgba16(buf), true) => {
            let tx = src_profile
                .create_transform_16bit(Layout::Rgba, &dst_profile, Layout::GrayAlpha, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u16(buf.as_raw(), 4, 2, width, height, tx.as_ref())?;
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageLuma16(buf), true) => {
            let tx = src_profile
                .create_transform_16bit(Layout::Gray, &dst_profile, Layout::Gray, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u16(buf.as_raw(), 1, 1, width, height, tx.as_ref())?;
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageLuma16(buf), false) => {
            let tx = src_profile
                .create_transform_16bit(Layout::Gray, &dst_profile, Layout::Rgb, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u16(buf.as_raw(), 1, 3, width, height, tx.as_ref())?;
            DynamicImage::ImageRgb16(
                ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageLumaA16(buf), true) => {
            let tx = src_profile
                .create_transform_16bit(Layout::GrayAlpha, &dst_profile, Layout::GrayAlpha, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u16(buf.as_raw(), 2, 2, width, height, tx.as_ref())?;
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageLumaA16(buf), false) => {
            let tx = src_profile
                .create_transform_16bit(Layout::GrayAlpha, &dst_profile, Layout::Rgba, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_u16(buf.as_raw(), 2, 4, width, height, tx.as_ref())?;
            DynamicImage::ImageRgba16(
                ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }

        // 32-bit float source
        (DynamicImage::ImageRgb32F(buf), false) => {
            let tx = src_profile
                .create_transform_f32(Layout::Rgb, &dst_profile, Layout::Rgb, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_f32(buf.as_raw(), 3, 3, width, height, tx.as_ref())?;
            DynamicImage::ImageRgb32F(
                Rgb32FImage::from_raw(width as u32, height as u32, raw).ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageRgb32F(buf), true) => {
            let tx = src_profile
                .create_transform_f32(Layout::Rgb, &dst_profile, Layout::Gray, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_f32(buf.as_raw(), 3, 1, width, height, tx.as_ref())?;
            let raw16: Vec<u16> =
                raw.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw16)
                    .ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageRgba32F(buf), false) => {
            let tx = src_profile
                .create_transform_f32(Layout::Rgba, &dst_profile, Layout::Rgba, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_f32(buf.as_raw(), 4, 4, width, height, tx.as_ref())?;
            DynamicImage::ImageRgba32F(
                Rgba32FImage::from_raw(width as u32, height as u32, raw).ok_or_else(alloc_err)?,
            )
        }
        (DynamicImage::ImageRgba32F(buf), true) => {
            let tx = src_profile
                .create_transform_f32(Layout::Rgba, &dst_profile, Layout::GrayAlpha, opts)
                .map_err(tx_err)?;
            let raw = transform_rows_f32(buf.as_raw(), 4, 2, width, height, tx.as_ref())?;
            let raw16: Vec<u16> =
                raw.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw16)
                    .ok_or_else(alloc_err)?,
            )
        }

        _ => {
            let rgba = image.pixels.to_rgba8();
            image.pixels = DynamicImage::ImageRgba8(rgba);
            return apply_profile(image, config);
        }
    };

    image.pixels = converted;
    image.cicp = crate::cicp::detect_cicp_from_icc(&dst_bytes, false);
    image.icc = Some(dst_bytes);
    image.set_color_type_from_pixels();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::InputProperties;
    use image::ExtendedColorType;

    fn make_rgb_image(rgb: [u8; 3]) -> Image {
        let mut buf = RgbImage::new(2, 2);
        for px in buf.pixels_mut() {
            *px = Rgb(rgb);
        }
        Image {
            format: None,
            exif: Some(vec![1, 2, 3]),
            xmp: Some(vec![4, 5, 6]),
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgb8(buf),
            properties: InputProperties {
                filename: "test.png".into(),
                color_type: ExtendedColorType::Rgb8,
            },
            animation: Default::default(),
        }
    }

    #[test]
    fn assign_then_convert_display_p3_to_srgb() {
        let mut img = make_rgb_image([220, 40, 20]);
        let assign_p3 = ProfileConfig::parse_arg("display-p3", ProfileIntent::Perceptual).unwrap();
        apply_profile(&mut img, &assign_p3).unwrap();
        assert!(img.icc.is_some());
        // Assignment must not alter pixels.
        assert_eq!(img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0, [220, 40, 20]);

        let to_srgb =
            ProfileConfig::parse_arg("srgb", ProfileIntent::RelativeColorimetric).unwrap();
        apply_profile(&mut img, &to_srgb).unwrap();
        let converted = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        // Display P3 red is more saturated than sRGB red, so converting to sRGB boosts R.
        assert_ne!(converted, [220, 40, 20]);
        assert!(converted[0] > 220, "expected P3 red to map brighter in sRGB R, got {converted:?}");
    }

    #[test]
    fn convert_rgb_to_gray_and_back_to_srgb() {
        let mut img = make_rgb_image([200, 100, 50]);
        let assign_srgb = ProfileConfig::parse_arg("srgb", ProfileIntent::Perceptual).unwrap();
        apply_profile(&mut img, &assign_srgb).unwrap();

        let to_gray = ProfileConfig::parse_arg("gray", ProfileIntent::Perceptual).unwrap();
        apply_profile(&mut img, &to_gray).unwrap();

        assert!(img.pixels.as_luma8().is_some());
        assert_eq!(img.properties.color_type, ExtendedColorType::L8);

        apply_profile(&mut img, &assign_srgb).unwrap();
        assert!(img.pixels.as_rgb8().is_some());
        assert_eq!(img.properties.color_type, ExtendedColorType::Rgb8);
        let px = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        assert_eq!(px[0], px[1]);
        assert_eq!(px[1], px[2]);
    }

    #[test]
    fn convert_rgba16_preserves_alpha_and_bit_depth() {
        let mut buf = ImageBuffer::<Rgba<u16>, Vec<u16>>::new(2, 2);
        for px in buf.pixels_mut() {
            *px = Rgba([50000, 12000, 8000, 32768]);
        }
        let mut img = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgba16(buf),
            properties: InputProperties {
                filename: "test16.png".into(),
                color_type: ExtendedColorType::Rgba16,
            },
            animation: Default::default(),
        };
        let assign_adobe =
            ProfileConfig::parse_arg("adobe-rgb", ProfileIntent::Perceptual).unwrap();
        apply_profile(&mut img, &assign_adobe).unwrap();

        let to_srgb = ProfileConfig::parse_arg("srgb", ProfileIntent::Perceptual).unwrap();
        apply_profile(&mut img, &to_srgb).unwrap();

        let out = img.pixels.as_rgba16().unwrap().get_pixel(0, 0).0;
        assert_eq!(out[3], 32768, "alpha channel must be preserved during ICC conversion");
        assert_ne!(out[..3], [50000, 12000, 8000]);
    }

    #[test]
    fn strip_profile_selectors() {
        let mut img = make_rgb_image([10, 20, 30]);
        img.icc = Some(vec![9, 9, 9]);

        let keep_only_icc = StripProfileConfig::parse_arg("!icc,*").unwrap();
        strip_profile(&mut img, &keep_only_icc).unwrap();
        assert!(img.icc.is_some());
        assert!(img.exif.is_none());
        assert!(img.xmp.is_none());

        let drop_icc = StripProfileConfig::parse_arg("icc").unwrap();
        strip_profile(&mut img, &drop_icc).unwrap();
        assert!(img.icc.is_none());
    }

    #[test]
    fn load_icc_profile_from_file() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let srgb_bytes = ColorProfile::new_srgb().encode().unwrap();
        std::fs::write(tmp.path(), &srgb_bytes).unwrap();

        let mut img = make_rgb_image([180, 60, 40]);
        let assign_p3 = ProfileConfig::parse_arg("display-p3", ProfileIntent::Perceptual).unwrap();
        apply_profile(&mut img, &assign_p3).unwrap();

        let file_cfg =
            ProfileConfig::parse_arg(tmp.path().to_str().unwrap(), ProfileIntent::Perceptual)
                .unwrap();
        apply_profile(&mut img, &file_cfg).unwrap();
        assert_eq!(img.icc.as_deref(), Some(srgb_bytes.as_slice()));
    }

    #[test]
    fn intent_and_invalid_profile_errors() {
        assert_eq!(
            ProfileIntent::parse_arg("relative-colorimetric").unwrap(),
            ProfileIntent::RelativeColorimetric
        );
        assert_eq!(
            ProfileIntent::parse_arg("absolute").unwrap(),
            ProfileIntent::AbsoluteColorimetric
        );
        assert!(ProfileIntent::parse_arg("bogus").is_err());

        let mut img = make_rgb_image([10, 20, 30]);
        let missing =
            ProfileConfig::parse_arg("/nonexistent/path/missing.icc", ProfileIntent::Perceptual)
                .unwrap();
        assert!(apply_profile(&mut img, &missing).is_err());
    }
}
