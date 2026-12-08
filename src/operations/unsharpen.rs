//! Image sharpening (`-unsharpen`, `-smart-sharpen`) and High-Pass filtering (`-high-pass`).

use image::{DynamicImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, Rgba, Rgba32FImage};
use oklab::Oklab;
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr,
    arg_parsers::UnsharpenGeometry,
    error::MagickError,
    image::Image,
    operations::{
        blur::gaussian_blur_plane_f32,
        pixel_format::{
            extract_rgb_f32, oklab_to_srgb_gamut_mapped, srgb_to_oklab_f32, write_rgb_f32,
        },
    },
    wm_err,
};

/// Unsharp mask preserving native pixel format and bit depth (8-bit, 16-bit, 32-bit float).
pub fn unsharpen(image: &mut Image, geom: &UnsharpenGeometry) -> Result<(), MagickError> {
    if !geom.sigma.is_finite() || geom.sigma <= 0.0 {
        return Ok(());
    }
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }

    let threshold_norm = (geom.threshold.max(0) as f32) / 255.0;
    let sigma = geom.sigma;
    let alloc_err = || wm_err!("failed to allocate unsharpened image buffer");

    let sharpen_plane = |plane: &[f32]| -> Vec<f32> {
        let blurred = gaussian_blur_plane_f32(plane, width, height, sigma);
        plane
            .par_iter()
            .zip(blurred.par_iter())
            .map(|(&orig, &blur)| {
                let diff = orig - blur;
                if diff.abs() >= threshold_norm { orig + diff } else { orig }
            })
            .collect()
    };

    let sharpen_interleaved = |raw: &[f32], channels: usize, color_channels: usize| -> Vec<f32> {
        let n = width * height;
        let mut out = raw.to_vec();
        let sharpened: Vec<Vec<f32>> = (0..color_channels)
            .into_par_iter()
            .map(|ch| {
                let mut plane = Vec::with_capacity(n);
                for i in 0..n {
                    plane.push(raw[i * channels + ch]);
                }
                sharpen_plane(&plane)
            })
            .collect();
        out.par_chunks_exact_mut(channels).enumerate().for_each(|(i, px)| {
            for (ch, plane) in sharpened.iter().enumerate() {
                px[ch] = plane[i];
            }
        });
        out
    };

    let next = match &image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = sharpen_plane(&src);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = sharpen_interleaved(&src, 2, 1);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = sharpen_interleaved(&src, 3, 3);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageRgb8(
                ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = sharpen_interleaved(&src, 4, 3);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageRgba8(
                ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLuma16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = sharpen_plane(&src);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = sharpen_interleaved(&src, 2, 1);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = sharpen_interleaved(&src, 3, 3);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageRgb16(
                ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = sharpen_interleaved(&src, 4, 3);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageRgba16(
                ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb32F(buf) => {
            let out = sharpen_interleaved(buf.as_raw(), 3, 3);
            DynamicImage::ImageRgb32F(
                Rgb32FImage::from_raw(width as u32, height as u32, out).ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba32F(buf) => {
            let out = sharpen_interleaved(buf.as_raw(), 4, 3);
            DynamicImage::ImageRgba32F(
                Rgba32FImage::from_raw(width as u32, height as u32, out).ok_or_else(alloc_err)?,
            )
        }
        _ => image.pixels.unsharpen(geom.sigma, geom.threshold),
    };

    image.pixels = next;
    image.set_color_type_from_pixels();
    Ok(())
}

// -----------------------------------------------------------------------------
// Shared parsing & math helpers for smart sharpening and high-pass filtering
// -----------------------------------------------------------------------------

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom <= 1e-7 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn parse_unit_or_pct_f32(val: &str, lo: f32, hi: f32, label: &str) -> Result<f32, ArgParseErr> {
    let trimmed = val.trim();
    let parsed = if let Some(pct) = trimmed.strip_suffix('%') {
        let p: f32 = pct
            .trim()
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid {label} `{val}`")))?;
        p / 100.0
    } else {
        trimmed
            .parse::<f32>()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid {label} `{val}`")))?
    };
    if !parsed.is_finite() || parsed < lo || parsed > hi {
        return Err(ArgParseErr::with_msg(format!(
            "{label} must be in {lo}..={hi} (or {}%..={}%), got `{val}`",
            lo * 100.0,
            hi * 100.0
        )));
    }
    Ok(parsed)
}

fn parse_range_f32(val: &str, lo: f32, hi: f32, label: &str) -> Result<f32, ArgParseErr> {
    let trimmed = val.trim().trim_end_matches('%');
    let parsed: f32 =
        trimmed.parse().map_err(|_| ArgParseErr::with_msg(format!("invalid {label} `{val}`")))?;
    if !parsed.is_finite() || parsed < lo || parsed > hi {
        return Err(ArgParseErr::with_msg(format!("{label} must be in {lo}..={hi}, got `{val}`")));
    }
    Ok(parsed)
}

fn parse_bool(val: &str, label: &str) -> Result<bool, ArgParseErr> {
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(ArgParseErr::with_msg(format!(
            "invalid boolean `{val}` for {label} (expected true/false)"
        ))),
    }
}

/// Computes normalized 3x3 Sobel gradient magnitude on a single `f32` plane.
fn sobel_gradient_magnitude_plane(src: &[f32], width: usize, height: usize) -> Vec<f32> {
    let mut grad = vec![0.0f32; width * height];
    let max_x = width - 1;
    let max_y = height - 1;

    grad.par_chunks_exact_mut(width).enumerate().for_each(|(y, out_row)| {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(max_y);
        let row_top = &src[ym1 * width..(ym1 + 1) * width];
        let row_mid = &src[y * width..(y + 1) * width];
        let row_bot = &src[yp1 * width..(yp1 + 1) * width];

        for (x, out) in out_row.iter_mut().enumerate() {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(max_x);

            let gx = (-row_top[xm1] + row_top[xp1] - 2.0 * row_mid[xm1] + 2.0 * row_mid[xp1]
                - row_bot[xm1]
                + row_bot[xp1])
                * 0.25;
            let gy = (-row_top[xm1] - 2.0 * row_top[x] - row_top[xp1]
                + row_bot[xm1]
                + 2.0 * row_bot[x]
                + row_bot[xp1])
                * 0.25;
            *out = gx.hypot(gy);
        }
    });

    grad
}

/// Builds a smooth `[0, 1]` Sobel edge mask from an Oklab `L` plane so sharpening targets
/// structural edges while protecting smooth regions (sky, skin, bokeh) from noise amplification.
fn compute_edge_mask(
    l_plane: &[f32],
    width: usize,
    height: usize,
    radius: f32,
    mask_pct: f32,
) -> Vec<f32> {
    let m = (mask_pct / 100.0).clamp(0.0, 1.0);
    if m <= 0.0 {
        return vec![1.0; width * height];
    }

    // Pre-smooth before Sobel so single-pixel sensor noise does not trigger the edge mask.
    let sigma_pre = (radius * 0.75).clamp(0.8, 2.5);
    let l_pre = gaussian_blur_plane_f32(l_plane, width, height, sigma_pre);
    let grad = sobel_gradient_magnitude_plane(&l_pre, width, height);

    // Feather/dilate the gradient map so the mask covers both sides of the sharpening halo cleanly.
    let sigma_mask = (radius * 1.25).clamp(1.0, 4.0);
    let grad_smooth = gaussian_blur_plane_f32(&grad, width, height, sigma_mask);

    let m_enable = (m * 10.0).min(1.0);
    let low = 0.008 + 0.14 * m * m;
    let high = low + 0.025 + 0.075 * m;

    grad_smooth
        .par_iter()
        .map(|&g| {
            let edge = smoothstep(low, high, g);
            1.0 - m_enable * (1.0 - edge)
        })
        .collect()
}

// -----------------------------------------------------------------------------
// -smart-sharpen: Edge-Masked Oklab-L Luminance Sharpening
// -----------------------------------------------------------------------------

/// Configuration for edge-masked Oklab-L luminance sharpening (`-smart-sharpen`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmartSharpenConfig {
    /// Sharpening strength multiplier in `[0.0, 5.0]` (default `1.0`, i.e., `100%`).
    pub amount: f32,
    /// Gaussian blur sigma in pixels in `[0.1, 50.0]` (default `1.2`).
    pub radius: f32,
    /// Edge mask strength in `[0.0, 100.0]` (`0` = sharpen everywhere, `100` = strong edges only;
    /// default `40.0`).
    pub mask: f32,
    /// Soft noise floor on `|L - blur(L)|` in `[0.0, 1.0]` (default `0.0`).
    pub threshold: f32,
    /// When true, outputs the grayscale edge mask instead of the sharpened image.
    pub preview_mask: bool,
}

impl Default for SmartSharpenConfig {
    fn default() -> Self {
        Self { amount: 1.0, radius: 1.2, mask: 40.0, threshold: 0.0, preview_mask: false }
    }
}

impl SmartSharpenConfig {
    /// Parses `'default'`, a positional amount (`1.2` or `120%`), or comma-separated options:
    /// `[amount=0..5|0..500%][,radius=0.1..50][,mask=0..100][,threshold=0..1|0..100%][,preview=mask]`.
    ///
    /// # Errors
    /// Returns [`ArgParseErr`] if any parameter is malformed or out of range.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "smart-sharpen requires a value (e.g. `default`, `1.2`, or `amount=1.2,radius=1.2,mask=50`)",
            ));
        }
        if trimmed.eq_ignore_ascii_case("default") {
            return Ok(Self::default());
        }

        let mut cfg = Self::default();
        let mut amount_set = false;

        for token in trimmed.split(',') {
            let tok = token.trim();
            if tok.is_empty() {
                continue;
            }
            if let Some((raw_key, raw_val)) = tok.split_once('=') {
                let key = raw_key.trim().to_ascii_lowercase().replace('-', "_");
                let val = raw_val.trim();
                match key.as_str() {
                    "amount" | "strength" | "gain" => {
                        cfg.amount = parse_unit_or_pct_f32(val, 0.0, 5.0, "smart-sharpen amount")?;
                        amount_set = true;
                    }
                    "radius" | "sigma" => {
                        cfg.radius = parse_range_f32(val, 0.1, 50.0, "smart-sharpen radius")?;
                    }
                    "mask" | "masking" | "edge_mask" => {
                        cfg.mask = parse_range_f32(val, 0.0, 100.0, "smart-sharpen mask")?;
                    }
                    "threshold" | "thresh" => {
                        cfg.threshold =
                            parse_unit_or_pct_f32(val, 0.0, 1.0, "smart-sharpen threshold")?;
                    }
                    "preview" | "debug" => match val.to_ascii_lowercase().as_str() {
                        "mask" | "edges" | "edge" => cfg.preview_mask = true,
                        "none" | "off" | "false" => cfg.preview_mask = false,
                        _ => {
                            return Err(ArgParseErr::with_msg(format!(
                                "invalid smart-sharpen preview `{val}` (expected mask or none)"
                            )));
                        }
                    },
                    "preview_mask" | "mask_preview" => {
                        cfg.preview_mask = parse_bool(val, "smart-sharpen preview_mask")?;
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown smart-sharpen option `{raw_key}` (expected amount, radius, mask, threshold, preview=mask)"
                        )));
                    }
                }
            } else {
                let lower = tok.to_ascii_lowercase();
                if matches!(lower.as_str(), "mask-preview" | "mask_preview" | "preview-mask") {
                    cfg.preview_mask = true;
                } else if !amount_set {
                    cfg.amount = parse_unit_or_pct_f32(tok, 0.0, 5.0, "smart-sharpen amount")?;
                    amount_set = true;
                } else {
                    return Err(ArgParseErr::with_msg(format!(
                        "unexpected smart-sharpen token `{tok}` (use key=value such as radius=1.5,mask=60)"
                    )));
                }
            }
        }

        Ok(cfg)
    }
}

/// Applies edge-masked Oklab-L luminance sharpening (`-smart-sharpen`), preserving native bit
/// depth (8-bit, 16-bit, 32-bit float), alpha, and chroma without RGB color fringing.
pub fn smart_sharpen(image: &mut Image, config: &SmartSharpenConfig) -> Result<(), MagickError> {
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }
    if !config.preview_mask && (config.amount <= 0.0 || config.radius <= 0.0) {
        return Ok(());
    }

    let rgb = extract_rgb_f32(&image.pixels);
    let labs: Vec<Oklab> = rgb.par_iter().map(|&c| srgb_to_oklab_f32(c)).collect();
    let l_plane: Vec<f32> = labs.par_iter().map(|lab| lab.l).collect();

    if config.preview_mask {
        let mask = compute_edge_mask(&l_plane, width, height, config.radius, config.mask);
        let out_rgb: Vec<[f32; 3]> = mask.par_iter().map(|&w| [w, w, w]).collect();
        write_rgb_f32(image, &out_rgb);
        return Ok(());
    }

    let l_blur = gaussian_blur_plane_f32(&l_plane, width, height, config.radius);
    let edge_mask = if config.mask > 0.0 {
        Some(compute_edge_mask(&l_plane, width, height, config.radius, config.mask))
    } else {
        None
    };

    let amount = config.amount;
    let threshold = config.threshold;
    let out_rgb: Vec<[f32; 3]> = rgb
        .par_iter()
        .enumerate()
        .map(|(i, &orig_rgb)| {
            let weight = edge_mask.as_ref().map_or(1.0, |m| m[i]);
            if weight <= 1e-6 {
                return orig_rgb;
            }
            let detail = l_plane[i] - l_blur[i];
            let abs_d = detail.abs();
            let gated_detail = if threshold > 0.0 {
                if abs_d <= threshold {
                    0.0
                } else {
                    let t = ((abs_d - threshold) / (threshold * 0.5 + 1e-4)).min(1.0);
                    detail * t * t * (3.0 - 2.0 * t)
                }
            } else {
                detail
            };

            let delta = amount * weight * gated_detail;
            if delta.abs() <= 1e-7 {
                return orig_rgb;
            }

            let lab = labs[i];
            let l_new = (lab.l + delta).clamp(0.0, 1.0);
            oklab_to_srgb_gamut_mapped(Oklab { l: l_new, a: lab.a, b: lab.b })
        })
        .collect();

    write_rgb_f32(image, &out_rgb);
    Ok(())
}

// -----------------------------------------------------------------------------
// -high-pass: High-Pass Filter (centered at neutral 50% gray for blend-mode sharpening)
// -----------------------------------------------------------------------------

/// Configuration for the High-Pass filter (`-high-pass`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HighPassConfig {
    /// Gaussian blur sigma in pixels in `[0.1, 200.0]` (default `3.0`).
    pub radius: f32,
    /// Detail gain multiplier in `[0.0, 5.0]` (default `1.0`).
    pub gain: f32,
    /// When true, extracts Oklab-L high-pass detail into neutral grayscale `[h, h, h]` to prevent
    /// color fringing when composited with Overlay, SoftLight, or LinearLight.
    pub monochrome: bool,
}

impl Default for HighPassConfig {
    fn default() -> Self {
        Self { radius: 3.0, gain: 1.0, monochrome: false }
    }
}

impl HighPassConfig {
    /// Parses `'default'`, a positional radius (`3.0`), or comma-separated options:
    /// `[radius=0.1..200][,gain=0..5|0..500%][,monochrome|luma|mode=luma|rgb]`.
    ///
    /// # Errors
    /// Returns [`ArgParseErr`] if any parameter is malformed or out of range.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "high-pass requires a radius or option (e.g. `3.0`, `default`, or `radius=3.0,luma`)",
            ));
        }
        if trimmed.eq_ignore_ascii_case("default") {
            return Ok(Self::default());
        }

        let mut cfg = Self::default();
        let mut radius_set = false;

        for token in trimmed.split(',') {
            let tok = token.trim();
            if tok.is_empty() {
                continue;
            }
            if let Some((raw_key, raw_val)) = tok.split_once('=') {
                let key = raw_key.trim().to_ascii_lowercase().replace('-', "_");
                let val = raw_val.trim();
                match key.as_str() {
                    "radius" | "sigma" => {
                        cfg.radius = parse_range_f32(val, 0.1, 200.0, "high-pass radius")?;
                        radius_set = true;
                    }
                    "gain" | "strength" | "amount" | "contrast" => {
                        cfg.gain = parse_unit_or_pct_f32(val, 0.0, 5.0, "high-pass gain")?;
                    }
                    "monochrome" | "luma" | "gray" => {
                        cfg.monochrome = parse_bool(val, "high-pass monochrome")?;
                    }
                    "mode" => match val.to_ascii_lowercase().as_str() {
                        "luma" | "luminance" | "monochrome" | "mono" | "gray" => {
                            cfg.monochrome = true;
                        }
                        "rgb" | "color" => cfg.monochrome = false,
                        _ => {
                            return Err(ArgParseErr::with_msg(format!(
                                "invalid high-pass mode `{val}` (expected rgb or luma)"
                            )));
                        }
                    },
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown high-pass option `{raw_key}` (expected radius, gain, monochrome/luma, mode)"
                        )));
                    }
                }
            } else {
                match tok.to_ascii_lowercase().as_str() {
                    "monochrome" | "mono" | "luma" | "luminance" | "gray" => {
                        cfg.monochrome = true;
                    }
                    "rgb" | "color" => {
                        cfg.monochrome = false;
                    }
                    _ if !radius_set => {
                        cfg.radius = parse_range_f32(tok, 0.1, 200.0, "high-pass radius")?;
                        radius_set = true;
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unexpected high-pass token `{tok}` (use key=value such as radius=3.0,gain=1.0,luma)"
                        )));
                    }
                }
            }
        }

        Ok(cfg)
    }
}

/// Applies a neutral-50%-gray-centered High-Pass filter (`-high-pass`), designed to pair with
/// `-compose overlay`, `-compose soft-light`, or `-compose linear-light` while preserving native
/// bit depth (8-bit, 16-bit, 32-bit float) and alpha.
pub fn high_pass(image: &mut Image, config: &HighPassConfig) -> Result<(), MagickError> {
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }

    let rgb = extract_rgb_f32(&image.pixels);
    let n = width * height;
    let gain = config.gain;
    let radius = config.radius;

    let is_grayscale = matches!(
        image.pixels,
        DynamicImage::ImageLuma8(_)
            | DynamicImage::ImageLumaA8(_)
            | DynamicImage::ImageLuma16(_)
            | DynamicImage::ImageLumaA16(_)
    );

    let out_rgb: Vec<[f32; 3]> = if config.monochrome {
        let l_plane: Vec<f32> = rgb.par_iter().map(|&c| srgb_to_oklab_f32(c).l).collect();
        let l_blur = gaussian_blur_plane_f32(&l_plane, width, height, radius);
        l_plane
            .par_iter()
            .zip(l_blur.par_iter())
            .map(|(&orig, &blur)| {
                let h = (0.5 + gain * (orig - blur)).clamp(0.0, 1.0);
                [h, h, h]
            })
            .collect()
    } else if is_grayscale {
        let plane: Vec<f32> = rgb.par_iter().map(|&c| c[0]).collect();
        let blurred = gaussian_blur_plane_f32(&plane, width, height, radius);
        plane
            .par_iter()
            .zip(blurred.par_iter())
            .map(|(&orig, &blur)| {
                let h = (0.5 + gain * (orig - blur)).clamp(0.0, 1.0);
                [h, h, h]
            })
            .collect()
    } else {
        let planes: Vec<Vec<f32>> = (0..3)
            .into_par_iter()
            .map(|ch| {
                let mut plane = Vec::with_capacity(n);
                for px in &rgb {
                    plane.push(px[ch]);
                }
                let blurred = gaussian_blur_plane_f32(&plane, width, height, radius);
                plane
                    .into_par_iter()
                    .zip(blurred.into_par_iter())
                    .map(|(orig, blur)| (0.5 + gain * (orig - blur)).clamp(0.0, 1.0))
                    .collect()
            })
            .collect();

        (0..n).into_par_iter().map(|i| [planes[0][i], planes[1][i], planes[2][i]]).collect()
    };

    write_rgb_f32(image, &out_rgb);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::InputProperties;
    use image::{ExtendedColorType, RgbImage};

    fn make_rgb8(buf: RgbImage) -> Image {
        Image {
            format: None,
            exif: None,
            xmp: None,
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
    fn parse_smart_sharpen_and_high_pass_configs() {
        let def_ss = SmartSharpenConfig::parse_arg("default").unwrap();
        assert_eq!(def_ss, SmartSharpenConfig::default());

        let ss =
            SmartSharpenConfig::parse_arg("amount=150%,radius=1.8,mask=65,threshold=2%").unwrap();
        assert!((ss.amount - 1.5).abs() < 1e-6);
        assert!((ss.radius - 1.8).abs() < 1e-6);
        assert!((ss.mask - 65.0).abs() < 1e-6);
        assert!((ss.threshold - 0.02).abs() < 1e-6);
        assert!(!ss.preview_mask);

        let ss_pos = SmartSharpenConfig::parse_arg("2.0,mask=80,preview=mask").unwrap();
        assert!((ss_pos.amount - 2.0).abs() < 1e-6);
        assert!((ss_pos.mask - 80.0).abs() < 1e-6);
        assert!(ss_pos.preview_mask);

        assert!(SmartSharpenConfig::parse_arg("").is_err());
        assert!(SmartSharpenConfig::parse_arg("amount=99").is_err());
        assert!(SmartSharpenConfig::parse_arg("radius=0").is_err());
        assert!(SmartSharpenConfig::parse_arg("mask=150").is_err());

        let def_hp = HighPassConfig::parse_arg("default").unwrap();
        assert_eq!(def_hp, HighPassConfig::default());

        let hp = HighPassConfig::parse_arg("4.5,gain=150%,luma").unwrap();
        assert!((hp.radius - 4.5).abs() < 1e-6);
        assert!((hp.gain - 1.5).abs() < 1e-6);
        assert!(hp.monochrome);

        let hp_kv = HighPassConfig::parse_arg("radius=2.5,mode=rgb").unwrap();
        assert!((hp_kv.radius - 2.5).abs() < 1e-6);
        assert!(!hp_kv.monochrome);

        assert!(HighPassConfig::parse_arg("").is_err());
        assert!(HighPassConfig::parse_arg("radius=0").is_err());
    }

    #[test]
    fn smart_sharpen_sharpens_edges_while_masking_smooth_noise() {
        // Left half: smooth sky with tiny +/-2/255 ripple noise; right half: crisp step edge at x=48.
        let (w, h) = (64u32, 32u32);
        let mut buf = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                if x < 32 {
                    let jitter: i16 = if (x + y).is_multiple_of(2) { 2 } else { -2 };
                    let v = (140i16 + jitter) as u8;
                    buf.put_pixel(x, y, Rgb([v, v, 210]));
                } else if x < 48 {
                    buf.put_pixel(x, y, Rgb([40, 40, 40]));
                } else {
                    buf.put_pixel(x, y, Rgb([210, 210, 210]));
                }
            }
        }
        let orig = buf.clone();
        let mut img = make_rgb8(buf);

        let cfg = SmartSharpenConfig {
            amount: 1.5,
            radius: 1.5,
            mask: 60.0,
            threshold: 0.0,
            preview_mask: false,
        };
        smart_sharpen(&mut img, &cfg).unwrap();
        let out = img.pixels.as_rgb8().unwrap();

        // Smooth noisy sky interior (x=4..24) must remain essentially unchanged by edge masking.
        let mut max_sky_diff = 0u8;
        for y in 4..28 {
            for x in 4..24 {
                let a = orig.get_pixel(x, y).0;
                let b = out.get_pixel(x, y).0;
                for c in 0..3 {
                    max_sky_diff = max_sky_diff.max(a[c].abs_diff(b[c]));
                }
            }
        }
        assert!(
            max_sky_diff <= 1,
            "edge mask should protect smooth noisy sky, got max diff {max_sky_diff}"
        );

        // Edge pixels at x=47 (dark side) and x=48 (bright side) must have increased local contrast.
        let dark_side = out.get_pixel(47, 16).0[0];
        let bright_side = out.get_pixel(48, 16).0[0];
        assert!(dark_side < 40, "expected dark side of edge to darken, got {dark_side}");
        assert!(bright_side > 210, "expected bright side of edge to brighten, got {bright_side}");
    }

    #[test]
    fn smart_sharpen_preserves_hue_without_color_fringing() {
        // Vertical luminance step inside a saturated orange/teal chromatic image.
        let (w, h) = (32u32, 16u32);
        let mut buf = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                if x < 16 {
                    buf.put_pixel(x, y, Rgb([110, 55, 25]));
                } else {
                    buf.put_pixel(x, y, Rgb([220, 120, 65]));
                }
            }
        }
        let mut img = make_rgb8(buf);
        let cfg = SmartSharpenConfig {
            amount: 1.5,
            radius: 1.2,
            mask: 0.0,
            threshold: 0.0,
            preview_mask: false,
        };
        smart_sharpen(&mut img, &cfg).unwrap();
        let out = img.pixels.as_rgb8().unwrap();

        // Check that Oklab hue angle on the sharpened edge stays tightly aligned with the base hue.
        let base_lab = srgb_to_oklab_f32([220.0 / 255.0, 120.0 / 255.0, 65.0 / 255.0]);
        let base_hue = base_lab.b.atan2(base_lab.a);
        let edge_px = out.get_pixel(16, 8).0;
        let edge_lab = srgb_to_oklab_f32([
            f32::from(edge_px[0]) / 255.0,
            f32::from(edge_px[1]) / 255.0,
            f32::from(edge_px[2]) / 255.0,
        ]);
        let edge_hue = edge_lab.b.atan2(edge_lab.a);
        assert!(edge_lab.l > base_lab.l, "expected bright edge side to gain Oklab L");
        assert!(
            (edge_hue - base_hue).abs() < 0.05,
            "Oklab-L sharpening should not shift hue: {edge_hue} vs {base_hue}"
        );
    }

    #[test]
    fn smart_sharpen_preview_mask_highlights_edges_only() {
        let (w, h) = (48u32, 24u32);
        let mut buf = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = if x < 24 { 30 } else { 220 };
                buf.put_pixel(x, y, Rgb([v, v, v]));
            }
        }
        let mut img = make_rgb8(buf);
        let cfg = SmartSharpenConfig {
            amount: 1.0,
            radius: 1.2,
            mask: 60.0,
            threshold: 0.0,
            preview_mask: true,
        };
        smart_sharpen(&mut img, &cfg).unwrap();
        let out = img.pixels.as_rgb8().unwrap();
        assert_eq!(out.get_pixel(4, 12).0[0], 0, "flat interior should be masked out (black)");
        assert!(out.get_pixel(24, 12).0[0] > 200, "step edge should be highlighted (white)");
    }

    #[test]
    fn high_pass_outputs_neutral_gray_on_flat_and_signed_edges_on_step() {
        let (w, h) = (48u32, 16u32);
        let mut buf = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let px = if x < 24 { [60, 80, 100] } else { [200, 160, 120] };
                buf.put_pixel(x, y, Rgb(px));
            }
        }
        let mut img = make_rgb8(buf.clone());
        high_pass(&mut img, &HighPassConfig { radius: 2.0, gain: 1.0, monochrome: false }).unwrap();
        let out = img.pixels.as_rgb8().unwrap();

        // Far from edge, flat region maps to neutral 50% gray (128).
        let flat = out.get_pixel(2, 8).0;
        assert!(
            flat[0].abs_diff(128) <= 1 && flat[1].abs_diff(128) <= 1 && flat[2].abs_diff(128) <= 1,
            "flat region should be neutral 50% gray, got {flat:?}"
        );
        // Dark side of step edge < 128, bright side > 128.
        assert!(out.get_pixel(23, 8).0[0] < 100);
        assert!(out.get_pixel(24, 8).0[0] > 156);

        // Monochrome high-pass produces equal R=G=B neutral gray everywhere.
        let mut img_mono = make_rgb8(buf);
        high_pass(&mut img_mono, &HighPassConfig { radius: 2.0, gain: 1.0, monochrome: true })
            .unwrap();
        let mono = img_mono.pixels.as_rgb8().unwrap();
        let edge_px = mono.get_pixel(24, 8).0;
        assert_eq!(edge_px[0], edge_px[1]);
        assert_eq!(edge_px[1], edge_px[2]);
        assert!(edge_px[0] > 140);
    }

    #[test]
    fn high_pass_and_smart_sharpen_preserve_16bit_depth_and_alpha() {
        let buf = ImageBuffer::from_fn(24, 16, |x, _| {
            let v = if x < 12 { 15000u16 } else { 50000u16 };
            Rgba([v, v, v, 42000u16])
        });
        let mut img = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgba16(buf),
            properties: InputProperties {
                filename: "16bit.png".into(),
                color_type: ExtendedColorType::Rgba16,
            },
            animation: Default::default(),
        };
        let mut img_hp = img.clone();

        smart_sharpen(&mut img, &SmartSharpenConfig::default()).unwrap();
        let out_ss = img.pixels.as_rgba16().expect("16-bit RGBA preserved for smart-sharpen");
        assert_eq!(out_ss.get_pixel(12, 8).0[3], 42000);
        assert!(out_ss.get_pixel(12, 8).0[0] > 50000);

        high_pass(&mut img_hp, &HighPassConfig::default()).unwrap();
        let out_hp = img_hp.pixels.as_rgba16().expect("16-bit RGBA preserved for high-pass");
        assert_eq!(out_hp.get_pixel(12, 8).0[3], 42000);
        assert!(out_hp.get_pixel(1, 8).0[0].abs_diff(32768) <= 2);
    }
}
