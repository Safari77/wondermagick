//! Basic tone, contrast, color modulation, and adaptive local contrast (CLAHE) operations.

use std::f64::consts::{FRAC_PI_4, PI};

use image::{DynamicImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, Rgba, Rgba32FImage};
use rayon::prelude::*;

use crate::{arg_parse_err::ArgParseErr, error::MagickError, image::Image, wm_err};

// -----------------------------------------------------------------------------
// Shared numeric & pixel-mapping helpers
// -----------------------------------------------------------------------------

fn parse_finite_f64(s: &str, label: &str) -> Result<f64, ArgParseErr> {
    let v: f64 =
        s.trim().parse().map_err(|_| ArgParseErr::with_msg(format!("invalid {label}: `{s}`")))?;
    if !v.is_finite() {
        return Err(ArgParseErr::with_msg(format!("{label} must be finite")));
    }
    Ok(v)
}

#[inline]
fn build_u8_lut<F: Fn(f64) -> f64>(f: F) -> [u8; 256] {
    let mut lut = [0u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let x = f64::from(i as u8) / 255.0;
        *slot = (f(x).clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    lut
}

/// Applies per-channel scalar transfer functions `[f_r, f_g, f_b]` to all color channels while
/// preserving alpha and native bit depth (u8, u16, f32). Grayscale images use `f[0]`.
fn apply_per_channel_transfer<F0, F1, F2>(image: &mut Image, f0: F0, f1: F1, f2: F2)
where
    F0: Fn(f64) -> f64 + Sync,
    F1: Fn(f64) -> f64 + Sync,
    F2: Fn(f64) -> f64 + Sync,
{
    match &mut image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            let lut = build_u8_lut(&f0);
            buf.as_mut().par_iter_mut().for_each(|v| *v = lut[usize::from(*v)]);
        }
        DynamicImage::ImageLumaA8(buf) => {
            let lut = build_u8_lut(&f0);
            buf.as_mut().par_chunks_exact_mut(2).for_each(|px| px[0] = lut[usize::from(px[0])]);
        }
        DynamicImage::ImageRgb8(buf) => {
            let lut0 = build_u8_lut(&f0);
            let lut1 = build_u8_lut(&f1);
            let lut2 = build_u8_lut(&f2);
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                px[0] = lut0[usize::from(px[0])];
                px[1] = lut1[usize::from(px[1])];
                px[2] = lut2[usize::from(px[2])];
            });
        }
        DynamicImage::ImageRgba8(buf) => {
            let lut0 = build_u8_lut(&f0);
            let lut1 = build_u8_lut(&f1);
            let lut2 = build_u8_lut(&f2);
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                px[0] = lut0[usize::from(px[0])];
                px[1] = lut1[usize::from(px[1])];
                px[2] = lut2[usize::from(px[2])];
            });
        }
        DynamicImage::ImageLuma16(buf) => {
            buf.as_mut().par_iter_mut().for_each(|v| {
                *v = (f0(f64::from(*v) / 65535.0).clamp(0.0, 1.0) * 65535.0).round() as u16;
            });
        }
        DynamicImage::ImageLumaA16(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                px[0] = (f0(f64::from(px[0]) / 65535.0).clamp(0.0, 1.0) * 65535.0).round() as u16;
            });
        }
        DynamicImage::ImageRgb16(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                px[0] = (f0(f64::from(px[0]) / 65535.0).clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[1] = (f1(f64::from(px[1]) / 65535.0).clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[2] = (f2(f64::from(px[2]) / 65535.0).clamp(0.0, 1.0) * 65535.0).round() as u16;
            });
        }
        DynamicImage::ImageRgba16(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                px[0] = (f0(f64::from(px[0]) / 65535.0).clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[1] = (f1(f64::from(px[1]) / 65535.0).clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[2] = (f2(f64::from(px[2]) / 65535.0).clamp(0.0, 1.0) * 65535.0).round() as u16;
            });
        }
        DynamicImage::ImageRgb32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                px[0] = f0(f64::from(px[0])).clamp(0.0, 1.0) as f32;
                px[1] = f1(f64::from(px[1])).clamp(0.0, 1.0) as f32;
                px[2] = f2(f64::from(px[2])).clamp(0.0, 1.0) as f32;
            });
        }
        DynamicImage::ImageRgba32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                px[0] = f0(f64::from(px[0])).clamp(0.0, 1.0) as f32;
                px[1] = f1(f64::from(px[1])).clamp(0.0, 1.0) as f32;
                px[2] = f2(f64::from(px[2])).clamp(0.0, 1.0) as f32;
            });
        }
        _ => {
            let mut rgba = image.pixels.to_rgba8();
            let lut0 = build_u8_lut(&f0);
            let lut1 = build_u8_lut(&f1);
            let lut2 = build_u8_lut(&f2);
            rgba.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                px[0] = lut0[usize::from(px[0])];
                px[1] = lut1[usize::from(px[1])];
                px[2] = lut2[usize::from(px[2])];
            });
            image.pixels = DynamicImage::ImageRgba8(rgba);
        }
    }
}

fn apply_uniform_transfer<F: Fn(f64) -> f64 + Sync>(image: &mut Image, f: F) {
    apply_per_channel_transfer(image, &f, &f, &f);
}

// -----------------------------------------------------------------------------
// -brightness-contrast
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrightnessContrastConfig {
    pub brightness: f64,
    pub contrast: f64,
}

impl BrightnessContrastConfig {
    /// Parses `<brightness>[x<contrast>][%]` (e.g. `10`, `10x20`, `-15x25%`, `x30`).
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("brightness-contrast requires a value"));
        }
        let body = trimmed.strip_suffix('%').unwrap_or(trimmed);

        let (brightness, contrast) = if let Some((b_part, c_part)) = body.split_once(['x', 'X']) {
            let b_str = b_part.trim().strip_suffix('%').unwrap_or(b_part.trim());
            let c_str = c_part.trim().strip_suffix('%').unwrap_or(c_part.trim());
            if b_str.is_empty() && c_str.is_empty() {
                return Err(ArgParseErr::with_msg("missing brightness and contrast values"));
            }
            let b = if b_str.is_empty() { 0.0 } else { parse_finite_f64(b_str, "brightness")? };
            let c = if c_str.is_empty() { 0.0 } else { parse_finite_f64(c_str, "contrast")? };
            (b, c)
        } else {
            (parse_finite_f64(body, "brightness")?, 0.0)
        };

        if !(-100.0..=100.0).contains(&brightness) {
            return Err(ArgParseErr::with_msg("brightness must be in [-100, 100]"));
        }
        if !(-100.0..=100.0).contains(&contrast) {
            return Err(ArgParseErr::with_msg("contrast must be in [-100, 100]"));
        }

        Ok(Self { brightness, contrast })
    }
}

pub fn brightness_contrast(
    image: &mut Image,
    config: &BrightnessContrastConfig,
) -> Result<(), MagickError> {
    if config.brightness == 0.0 && config.contrast == 0.0 {
        return Ok(());
    }

    let delta = config.brightness / 100.0;
    let c = config.contrast / 100.0;

    if c >= 1.0 {
        // Maximum contrast (+100): threshold step at 0.5 - delta/2, preserving -100/+100 extremes.
        if config.brightness >= 100.0 {
            apply_uniform_transfer(image, |_| 1.0);
        } else if config.brightness <= -100.0 {
            apply_uniform_transfer(image, |_| 0.0);
        } else {
            let threshold = 0.5 * (1.0 - delta);
            apply_uniform_transfer(image, |x| if x >= threshold { 1.0 } else { 0.0 });
        }
        return Ok(());
    }

    // Matches ImageMagick's BrightnessContrastImage linear slope/intercept curve.
    let slope = ((c + 1.0) * FRAC_PI_4).tan().max(0.0);
    let intercept = delta + ((100.0 - config.brightness) / 200.0) * (1.0 - slope);
    apply_uniform_transfer(image, |x| (slope * x + intercept).clamp(0.0, 1.0));
    Ok(())
}

// -----------------------------------------------------------------------------
// -gamma / +gamma
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GammaConfig {
    pub channels: [f64; 3],
    /// When `false` (`-gamma`), applies `x^(1/g)`. When `true` (`+gamma`), applies `x^g`.
    pub inverse: bool,
}

impl GammaConfig {
    pub fn parse_arg(s: &str, inverse: bool) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        let parts: Vec<&str> = trimmed.split([',', '/']).collect();
        let channels = match parts.as_slice() {
            [single] => {
                let g = parse_positive_gamma(single)?;
                [g, g, g]
            }
            [r, g, b] => {
                [parse_positive_gamma(r)?, parse_positive_gamma(g)?, parse_positive_gamma(b)?]
            }
            _ => {
                return Err(ArgParseErr::with_msg(
                    "gamma expects a single value or three comma-separated values (r,g,b)",
                ));
            }
        };
        Ok(Self { channels, inverse })
    }
}

fn parse_positive_gamma(s: &str) -> Result<f64, ArgParseErr> {
    let v = parse_finite_f64(s, "gamma")?;
    if v <= 0.0 {
        return Err(ArgParseErr::with_msg("gamma must be greater than 0"));
    }
    Ok(v)
}

pub fn gamma(image: &mut Image, config: &GammaConfig) -> Result<(), MagickError> {
    let exp = |g: f64| if config.inverse { g } else { 1.0 / g };
    let e0 = exp(config.channels[0]);
    let e1 = exp(config.channels[1]);
    let e2 = exp(config.channels[2]);

    if (e0 - 1.0).abs() <= f64::EPSILON
        && (e1 - 1.0).abs() <= f64::EPSILON
        && (e2 - 1.0).abs() <= f64::EPSILON
    {
        return Ok(());
    }

    apply_per_channel_transfer(
        image,
        |x| x.clamp(0.0, 1.0).powf(e0),
        |x| x.clamp(0.0, 1.0).powf(e1),
        |x| x.clamp(0.0, 1.0).powf(e2),
    );
    Ok(())
}

// -----------------------------------------------------------------------------
// -level / +level
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelConfig {
    pub black: f64,
    pub white: f64,
    pub gamma: f64,
    /// When `false` (`-level`), stretches `[black, white]` to `[0, 1]`.
    /// When `true` (`+level`), compresses `[0, 1]` into `[black, white]`.
    pub inverse: bool,
}

impl LevelConfig {
    /// Parses `<black>[,<white>][,<gamma>][%]` (e.g. `10%`, `10%,90%`, `10,90%,1.2`, `,,0.8`).
    pub fn parse_arg(s: &str, inverse: bool) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("level requires a value"));
        }

        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() > 3 {
            return Err(ArgParseErr::with_msg(
                "level expects at most 3 comma-separated values: black[,white[,gamma]]",
            ));
        }

        // ImageMagick allows trailing '%' on the white point (e.g. "10,90%") to apply to both
        // black and white points.
        let implicit_percent = parts.get(1).is_some_and(|w| w.trim().ends_with('%'))
            || (parts.len() == 1 && parts[0].trim().ends_with('%'));

        let parse_point = |raw: &str, label: &str| -> Result<f64, ArgParseErr> {
            let t = raw.trim();
            let (num_str, is_pct) = match t.strip_suffix('%') {
                Some(stripped) => (stripped, true),
                None => (t, implicit_percent),
            };
            let v = parse_finite_f64(num_str, label)?;
            let norm = if is_pct { v / 100.0 } else { v };
            if !(0.0..=1.0).contains(&norm) {
                return Err(ArgParseErr::with_msg(format!(
                    "{label} must be in [0, 1] or [0%, 100%]"
                )));
            }
            Ok(norm)
        };

        let (black, white, gamma) = match parts.as_slice() {
            [b_raw] => {
                let b = parse_point(b_raw, "black point")?;
                // Single argument without comma sets symmetric black/white points like ImageMagick.
                (b, 1.0 - b, 1.0)
            }
            [b_raw, w_raw] => {
                let b =
                    if b_raw.trim().is_empty() { 0.0 } else { parse_point(b_raw, "black point")? };
                let w =
                    if w_raw.trim().is_empty() { 1.0 } else { parse_point(w_raw, "white point")? };
                (b, w, 1.0)
            }
            [b_raw, w_raw, g_raw] => {
                let b =
                    if b_raw.trim().is_empty() { 0.0 } else { parse_point(b_raw, "black point")? };
                let w =
                    if w_raw.trim().is_empty() { 1.0 } else { parse_point(w_raw, "white point")? };
                let g = if g_raw.trim().is_empty() { 1.0 } else { parse_positive_gamma(g_raw)? };
                (b, w, g)
            }
            _ => unreachable!(),
        };

        if (white - black).abs() <= f64::EPSILON {
            return Err(ArgParseErr::with_msg("black point and white point must differ"));
        }

        Ok(Self { black, white, gamma, inverse })
    }
}

pub fn level(image: &mut Image, config: &LevelConfig) -> Result<(), MagickError> {
    let black = config.black;
    let white = config.white;
    let span = white - black;
    let g = config.gamma;

    if config.inverse {
        apply_uniform_transfer(image, |x| {
            let t = x.clamp(0.0, 1.0).powf(g);
            (black + t * span).clamp(0.0, 1.0)
        });
    } else {
        let inv_g = 1.0 / g;
        apply_uniform_transfer(image, |x| {
            let t = ((x - black) / span).clamp(0.0, 1.0);
            t.powf(inv_g)
        });
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// -auto-level and -auto-gamma
// -----------------------------------------------------------------------------

/// Computes `(min, max, mean)` across color channels (excluding alpha), normalized to `[0, 1]`.
fn color_channel_stats(pixels: &DynamicImage) -> Option<(f64, f64, f64)> {
    fn stats_u8(data: &[u8], stride: usize, color_channels: usize) -> Option<(f64, f64, f64)> {
        if data.is_empty() {
            return None;
        }
        let (min_v, max_v, sum, count) = data
            .par_chunks_exact(stride)
            .fold(
                || (u8::MAX, u8::MIN, 0u64, 0u64),
                |(mut mn, mut mx, mut s, mut n), px| {
                    for &v in &px[..color_channels] {
                        mn = mn.min(v);
                        mx = mx.max(v);
                        s += u64::from(v);
                        n += 1;
                    }
                    (mn, mx, s, n)
                },
            )
            .reduce(
                || (u8::MAX, u8::MIN, 0u64, 0u64),
                |(mn1, mx1, s1, n1), (mn2, mx2, s2, n2)| {
                    (mn1.min(mn2), mx1.max(mx2), s1 + s2, n1 + n2)
                },
            );
        if count == 0 {
            return None;
        }
        Some((
            f64::from(min_v) / 255.0,
            f64::from(max_v) / 255.0,
            (sum as f64) / (count as f64 * 255.0),
        ))
    }

    fn stats_u16(data: &[u16], stride: usize, color_channels: usize) -> Option<(f64, f64, f64)> {
        if data.is_empty() {
            return None;
        }
        let (min_v, max_v, sum, count) = data
            .par_chunks_exact(stride)
            .fold(
                || (u16::MAX, u16::MIN, 0u128, 0u64),
                |(mut mn, mut mx, mut s, mut n), px| {
                    for &v in &px[..color_channels] {
                        mn = mn.min(v);
                        mx = mx.max(v);
                        s += u128::from(v);
                        n += 1;
                    }
                    (mn, mx, s, n)
                },
            )
            .reduce(
                || (u16::MAX, u16::MIN, 0u128, 0u64),
                |(mn1, mx1, s1, n1), (mn2, mx2, s2, n2)| {
                    (mn1.min(mn2), mx1.max(mx2), s1 + s2, n1 + n2)
                },
            );
        if count == 0 {
            return None;
        }
        Some((
            f64::from(min_v) / 65535.0,
            f64::from(max_v) / 65535.0,
            (sum as f64) / (count as f64 * 65535.0),
        ))
    }

    fn stats_f32(data: &[f32], stride: usize, color_channels: usize) -> Option<(f64, f64, f64)> {
        if data.is_empty() {
            return None;
        }
        let (min_v, max_v, sum, count) = data
            .par_chunks_exact(stride)
            .fold(
                || (f64::INFINITY, f64::NEG_INFINITY, 0.0f64, 0u64),
                |(mut mn, mut mx, mut s, mut n), px| {
                    for &v in &px[..color_channels] {
                        if v.is_finite() {
                            let fv = f64::from(v);
                            mn = mn.min(fv);
                            mx = mx.max(fv);
                            s += fv;
                            n += 1;
                        }
                    }
                    (mn, mx, s, n)
                },
            )
            .reduce(
                || (f64::INFINITY, f64::NEG_INFINITY, 0.0f64, 0u64),
                |(mn1, mx1, s1, n1), (mn2, mx2, s2, n2)| {
                    (mn1.min(mn2), mx1.max(mx2), s1 + s2, n1 + n2)
                },
            );
        if count == 0 {
            return None;
        }
        Some((min_v, max_v, sum / count as f64))
    }

    match pixels {
        DynamicImage::ImageLuma8(b) => stats_u8(b.as_raw(), 1, 1),
        DynamicImage::ImageLumaA8(b) => stats_u8(b.as_raw(), 2, 1),
        DynamicImage::ImageRgb8(b) => stats_u8(b.as_raw(), 3, 3),
        DynamicImage::ImageRgba8(b) => stats_u8(b.as_raw(), 4, 3),
        DynamicImage::ImageLuma16(b) => stats_u16(b.as_raw(), 1, 1),
        DynamicImage::ImageLumaA16(b) => stats_u16(b.as_raw(), 2, 1),
        DynamicImage::ImageRgb16(b) => stats_u16(b.as_raw(), 3, 3),
        DynamicImage::ImageRgba16(b) => stats_u16(b.as_raw(), 4, 3),
        DynamicImage::ImageRgb32F(b) => stats_f32(b.as_raw(), 3, 3),
        DynamicImage::ImageRgba32F(b) => stats_f32(b.as_raw(), 4, 3),
        _ => {
            let rgba = pixels.to_rgba8();
            stats_u8(rgba.as_raw(), 4, 3)
        }
    }
}

pub fn auto_level(image: &mut Image) -> Result<(), MagickError> {
    let Some((min_v, max_v, _)) = color_channel_stats(&image.pixels) else {
        return Ok(());
    };
    let span = max_v - min_v;
    if span <= f64::EPSILON || (min_v <= 0.0 && max_v >= 1.0) {
        return Ok(());
    }
    apply_uniform_transfer(image, |x| ((x - min_v) / span).clamp(0.0, 1.0));
    Ok(())
}

pub fn auto_gamma(image: &mut Image) -> Result<(), MagickError> {
    let Some((_, _, mean)) = color_channel_stats(&image.pixels) else {
        return Ok(());
    };
    if !(1e-6..=(1.0 - 1e-6)).contains(&mean) {
        return Ok(());
    }
    let exponent = 0.5_f64.ln() / mean.ln();
    if !exponent.is_finite() || exponent <= 0.0 || (exponent - 1.0).abs() <= 1e-6 {
        return Ok(());
    }
    apply_uniform_transfer(image, |x| x.clamp(0.0, 1.0).powf(exponent));
    Ok(())
}

// -----------------------------------------------------------------------------
// -sigmoidal-contrast / +sigmoidal-contrast
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SigmoidalContrastConfig {
    pub contrast: f64,
    pub midpoint: f64,
    /// `true` for `-sigmoidal-contrast` (increase contrast), `false` for `+sigmoidal-contrast`.
    pub increase: bool,
}

impl SigmoidalContrastConfig {
    /// Parses `<contrast>[x<midpoint>[%]]` (e.g. `3`, `5x50%`, `4.5x0.5`).
    pub fn parse_arg(s: &str, increase: bool) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("sigmoidal-contrast requires a value"));
        }

        let (contrast, midpoint) = if let Some((c_str, m_str)) = trimmed.split_once(['x', 'X']) {
            let c = parse_finite_f64(c_str, "contrast")?;
            let m_trim = m_str.trim();
            let m = if let Some(pct) = m_trim.strip_suffix('%') {
                parse_finite_f64(pct, "midpoint")? / 100.0
            } else {
                parse_finite_f64(m_trim, "midpoint")?
            };
            (c, m)
        } else {
            (parse_finite_f64(trimmed, "contrast")?, 0.5)
        };

        if contrast < 0.0 {
            return Err(ArgParseErr::with_msg("contrast must be non-negative"));
        }
        if !(0.0..=1.0).contains(&midpoint) {
            return Err(ArgParseErr::with_msg("midpoint must be in [0, 1] or [0%, 100%]"));
        }

        Ok(Self { contrast, midpoint, increase })
    }
}

pub fn sigmoidal_contrast(
    image: &mut Image,
    config: &SigmoidalContrastConfig,
) -> Result<(), MagickError> {
    if config.contrast <= f64::EPSILON {
        return Ok(());
    }

    let k = config.contrast;
    let mid = config.midpoint;
    let sig = |u: f64| 1.0 / (1.0 + (k * (mid - u)).exp());
    let s0 = sig(0.0);
    let s1 = sig(1.0);
    let span = s1 - s0;
    if span.abs() <= f64::EPSILON {
        return Ok(());
    }

    if config.increase {
        apply_uniform_transfer(image, |x| ((sig(x) - s0) / span).clamp(0.0, 1.0));
    } else {
        apply_uniform_transfer(image, |x| {
            let y = (s0 + x.clamp(0.0, 1.0) * span).clamp(1e-12, 1.0 - 1e-12);
            (mid - ((1.0 / y) - 1.0).ln() / k).clamp(0.0, 1.0)
        });
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// -modulate
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModulateSpace {
    Hsl,
    Oklch,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModulateConfig {
    pub brightness: f64,
    pub saturation: f64,
    pub hue: f64,
    pub space: ModulateSpace,
}

impl ModulateConfig {
    /// Parses `<brightness>[,<saturation>[,<hue>[,hsl|oklch]]]`.
    /// Values are percentages centered at `100` (identity = `100,100,100`).
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("modulate requires a value"));
        }

        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() > 4 {
            return Err(ArgParseErr::with_msg(
                "modulate expects brightness[,saturation[,hue[,hsl|oklch]]]",
            ));
        }

        let parse_opt = |idx: usize, label: &str| -> Result<f64, ArgParseErr> {
            match parts.get(idx).map(|p| p.trim()) {
                None | Some("") => Ok(100.0),
                Some(v) => parse_finite_f64(v, label),
            }
        };

        let brightness = parse_opt(0, "brightness")?;
        let saturation = parse_opt(1, "saturation")?;
        let hue = parse_opt(2, "hue")?;
        let space = match parts.get(3).map(|p| p.trim().to_ascii_lowercase()) {
            None => ModulateSpace::Hsl,
            Some(ref sp) if sp.is_empty() || sp == "hsl" => ModulateSpace::Hsl,
            Some(ref sp) if sp == "oklch" => ModulateSpace::Oklch,
            Some(other) => {
                return Err(ArgParseErr::with_msg(format!(
                    "unsupported modulate space `{other}` (expected `hsl` or `oklch`)"
                )));
            }
        };

        if brightness < 0.0 {
            return Err(ArgParseErr::with_msg("brightness must be non-negative"));
        }
        if saturation < 0.0 {
            return Err(ArgParseErr::with_msg("saturation must be non-negative"));
        }

        Ok(Self { brightness, saturation, hue, space })
    }
}

#[inline]
fn rgb_to_hsl(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = 0.5 * (max + min);
    let d = max - min;
    if d <= 1e-12 {
        return (0.0, 0.0, l);
    }
    let s = if l > 0.5 { d / (2.0 - max - min) } else { d / (max + min) };
    let mut h = if (max - r).abs() <= 1e-12 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() <= 1e-12 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h /= 6.0;
    (h, s, l)
}

#[inline]
fn hue_to_rgb(p: f64, q: f64, mut t: f64) -> f64 {
    if t < 0.0 {
        t += 1.0;
    }
    if t > 1.0 {
        t -= 1.0;
    }
    if t < 1.0 / 6.0 {
        p + (q - p) * 6.0 * t
    } else if t < 0.5 {
        q
    } else if t < 2.0 / 3.0 {
        p + (q - p) * (2.0 / 3.0 - t) * 6.0
    } else {
        p
    }
}

#[inline]
fn hsl_to_rgb(h: f64, s: f64, l: f64) -> (f64, f64, f64) {
    if s <= 1e-12 {
        return (l, l, l);
    }
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    (hue_to_rgb(p, q, h + 1.0 / 3.0), hue_to_rgb(p, q, h), hue_to_rgb(p, q, h - 1.0 / 3.0))
}

#[inline]
fn srgb_to_linear_f64(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

#[inline]
fn linear_to_srgb_f64(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

#[inline]
fn srgb_to_oklab(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let rl = srgb_to_linear_f64(r);
    let gl = srgb_to_linear_f64(g);
    let bl = srgb_to_linear_f64(b);

    let l = (0.4122214708 * rl + 0.5363325363 * gl + 0.0514459929 * bl).cbrt();
    let m = (0.2119034982 * rl + 0.6806995451 * gl + 0.1073969566 * bl).cbrt();
    let s = (0.0883024619 * rl + 0.2817188376 * gl + 0.6299787005 * bl).cbrt();

    (
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    )
}

#[inline]
fn oklab_to_srgb(l: f64, a: f64, b: f64) -> (f64, f64, f64) {
    let l_ = l + 0.3963377774 * a + 0.2158037573 * b;
    let m_ = l - 0.1055613458 * a - 0.0638541728 * b;
    let s_ = l - 0.0894841775 * a - 1.2914855480 * b;

    let l3 = l_ * l_ * l_;
    let m3 = m_ * m_ * m_;
    let s3 = s_ * s_ * s_;

    let rl = 4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3;
    let gl = -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3;
    let bl = -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3;

    (linear_to_srgb_f64(rl), linear_to_srgb_f64(gl), linear_to_srgb_f64(bl))
}

#[inline]
fn modulate_rgb(r: f64, g: f64, b: f64, config: &ModulateConfig) -> (f64, f64, f64) {
    let b_scale = config.brightness / 100.0;
    let s_scale = config.saturation / 100.0;
    match config.space {
        ModulateSpace::Hsl => {
            let (h, s, l) = rgb_to_hsl(r, g, b);
            let h_new = (h + (config.hue - 100.0) * 0.005).rem_euclid(1.0);
            let s_new = (s * s_scale).clamp(0.0, 1.0);
            let l_new = (l * b_scale).clamp(0.0, 1.0);
            hsl_to_rgb(h_new, s_new, l_new)
        }
        ModulateSpace::Oklch => {
            let (l, a, bk) = srgb_to_oklab(r, g, b);
            let c = (a * a + bk * bk).sqrt();
            let h = bk.atan2(a);
            let l_new = (l * b_scale).clamp(0.0, 1.0);
            let c_new = (c * s_scale).max(0.0);
            let h_new = h + (config.hue - 100.0) * (PI / 100.0);
            oklab_to_srgb(l_new, c_new * h_new.cos(), c_new * h_new.sin())
        }
    }
}

pub fn modulate(image: &mut Image, config: &ModulateConfig) -> Result<(), MagickError> {
    if (config.brightness - 100.0).abs() <= f64::EPSILON
        && (config.saturation - 100.0).abs() <= f64::EPSILON
        && (config.hue - 100.0).abs() <= f64::EPSILON
    {
        return Ok(());
    }

    let b_scale = config.brightness / 100.0;

    match &mut image.pixels {
        DynamicImage::ImageLuma8(_)
        | DynamicImage::ImageLumaA8(_)
        | DynamicImage::ImageLuma16(_)
        | DynamicImage::ImageLumaA16(_) => {
            apply_uniform_transfer(image, |x| (x * b_scale).clamp(0.0, 1.0));
        }
        DynamicImage::ImageRgb8(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let (r, g, b) = modulate_rgb(
                    f64::from(px[0]) / 255.0,
                    f64::from(px[1]) / 255.0,
                    f64::from(px[2]) / 255.0,
                    config,
                );
                px[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
                px[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                px[2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
            });
        }
        DynamicImage::ImageRgba8(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let (r, g, b) = modulate_rgb(
                    f64::from(px[0]) / 255.0,
                    f64::from(px[1]) / 255.0,
                    f64::from(px[2]) / 255.0,
                    config,
                );
                px[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
                px[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                px[2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
            });
        }
        DynamicImage::ImageRgb16(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let (r, g, b) = modulate_rgb(
                    f64::from(px[0]) / 65535.0,
                    f64::from(px[1]) / 65535.0,
                    f64::from(px[2]) / 65535.0,
                    config,
                );
                px[0] = (r.clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[1] = (g.clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[2] = (b.clamp(0.0, 1.0) * 65535.0).round() as u16;
            });
        }
        DynamicImage::ImageRgba16(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let (r, g, b) = modulate_rgb(
                    f64::from(px[0]) / 65535.0,
                    f64::from(px[1]) / 65535.0,
                    f64::from(px[2]) / 65535.0,
                    config,
                );
                px[0] = (r.clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[1] = (g.clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[2] = (b.clamp(0.0, 1.0) * 65535.0).round() as u16;
            });
        }
        DynamicImage::ImageRgb32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let (r, g, b) =
                    modulate_rgb(f64::from(px[0]), f64::from(px[1]), f64::from(px[2]), config);
                px[0] = r as f32;
                px[1] = g as f32;
                px[2] = b as f32;
            });
        }
        DynamicImage::ImageRgba32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let (r, g, b) =
                    modulate_rgb(f64::from(px[0]), f64::from(px[1]), f64::from(px[2]), config);
                px[0] = r as f32;
                px[1] = g as f32;
                px[2] = b as f32;
            });
        }
        _ => {
            let mut rgba = image.pixels.to_rgba8();
            rgba.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let (r, g, b) = modulate_rgb(
                    f64::from(px[0]) / 255.0,
                    f64::from(px[1]) / 255.0,
                    f64::from(px[2]) / 255.0,
                    config,
                );
                px[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
                px[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                px[2] = (b.clamp(0.0, 1.0) * 255.0).round() as u8;
            });
            image.pixels = DynamicImage::ImageRgba8(rgba);
        }
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// -clahe (Contrast Limited Adaptive Histogram Equalization)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClaheConfig {
    /// Tile width in pixels, or percentage of image width when `is_percent` is true.
    pub tile_width: f64,
    /// Tile height in pixels, or percentage of image height when `is_percent` is true.
    pub tile_height: f64,
    pub is_percent: bool,
    pub bins: usize,
    pub clip_limit: f64,
}

impl Default for ClaheConfig {
    fn default() -> Self {
        Self { tile_width: 12.5, tile_height: 12.5, is_percent: true, bins: 256, clip_limit: 3.0 }
    }
}

impl ClaheConfig {
    /// Parses `'default'` or `<W>x<H>[%][+<bins>[+<clip_limit>]]` (e.g. `25x25%+128+3`).
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("default") {
            return Ok(Self::default());
        }
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("clahe requires 'default' or WxH[%][+bins[+clip]]"));
        }

        let parts: Vec<&str> = trimmed.split('+').collect();
        if parts.len() > 3 {
            return Err(ArgParseErr::with_msg("clahe format: WxH[%][+bins[+clip_limit]]"));
        }

        let size_part = parts[0].trim();
        let (size_body, is_percent) = match size_part.strip_suffix('%') {
            Some(stripped) => (stripped, true),
            None => (size_part, false),
        };

        let (tile_width, tile_height) =
            if let Some((w_str, h_str)) = size_body.split_once(['x', 'X']) {
                let w = parse_finite_f64(w_str.strip_suffix('%').unwrap_or(w_str), "tile width")?;
                let h = parse_finite_f64(h_str.strip_suffix('%').unwrap_or(h_str), "tile height")?;
                (w, h)
            } else {
                let v = parse_finite_f64(size_body, "tile size")?;
                (v, v)
            };

        if tile_width <= 0.0 || tile_height <= 0.0 {
            return Err(ArgParseErr::with_msg("clahe tile dimensions must be positive"));
        }
        if is_percent && (tile_width > 100.0 || tile_height > 100.0) {
            return Err(ArgParseErr::with_msg("clahe percentage tile size must be in (0, 100]"));
        }

        let bins = if let Some(b_str) = parts.get(1) {
            let b: usize = b_str
                .trim()
                .parse()
                .map_err(|_| ArgParseErr::with_msg(format!("invalid clahe bins: `{b_str}`")))?;
            if !(2..=65536).contains(&b) {
                return Err(ArgParseErr::with_msg("clahe bins must be in [2, 65536]"));
            }
            b
        } else {
            256
        };

        let clip_limit = if let Some(c_str) = parts.get(2) {
            let c = parse_finite_f64(c_str, "clip limit")?;
            if c <= 0.0 {
                return Err(ArgParseErr::with_msg("clahe clip limit must be positive"));
            }
            c
        } else {
            3.0
        };

        Ok(Self { tile_width, tile_height, is_percent, bins, clip_limit })
    }

    fn resolve_grid(&self, width: u32, height: u32) -> (usize, usize) {
        let w = f64::from(width);
        let h = f64::from(height);
        let tw =
            if self.is_percent { (w * self.tile_width / 100.0).max(1.0) } else { self.tile_width };
        let th = if self.is_percent {
            (h * self.tile_height / 100.0).max(1.0)
        } else {
            self.tile_height
        };
        let gx = ((w / tw).round() as usize).clamp(1, width.max(1) as usize);
        let gy = ((h / th).round() as usize).clamp(1, height.max(1) as usize);
        (gx, gy)
    }
}

/// Runs Zuiderveld CLAHE on a normalized `[0, 1]` scalar luminance plane of size `width * height`,
/// returning the equalized plane in `[0, 1]`.
fn clahe_plane(plane: &[f32], width: usize, height: usize, config: &ClaheConfig) -> Vec<f32> {
    if width == 0 || height == 0 {
        return Vec::new();
    }

    let (grid_x, grid_y) = config.resolve_grid(width as u32, height as u32);
    let bins = config.bins;
    let max_bin = (bins - 1) as f32;

    // Partition [0, width) and [0, height) into `grid_x` x `grid_y` contiguous tiles.
    let x_bounds: Vec<usize> = (0..=grid_x).map(|i| i * width / grid_x).collect();
    let y_bounds: Vec<usize> = (0..=grid_y).map(|i| i * height / grid_y).collect();
    let x_centers: Vec<f64> =
        (0..grid_x).map(|i| 0.5 * ((x_bounds[i] + x_bounds[i + 1]) as f64 - 1.0)).collect();
    let y_centers: Vec<f64> =
        (0..grid_y).map(|i| 0.5 * ((y_bounds[i] + y_bounds[i + 1]) as f64 - 1.0)).collect();

    // Compute clipped & redistributed normalized CDF for each tile in parallel.
    let cdfs: Vec<Vec<f32>> = (0..(grid_y * grid_x))
        .into_par_iter()
        .map(|tile_idx| {
            let ty = tile_idx / grid_x;
            let tx = tile_idx % grid_x;
            let x0 = x_bounds[tx];
            let x1 = x_bounds[tx + 1];
            let y0 = y_bounds[ty];
            let y1 = y_bounds[ty + 1];

            let mut hist = vec![0u32; bins];
            let mut total = 0u32;
            for y in y0..y1 {
                let row = &plane[y * width..y * width + width];
                for &val in &row[x0..x1] {
                    let b = (val.clamp(0.0, 1.0) * max_bin).round() as usize;
                    hist[b.min(bins - 1)] += 1;
                    total += 1;
                }
            }

            if total == 0 {
                return (0..bins).map(|b| b as f32 / max_bin).collect();
            }

            // Clip histogram and redistribute excess evenly across bins.
            let avg_per_bin = f64::from(total) / bins as f64;
            let clip = (config.clip_limit * avg_per_bin).ceil().max(1.0) as u32;

            let mut excess = 0u64;
            for h in &mut hist {
                if *h > clip {
                    excess += u64::from(*h - clip);
                    *h = clip;
                }
            }

            // Iteratively redistribute excess without pushing bins back above clip.
            let mut remaining = excess;
            for _ in 0..8 {
                if remaining == 0 {
                    break;
                }
                let avg_inc = (remaining / bins as u64) as u32;
                let mut next_rem = remaining % bins as u64;
                if avg_inc > 0 {
                    for h in &mut hist {
                        let room = clip.saturating_sub(*h);
                        let add = avg_inc.min(room);
                        *h += add;
                        next_rem += u64::from(avg_inc - add);
                    }
                }
                if next_rem > 0 {
                    let step = (bins as u64 / next_rem.max(1)).max(1) as usize;
                    let mut idx = 0usize;
                    let mut placed = 0u64;
                    while idx < bins && placed < next_rem {
                        if hist[idx] < clip {
                            hist[idx] += 1;
                            placed += 1;
                        }
                        idx += step;
                    }
                    next_rem -= placed;
                }
                if next_rem == remaining {
                    // All bins saturated at clip; add remainder uniformly.
                    let q = (next_rem / bins as u64) as u32;
                    let r = (next_rem % bins as u64) as usize;
                    for (i, h) in hist.iter_mut().enumerate() {
                        *h += q + u32::from(i < r);
                    }
                    break;
                }
                remaining = next_rem;
            }

            let sum: u64 = hist.iter().map(|&v| u64::from(v)).sum();
            let denom = sum.max(1) as f64;
            let mut cdf = Vec::with_capacity(bins);
            let mut acc = 0u64;
            let first_nonzero = hist.iter().copied().find(|&v| v > 0).unwrap_or(0);
            let cdf_min = u64::from(first_nonzero);
            let norm_denom = (sum.saturating_sub(cdf_min)).max(1) as f64;
            for &h in &hist {
                acc += u64::from(h);
                let v = if sum > cdf_min {
                    (acc.saturating_sub(cdf_min) as f64 / norm_denom).clamp(0.0, 1.0)
                } else {
                    (acc as f64 / denom).clamp(0.0, 1.0)
                };
                cdf.push(v as f32);
            }
            cdf
        })
        .collect();

    // Bilinearly interpolate tile CDFs for every pixel in parallel across rows.
    let mut out = vec![0.0f32; width * height];
    out.par_chunks_exact_mut(width).enumerate().for_each(|(y, out_row)| {
        let fy = y as f64;
        let (ty0, ty1, wy) = locate_neighbors(fy, &y_centers);
        let row_in = &plane[y * width..y * width + width];

        for (x, out_px) in out_row.iter_mut().enumerate() {
            let (tx0, tx1, wx) = locate_neighbors(x as f64, &x_centers);
            let bin = ((row_in[x].clamp(0.0, 1.0) * max_bin).round() as usize).min(bins - 1);

            let c00 = f64::from(cdfs[ty0 * grid_x + tx0][bin]);
            let c10 = f64::from(cdfs[ty0 * grid_x + tx1][bin]);
            let c01 = f64::from(cdfs[ty1 * grid_x + tx0][bin]);
            let c11 = f64::from(cdfs[ty1 * grid_x + tx1][bin]);

            let top = c00 + (c10 - c00) * wx;
            let bot = c01 + (c11 - c01) * wx;
            *out_px = (top + (bot - top) * wy).clamp(0.0, 1.0) as f32;
        }
    });

    out
}

#[inline]
fn locate_neighbors(coord: f64, centers: &[f64]) -> (usize, usize, f64) {
    let n = centers.len();
    if n <= 1 || coord <= centers[0] {
        return (0, 0, 0.0);
    }
    if coord >= centers[n - 1] {
        return (n - 1, n - 1, 0.0);
    }
    let idx = centers.partition_point(|&c| c < coord);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(n - 1);
    let span = centers[i1] - centers[i0];
    let w = if span.abs() <= f64::EPSILON { 0.0 } else { (coord - centers[i0]) / span };
    (i0, i1, w.clamp(0.0, 1.0))
}

pub fn clahe(image: &mut Image, config: &ClaheConfig) -> Result<(), MagickError> {
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }

    let alloc_err = || wm_err!("failed to allocate CLAHE output buffer");

    match &image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            let plane: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let eq = clahe_plane(&plane, width, height, config);
            let raw: Vec<u8> =
                eq.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            let out = ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                .ok_or_else(alloc_err)?;
            image.pixels = DynamicImage::ImageLuma8(out);
        }
        DynamicImage::ImageLumaA8(buf) => {
            let plane: Vec<f32> =
                buf.as_raw().par_chunks_exact(2).map(|px| f32::from(px[0]) / 255.0).collect();
            let eq = clahe_plane(&plane, width, height, config);
            let mut raw = buf.as_raw().clone();
            raw.par_chunks_exact_mut(2).zip(eq.par_iter()).for_each(|(px, &v)| {
                px[0] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            });
            let out = ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                .ok_or_else(alloc_err)?;
            image.pixels = DynamicImage::ImageLumaA8(out);
        }
        DynamicImage::ImageLuma16(buf) => {
            let plane: Vec<f32> =
                buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let eq = clahe_plane(&plane, width, height, config);
            let raw: Vec<u16> =
                eq.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            let out =
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?;
            image.pixels = DynamicImage::ImageLuma16(out);
        }
        DynamicImage::ImageLumaA16(buf) => {
            let plane: Vec<f32> =
                buf.as_raw().par_chunks_exact(2).map(|px| f32::from(px[0]) / 65535.0).collect();
            let eq = clahe_plane(&plane, width, height, config);
            let mut raw = buf.as_raw().clone();
            raw.par_chunks_exact_mut(2).zip(eq.par_iter()).for_each(|(px, &v)| {
                px[0] = (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
            });
            let out =
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?;
            image.pixels = DynamicImage::ImageLumaA16(out);
        }
        DynamicImage::ImageRgb8(buf) => {
            let lab: Vec<(f32, f32, f32)> = buf
                .as_raw()
                .par_chunks_exact(3)
                .map(|px| {
                    let (l, a, b) = srgb_to_oklab(
                        f64::from(px[0]) / 255.0,
                        f64::from(px[1]) / 255.0,
                        f64::from(px[2]) / 255.0,
                    );
                    (l as f32, a as f32, b as f32)
                })
                .collect();
            let l_plane: Vec<f32> = lab.par_iter().map(|p| p.0).collect();
            let eq_l = clahe_plane(&l_plane, width, height, config);
            let mut raw = vec![0u8; width * height * 3];
            raw.par_chunks_exact_mut(3).zip(lab.par_iter().zip(eq_l.par_iter())).for_each(
                |(px, (&(_, a, b), &nl))| {
                    let (r, g, bl) = oklab_to_srgb(f64::from(nl), f64::from(a), f64::from(b));
                    px[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
                    px[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                    px[2] = (bl.clamp(0.0, 1.0) * 255.0).round() as u8;
                },
            );
            let out = ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                .ok_or_else(alloc_err)?;
            image.pixels = DynamicImage::ImageRgb8(out);
        }
        DynamicImage::ImageRgba8(buf) => {
            let lab: Vec<(f32, f32, f32)> = buf
                .as_raw()
                .par_chunks_exact(4)
                .map(|px| {
                    let (l, a, b) = srgb_to_oklab(
                        f64::from(px[0]) / 255.0,
                        f64::from(px[1]) / 255.0,
                        f64::from(px[2]) / 255.0,
                    );
                    (l as f32, a as f32, b as f32)
                })
                .collect();
            let l_plane: Vec<f32> = lab.par_iter().map(|p| p.0).collect();
            let eq_l = clahe_plane(&l_plane, width, height, config);
            let mut raw = buf.as_raw().clone();
            raw.par_chunks_exact_mut(4).zip(lab.par_iter().zip(eq_l.par_iter())).for_each(
                |(px, (&(_, a, b), &nl))| {
                    let (r, g, bl) = oklab_to_srgb(f64::from(nl), f64::from(a), f64::from(b));
                    px[0] = (r.clamp(0.0, 1.0) * 255.0).round() as u8;
                    px[1] = (g.clamp(0.0, 1.0) * 255.0).round() as u8;
                    px[2] = (bl.clamp(0.0, 1.0) * 255.0).round() as u8;
                },
            );
            let out = ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                .ok_or_else(alloc_err)?;
            image.pixels = DynamicImage::ImageRgba8(out);
        }
        DynamicImage::ImageRgb16(buf) => {
            let lab: Vec<(f32, f32, f32)> = buf
                .as_raw()
                .par_chunks_exact(3)
                .map(|px| {
                    let (l, a, b) = srgb_to_oklab(
                        f64::from(px[0]) / 65535.0,
                        f64::from(px[1]) / 65535.0,
                        f64::from(px[2]) / 65535.0,
                    );
                    (l as f32, a as f32, b as f32)
                })
                .collect();
            let l_plane: Vec<f32> = lab.par_iter().map(|p| p.0).collect();
            let eq_l = clahe_plane(&l_plane, width, height, config);
            let mut raw = vec![0u16; width * height * 3];
            raw.par_chunks_exact_mut(3).zip(lab.par_iter().zip(eq_l.par_iter())).for_each(
                |(px, (&(_, a, b), &nl))| {
                    let (r, g, bl) = oklab_to_srgb(f64::from(nl), f64::from(a), f64::from(b));
                    px[0] = (r.clamp(0.0, 1.0) * 65535.0).round() as u16;
                    px[1] = (g.clamp(0.0, 1.0) * 65535.0).round() as u16;
                    px[2] = (bl.clamp(0.0, 1.0) * 65535.0).round() as u16;
                },
            );
            let out = ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                .ok_or_else(alloc_err)?;
            image.pixels = DynamicImage::ImageRgb16(out);
        }
        DynamicImage::ImageRgba16(buf) => {
            let lab: Vec<(f32, f32, f32)> = buf
                .as_raw()
                .par_chunks_exact(4)
                .map(|px| {
                    let (l, a, b) = srgb_to_oklab(
                        f64::from(px[0]) / 65535.0,
                        f64::from(px[1]) / 65535.0,
                        f64::from(px[2]) / 65535.0,
                    );
                    (l as f32, a as f32, b as f32)
                })
                .collect();
            let l_plane: Vec<f32> = lab.par_iter().map(|p| p.0).collect();
            let eq_l = clahe_plane(&l_plane, width, height, config);
            let mut raw = buf.as_raw().clone();
            raw.par_chunks_exact_mut(4).zip(lab.par_iter().zip(eq_l.par_iter())).for_each(
                |(px, (&(_, a, b), &nl))| {
                    let (r, g, bl) = oklab_to_srgb(f64::from(nl), f64::from(a), f64::from(b));
                    px[0] = (r.clamp(0.0, 1.0) * 65535.0).round() as u16;
                    px[1] = (g.clamp(0.0, 1.0) * 65535.0).round() as u16;
                    px[2] = (bl.clamp(0.0, 1.0) * 65535.0).round() as u16;
                },
            );
            let out =
                ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?;
            image.pixels = DynamicImage::ImageRgba16(out);
        }
        DynamicImage::ImageRgb32F(buf) => {
            let lab: Vec<(f32, f32, f32)> = buf
                .as_raw()
                .par_chunks_exact(3)
                .map(|px| {
                    let (l, a, b) =
                        srgb_to_oklab(f64::from(px[0]), f64::from(px[1]), f64::from(px[2]));
                    (l as f32, a as f32, b as f32)
                })
                .collect();
            let l_plane: Vec<f32> = lab.par_iter().map(|p| p.0).collect();
            let eq_l = clahe_plane(&l_plane, width, height, config);
            let mut raw = vec![0.0f32; width * height * 3];
            raw.par_chunks_exact_mut(3).zip(lab.par_iter().zip(eq_l.par_iter())).for_each(
                |(px, (&(_, a, b), &nl))| {
                    let (r, g, bl) = oklab_to_srgb(f64::from(nl), f64::from(a), f64::from(b));
                    px[0] = r as f32;
                    px[1] = g as f32;
                    px[2] = bl as f32;
                },
            );
            let out =
                Rgb32FImage::from_raw(width as u32, height as u32, raw).ok_or_else(alloc_err)?;
            image.pixels = DynamicImage::ImageRgb32F(out);
        }
        DynamicImage::ImageRgba32F(buf) => {
            let lab: Vec<(f32, f32, f32)> = buf
                .as_raw()
                .par_chunks_exact(4)
                .map(|px| {
                    let (l, a, b) =
                        srgb_to_oklab(f64::from(px[0]), f64::from(px[1]), f64::from(px[2]));
                    (l as f32, a as f32, b as f32)
                })
                .collect();
            let l_plane: Vec<f32> = lab.par_iter().map(|p| p.0).collect();
            let eq_l = clahe_plane(&l_plane, width, height, config);
            let mut raw = buf.as_raw().clone();
            raw.par_chunks_exact_mut(4).zip(lab.par_iter().zip(eq_l.par_iter())).for_each(
                |(px, (&(_, a, b), &nl))| {
                    let (r, g, bl) = oklab_to_srgb(f64::from(nl), f64::from(a), f64::from(b));
                    px[0] = r as f32;
                    px[1] = g as f32;
                    px[2] = bl as f32;
                },
            );
            let out =
                Rgba32FImage::from_raw(width as u32, height as u32, raw).ok_or_else(alloc_err)?;
            image.pixels = DynamicImage::ImageRgba32F(out);
        }
        _ => {
            let rgba = image.pixels.to_rgba8();
            image.pixels = DynamicImage::ImageRgba8(rgba);
            return clahe(image, config);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::InputProperties;
    use image::{ExtendedColorType, GrayImage, RgbImage, RgbaImage};

    fn make_rgb_image(pixels: Vec<[u8; 3]>, w: u32, h: u32) -> Image {
        let mut img = RgbImage::new(w, h);
        for (i, p) in pixels.into_iter().enumerate() {
            img.put_pixel((i as u32) % w, (i as u32) / w, Rgb(p));
        }
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            pixels: DynamicImage::ImageRgb8(img),
            properties: InputProperties {
                filename: "test.png".into(),
                color_type: ExtendedColorType::Rgb8,
            },
        }
    }

    fn make_rgba_image(pixels: Vec<[u8; 4]>, w: u32, h: u32) -> Image {
        let mut img = RgbaImage::new(w, h);
        for (i, p) in pixels.into_iter().enumerate() {
            img.put_pixel((i as u32) % w, (i as u32) / w, Rgba(p));
        }
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            pixels: DynamicImage::ImageRgba8(img),
            properties: InputProperties {
                filename: "test.png".into(),
                color_type: ExtendedColorType::Rgba8,
            },
        }
    }

    #[test]
    fn parse_brightness_contrast_variants() {
        assert_eq!(
            BrightnessContrastConfig::parse_arg("15").unwrap(),
            BrightnessContrastConfig { brightness: 15.0, contrast: 0.0 }
        );
        assert_eq!(
            BrightnessContrastConfig::parse_arg("-10x25%").unwrap(),
            BrightnessContrastConfig { brightness: -10.0, contrast: 25.0 }
        );
        assert_eq!(
            BrightnessContrastConfig::parse_arg("x-40").unwrap(),
            BrightnessContrastConfig { brightness: 0.0, contrast: -40.0 }
        );
        assert!(BrightnessContrastConfig::parse_arg("120x0").is_err());
        assert!(BrightnessContrastConfig::parse_arg("0x-101").is_err());
        assert!(BrightnessContrastConfig::parse_arg("x").is_err());
    }

    #[test]
    fn brightness_contrast_extremes_and_alpha_preservation() {
        let mut img = make_rgba_image(vec![[50, 128, 200, 77]], 1, 1);
        brightness_contrast(
            &mut img,
            &BrightnessContrastConfig { brightness: 100.0, contrast: 0.0 },
        )
        .unwrap();
        let px = img.pixels.as_rgba8().unwrap().get_pixel(0, 0).0;
        assert_eq!(px, [255, 255, 255, 77]);

        let mut img2 = make_rgba_image(vec![[50, 128, 200, 99]], 1, 1);
        brightness_contrast(
            &mut img2,
            &BrightnessContrastConfig { brightness: -100.0, contrast: -100.0 },
        )
        .unwrap();
        let px2 = img2.pixels.as_rgba8().unwrap().get_pixel(0, 0).0;
        assert_eq!(px2, [0, 0, 0, 99]);

        let mut img3 = make_rgb_image(vec![[10, 128, 240]], 1, 1);
        brightness_contrast(
            &mut img3,
            &BrightnessContrastConfig { brightness: 0.0, contrast: -100.0 },
        )
        .unwrap();
        let px3 = img3.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        assert_eq!(px3, [128, 128, 128]);
    }

    #[test]
    fn gamma_forward_and_inverse_round_trip() {
        let mut img = make_rgb_image(vec![[64, 128, 192]], 1, 1);
        let fwd = GammaConfig::parse_arg("2.2", false).unwrap();
        let inv = GammaConfig::parse_arg("2.2", true).unwrap();
        gamma(&mut img, &fwd).unwrap();
        let brightened = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        assert!(brightened[0] > 64 && brightened[1] > 128 && brightened[2] > 192);
        gamma(&mut img, &inv).unwrap();
        let restored = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        for (a, b) in restored.iter().zip([64u8, 128, 192]) {
            assert!(a.abs_diff(b) <= 1, "expected ~{b}, got {a}");
        }
    }

    #[test]
    fn gamma_per_channel() {
        let cfg = GammaConfig::parse_arg("2.0,1.0,0.5", false).unwrap();
        let mut img = make_rgb_image(vec![[128, 128, 128]], 1, 1);
        gamma(&mut img, &cfg).unwrap();
        let px = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        assert!(px[0] > 128);
        assert_eq!(px[1], 128);
        assert!(px[2] < 128);
    }

    #[test]
    fn level_stretch_and_inverse() {
        let cfg = LevelConfig::parse_arg("20%,80%", false).unwrap();
        let mut img = make_rgb_image(vec![[51, 128, 204]], 1, 1);
        level(&mut img, &cfg).unwrap();
        let px = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        assert_eq!(px[0], 0);
        assert!(px[1].abs_diff(128) <= 2);
        assert_eq!(px[2], 255);

        let inv = LevelConfig::parse_arg("20%,80%", true).unwrap();
        level(&mut img, &inv).unwrap();
        let px2 = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        assert!(px2[0].abs_diff(51) <= 1);
        assert!(px2[2].abs_diff(204) <= 1);
    }

    #[test]
    fn level_parsing_variants() {
        let sym = LevelConfig::parse_arg("10%", false).unwrap();
        assert!((sym.black - 0.1).abs() < 1e-9);
        assert!((sym.white - 0.9).abs() < 1e-9);

        let im_pct = LevelConfig::parse_arg("10,90%,1.5", false).unwrap();
        assert!((im_pct.black - 0.1).abs() < 1e-9);
        assert!((im_pct.white - 0.9).abs() < 1e-9);
        assert!((im_pct.gamma - 1.5).abs() < 1e-9);

        assert!(LevelConfig::parse_arg("50%,50%", false).is_err());
    }

    #[test]
    fn auto_level_stretches_full_range() {
        let mut img = make_rgb_image(vec![[50, 100, 150], [100, 150, 200]], 2, 1);
        auto_level(&mut img).unwrap();
        let p0 = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        let p1 = img.pixels.as_rgb8().unwrap().get_pixel(1, 0).0;
        assert_eq!(p0[0], 0);
        assert_eq!(p1[2], 255);
    }

    #[test]
    fn auto_gamma_moves_mean_toward_midgray() {
        let mut img = make_rgb_image(vec![[40, 40, 40]; 16], 4, 4);
        auto_gamma(&mut img).unwrap();
        let p = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        assert!(p[0].abs_diff(128) <= 2, "expected ~128, got {}", p[0]);
    }

    #[test]
    fn sigmoidal_contrast_increases_and_inverts() {
        let mut img = make_rgb_image(vec![[64, 128, 192]], 1, 1);
        let inc = SigmoidalContrastConfig::parse_arg("6x50%", true).unwrap();
        let dec = SigmoidalContrastConfig::parse_arg("6x50%", false).unwrap();
        sigmoidal_contrast(&mut img, &inc).unwrap();
        let high = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        assert!(high[0] < 64);
        assert!(high[1].abs_diff(128) <= 1);
        assert!(high[2] > 192);

        sigmoidal_contrast(&mut img, &dec).unwrap();
        let back = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        for (a, b) in back.iter().zip([64u8, 128, 192]) {
            assert!(a.abs_diff(b) <= 2, "expected ~{b}, got {a}");
        }
    }

    #[test]
    fn modulate_desaturates_and_rotates_hue() {
        let mut img = make_rgb_image(vec![[255, 0, 0]], 1, 1);
        let desat = ModulateConfig::parse_arg("100,0,100").unwrap();
        modulate(&mut img, &desat).unwrap();
        let gray = img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        assert_eq!(gray[0], gray[1]);
        assert_eq!(gray[1], gray[2]);

        // Hue shift +180 degrees turns red into cyan.
        let mut img2 = make_rgb_image(vec![[255, 0, 0]], 1, 1);
        let flip_hue = ModulateConfig::parse_arg("100,100,200").unwrap();
        modulate(&mut img2, &flip_hue).unwrap();
        let cyan = img2.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        assert_eq!(cyan, [0, 255, 255]);

        // Oklch modulation also runs cleanly and changes saturation/hue.
        let mut img3 = make_rgb_image(vec![[200, 80, 60]], 1, 1);
        let oklch = ModulateConfig::parse_arg("100,0,100,oklch").unwrap();
        modulate(&mut img3, &oklch).unwrap();
        let ok_gray = img3.pixels.as_rgb8().unwrap().get_pixel(0, 0).0;
        assert!(ok_gray[0].abs_diff(ok_gray[1]) <= 1);
        assert!(ok_gray[1].abs_diff(ok_gray[2]) <= 1);
    }

    #[test]
    fn clahe_enhances_low_contrast_gradient_and_preserves_alpha() {
        let mut gray = GrayImage::new(32, 32);
        for y in 0..32 {
            for x in 0..32 {
                // Narrow dynamic range [100..131] (span 31)
                gray.put_pixel(x, y, Luma([(100 + x) as u8]));
            }
        }
        let mut img = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            pixels: DynamicImage::ImageLuma8(gray),
            properties: InputProperties {
                filename: "grad.png".into(),
                color_type: ExtendedColorType::L8,
            },
        };
        let cfg = ClaheConfig::parse_arg("25x25%+128+3.0").unwrap();
        clahe(&mut img, &cfg).unwrap();
        let out = img.pixels.as_luma8().unwrap();
        let min_v = out.as_raw().iter().copied().min().unwrap();
        let max_v = out.as_raw().iter().copied().max().unwrap();
        assert!(
            max_v - min_v > 40,
            "expected CLAHE to expand local contrast, got {min_v}..{max_v}"
        );

        // Higher clip limit expands contrast further.
        let mut img_hi = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            pixels: DynamicImage::ImageLuma8(GrayImage::from_fn(32, 32, |x, _| {
                Luma([(100 + x) as u8])
            })),
            properties: InputProperties {
                filename: "grad_hi.png".into(),
                color_type: ExtendedColorType::L8,
            },
        };
        let cfg_hi = ClaheConfig::parse_arg("50x50%+128+12.0").unwrap();
        clahe(&mut img_hi, &cfg_hi).unwrap();
        let out_hi = img_hi.pixels.as_luma8().unwrap();
        let span_hi = out_hi.as_raw().iter().copied().max().unwrap()
            - out_hi.as_raw().iter().copied().min().unwrap();
        assert!(span_hi > 120, "expected higher clip_limit span > 120, got {span_hi}");

        // Color RGBA CLAHE preserves alpha channel verbatim.
        let mut rgba = RgbaImage::from_fn(16, 16, |x, y| {
            Rgba([(80 + x * 2) as u8, (90 + y * 2) as u8, 100, 123])
        });
        let mut rgba_img = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            pixels: DynamicImage::ImageRgba8(std::mem::take(&mut rgba)),
            properties: InputProperties {
                filename: "rgba.png".into(),
                color_type: ExtendedColorType::Rgba8,
            },
        };
        clahe(&mut rgba_img, &ClaheConfig::default()).unwrap();
        for px in rgba_img.pixels.as_rgba8().unwrap().pixels() {
            assert_eq!(px[3], 123);
        }
    }

    #[test]
    fn tone_ops_preserve_16bit_depth() {
        let buf = ImageBuffer::<Rgb<u16>, Vec<u16>>::from_fn(4, 4, |x, _| {
            let v = (10000 + x * 5000) as u16;
            Rgb([v, v, v])
        });
        let mut img = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            pixels: DynamicImage::ImageRgb16(buf),
            properties: InputProperties {
                filename: "t16.png".into(),
                color_type: ExtendedColorType::Rgb16,
            },
        };
        auto_level(&mut img).unwrap();
        let out = img.pixels.as_rgb16().unwrap();
        assert_eq!(out.get_pixel(0, 0).0[0], 0);
        assert_eq!(out.get_pixel(3, 0).0[0], 65535);
    }
}
