//! 2x Directional Cubic Convolution Interpolation (DCCI) upscaling (`-dcci`).
//!
//! - Grayscale (`Luma8`, `Luma16`) and alpha planes use 1-channel DCCI.
//! - Color images (`Rgb8`, `Rgb16`, `Rgb32F`, and the RGB channels of `Rgba*`) use
//!   Shared-L1 RGB DCCI: neighbor-pair gradients are summed across R, G, and B using the
//!   city-block (L1) norm so all three channels share the same edge decision and weights.
//! - Alpha-bearing images premultiply alpha before interpolation when alpha is non-constant
//!   and unpremultiply afterward.

#![forbid(unsafe_code)]

use image::{DynamicImage, ImageBuffer};
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr,
    error::MagickError,
    image::Image,
    operations::resize::{has_constant_alpha, premultiply_alpha, unpremultiply_alpha},
    wm_err,
};

const MAX_EXPONENT: u32 = 20;
const U16_TO_U8_SCALE: u64 = 257;

/// Tuning parameters for 2x Directional Cubic Convolution Interpolation (`-dcci`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DcciConfig {
    /// Edge-dominance ratio threshold `T` (paper default: `1.15`).
    /// Higher values (e.g., `1.25`..=`1.35`) blend more often on noisy camera scans.
    pub threshold: f32,
    /// Gradient weighting exponent `k` for smooth/ambiguous areas (paper default: `5`).
    pub exponent: u32,
}

impl Default for DcciConfig {
    fn default() -> Self {
        Self { threshold: 1.15, exponent: 5 }
    }
}

impl DcciConfig {
    /// Parses `-dcci` options from `"default"`, positional `"threshold[,exponent]"`,
    /// or comma-separated `key=value` pairs (`threshold|t`, `exponent|k`).
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let s = s.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("default") {
            return Ok(Self::default());
        }

        let mut cfg = Self::default();
        let parts: Vec<&str> = s.split(',').map(str::trim).filter(|p| !p.is_empty()).collect();
        if parts.is_empty() {
            return Ok(cfg);
        }

        let has_kv = parts.iter().any(|p| p.contains('='));
        if has_kv {
            for part in parts {
                if part.eq_ignore_ascii_case("default") {
                    cfg = Self::default();
                    continue;
                }
                let (key, val) = part.split_once('=').ok_or_else(|| {
                    ArgParseErr::with_msg(format!(
                        "dcci: expected key=value pair, got `{part}`"
                    ))
                })?;
                match key.trim().to_ascii_lowercase().as_str() {
                    "threshold" | "t" => cfg.threshold = parse_threshold(val)?,
                    "exponent" | "k" => cfg.exponent = parse_exponent(val)?,
                    other => {
                        return Err(ArgParseErr::with_msg(format!(
                            "dcci: unknown option `{other}` (expected threshold, exponent)"
                        )));
                    }
                }
            }
        } else {
            if parts.len() > 2 {
                return Err(ArgParseErr::with_msg(
                    "dcci: expected 'default', 'threshold[,exponent]', or threshold=T,exponent=K",
                ));
            }
            cfg.threshold = parse_threshold(parts[0])?;
            if let Some(exp) = parts.get(1) {
                cfg.exponent = parse_exponent(exp)?;
            }
        }

        Ok(cfg)
    }
}

fn parse_threshold(val: &str) -> Result<f32, ArgParseErr> {
    let t: f32 = val
        .trim()
        .parse()
        .map_err(|_| ArgParseErr::with_msg(format!("dcci: invalid threshold `{val}`")))?;
    if !t.is_finite() || t < 1.0 {
        return Err(ArgParseErr::with_msg(format!(
            "dcci: threshold must be a finite number >= 1.0, got `{val}`"
        )));
    }
    Ok(t)
}

fn parse_exponent(val: &str) -> Result<u32, ArgParseErr> {
    let k: u32 = val
        .trim()
        .parse()
        .map_err(|_| ArgParseErr::with_msg(format!("dcci: invalid exponent `{val}`")))?;
    if k > MAX_EXPONENT {
        return Err(ArgParseErr::with_msg(format!(
            "dcci: exponent must be in 0..={MAX_EXPONENT}, got `{val}`"
        )));
    }
    Ok(k)
}

/// Implements `-dcci` 2x upscaling across all supported [`DynamicImage`] formats.
pub fn dcci(image: &mut Image, config: &DcciConfig) -> Result<(), MagickError> {
    let src_w = image.pixels.width();
    let src_h = image.pixels.height();
    let dst_w = src_w.checked_mul(2).ok_or_else(|| wm_err!("dcci: output width overflow"))?;
    let dst_h = src_h.checked_mul(2).ok_or_else(|| wm_err!("dcci: output height overflow"))?;
    let w = src_w as usize;
    let h = src_h as usize;

    let _ = (dst_w as usize)
        .checked_mul(dst_h as usize)
        .ok_or_else(|| wm_err!("dcci: output buffer size overflow"))?;

    if w == 0 || h == 0 {
        return Ok(());
    }

    let constant_alpha = has_constant_alpha(&image.pixels);
    let premultiplied = if !constant_alpha {
        premultiply_alpha(&mut image.pixels)
    } else {
        false
    };

    let thresh_q10 = threshold_to_q10(config.threshold);
    let exponent = config.exponent;

    match &mut image.pixels {
        DynamicImage::ImageLuma8(src) => {
            let out = upscale_plane_u8(src.as_raw(), w, h, thresh_q10, exponent);
            *src = ImageBuffer::from_raw(dst_w, dst_h, out).expect("dcci luma8 buffer size");
        }
        DynamicImage::ImageLumaA8(src) => {
            let (luma, alpha) = split_la(src.as_raw());
            let out_luma = upscale_plane_u8(&luma, w, h, thresh_q10, exponent);
            let out_alpha = if constant_alpha {
                vec![alpha[0]; (dst_w as usize) * (dst_h as usize)]
            } else {
                upscale_plane_u8(&alpha, w, h, thresh_q10, exponent)
            };
            let out = join_la(&out_luma, &out_alpha);
            *src = ImageBuffer::from_raw(dst_w, dst_h, out).expect("dcci lumaa8 buffer size");
        }
        DynamicImage::ImageRgb8(src) => {
            let out = upscale_rgb_u8(src.as_raw(), w, h, thresh_q10, exponent);
            *src = ImageBuffer::from_raw(dst_w, dst_h, out).expect("dcci rgb8 buffer size");
        }
        DynamicImage::ImageRgba8(src) => {
            let (rgb, alpha) = split_rgba(src.as_raw());
            let out_rgb = upscale_rgb_u8(&rgb, w, h, thresh_q10, exponent);
            let out_alpha = if constant_alpha {
                vec![alpha[0]; (dst_w as usize) * (dst_h as usize)]
            } else {
                upscale_plane_u8(&alpha, w, h, thresh_q10, exponent)
            };
            let out = join_rgba(&out_rgb, &out_alpha);
            *src = ImageBuffer::from_raw(dst_w, dst_h, out).expect("dcci rgba8 buffer size");
        }
        DynamicImage::ImageLuma16(src) => {
            let out = upscale_plane_u16(src.as_raw(), w, h, thresh_q10, exponent);
            *src = ImageBuffer::from_raw(dst_w, dst_h, out).expect("dcci luma16 buffer size");
        }
        DynamicImage::ImageLumaA16(src) => {
            let (luma, alpha) = split_la(src.as_raw());
            let out_luma = upscale_plane_u16(&luma, w, h, thresh_q10, exponent);
            let out_alpha = if constant_alpha {
                vec![alpha[0]; (dst_w as usize) * (dst_h as usize)]
            } else {
                upscale_plane_u16(&alpha, w, h, thresh_q10, exponent)
            };
            let out = join_la(&out_luma, &out_alpha);
            *src = ImageBuffer::from_raw(dst_w, dst_h, out).expect("dcci lumaa16 buffer size");
        }
        DynamicImage::ImageRgb16(src) => {
            let out = upscale_rgb_u16(src.as_raw(), w, h, thresh_q10, exponent);
            *src = ImageBuffer::from_raw(dst_w, dst_h, out).expect("dcci rgb16 buffer size");
        }
        DynamicImage::ImageRgba16(src) => {
            let (rgb, alpha) = split_rgba(src.as_raw());
            let out_rgb = upscale_rgb_u16(&rgb, w, h, thresh_q10, exponent);
            let out_alpha = if constant_alpha {
                vec![alpha[0]; (dst_w as usize) * (dst_h as usize)]
            } else {
                upscale_plane_u16(&alpha, w, h, thresh_q10, exponent)
            };
            let out = join_rgba(&out_rgb, &out_alpha);
            *src = ImageBuffer::from_raw(dst_w, dst_h, out).expect("dcci rgba16 buffer size");
        }
        DynamicImage::ImageRgb32F(src) => {
            let out = upscale_rgb_f32(src.as_raw(), w, h, config.threshold.max(1.0), exponent);
            *src = ImageBuffer::from_raw(dst_w, dst_h, out).expect("dcci rgb32f buffer size");
        }
        DynamicImage::ImageRgba32F(src) => {
            let (rgb, alpha) = split_rgba(src.as_raw());
            let out_rgb = upscale_rgb_f32(&rgb, w, h, config.threshold.max(1.0), exponent);
            let out_alpha = if constant_alpha {
                vec![alpha[0]; (dst_w as usize) * (dst_h as usize)]
            } else {
                upscale_plane_f32(&alpha, w, h, config.threshold.max(1.0), exponent)
            };
            let out = join_rgba(&out_rgb, &out_alpha);
            *src = ImageBuffer::from_raw(dst_w, dst_h, out).expect("dcci rgba32f buffer size");
        }
        _ => return Err(wm_err!("dcci: unsupported pixel format")),
    }

    if premultiplied {
        unpremultiply_alpha(&mut image.pixels);
    }

    Ok(())
}

/// Converts threshold `T` to Q10 fixed-point (`1024 = 1.0`). Returns `None` when `T` exceeds
/// `u32::MAX / 1024`, in which case directional hard-selection can never trigger for `u8`/`u16`.
#[inline]
fn threshold_to_q10(threshold: f32) -> Option<u64> {
    let scaled = (threshold.max(1.0) as f64) * 1024.0 + 0.5;
    if !scaled.is_finite() || scaled > u32::MAX as f64 {
        None
    } else {
        Some(scaled as u64)
    }
}

#[inline]
fn split_la<T: Copy>(src: &[T]) -> (Vec<T>, Vec<T>) {
    let count = src.len() / 2;
    let mut luma = Vec::with_capacity(count);
    let mut alpha = Vec::with_capacity(count);
    for &[l, a] in src.as_chunks::<2>().0 {
        luma.push(l);
        alpha.push(a);
    }
    (luma, alpha)
}

#[inline]
fn join_la<T: Copy>(luma: &[T], alpha: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(luma.len() * 2);
    for (&l, &a) in luma.iter().zip(alpha.iter()) {
        out.push(l);
        out.push(a);
    }
    out
}

#[inline]
fn split_rgba<T: Copy>(src: &[T]) -> (Vec<T>, Vec<T>) {
    let count = src.len() / 4;
    let mut rgb = Vec::with_capacity(count * 3);
    let mut alpha = Vec::with_capacity(count);
    for &[r, g, b, a] in src.as_chunks::<4>().0 {
        rgb.push(r);
        rgb.push(g);
        rgb.push(b);
        alpha.push(a);
    }
    (rgb, alpha)
}

#[inline]
fn join_rgba<T: Copy>(rgb: &[T], alpha: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(alpha.len() * 4);
    for (&[r, g, b], &a) in rgb.as_chunks::<3>().0.iter().zip(alpha.iter()) {
        out.push(r);
        out.push(g);
        out.push(b);
        out.push(a);
    }
    out
}

// -----------------------------------------------------------------------------
// Shared math helpers
// -----------------------------------------------------------------------------

/// Computes `base^exp` without calling `f32::powf`.
#[inline(always)]
fn fast_pow_u32_f32(mut base: f32, mut exp: u32) -> f32 {
    if exp == 5 {
        let b2 = base * base;
        return b2 * b2 * base;
    }
    let mut acc = 1.0_f32;
    while exp != 0 {
        if (exp & 1) != 0 {
            acc *= base;
        }
        exp >>= 1;
        if exp != 0 {
            base *= base;
        }
    }
    acc
}

/// Computes `base^exp` in `f64` without calling `f64::powf`.
#[inline(always)]
fn fast_pow_u32_f64(mut base: f64, mut exp: u32) -> f64 {
    if exp == 5 {
        let b2 = base * base;
        return b2 * b2 * base;
    }
    let mut acc = 1.0_f64;
    while exp != 0 {
        if (exp & 1) != 0 {
            acc *= base;
        }
        exp >>= 1;
        if exp != 0 {
            base *= base;
        }
    }
    acc
}

#[derive(Clone, Copy)]
struct Diamond16<T> {
    n_0_m3: T,
    n_m1_m2: T,
    n_p1_m2: T,
    n_m2_m1: T,
    n_0_m1: T,
    n_p2_m1: T,
    n_m3_0: T,
    n_m1_0: T,
    n_p1_0: T,
    n_p3_0: T,
    n_m2_p1: T,
    n_0_p1: T,
    n_p2_p1: T,
    n_m1_p2: T,
    n_p1_p2: T,
    n_0_p3: T,
}

#[inline(always)]
fn cubic_x16_i32(a: i32, b: i32, c: i32, d: i32) -> i32 {
    -a + 9 * (b + c) - d
}

#[inline(always)]
fn cubic_f32(a: f32, b: f32, c: f32, d: f32) -> f32 {
    (-a + 9.0 * (b + c) - d) * (1.0 / 16.0)
}

#[inline(always)]
fn l1_rgb_i32(a: [i32; 3], b: [i32; 3]) -> u64 {
    (a[0] - b[0]).unsigned_abs() as u64
        + (a[1] - b[1]).unsigned_abs() as u64
        + (a[2] - b[2]).unsigned_abs() as u64
}

#[inline(always)]
fn l1_rgb_f32(a: [f32; 3], b: [f32; 3]) -> f64 {
    (a[0] - b[0]).abs() as f64 + (a[1] - b[1]).abs() as f64 + (a[2] - b[2]).abs() as f64
}

/// Direction decision for integer-scaled gradients (`g1`, `g2`) with per-channel bias.
#[derive(Clone, Copy)]
enum DirectionChoice {
    Dir1,
    Dir2,
    Blend { w1: f64, w2: f64 },
}

#[inline(always)]
fn decide_direction_int(
    g_along_dir1: u64,
    g_along_dir2: u64,
    bias: u64,
    g_scale: f64,
    thresh_q10: Option<u64>,
    exponent: u32,
) -> DirectionChoice {
    if (g_along_dir1 | g_along_dir2) == 0 {
        return DirectionChoice::Dir1;
    }

    if let Some(tq10) = thresh_q10 {
        let d1 = bias + g_along_dir1;
        let d2 = bias + g_along_dir2;
        if (d2 << 10) > d1 * tq10 {
            return DirectionChoice::Dir1;
        }
        if (d1 << 10) > d2 * tq10 {
            return DirectionChoice::Dir2;
        }
    }

    let w1 = 1.0 + fast_pow_u32_f64(g_along_dir2 as f64 * g_scale, exponent);
    let w2 = 1.0 + fast_pow_u32_f64(g_along_dir1 as f64 * g_scale, exponent);
    if !w1.is_finite() || !w2.is_finite() {
        return if g_along_dir1 <= g_along_dir2 {
            DirectionChoice::Dir1
        } else {
            DirectionChoice::Dir2
        };
    }
    DirectionChoice::Blend { w1, w2 }
}

/// Direction decision for `f32` gradients normalized to 8-bit units (`* 255.0`).
#[inline(always)]
fn decide_direction_f32(
    g_along_dir1: f64,
    g_along_dir2: f64,
    bias: f64,
    channel_inv: f64,
    threshold: f64,
    exponent: u32,
) -> DirectionChoice {
    let g1 = g_along_dir1 * 255.0;
    let g2 = g_along_dir2 * 255.0;
    if g1 == 0.0 && g2 == 0.0 {
        return DirectionChoice::Dir1;
    }

    let d1 = bias + g1;
    let d2 = bias + g2;
    if d2 > d1 * threshold {
        return DirectionChoice::Dir1;
    }
    if d1 > d2 * threshold {
        return DirectionChoice::Dir2;
    }

    let w1 = 1.0 + fast_pow_u32_f64(g2 * channel_inv, exponent);
    let w2 = 1.0 + fast_pow_u32_f64(g1 * channel_inv, exponent);
    if !w1.is_finite() || !w2.is_finite() {
        return if g1 <= g2 { DirectionChoice::Dir1 } else { DirectionChoice::Dir2 };
    }
    DirectionChoice::Blend { w1, w2 }
}

/// Exact `u8` 1-channel resolver matching the reference `dcci.rs` arithmetic.
#[inline(always)]
fn resolve_direction_u8(
    p_dir1_x16: i32,
    p_dir2_x16: i32,
    g_along_dir1: u32,
    g_along_dir2: u32,
    thresh_q10: Option<u64>,
    exponent: u32,
) -> u8 {
    if (g_along_dir1 | g_along_dir2) == 0 {
        return ((p_dir1_x16 + 8) >> 4).clamp(0, 255) as u8;
    }

    if let Some(tq10) = thresh_q10 {
        let d1 = 1 + g_along_dir1 as u64;
        let d2 = 1 + g_along_dir2 as u64;
        if (d2 << 10) > d1 * tq10 {
            return ((p_dir1_x16 + 8) >> 4).clamp(0, 255) as u8;
        }
        if (d1 << 10) > d2 * tq10 {
            return ((p_dir2_x16 + 8) >> 4).clamp(0, 255) as u8;
        }
    }

    let w_dir1 = 1.0 + fast_pow_u32_f32(g_along_dir2 as f32, exponent);
    let w_dir2 = 1.0 + fast_pow_u32_f32(g_along_dir1 as f32, exponent);
    if !w_dir1.is_finite() || !w_dir2.is_finite() {
        let p = if g_along_dir1 <= g_along_dir2 { p_dir1_x16 } else { p_dir2_x16 };
        return ((p + 8) >> 4).clamp(0, 255) as u8;
    }

    let num = w_dir1 * (p_dir1_x16 as f32) + w_dir2 * (p_dir2_x16 as f32);
    let den = 16.0 * (w_dir1 + w_dir2);
    let blended = (num / den).clamp(0.0, 255.0);
    (blended + 0.5) as u8
}

#[inline(always)]
fn apply_int_x16(choice: DirectionChoice, p1: i32, p2: i32, max_val: i32) -> i32 {
    match choice {
        DirectionChoice::Dir1 => ((p1 + 8) >> 4).clamp(0, max_val),
        DirectionChoice::Dir2 => ((p2 + 8) >> 4).clamp(0, max_val),
        DirectionChoice::Blend { w1, w2 } => {
            let num = w1 * (p1 as f64) + w2 * (p2 as f64);
            let den = 16.0 * (w1 + w2);
            ((num / den).clamp(0.0, max_val as f64) + 0.5) as i32
        }
    }
}

#[inline(always)]
fn apply_f32(choice: DirectionChoice, p1: f32, p2: f32, lo: f32, hi: f32) -> f32 {
    let val = match choice {
        DirectionChoice::Dir1 => p1,
        DirectionChoice::Dir2 => p2,
        DirectionChoice::Blend { w1, w2 } => {
            ((w1 * p1 as f64 + w2 * p2 as f64) / (w1 + w2)) as f32
        }
    };
    val.clamp(lo, hi)
}

#[inline(always)]
fn load_diamond_clamped<T: Copy>(
    src: &[T],
    diag: &[T],
    w: isize,
    h: isize,
    i: isize,
    j: isize,
) -> Diamond16<T> {
    let get = |dx: isize, dy: isize| {
        let x_hr = i + dx;
        let y_hr = j + dy;
        let cx = (x_hr >> 1).clamp(0, w - 1) as usize;
        let cy = (y_hr >> 1).clamp(0, h - 1) as usize;
        let idx = cy * (w as usize) + cx;
        if (x_hr & 1) == 0 { src[idx] } else { diag[idx] }
    };
    Diamond16 {
        n_0_m3: get(0, -3),
        n_m1_m2: get(-1, -2),
        n_p1_m2: get(1, -2),
        n_m2_m1: get(-2, -1),
        n_0_m1: get(0, -1),
        n_p2_m1: get(2, -1),
        n_m3_0: get(-3, 0),
        n_m1_0: get(-1, 0),
        n_p1_0: get(1, 0),
        n_p3_0: get(3, 0),
        n_m2_p1: get(-2, 1),
        n_0_p1: get(0, 1),
        n_p2_p1: get(2, 1),
        n_m1_p2: get(-1, 2),
        n_p1_p2: get(1, 2),
        n_0_p3: get(0, 3),
    }
}

#[inline(always)]
fn load_diamond_rgb_clamped<T: Copy>(
    src: &[T],
    diag: &[T],
    w: isize,
    h: isize,
    i: isize,
    j: isize,
    to_px: impl Fn(T, T, T) -> [i32; 3],
) -> Diamond16<[i32; 3]> {
    let get = |dx: isize, dy: isize| {
        let x_hr = i + dx;
        let y_hr = j + dy;
        let cx = (x_hr >> 1).clamp(0, w - 1) as usize;
        let cy = (y_hr >> 1).clamp(0, h - 1) as usize;
        let base = (cy * (w as usize) + cx) * 3;
        let buf = if (x_hr & 1) == 0 { src } else { diag };
        to_px(buf[base], buf[base + 1], buf[base + 2])
    };
    Diamond16 {
        n_0_m3: get(0, -3),
        n_m1_m2: get(-1, -2),
        n_p1_m2: get(1, -2),
        n_m2_m1: get(-2, -1),
        n_0_m1: get(0, -1),
        n_p2_m1: get(2, -1),
        n_m3_0: get(-3, 0),
        n_m1_0: get(-1, 0),
        n_p1_0: get(1, 0),
        n_p3_0: get(3, 0),
        n_m2_p1: get(-2, 1),
        n_0_p1: get(0, 1),
        n_p2_p1: get(2, 1),
        n_m1_p2: get(-1, 2),
        n_p1_p2: get(1, 2),
        n_0_p3: get(0, 3),
    }
}

/// Loads a 7x7 interior diamond for even HR row `j = 2y`, odd HR column `i = 2x + 1`.
/// Requires `y in 2..h-1` and `x in 1..w-2`.
#[inline(always)]
fn load_diamond_even_row_interior<T: Copy>(
    src: &[T],
    diag: &[T],
    w: usize,
    x: usize,
    y: usize,
) -> Diamond16<T> {
    let sm1 = &src[(y - 1) * w..];
    let s0 = &src[y * w..];
    let sp1 = &src[(y + 1) * w..];
    let dm2 = &diag[(y - 2) * w..];
    let dm1 = &diag[(y - 1) * w..];
    let d0 = &diag[y * w..];
    let dp1 = &diag[(y + 1) * w..];

    Diamond16 {
        n_0_m3: dm2[x],
        n_m1_m2: sm1[x],
        n_p1_m2: sm1[x + 1],
        n_m2_m1: dm1[x - 1],
        n_0_m1: dm1[x],
        n_p2_m1: dm1[x + 1],
        n_m3_0: s0[x - 1],
        n_m1_0: s0[x],
        n_p1_0: s0[x + 1],
        n_p3_0: s0[x + 2],
        n_m2_p1: d0[x - 1],
        n_0_p1: d0[x],
        n_p2_p1: d0[x + 1],
        n_m1_p2: sp1[x],
        n_p1_p2: sp1[x + 1],
        n_0_p3: dp1[x],
    }
}

/// Loads a 7x7 interior diamond for odd HR row `j = 2y + 1`, even HR column `i = 2x`.
/// Requires `y in 1..h-2` and `x in 2..w-1`.
#[inline(always)]
fn load_diamond_odd_row_interior<T: Copy>(
    src: &[T],
    diag: &[T],
    w: usize,
    x: usize,
    y: usize,
) -> Diamond16<T> {
    let sm1 = &src[(y - 1) * w..];
    let s0 = &src[y * w..];
    let sp1 = &src[(y + 1) * w..];
    let sp2 = &src[(y + 2) * w..];
    let dm1 = &diag[(y - 1) * w..];
    let d0 = &diag[y * w..];
    let dp1 = &diag[(y + 1) * w..];

    Diamond16 {
        n_0_m3: sm1[x],
        n_m1_m2: dm1[x - 1],
        n_p1_m2: dm1[x],
        n_m2_m1: s0[x - 1],
        n_0_m1: s0[x],
        n_p2_m1: s0[x + 1],
        n_m3_0: d0[x - 2],
        n_m1_0: d0[x - 1],
        n_p1_0: d0[x],
        n_p3_0: d0[x + 1],
        n_m2_p1: sp1[x - 1],
        n_0_p1: sp1[x],
        n_p2_p1: sp1[x + 1],
        n_m1_p2: dp1[x - 1],
        n_p1_p2: dp1[x],
        n_0_p3: sp2[x],
    }
}

#[inline(always)]
fn gradients_pass1_scalar(p: [[i32; 4]; 4]) -> (u32, u32) {
    let g_up_right = (p[0][1] - p[1][0]).unsigned_abs()
        + (p[0][2] - p[1][1]).unsigned_abs()
        + (p[0][3] - p[1][2]).unsigned_abs()
        + (p[1][1] - p[2][0]).unsigned_abs()
        + (p[1][2] - p[2][1]).unsigned_abs()
        + (p[1][3] - p[2][2]).unsigned_abs()
        + (p[2][1] - p[3][0]).unsigned_abs()
        + (p[2][2] - p[3][1]).unsigned_abs()
        + (p[2][3] - p[3][2]).unsigned_abs();

    let g_down_right = (p[0][0] - p[1][1]).unsigned_abs()
        + (p[0][1] - p[1][2]).unsigned_abs()
        + (p[0][2] - p[1][3]).unsigned_abs()
        + (p[1][0] - p[2][1]).unsigned_abs()
        + (p[1][1] - p[2][2]).unsigned_abs()
        + (p[1][2] - p[2][3]).unsigned_abs()
        + (p[2][0] - p[3][1]).unsigned_abs()
        + (p[2][1] - p[3][2]).unsigned_abs()
        + (p[2][2] - p[3][3]).unsigned_abs();

    (g_up_right, g_down_right)
}

#[inline(always)]
fn gradients_pass2_scalar(d: Diamond16<i32>) -> (u32, u32) {
    let g_horiz = (d.n_p1_m2 - d.n_m1_m2).unsigned_abs()
        + (d.n_0_m1 - d.n_m2_m1).unsigned_abs()
        + (d.n_p2_m1 - d.n_0_m1).unsigned_abs()
        + (d.n_m1_0 - d.n_m3_0).unsigned_abs()
        + (d.n_p1_0 - d.n_m1_0).unsigned_abs()
        + (d.n_p3_0 - d.n_p1_0).unsigned_abs()
        + (d.n_0_p1 - d.n_m2_p1).unsigned_abs()
        + (d.n_p2_p1 - d.n_0_p1).unsigned_abs()
        + (d.n_p1_p2 - d.n_m1_p2).unsigned_abs();

    let g_vert = (d.n_m2_p1 - d.n_m2_m1).unsigned_abs()
        + (d.n_m1_0 - d.n_m1_m2).unsigned_abs()
        + (d.n_m1_p2 - d.n_m1_0).unsigned_abs()
        + (d.n_0_m1 - d.n_0_m3).unsigned_abs()
        + (d.n_0_p1 - d.n_0_m1).unsigned_abs()
        + (d.n_0_p3 - d.n_0_p1).unsigned_abs()
        + (d.n_p1_0 - d.n_p1_m2).unsigned_abs()
        + (d.n_p1_p2 - d.n_p1_0).unsigned_abs()
        + (d.n_p2_p1 - d.n_p2_m1).unsigned_abs();

    (g_horiz, g_vert)
}

#[inline(always)]
fn gradients_pass1_rgb_int(p: [[[i32; 3]; 4]; 4]) -> (u64, u64) {
    let g_up_right = l1_rgb_i32(p[0][1], p[1][0])
        + l1_rgb_i32(p[0][2], p[1][1])
        + l1_rgb_i32(p[0][3], p[1][2])
        + l1_rgb_i32(p[1][1], p[2][0])
        + l1_rgb_i32(p[1][2], p[2][1])
        + l1_rgb_i32(p[1][3], p[2][2])
        + l1_rgb_i32(p[2][1], p[3][0])
        + l1_rgb_i32(p[2][2], p[3][1])
        + l1_rgb_i32(p[2][3], p[3][2]);

    let g_down_right = l1_rgb_i32(p[0][0], p[1][1])
        + l1_rgb_i32(p[0][1], p[1][2])
        + l1_rgb_i32(p[0][2], p[1][3])
        + l1_rgb_i32(p[1][0], p[2][1])
        + l1_rgb_i32(p[1][1], p[2][2])
        + l1_rgb_i32(p[1][2], p[2][3])
        + l1_rgb_i32(p[2][0], p[3][1])
        + l1_rgb_i32(p[2][1], p[3][2])
        + l1_rgb_i32(p[2][2], p[3][3]);

    (g_up_right, g_down_right)
}

#[inline(always)]
fn gradients_pass2_rgb_int(d: Diamond16<[i32; 3]>) -> (u64, u64) {
    let g_horiz = l1_rgb_i32(d.n_p1_m2, d.n_m1_m2)
        + l1_rgb_i32(d.n_0_m1, d.n_m2_m1)
        + l1_rgb_i32(d.n_p2_m1, d.n_0_m1)
        + l1_rgb_i32(d.n_m1_0, d.n_m3_0)
        + l1_rgb_i32(d.n_p1_0, d.n_m1_0)
        + l1_rgb_i32(d.n_p3_0, d.n_p1_0)
        + l1_rgb_i32(d.n_0_p1, d.n_m2_p1)
        + l1_rgb_i32(d.n_p2_p1, d.n_0_p1)
        + l1_rgb_i32(d.n_p1_p2, d.n_m1_p2);

    let g_vert = l1_rgb_i32(d.n_m2_p1, d.n_m2_m1)
        + l1_rgb_i32(d.n_m1_0, d.n_m1_m2)
        + l1_rgb_i32(d.n_m1_p2, d.n_m1_0)
        + l1_rgb_i32(d.n_0_m1, d.n_0_m3)
        + l1_rgb_i32(d.n_0_p1, d.n_0_m1)
        + l1_rgb_i32(d.n_0_p3, d.n_0_p1)
        + l1_rgb_i32(d.n_p1_0, d.n_p1_m2)
        + l1_rgb_i32(d.n_p1_p2, d.n_p1_0)
        + l1_rgb_i32(d.n_p2_p1, d.n_p2_m1);

    (g_horiz, g_vert)
}

#[inline(always)]
fn eval_pass1_scalar_u8(p: [[i32; 4]; 4], thresh_q10: Option<u64>, exponent: u32) -> u8 {
    let p_up_right_x16 = cubic_x16_i32(p[3][0], p[2][1], p[1][2], p[0][3]);
    let p_down_right_x16 = cubic_x16_i32(p[0][0], p[1][1], p[2][2], p[3][3]);
    let (g_up_right, g_down_right) = gradients_pass1_scalar(p);
    resolve_direction_u8(
        p_up_right_x16,
        p_down_right_x16,
        g_up_right,
        g_down_right,
        thresh_q10,
        exponent,
    )
}

#[inline(always)]
fn eval_pass2_scalar_u8(d: Diamond16<i32>, thresh_q10: Option<u64>, exponent: u32) -> u8 {
    let p_horiz_x16 = cubic_x16_i32(d.n_m3_0, d.n_m1_0, d.n_p1_0, d.n_p3_0);
    let p_vert_x16 = cubic_x16_i32(d.n_0_m3, d.n_0_m1, d.n_0_p1, d.n_0_p3);
    let (g_horiz, g_vert) = gradients_pass2_scalar(d);
    resolve_direction_u8(p_horiz_x16, p_vert_x16, g_horiz, g_vert, thresh_q10, exponent)
}

#[inline(always)]
fn eval_pass1_scalar_u16(p: [[i32; 4]; 4], thresh_q10: Option<u64>, exponent: u32) -> u16 {
    let p_up_right_x16 = cubic_x16_i32(p[3][0], p[2][1], p[1][2], p[0][3]);
    let p_down_right_x16 = cubic_x16_i32(p[0][0], p[1][1], p[2][2], p[3][3]);
    let (g_up_right, g_down_right) = gradients_pass1_scalar(p);
    let choice = decide_direction_int(
        g_up_right as u64,
        g_down_right as u64,
        U16_TO_U8_SCALE,
        1.0 / U16_TO_U8_SCALE as f64,
        thresh_q10,
        exponent,
    );
    apply_int_x16(choice, p_up_right_x16, p_down_right_x16, 65535) as u16
}

#[inline(always)]
fn eval_pass2_scalar_u16(d: Diamond16<i32>, thresh_q10: Option<u64>, exponent: u32) -> u16 {
    let p_horiz_x16 = cubic_x16_i32(d.n_m3_0, d.n_m1_0, d.n_p1_0, d.n_p3_0);
    let p_vert_x16 = cubic_x16_i32(d.n_0_m3, d.n_0_m1, d.n_0_p1, d.n_0_p3);
    let (g_horiz, g_vert) = gradients_pass2_scalar(d);
    let choice = decide_direction_int(
        g_horiz as u64,
        g_vert as u64,
        U16_TO_U8_SCALE,
        1.0 / U16_TO_U8_SCALE as f64,
        thresh_q10,
        exponent,
    );
    apply_int_x16(choice, p_horiz_x16, p_vert_x16, 65535) as u16
}

#[inline(always)]
fn eval_pass1_rgb_int<T>(
    p: [[[i32; 3]; 4]; 4],
    bias: u64,
    g_scale: f64,
    max_val: i32,
    thresh_q10: Option<u64>,
    exponent: u32,
    from_i32: impl Fn(i32) -> T,
) -> [T; 3] {
    let (g_up_right, g_down_right) = gradients_pass1_rgb_int(p);
    let choice = decide_direction_int(g_up_right, g_down_right, bias, g_scale, thresh_q10, exponent);
    let r = apply_int_x16(
        choice,
        cubic_x16_i32(p[3][0][0], p[2][1][0], p[1][2][0], p[0][3][0]),
        cubic_x16_i32(p[0][0][0], p[1][1][0], p[2][2][0], p[3][3][0]),
        max_val,
    );
    let g = apply_int_x16(
        choice,
        cubic_x16_i32(p[3][0][1], p[2][1][1], p[1][2][1], p[0][3][1]),
        cubic_x16_i32(p[0][0][1], p[1][1][1], p[2][2][1], p[3][3][1]),
        max_val,
    );
    let b = apply_int_x16(
        choice,
        cubic_x16_i32(p[3][0][2], p[2][1][2], p[1][2][2], p[0][3][2]),
        cubic_x16_i32(p[0][0][2], p[1][1][2], p[2][2][2], p[3][3][2]),
        max_val,
    );
    [from_i32(r), from_i32(g), from_i32(b)]
}

#[inline(always)]
fn eval_pass2_rgb_int<T>(
    d: Diamond16<[i32; 3]>,
    bias: u64,
    g_scale: f64,
    max_val: i32,
    thresh_q10: Option<u64>,
    exponent: u32,
    from_i32: impl Fn(i32) -> T,
) -> [T; 3] {
    let (g_horiz, g_vert) = gradients_pass2_rgb_int(d);
    let choice = decide_direction_int(g_horiz, g_vert, bias, g_scale, thresh_q10, exponent);
    let r = apply_int_x16(
        choice,
        cubic_x16_i32(d.n_m3_0[0], d.n_m1_0[0], d.n_p1_0[0], d.n_p3_0[0]),
        cubic_x16_i32(d.n_0_m3[0], d.n_0_m1[0], d.n_0_p1[0], d.n_0_p3[0]),
        max_val,
    );
    let g = apply_int_x16(
        choice,
        cubic_x16_i32(d.n_m3_0[1], d.n_m1_0[1], d.n_p1_0[1], d.n_p3_0[1]),
        cubic_x16_i32(d.n_0_m3[1], d.n_0_m1[1], d.n_0_p1[1], d.n_0_p3[1]),
        max_val,
    );
    let b = apply_int_x16(
        choice,
        cubic_x16_i32(d.n_m3_0[2], d.n_m1_0[2], d.n_p1_0[2], d.n_p3_0[2]),
        cubic_x16_i32(d.n_0_m3[2], d.n_0_m1[2], d.n_0_p1[2], d.n_0_p3[2]),
        max_val,
    );
    [from_i32(r), from_i32(g), from_i32(b)]
}

// -----------------------------------------------------------------------------
// 1-channel integer upscalers (Luma8 / Luma16 / alpha planes)
// -----------------------------------------------------------------------------

fn upscale_plane_u8(
    src: &[u8],
    width: usize,
    height: usize,
    thresh_q10: Option<u64>,
    exponent: u32,
) -> Vec<u8> {
    upscale_plane_generic(
        src,
        width,
        height,
        |v| v as i32,
        |p| eval_pass1_scalar_u8(p, thresh_q10, exponent),
        |d| eval_pass2_scalar_u8(d, thresh_q10, exponent),
    )
}

fn upscale_plane_u16(
    src: &[u16],
    width: usize,
    height: usize,
    thresh_q10: Option<u64>,
    exponent: u32,
) -> Vec<u16> {
    upscale_plane_generic(
        src,
        width,
        height,
        |v| v as i32,
        |p| eval_pass1_scalar_u16(p, thresh_q10, exponent),
        |d| eval_pass2_scalar_u16(d, thresh_q10, exponent),
    )
}

fn upscale_plane_generic<T>(
    src: &[T],
    width: usize,
    height: usize,
    to_i32: impl Fn(T) -> i32 + Sync,
    eval1: impl Fn([[i32; 4]; 4]) -> T + Sync,
    eval2: impl Fn(Diamond16<i32>) -> T + Sync,
) -> Vec<T>
where
    T: Copy + Default + Send + Sync,
{
    let dst_w = width * 2;
    let dst_h = height * 2;
    let w_i = width as isize;
    let h_i = height as isize;

    // Pass 1: diagonal centers (2x + 1, 2y + 1) stored compactly in `diag` (width * height).
    let mut diag = vec![T::default(); width * height];
    diag.par_chunks_mut(width).enumerate().for_each(|(y, diag_row)| {
        let interior_y = height >= 4 && y >= 1 && y < height - 2;
        if !interior_y {
            for (x, out) in diag_row.iter_mut().enumerate() {
                let block = load_lr_4x4_clamped(src, width, w_i, h_i, x as isize, y as isize, &to_i32);
                *out = eval1(block);
            }
        } else {
            let rm1 = &src[(y - 1) * width..y * width];
            let r0 = &src[y * width..(y + 1) * width];
            let rp1 = &src[(y + 1) * width..(y + 2) * width];
            let rp2 = &src[(y + 2) * width..(y + 3) * width];

            diag_row[0] = eval1(load_lr_4x4_clamped(src, width, w_i, h_i, 0, y as isize, &to_i32));
            for x in 1..(width - 2) {
                let s0 = &rm1[x - 1..x + 3];
                let s1 = &r0[x - 1..x + 3];
                let s2 = &rp1[x - 1..x + 3];
                let s3 = &rp2[x - 1..x + 3];
                let block = [
                    [to_i32(s0[0]), to_i32(s0[1]), to_i32(s0[2]), to_i32(s0[3])],
                    [to_i32(s1[0]), to_i32(s1[1]), to_i32(s1[2]), to_i32(s1[3])],
                    [to_i32(s2[0]), to_i32(s2[1]), to_i32(s2[2]), to_i32(s2[3])],
                    [to_i32(s3[0]), to_i32(s3[1]), to_i32(s3[2]), to_i32(s3[3])],
                ];
                diag_row[x] = eval1(block);
            }
            for (x, out) in diag_row.iter_mut().enumerate().skip(width - 2) {
                *out =
                    eval1(load_lr_4x4_clamped(src, width, w_i, h_i, x as isize, y as isize, &to_i32));
            }
        }
    });

    // Combined Pass 0 + Pass 2: every HR row reads only immutable `src` and `diag`.
    let mut dst = vec![T::default(); dst_w * dst_h];
    dst.par_chunks_mut(dst_w).enumerate().for_each(|(j, dst_row)| {
        let y = j >> 1;
        if (j & 1) == 0 {
            let src_row = &src[y * width..(y + 1) * width];
            let interior_y = width >= 4 && height >= 4 && y >= 2 && y < height - 1;
            for x in 0..width {
                dst_row[2 * x] = src_row[x];
                let val = if interior_y && x >= 1 && x < width - 2 {
                    let d = load_diamond_even_row_interior(src, &diag, width, x, y);
                    eval2(map_diamond(d, &to_i32))
                } else {
                    let d = load_diamond_clamped(src, &diag, w_i, h_i, (2 * x + 1) as isize, j as isize);
                    eval2(map_diamond(d, &to_i32))
                };
                dst_row[2 * x + 1] = val;
            }
        } else {
            let diag_row = &diag[y * width..(y + 1) * width];
            let interior_y = width >= 4 && height >= 4 && y >= 1 && y < height - 2;
            for x in 0..width {
                let val = if interior_y && x >= 2 && x < width - 1 {
                    let d = load_diamond_odd_row_interior(src, &diag, width, x, y);
                    eval2(map_diamond(d, &to_i32))
                } else {
                    let d = load_diamond_clamped(src, &diag, w_i, h_i, (2 * x) as isize, j as isize);
                    eval2(map_diamond(d, &to_i32))
                };
                dst_row[2 * x] = val;
                dst_row[2 * x + 1] = diag_row[x];
            }
        }
    });

    dst
}

#[inline(always)]
fn map_diamond<T: Copy, U>(d: Diamond16<T>, f: impl Fn(T) -> U) -> Diamond16<U> {
    Diamond16 {
        n_0_m3: f(d.n_0_m3),
        n_m1_m2: f(d.n_m1_m2),
        n_p1_m2: f(d.n_p1_m2),
        n_m2_m1: f(d.n_m2_m1),
        n_0_m1: f(d.n_0_m1),
        n_p2_m1: f(d.n_p2_m1),
        n_m3_0: f(d.n_m3_0),
        n_m1_0: f(d.n_m1_0),
        n_p1_0: f(d.n_p1_0),
        n_p3_0: f(d.n_p3_0),
        n_m2_p1: f(d.n_m2_p1),
        n_0_p1: f(d.n_0_p1),
        n_p2_p1: f(d.n_p2_p1),
        n_m1_p2: f(d.n_m1_p2),
        n_p1_p2: f(d.n_p1_p2),
        n_0_p3: f(d.n_0_p3),
    }
}

#[inline(always)]
fn load_lr_4x4_clamped<T: Copy>(
    src: &[T],
    stride: usize,
    w: isize,
    h: isize,
    x: isize,
    y: isize,
    to_i32: impl Fn(T) -> i32,
) -> [[i32; 4]; 4] {
    let mut block = [[0i32; 4]; 4];
    for (dy_idx, dy) in (-1..=2).enumerate() {
        let cy = (y + dy).clamp(0, h - 1) as usize;
        let row = &src[cy * stride..(cy + 1) * stride];
        for (dx_idx, dx) in (-1..=2).enumerate() {
            let cx = (x + dx).clamp(0, w - 1) as usize;
            block[dy_idx][dx_idx] = to_i32(row[cx]);
        }
    }
    block
}

// -----------------------------------------------------------------------------
// Shared-L1 RGB integer upscalers (Rgb8 / Rgb16 / RGBA RGB planes)
// -----------------------------------------------------------------------------

fn upscale_rgb_u8(
    src: &[u8],
    width: usize,
    height: usize,
    thresh_q10: Option<u64>,
    exponent: u32,
) -> Vec<u8> {
    upscale_rgb_int_generic(
        src,
        width,
        height,
        3,
        1.0 / 3.0,
        255,
        thresh_q10,
        exponent,
        |v| v as i32,
        |v| v as u8,
    )
}

fn upscale_rgb_u16(
    src: &[u16],
    width: usize,
    height: usize,
    thresh_q10: Option<u64>,
    exponent: u32,
) -> Vec<u16> {
    upscale_rgb_int_generic(
        src,
        width,
        height,
        3 * U16_TO_U8_SCALE,
        1.0 / (3.0 * U16_TO_U8_SCALE as f64),
        65535,
        thresh_q10,
        exponent,
        |v| v as i32,
        |v| v as u16,
    )
}

#[allow(clippy::too_many_arguments)]
fn upscale_rgb_int_generic<T>(
    src: &[T],
    width: usize,
    height: usize,
    bias: u64,
    g_scale: f64,
    max_val: i32,
    thresh_q10: Option<u64>,
    exponent: u32,
    to_i32: impl Fn(T) -> i32 + Sync,
    from_i32: impl Fn(i32) -> T + Sync,
) -> Vec<T>
where
    T: Copy + Default + Send + Sync,
{
    let dst_w = width * 2;
    let dst_h = height * 2;
    let row_elems = width * 3;
    let dst_row_elems = dst_w * 3;
    let w_i = width as isize;
    let h_i = height as isize;
    let to_px = |r, g, b| [to_i32(r), to_i32(g), to_i32(b)];

    let load_4x4 = |x: isize, y: isize| -> [[[i32; 3]; 4]; 4] {
        let mut block = [[[0i32; 3]; 4]; 4];
        for (dy_idx, dy) in (-1..=2).enumerate() {
            let cy = (y + dy).clamp(0, h_i - 1) as usize;
            let row = &src[cy * row_elems..(cy + 1) * row_elems];
            for (dx_idx, dx) in (-1..=2).enumerate() {
                let cx = (x + dx).clamp(0, w_i - 1) as usize;
                let base = cx * 3;
                block[dy_idx][dx_idx] = to_px(row[base], row[base + 1], row[base + 2]);
            }
        }
        block
    };

    // Pass 1: diagonal centers (2x + 1, 2y + 1)
    let mut diag = vec![T::default(); width * height * 3];
    diag.par_chunks_mut(row_elems).enumerate().for_each(|(y, diag_row)| {
        let interior_y = height >= 4 && y >= 1 && y < height - 2;
        if !interior_y {
            for x in 0..width {
                let out =
                    eval_pass1_rgb_int(load_4x4(x as isize, y as isize), bias, g_scale, max_val, thresh_q10, exponent, &from_i32);
                let base = x * 3;
                diag_row[base..base + 3].copy_from_slice(&out);
            }
        } else {
            let rm1 = &src[(y - 1) * row_elems..y * row_elems];
            let r0 = &src[y * row_elems..(y + 1) * row_elems];
            let rp1 = &src[(y + 1) * row_elems..(y + 2) * row_elems];
            let rp2 = &src[(y + 2) * row_elems..(y + 3) * row_elems];

            let left = eval_pass1_rgb_int(load_4x4(0, y as isize), bias, g_scale, max_val, thresh_q10, exponent, &from_i32);
            diag_row[0..3].copy_from_slice(&left);

            for x in 1..(width - 2) {
                let b = (x - 1) * 3;
                let row_px = |row: &[T]| {
                    [
                        to_px(row[b], row[b + 1], row[b + 2]),
                        to_px(row[b + 3], row[b + 4], row[b + 5]),
                        to_px(row[b + 6], row[b + 7], row[b + 8]),
                        to_px(row[b + 9], row[b + 10], row[b + 11]),
                    ]
                };
                let block = [row_px(rm1), row_px(r0), row_px(rp1), row_px(rp2)];
                let out = eval_pass1_rgb_int(block, bias, g_scale, max_val, thresh_q10, exponent, &from_i32);
                let base = x * 3;
                diag_row[base..base + 3].copy_from_slice(&out);
            }

            for x in (width - 2)..width {
                let out =
                    eval_pass1_rgb_int(load_4x4(x as isize, y as isize), bias, g_scale, max_val, thresh_q10, exponent, &from_i32);
                let base = x * 3;
                diag_row[base..base + 3].copy_from_slice(&out);
            }
        }
    });

    // Combined Pass 0 + Pass 2
    let mut dst = vec![T::default(); dst_row_elems * dst_h];
    dst.par_chunks_mut(dst_row_elems).enumerate().for_each(|(j, dst_row)| {
        let y = j >> 1;
        if (j & 1) == 0 {
            let src_row = &src[y * row_elems..(y + 1) * row_elems];
            for x in 0..width {
                let sb = x * 3;
                let db = x * 6;
                dst_row[db..db + 3].copy_from_slice(&src_row[sb..sb + 3]);
                let d = load_diamond_rgb_clamped(src, &diag, w_i, h_i, (2 * x + 1) as isize, j as isize, to_px);
                let out = eval_pass2_rgb_int(d, bias, g_scale, max_val, thresh_q10, exponent, &from_i32);
                dst_row[db + 3..db + 6].copy_from_slice(&out);
            }
        } else {
            let diag_row = &diag[y * row_elems..(y + 1) * row_elems];
            for x in 0..width {
                let db = x * 6;
                let d = load_diamond_rgb_clamped(src, &diag, w_i, h_i, (2 * x) as isize, j as isize, to_px);
                let out = eval_pass2_rgb_int(d, bias, g_scale, max_val, thresh_q10, exponent, &from_i32);
                dst_row[db..db + 3].copy_from_slice(&out);
                let diagb = x * 3;
                dst_row[db + 3..db + 6].copy_from_slice(&diag_row[diagb..diagb + 3]);
            }
        }
    });

    dst
}

// -----------------------------------------------------------------------------
// f32 upscalers (Rgb32F / Rgba32F)
// -----------------------------------------------------------------------------

#[inline(always)]
fn eval_pass1_f32(p: [[f32; 4]; 4], threshold: f64, exponent: u32) -> f32 {
    let p_up_right = cubic_f32(p[3][0], p[2][1], p[1][2], p[0][3]);
    let p_down_right = cubic_f32(p[0][0], p[1][1], p[2][2], p[3][3]);
    let g_up_right = ((p[0][1] - p[1][0]).abs()
        + (p[0][2] - p[1][1]).abs()
        + (p[0][3] - p[1][2]).abs()
        + (p[1][1] - p[2][0]).abs()
        + (p[1][2] - p[2][1]).abs()
        + (p[1][3] - p[2][2]).abs()
        + (p[2][1] - p[3][0]).abs()
        + (p[2][2] - p[3][1]).abs()
        + (p[2][3] - p[3][2]).abs()) as f64;
    let g_down_right = ((p[0][0] - p[1][1]).abs()
        + (p[0][1] - p[1][2]).abs()
        + (p[0][2] - p[1][3]).abs()
        + (p[1][0] - p[2][1]).abs()
        + (p[1][1] - p[2][2]).abs()
        + (p[1][2] - p[2][3]).abs()
        + (p[2][0] - p[3][1]).abs()
        + (p[2][1] - p[3][2]).abs()
        + (p[2][2] - p[3][3]).abs()) as f64;
    let choice = decide_direction_f32(g_up_right, g_down_right, 1.0, 1.0, threshold, exponent);
    let (lo, hi) = bounds_8(
        p[3][0], p[2][1], p[1][2], p[0][3], p[0][0], p[1][1], p[2][2], p[3][3],
    );
    apply_f32(choice, p_up_right, p_down_right, lo, hi)
}

#[inline(always)]
fn eval_pass2_f32(d: Diamond16<f32>, threshold: f64, exponent: u32) -> f32 {
    let p_horiz = cubic_f32(d.n_m3_0, d.n_m1_0, d.n_p1_0, d.n_p3_0);
    let p_vert = cubic_f32(d.n_0_m3, d.n_0_m1, d.n_0_p1, d.n_0_p3);
    let g_horiz = ((d.n_p1_m2 - d.n_m1_m2).abs()
        + (d.n_0_m1 - d.n_m2_m1).abs()
        + (d.n_p2_m1 - d.n_0_m1).abs()
        + (d.n_m1_0 - d.n_m3_0).abs()
        + (d.n_p1_0 - d.n_m1_0).abs()
        + (d.n_p3_0 - d.n_p1_0).abs()
        + (d.n_0_p1 - d.n_m2_p1).abs()
        + (d.n_p2_p1 - d.n_0_p1).abs()
        + (d.n_p1_p2 - d.n_m1_p2).abs()) as f64;
    let g_vert = ((d.n_m2_p1 - d.n_m2_m1).abs()
        + (d.n_m1_0 - d.n_m1_m2).abs()
        + (d.n_m1_p2 - d.n_m1_0).abs()
        + (d.n_0_m1 - d.n_0_m3).abs()
        + (d.n_0_p1 - d.n_0_m1).abs()
        + (d.n_0_p3 - d.n_0_p1).abs()
        + (d.n_p1_0 - d.n_p1_m2).abs()
        + (d.n_p1_p2 - d.n_p1_0).abs()
        + (d.n_p2_p1 - d.n_p2_m1).abs()) as f64;
    let choice = decide_direction_f32(g_horiz, g_vert, 1.0, 1.0, threshold, exponent);
    let (lo, hi) = bounds_8(
        d.n_m3_0, d.n_m1_0, d.n_p1_0, d.n_p3_0, d.n_0_m3, d.n_0_m1, d.n_0_p1, d.n_0_p3,
    );
    apply_f32(choice, p_horiz, p_vert, lo, hi)
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn bounds_8(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32, g: f32, h: f32) -> (f32, f32) {
    let lo = a.min(b).min(c).min(d).min(e).min(f).min(g).min(h).min(0.0);
    let hi = a.max(b).max(c).max(d).max(e).max(f).max(g).max(h).max(1.0);
    (lo, hi)
}

fn upscale_plane_f32(
    src: &[f32],
    width: usize,
    height: usize,
    threshold: f32,
    exponent: u32,
) -> Vec<f32> {
    let dst_w = width * 2;
    let dst_h = height * 2;
    let w_i = width as isize;
    let h_i = height as isize;
    let thr = threshold as f64;

    let mut diag = vec![0.0_f32; width * height];
    diag.par_chunks_mut(width).enumerate().for_each(|(y, diag_row)| {
        for (x, out) in diag_row.iter_mut().enumerate() {
            let mut block = [[0.0_f32; 4]; 4];
            for (dy_idx, dy) in (-1..=2).enumerate() {
                let cy = (y as isize + dy).clamp(0, h_i - 1) as usize;
                let row = &src[cy * width..(cy + 1) * width];
                for (dx_idx, dx) in (-1..=2).enumerate() {
                    let cx = (x as isize + dx).clamp(0, w_i - 1) as usize;
                    block[dy_idx][dx_idx] = row[cx];
                }
            }
            *out = eval_pass1_f32(block, thr, exponent);
        }
    });

    let mut dst = vec![0.0_f32; dst_w * dst_h];
    dst.par_chunks_mut(dst_w).enumerate().for_each(|(j, dst_row)| {
        let y = j >> 1;
        if (j & 1) == 0 {
            let src_row = &src[y * width..(y + 1) * width];
            for x in 0..width {
                dst_row[2 * x] = src_row[x];
                let d = load_diamond_clamped(src, &diag, w_i, h_i, (2 * x + 1) as isize, j as isize);
                dst_row[2 * x + 1] = eval_pass2_f32(d, thr, exponent);
            }
        } else {
            let diag_row = &diag[y * width..(y + 1) * width];
            for x in 0..width {
                let d = load_diamond_clamped(src, &diag, w_i, h_i, (2 * x) as isize, j as isize);
                dst_row[2 * x] = eval_pass2_f32(d, thr, exponent);
                dst_row[2 * x + 1] = diag_row[x];
            }
        }
    });

    dst
}

#[inline(always)]
fn eval_pass1_rgb_f32(p: [[[f32; 3]; 4]; 4], threshold: f64, exponent: u32) -> [f32; 3] {
    let g_up_right = l1_rgb_f32(p[0][1], p[1][0])
        + l1_rgb_f32(p[0][2], p[1][1])
        + l1_rgb_f32(p[0][3], p[1][2])
        + l1_rgb_f32(p[1][1], p[2][0])
        + l1_rgb_f32(p[1][2], p[2][1])
        + l1_rgb_f32(p[1][3], p[2][2])
        + l1_rgb_f32(p[2][1], p[3][0])
        + l1_rgb_f32(p[2][2], p[3][1])
        + l1_rgb_f32(p[2][3], p[3][2]);
    let g_down_right = l1_rgb_f32(p[0][0], p[1][1])
        + l1_rgb_f32(p[0][1], p[1][2])
        + l1_rgb_f32(p[0][2], p[1][3])
        + l1_rgb_f32(p[1][0], p[2][1])
        + l1_rgb_f32(p[1][1], p[2][2])
        + l1_rgb_f32(p[1][2], p[2][3])
        + l1_rgb_f32(p[2][0], p[3][1])
        + l1_rgb_f32(p[2][1], p[3][2])
        + l1_rgb_f32(p[2][2], p[3][3]);
    let choice = decide_direction_f32(g_up_right, g_down_right, 3.0, 1.0 / 3.0, threshold, exponent);
    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let p1 = cubic_f32(p[3][0][c], p[2][1][c], p[1][2][c], p[0][3][c]);
        let p2 = cubic_f32(p[0][0][c], p[1][1][c], p[2][2][c], p[3][3][c]);
        let (lo, hi) = bounds_8(
            p[3][0][c], p[2][1][c], p[1][2][c], p[0][3][c],
            p[0][0][c], p[1][1][c], p[2][2][c], p[3][3][c],
        );
        out[c] = apply_f32(choice, p1, p2, lo, hi);
    }
    out
}

#[inline(always)]
fn eval_pass2_rgb_f32(d: Diamond16<[f32; 3]>, threshold: f64, exponent: u32) -> [f32; 3] {
    let g_horiz = l1_rgb_f32(d.n_p1_m2, d.n_m1_m2)
        + l1_rgb_f32(d.n_0_m1, d.n_m2_m1)
        + l1_rgb_f32(d.n_p2_m1, d.n_0_m1)
        + l1_rgb_f32(d.n_m1_0, d.n_m3_0)
        + l1_rgb_f32(d.n_p1_0, d.n_m1_0)
        + l1_rgb_f32(d.n_p3_0, d.n_p1_0)
        + l1_rgb_f32(d.n_0_p1, d.n_m2_p1)
        + l1_rgb_f32(d.n_p2_p1, d.n_0_p1)
        + l1_rgb_f32(d.n_p1_p2, d.n_m1_p2);
    let g_vert = l1_rgb_f32(d.n_m2_p1, d.n_m2_m1)
        + l1_rgb_f32(d.n_m1_0, d.n_m1_m2)
        + l1_rgb_f32(d.n_m1_p2, d.n_m1_0)
        + l1_rgb_f32(d.n_0_m1, d.n_0_m3)
        + l1_rgb_f32(d.n_0_p1, d.n_0_m1)
        + l1_rgb_f32(d.n_0_p3, d.n_0_p1)
        + l1_rgb_f32(d.n_p1_0, d.n_p1_m2)
        + l1_rgb_f32(d.n_p1_p2, d.n_p1_0)
        + l1_rgb_f32(d.n_p2_p1, d.n_p2_m1);
    let choice = decide_direction_f32(g_horiz, g_vert, 3.0, 1.0 / 3.0, threshold, exponent);
    let mut out = [0.0_f32; 3];
    for c in 0..3 {
        let p1 = cubic_f32(d.n_m3_0[c], d.n_m1_0[c], d.n_p1_0[c], d.n_p3_0[c]);
        let p2 = cubic_f32(d.n_0_m3[c], d.n_0_m1[c], d.n_0_p1[c], d.n_0_p3[c]);
        let (lo, hi) = bounds_8(
            d.n_m3_0[c], d.n_m1_0[c], d.n_p1_0[c], d.n_p3_0[c],
            d.n_0_m3[c], d.n_0_m1[c], d.n_0_p1[c], d.n_0_p3[c],
        );
        out[c] = apply_f32(choice, p1, p2, lo, hi);
    }
    out
}

fn upscale_rgb_f32(
    src: &[f32],
    width: usize,
    height: usize,
    threshold: f32,
    exponent: u32,
) -> Vec<f32> {
    let dst_w = width * 2;
    let dst_h = height * 2;
    let row_elems = width * 3;
    let dst_row_elems = dst_w * 3;
    let w_i = width as isize;
    let h_i = height as isize;
    let thr = threshold as f64;

    let mut diag = vec![0.0_f32; width * height * 3];
    diag.par_chunks_mut(row_elems).enumerate().for_each(|(y, diag_row)| {
        for x in 0..width {
            let mut block = [[[0.0_f32; 3]; 4]; 4];
            for (dy_idx, dy) in (-1..=2).enumerate() {
                let cy = (y as isize + dy).clamp(0, h_i - 1) as usize;
                let row = &src[cy * row_elems..(cy + 1) * row_elems];
                for (dx_idx, dx) in (-1..=2).enumerate() {
                    let cx = (x as isize + dx).clamp(0, w_i - 1) as usize;
                    let base = cx * 3;
                    block[dy_idx][dx_idx] = [row[base], row[base + 1], row[base + 2]];
                }
            }
            let out = eval_pass1_rgb_f32(block, thr, exponent);
            let base = x * 3;
            diag_row[base..base + 3].copy_from_slice(&out);
        }
    });

    let load_diamond_rgb_f32 = |i: isize, j: isize| -> Diamond16<[f32; 3]> {
        let get = |dx: isize, dy: isize| {
            let x_hr = i + dx;
            let y_hr = j + dy;
            let cx = (x_hr >> 1).clamp(0, w_i - 1) as usize;
            let cy = (y_hr >> 1).clamp(0, h_i - 1) as usize;
            let base = (cy * width + cx) * 3;
            let buf = if (x_hr & 1) == 0 { src } else { &diag };
            [buf[base], buf[base + 1], buf[base + 2]]
        };
        Diamond16 {
            n_0_m3: get(0, -3),
            n_m1_m2: get(-1, -2),
            n_p1_m2: get(1, -2),
            n_m2_m1: get(-2, -1),
            n_0_m1: get(0, -1),
            n_p2_m1: get(2, -1),
            n_m3_0: get(-3, 0),
            n_m1_0: get(-1, 0),
            n_p1_0: get(1, 0),
            n_p3_0: get(3, 0),
            n_m2_p1: get(-2, 1),
            n_0_p1: get(0, 1),
            n_p2_p1: get(2, 1),
            n_m1_p2: get(-1, 2),
            n_p1_p2: get(1, 2),
            n_0_p3: get(0, 3),
        }
    };

    let mut dst = vec![0.0_f32; dst_row_elems * dst_h];
    dst.par_chunks_mut(dst_row_elems).enumerate().for_each(|(j, dst_row)| {
        let y = j >> 1;
        if (j & 1) == 0 {
            let src_row = &src[y * row_elems..(y + 1) * row_elems];
            for x in 0..width {
                let sb = x * 3;
                let db = x * 6;
                dst_row[db..db + 3].copy_from_slice(&src_row[sb..sb + 3]);
                let out = eval_pass2_rgb_f32(
                    load_diamond_rgb_f32((2 * x + 1) as isize, j as isize),
                    thr,
                    exponent,
                );
                dst_row[db + 3..db + 6].copy_from_slice(&out);
            }
        } else {
            let diag_row = &diag[y * row_elems..(y + 1) * row_elems];
            for x in 0..width {
                let db = x * 6;
                let out = eval_pass2_rgb_f32(
                    load_diamond_rgb_f32((2 * x) as isize, j as isize),
                    thr,
                    exponent,
                );
                dst_row[db..db + 3].copy_from_slice(&out);
                let diagb = x * 3;
                dst_row[db + 3..db + 6].copy_from_slice(&diag_row[diagb..diagb + 3]);
            }
        }
    });

    dst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, InputProperties};
    use image::{GrayImage, Luma, LumaA, Rgb, Rgb32FImage, RgbImage, Rgba, Rgba32FImage, RgbaImage};
    use std::ffi::OsString;

    fn make_image(pixels: DynamicImage) -> Image {
        let color_type = pixels.color().into();
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels,
            properties: InputProperties { filename: OsString::from("test"), color_type },
            animation: FrameMeta::default(),
        }
    }

    #[test]
    fn parse_arg_variants() {
        assert_eq!(DcciConfig::parse_arg("default").unwrap(), DcciConfig::default());
        assert_eq!(DcciConfig::parse_arg("1.25").unwrap(), DcciConfig { threshold: 1.25, exponent: 5 });
        assert_eq!(DcciConfig::parse_arg("1.3,7").unwrap(), DcciConfig { threshold: 1.3, exponent: 7 });
        assert_eq!(
            DcciConfig::parse_arg("threshold=1.2,exponent=4").unwrap(),
            DcciConfig { threshold: 1.2, exponent: 4 }
        );
        assert_eq!(
            DcciConfig::parse_arg("t=1.35,k=6").unwrap(),
            DcciConfig { threshold: 1.35, exponent: 6 }
        );
        assert!(DcciConfig::parse_arg("0.9").is_err());
        assert!(DcciConfig::parse_arg("NaN").is_err());
        assert!(DcciConfig::parse_arg("exponent=99").is_err());
        assert!(DcciConfig::parse_arg("unknown=1").is_err());
        assert!(DcciConfig::parse_arg("1.15,5,9").is_err());
    }

    #[test]
    fn preserves_constant_luma8() {
        let src = vec![142u8; 7 * 5];
        let out = upscale_plane_u8(&src, 7, 5, threshold_to_q10(1.15), 5);
        assert_eq!(out.len(), 14 * 10);
        assert!(out.iter().all(|&px| px == 142));
    }

    #[test]
    fn preserves_sharp_45_degree_diagonal_without_blur() {
        let (w, h) = (6, 6);
        let mut src = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                src[y * w + x] = if x + y <= 5 { 0 } else { 255 };
            }
        }
        let out = upscale_plane_u8(&src, w, h, threshold_to_q10(1.15), 5);
        assert_eq!(out[5 * (2 * w) + 5], 0);
    }

    #[test]
    fn handles_tiny_dimensions() {
        let tq = threshold_to_q10(1.15);
        assert_eq!(upscale_plane_u8(&[99], 1, 1, tq, 5), vec![99, 99, 99, 99]);
        let out_2x3 = upscale_plane_u8(&[10, 20, 30, 40, 50, 60], 2, 3, tq, 5);
        assert_eq!(out_2x3.len(), 4 * 6);
    }

    #[test]
    fn rgb_u8_matches_luma8_on_neutral_gray() {
        let (w, h) = (9, 7);
        let mut gray = Vec::with_capacity(w * h);
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let v = if x + y < 8 {
                    ((x * 23 + y * 17) % 256) as u8
                } else {
                    255u8.saturating_sub((x * 11 + y * 7) as u8)
                };
                gray.push(v);
                rgb.extend_from_slice(&[v, v, v]);
            }
        }

        let tq = threshold_to_q10(1.15);
        let out_gray = upscale_plane_u8(&gray, w, h, tq, 5);
        let out_rgb = upscale_rgb_u8(&rgb, w, h, tq, 5);

        for (i, &g) in out_gray.iter().enumerate() {
            assert_eq!(out_rgb[i * 3], g, "R mismatch at {i}");
            assert_eq!(out_rgb[i * 3 + 1], g, "G mismatch at {i}");
            assert_eq!(out_rgb[i * 3 + 2], g, "B mismatch at {i}");
        }
    }

    #[test]
    fn rgb_l1_uses_coupled_color_edge() {
        // Isoluminant red/cyan diagonal edge where each channel has strong contrast
        // and all three channels share the same diagonal direction.
        let (w, h) = (8, 8);
        let mut src = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let px = if x + y <= 7 { Rgb([255, 0, 0]) } else { Rgb([0, 255, 255]) };
                src.put_pixel(x, y, px);
            }
        }
        let mut img = make_image(DynamicImage::ImageRgb8(src));
        dcci(&mut img, &DcciConfig::default()).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (16, 16));
        let out = img.pixels.as_rgb8().unwrap();
        assert_eq!(*out.get_pixel(7, 7), Rgb([255, 0, 0]));
    }

    #[test]
    fn u16_and_f32_match_u8_geometry() {
        let (w, h) = (8, 8);
        let mut l8 = GrayImage::new(w, h);
        let mut l16 = ImageBuffer::<Luma<u16>, Vec<u16>>::new(w, h);
        let mut rgb_f32 = Rgb32FImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let v = if x + y <= 7 { 20u8 } else { 220u8 };
                l8.put_pixel(x, y, Luma([v]));
                l16.put_pixel(x, y, Luma([v as u16 * 257]));
                let f = v as f32 / 255.0;
                rgb_f32.put_pixel(x, y, Rgb([f, f, f]));
            }
        }

        let mut img8 = make_image(DynamicImage::ImageLuma8(l8));
        let mut img16 = make_image(DynamicImage::ImageLuma16(l16));
        let mut imgf = make_image(DynamicImage::ImageRgb32F(rgb_f32));
        dcci(&mut img8, &DcciConfig::default()).unwrap();
        dcci(&mut img16, &DcciConfig::default()).unwrap();
        dcci(&mut imgf, &DcciConfig::default()).unwrap();

        let o8 = img8.pixels.as_luma8().unwrap();
        let o16 = img16.pixels.as_luma16().unwrap();
        let of = imgf.pixels.as_rgb32f().unwrap();
        for y in 0..(h * 2) {
            for x in 0..(w * 2) {
                let a = o8.get_pixel(x, y)[0] as i32;
                let b = (o16.get_pixel(x, y)[0] as f64 / 257.0).round() as i32;
                let c = (of.get_pixel(x, y)[0] * 255.0).round() as i32;
                assert!((a - b).abs() <= 1, "u8 vs u16 mismatch at ({x},{y}): {a} vs {b}");
                assert!((a - c).abs() <= 1, "u8 vs f32 mismatch at ({x},{y}): {a} vs {c}");
            }
        }
    }

    #[test]
    fn rgba_premultiplies_alpha_without_bleed() {
        let mut src = RgbaImage::new(6, 6);
        for y in 0..6 {
            for x in 0..6 {
                if x < 3 {
                    src.put_pixel(x, y, Rgba([255, 0, 0, 255]));
                } else {
                    // Fully transparent green must not bleed into opaque red edge.
                    src.put_pixel(x, y, Rgba([0, 255, 0, 0]));
                }
            }
        }
        let mut img = make_image(DynamicImage::ImageRgba8(src));
        dcci(&mut img, &DcciConfig::default()).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (12, 12));
        let out = img.pixels.as_rgba8().unwrap();
        for y in 0..12 {
            let px = out.get_pixel(5, y);
            assert!(px[3] > 0 && px[1] == 0, "unexpected green bleed at (5,{y}): {px:?}");
        }
    }

    #[test]
    fn handles_all_remaining_dynamic_image_variants() {
        let mut images = vec![
            make_image(DynamicImage::ImageLumaA8(ImageBuffer::from_pixel(5, 4, LumaA([100, 200])))),
            make_image(DynamicImage::ImageLumaA16(ImageBuffer::from_pixel(
                5,
                4,
                LumaA([1000, 50000]),
            ))),
            make_image(DynamicImage::ImageRgb16(ImageBuffer::from_pixel(
                5,
                4,
                Rgb([1000, 20000, 50000]),
            ))),
            make_image(DynamicImage::ImageRgba16(ImageBuffer::from_pixel(
                5,
                4,
                Rgba([1000, 20000, 50000, 40000]),
            ))),
            make_image(DynamicImage::ImageRgba32F(Rgba32FImage::from_pixel(
                5,
                4,
                Rgba([0.2, 0.5, 0.8, 0.75]),
            ))),
        ];
        for img in &mut images {
            dcci(img, &DcciConfig::default()).unwrap();
            assert_eq!((img.pixels.width(), img.pixels.height()), (10, 8));
        }
    }

    #[test]
    fn supports_large_threshold_without_overflow() {
        let src = vec![0u8, 255, 0, 255, 255, 0, 255, 0, 0, 255, 0, 255, 255, 0, 255, 0];
        let out = upscale_plane_u8(&src, 4, 4, threshold_to_q10(1e9), 5);
        assert_eq!(out.len(), 64);
    }

    #[test]
    fn parallel_matches_reference_in_place_u8() {
        // Inline reference matching root dcci.rs behavior.
        fn ref_u8(src: &[u8], w: usize, h: usize) -> Vec<u8> {
            let dw = w * 2;
            let dh = h * 2;
            let mut dst = vec![0u8; dw * dh];
            let tq = 1178u32;
            for y in 0..h {
                for x in 0..w {
                    dst[(2 * y) * dw + (2 * x)] = src[y * w + x];
                }
            }
            for y in 0..h {
                for x in 0..w {
                    let b = load_lr_4x4_clamped(src, w, w as isize, h as isize, x as isize, y as isize, |v| v as i32);
                    dst[(2 * y + 1) * dw + (2 * x + 1)] = eval_pass1_scalar_u8(b, Some(tq as u64), 5);
                }
            }
            for j in 0..dh {
                let mut i = (j & 1) ^ 1;
                while i < dw {
                    let get = |dx: isize, dy: isize| {
                        let x_hr = i as isize + dx;
                        let y_hr = j as isize + dy;
                        let cx = (((x_hr >> 1).clamp(0, w as isize - 1)) << 1) | (x_hr & 1);
                        let cy = (((y_hr >> 1).clamp(0, h as isize - 1)) << 1) | (y_hr & 1);
                        dst[(cy as usize) * dw + (cx as usize)] as i32
                    };
                    let d = Diamond16 {
                        n_0_m3: get(0, -3),
                        n_m1_m2: get(-1, -2),
                        n_p1_m2: get(1, -2),
                        n_m2_m1: get(-2, -1),
                        n_0_m1: get(0, -1),
                        n_p2_m1: get(2, -1),
                        n_m3_0: get(-3, 0),
                        n_m1_0: get(-1, 0),
                        n_p1_0: get(1, 0),
                        n_p3_0: get(3, 0),
                        n_m2_p1: get(-2, 1),
                        n_0_p1: get(0, 1),
                        n_p2_p1: get(2, 1),
                        n_m1_p2: get(-1, 2),
                        n_p1_p2: get(1, 2),
                        n_0_p3: get(0, 3),
                    };
                    dst[j * dw + i] = eval_pass2_scalar_u8(d, Some(tq as u64), 5);
                    i += 2;
                }
            }
            dst
        }

        for (w, h) in [(1, 1), (2, 3), (4, 4), (7, 5), (11, 9)] {
            let src: Vec<u8> = (0..(w * h))
                .map(|idx| ((idx * 73 + (idx / w) * 29) ^ (idx * 13)) as u8)
                .collect();
            let got = upscale_plane_u8(&src, w, h, threshold_to_q10(1.15), 5);
            let want = ref_u8(&src, w, h);
            assert_eq!(got, want, "mismatch for {w}x{h}");
        }
    }
}
