//! Image compositing (`-composite`), Porter-Duff & W3C blend modes (`-compose`),
//! layer flattening (`-flatten`), dissolve opacity (`-dissolve`), and single/tiled
//! watermarking (`-watermark`).

use std::{ffi::OsStr, str::FromStr};

use image::{DynamicImage, Rgba, RgbaImage};
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr,
    arg_parsers::{Color, Filter, Geometry, Gravity},
    error::MagickError,
    image::Image,
    operations::{
        pixel_format::{BitPrecision, from_rgba_f32_raw, to_rgba_f32_raw},
        resize::resize_to_exact,
        rotate::{rotate_pixels, rotate_rgba8},
    },
    wm_err,
};

// -----------------------------------------------------------------------------
// -compose blend / Porter-Duff method
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ComposeMethod {
    #[default]
    Over,
    Src,
    Dst,
    SrcIn,
    SrcOut,
    SrcAtop,
    DstOver,
    DstIn,
    DstOut,
    DstAtop,
    Xor,
    Clear,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    HardLight,
    SoftLight,
    Difference,
    Exclusion,
    Plus,
    Minus,
    Divide,
    Dissolve,
    CopyOpacity,
}

impl FromStr for ComposeMethod {
    type Err = ArgParseErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalized: String =
            s.trim().to_ascii_lowercase().chars().filter(|&c| c != '-' && c != '_').collect();
        match normalized.as_str() {
            "over" | "srcover" => Ok(Self::Over),
            "src" | "copy" | "replace" => Ok(Self::Src),
            "dst" => Ok(Self::Dst),
            "in" | "srcin" => Ok(Self::SrcIn),
            "out" | "srcout" => Ok(Self::SrcOut),
            "atop" | "srcatop" => Ok(Self::SrcAtop),
            "dstover" => Ok(Self::DstOver),
            "dstin" => Ok(Self::DstIn),
            "dstout" => Ok(Self::DstOut),
            "dstatop" => Ok(Self::DstAtop),
            "xor" => Ok(Self::Xor),
            "clear" => Ok(Self::Clear),
            "multiply" => Ok(Self::Multiply),
            "screen" => Ok(Self::Screen),
            "overlay" => Ok(Self::Overlay),
            "darken" => Ok(Self::Darken),
            "lighten" => Ok(Self::Lighten),
            "colordodge" => Ok(Self::ColorDodge),
            "colorburn" => Ok(Self::ColorBurn),
            "hardlight" => Ok(Self::HardLight),
            "softlight" => Ok(Self::SoftLight),
            "difference" => Ok(Self::Difference),
            "exclusion" => Ok(Self::Exclusion),
            "plus" | "add" | "lineardodge" => Ok(Self::Plus),
            "minus" | "minusdst" | "subtract" => Ok(Self::Minus),
            "divide" | "dividedst" => Ok(Self::Divide),
            "dissolve" | "blend" => Ok(Self::Dissolve),
            "copyopacity" | "copyalpha" => Ok(Self::CopyOpacity),
            _ => Err(ArgParseErr::with_msg(format!(
                "unsupported compose method `{s}` (e.g. over, multiply, screen, overlay, dst-in, dst-out, difference, dissolve, copy-opacity)"
            ))),
        }
    }
}

impl TryFrom<&OsStr> for ComposeMethod {
    type Error = ArgParseErr;

    fn try_from(s: &OsStr) -> Result<Self, Self::Error> {
        s.to_str()
            .ok_or_else(|| ArgParseErr::with_msg("compose method is not valid UTF-8"))
            .and_then(Self::from_str)
    }
}

// -----------------------------------------------------------------------------
// -dissolve modifier
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DissolveConfig {
    /// Source alpha multiplier in `[0.0, 1.0]`.
    pub src_scale: f32,
    /// Destination alpha multiplier in `[0.0, 1.0]`.
    pub dst_scale: f32,
}

impl DissolveConfig {
    /// Parses `<src_pct>[x<dst_pct>][%]` (e.g. `35`, `35%`, `50x80%`).
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("dissolve requires a percentage (e.g. 30 or 30%)"));
        }
        let body = trimmed.strip_suffix('%').unwrap_or(trimmed);

        let parse_pct = |raw: &str, label: &str| -> Result<f32, ArgParseErr> {
            let t = raw.trim().strip_suffix('%').unwrap_or(raw.trim());
            let v: f64 = t.parse().map_err(|_| {
                ArgParseErr::with_msg(format!("invalid {label} percentage `{raw}`"))
            })?;
            if !v.is_finite() || !(0.0..=100.0).contains(&v) {
                return Err(ArgParseErr::with_msg(format!("{label} must be in [0, 100]")));
            }
            Ok((v / 100.0) as f32)
        };

        if let Some((s_str, d_str)) = body.split_once(['x', 'X']) {
            let src_scale = if s_str.trim().is_empty() { 1.0 } else { parse_pct(s_str, "src")? };
            let dst_scale = if d_str.trim().is_empty() { 1.0 } else { parse_pct(d_str, "dst")? };
            Ok(Self { src_scale, dst_scale })
        } else {
            Ok(Self { src_scale: parse_pct(body, "dissolve")?, dst_scale: 1.0 })
        }
    }
}

// -----------------------------------------------------------------------------
// Per-pixel compositing & W3C blend math
// -----------------------------------------------------------------------------

#[inline]
fn blend_channel(method: ComposeMethod, cd: f32, cs: f32) -> f32 {
    match method {
        ComposeMethod::Multiply => cd * cs,
        ComposeMethod::Screen => cd + cs - cd * cs,
        ComposeMethod::Overlay => {
            if cd <= 0.5 {
                2.0 * cd * cs
            } else {
                1.0 - 2.0 * (1.0 - cd) * (1.0 - cs)
            }
        }
        ComposeMethod::Darken => cd.min(cs),
        ComposeMethod::Lighten => cd.max(cs),
        ComposeMethod::ColorDodge => {
            if cd <= 0.0 {
                0.0
            } else if cs >= 1.0 {
                1.0
            } else {
                (cd / (1.0 - cs)).min(1.0)
            }
        }
        ComposeMethod::ColorBurn => {
            if cd >= 1.0 {
                1.0
            } else if cs <= 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - cd) / cs).min(1.0)
            }
        }
        ComposeMethod::HardLight => {
            if cs <= 0.5 {
                2.0 * cd * cs
            } else {
                1.0 - 2.0 * (1.0 - cd) * (1.0 - cs)
            }
        }
        ComposeMethod::SoftLight => {
            if cs <= 0.5 {
                cd - (1.0 - 2.0 * cs) * cd * (1.0 - cd)
            } else {
                let d = if cd <= 0.25 { ((16.0 * cd - 12.0) * cd + 4.0) * cd } else { cd.sqrt() };
                cd + (2.0 * cs - 1.0) * (d - cd)
            }
        }
        ComposeMethod::Difference => (cd - cs).abs(),
        ComposeMethod::Exclusion => cd + cs - 2.0 * cd * cs,
        ComposeMethod::Plus => (cd + cs).min(1.0),
        ComposeMethod::Minus => (cd - cs).max(0.0),
        ComposeMethod::Divide => {
            if cs <= 1e-6 {
                1.0
            } else {
                (cd / cs).min(1.0)
            }
        }
        _ => cs,
    }
}

/// Composites a single unpremultiplied RGBA pixel `src` over `dst` according to `method`.
///
/// `src_has_varying_alpha` is used only for `ComposeMethod::CopyOpacity` (matching ImageMagick:
/// uses source alpha if it varies, otherwise source grayscale luminance).
#[inline]
fn composite_pixel(
    dst: [f32; 4],
    src: [f32; 4],
    method: ComposeMethod,
    src_has_varying_alpha: bool,
) -> [f32; 4] {
    let (dr, dg, db, da) = (dst[0], dst[1], dst[2], dst[3]);
    let (sr, sg, sb, sa) = (src[0], src[1], src[2], src[3]);

    // Special channel-copy mode
    if method == ComposeMethod::CopyOpacity {
        let new_a = if src_has_varying_alpha {
            sa
        } else {
            (0.2126 * sr + 0.7152 * sg + 0.0722 * sb).clamp(0.0, 1.0)
        };
        return [dr, dg, db, new_a];
    }

    // Porter-Duff family: out = fa * src_pre + fb * dst_pre
    let porter_duff = match method {
        ComposeMethod::Clear => Some((0.0f32, 0.0f32)),
        ComposeMethod::Src => Some((1.0, 0.0)),
        ComposeMethod::Dst => Some((0.0, 1.0)),
        ComposeMethod::Over | ComposeMethod::Dissolve => Some((1.0, 1.0 - sa)),
        ComposeMethod::DstOver => Some((1.0 - da, 1.0)),
        ComposeMethod::SrcIn => Some((da, 0.0)),
        ComposeMethod::DstIn => Some((0.0, sa)),
        ComposeMethod::SrcOut => Some((1.0 - da, 0.0)),
        ComposeMethod::DstOut => Some((0.0, 1.0 - sa)),
        ComposeMethod::SrcAtop => Some((da, 1.0 - sa)),
        ComposeMethod::DstAtop => Some((1.0 - da, sa)),
        ComposeMethod::Xor => Some((1.0 - da, 1.0 - sa)),
        _ => None,
    };

    if let Some((fa, fb)) = porter_duff {
        let out_a = (sa * fa + da * fb).clamp(0.0, 1.0);
        if out_a <= 1e-6 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        let inv_a = 1.0 / out_a;
        let out_r = ((sr * sa * fa + dr * da * fb) * inv_a).clamp(0.0, 1.0);
        let out_g = ((sg * sa * fa + dg * da * fb) * inv_a).clamp(0.0, 1.0);
        let out_b = ((sb * sa * fa + db * da * fb) * inv_a).clamp(0.0, 1.0);
        return [out_r, out_g, out_b, out_a];
    }

    // W3C separable blend modes with Porter-Duff Over alpha compositing:
    // C_out * a_out = (1 - a_s)*a_d*C_d + (1 - a_d)*a_s*C_s + a_s*a_d*B(C_d, C_s)
    let out_a = (sa + da * (1.0 - sa)).clamp(0.0, 1.0);
    if out_a <= 1e-6 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let inv_a = 1.0 / out_a;
    let w_d = (1.0 - sa) * da;
    let w_s = (1.0 - da) * sa;
    let w_b = sa * da;

    let br = blend_channel(method, dr, sr);
    let bg = blend_channel(method, dg, sg);
    let bb = blend_channel(method, db, sb);

    [
        ((w_d * dr + w_s * sr + w_b * br) * inv_a).clamp(0.0, 1.0),
        ((w_d * dg + w_s * sg + w_b * bg) * inv_a).clamp(0.0, 1.0),
        ((w_d * db + w_s * sb + w_b * bb) * inv_a).clamp(0.0, 1.0),
        out_a,
    ]
}

fn has_varying_alpha(buf: &RgbaImage) -> bool {
    buf.as_raw().as_chunks::<4>().0.iter().any(|px| px[3] < 255)
}

/// Composites `src` onto `dst` in place at offset `(ox, oy)` using `method`, optional `dissolve`
/// scaling, and optional per-pixel `mask` (aligned with `dst`).
fn composite_onto_rgba8(
    dst: &mut RgbaImage,
    src: &RgbaImage,
    ox: i64,
    oy: i64,
    method: ComposeMethod,
    dissolve: Option<DissolveConfig>,
    mask: Option<&RgbaImage>,
) {
    let (dw, dh) = dst.dimensions();
    let (sw, sh) = src.dimensions();
    if dw == 0 || dh == 0 || sw == 0 || sh == 0 {
        return;
    }

    let (src_scale, dst_scale) = match dissolve {
        Some(d) => (d.src_scale, d.dst_scale),
        None => (1.0f32, 1.0f32),
    };
    let varying_alpha =
        if method == ComposeMethod::CopyOpacity { has_varying_alpha(src) } else { false };

    // Modes like Clear, Src, SrcIn, SrcOut, DstIn, DstAtop affect pixels OUTSIDE the source
    // rectangle as well when source is treated as transparent outside its bounds.
    let affects_outside = matches!(
        method,
        ComposeMethod::Clear
            | ComposeMethod::Src
            | ComposeMethod::SrcIn
            | ComposeMethod::SrcOut
            | ComposeMethod::DstIn
            | ComposeMethod::DstAtop
    ) || dst_scale < 1.0;

    let y_start = if affects_outside { 0 } else { oy.max(0) as u32 };
    let y_end =
        if affects_outside { dh } else { (oy + i64::from(sh)).clamp(0, i64::from(dh)) as u32 };
    if y_start >= y_end {
        return;
    }

    let x_start_overlap = ox.max(0) as u32;
    let x_end_overlap = (ox + i64::from(sw)).clamp(0, i64::from(dw)) as u32;

    let row_stride = (dw as usize) * 4;
    let slice_start = (y_start as usize) * row_stride;
    let slice_end = (y_end as usize) * row_stride;

    dst.as_mut()[slice_start..slice_end].par_chunks_exact_mut(row_stride).enumerate().for_each(
        |(row_idx, dst_row)| {
            let y = y_start + row_idx as u32;
            let sy_i = i64::from(y) - oy;
            let row_in_src = sy_i >= 0 && sy_i < i64::from(sh);

            let (x0, x1) = if affects_outside {
                (0u32, dw)
            } else if row_in_src {
                (x_start_overlap, x_end_overlap)
            } else {
                return;
            };

            for x in x0..x1 {
                let di = (x as usize) * 4;
                let orig_dst = [
                    f32::from(dst_row[di]) / 255.0,
                    f32::from(dst_row[di + 1]) / 255.0,
                    f32::from(dst_row[di + 2]) / 255.0,
                    f32::from(dst_row[di + 3]) / 255.0,
                ];
                let d_px = [orig_dst[0], orig_dst[1], orig_dst[2], orig_dst[3] * dst_scale];

                let sx_i = i64::from(x) - ox;
                let s_px = if row_in_src && sx_i >= 0 && sx_i < i64::from(sw) {
                    let sp = src.get_pixel(sx_i as u32, sy_i as u32).0;
                    [
                        f32::from(sp[0]) / 255.0,
                        f32::from(sp[1]) / 255.0,
                        f32::from(sp[2]) / 255.0,
                        (f32::from(sp[3]) / 255.0) * src_scale,
                    ]
                } else {
                    [0.0, 0.0, 0.0, 0.0]
                };

                let mut out = composite_pixel(d_px, s_px, method, varying_alpha);

                // Optional 3rd-image clip mask: white (1.0) takes composited result, black (0.0) keeps original dst.
                if let Some(m_buf) = mask
                    && x < m_buf.width()
                    && y < m_buf.height()
                {
                    let mp = m_buf.get_pixel(x, y).0;
                    let m = (0.2126 * f32::from(mp[0])
                        + 0.7152 * f32::from(mp[1])
                        + 0.0722 * f32::from(mp[2]))
                        / 255.0;
                    for c in 0..4 {
                        out[c] = orig_dst[c] * (1.0 - m) + out[c] * m;
                    }
                }

                dst_row[di] = (out[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                dst_row[di + 1] = (out[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                dst_row[di + 2] = (out[2].clamp(0.0, 1.0) * 255.0).round() as u8;
                dst_row[di + 3] = (out[3].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        },
    );
}

fn has_varying_alpha_f32(raw: &[f32]) -> bool {
    raw.as_chunks::<4>().0.iter().any(|px| px[3] < 1.0 - 1e-6)
}

/// Composites `src` onto `dst` in place in normalized `f32` RGBA precision.
#[allow(clippy::too_many_arguments)]
fn composite_onto_rgba_f32(
    dst: &mut [f32],
    dw: u32,
    dh: u32,
    src: &[f32],
    sw: u32,
    sh: u32,
    ox: i64,
    oy: i64,
    method: ComposeMethod,
    dissolve: Option<DissolveConfig>,
    mask: Option<(&[f32], u32, u32)>,
) {
    if dw == 0 || dh == 0 || sw == 0 || sh == 0 {
        return;
    }

    let (src_scale, dst_scale) = match dissolve {
        Some(d) => (d.src_scale, d.dst_scale),
        None => (1.0f32, 1.0f32),
    };
    let varying_alpha =
        if method == ComposeMethod::CopyOpacity { has_varying_alpha_f32(src) } else { false };

    let affects_outside = matches!(
        method,
        ComposeMethod::Clear
            | ComposeMethod::Src
            | ComposeMethod::SrcIn
            | ComposeMethod::SrcOut
            | ComposeMethod::DstIn
            | ComposeMethod::DstAtop
    ) || dst_scale < 1.0;

    let y_start = if affects_outside { 0 } else { oy.max(0) as u32 };
    let y_end =
        if affects_outside { dh } else { (oy + i64::from(sh)).clamp(0, i64::from(dh)) as u32 };
    if y_start >= y_end {
        return;
    }

    let x_start_overlap = ox.max(0) as u32;
    let x_end_overlap = (ox + i64::from(sw)).clamp(0, i64::from(dw)) as u32;

    let row_stride = (dw as usize) * 4;
    let src_stride = (sw as usize) * 4;
    let slice_start = (y_start as usize) * row_stride;
    let slice_end = (y_end as usize) * row_stride;

    dst[slice_start..slice_end].par_chunks_exact_mut(row_stride).enumerate().for_each(
        |(row_idx, dst_row)| {
            let y = y_start + row_idx as u32;
            let sy_i = i64::from(y) - oy;
            let row_in_src = sy_i >= 0 && sy_i < i64::from(sh);

            let (x0, x1) = if affects_outside {
                (0u32, dw)
            } else if row_in_src {
                (x_start_overlap, x_end_overlap)
            } else {
                return;
            };

            for x in x0..x1 {
                let di = (x as usize) * 4;
                let orig_dst = [dst_row[di], dst_row[di + 1], dst_row[di + 2], dst_row[di + 3]];
                let d_px = [orig_dst[0], orig_dst[1], orig_dst[2], orig_dst[3] * dst_scale];

                let sx_i = i64::from(x) - ox;
                let s_px = if row_in_src && sx_i >= 0 && sx_i < i64::from(sw) {
                    let si = (sy_i as usize) * src_stride + (sx_i as usize) * 4;
                    [src[si], src[si + 1], src[si + 2], src[si + 3] * src_scale]
                } else {
                    [0.0, 0.0, 0.0, 0.0]
                };

                let mut out = composite_pixel(d_px, s_px, method, varying_alpha);

                if let Some((m_raw, mw, mh)) = mask
                    && x < mw
                    && y < mh
                {
                    let mi = ((y as usize) * (mw as usize) + (x as usize)) * 4;
                    let m = 0.2126 * m_raw[mi] + 0.7152 * m_raw[mi + 1] + 0.0722 * m_raw[mi + 2];
                    for c in 0..4 {
                        out[c] = orig_dst[c] * (1.0 - m) + out[c] * m;
                    }
                }

                dst_row[di] = out[0].clamp(0.0, 1.0);
                dst_row[di + 1] = out[1].clamp(0.0, 1.0);
                dst_row[di + 2] = out[2].clamp(0.0, 1.0);
                dst_row[di + 3] = out[3].clamp(0.0, 1.0);
            }
        },
    );
}

fn target_dims_for_geometry(sw: u32, sh: u32, geom: Geometry) -> Option<(u32, u32)> {
    if sw == 0 || sh == 0 {
        return None;
    }
    let (tw, th) = match (geom.width, geom.height) {
        (Some(w), Some(h)) => {
            let scale = (w / f64::from(sw)).min(h / f64::from(sh));
            (
                (f64::from(sw) * scale).round().max(1.0) as u32,
                (f64::from(sh) * scale).round().max(1.0) as u32,
            )
        }
        (Some(w), None) => {
            let scale = w / f64::from(sw);
            (w.round().max(1.0) as u32, (f64::from(sh) * scale).round().max(1.0) as u32)
        }
        (None, Some(h)) => {
            let scale = h / f64::from(sh);
            ((f64::from(sw) * scale).round().max(1.0) as u32, h.round().max(1.0) as u32)
        }
        (None, None) => return None,
    };
    if tw == sw && th == sh { None } else { Some((tw, th)) }
}

// -----------------------------------------------------------------------------
// -composite (RewriteOperation::Composite)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompositeConfig {
    pub method: ComposeMethod,
    pub gravity: Gravity,
    pub geometry: Option<Geometry>,
    pub dissolve: Option<DissolveConfig>,
}

fn resize_for_geometry(buf: RgbaImage, geom: Geometry) -> RgbaImage {
    let (sw, sh) = buf.dimensions();
    if sw == 0 || sh == 0 {
        return buf;
    }
    let (tw, th) = match (geom.width, geom.height) {
        (Some(w), Some(h)) => {
            // Preserve aspect ratio to fit within WxH (ImageMagick -geometry WxH default).
            let scale = (w / f64::from(sw)).min(h / f64::from(sh));
            (
                (f64::from(sw) * scale).round().max(1.0) as u32,
                (f64::from(sh) * scale).round().max(1.0) as u32,
            )
        }
        (Some(w), None) => {
            let scale = w / f64::from(sw);
            (w.round().max(1.0) as u32, (f64::from(sh) * scale).round().max(1.0) as u32)
        }
        (None, Some(h)) => {
            let scale = h / f64::from(sh);
            ((f64::from(sw) * scale).round().max(1.0) as u32, h.round().max(1.0) as u32)
        }
        (None, None) => return buf,
    };
    if tw == sw && th == sh {
        return buf;
    }
    image::imageops::resize(&buf, tw, th, image::imageops::FilterType::CatmullRom)
}

pub fn composite(sequence: &mut Vec<Image>, config: &CompositeConfig) -> Result<(), MagickError> {
    if sequence.len() < 2 {
        return Err(wm_err!(
            "-composite requires at least 2 images on the stack (destination and source)"
        ));
    }

    // Match ImageMagick `convert dst src [mask] -composite`: consume 3 images when exactly 3 are
    // present (dst, src, mask), otherwise consume the top 2 (dst, src).
    let mask_img = if sequence.len() == 3 { sequence.pop() } else { None };
    let mut src_img =
        sequence.pop().ok_or_else(|| wm_err!("missing source image for -composite"))?;
    let mut dst_img =
        sequence.pop().ok_or_else(|| wm_err!("missing destination image for -composite"))?;

    let mut precision = BitPrecision::of(&dst_img.pixels).max(BitPrecision::of(&src_img.pixels));
    if let Some(m) = &mask_img {
        precision = precision.max(BitPrecision::of(&m.pixels));
    }

    if precision != BitPrecision::U8 {
        if let Some(geom) = config.geometry
            && let Some((tw, th)) =
                target_dims_for_geometry(src_img.pixels.width(), src_img.pixels.height(), geom)
        {
            resize_to_exact(&mut src_img.pixels, tw, th, Some(Filter::Catrom))?;
        }
        let (dw, dh) = (dst_img.pixels.width(), dst_img.pixels.height());
        let (sw, sh) = (src_img.pixels.width(), src_img.pixels.height());
        let mut dst_f32 = to_rgba_f32_raw(&dst_img.pixels);
        let src_f32 = to_rgba_f32_raw(&src_img.pixels);
        let mask_f32 = mask_img
            .as_ref()
            .map(|m| (to_rgba_f32_raw(&m.pixels), m.pixels.width(), m.pixels.height()));

        let dx = config.geometry.and_then(|g| g.xoffset).unwrap_or(0.0).round() as i64;
        let dy = config.geometry.and_then(|g| g.yoffset).unwrap_or(0.0).round() as i64;
        let (ox, oy) = config.gravity.resolve_offset(dw, dh, sw, sh, dx, dy);

        composite_onto_rgba_f32(
            &mut dst_f32,
            dw,
            dh,
            &src_f32,
            sw,
            sh,
            ox,
            oy,
            config.method,
            config.dissolve,
            mask_f32.as_ref().map(|(raw, mw, mh)| (raw.as_slice(), *mw, *mh)),
        );

        dst_img.pixels = from_rgba_f32_raw(&dst_f32, dw, dh, precision, false)
            .ok_or_else(|| wm_err!("failed to allocate composited output buffer"))?;
        dst_img.set_color_type_from_pixels();
        sequence.push(dst_img);
        return Ok(());
    }

    let mut dst_rgba = dst_img.pixels.to_rgba8();
    let mut src_rgba = src_img.pixels.to_rgba8();
    if let Some(geom) = config.geometry {
        src_rgba = resize_for_geometry(src_rgba, geom);
    }
    let mask_rgba = mask_img.map(|m| m.pixels.to_rgba8());

    let dx = config.geometry.and_then(|g| g.xoffset).unwrap_or(0.0).round() as i64;
    let dy = config.geometry.and_then(|g| g.yoffset).unwrap_or(0.0).round() as i64;
    let (ox, oy) = config.gravity.resolve_offset(
        dst_rgba.width(),
        dst_rgba.height(),
        src_rgba.width(),
        src_rgba.height(),
        dx,
        dy,
    );

    composite_onto_rgba8(
        &mut dst_rgba,
        &src_rgba,
        ox,
        oy,
        config.method,
        config.dissolve,
        mask_rgba.as_ref(),
    );

    dst_img.pixels = DynamicImage::ImageRgba8(dst_rgba);
    dst_img.set_color_type_from_pixels();
    sequence.push(dst_img);
    Ok(())
}

// -----------------------------------------------------------------------------
// -flatten (RewriteOperation::Flatten)
// -----------------------------------------------------------------------------

pub fn flatten(
    sequence: &mut Vec<Image>,
    background: Color,
    method: ComposeMethod,
) -> Result<(), MagickError> {
    if sequence.is_empty() {
        return Err(wm_err!("-flatten requires at least 1 image on the stack"));
    }

    let layers = std::mem::take(sequence);
    let precision = BitPrecision::max_of(&layers);
    let mut first = layers.into_iter();
    let mut base = first.next().ok_or_else(|| wm_err!("no images to flatten"))?;

    let (w, h) = (base.pixels.width(), base.pixels.height());
    if precision != BitPrecision::U8 {
        let bg_f = background.to_rgba_f32();
        let mut canvas = vec![0.0f32; (w as usize) * (h as usize) * 4];
        canvas.par_chunks_exact_mut(4).for_each(|px| px.copy_from_slice(&bg_f));

        let first_f32 = to_rgba_f32_raw(&base.pixels);
        composite_onto_rgba_f32(&mut canvas, w, h, &first_f32, w, h, 0, 0, method, None, None);

        for layer in first {
            let (lw, lh) = (layer.pixels.width(), layer.pixels.height());
            let layer_f32 = to_rgba_f32_raw(&layer.pixels);
            composite_onto_rgba_f32(
                &mut canvas,
                w,
                h,
                &layer_f32,
                lw,
                lh,
                0,
                0,
                method,
                None,
                None,
            );
        }

        let strip_alpha = !background.has_transparency() && !has_varying_alpha_f32(&canvas);
        base.pixels = from_rgba_f32_raw(&canvas, w, h, precision, strip_alpha)
            .ok_or_else(|| wm_err!("failed to allocate flattened output buffer"))?;
        base.set_color_type_from_pixels();
        sequence.push(base);
        return Ok(());
    }

    let bg_px = Rgba(background.to_rgba8());
    let mut canvas = RgbaImage::from_pixel(w, h, bg_px);

    let first_rgba = base.pixels.to_rgba8();
    composite_onto_rgba8(&mut canvas, &first_rgba, 0, 0, method, None, None);

    for layer in first {
        let layer_rgba = layer.pixels.to_rgba8();
        composite_onto_rgba8(&mut canvas, &layer_rgba, 0, 0, method, None, None);
    }

    if !background.has_transparency() && !has_varying_alpha(&canvas) {
        base.pixels = DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(canvas).to_rgb8());
    } else {
        base.pixels = DynamicImage::ImageRgba8(canvas);
    }
    base.set_color_type_from_pixels();
    sequence.push(base);
    Ok(())
}

// -----------------------------------------------------------------------------
// -watermark (single or staggered-tiled watermarking)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WatermarkConfig {
    /// Opacity in `[0.0, 1.0]` (default `0.30`).
    pub opacity: f32,
    /// Optional target width as percentage of base image width (e.g. `20.0` => 20%).
    pub scale_pct: Option<f64>,
    /// Optional clockwise rotation angle in degrees.
    pub angle: f64,
    /// When true, tiles the watermark across the entire base image in a staggered brick grid.
    pub tile: bool,
    /// Gap in pixels between tiled watermarks (default `48`).
    pub spacing: u32,
    pub method: ComposeMethod,
    pub gravity: Gravity,
    pub geometry: Option<Geometry>,
}

impl WatermarkConfig {
    /// Parses `'default'` or comma-separated options:
    /// `[opacity[%]][,scale=<pct>[%]][,angle=<deg>][,spacing=<px>][,tile]`
    /// e.g. `30%`, `25%,scale=20%,angle=-30,tile,spacing=64`.
    pub fn parse_arg(
        s: &str,
        method: ComposeMethod,
        gravity: Gravity,
        geometry: Option<Geometry>,
    ) -> Result<Self, ArgParseErr> {
        let mut cfg = Self {
            opacity: 0.30,
            scale_pct: None,
            angle: 0.0,
            tile: false,
            spacing: 48,
            method,
            gravity,
            geometry,
        };

        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
            return Ok(cfg);
        }

        let mut opacity_set = false;
        for token in trimmed.split(',') {
            let tok = token.trim();
            if tok.is_empty() {
                continue;
            }
            if tok.eq_ignore_ascii_case("tile") {
                cfg.tile = true;
                continue;
            }
            if let Some((k, v)) = tok.split_once('=') {
                let key = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match key.as_str() {
                    "opacity" | "alpha" => {
                        let n: f64 =
                            val.strip_suffix('%').unwrap_or(val).trim().parse().map_err(|_| {
                                ArgParseErr::with_msg(format!("invalid watermark opacity `{val}`"))
                            })?;
                        if !n.is_finite() || !(0.0..=100.0).contains(&n) {
                            return Err(ArgParseErr::with_msg(
                                "watermark opacity must be in [0, 100]",
                            ));
                        }
                        cfg.opacity = (n / 100.0) as f32;
                        opacity_set = true;
                    }
                    "scale" => {
                        let n: f64 =
                            val.strip_suffix('%').unwrap_or(val).trim().parse().map_err(|_| {
                                ArgParseErr::with_msg(format!("invalid watermark scale `{val}`"))
                            })?;
                        if !n.is_finite() || !(1.0..=200.0).contains(&n) {
                            return Err(ArgParseErr::with_msg(
                                "watermark scale must be in [1%, 200%]",
                            ));
                        }
                        cfg.scale_pct = Some(n);
                    }
                    "angle" | "rotate" => {
                        let a: f64 = val.parse().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid watermark angle `{val}`"))
                        })?;
                        if !a.is_finite() {
                            return Err(ArgParseErr::with_msg("watermark angle must be finite"));
                        }
                        cfg.angle = a;
                    }
                    "spacing" | "gap" => {
                        let sp: u32 = val.parse().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid watermark spacing `{val}`"))
                        })?;
                        cfg.spacing = sp;
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown watermark option `{key}` (expected: opacity, scale, angle, spacing, tile)"
                        )));
                    }
                }
            } else if !opacity_set {
                let n: f64 = tok.strip_suffix('%').unwrap_or(tok).trim().parse().map_err(|_| {
                    ArgParseErr::with_msg(format!("invalid watermark argument `{tok}`"))
                })?;
                if !n.is_finite() || !(0.0..=100.0).contains(&n) {
                    return Err(ArgParseErr::with_msg("watermark opacity must be in [0, 100]"));
                }
                cfg.opacity = (n / 100.0) as f32;
                opacity_set = true;
            } else {
                return Err(ArgParseErr::with_msg(format!(
                    "unexpected watermark token `{tok}` (use key=value or 'tile')"
                )));
            }
        }

        Ok(cfg)
    }
}

pub fn watermark(sequence: &mut Vec<Image>, config: &WatermarkConfig) -> Result<(), MagickError> {
    if sequence.len() < 2 {
        return Err(wm_err!(
            "-watermark requires at least 2 images on the stack (base image and watermark)"
        ));
    }

    let mut mark_img = sequence.pop().ok_or_else(|| wm_err!("missing watermark image"))?;
    let mut base_img = sequence.pop().ok_or_else(|| wm_err!("missing base image"))?;

    let precision = BitPrecision::of(&base_img.pixels).max(BitPrecision::of(&mark_img.pixels));
    if precision != BitPrecision::U8 {
        let (dw, dh) = (base_img.pixels.width(), base_img.pixels.height());
        if let Some(scale_pct) = config.scale_pct {
            let target_w = ((f64::from(dw) * scale_pct / 100.0).round() as u32).max(1);
            let scale = f64::from(target_w) / f64::from(mark_img.pixels.width().max(1));
            let target_h = ((f64::from(mark_img.pixels.height()) * scale).round() as u32).max(1);
            resize_to_exact(&mut mark_img.pixels, target_w, target_h, Some(Filter::Catrom))?;
        } else if let Some(geom) = config.geometry
            && let Some((tw, th)) =
                target_dims_for_geometry(mark_img.pixels.width(), mark_img.pixels.height(), geom)
        {
            resize_to_exact(&mut mark_img.pixels, tw, th, Some(Filter::Catrom))?;
        }

        if config.angle.abs() > 1e-6 {
            rotate_pixels(&mut mark_img, config.angle, Color::TRANSPARENT)?;
        }

        let (mw, mh) = (mark_img.pixels.width(), mark_img.pixels.height());
        let mut dst_f32 = to_rgba_f32_raw(&base_img.pixels);
        let mark_f32 = to_rgba_f32_raw(&mark_img.pixels);
        let dissolve = Some(DissolveConfig { src_scale: config.opacity, dst_scale: 1.0 });

        if config.tile {
            let step_x = i64::from(mw.max(1)) + i64::from(config.spacing);
            let step_y = i64::from(mh.max(1)) + i64::from(config.spacing);
            let dw_i = i64::from(dw);
            let dh_i = i64::from(dh);

            let mut row = 0i64;
            let mut y = 0i64;
            while y < dh_i {
                let stagger = if row % 2 == 1 { step_x / 2 } else { 0 };
                let mut x = -stagger;
                while x < dw_i {
                    composite_onto_rgba_f32(
                        &mut dst_f32,
                        dw,
                        dh,
                        &mark_f32,
                        mw,
                        mh,
                        x,
                        y,
                        config.method,
                        dissolve,
                        None,
                    );
                    x += step_x;
                }
                y += step_y;
                row += 1;
            }
        } else {
            let dx = config.geometry.and_then(|g| g.xoffset).unwrap_or(0.0).round() as i64;
            let dy = config.geometry.and_then(|g| g.yoffset).unwrap_or(0.0).round() as i64;
            let (ox, oy) = config.gravity.resolve_offset(dw, dh, mw, mh, dx, dy);
            composite_onto_rgba_f32(
                &mut dst_f32,
                dw,
                dh,
                &mark_f32,
                mw,
                mh,
                ox,
                oy,
                config.method,
                dissolve,
                None,
            );
        }

        base_img.pixels = from_rgba_f32_raw(&dst_f32, dw, dh, precision, false)
            .ok_or_else(|| wm_err!("failed to allocate watermarked output buffer"))?;
        base_img.set_color_type_from_pixels();
        sequence.push(base_img);
        return Ok(());
    }

    let mut dst_rgba = base_img.pixels.to_rgba8();
    let mut mark_rgba = mark_img.pixels.to_rgba8();

    if let Some(scale_pct) = config.scale_pct {
        let target_w = ((f64::from(dst_rgba.width()) * scale_pct / 100.0).round() as u32).max(1);
        let scale = f64::from(target_w) / f64::from(mark_rgba.width().max(1));
        let target_h = ((f64::from(mark_rgba.height()) * scale).round() as u32).max(1);
        mark_rgba = image::imageops::resize(
            &mark_rgba,
            target_w,
            target_h,
            image::imageops::FilterType::CatmullRom,
        );
    } else if let Some(geom) = config.geometry {
        mark_rgba = resize_for_geometry(mark_rgba, geom);
    }

    if config.angle.abs() > 1e-6 {
        mark_rgba = rotate_rgba8(&mark_rgba, config.angle, Color::TRANSPARENT);
    }

    let dissolve = Some(DissolveConfig { src_scale: config.opacity, dst_scale: 1.0 });

    if config.tile {
        let step_x = i64::from(mark_rgba.width().max(1)) + i64::from(config.spacing);
        let step_y = i64::from(mark_rgba.height().max(1)) + i64::from(config.spacing);
        let dw = i64::from(dst_rgba.width());
        let dh = i64::from(dst_rgba.height());

        let mut row = 0i64;
        let mut y = 0i64;
        while y < dh {
            let stagger = if row % 2 == 1 { step_x / 2 } else { 0 };
            let mut x = -stagger;
            while x < dw {
                composite_onto_rgba8(
                    &mut dst_rgba,
                    &mark_rgba,
                    x,
                    y,
                    config.method,
                    dissolve,
                    None,
                );
                x += step_x;
            }
            y += step_y;
            row += 1;
        }
    } else {
        let dx = config.geometry.and_then(|g| g.xoffset).unwrap_or(0.0).round() as i64;
        let dy = config.geometry.and_then(|g| g.yoffset).unwrap_or(0.0).round() as i64;
        let (ox, oy) = config.gravity.resolve_offset(
            dst_rgba.width(),
            dst_rgba.height(),
            mark_rgba.width(),
            mark_rgba.height(),
            dx,
            dy,
        );
        composite_onto_rgba8(&mut dst_rgba, &mark_rgba, ox, oy, config.method, dissolve, None);
    }

    base_img.pixels = DynamicImage::ImageRgba8(dst_rgba);
    base_img.set_color_type_from_pixels();
    sequence.push(base_img);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::InputProperties;
    use image::ExtendedColorType;

    fn make_solid(w: u32, h: u32, rgba: [u8; 4]) -> Image {
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            pixels: DynamicImage::ImageRgba8(RgbaImage::from_pixel(w, h, Rgba(rgba))),
            properties: InputProperties {
                filename: "layer.png".into(),
                color_type: ExtendedColorType::Rgba8,
            },
            animation: Default::default(),
        }
    }

    #[test]
    fn composite_over_with_gravity_and_dissolve() {
        let mut seq =
            vec![make_solid(20, 20, [0, 0, 255, 255]), make_solid(6, 6, [255, 0, 0, 255])];
        let cfg = CompositeConfig {
            method: ComposeMethod::Over,
            gravity: Gravity::SouthEast,
            geometry: Some(Geometry {
                width: None,
                height: None,
                xoffset: Some(2.0),
                yoffset: Some(2.0),
            }),
            dissolve: Some(DissolveConfig::parse_arg("50%").unwrap()),
        };
        composite(&mut seq, &cfg).unwrap();
        assert_eq!(seq.len(), 1);
        let out = seq[0].pixels.as_rgba8().unwrap();
        // Top-left unaffected (pure blue).
        assert_eq!(out.get_pixel(0, 0).0, [0, 0, 255, 255]);
        // SouthEast with +2+2 places 6x6 at x=12..18, y=12..18 -> 50% red over blue = [128, 0, 128, 255].
        let p = out.get_pixel(15, 15).0;
        assert!(p[0].abs_diff(128) <= 1 && p[1] == 0 && p[2].abs_diff(128) <= 1 && p[3] == 255);
    }

    #[test]
    fn composite_blend_modes_multiply_and_dst_in() {
        // Multiply: 50% gray * red = dark red.
        let mut seq =
            vec![make_solid(4, 4, [128, 128, 128, 255]), make_solid(4, 4, [255, 0, 0, 255])];
        composite(
            &mut seq,
            &CompositeConfig {
                method: ComposeMethod::Multiply,
                gravity: Gravity::NorthWest,
                geometry: None,
                dissolve: None,
            },
        )
        .unwrap();
        let px = seq[0].pixels.as_rgba8().unwrap().get_pixel(0, 0).0;
        assert_eq!(px, [128, 0, 0, 255]);

        // DstIn masking: transparent source clips destination to transparent.
        let mut seq2 = vec![make_solid(4, 4, [200, 100, 50, 255]), make_solid(4, 4, [0, 0, 0, 0])];
        composite(
            &mut seq2,
            &CompositeConfig {
                method: ComposeMethod::DstIn,
                gravity: Gravity::NorthWest,
                geometry: None,
                dissolve: None,
            },
        )
        .unwrap();
        assert_eq!(seq2[0].pixels.as_rgba8().unwrap().get_pixel(0, 0).0[3], 0);
    }

    #[test]
    fn composite_three_image_mask() {
        // dst = blue, src = red, mask = left half black (keep dst), right half white (take src).
        let dst = make_solid(4, 2, [0, 0, 255, 255]);
        let src = make_solid(4, 2, [255, 0, 0, 255]);
        let mut mask_buf = RgbaImage::new(4, 2);
        for y in 0..2 {
            for x in 0..4 {
                let v = if x < 2 { 0 } else { 255 };
                mask_buf.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
        let mask = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            pixels: DynamicImage::ImageRgba8(mask_buf),
            properties: InputProperties {
                filename: "mask.png".into(),
                color_type: ExtendedColorType::Rgba8,
            },
            animation: Default::default(),
        };
        let mut seq = vec![dst, src, mask];
        composite(
            &mut seq,
            &CompositeConfig {
                method: ComposeMethod::Over,
                gravity: Gravity::NorthWest,
                geometry: None,
                dissolve: None,
            },
        )
        .unwrap();
        assert_eq!(seq.len(), 1);
        let out = seq[0].pixels.as_rgba8().unwrap();
        assert_eq!(out.get_pixel(0, 0).0, [0, 0, 255, 255]);
        assert_eq!(out.get_pixel(3, 0).0, [255, 0, 0, 255]);
    }

    #[test]
    fn flatten_composites_stack_over_opaque_background() {
        let mut seq = vec![make_solid(8, 8, [255, 0, 0, 128]), make_solid(4, 4, [0, 255, 0, 255])];
        flatten(&mut seq, Color::WHITE, ComposeMethod::Over).unwrap();
        assert_eq!(seq.len(), 1);
        let rgb = seq[0].pixels.as_rgb8().unwrap();
        // Top-left covered by opaque green.
        assert_eq!(rgb.get_pixel(0, 0).0, [0, 255, 0]);
        // Bottom-right is 50% red over white -> light pink (~255, 127, 127).
        let p = rgb.get_pixel(7, 7).0;
        assert_eq!(p[0], 255);
        assert!(p[1].abs_diff(127) <= 1);
        assert!(p[2].abs_diff(127) <= 1);
    }

    #[test]
    fn watermark_tiled_applies_across_base() {
        let mut seq =
            vec![make_solid(64, 64, [20, 20, 20, 255]), make_solid(8, 8, [255, 255, 255, 255])];
        let cfg = WatermarkConfig::parse_arg(
            "40%,angle=-25,tile,spacing=8",
            ComposeMethod::Over,
            Gravity::Center,
            None,
        )
        .unwrap();
        watermark(&mut seq, &cfg).unwrap();
        assert_eq!(seq.len(), 1);
        let out = seq[0].pixels.as_rgba8().unwrap();
        let bright_pixels = out.pixels().iter().filter(|p| p[0] > 50).count();
        assert!(bright_pixels > 200, "expected tiled watermark to cover multiple regions");
    }
}
