//! Optical lens operations:
//! - `-lens-distort`: Brown-Conrady radial barrel/pincushion distortion (`k1`, `k2`) with optional
//!   auto-crop and shared Catmull-Rom bicubic resampling.
//! - `-vignette`: Post-crop vignette with amount, midpoint, roundness, feather, and highlight
//!   priority in linear light.

use oklab::Oklab;
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr,
    arg_parsers::Color,
    error::MagickError,
    image::Image,
    operations::{
        perspective::{PerspectiveInterp, warp_dynamic_image_with_map},
        pixel_format::{
            extract_rgb_f32, linear_to_srgb, oklab_to_srgb_gamut_mapped, srgb_to_linear,
            srgb_to_oklab_f32, write_rgb_f32,
        },
    },
};

/// Auto-crop behavior when radial distortion pulls image borders inward.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LensCropMode {
    /// Keep original output dimensions and fill out-of-bounds areas with `-background`.
    #[default]
    None,
    /// Zoom into the largest valid aspect-preserving inscribed rectangle while keeping `W x H`
    /// output dimensions in a single resampling pass.
    Fill,
    /// Crop output dimensions to the largest valid inscribed rectangle without upscaling.
    Trim,
}

impl LensCropMode {
    fn parse(val: &str) -> Result<Self, ArgParseErr> {
        match val.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "false" | "0" => Ok(Self::None),
            "fill" | "zoom" | "auto" | "true" | "on" | "1" => Ok(Self::Fill),
            "trim" | "crop" | "tight" => Ok(Self::Trim),
            other => Err(ArgParseErr::with_msg(format!(
                "invalid lens-distort crop mode `{other}` (expected none, fill, or trim)"
            ))),
        }
    }
}

/// Configuration for Brown-Conrady radial barrel/pincushion distortion (`-lens-distort`).
///
/// Maps normalized destination coordinates `(u, v)` relative to `(cx, cy)` (divided by half the
/// image diagonal) to source coordinates via `r_s = r * (1 + k1 * r^2 + k2 * r^4)`.
/// Negative `k1` corrects barrel distortion (warps a rectilinear grid inward into pincushion);
/// positive `k1` corrects pincushion distortion (warps a rectilinear grid outward into barrel).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LensDistortConfig {
    /// Primary quadratic radial distortion coefficient in `[-1.0, 1.0]`.
    pub k1: f64,
    /// Secondary quartic radial distortion coefficient in `[-1.0, 1.0]`.
    pub k2: f64,
    /// Normalized horizontal optical center in `[0.0, 1.0]` (default `0.5`).
    pub cx: f64,
    /// Normalized vertical optical center in `[0.0, 1.0]` (default `0.5`).
    pub cy: f64,
    /// Manual coordinate scale in `[0.25, 4.0]` when `crop == LensCropMode::None` (default `1.0`).
    pub scale: f64,
    /// Optional auto-crop mode to eliminate empty borders/corners.
    pub crop: LensCropMode,
    /// Resampling kernel (defaults to Catmull-Rom bicubic).
    pub interp: PerspectiveInterp,
    /// Fill color for out-of-bounds pixels (overridden by `-background` modifier).
    pub background: Color,
}

impl Default for LensDistortConfig {
    fn default() -> Self {
        Self {
            k1: 0.0,
            k2: 0.0,
            cx: 0.5,
            cy: 0.5,
            scale: 1.0,
            crop: LensCropMode::None,
            interp: PerspectiveInterp::Bicubic,
            background: Color::BLACK,
        }
    }
}

fn parse_range_f64(val: &str, lo: f64, hi: f64, label: &str) -> Result<f64, ArgParseErr> {
    let parsed: f64 = val
        .trim()
        .parse()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid {label} `{val}`")))?;
    if !parsed.is_finite() || parsed < lo || parsed > hi {
        return Err(ArgParseErr::with_msg(format!("{label} must be in {lo}..={hi}, got `{val}`")));
    }
    Ok(parsed)
}

fn parse_center_f64(val: &str, label: &str) -> Result<f64, ArgParseErr> {
    let trimmed = val.trim();
    let parsed = if let Some(pct) = trimmed.strip_suffix('%') {
        let p: f64 = pct
            .trim()
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid {label} `{val}`")))?;
        p / 100.0
    } else {
        trimmed
            .parse::<f64>()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid {label} `{val}`")))?
    };
    if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
        return Err(ArgParseErr::with_msg(format!(
            "{label} must be in 0.0..=1.0 (or 0%..=100%), got `{val}`"
        )));
    }
    Ok(parsed)
}

impl LensDistortConfig {
    /// Parses positional `k1[,k2]` or comma-separated key/value options:
    /// `[k1=-1..1][,k2=-1..1][,cx=0..1][,cy=0..1][,scale=0.25..4][,auto-crop|crop=fill|trim|none][,interp=bicubic|bilinear|nearest]`.
    ///
    /// # Errors
    /// Returns [`ArgParseErr`] if any parameter is malformed or out of range.
    pub fn parse_arg(s: &str, background: Color) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "lens-distort requires parameters (e.g. `k1=-0.15,k2=0.04,auto-crop` or `-0.15,0.04`)",
            ));
        }

        let mut cfg = Self { background, ..Self::default() };
        let mut positional_idx = 0usize;

        for token in trimmed.split(',') {
            let tok = token.trim();
            if tok.is_empty() {
                continue;
            }
            if let Some((raw_key, raw_val)) = tok.split_once('=') {
                let key = raw_key.trim().to_ascii_lowercase().replace('-', "_");
                let val = raw_val.trim();
                match key.as_str() {
                    "k1" => {
                        cfg.k1 = parse_range_f64(val, -1.0, 1.0, "lens-distort k1")?;
                    }
                    "k2" => {
                        cfg.k2 = parse_range_f64(val, -1.0, 1.0, "lens-distort k2")?;
                    }
                    "cx" => {
                        cfg.cx = parse_center_f64(val, "lens-distort cx")?;
                    }
                    "cy" => {
                        cfg.cy = parse_center_f64(val, "lens-distort cy")?;
                    }
                    "scale" | "zoom" => {
                        cfg.scale = parse_range_f64(val, 0.25, 4.0, "lens-distort scale")?;
                    }
                    "crop" | "auto_crop" | "autocrop" => {
                        cfg.crop = LensCropMode::parse(val)?;
                    }
                    "interp" | "interpolation" | "filter" => {
                        cfg.interp = PerspectiveInterp::parse(val)?;
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown lens-distort option `{raw_key}` (expected k1, k2, cx, cy, scale, crop, auto-crop, interp)"
                        )));
                    }
                }
            } else {
                match tok.to_ascii_lowercase().as_str() {
                    "auto-crop" | "autocrop" | "auto_crop" | "crop" | "fill" => {
                        cfg.crop = LensCropMode::Fill;
                    }
                    "trim" => {
                        cfg.crop = LensCropMode::Trim;
                    }
                    "no-crop" | "nocrop" => {
                        cfg.crop = LensCropMode::None;
                    }
                    _ => match positional_idx {
                        0 => {
                            cfg.k1 = parse_range_f64(tok, -1.0, 1.0, "lens-distort k1")?;
                            positional_idx += 1;
                        }
                        1 => {
                            cfg.k2 = parse_range_f64(tok, -1.0, 1.0, "lens-distort k2")?;
                            positional_idx += 1;
                        }
                        _ => {
                            return Err(ArgParseErr::with_msg(format!(
                                "unexpected lens-distort token `{tok}` (use key=value such as k1=-0.15,k2=0.04,auto-crop)"
                            )));
                        }
                    },
                }
            }
        }

        Ok(cfg)
    }
}

/// Returns `true` iff `r_s(r) = r * (1 + k1 * r^2 + k2 * r^4)` is strictly increasing on
/// `[0, sqrt(r_max_sq)]`, preventing radial foldover artifacts.
#[inline]
fn is_radial_monotonic_up_to(k1: f64, k2: f64, r_max_sq: f64) -> bool {
    const DERIV_EPS: f64 = 1e-6;
    // d(r_s)/dr = 1 + 3*k1*t + 5*k2*t^2 for t = r^2 in [0, r_max_sq].
    let deriv_at = |t: f64| 1.0 + 3.0 * k1 * t + 5.0 * k2 * t * t;
    if deriv_at(r_max_sq) <= DERIV_EPS {
        return false;
    }
    if k2 > 0.0 {
        let t_vertex = -3.0 * k1 / (10.0 * k2);
        if t_vertex > 0.0 && t_vertex < r_max_sq && deriv_at(t_vertex) <= DERIV_EPS {
            return false;
        }
    }
    true
}

/// Precomputed Brown-Conrady radial warp parameters for a given image size.
#[derive(Debug, Clone, Copy)]
struct RadialModel {
    cx: f64,
    cy: f64,
    norm_r: f64,
    inv_norm_r: f64,
    k1: f64,
    k2: f64,
}

impl RadialModel {
    fn new(w: u32, h: u32, cfg: &LensDistortConfig) -> Self {
        let max_x = f64::from(w - 1);
        let max_y = f64::from(h - 1);
        let norm_r = (0.5 * max_x.hypot(max_y)).max(1.0);
        Self {
            cx: cfg.cx * max_x,
            cy: cfg.cy * max_y,
            norm_r,
            inv_norm_r: 1.0 / norm_r,
            k1: cfg.k1,
            k2: cfg.k2,
        }
    }

    /// Evaluates the inverse Brown-Conrady radial warp mapping destination pixel `(x_d, y_d)`
    /// to source pixel `(x_s, y_s)`, returning `None` if past the radial foldover horizon.
    #[inline]
    fn map(&self, x_d: f64, y_d: f64, scale: f64) -> Option<(f64, f64)> {
        let u = (x_d - self.cx) * scale * self.inv_norm_r;
        let v = (y_d - self.cy) * scale * self.inv_norm_r;
        let r2 = u * u + v * v;
        if !is_radial_monotonic_up_to(self.k1, self.k2, r2) {
            return None;
        }
        let factor = 1.0 + self.k1 * r2 + self.k2 * r2 * r2;
        if factor <= 0.0 {
            return None;
        }
        Some((self.cx + u * factor * self.norm_r, self.cy + v * factor * self.norm_r))
    }

    /// Computes the largest scale factor `s in (0, 1]` about `(cx, cy)` such that the entire
    /// scaled rectangle `[0, w-1] x [0, h-1]` maps strictly within `[0, w-1] x [0, h-1]`
    /// without radial foldover.
    fn compute_auto_crop_scale(&self, w: u32, h: u32) -> f64 {
        const EDGE_SAMPLES: usize = 64;
        let max_x = f64::from(w - 1);
        let max_y = f64::from(h - 1);

        let boundary_valid = |s: f64| -> bool {
            let check_pt = |xd: f64, yd: f64| -> bool {
                let Some((xs, ys)) = self.map(xd, yd, s) else {
                    return false;
                };
                xs >= 0.0 && xs <= max_x && ys >= 0.0 && ys <= max_y
            };

            for i in 0..=EDGE_SAMPLES {
                let t = i as f64 / EDGE_SAMPLES as f64;
                let x = t * max_x;
                let y = t * max_y;
                if !check_pt(x, 0.0)
                    || !check_pt(x, max_y)
                    || !check_pt(0.0, y)
                    || !check_pt(max_x, y)
                {
                    return false;
                }
            }
            true
        };

        if boundary_valid(1.0) {
            return 1.0;
        }

        let mut lo = 0.0f64;
        let mut hi = 1.0f64;
        for _ in 0..36 {
            let mid = 0.5 * (lo + hi);
            if boundary_valid(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo.max(1e-4)
    }
}

/// Applies Brown-Conrady radial barrel/pincushion lens distortion (`-lens-distort`), preserving
/// native bit depth (8-bit, 16-bit, 32-bit float), grayscale formats, and alpha channels.
pub fn lens_distort(image: &mut Image, config: &LensDistortConfig) -> Result<(), MagickError> {
    let w = image.pixels.width();
    let h = image.pixels.height();
    if w < 2 || h < 2 {
        return Ok(());
    }
    if config.k1.abs() < 1e-9 && config.k2.abs() < 1e-9 && (config.scale - 1.0).abs() < 1e-9 {
        return Ok(());
    }

    let max_x = f64::from(w - 1);
    let max_y = f64::from(h - 1);
    let model = RadialModel::new(w, h, config);

    let warped = match config.crop {
        LensCropMode::None => {
            let scale = config.scale;
            warp_dynamic_image_with_map(
                &image.pixels,
                w,
                h,
                &|u, v| model.map(u, v, scale),
                config.interp,
                config.background,
            )
        }
        LensCropMode::Fill => {
            let scale = model.compute_auto_crop_scale(w, h);
            warp_dynamic_image_with_map(
                &image.pixels,
                w,
                h,
                &|u, v| model.map(u, v, scale),
                config.interp,
                config.background,
            )
        }
        LensCropMode::Trim => {
            let s = model.compute_auto_crop_scale(w, h);
            let x0 = (model.cx + s * (0.0 - model.cx)).ceil().clamp(0.0, max_x);
            let x1 = (model.cx + s * (max_x - model.cx)).floor().clamp(x0, max_x);
            let y0 = (model.cy + s * (0.0 - model.cy)).ceil().clamp(0.0, max_y);
            let y1 = (model.cy + s * (max_y - model.cy)).floor().clamp(y0, max_y);
            let dst_w = ((x1 - x0) as u32 + 1).max(1);
            let dst_h = ((y1 - y0) as u32 + 1).max(1);
            warp_dynamic_image_with_map(
                &image.pixels,
                dst_w,
                dst_h,
                &|u, v| model.map(u + x0, v + y0, 1.0),
                config.interp,
                config.background,
            )
        }
    };

    image.pixels = warped;
    image.set_color_type_from_pixels();
    Ok(())
}

// -----------------------------------------------------------------------------
// -vignette: Post-Crop Vignette with Highlight Priority
// -----------------------------------------------------------------------------

/// Shading style for post-crop vignetting (`-vignette`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VignetteStyle {
    /// Linear-light optical exposure falloff with highlight recovery protection so dark vignettes
    /// keep bright skies and highlights luminous instead of turning muddy gray.
    #[default]
    HighlightPriority,
    /// Perceptual Oklab-L luminance falloff with highlight protection to preserve chroma and hue.
    ColorPriority,
    /// Direct sRGB blend toward black (negative amount) or white (positive amount).
    PaintOverlay,
}

impl VignetteStyle {
    fn parse(val: &str) -> Result<Self, ArgParseErr> {
        let norm: String =
            val.trim().to_ascii_lowercase().chars().filter(|&c| c != '-' && c != '_').collect();
        match norm.as_str() {
            "highlight" | "highlights" | "highlightpriority" => Ok(Self::HighlightPriority),
            "color" | "colour" | "colorpriority" | "colourpriority" => Ok(Self::ColorPriority),
            "paint" | "overlay" | "paintoverlay" => Ok(Self::PaintOverlay),
            _ => Err(ArgParseErr::with_msg(format!(
                "invalid vignette style `{val}` (expected highlight, color, or paint)"
            ))),
        }
    }
}

/// Configuration for post-crop vignetting (`-vignette`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VignetteConfig {
    /// Vignette intensity in `[-100.0, 100.0]` (negative darkens corners, positive brightens;
    /// default `-25.0`).
    pub amount: f32,
    /// Radial onset in `[0.0, 100.0]` (`0` = tight toward center, `100` = corners only;
    /// default `50.0`).
    pub midpoint: f32,
    /// Contour shape in `[-100.0, 100.0]` (`-100` = frame-hugging rounded rectangle,
    /// `0` = frame-aspect ellipse, `+100` = true circle; default `0.0`).
    pub roundness: f32,
    /// Transition softness in `[0.0, 100.0]` (`0` = crisp edge, `100` = ultra-gradual fade;
    /// default `50.0`).
    pub feather: f32,
    /// Highlight preservation strength in `[0.0, 100.0]` for dark vignettes (`0` = uniform
    /// optical falloff, `100` = strong highlight protection; default `50.0`).
    pub highlights: f32,
    /// Shading model (`HighlightPriority`, `ColorPriority`, or `PaintOverlay`).
    pub style: VignetteStyle,
}

impl Default for VignetteConfig {
    fn default() -> Self {
        Self {
            amount: -25.0,
            midpoint: 50.0,
            roundness: 0.0,
            feather: 50.0,
            highlights: 50.0,
            style: VignetteStyle::HighlightPriority,
        }
    }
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

impl VignetteConfig {
    /// Parses `'default'`, a positional amount (`-40`), or comma-separated options:
    /// `[amount=-100..100][,midpoint=0..100][,roundness=-100..100][,feather=0..100][,highlights=0..100][,style=highlight|color|paint]`.
    ///
    /// # Errors
    /// Returns [`ArgParseErr`] if any parameter is malformed or out of range.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "vignette requires a value (e.g. `default`, `-35`, or `amount=-40,midpoint=50,roundness=0,feather=60,highlights=75`)",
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
                    "amount" | "strength" => {
                        cfg.amount = parse_range_f32(val, -100.0, 100.0, "vignette amount")?;
                        amount_set = true;
                    }
                    "midpoint" | "mid" => {
                        cfg.midpoint = parse_range_f32(val, 0.0, 100.0, "vignette midpoint")?;
                    }
                    "roundness" | "round" => {
                        cfg.roundness = parse_range_f32(val, -100.0, 100.0, "vignette roundness")?;
                    }
                    "feather" | "softness" => {
                        cfg.feather = parse_range_f32(val, 0.0, 100.0, "vignette feather")?;
                    }
                    "highlights" | "highlight" | "highlight_priority" | "hl" => {
                        cfg.highlights = parse_range_f32(val, 0.0, 100.0, "vignette highlights")?;
                    }
                    "style" | "mode" | "priority" => {
                        cfg.style = VignetteStyle::parse(val)?;
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown vignette option `{raw_key}` (expected amount, midpoint, roundness, feather, highlights, style)"
                        )));
                    }
                }
            } else if !amount_set {
                cfg.amount = parse_range_f32(tok, -100.0, 100.0, "vignette amount")?;
                amount_set = true;
            } else {
                return Err(ArgParseErr::with_msg(format!(
                    "unexpected vignette token `{tok}` (use key=value such as midpoint=50,feather=60,highlights=75)"
                )));
            }
        }

        Ok(cfg)
    }
}

/// C2-continuous quintic Hermite step (`6t^5 - 15t^4 + 10t^3`) to avoid Mach bands in smooth skies.
#[inline]
fn smootherstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom <= 1e-7 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * t * (t * (6.0 * t - 15.0) + 10.0)
}

/// Applies a post-crop vignette (`-vignette`) with midpoint, roundness, feather, and highlight
/// priority, preserving native bit depth (8-bit, 16-bit, 32-bit float), grayscale, and alpha.
pub fn vignette(image: &mut Image, config: &VignetteConfig) -> Result<(), MagickError> {
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 || config.amount.abs() <= 1e-6 {
        return Ok(());
    }

    let mut rgb = extract_rgb_f32(&image.pixels);

    let cx = 0.5 * (width as f32 - 1.0);
    let cy = 0.5 * (height as f32 - 1.0);
    let half_w = (0.5 * width as f32).max(1.0);
    let half_h = (0.5 * height as f32).max(1.0);

    // Shape geometry from roundness in [-100, 100]:
    //   roundness < 0: superellipse p in (2, 10] hugging frame corners
    //   roundness = 0: frame-aspect ellipse (p = 2)
    //   roundness > 0: blends ellipse axes toward a 1:1 inscribed circle
    let r_norm = (config.roundness / 100.0).clamp(-1.0, 1.0);
    let (inv_ax, inv_ay, super_p) = if r_norm < 0.0 {
        let t = -r_norm;
        let p = 2.0 + 8.0 * t * t;
        (1.0 / half_w, 1.0 / half_h, p)
    } else {
        let r_circ = half_w.min(half_h);
        let ax = half_w + (r_circ - half_w) * r_norm;
        let ay = half_h + (r_circ - half_h) * r_norm;
        (1.0 / ax, 1.0 / ay, 2.0f32)
    };
    let use_superellipse = super_p > 2.001;
    let inv_super_p = 1.0 / super_p;

    let mid_norm = (config.midpoint / 100.0).clamp(0.0, 1.0);
    let feather_norm = (config.feather / 100.0).clamp(0.0, 1.0);
    let r_mid = 0.25 + 1.10 * mid_norm;
    let half_span = 0.015 + 0.85 * feather_norm;
    let inner = (r_mid - half_span).max(0.0);
    let outer = r_mid + half_span;

    let strength = (config.amount.abs() / 100.0).clamp(0.0, 1.0);
    let darken = config.amount < 0.0;
    let h_prot = (config.highlights / 100.0).clamp(0.0, 1.0);
    let style = config.style;
    const MAX_EV_DROP: f32 = 3.5;

    rgb.par_chunks_exact_mut(width).enumerate().for_each(|(y, row)| {
        let ny = (y as f32 - cy) * inv_ay;
        let abs_ny = ny.abs();
        let ny_p = if use_superellipse { abs_ny.powf(super_p) } else { ny * ny };

        for (x, px) in row.iter_mut().enumerate() {
            let nx = (x as f32 - cx) * inv_ax;
            let dist = if use_superellipse {
                (nx.abs().powf(super_p) + ny_p).powf(inv_super_p)
            } else {
                (nx * nx + ny_p).sqrt()
            };

            let mask = smootherstep(inner, outer, dist);
            if mask <= 1e-6 {
                continue;
            }

            let eff = strength * mask;
            let c = *px;

            *px = if !darken {
                // Brightening vignette lifts smoothly toward white.
                match style {
                    VignetteStyle::HighlightPriority => {
                        let lr = srgb_to_linear(c[0]);
                        let lg = srgb_to_linear(c[1]);
                        let lb = srgb_to_linear(c[2]);
                        let lift = eff * eff * 0.5 + eff * 0.5;
                        [
                            linear_to_srgb(lr + (1.0 - lr) * lift),
                            linear_to_srgb(lg + (1.0 - lg) * lift),
                            linear_to_srgb(lb + (1.0 - lb) * lift),
                        ]
                    }
                    VignetteStyle::ColorPriority => {
                        let lab = srgb_to_oklab_f32(c);
                        let l_new = (lab.l + (1.0 - lab.l) * eff).clamp(0.0, 1.0);
                        oklab_to_srgb_gamut_mapped(Oklab { l: l_new, a: lab.a, b: lab.b })
                    }
                    VignetteStyle::PaintOverlay => [
                        (c[0] + (1.0 - c[0]) * eff).clamp(0.0, 1.0),
                        (c[1] + (1.0 - c[1]) * eff).clamp(0.0, 1.0),
                        (c[2] + (1.0 - c[2]) * eff).clamp(0.0, 1.0),
                    ],
                }
            } else {
                // Darkening vignette.
                match style {
                    VignetteStyle::HighlightPriority => {
                        let lr = srgb_to_linear(c[0]);
                        let lg = srgb_to_linear(c[1]);
                        let lb = srgb_to_linear(c[2]);
                        let luma = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
                        let peak = lr.max(lg).max(lb);
                        let hi_ref = 0.5 * luma + 0.5 * peak;
                        let hi_w = smootherstep(0.25, 0.98, hi_ref);
                        let ev_drop = eff * MAX_EV_DROP * (1.0 - 0.85 * h_prot * hi_w * hi_w);
                        let gain = (-ev_drop).exp2();
                        [
                            linear_to_srgb(lr * gain),
                            linear_to_srgb(lg * gain),
                            linear_to_srgb(lb * gain),
                        ]
                    }
                    VignetteStyle::ColorPriority => {
                        let lab = srgb_to_oklab_f32(c);
                        let hi_w = smootherstep(0.55, 0.98, lab.l);
                        let drop_scale = 1.0 - 0.75 * h_prot * hi_w * hi_w;
                        let l_new = (lab.l * (1.0 - eff * 0.85 * drop_scale)).clamp(0.0, 1.0);
                        oklab_to_srgb_gamut_mapped(Oklab { l: l_new, a: lab.a, b: lab.b })
                    }
                    VignetteStyle::PaintOverlay => {
                        let gain = 1.0 - eff;
                        [
                            (c[0] * gain).clamp(0.0, 1.0),
                            (c[1] * gain).clamp(0.0, 1.0),
                            (c[2] * gain).clamp(0.0, 1.0),
                        ]
                    }
                }
            };
        }
    });

    write_rgb_f32(image, &rgb);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::InputProperties;
    use image::{DynamicImage, ExtendedColorType, ImageBuffer, Rgb, RgbImage, Rgba};

    fn make_rgb8(buf: RgbImage) -> Image {
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgb8(buf),
            properties: InputProperties {
                filename: "lens.png".into(),
                color_type: ExtendedColorType::Rgb8,
            },
            animation: Default::default(),
        }
    }

    #[test]
    fn parse_lens_distort_positional_and_key_value_options() {
        let pos = LensDistortConfig::parse_arg("-0.18,0.05,auto-crop", Color::BLACK).unwrap();
        assert!((pos.k1 - (-0.18)).abs() < 1e-9);
        assert!((pos.k2 - 0.05).abs() < 1e-9);
        assert_eq!(pos.crop, LensCropMode::Fill);

        let kv = LensDistortConfig::parse_arg(
            "k1=0.22,k2=-0.04,cx=48%,cy=0.52,scale=1.1,crop=trim,interp=bilinear",
            Color::WHITE,
        )
        .unwrap();
        assert!((kv.k1 - 0.22).abs() < 1e-9);
        assert!((kv.k2 - (-0.04)).abs() < 1e-9);
        assert!((kv.cx - 0.48).abs() < 1e-9);
        assert!((kv.cy - 0.52).abs() < 1e-9);
        assert!((kv.scale - 1.1).abs() < 1e-9);
        assert_eq!(kv.crop, LensCropMode::Trim);
        assert_eq!(kv.interp, PerspectiveInterp::Bilinear);
        assert_eq!(kv.background, Color::WHITE);

        assert!(LensDistortConfig::parse_arg("", Color::BLACK).is_err());
        assert!(LensDistortConfig::parse_arg("k1=2.5", Color::BLACK).is_err());
        assert!(LensDistortConfig::parse_arg("k2=-1.5", Color::BLACK).is_err());
        assert!(LensDistortConfig::parse_arg("scale=0.1", Color::BLACK).is_err());
        assert!(LensDistortConfig::parse_arg("crop=invalid", Color::BLACK).is_err());
    }

    #[test]
    fn identity_preserves_image_exactly() {
        let buf = RgbImage::from_fn(24, 16, |x, y| Rgb([(x * 10) as u8, (y * 15) as u8, 120]));
        let expected = buf.clone();
        let mut img = make_rgb8(buf);
        lens_distort(&mut img, &LensDistortConfig::default()).unwrap();
        assert_eq!(img.pixels.as_rgb8().unwrap().as_raw(), expected.as_raw());
    }

    #[test]
    fn positive_k1_barrel_warps_corners_out_of_bounds_and_auto_crop_removes_them() {
        // Solid bright green image on magenta background so any out-of-bounds corner is obvious.
        let buf = RgbImage::from_pixel(64, 48, Rgb([40, 220, 60]));
        let bg = Color { r: 255, g: 0, b: 255, a: 255 };

        // 1. Without auto-crop, positive k1 pulls corners inward leaving magenta background corners.
        let mut no_crop = make_rgb8(buf.clone());
        let cfg_raw = LensDistortConfig { k1: 0.35, background: bg, ..Default::default() };
        lens_distort(&mut no_crop, &cfg_raw).unwrap();
        let raw_out = no_crop.pixels.as_rgb8().unwrap();
        assert_eq!(raw_out.dimensions(), (64, 48));
        assert_eq!(raw_out.get_pixel(0, 0).0, [255, 0, 255], "corner should show background fill");
        assert_eq!(raw_out.get_pixel(32, 24).0, [40, 220, 60], "center must remain intact");

        // 2. With crop=Fill, output stays 64x48 and zero magenta background pixels appear anywhere.
        let mut filled = make_rgb8(buf.clone());
        let cfg_fill = LensDistortConfig {
            k1: 0.35,
            crop: LensCropMode::Fill,
            background: bg,
            ..Default::default()
        };
        lens_distort(&mut filled, &cfg_fill).unwrap();
        let fill_out = filled.pixels.as_rgb8().unwrap();
        assert_eq!(fill_out.dimensions(), (64, 48));
        for px in fill_out.pixels() {
            assert_eq!(px.0, [40, 220, 60], "auto-crop fill must leave zero background pixels");
        }

        // 3. With crop=Trim, output shrinks to valid inscribed rectangle with zero background pixels.
        let mut trimmed = make_rgb8(buf);
        let cfg_trim = LensDistortConfig {
            k1: 0.35,
            crop: LensCropMode::Trim,
            background: bg,
            ..Default::default()
        };
        lens_distort(&mut trimmed, &cfg_trim).unwrap();
        let trim_out = trimmed.pixels.as_rgb8().unwrap();
        assert!(trim_out.width() < 64 && trim_out.height() < 48);
        assert!(trim_out.width() >= 40 && trim_out.height() >= 30);
        for px in trim_out.pixels() {
            assert_eq!(px.0, [40, 220, 60], "auto-crop trim must leave zero background pixels");
        }
    }

    #[test]
    fn negative_k1_corrects_barrel_distorted_horizontal_line() {
        // Synthesize a barrel-distorted photo of a horizontal white line at y_true = 16 (out of 64),
        // i.e., a pixel (x, y) in the captured photo was imaged from true coordinate (x_u, y_u) where
        // r_src = r_u * (1 + k1 * r_u^2) with k1 = -0.25.
        let (w, h) = (80u32, 64u32);
        let cfg = LensDistortConfig { k1: -0.25, ..Default::default() };
        let model = RadialModel::new(w, h, &cfg);

        // Paint the exact curved line that undistorts to y_dst = 16.0 under k1 = -0.25.
        let mut buf = RgbImage::from_pixel(w, h, Rgb([0, 0, 0]));
        for x in 0..w {
            let (xs, ys) = model.map(f64::from(x), 16.0, 1.0).unwrap();
            let xi = xs.round() as i32;
            let yi = ys.round() as i32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let px = xi + dx;
                    let py = yi + dy;
                    if px >= 0 && px < w as i32 && py >= 0 && py < h as i32 {
                        buf.put_pixel(px as u32, py as u32, Rgb([255, 255, 255]));
                    }
                }
            }
        }

        let mut img = make_rgb8(buf);
        lens_distort(&mut img, &cfg).unwrap();
        let out = img.pixels.as_rgb8().unwrap();

        // After correction, the white line should be straight at y = 16 across x = 10..70.
        for x in (10..70).step_by(6) {
            let best_y = (0..h).max_by_key(|&y| out.get_pixel(x, y).0[0]).unwrap();
            assert!(
                best_y.abs_diff(16) <= 1,
                "expected straightened line near y=16 at x={x}, found y={best_y}"
            );
        }
    }

    #[test]
    fn extreme_negative_k1_guards_against_radial_foldover_and_preserves_16bit() {
        let buf = ImageBuffer::from_fn(40, 40, |x, y| {
            let v = ((x + y) * 700).min(65535) as u16;
            Rgba([v, 30000u16, 45000u16, 55000u16])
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
        let cfg =
            LensDistortConfig { k1: -0.9, k2: 0.0, crop: LensCropMode::Fill, ..Default::default() };
        lens_distort(&mut img, &cfg).unwrap();
        let out = img.pixels.as_rgba16().expect("16-bit RGBA preserved");
        assert_eq!(out.dimensions(), (40, 40));
        // Alpha must be preserved inside the valid monotonic auto-cropped frame.
        assert_eq!(out.get_pixel(20, 20).0[3], 55000);
        assert_eq!(out.get_pixel(0, 0).0[3], 55000);
    }

    #[test]
    fn parse_vignette_config_options_and_errors() {
        let def = VignetteConfig::parse_arg("default").unwrap();
        assert_eq!(def, VignetteConfig::default());

        let pos = VignetteConfig::parse_arg("-45,midpoint=35,feather=80").unwrap();
        assert!((pos.amount - (-45.0)).abs() < 1e-6);
        assert!((pos.midpoint - 35.0).abs() < 1e-6);
        assert!((pos.feather - 80.0).abs() < 1e-6);

        let kv = VignetteConfig::parse_arg(
            "amount=-60,midpoint=40,roundness=-75,feather=20,highlights=90,style=color-priority",
        )
        .unwrap();
        assert!((kv.amount - (-60.0)).abs() < 1e-6);
        assert!((kv.midpoint - 40.0).abs() < 1e-6);
        assert!((kv.roundness - (-75.0)).abs() < 1e-6);
        assert!((kv.feather - 20.0).abs() < 1e-6);
        assert!((kv.highlights - 90.0).abs() < 1e-6);
        assert_eq!(kv.style, VignetteStyle::ColorPriority);

        assert!(VignetteConfig::parse_arg("").is_err());
        assert!(VignetteConfig::parse_arg("amount=-150").is_err());
        assert!(VignetteConfig::parse_arg("midpoint=120").is_err());
        assert!(VignetteConfig::parse_arg("roundness=200").is_err());
        assert!(VignetteConfig::parse_arg("style=unknown").is_err());
    }

    #[test]
    fn vignette_darkens_or_brightens_corners_while_leaving_center_untouched() {
        let base = RgbImage::from_pixel(64, 48, Rgb([140, 140, 140]));

        // Dark vignette
        let mut dark = make_rgb8(base.clone());
        let cfg_dark = VignetteConfig {
            amount: -60.0,
            midpoint: 50.0,
            roundness: 0.0,
            feather: 50.0,
            highlights: 50.0,
            style: VignetteStyle::HighlightPriority,
        };
        vignette(&mut dark, &cfg_dark).unwrap();
        let d_out = dark.pixels.as_rgb8().unwrap();
        assert_eq!(d_out.get_pixel(32, 24).0, [140, 140, 140], "center must remain untouched");
        assert!(d_out.get_pixel(0, 0).0[0] < 90, "corners should darken substantially");

        // Bright vignette
        let mut bright = make_rgb8(base);
        let cfg_bright = VignetteConfig { amount: 60.0, ..cfg_dark };
        vignette(&mut bright, &cfg_bright).unwrap();
        let b_out = bright.pixels.as_rgb8().unwrap();
        assert_eq!(b_out.get_pixel(32, 24).0, [140, 140, 140], "center must remain untouched");
        assert!(b_out.get_pixel(0, 0).0[0] > 200, "positive amount should brighten corners");
    }

    #[test]
    fn vignette_highlight_priority_protects_bright_sky_from_muddy_gray() {
        // Top half: bright sky [238, 244, 252]; bottom half: midtone ground [110, 110, 110].
        let mut buf = RgbImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                let px = if y < 32 { [238, 244, 252] } else { [110, 110, 110] };
                buf.put_pixel(x, y, Rgb(px));
            }
        }

        let mut hi_prot = make_rgb8(buf.clone());
        vignette(
            &mut hi_prot,
            &VignetteConfig {
                amount: -75.0,
                midpoint: 45.0,
                feather: 50.0,
                highlights: 100.0,
                style: VignetteStyle::HighlightPriority,
                ..Default::default()
            },
        )
        .unwrap();

        let mut paint = make_rgb8(buf);
        vignette(
            &mut paint,
            &VignetteConfig {
                amount: -75.0,
                midpoint: 45.0,
                feather: 50.0,
                highlights: 0.0,
                style: VignetteStyle::PaintOverlay,
                ..Default::default()
            },
        )
        .unwrap();

        let hp_out = hi_prot.pixels.as_rgb8().unwrap();
        let pt_out = paint.pixels.as_rgb8().unwrap();

        // Top-left bright sky corner stays luminous with highlight priority vs muddy gray in paint overlay.
        let sky_hp = hp_out.get_pixel(0, 0).0[2];
        let sky_pt = pt_out.get_pixel(0, 0).0[2];
        assert!(
            sky_hp > 200 && sky_pt < 90,
            "highlight priority should keep bright sky luminous ({sky_hp}) vs muddy paint overlay ({sky_pt})"
        );

        // Bottom-left midtone ground corner still darkens strongly under highlight priority.
        let ground_hp = hp_out.get_pixel(0, 63).0[0];
        assert!(
            ground_hp < 55,
            "midtone ground corner should still darken strongly, got {ground_hp}"
        );
    }

    #[test]
    fn vignette_roundness_and_16bit_alpha_behave_as_expected() {
        // Wide 2:1 frame: roundness=+100 (circular) darkens left/right mid-edges much more than top/bottom.
        let base = RgbImage::from_pixel(80, 40, Rgb([150, 150, 150]));
        let mut circular = make_rgb8(base);
        vignette(
            &mut circular,
            &VignetteConfig {
                amount: -70.0,
                midpoint: 50.0,
                roundness: 100.0,
                feather: 40.0,
                highlights: 0.0,
                style: VignetteStyle::HighlightPriority,
            },
        )
        .unwrap();
        let c_out = circular.pixels.as_rgb8().unwrap();
        let left_mid = c_out.get_pixel(0, 20).0[0];
        let top_mid = c_out.get_pixel(40, 0).0[0];
        assert!(
            left_mid < top_mid,
            "circular vignette on 2:1 frame should darken left edge ({left_mid}) more than top edge ({top_mid})"
        );

        // 16-bit RGBA with ColorPriority preserves bit depth and alpha.
        let buf16 = ImageBuffer::from_pixel(32, 32, Rgba([40000u16, 20000, 10000, 50000]));
        let mut img16 = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgba16(buf16),
            properties: InputProperties {
                filename: "vig16.png".into(),
                color_type: ExtendedColorType::Rgba16,
            },
            animation: Default::default(),
        };
        vignette(
            &mut img16,
            &VignetteConfig {
                amount: -50.0,
                style: VignetteStyle::ColorPriority,
                ..Default::default()
            },
        )
        .unwrap();
        let out16 = img16.pixels.as_rgba16().expect("16-bit RGBA preserved");
        assert_eq!(out16.get_pixel(0, 0).0[3], 50000);
        assert!(out16.get_pixel(0, 0).0[0] < 40000);
        assert_eq!(out16.get_pixel(16, 16).0[0], 40000);
    }
}
