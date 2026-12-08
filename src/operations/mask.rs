//! Anti-aliased rounded corners (`-round-corners`) and vector shape masks (`-mask-shape`),
//! rendered with `tiny-skia` and applied across all 8-bit, 16-bit, and 32-bit float image types.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use image::{DynamicImage, GrayImage};
use rayon::prelude::*;
use tiny_skia::{FillRule, Mask, Path, PathBuilder, Transform};

use crate::{arg_parse_err::ArgParseErr, error::MagickError, image::Image, wm_err};

/// A length specified either in pixels or as a percentage of `min(width, height)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MaskLength {
    Pixels(f32),
    Percent(f32),
}

impl MaskLength {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        let s = s.trim();
        if let Some(pct) = s.strip_suffix('%') {
            let v = pct
                .trim()
                .parse::<f32>()
                .map_err(|_| ArgParseErr::with_msg(format!("invalid percentage length `{s}`")))?;
            if !v.is_finite() || v < 0.0 {
                return Err(ArgParseErr::with_msg("mask length must be non-negative"));
            }
            Ok(Self::Percent(v))
        } else {
            let v = s
                .trim_end_matches("px")
                .trim()
                .parse::<f32>()
                .map_err(|_| ArgParseErr::with_msg(format!("invalid pixel length `{s}`")))?;
            if !v.is_finite() || v < 0.0 {
                return Err(ArgParseErr::with_msg("mask length must be non-negative"));
            }
            Ok(Self::Pixels(v))
        }
    }

    pub fn resolve(self, min_dim: f32) -> f32 {
        match self {
            Self::Pixels(px) => px,
            Self::Percent(pct) => min_dim * (pct / 100.0),
        }
    }
}

/// Configuration for `-round-corners`.
#[derive(Debug, Clone, PartialEq)]
pub struct RoundCornersConfig {
    /// Per-corner radii in CSS order: `[top_left, top_right, bottom_right, bottom_left]`.
    pub radii: [MaskLength; 4],
    /// Corner continuity smoothing in `[0.0, 1.0]` (0.0 = circular arc, >0 = squircle-like).
    pub smoothing: f32,
    /// Optional inset from the canvas edges.
    pub inset: MaskLength,
    /// Optional Gaussian feather sigma (pixels) applied to the mask alpha.
    pub feather: f32,
    /// Invert mask (punch out rounded rectangle as transparent hole).
    pub invert: bool,
}

impl RoundCornersConfig {
    /// Parses `-round-corners <r|tl,tr,br,bl>[,smooth=0..1|squircle][,inset=px|%][,feather=sigma][,invert]`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "round-corners requires a radius (e.g. `24`, `15%`, `24,24,0,0`, `20,squircle`)",
            ));
        }

        let mut raw_radii = Vec::new();
        let mut smoothing = 0.0f32;
        let mut inset = MaskLength::Pixels(0.0);
        let mut feather = 0.0f32;
        let mut invert = false;

        for token in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            if let Some((key, val)) = token.split_once('=') {
                let key = key.trim().to_ascii_lowercase();
                let val = val.trim();
                match key.as_str() {
                    "smooth" | "smoothing" => {
                        let v = val.parse::<f32>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid round-corners smooth `{val}`"))
                        })?;
                        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                            return Err(ArgParseErr::with_msg(
                                "round-corners smooth must be between 0.0 and 1.0",
                            ));
                        }
                        smoothing = v;
                    }
                    "inset" | "margin" => {
                        inset = MaskLength::parse(val)?;
                    }
                    "feather" | "blur" => {
                        feather = parse_non_negative_f32(val, "feather")?;
                    }
                    "invert" => {
                        invert = parse_bool(val, "invert")?;
                    }
                    other => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown round-corners option `{other}` (expected: smooth, inset, feather, invert)"
                        )));
                    }
                }
            } else if token.eq_ignore_ascii_case("squircle") {
                smoothing = 0.6;
            } else if token.eq_ignore_ascii_case("invert") {
                invert = true;
            } else {
                raw_radii.push(MaskLength::parse(token)?);
            }
        }

        let radii = match raw_radii.as_slice() {
            [r] => [*r, *r, *r, *r],
            [tl_br, tr_bl] => [*tl_br, *tr_bl, *tl_br, *tr_bl],
            [tl, tr_bl, br] => [*tl, *tr_bl, *br, *tr_bl],
            [tl, tr, br, bl] => [*tl, *tr, *br, *bl],
            [] => {
                return Err(ArgParseErr::with_msg(
                    "round-corners requires at least one radius value",
                ));
            }
            _ => {
                return Err(ArgParseErr::with_msg(
                    "round-corners accepts 1 to 4 radius values (tl,tr,br,bl)",
                ));
            }
        };

        Ok(Self { radii, smoothing, inset, feather, invert })
    }
}

/// Vector shape kind for `-mask-shape`.
#[derive(Debug, Clone, PartialEq)]
pub enum MaskShapeKind {
    Circle,
    Ellipse,
    Squircle { power: f32 },
    Rounded { radius: MaskLength },
    Diamond,
    Polygon { sides: u32 },
    Star { points: u32, inner_ratio: f32 },
    Heart,
}

/// Configuration for `-mask-shape`.
#[derive(Debug, Clone, PartialEq)]
pub struct MaskShapeConfig {
    pub shape: MaskShapeKind,
    /// Clockwise rotation in degrees around the image center.
    pub rotate_deg: f32,
    /// Optional inset from canvas edges.
    pub inset: MaskLength,
    /// Optional Gaussian feathering sigma in pixels.
    pub feather: f32,
    /// Invert mask (punch out shape as transparent hole).
    pub invert: bool,
}

impl MaskShapeConfig {
    /// Parses `-mask-shape <shape[:param]>[,rotate=deg][,inset=px|%][,feather=sigma][,inner=ratio][,invert]`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "mask-shape requires a shape name (circle, ellipse, squircle, rounded:<r>, diamond, triangle, hexagon, octagon, polygon:<n>, star[:<n>], heart)",
            ));
        }

        let mut parts = trimmed.split(',').map(str::trim).filter(|t| !t.is_empty());
        let first = parts
            .next()
            .ok_or_else(|| ArgParseErr::with_msg("mask-shape requires a shape name"))?;

        let mut shape = parse_shape_token(first)?;
        let mut rotate_deg = 0.0f32;
        let mut inset = MaskLength::Pixels(0.0);
        let mut feather = 0.0f32;
        let mut invert = false;

        for token in parts {
            if let Some((key, val)) = token.split_once('=') {
                let key = key.trim().to_ascii_lowercase();
                let val = val.trim();
                match key.as_str() {
                    "rotate" | "angle" => {
                        let deg = val.parse::<f32>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid mask-shape rotate `{val}`"))
                        })?;
                        if !deg.is_finite() {
                            return Err(ArgParseErr::with_msg("mask-shape rotate must be finite"));
                        }
                        rotate_deg = deg;
                    }
                    "inset" | "margin" => {
                        inset = MaskLength::parse(val)?;
                    }
                    "feather" | "blur" => {
                        feather = parse_non_negative_f32(val, "feather")?;
                    }
                    "inner" | "inner_ratio" => {
                        let r = val.parse::<f32>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid star inner ratio `{val}`"))
                        })?;
                        if !r.is_finite() || r <= 0.05 || r >= 0.98 {
                            return Err(ArgParseErr::with_msg(
                                "star inner ratio must be between 0.05 and 0.98",
                            ));
                        }
                        if let MaskShapeKind::Star { inner_ratio, .. } = &mut shape {
                            *inner_ratio = r;
                        } else {
                            return Err(ArgParseErr::with_msg(
                                "`inner` option is only valid for `star` mask shapes",
                            ));
                        }
                    }
                    "power" | "n" => {
                        let p = val.parse::<f32>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid squircle power `{val}`"))
                        })?;
                        if !p.is_finite() || p < 0.5 || p > 20.0 {
                            return Err(ArgParseErr::with_msg(
                                "squircle power must be between 0.5 and 20.0",
                            ));
                        }
                        if let MaskShapeKind::Squircle { power } = &mut shape {
                            *power = p;
                        } else {
                            return Err(ArgParseErr::with_msg(
                                "`power` option is only valid for `squircle` mask shapes",
                            ));
                        }
                    }
                    "invert" => {
                        invert = parse_bool(val, "invert")?;
                    }
                    other => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown mask-shape option `{other}` (expected: rotate, inset, feather, inner, power, invert)"
                        )));
                    }
                }
            } else if token.eq_ignore_ascii_case("invert") {
                invert = true;
            } else {
                return Err(ArgParseErr::with_msg(format!(
                    "unrecognized mask-shape option `{token}`"
                )));
            }
        }

        Ok(Self { shape, rotate_deg, inset, feather, invert })
    }
}

fn parse_shape_token(token: &str) -> Result<MaskShapeKind, ArgParseErr> {
    let (name, param) = match token.split_once(':') {
        Some((n, p)) => (n.trim().to_ascii_lowercase(), Some(p.trim())),
        None => (token.trim().to_ascii_lowercase(), None),
    };

    match name.as_str() {
        "circle" => Ok(MaskShapeKind::Circle),
        "ellipse" | "oval" => Ok(MaskShapeKind::Ellipse),
        "squircle" | "superellipse" => {
            let power = match param {
                Some(p) => {
                    let v = p.parse::<f32>().map_err(|_| {
                        ArgParseErr::with_msg(format!("invalid squircle power `{p}`"))
                    })?;
                    if !v.is_finite() || !(0.5..=20.0).contains(&v) {
                        return Err(ArgParseErr::with_msg(
                            "squircle power must be between 0.5 and 20.0",
                        ));
                    }
                    v
                }
                None => 4.0,
            };
            Ok(MaskShapeKind::Squircle { power })
        }
        "rounded" | "round" | "roundrect" => {
            let radius = match param {
                Some(r) => MaskLength::parse(r)?,
                None => MaskLength::Percent(15.0),
            };
            Ok(MaskShapeKind::Rounded { radius })
        }
        "diamond" | "rhombus" => Ok(MaskShapeKind::Diamond),
        "triangle" => Ok(MaskShapeKind::Polygon { sides: 3 }),
        "pentagon" => Ok(MaskShapeKind::Polygon { sides: 5 }),
        "hexagon" => Ok(MaskShapeKind::Polygon { sides: 6 }),
        "octagon" => Ok(MaskShapeKind::Polygon { sides: 8 }),
        "polygon" | "ngon" => {
            let sides = match param {
                Some(p) => p
                    .parse::<u32>()
                    .map_err(|_| ArgParseErr::with_msg(format!("invalid polygon sides `{p}`")))?,
                None => 6,
            };
            if !(3..=64).contains(&sides) {
                return Err(ArgParseErr::with_msg("polygon sides must be between 3 and 64"));
            }
            Ok(MaskShapeKind::Polygon { sides })
        }
        "star" => {
            let points = match param {
                Some(p) => p.parse::<u32>().map_err(|_| {
                    ArgParseErr::with_msg(format!("invalid star point count `{p}`"))
                })?,
                None => 5,
            };
            if !(3..=32).contains(&points) {
                return Err(ArgParseErr::with_msg("star points must be between 3 and 32"));
            }
            Ok(MaskShapeKind::Star { points, inner_ratio: 0.42 })
        }
        "heart" => Ok(MaskShapeKind::Heart),
        other => Err(ArgParseErr::with_msg(format!(
            "unsupported mask shape `{other}` (expected: circle, ellipse, squircle, rounded, diamond, triangle, pentagon, hexagon, octagon, polygon:<n>, star[:<n>], heart)"
        ))),
    }
}

fn parse_non_negative_f32(val: &str, name: &str) -> Result<f32, ArgParseErr> {
    let v =
        val.parse::<f32>().map_err(|_| ArgParseErr::with_msg(format!("invalid {name} `{val}`")))?;
    if !v.is_finite() || v < 0.0 {
        return Err(ArgParseErr::with_msg(format!("{name} must be non-negative")));
    }
    Ok(v)
}

fn parse_bool(val: &str, name: &str) -> Result<bool, ArgParseErr> {
    match val.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(ArgParseErr::with_msg(format!("invalid boolean `{other}` for `{name}`"))),
    }
}

/// Applies `-round-corners` to `image`, promoting to an alpha-capable format while preserving bit depth.
pub fn round_corners(image: &mut Image, config: &RoundCornersConfig) -> Result<(), MagickError> {
    let w = image.pixels.width();
    let h = image.pixels.height();
    if w == 0 || h == 0 {
        return Ok(());
    }

    let min_dim = (w.min(h)) as f32;
    let inset = config.inset.resolve(min_dim).min(min_dim * 0.49);
    let x0 = inset;
    let y0 = inset;
    let rw = (w as f32 - 2.0 * inset).max(0.0);
    let rh = (h as f32 - 2.0 * inset).max(0.0);

    let r_raw = [
        config.radii[0].resolve(min_dim),
        config.radii[1].resolve(min_dim),
        config.radii[2].resolve(min_dim),
        config.radii[3].resolve(min_dim),
    ];

    let path = build_rounded_rect_path(x0, y0, rw, rh, r_raw, config.smoothing);
    let alpha_mask = rasterize_mask(w, h, path.as_ref(), config.feather, config.invert)?;
    apply_alpha_mask(image, &alpha_mask);
    Ok(())
}

/// Applies `-mask-shape` to `image`, promoting to an alpha-capable format while preserving bit depth.
pub fn mask_shape(image: &mut Image, config: &MaskShapeConfig) -> Result<(), MagickError> {
    let w = image.pixels.width();
    let h = image.pixels.height();
    if w == 0 || h == 0 {
        return Ok(());
    }

    let wf = w as f32;
    let hf = h as f32;
    let min_dim = wf.min(hf);
    let inset = config.inset.resolve(min_dim).min(min_dim * 0.49);
    let cx = wf * 0.5;
    let cy = hf * 0.5;
    let rx = (wf * 0.5 - inset).max(0.0);
    let ry = (hf * 0.5 - inset).max(0.0);
    let r_min = rx.min(ry);

    let raw_path = match config.shape {
        MaskShapeKind::Circle => build_ellipse_path(cx, cy, r_min, r_min),
        MaskShapeKind::Ellipse => build_ellipse_path(cx, cy, rx, ry),
        MaskShapeKind::Squircle { power } => build_superellipse_path(cx, cy, rx, ry, power),
        MaskShapeKind::Rounded { radius } => {
            let r = radius.resolve(min_dim);
            build_rounded_rect_path(
                inset,
                inset,
                (wf - 2.0 * inset).max(0.0),
                (hf - 2.0 * inset).max(0.0),
                [r; 4],
                0.0,
            )
        }
        MaskShapeKind::Diamond => build_diamond_path(cx, cy, rx, ry),
        MaskShapeKind::Polygon { sides } => build_regular_polygon_path(cx, cy, r_min, sides),
        MaskShapeKind::Star { points, inner_ratio } => {
            build_star_path(cx, cy, r_min, r_min * inner_ratio, points)
        }
        MaskShapeKind::Heart => build_heart_path(cx, cy, rx, ry),
    };

    let transformed = if config.rotate_deg.abs() > 1e-4 {
        let tf = Transform::from_rotate_at(config.rotate_deg, cx, cy);
        raw_path.and_then(|p| p.transform(tf))
    } else {
        raw_path
    };

    let alpha_mask = rasterize_mask(w, h, transformed.as_ref(), config.feather, config.invert)?;
    apply_alpha_mask(image, &alpha_mask);
    Ok(())
}

/// Builds a CSS-compliant rounded rectangle path with optional cubic corner smoothing.
fn build_rounded_rect_path(
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radii: [f32; 4],
    smoothing: f32,
) -> Option<Path> {
    if w <= 0.0 || h <= 0.0 {
        return None;
    }

    // CSS border-radius clamping so adjacent corners never overlap
    let mut scale = 1.0f32;
    let top = radii[0] + radii[1];
    if top > w && top > 0.0 {
        scale = scale.min(w / top);
    }
    let bottom = radii[3] + radii[2];
    if bottom > w && bottom > 0.0 {
        scale = scale.min(w / bottom);
    }
    let left = radii[0] + radii[3];
    if left > h && left > 0.0 {
        scale = scale.min(h / left);
    }
    let right = radii[1] + radii[2];
    if right > h && right > 0.0 {
        scale = scale.min(h / right);
    }

    let r_tl = (radii[0] * scale).max(0.0);
    let r_tr = (radii[1] * scale).max(0.0);
    let r_br = (radii[2] * scale).max(0.0);
    let r_bl = (radii[3] * scale).max(0.0);

    // Classic circular quarter-arc kappa = 4*(sqrt(2)-1)/3 ≈ 0.55228475.
    // Increasing kappa smoothly toward ~0.78 yields continuous squircle-like corners.
    const KAPPA_CIRCLE: f32 = 0.552_284_8;
    let kappa = KAPPA_CIRCLE + smoothing.clamp(0.0, 1.0) * 0.24;

    let x1 = x + w;
    let y1 = y + h;

    let mut pb = PathBuilder::new();
    pb.move_to(x + r_tl, y);

    // Top edge & top-right corner
    pb.line_to(x1 - r_tr, y);
    if r_tr > 0.0 {
        let k = r_tr * kappa;
        pb.cubic_to(x1 - r_tr + k, y, x1, y + r_tr - k, x1, y + r_tr);
    }

    // Right edge & bottom-right corner
    pb.line_to(x1, y1 - r_br);
    if r_br > 0.0 {
        let k = r_br * kappa;
        pb.cubic_to(x1, y1 - r_br + k, x1 - r_br + k, y1, x1 - r_br, y1);
    }

    // Bottom edge & bottom-left corner
    pb.line_to(x + r_bl, y1);
    if r_bl > 0.0 {
        let k = r_bl * kappa;
        pb.cubic_to(x + r_bl - k, y1, x, y1 - r_bl + k, x, y1 - r_bl);
    }

    // Left edge & top-left corner
    pb.line_to(x, y + r_tl);
    if r_tl > 0.0 {
        let k = r_tl * kappa;
        pb.cubic_to(x, y + r_tl - k, x + r_tl - k, y, x + r_tl, y);
    }

    pb.close();
    pb.finish()
}

fn build_ellipse_path(cx: f32, cy: f32, rx: f32, ry: f32) -> Option<Path> {
    if rx <= 0.0 || ry <= 0.0 {
        return None;
    }
    const K: f32 = 0.552_284_8;
    let kx = rx * K;
    let ky = ry * K;
    let mut pb = PathBuilder::new();
    pb.move_to(cx, cy - ry);
    pb.cubic_to(cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy);
    pb.cubic_to(cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry);
    pb.cubic_to(cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy);
    pb.cubic_to(cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry);
    pb.close();
    pb.finish()
}

fn build_superellipse_path(cx: f32, cy: f32, rx: f32, ry: f32, power: f32) -> Option<Path> {
    if rx <= 0.0 || ry <= 0.0 {
        return None;
    }
    let steps = 256usize;
    let exp = 2.0 / power;
    let mut pb = PathBuilder::new();
    for i in 0..steps {
        let t = (i as f32 / steps as f32) * TAU;
        let ct = t.cos();
        let st = t.sin();
        let x = cx + rx * ct.signum() * ct.abs().powf(exp);
        let y = cy + ry * st.signum() * st.abs().powf(exp);
        if i == 0 {
            pb.move_to(x, y);
        } else {
            pb.line_to(x, y);
        }
    }
    pb.close();
    pb.finish()
}

fn build_diamond_path(cx: f32, cy: f32, rx: f32, ry: f32) -> Option<Path> {
    if rx <= 0.0 || ry <= 0.0 {
        return None;
    }
    let mut pb = PathBuilder::new();
    pb.move_to(cx, cy - ry);
    pb.line_to(cx + rx, cy);
    pb.line_to(cx, cy + ry);
    pb.line_to(cx - rx, cy);
    pb.close();
    pb.finish()
}

fn build_regular_polygon_path(cx: f32, cy: f32, radius: f32, sides: u32) -> Option<Path> {
    if radius <= 0.0 || sides < 3 {
        return None;
    }
    let mut pb = PathBuilder::new();
    for i in 0..sides {
        let angle = -FRAC_PI_2 + (i as f32 / sides as f32) * TAU;
        let x = cx + radius * angle.cos();
        let y = cy + radius * angle.sin();
        if i == 0 {
            pb.move_to(x, y);
        } else {
            pb.line_to(x, y);
        }
    }
    pb.close();
    pb.finish()
}

fn build_star_path(cx: f32, cy: f32, outer_r: f32, inner_r: f32, points: u32) -> Option<Path> {
    if outer_r <= 0.0 || points < 3 {
        return None;
    }
    let total = points * 2;
    let mut pb = PathBuilder::new();
    for i in 0..total {
        let r = if i % 2 == 0 { outer_r } else { inner_r };
        let angle = -FRAC_PI_2 + (i as f32 / total as f32) * TAU;
        let x = cx + r * angle.cos();
        let y = cy + r * angle.sin();
        if i == 0 {
            pb.move_to(x, y);
        } else {
            pb.line_to(x, y);
        }
    }
    pb.close();
    pb.finish()
}

fn build_heart_path(cx: f32, cy: f32, rx: f32, ry: f32) -> Option<Path> {
    if rx <= 0.0 || ry <= 0.0 {
        return None;
    }
    // Parametric smooth heart curve sampled cleanly into a closed path
    let steps = 180usize;
    let mut pts = Vec::with_capacity(steps);
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for i in 0..steps {
        let t = (i as f32 / steps as f32) * TAU - PI;
        let s = t.sin();
        let x = 16.0 * s * s * s;
        // Negate y so heart points downward in image coordinates (+y is down)
        let y = -(13.0 * t.cos() - 5.0 * (2.0 * t).cos() - 2.0 * (3.0 * t).cos() - (4.0 * t).cos());
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        pts.push((x, y));
    }

    let span_x = (max_x - min_x).max(1e-5);
    let span_y = (max_y - min_y).max(1e-5);
    let mid_x = (min_x + max_x) * 0.5;
    let mid_y = (min_y + max_y) * 0.5;
    let scale_x = (2.0 * rx) / span_x;
    let scale_y = (2.0 * ry) / span_y;

    let mut pb = PathBuilder::new();
    for (i, (px, py)) in pts.into_iter().enumerate() {
        let x = cx + (px - mid_x) * scale_x;
        let y = cy + (py - mid_y) * scale_y;
        if i == 0 {
            pb.move_to(x, y);
        } else {
            pb.line_to(x, y);
        }
    }
    pb.close();
    pb.finish()
}

fn rasterize_mask(
    width: u32,
    height: u32,
    path: Option<&Path>,
    feather: f32,
    invert: bool,
) -> Result<Vec<u8>, MagickError> {
    let mut mask = Mask::new(width, height)
        .ok_or_else(|| wm_err!("failed to allocate {}x{} alpha mask buffer", width, height))?;

    if let Some(p) = path {
        mask.fill_path(p, FillRule::Winding, true, Transform::identity());
    }

    let mut data = mask.take();

    if feather > 0.0 {
        if let Some(gray) = GrayImage::from_raw(width, height, data) {
            let blurred = image::imageops::blur(&gray, feather);
            data = blurred.into_raw();
        } else {
            return Err(wm_err!("internal error: alpha mask buffer size mismatch"));
        }
    }

    if invert {
        data.par_iter_mut().for_each(|m| *m = 255 - *m);
    }

    Ok(data)
}

fn ensure_has_alpha(image: &mut Image) {
    let promoted = match &image.pixels {
        DynamicImage::ImageLuma8(_) => {
            Some(DynamicImage::ImageLumaA8(image.pixels.to_luma_alpha8()))
        }
        DynamicImage::ImageRgb8(_) => Some(DynamicImage::ImageRgba8(image.pixels.to_rgba8())),
        DynamicImage::ImageLuma16(_) => {
            Some(DynamicImage::ImageLumaA16(image.pixels.to_luma_alpha16()))
        }
        DynamicImage::ImageRgb16(_) => Some(DynamicImage::ImageRgba16(image.pixels.to_rgba16())),
        DynamicImage::ImageRgb32F(_) => Some(DynamicImage::ImageRgba32F(image.pixels.to_rgba32f())),
        _ => None,
    };
    if let Some(p) = promoted {
        image.pixels = p;
        image.set_color_type_from_pixels();
    }
}

/// Multiplies `mask` coverage `[0..=255]` into the image's alpha channel while preserving bit depth.
fn apply_alpha_mask(image: &mut Image, mask: &[u8]) {
    ensure_has_alpha(image);

    match &mut image.pixels {
        DynamicImage::ImageLumaA8(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).zip(mask.par_iter()).for_each(|(px, &m)| {
                px[1] = ((u16::from(px[1]) * u16::from(m) + 127) / 255) as u8;
            });
        }
        DynamicImage::ImageRgba8(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).zip(mask.par_iter()).for_each(|(px, &m)| {
                px[3] = ((u16::from(px[3]) * u16::from(m) + 127) / 255) as u8;
            });
        }
        DynamicImage::ImageLumaA16(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).zip(mask.par_iter()).for_each(|(px, &m)| {
                px[1] = ((u32::from(px[1]) * u32::from(m) + 127) / 255) as u16;
            });
        }
        DynamicImage::ImageRgba16(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).zip(mask.par_iter()).for_each(|(px, &m)| {
                px[3] = ((u32::from(px[3]) * u32::from(m) + 127) / 255) as u16;
            });
        }
        DynamicImage::ImageRgba32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).zip(mask.par_iter()).for_each(|(px, &m)| {
                px[3] *= f32::from(m) / 255.0;
            });
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, Image, InputProperties};
    use image::{ImageBuffer, Rgb, RgbImage, Rgba};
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
            properties: InputProperties { filename: OsString::from("test.png"), color_type },
            animation: FrameMeta::default(),
        }
    }

    #[test]
    fn parses_round_corners_and_mask_shape_variants() {
        let rc = RoundCornersConfig::parse_arg("24,12,0,12,squircle,feather=2.5,inset=4").unwrap();
        assert_eq!(
            rc.radii,
            [
                MaskLength::Pixels(24.0),
                MaskLength::Pixels(12.0),
                MaskLength::Pixels(0.0),
                MaskLength::Pixels(12.0),
            ]
        );
        assert!((rc.smoothing - 0.6).abs() < 1e-6);
        assert!((rc.feather - 2.5).abs() < 1e-6);
        assert_eq!(rc.inset, MaskLength::Pixels(4.0));
        assert!(!rc.invert);

        let ms = MaskShapeConfig::parse_arg("star:6,inner=0.5,rotate=15,invert").unwrap();
        assert_eq!(ms.shape, MaskShapeKind::Star { points: 6, inner_ratio: 0.5 });
        assert!((ms.rotate_deg - 15.0).abs() < 1e-6);
        assert!(ms.invert);
    }

    #[test]
    fn round_corners_makes_corners_transparent_and_center_opaque() {
        let buf = RgbImage::from_pixel(64, 64, Rgb([40, 120, 220]));
        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = RoundCornersConfig::parse_arg("16").unwrap();
        round_corners(&mut img, &cfg).unwrap();

        let rgba = img.pixels.as_rgba8().expect("RGB8 should promote to RGBA8");
        assert_eq!(rgba.get_pixel(0, 0)[3], 0, "top-left corner should be transparent");
        assert_eq!(rgba.get_pixel(63, 0)[3], 0, "top-right corner should be transparent");
        assert_eq!(rgba.get_pixel(0, 63)[3], 0, "bottom-left corner should be transparent");
        assert_eq!(rgba.get_pixel(63, 63)[3], 0, "bottom-right corner should be transparent");
        assert_eq!(rgba.get_pixel(32, 32)[3], 255, "center should remain fully opaque");
    }

    #[test]
    fn mask_shape_circle_and_invert_preserve_16bit_depth() {
        let buf: ImageBuffer<Rgba<u16>, Vec<u16>> =
            ImageBuffer::from_pixel(64, 64, Rgba([10000, 20000, 30000, 65535]));
        let mut img = test_image(DynamicImage::ImageRgba16(buf));
        let cfg = MaskShapeConfig::parse_arg("circle").unwrap();
        mask_shape(&mut img, &cfg).unwrap();

        let rgba16 = img.pixels.as_rgba16().expect("RGBA16 should stay RGBA16");
        assert_eq!(rgba16.get_pixel(0, 0)[3], 0);
        assert_eq!(rgba16.get_pixel(32, 32)[3], 65535);

        // Inverted circle punches out the center
        let mut img2 =
            test_image(DynamicImage::ImageRgb8(RgbImage::from_pixel(64, 64, Rgb([255, 0, 0]))));
        let cfg_inv = MaskShapeConfig::parse_arg("circle,invert").unwrap();
        mask_shape(&mut img2, &cfg_inv).unwrap();
        let rgba8 = img2.pixels.as_rgba8().unwrap();
        assert_eq!(rgba8.get_pixel(32, 32)[3], 0);
        assert_eq!(rgba8.get_pixel(0, 0)[3], 255);
    }

    #[test]
    fn mask_shape_squircle_star_and_heart_render_nonempty_interior() {
        for spec in ["squircle:4", "hexagon", "star:5", "heart", "diamond", "ellipse"] {
            let mut img = test_image(DynamicImage::ImageRgb8(RgbImage::from_pixel(
                64,
                64,
                Rgb([10, 200, 100]),
            )));
            let cfg = MaskShapeConfig::parse_arg(spec).unwrap();
            mask_shape(&mut img, &cfg).unwrap();
            let rgba = img.pixels.as_rgba8().unwrap();
            assert_eq!(rgba.get_pixel(32, 32)[3], 255, "center of `{spec}` should be opaque");
            assert_eq!(rgba.get_pixel(0, 0)[3], 0, "corner of `{spec}` should be transparent");
        }
    }
}
