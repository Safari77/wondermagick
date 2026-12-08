//! Radial lens distortion correction and simulation (`-lens-distort`) using the
//! Brown-Conrady polynomial model (`k1`, `k2`) with optional auto-crop and shared
//! Catmull-Rom bicubic resampling.

use crate::{
    arg_parse_err::ArgParseErr,
    arg_parsers::Color,
    error::MagickError,
    image::Image,
    operations::perspective::{PerspectiveInterp, warp_dynamic_image_with_map},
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
}
