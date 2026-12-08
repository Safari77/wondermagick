//! Arbitrary-angle bicubic rotation (`-rotate`), lossless diagonal flips (`-transpose`,
//! `-transverse`), and automatic scanned-document deskewing (`-deskew`).

use image::{
    DynamicImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, RgbImage, Rgba, Rgba32FImage,
    RgbaImage,
};
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr, arg_parsers::Color, error::MagickError, image::Image, wm_err,
};

// -----------------------------------------------------------------------------
// -rotate configuration
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotateCondition {
    Always,
    /// `>` — rotate only if width > height (landscape).
    OnlyIfWider,
    /// `<` — rotate only if width < height (portrait).
    OnlyIfTaller,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotateConfig {
    /// Clockwise rotation angle in degrees (ImageMagick convention).
    pub degrees: f64,
    pub condition: RotateCondition,
    pub background: Color,
}

impl RotateConfig {
    /// Parses `<degrees>[<|>]` (e.g. `90`, `-45.5`, `90>`).
    pub fn parse_arg(s: &str, background: Color) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("rotate requires an angle in degrees"));
        }

        let (num_str, condition) = if let Some(rest) = trimmed.strip_suffix('>') {
            (rest.trim(), RotateCondition::OnlyIfWider)
        } else if let Some(rest) = trimmed.strip_suffix('<') {
            (rest.trim(), RotateCondition::OnlyIfTaller)
        } else {
            (trimmed, RotateCondition::Always)
        };

        let degrees: f64 = num_str
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid rotation angle `{num_str}`")))?;
        if !degrees.is_finite() {
            return Err(ArgParseErr::with_msg("rotation angle must be finite"));
        }

        Ok(Self { degrees, condition, background })
    }
}

// -----------------------------------------------------------------------------
// Catmull-Rom bicubic kernel
// -----------------------------------------------------------------------------

#[inline]
fn catmull_rom(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        (1.5 * ax - 2.5) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

/// Computes the bounding-box dimensions of an image rotated by `radians`.
fn rotated_dimensions(width: u32, height: u32, radians: f64) -> (u32, u32) {
    let cos = radians.cos().abs();
    let sin = radians.sin().abs();
    let w = f64::from(width);
    let h = f64::from(height);
    let new_w = (w * cos + h * sin).ceil().max(1.0) as u32;
    let new_h = (w * sin + h * cos).ceil().max(1.0) as u32;
    (new_w, new_h)
}

/// Generic bicubic rotation for a multi-channel f64-normalized pixel buffer.
///
/// `sample_fn` reads channel `c` in `[0, 1]` at integer `(x, y)` (in bounds).
/// `bg` supplies the fill color `[0..channels]` in `[0, 1]` for out-of-bounds pixels.
fn rotate_bicubic_generic<const C: usize, S>(
    src_w: u32,
    src_h: u32,
    degrees: f64,
    bg: [f64; C],
    sample_fn: S,
) -> (u32, u32, Vec<[f64; C]>)
where
    S: Fn(u32, u32) -> [f64; C] + Sync,
{
    let radians = degrees.to_radians();
    let (dst_w, dst_h) = rotated_dimensions(src_w, src_h, radians);
    let cos_t = radians.cos();
    let sin_t = radians.sin();

    // Pixel centers: source center maps to destination center.
    let src_cx = 0.5 * (f64::from(src_w) - 1.0);
    let src_cy = 0.5 * (f64::from(src_h) - 1.0);
    let dst_cx = 0.5 * (f64::from(dst_w) - 1.0);
    let dst_cy = 0.5 * (f64::from(dst_h) - 1.0);

    let max_x = i64::from(src_w) - 1;
    let max_y = i64::from(src_h) - 1;
    let dw = dst_w as usize;
    let dh = dst_h as usize;

    let mut out = vec![[0.0f64; C]; dw * dh];
    out.par_chunks_exact_mut(dw).enumerate().for_each(|(dy, row)| {
        let oy = dy as f64 - dst_cy;
        for (dx, px) in row.iter_mut().enumerate() {
            let ox = dx as f64 - dst_cx;
            // Inverse clockwise rotation: map destination offset back to source coordinates.
            let sx = ox * cos_t + oy * sin_t + src_cx;
            let sy = -ox * sin_t + oy * cos_t + src_cy;

            // Outside the source rectangle (+ half-pixel margin for smooth anti-aliased edge).
            if sx < -0.5 || sy < -0.5 || sx > f64::from(src_w) - 0.5 || sy > f64::from(src_h) - 0.5
            {
                *px = bg;
                continue;
            }

            let ix = sx.floor() as i64;
            let iy = sy.floor() as i64;
            let fx = sx - ix as f64;
            let fy = sy - iy as f64;

            let wx = [
                catmull_rom(fx + 1.0),
                catmull_rom(fx),
                catmull_rom(fx - 1.0),
                catmull_rom(fx - 2.0),
            ];
            let wy = [
                catmull_rom(fy + 1.0),
                catmull_rom(fy),
                catmull_rom(fy - 1.0),
                catmull_rom(fy - 2.0),
            ];

            let mut acc = [0.0f64; C];
            let mut w_sum = 0.0f64;
            for (ky, &wy_k) in wy.iter().enumerate() {
                let sample_y = iy + ky as i64 - 1;
                for (kx, &wx_k) in wx.iter().enumerate() {
                    let sample_x = ix + kx as i64 - 1;
                    let w = wx_k * wy_k;
                    let val =
                        if sample_x < 0 || sample_x > max_x || sample_y < 0 || sample_y > max_y {
                            bg
                        } else {
                            sample_fn(sample_x as u32, sample_y as u32)
                        };
                    for c in 0..C {
                        acc[c] += val[c] * w;
                    }
                    w_sum += w;
                }
            }

            if w_sum.abs() > 1e-12 {
                let inv = 1.0 / w_sum;
                for c in 0..C {
                    px[c] = (acc[c] * inv).clamp(0.0, 1.0);
                }
            } else {
                *px = bg;
            }
        }
    });

    (dst_w, dst_h, out)
}

/// Rotates an RGBA8 image by `degrees` clockwise using bicubic interpolation and `bg` fill.
/// Used by both `-rotate` and `-watermark`.
pub(crate) fn rotate_rgba8(buf: &RgbaImage, degrees: f64, bg: Color) -> RgbaImage {
    let norm = degrees.rem_euclid(360.0);
    if norm.abs() < 1e-6 || (360.0 - norm).abs() < 1e-6 {
        return buf.clone();
    }
    if (norm - 90.0).abs() < 1e-6 {
        return image::imageops::rotate90(buf);
    }
    if (norm - 180.0).abs() < 1e-6 {
        return image::imageops::rotate180(buf);
    }
    if (norm - 270.0).abs() < 1e-6 {
        return image::imageops::rotate270(buf);
    }

    let bg_f = bg.to_rgba_f32();
    // Premultiply alpha during bicubic resampling to prevent dark/colored fringe halos around
    // transparent borders.
    let bg_pre = [
        f64::from(bg_f[0]) * f64::from(bg_f[3]),
        f64::from(bg_f[1]) * f64::from(bg_f[3]),
        f64::from(bg_f[2]) * f64::from(bg_f[3]),
        f64::from(bg_f[3]),
    ];

    let (w, h) = buf.dimensions();
    let (nw, nh, out) = rotate_bicubic_generic(w, h, norm, bg_pre, |x, y| {
        let p = buf.get_pixel(x, y).0;
        let a = f64::from(p[3]) / 255.0;
        [
            (f64::from(p[0]) / 255.0) * a,
            (f64::from(p[1]) / 255.0) * a,
            (f64::from(p[2]) / 255.0) * a,
            a,
        ]
    });

    let mut raw = vec![0u8; (nw as usize) * (nh as usize) * 4];
    raw.par_chunks_exact_mut(4).zip(out.par_iter()).for_each(|(dst, px)| {
        let a = px[3].clamp(0.0, 1.0);
        if a > 1e-6 {
            dst[0] = ((px[0] / a).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[1] = ((px[1] / a).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[2] = ((px[2] / a).clamp(0.0, 1.0) * 255.0).round() as u8;
            dst[3] = (a * 255.0).round() as u8;
        } else {
            dst[0] = 0;
            dst[1] = 0;
            dst[2] = 0;
            dst[3] = 0;
        }
    });
    RgbaImage::from_raw(nw, nh, raw).unwrap_or_else(|| RgbaImage::new(nw, nh))
}

/// Applies arbitrary-angle rotation to `image` in place, upgrading to an alpha-capable format
/// when `background` has transparency.
pub(crate) fn rotate_pixels(
    image: &mut Image,
    degrees: f64,
    background: Color,
) -> Result<(), MagickError> {
    let norm = degrees.rem_euclid(360.0);
    if norm.abs() < 1e-6 || (360.0 - norm).abs() < 1e-6 {
        return Ok(());
    }
    if (norm - 90.0).abs() < 1e-6 {
        image.pixels = image.pixels.rotate90();
        return Ok(());
    }
    if (norm - 180.0).abs() < 1e-6 {
        image.pixels = image.pixels.rotate180();
        return Ok(());
    }
    if (norm - 270.0).abs() < 1e-6 {
        image.pixels = image.pixels.rotate270();
        return Ok(());
    }

    // If the background color is translucent/transparent, ensure the image has an alpha channel
    // so exposed corners keep their transparency.
    if background.has_transparency() {
        match &image.pixels {
            DynamicImage::ImageLuma8(_) => {
                image.pixels = DynamicImage::ImageLumaA8(image.pixels.to_luma_alpha8());
            }
            DynamicImage::ImageRgb8(_) => {
                image.pixels = DynamicImage::ImageRgba8(image.pixels.to_rgba8());
            }
            DynamicImage::ImageLuma16(_) => {
                image.pixels = DynamicImage::ImageLumaA16(image.pixels.to_luma_alpha16());
            }
            DynamicImage::ImageRgb16(_) => {
                image.pixels = DynamicImage::ImageRgba16(image.pixels.to_rgba16());
            }
            DynamicImage::ImageRgb32F(_) => {
                image.pixels = DynamicImage::ImageRgba32F(image.pixels.to_rgba32f());
            }
            _ => {}
        }
    }

    let bg_f = background.to_rgba_f32();
    let bg_luma =
        0.2126 * f64::from(bg_f[0]) + 0.7152 * f64::from(bg_f[1]) + 0.0722 * f64::from(bg_f[2]);
    let alloc_err = || wm_err!("failed to allocate rotated output image buffer");

    let rotated = match &image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            let (w, h) = buf.dimensions();
            let (nw, nh, out) = rotate_bicubic_generic(w, h, norm, [bg_luma], |x, y| {
                [f64::from(buf.get_pixel(x, y).0[0]) / 255.0]
            });
            let raw: Vec<u8> = out.par_iter().map(|p| (p[0] * 255.0).round() as u8).collect();
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(nw, nh, raw).ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA8(buf) => {
            let (w, h) = buf.dimensions();
            let bg_a = f64::from(bg_f[3]);
            let (nw, nh, out) =
                rotate_bicubic_generic(w, h, norm, [bg_luma * bg_a, bg_a], |x, y| {
                    let p = buf.get_pixel(x, y).0;
                    let a = f64::from(p[1]) / 255.0;
                    [(f64::from(p[0]) / 255.0) * a, a]
                });
            let mut raw = vec![0u8; (nw as usize) * (nh as usize) * 2];
            raw.par_chunks_exact_mut(2).zip(out.par_iter()).for_each(|(d, p)| {
                let a = p[1].clamp(0.0, 1.0);
                d[0] =
                    if a > 1e-6 { ((p[0] / a).clamp(0.0, 1.0) * 255.0).round() as u8 } else { 0 };
                d[1] = (a * 255.0).round() as u8;
            });
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(nw, nh, raw).ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb8(buf) => {
            let (w, h) = buf.dimensions();
            let bg_rgb = [f64::from(bg_f[0]), f64::from(bg_f[1]), f64::from(bg_f[2])];
            let (nw, nh, out) = rotate_bicubic_generic(w, h, norm, bg_rgb, |x, y| {
                let p = buf.get_pixel(x, y).0;
                [f64::from(p[0]) / 255.0, f64::from(p[1]) / 255.0, f64::from(p[2]) / 255.0]
            });
            let mut raw = vec![0u8; (nw as usize) * (nh as usize) * 3];
            raw.par_chunks_exact_mut(3).zip(out.par_iter()).for_each(|(d, p)| {
                d[0] = (p[0] * 255.0).round() as u8;
                d[1] = (p[1] * 255.0).round() as u8;
                d[2] = (p[2] * 255.0).round() as u8;
            });
            DynamicImage::ImageRgb8(RgbImage::from_raw(nw, nh, raw).ok_or_else(alloc_err)?)
        }
        DynamicImage::ImageRgba8(buf) => {
            DynamicImage::ImageRgba8(rotate_rgba8(buf, norm, background))
        }
        DynamicImage::ImageLuma16(buf) => {
            let (w, h) = buf.dimensions();
            let (nw, nh, out) = rotate_bicubic_generic(w, h, norm, [bg_luma], |x, y| {
                [f64::from(buf.get_pixel(x, y).0[0]) / 65535.0]
            });
            let raw: Vec<u16> = out.par_iter().map(|p| (p[0] * 65535.0).round() as u16).collect();
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(nw, nh, raw).ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA16(buf) => {
            let (w, h) = buf.dimensions();
            let bg_a = f64::from(bg_f[3]);
            let (nw, nh, out) =
                rotate_bicubic_generic(w, h, norm, [bg_luma * bg_a, bg_a], |x, y| {
                    let p = buf.get_pixel(x, y).0;
                    let a = f64::from(p[1]) / 65535.0;
                    [(f64::from(p[0]) / 65535.0) * a, a]
                });
            let mut raw = vec![0u16; (nw as usize) * (nh as usize) * 2];
            raw.par_chunks_exact_mut(2).zip(out.par_iter()).for_each(|(d, p)| {
                let a = p[1].clamp(0.0, 1.0);
                d[0] = if a > 1e-6 {
                    ((p[0] / a).clamp(0.0, 1.0) * 65535.0).round() as u16
                } else {
                    0
                };
                d[1] = (a * 65535.0).round() as u16;
            });
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(nw, nh, raw).ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb16(buf) => {
            let (w, h) = buf.dimensions();
            let bg_rgb = [f64::from(bg_f[0]), f64::from(bg_f[1]), f64::from(bg_f[2])];
            let (nw, nh, out) = rotate_bicubic_generic(w, h, norm, bg_rgb, |x, y| {
                let p = buf.get_pixel(x, y).0;
                [f64::from(p[0]) / 65535.0, f64::from(p[1]) / 65535.0, f64::from(p[2]) / 65535.0]
            });
            let mut raw = vec![0u16; (nw as usize) * (nh as usize) * 3];
            raw.par_chunks_exact_mut(3).zip(out.par_iter()).for_each(|(d, p)| {
                d[0] = (p[0] * 65535.0).round() as u16;
                d[1] = (p[1] * 65535.0).round() as u16;
                d[2] = (p[2] * 65535.0).round() as u16;
            });
            DynamicImage::ImageRgb16(
                ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(nw, nh, raw).ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba16(buf) => {
            let (w, h) = buf.dimensions();
            let bg_a = f64::from(bg_f[3]);
            let bg_pre = [
                f64::from(bg_f[0]) * bg_a,
                f64::from(bg_f[1]) * bg_a,
                f64::from(bg_f[2]) * bg_a,
                bg_a,
            ];
            let (nw, nh, out) = rotate_bicubic_generic(w, h, norm, bg_pre, |x, y| {
                let p = buf.get_pixel(x, y).0;
                let a = f64::from(p[3]) / 65535.0;
                [
                    (f64::from(p[0]) / 65535.0) * a,
                    (f64::from(p[1]) / 65535.0) * a,
                    (f64::from(p[2]) / 65535.0) * a,
                    a,
                ]
            });
            let mut raw = vec![0u16; (nw as usize) * (nh as usize) * 4];
            raw.par_chunks_exact_mut(4).zip(out.par_iter()).for_each(|(d, p)| {
                let a = p[3].clamp(0.0, 1.0);
                if a > 1e-6 {
                    d[0] = ((p[0] / a).clamp(0.0, 1.0) * 65535.0).round() as u16;
                    d[1] = ((p[1] / a).clamp(0.0, 1.0) * 65535.0).round() as u16;
                    d[2] = ((p[2] / a).clamp(0.0, 1.0) * 65535.0).round() as u16;
                    d[3] = (a * 65535.0).round() as u16;
                } else {
                    d.fill(0);
                }
            });
            DynamicImage::ImageRgba16(
                ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(nw, nh, raw).ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb32F(buf) => {
            let (w, h) = buf.dimensions();
            let bg_rgb = [f64::from(bg_f[0]), f64::from(bg_f[1]), f64::from(bg_f[2])];
            let (nw, nh, out) = rotate_bicubic_generic(w, h, norm, bg_rgb, |x, y| {
                let p = buf.get_pixel(x, y).0;
                [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
            });
            let mut raw = vec![0.0f32; (nw as usize) * (nh as usize) * 3];
            raw.par_chunks_exact_mut(3).zip(out.par_iter()).for_each(|(d, p)| {
                d[0] = p[0] as f32;
                d[1] = p[1] as f32;
                d[2] = p[2] as f32;
            });
            DynamicImage::ImageRgb32F(Rgb32FImage::from_raw(nw, nh, raw).ok_or_else(alloc_err)?)
        }
        DynamicImage::ImageRgba32F(buf) => {
            let (w, h) = buf.dimensions();
            let bg_a = f64::from(bg_f[3]);
            let bg_pre = [
                f64::from(bg_f[0]) * bg_a,
                f64::from(bg_f[1]) * bg_a,
                f64::from(bg_f[2]) * bg_a,
                bg_a,
            ];
            let (nw, nh, out) = rotate_bicubic_generic(w, h, norm, bg_pre, |x, y| {
                let p = buf.get_pixel(x, y).0;
                let a = f64::from(p[3]);
                [f64::from(p[0]) * a, f64::from(p[1]) * a, f64::from(p[2]) * a, a]
            });
            let mut raw = vec![0.0f32; (nw as usize) * (nh as usize) * 4];
            raw.par_chunks_exact_mut(4).zip(out.par_iter()).for_each(|(d, p)| {
                let a = p[3].clamp(0.0, 1.0);
                if a > 1e-6 {
                    d[0] = (p[0] / a).clamp(0.0, 1.0) as f32;
                    d[1] = (p[1] / a).clamp(0.0, 1.0) as f32;
                    d[2] = (p[2] / a).clamp(0.0, 1.0) as f32;
                    d[3] = a as f32;
                } else {
                    d.fill(0.0);
                }
            });
            DynamicImage::ImageRgba32F(Rgba32FImage::from_raw(nw, nh, raw).ok_or_else(alloc_err)?)
        }
        _ => {
            let rgba = image.pixels.to_rgba8();
            DynamicImage::ImageRgba8(rotate_rgba8(&rgba, norm, background))
        }
    };

    image.pixels = rotated;
    image.set_color_type_from_pixels();
    Ok(())
}

pub fn rotate(image: &mut Image, config: &RotateConfig) -> Result<(), MagickError> {
    let w = image.pixels.width();
    let h = image.pixels.height();
    let should_rotate = match config.condition {
        RotateCondition::Always => true,
        RotateCondition::OnlyIfWider => w > h,
        RotateCondition::OnlyIfTaller => w < h,
    };
    if !should_rotate {
        return Ok(());
    }
    rotate_pixels(image, config.degrees, config.background)
}

/// Mirror image vertically and rotate 90° clockwise (transpose across top-left to bottom-right diagonal).
pub fn transpose(image: &mut Image) -> Result<(), MagickError> {
    image.pixels = image.pixels.flipv().rotate90();
    Ok(())
}

/// Mirror image horizontally and rotate 90° clockwise (transverse across top-right to bottom-left diagonal).
pub fn transverse(image: &mut Image) -> Result<(), MagickError> {
    image.pixels = image.pixels.fliph().rotate90();
    Ok(())
}

// -----------------------------------------------------------------------------
// -deskew (Radon / horizontal projection-gradient skew detection + correction)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeskewConfig {
    /// Foreground/background threshold in `[0, 1]` (default `0.40`, matching IM `-deskew 40%`).
    pub threshold: f64,
    /// Maximum skew angle to search in degrees (default `15.0`).
    pub max_angle: f64,
    /// Background fill color (`None` => estimate from border pixels, or explicit `-background`).
    pub background: Option<Color>,
}

impl Default for DeskewConfig {
    fn default() -> Self {
        Self { threshold: 0.40, max_angle: 15.0, background: None }
    }
}

impl DeskewConfig {
    /// Parses `'default'` or `<threshold>[%][,<max_angle>]` (e.g. `40%`, `40%,20`).
    pub fn parse_arg(s: &str, background: Option<Color>) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("default") {
            return Ok(Self { background, ..Self::default() });
        }
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("deskew requires 'default' or threshold[%]"));
        }

        let parts: Vec<&str> = trimmed.split(',').collect();
        if parts.len() > 2 {
            return Err(ArgParseErr::with_msg("deskew format: threshold[%][,max_angle]"));
        }

        let thresh_raw = parts[0].trim();
        let threshold = if let Some(pct) = thresh_raw.strip_suffix('%') {
            let v: f64 = pct.trim().parse().map_err(|_| {
                ArgParseErr::with_msg(format!("invalid deskew threshold `{thresh_raw}`"))
            })?;
            v / 100.0
        } else {
            let v: f64 = thresh_raw.parse().map_err(|_| {
                ArgParseErr::with_msg(format!("invalid deskew threshold `{thresh_raw}`"))
            })?;
            if v > 1.0 && v <= 100.0 { v / 100.0 } else { v }
        };

        if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
            return Err(ArgParseErr::with_msg("deskew threshold must be in [0%, 100%]"));
        }

        let max_angle = if let Some(angle_raw) = parts.get(1) {
            let a: f64 = angle_raw
                .trim()
                .parse()
                .map_err(|_| ArgParseErr::with_msg(format!("invalid max_angle `{angle_raw}`")))?;
            if !a.is_finite() || !(0.5..=45.0).contains(&a) {
                return Err(ArgParseErr::with_msg(
                    "deskew max_angle must be in [0.5, 45.0] degrees",
                ));
            }
            a
        } else {
            15.0
        };

        Ok(Self { threshold, max_angle, background })
    }
}

/// Evaluates horizontal projection sharpness at candidate correction angle `deg` (clockwise).
///
/// For each foreground pixel `(x, y)`, projects its rotated y-coordinate
/// `y' = -x*sin(theta) + y*cos(theta)` onto integer scanline bins and returns the sum of squared
/// vertical differences `sum((proj[i+1] - proj[i])^2)`. Aligned horizontal text lines/rules produce
/// sharp alternating peaks and gaps, maximizing this energy sharply at the true deskew angle.
fn projection_score(points: &[(f64, f64)], deg: f64, diag: usize) -> f64 {
    let rad = deg.to_radians();
    let cos_t = rad.cos();
    let sin_t = rad.sin();
    let offset = (diag / 2) as f64;
    let mut proj = vec![0u32; diag + 2];

    for &(x, y) in points {
        // Clockwise rotation by `deg` maps y -> x*sin + y*cos (since screen y grows downward,
        // clockwise rotation is x' = x*cos - y*sin, y' = x*sin + y*cos).
        let y_rot = (x * sin_t + y * cos_t + offset).round() as isize;
        if y_rot >= 0 && (y_rot as usize) < proj.len() {
            proj[y_rot as usize] += 1;
        }
    }

    let mut energy = 0.0f64;
    for pair in proj.windows(2) {
        let diff = f64::from(pair[1]) - f64::from(pair[0]);
        energy += diff * diff;
    }
    energy
}

/// Detects the clockwise correction angle (in degrees) needed to level a skewed document image.
pub fn detect_skew_angle(image: &Image, threshold: f64, max_angle: f64) -> f64 {
    let gray = image.pixels.to_luma8();
    let (orig_w, orig_h) = gray.dimensions();
    if orig_w < 8 || orig_h < 8 {
        return 0.0;
    }

    // Downsample large scans so detection stays fast (~ms) while keeping sub-0.1° precision.
    const MAX_DIM: u32 = 800;
    let small = if orig_w > MAX_DIM || orig_h > MAX_DIM {
        let scale = f64::from(MAX_DIM) / f64::from(orig_w.max(orig_h));
        let nw = (f64::from(orig_w) * scale).round().max(8.0) as u32;
        let nh = (f64::from(orig_h) * scale).round().max(8.0) as u32;
        image::imageops::resize(&gray, nw, nh, image::imageops::FilterType::Triangle)
    } else {
        gray
    };

    let (w, h) = small.dimensions();
    let mean: f64 = small.as_raw().iter().map(|&v| f64::from(v)).sum::<f64>()
        / (f64::from(w) * f64::from(h) * 255.0);
    // Determine whether background is light (typical scanned paper) or dark (inverted scan).
    let dark_foreground = mean >= 0.5;
    let thresh_u8 = if dark_foreground {
        ((1.0 - threshold) * 255.0).round().clamp(1.0, 254.0) as u8
    } else {
        (threshold * 255.0).round().clamp(1.0, 254.0) as u8
    };

    let cx = 0.5 * f64::from(w);
    let cy = 0.5 * f64::from(h);

    // Collect foreground edge/ink points relative to center. Using vertical transitions (top/bottom
    // edges of strokes) suppresses solid margin blobs and focuses sharply on text baselines.
    let mut points: Vec<(f64, f64)> = Vec::new();
    let is_fg = |v: u8| if dark_foreground { v < thresh_u8 } else { v > thresh_u8 };

    for y in 1..(h - 1) {
        for x in 0..w {
            let cur = is_fg(small.get_pixel(x, y).0[0]);
            if cur
                && (!is_fg(small.get_pixel(x, y - 1).0[0])
                    || !is_fg(small.get_pixel(x, y + 1).0[0]))
            {
                points.push((f64::from(x) - cx, f64::from(y) - cy));
            }
        }
    }

    // Fallback to all foreground pixels if edge count is too sparse.
    if points.len() < 16 {
        points.clear();
        for y in 0..h {
            for x in 0..w {
                if is_fg(small.get_pixel(x, y).0[0]) {
                    points.push((f64::from(x) - cx, f64::from(y) - cy));
                }
            }
        }
    }

    if points.len() < 16 {
        return 0.0;
    }

    let diag = ((f64::from(w).hypot(f64::from(h))).ceil() as usize) + 4;

    // Stage 1: Coarse scan across [-max_angle, +max_angle] at 0.5° step in parallel.
    let coarse_step = 0.5;
    let n_coarse = ((2.0 * max_angle) / coarse_step).round() as usize;
    let coarse_angles: Vec<f64> =
        (0..=n_coarse).map(|i| -max_angle + i as f64 * coarse_step).collect();

    let best_coarse = coarse_angles
        .par_iter()
        .map(|&deg| (deg, projection_score(&points, deg, diag)))
        .reduce(|| (0.0, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a })
        .0;

    // Stage 2: Fine scan in [best_coarse - 0.75°, best_coarse + 0.75°] at 0.05° step.
    let fine_step = 0.05;
    let fine_lo = (best_coarse - 0.75).max(-max_angle);
    let fine_hi = (best_coarse + 0.75).min(max_angle);
    let n_fine = ((fine_hi - fine_lo) / fine_step).round().max(1.0) as usize;
    let fine_angles: Vec<f64> = (0..=n_fine).map(|i| fine_lo + i as f64 * fine_step).collect();

    let fine_scores: Vec<(f64, f64)> =
        fine_angles.par_iter().map(|&deg| (deg, projection_score(&points, deg, diag))).collect();

    let (best_idx, &(best_angle, _)) = fine_scores
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.1.total_cmp(&b.1))
        .unwrap_or((0, &(0.0, 0.0)));

    // Parabolic sub-step refinement when the optimum is strictly interior.
    if best_idx > 0 && best_idx + 1 < fine_scores.len() {
        let y_l = fine_scores[best_idx - 1].1;
        let y_c = fine_scores[best_idx].1;
        let y_r = fine_scores[best_idx + 1].1;
        let denom = y_l - 2.0 * y_c + y_r;
        if denom.abs() > 1e-12 {
            let delta = (0.5 * (y_l - y_r) / denom).clamp(-0.5, 0.5);
            return best_angle + delta * fine_step;
        }
    }

    best_angle
}

/// Estimates border background color by taking the median RGBA along the outer 1px perimeter.
fn estimate_border_color(image: &Image) -> Color {
    let rgba = image.pixels.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 {
        return Color::WHITE;
    }
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    let mut as_ = Vec::new();

    for x in 0..w {
        for &y in &[0, h - 1] {
            let p = rgba.get_pixel(x, y).0;
            rs.push(p[0]);
            gs.push(p[1]);
            bs.push(p[2]);
            as_.push(p[3]);
        }
    }
    for y in 1..h.saturating_sub(1) {
        for &x in &[0, w - 1] {
            let p = rgba.get_pixel(x, y).0;
            rs.push(p[0]);
            gs.push(p[1]);
            bs.push(p[2]);
            as_.push(p[3]);
        }
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    as_.sort_unstable();
    let mid = rs.len() / 2;
    Color::from_rgba8(rs[mid], gs[mid], bs[mid], as_[mid])
}

pub fn deskew(image: &mut Image, config: &DeskewConfig) -> Result<(), MagickError> {
    let angle = detect_skew_angle(image, config.threshold, config.max_angle);
    if angle.abs() < 0.05 {
        return Ok(());
    }
    let bg = config.background.unwrap_or_else(|| estimate_border_color(image));
    rotate_pixels(image, angle, bg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::InputProperties;
    use image::{ExtendedColorType, GrayImage};

    fn make_rgb(w: u32, h: u32, fill: [u8; 3]) -> Image {
        let buf = RgbImage::from_pixel(w, h, Rgb(fill));
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgb8(buf),
            properties: InputProperties {
                filename: "rot.png".into(),
                color_type: ExtendedColorType::Rgb8,
            },
            animation: Default::default(),
        }
    }

    #[test]
    fn rotate_exact_90_and_conditional_flags() {
        let mut img = make_rgb(40, 20, [10, 20, 30]);
        let cfg = RotateConfig::parse_arg("90>", Color::WHITE).unwrap();
        rotate(&mut img, &cfg).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (20, 40));

        // Now width < height, so 90> must be a no-op.
        rotate(&mut img, &cfg).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (20, 40));

        // 90< applies because width < height.
        let cfg_tall = RotateConfig::parse_arg("90<", Color::WHITE).unwrap();
        rotate(&mut img, &cfg_tall).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (40, 20));
    }

    #[test]
    fn rotate_arbitrary_angle_expands_canvas_and_uses_transparent_bg() {
        let mut img = make_rgb(40, 40, [200, 50, 50]);
        let cfg = RotateConfig::parse_arg("45", Color::TRANSPARENT).unwrap();
        rotate(&mut img, &cfg).unwrap();

        // 40x40 rotated 45° has bounding box ~57x57 and upgrades to RGBA8 for transparent bg.
        assert!(img.pixels.width() >= 56 && img.pixels.height() >= 56);
        let rgba = img.pixels.as_rgba8().unwrap();
        // Top-left corner is outside rotated square -> transparent.
        assert_eq!(rgba.get_pixel(0, 0).0[3], 0);
        // Center pixel stays solid red.
        let center = rgba.get_pixel(rgba.width() / 2, rgba.height() / 2).0;
        assert_eq!(center, [200, 50, 50, 255]);
    }

    #[test]
    fn transpose_and_transverse_swap_dimensions() {
        let mut buf = RgbImage::new(3, 2);
        buf.put_pixel(0, 0, Rgb([255, 0, 0]));
        buf.put_pixel(2, 1, Rgb([0, 0, 255]));
        let mut img = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgb8(buf),
            properties: InputProperties {
                filename: "t.png".into(),
                color_type: ExtendedColorType::Rgb8,
            },
            animation: Default::default(),
        };
        transpose(&mut img).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (2, 3));
        assert_eq!(img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0, [255, 0, 0]);
        assert_eq!(img.pixels.as_rgb8().unwrap().get_pixel(1, 2).0, [0, 0, 255]);

        transverse(&mut img).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (3, 2));
    }

    #[test]
    fn deskew_detects_and_corrects_known_skew() {
        // Synthesize a clean horizontal-text-like document page with 8 dark horizontal bars,
        // then rotate it by +6.0 degrees clockwise and verify deskew recovers ~-6.0 degrees.
        let mut page = GrayImage::from_pixel(240, 180, Luma([255]));
        for line in 0..8 {
            let y0 = 20 + line * 18;
            for y in y0..(y0 + 4) {
                for x in 30..210 {
                    // Leave word-like gaps to mimic text lines.
                    if (x / 18) % 3 != 2 {
                        page.put_pixel(x, y, Luma([20]));
                    }
                }
            }
        }
        let mut img = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageLuma8(page),
            properties: InputProperties {
                filename: "doc.png".into(),
                color_type: ExtendedColorType::L8,
            },
            animation: Default::default(),
        };

        rotate_pixels(&mut img, 6.0, Color::WHITE).unwrap();
        let detected = detect_skew_angle(&img, 0.4, 15.0);
        assert!(
            (detected - (-6.0)).abs() < 0.35,
            "expected correction angle ~ -6.0°, got {detected:.3}°"
        );

        deskew(&mut img, &DeskewConfig::default()).unwrap();
        let residual = detect_skew_angle(&img, 0.4, 15.0);
        assert!(
            residual.abs() < 0.4,
            "expected residual skew near 0° after deskew, got {residual:.3}°"
        );
    }
}
