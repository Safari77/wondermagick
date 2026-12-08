//! Canvas framing, padding, shaving, splicing, and auto-trim operations:
//! `-extent`, `-border`, `-shave`, `-splice`, and `-trim`.

use image::{
    DynamicImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, RgbImage, Rgba, Rgba32FImage,
    RgbaImage,
};
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr,
    arg_parsers::{Color, FuzzDistance, Geometry, Gravity},
    error::MagickError,
    image::Image,
    wm_err,
};

// -----------------------------------------------------------------------------
// Shared canvas promotion & pixel copy helpers
// -----------------------------------------------------------------------------

fn color_is_chromatic(c: Color) -> bool {
    c.r != c.g || c.g != c.b
}

/// Promotes `image.pixels` when needed so `fill_color` (which may have transparency or chroma)
/// can be represented faithfully without losing bit depth.
fn ensure_compatible_with_color(image: &mut Image, fill: Color) {
    let need_alpha = fill.has_transparency();
    let need_rgb = color_is_chromatic(fill);
    if !need_alpha && !need_rgb {
        return;
    }

    let promoted = match &image.pixels {
        DynamicImage::ImageLuma8(_) => {
            if need_rgb && need_alpha {
                Some(DynamicImage::ImageRgba8(image.pixels.to_rgba8()))
            } else if need_rgb {
                Some(DynamicImage::ImageRgb8(image.pixels.to_rgb8()))
            } else {
                Some(DynamicImage::ImageLumaA8(image.pixels.to_luma_alpha8()))
            }
        }
        DynamicImage::ImageLumaA8(_) if need_rgb => {
            Some(DynamicImage::ImageRgba8(image.pixels.to_rgba8()))
        }
        DynamicImage::ImageRgb8(_) if need_alpha => {
            Some(DynamicImage::ImageRgba8(image.pixels.to_rgba8()))
        }
        DynamicImage::ImageLuma16(_) => {
            if need_rgb && need_alpha {
                Some(DynamicImage::ImageRgba16(image.pixels.to_rgba16()))
            } else if need_rgb {
                Some(DynamicImage::ImageRgb16(image.pixels.to_rgb16()))
            } else {
                Some(DynamicImage::ImageLumaA16(image.pixels.to_luma_alpha16()))
            }
        }
        DynamicImage::ImageLumaA16(_) if need_rgb => {
            Some(DynamicImage::ImageRgba16(image.pixels.to_rgba16()))
        }
        DynamicImage::ImageRgb16(_) if need_alpha => {
            Some(DynamicImage::ImageRgba16(image.pixels.to_rgba16()))
        }
        DynamicImage::ImageRgb32F(_) if need_alpha => {
            Some(DynamicImage::ImageRgba32F(image.pixels.to_rgba32f()))
        }
        _ => None,
    };

    if let Some(p) = promoted {
        image.pixels = p;
    }
}

/// Copies a rectangular region of `src` into a fresh `(dst_w, dst_h)` buffer filled with `fill`,
/// placing `src`'s top-left at `(ox, oy)` in the destination buffer.
fn blit_onto_canvas_generic<T: Copy + Send + Sync, const C: usize>(
    src: &[T],
    (src_w, src_h): (u32, u32),
    (dst_w, dst_h): (u32, u32),
    (ox, oy): (i64, i64),
    fill: [T; C],
) -> Vec<T> {
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let sw = src_w as usize;
    let sh = src_h as usize;

    let mut dst = vec![fill[0]; dw * dh * C];
    // Initialize every pixel with `fill` in parallel.
    dst.par_chunks_exact_mut(C).for_each(|px| px.copy_from_slice(&fill));

    // Compute overlapping copy span between [0, dst_w) and [ox, ox + src_w).
    let copy_x0 = ox.max(0);
    let copy_x1 = (ox + i64::from(src_w)).min(i64::from(dst_w));
    let copy_y0 = oy.max(0);
    let copy_y1 = (oy + i64::from(src_h)).min(i64::from(dst_h));

    if copy_x0 >= copy_x1 || copy_y0 >= copy_y1 || sw == 0 || sh == 0 {
        return dst;
    }

    let copy_w = (copy_x1 - copy_x0) as usize;
    let src_x0 = (copy_x0 - ox) as usize;
    let dst_x0 = copy_x0 as usize;
    let dst_row_stride = dw * C;
    let src_row_stride = sw * C;

    let y_start = copy_y0 as usize;
    let y_end = copy_y1 as usize;

    dst[y_start * dst_row_stride..y_end * dst_row_stride]
        .par_chunks_exact_mut(dst_row_stride)
        .enumerate()
        .for_each(|(row_i, dst_row)| {
            let dy = y_start + row_i;
            let sy = (dy as i64 - oy) as usize;
            let s_off = sy * src_row_stride + src_x0 * C;
            let d_off = dst_x0 * C;
            let len = copy_w * C;
            dst_row[d_off..d_off + len].copy_from_slice(&src[s_off..s_off + len]);
        });

    dst
}

fn place_on_canvas(
    image: &mut Image,
    dst_w: u32,
    dst_h: u32,
    ox: i64,
    oy: i64,
    fill: Color,
) -> Result<(), MagickError> {
    if dst_w == 0 || dst_h == 0 {
        return Err(wm_err!("canvas dimensions must be non-zero"));
    }

    ensure_compatible_with_color(image, fill);
    let c8 = fill.to_rgba8();
    let c16 = fill.to_rgba16();
    let cf = fill.to_rgba_f32();
    let luma8 = (0.2126 * f64::from(c8[0]) + 0.7152 * f64::from(c8[1]) + 0.0722 * f64::from(c8[2]))
        .round() as u8;
    let luma16 =
        (0.2126 * f64::from(c16[0]) + 0.7152 * f64::from(c16[1]) + 0.0722 * f64::from(c16[2]))
            .round() as u16;
    let alloc_err = || wm_err!("failed to allocate framed canvas buffer");

    let next = match &image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            let raw = blit_onto_canvas_generic(
                buf.as_raw(),
                (buf.width(), buf.height()),
                (dst_w, dst_h),
                (ox, oy),
                [luma8],
            );
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(dst_w, dst_h, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA8(buf) => {
            let raw = blit_onto_canvas_generic(
                buf.as_raw(),
                (buf.width(), buf.height()),
                (dst_w, dst_h),
                (ox, oy),
                [luma8, c8[3]],
            );
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(dst_w, dst_h, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb8(buf) => {
            let raw = blit_onto_canvas_generic(
                buf.as_raw(),
                (buf.width(), buf.height()),
                (dst_w, dst_h),
                (ox, oy),
                [c8[0], c8[1], c8[2]],
            );
            DynamicImage::ImageRgb8(RgbImage::from_raw(dst_w, dst_h, raw).ok_or_else(alloc_err)?)
        }
        DynamicImage::ImageRgba8(buf) => {
            let raw = blit_onto_canvas_generic(
                buf.as_raw(),
                (buf.width(), buf.height()),
                (dst_w, dst_h),
                (ox, oy),
                c8,
            );
            DynamicImage::ImageRgba8(RgbaImage::from_raw(dst_w, dst_h, raw).ok_or_else(alloc_err)?)
        }
        DynamicImage::ImageLuma16(buf) => {
            let raw = blit_onto_canvas_generic(
                buf.as_raw(),
                (buf.width(), buf.height()),
                (dst_w, dst_h),
                (ox, oy),
                [luma16],
            );
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(dst_w, dst_h, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA16(buf) => {
            let raw = blit_onto_canvas_generic(
                buf.as_raw(),
                (buf.width(), buf.height()),
                (dst_w, dst_h),
                (ox, oy),
                [luma16, c16[3]],
            );
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(dst_w, dst_h, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb16(buf) => {
            let raw = blit_onto_canvas_generic(
                buf.as_raw(),
                (buf.width(), buf.height()),
                (dst_w, dst_h),
                (ox, oy),
                [c16[0], c16[1], c16[2]],
            );
            DynamicImage::ImageRgb16(
                ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(dst_w, dst_h, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba16(buf) => {
            let raw = blit_onto_canvas_generic(
                buf.as_raw(),
                (buf.width(), buf.height()),
                (dst_w, dst_h),
                (ox, oy),
                c16,
            );
            DynamicImage::ImageRgba16(
                ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(dst_w, dst_h, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb32F(buf) => {
            let raw = blit_onto_canvas_generic(
                buf.as_raw(),
                (buf.width(), buf.height()),
                (dst_w, dst_h),
                (ox, oy),
                [cf[0], cf[1], cf[2]],
            );
            DynamicImage::ImageRgb32F(
                Rgb32FImage::from_raw(dst_w, dst_h, raw).ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba32F(buf) => {
            let raw = blit_onto_canvas_generic(
                buf.as_raw(),
                (buf.width(), buf.height()),
                (dst_w, dst_h),
                (ox, oy),
                cf,
            );
            DynamicImage::ImageRgba32F(
                Rgba32FImage::from_raw(dst_w, dst_h, raw).ok_or_else(alloc_err)?,
            )
        }
        _ => {
            let rgba = image.pixels.to_rgba8();
            let raw = blit_onto_canvas_generic(
                rgba.as_raw(),
                (rgba.width(), rgba.height()),
                (dst_w, dst_h),
                (ox, oy),
                c8,
            );
            DynamicImage::ImageRgba8(RgbaImage::from_raw(dst_w, dst_h, raw).ok_or_else(alloc_err)?)
        }
    };

    image.pixels = next;
    image.set_color_type_from_pixels();
    Ok(())
}

// -----------------------------------------------------------------------------
// -extent
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtentConfig {
    pub width: Option<f64>,
    pub height: Option<f64>,
    pub xoffset: i64,
    pub yoffset: i64,
    pub is_percent: bool,
    pub gravity: Gravity,
    pub background: Color,
}

impl ExtentConfig {
    /// Parses `<W>[x<H>][+X+Y][%]` (e.g. `800x800`, `1000x600+10-20`, `x500`, `120%x120%`).
    pub fn parse_arg(s: &str, gravity: Gravity, background: Color) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("extent requires geometry (e.g. 800x800)"));
        }
        let is_percent = trimmed.contains('%');
        let cleaned = trimmed.replace('%', "");
        let geom: Geometry = cleaned.parse()?;
        if geom.width.is_none() && geom.height.is_none() {
            return Err(ArgParseErr::with_msg("extent requires at least a width or height"));
        }
        if let Some(w) = geom.width
            && w <= 0.0
        {
            return Err(ArgParseErr::with_msg("extent width must be positive"));
        }
        if let Some(h) = geom.height
            && h <= 0.0
        {
            return Err(ArgParseErr::with_msg("extent height must be positive"));
        }

        Ok(Self {
            width: geom.width,
            height: geom.height,
            xoffset: geom.xoffset.unwrap_or(0.0).round() as i64,
            yoffset: geom.yoffset.unwrap_or(0.0).round() as i64,
            is_percent,
            gravity,
            background,
        })
    }
}

pub fn extent(image: &mut Image, config: &ExtentConfig) -> Result<(), MagickError> {
    let old_w = image.pixels.width();
    let old_h = image.pixels.height();

    let new_w = match config.width {
        Some(w) if config.is_percent => (f64::from(old_w) * w / 100.0).round().max(1.0) as u32,
        Some(w) => w.round().max(1.0) as u32,
        None => old_w,
    };
    let new_h = match config.height {
        Some(h) if config.is_percent => (f64::from(old_h) * h / 100.0).round().max(1.0) as u32,
        Some(h) => h.round().max(1.0) as u32,
        None => old_h,
    };

    // ImageMagick -extent +X+Y shifts the viewport by (+X, +Y), which moves the image by (-X, -Y).
    let (ox, oy) =
        config.gravity.resolve_offset(new_w, new_h, old_w, old_h, -config.xoffset, -config.yoffset);

    place_on_canvas(image, new_w, new_h, ox, oy, config.background)
}

// -----------------------------------------------------------------------------
// -border
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BorderConfig {
    pub width: f64,
    pub height: f64,
    pub is_percent: bool,
    pub color: Color,
}

fn parse_wh_pair(s: &str, op_name: &str) -> Result<(f64, f64, bool), ArgParseErr> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(ArgParseErr::with_msg(format!("{op_name} requires W[xH][%]")));
    }
    let is_percent = trimmed.contains('%');
    let body = trimmed.replace('%', "");
    let (w, h) =
        if let Some((w_str, h_str)) = body.split_once(['x', 'X']) {
            let w = if w_str.trim().is_empty() {
                0.0
            } else {
                w_str.trim().parse::<f64>().map_err(|_| {
                    ArgParseErr::with_msg(format!("invalid {op_name} width `{w_str}`"))
                })?
            };
            let h = if h_str.trim().is_empty() {
                0.0
            } else {
                h_str.trim().parse::<f64>().map_err(|_| {
                    ArgParseErr::with_msg(format!("invalid {op_name} height `{h_str}`"))
                })?
            };
            (w, h)
        } else {
            let v = body.trim().parse::<f64>().map_err(|_| {
                ArgParseErr::with_msg(format!("invalid {op_name} size `{trimmed}`"))
            })?;
            (v, v)
        };

    if !w.is_finite() || !h.is_finite() || w < 0.0 || h < 0.0 {
        return Err(ArgParseErr::with_msg(format!("{op_name} dimensions must be non-negative")));
    }
    Ok((w, h, is_percent))
}

impl BorderConfig {
    /// Parses `<W>[x<H>][%]` (e.g. `10`, `20x10`, `5%`).
    pub fn parse_arg(s: &str, color: Color) -> Result<Self, ArgParseErr> {
        let (width, height, is_percent) = parse_wh_pair(s, "border")?;
        Ok(Self { width, height, is_percent, color })
    }
}

pub fn border(image: &mut Image, config: &BorderConfig) -> Result<(), MagickError> {
    let old_w = image.pixels.width();
    let old_h = image.pixels.height();
    let bw = if config.is_percent {
        (f64::from(old_w) * config.width / 100.0).round() as u32
    } else {
        config.width.round() as u32
    };
    let bh = if config.is_percent {
        (f64::from(old_h) * config.height / 100.0).round() as u32
    } else {
        config.height.round() as u32
    };
    if bw == 0 && bh == 0 {
        return Ok(());
    }

    let new_w = old_w
        .checked_add(bw.saturating_mul(2))
        .ok_or_else(|| wm_err!("bordered width overflows u32"))?;
    let new_h = old_h
        .checked_add(bh.saturating_mul(2))
        .ok_or_else(|| wm_err!("bordered height overflows u32"))?;

    place_on_canvas(image, new_w, new_h, i64::from(bw), i64::from(bh), config.color)
}

// -----------------------------------------------------------------------------
// -shave
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShaveConfig {
    pub width: f64,
    pub height: f64,
    pub is_percent: bool,
}

impl ShaveConfig {
    /// Parses `<W>[x<H>][%]` (e.g. `10`, `20x10`, `5%`).
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let (width, height, is_percent) = parse_wh_pair(s, "shave")?;
        Ok(Self { width, height, is_percent })
    }
}

pub fn shave(image: &mut Image, config: &ShaveConfig) -> Result<(), MagickError> {
    let old_w = image.pixels.width();
    let old_h = image.pixels.height();
    let sw = if config.is_percent {
        (f64::from(old_w) * config.width / 100.0).round() as u32
    } else {
        config.width.round() as u32
    };
    let sh = if config.is_percent {
        (f64::from(old_h) * config.height / 100.0).round() as u32
    } else {
        config.height.round() as u32
    };
    if sw == 0 && sh == 0 {
        return Ok(());
    }
    if sw.saturating_mul(2) >= old_w || sh.saturating_mul(2) >= old_h {
        return Err(wm_err!(
            "shave geometry {}x{} removes entire {}x{} image",
            sw,
            sh,
            old_w,
            old_h
        ));
    }

    let new_w = old_w - 2 * sw;
    let new_h = old_h - 2 * sh;
    image.pixels =
        image.pixels.crop(image::math::Rect { x: sw, y: sh, width: new_w, height: new_h });
    Ok(())
}

// -----------------------------------------------------------------------------
// -splice
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpliceConfig {
    pub width: u32,
    pub height: u32,
    pub xoffset: i64,
    pub yoffset: i64,
    pub gravity: Gravity,
    pub background: Color,
}

impl SpliceConfig {
    /// Parses `<W>x<H>[+X+Y]` (e.g. `0x40`, `20x0`, `10x10+50+50`).
    pub fn parse_arg(s: &str, gravity: Gravity, background: Color) -> Result<Self, ArgParseErr> {
        let geom: Geometry = s.trim().parse()?;
        let width = geom.width.unwrap_or(0.0);
        let height = geom.height.unwrap_or(0.0);
        if width < 0.0 || height < 0.0 {
            return Err(ArgParseErr::with_msg("splice dimensions must be non-negative"));
        }
        Ok(Self {
            width: width.round() as u32,
            height: height.round() as u32,
            xoffset: geom.xoffset.unwrap_or(0.0).round() as i64,
            yoffset: geom.yoffset.unwrap_or(0.0).round() as i64,
            gravity,
            background,
        })
    }
}

fn splice_generic<T: Copy + Send + Sync, const C: usize>(
    src: &[T],
    (old_w, old_h): (u32, u32),
    (add_w, add_h): (u32, u32),
    (split_x, split_y): (u32, u32),
    fill: [T; C],
) -> Vec<T> {
    let new_w = (old_w + add_w) as usize;
    let new_h = (old_h + add_h) as usize;
    let sw = old_w as usize;
    let sx_split = split_x as usize;
    let sy_split = split_y as usize;
    let aw = add_w as usize;
    let ah = add_h as usize;

    let mut dst = vec![fill[0]; new_w * new_h * C];
    dst.par_chunks_exact_mut(C).for_each(|px| px.copy_from_slice(&fill));

    let dst_row_stride = new_w * C;
    let src_row_stride = sw * C;

    dst.par_chunks_exact_mut(dst_row_stride).enumerate().for_each(|(dy, dst_row)| {
        let sy = if dy < sy_split {
            dy
        } else if dy >= sy_split + ah {
            dy - ah
        } else {
            return;
        };
        if sy >= old_h as usize {
            return;
        }
        let src_row = &src[sy * src_row_stride..(sy + 1) * src_row_stride];
        // Left segment [0..sx_split)
        if sx_split > 0 {
            let len = sx_split * C;
            dst_row[..len].copy_from_slice(&src_row[..len]);
        }
        // Right segment [sx_split..sw) shifted right by `aw`
        if sx_split < sw {
            let right_w = sw - sx_split;
            let s_off = sx_split * C;
            let d_off = (sx_split + aw) * C;
            let len = right_w * C;
            dst_row[d_off..d_off + len].copy_from_slice(&src_row[s_off..s_off + len]);
        }
    });

    dst
}

pub fn splice(image: &mut Image, config: &SpliceConfig) -> Result<(), MagickError> {
    if config.width == 0 && config.height == 0 {
        return Ok(());
    }
    let old_w = image.pixels.width();
    let old_h = image.pixels.height();
    let new_w =
        old_w.checked_add(config.width).ok_or_else(|| wm_err!("spliced width overflows u32"))?;
    let new_h =
        old_h.checked_add(config.height).ok_or_else(|| wm_err!("spliced height overflows u32"))?;

    // Resolve insertion coordinate (split_x, split_y) in [0..=old_w] x [0..=old_h] from gravity.
    let split_x = match config.gravity {
        Gravity::NorthWest | Gravity::West | Gravity::SouthWest => {
            config.xoffset.clamp(0, i64::from(old_w)) as u32
        }
        Gravity::North | Gravity::Center | Gravity::South => {
            ((i64::from(old_w) / 2) + config.xoffset).clamp(0, i64::from(old_w)) as u32
        }
        Gravity::NorthEast | Gravity::East | Gravity::SouthEast => {
            (i64::from(old_w) - config.xoffset).clamp(0, i64::from(old_w)) as u32
        }
    };
    let split_y = match config.gravity {
        Gravity::NorthWest | Gravity::North | Gravity::NorthEast => {
            config.yoffset.clamp(0, i64::from(old_h)) as u32
        }
        Gravity::West | Gravity::Center | Gravity::East => {
            ((i64::from(old_h) / 2) + config.yoffset).clamp(0, i64::from(old_h)) as u32
        }
        Gravity::SouthWest | Gravity::South | Gravity::SouthEast => {
            (i64::from(old_h) - config.yoffset).clamp(0, i64::from(old_h)) as u32
        }
    };

    ensure_compatible_with_color(image, config.background);
    let c8 = config.background.to_rgba8();
    let c16 = config.background.to_rgba16();
    let cf = config.background.to_rgba_f32();
    let luma8 = (0.2126 * f64::from(c8[0]) + 0.7152 * f64::from(c8[1]) + 0.0722 * f64::from(c8[2]))
        .round() as u8;
    let luma16 =
        (0.2126 * f64::from(c16[0]) + 0.7152 * f64::from(c16[1]) + 0.0722 * f64::from(c16[2]))
            .round() as u16;
    let alloc_err = || wm_err!("failed to allocate spliced image buffer");

    let next = match &image.pixels {
        DynamicImage::ImageLuma8(buf) => DynamicImage::ImageLuma8(
            ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(
                new_w,
                new_h,
                splice_generic(
                    buf.as_raw(),
                    (old_w, old_h),
                    (config.width, config.height),
                    (split_x, split_y),
                    [luma8],
                ),
            )
            .ok_or_else(alloc_err)?,
        ),
        DynamicImage::ImageLumaA8(buf) => DynamicImage::ImageLumaA8(
            ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(
                new_w,
                new_h,
                splice_generic(
                    buf.as_raw(),
                    (old_w, old_h),
                    (config.width, config.height),
                    (split_x, split_y),
                    [luma8, c8[3]],
                ),
            )
            .ok_or_else(alloc_err)?,
        ),
        DynamicImage::ImageRgb8(buf) => DynamicImage::ImageRgb8(
            RgbImage::from_raw(
                new_w,
                new_h,
                splice_generic(
                    buf.as_raw(),
                    (old_w, old_h),
                    (config.width, config.height),
                    (split_x, split_y),
                    [c8[0], c8[1], c8[2]],
                ),
            )
            .ok_or_else(alloc_err)?,
        ),
        DynamicImage::ImageRgba8(buf) => DynamicImage::ImageRgba8(
            RgbaImage::from_raw(
                new_w,
                new_h,
                splice_generic(
                    buf.as_raw(),
                    (old_w, old_h),
                    (config.width, config.height),
                    (split_x, split_y),
                    c8,
                ),
            )
            .ok_or_else(alloc_err)?,
        ),
        DynamicImage::ImageLuma16(buf) => DynamicImage::ImageLuma16(
            ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(
                new_w,
                new_h,
                splice_generic(
                    buf.as_raw(),
                    (old_w, old_h),
                    (config.width, config.height),
                    (split_x, split_y),
                    [luma16],
                ),
            )
            .ok_or_else(alloc_err)?,
        ),
        DynamicImage::ImageLumaA16(buf) => DynamicImage::ImageLumaA16(
            ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(
                new_w,
                new_h,
                splice_generic(
                    buf.as_raw(),
                    (old_w, old_h),
                    (config.width, config.height),
                    (split_x, split_y),
                    [luma16, c16[3]],
                ),
            )
            .ok_or_else(alloc_err)?,
        ),
        DynamicImage::ImageRgb16(buf) => DynamicImage::ImageRgb16(
            ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(
                new_w,
                new_h,
                splice_generic(
                    buf.as_raw(),
                    (old_w, old_h),
                    (config.width, config.height),
                    (split_x, split_y),
                    [c16[0], c16[1], c16[2]],
                ),
            )
            .ok_or_else(alloc_err)?,
        ),
        DynamicImage::ImageRgba16(buf) => DynamicImage::ImageRgba16(
            ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(
                new_w,
                new_h,
                splice_generic(
                    buf.as_raw(),
                    (old_w, old_h),
                    (config.width, config.height),
                    (split_x, split_y),
                    c16,
                ),
            )
            .ok_or_else(alloc_err)?,
        ),
        DynamicImage::ImageRgb32F(buf) => DynamicImage::ImageRgb32F(
            Rgb32FImage::from_raw(
                new_w,
                new_h,
                splice_generic(
                    buf.as_raw(),
                    (old_w, old_h),
                    (config.width, config.height),
                    (split_x, split_y),
                    [cf[0], cf[1], cf[2]],
                ),
            )
            .ok_or_else(alloc_err)?,
        ),
        DynamicImage::ImageRgba32F(buf) => DynamicImage::ImageRgba32F(
            Rgba32FImage::from_raw(
                new_w,
                new_h,
                splice_generic(
                    buf.as_raw(),
                    (old_w, old_h),
                    (config.width, config.height),
                    (split_x, split_y),
                    cf,
                ),
            )
            .ok_or_else(alloc_err)?,
        ),
        _ => {
            let rgba = image.pixels.to_rgba8();
            DynamicImage::ImageRgba8(
                RgbaImage::from_raw(
                    new_w,
                    new_h,
                    splice_generic(
                        rgba.as_raw(),
                        (old_w, old_h),
                        (config.width, config.height),
                        (split_x, split_y),
                        c8,
                    ),
                )
                .ok_or_else(alloc_err)?,
            )
        }
    };

    image.pixels = next;
    image.set_color_type_from_pixels();
    Ok(())
}

// -----------------------------------------------------------------------------
// -trim (auto-crop uniform / fuzzy border edges)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TrimConfig {
    pub fuzz: FuzzDistance,
}

#[inline]
fn read_norm_rgba(pixels: &DynamicImage, x: u32, y: u32) -> [f64; 4] {
    match pixels {
        DynamicImage::ImageLuma8(b) => {
            let v = f64::from(b.get_pixel(x, y).0[0]) / 255.0;
            [v, v, v, 1.0]
        }
        DynamicImage::ImageLumaA8(b) => {
            let p = b.get_pixel(x, y).0;
            let v = f64::from(p[0]) / 255.0;
            [v, v, v, f64::from(p[1]) / 255.0]
        }
        DynamicImage::ImageRgb8(b) => {
            let p = b.get_pixel(x, y).0;
            [f64::from(p[0]) / 255.0, f64::from(p[1]) / 255.0, f64::from(p[2]) / 255.0, 1.0]
        }
        DynamicImage::ImageRgba8(b) => {
            let p = b.get_pixel(x, y).0;
            [
                f64::from(p[0]) / 255.0,
                f64::from(p[1]) / 255.0,
                f64::from(p[2]) / 255.0,
                f64::from(p[3]) / 255.0,
            ]
        }
        DynamicImage::ImageLuma16(b) => {
            let v = f64::from(b.get_pixel(x, y).0[0]) / 65535.0;
            [v, v, v, 1.0]
        }
        DynamicImage::ImageLumaA16(b) => {
            let p = b.get_pixel(x, y).0;
            let v = f64::from(p[0]) / 65535.0;
            [v, v, v, f64::from(p[1]) / 65535.0]
        }
        DynamicImage::ImageRgb16(b) => {
            let p = b.get_pixel(x, y).0;
            [f64::from(p[0]) / 65535.0, f64::from(p[1]) / 65535.0, f64::from(p[2]) / 65535.0, 1.0]
        }
        DynamicImage::ImageRgba16(b) => {
            let p = b.get_pixel(x, y).0;
            [
                f64::from(p[0]) / 65535.0,
                f64::from(p[1]) / 65535.0,
                f64::from(p[2]) / 65535.0,
                f64::from(p[3]) / 65535.0,
            ]
        }
        DynamicImage::ImageRgb32F(b) => {
            let p = b.get_pixel(x, y).0;
            [f64::from(p[0]), f64::from(p[1]), f64::from(p[2]), 1.0]
        }
        DynamicImage::ImageRgba32F(b) => {
            let p = b.get_pixel(x, y).0;
            [f64::from(p[0]), f64::from(p[1]), f64::from(p[2]), f64::from(p[3])]
        }
        _ => [0.0, 0.0, 0.0, 1.0],
    }
}

/// Automatically trims outer border rows/columns matching corner reference colors within `fuzz`.
pub fn trim(image: &mut Image, config: &TrimConfig) -> Result<(), MagickError> {
    let w = image.pixels.width();
    let h = image.pixels.height();
    if w <= 1 || h <= 1 {
        return Ok(());
    }

    let fuzz = config.fuzz;
    let top_left = read_norm_rgba(&image.pixels, 0, 0);
    let bottom_right = read_norm_rgba(&image.pixels, w - 1, h - 1);

    // Find top edge (first row that differs from top-left corner).
    let mut top = 0u32;
    while top < h
        && (0..w).all(|x| fuzz.matches_rgba(read_norm_rgba(&image.pixels, x, top), top_left))
    {
        top += 1;
    }

    // Entire image is uniform within fuzz: trim down to a safe 1x1 pixel.
    if top == h {
        image.pixels = image.pixels.crop(image::math::Rect { x: 0, y: 0, width: 1, height: 1 });
        return Ok(());
    }

    // Find bottom edge (last row that differs from bottom-right corner).
    let mut bottom = h - 1;
    while bottom > top
        && (0..w).all(|x| fuzz.matches_rgba(read_norm_rgba(&image.pixels, x, bottom), bottom_right))
    {
        bottom -= 1;
    }

    // Find left edge within [top..=bottom].
    let mut left = 0u32;
    while left < w
        && (top..=bottom)
            .all(|y| fuzz.matches_rgba(read_norm_rgba(&image.pixels, left, y), top_left))
    {
        left += 1;
    }
    if left == w {
        image.pixels = image.pixels.crop(image::math::Rect { x: 0, y: 0, width: 1, height: 1 });
        return Ok(());
    }

    // Find right edge within [top..=bottom].
    let mut right = w - 1;
    while right > left
        && (top..=bottom)
            .all(|y| fuzz.matches_rgba(read_norm_rgba(&image.pixels, right, y), bottom_right))
    {
        right -= 1;
    }

    let new_w = right - left + 1;
    let new_h = bottom - top + 1;
    if left == 0 && top == 0 && new_w == w && new_h == h {
        return Ok(());
    }
    image.pixels =
        image.pixels.crop(image::math::Rect { x: left, y: top, width: new_w, height: new_h });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::InputProperties;
    use image::ExtendedColorType;

    fn make_rgb(w: u32, h: u32, fill: [u8; 3]) -> Image {
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgb8(RgbImage::from_pixel(w, h, Rgb(fill))),
            properties: InputProperties {
                filename: "frame.png".into(),
                color_type: ExtendedColorType::Rgb8,
            },
            animation: Default::default(),
        }
    }

    #[test]
    fn extent_pads_centered_and_crops_when_smaller() {
        let mut img = make_rgb(10, 10, [255, 0, 0]);
        let pad = ExtentConfig::parse_arg("20x16", Gravity::Center, Color::WHITE).unwrap();
        extent(&mut img, &pad).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (20, 16));
        let rgb = img.pixels.as_rgb8().unwrap();
        // Outer corners are white background; center is red.
        assert_eq!(rgb.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(rgb.get_pixel(10, 8).0, [255, 0, 0]);

        // Extent smaller than image center-crops cleanly.
        let crop_ext = ExtentConfig::parse_arg("6x6", Gravity::Center, Color::BLACK).unwrap();
        extent(&mut img, &crop_ext).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (6, 6));
        assert_eq!(img.pixels.as_rgb8().unwrap().get_pixel(3, 3).0, [255, 0, 0]);
    }

    #[test]
    fn border_and_shave_round_trip() {
        let mut img = make_rgb(12, 8, [10, 20, 30]);
        let bcfg = BorderConfig::parse_arg("4x2", Color::from_rgba8(200, 0, 0, 255)).unwrap();
        border(&mut img, &bcfg).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (20, 12));
        assert_eq!(img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0, [200, 0, 0]);
        assert_eq!(img.pixels.as_rgb8().unwrap().get_pixel(4, 2).0, [10, 20, 30]);

        let scfg = ShaveConfig::parse_arg("4x2").unwrap();
        shave(&mut img, &scfg).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (12, 8));
        assert_eq!(img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0, [10, 20, 30]);
    }

    #[test]
    fn splice_adds_bottom_caption_bar() {
        let mut img = make_rgb(10, 10, [30, 60, 90]);
        let cfg = SpliceConfig::parse_arg("0x5", Gravity::South, Color::WHITE).unwrap();
        splice(&mut img, &cfg).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (10, 15));
        let rgb = img.pixels.as_rgb8().unwrap();
        assert_eq!(rgb.get_pixel(5, 0).0, [30, 60, 90]);
        assert_eq!(rgb.get_pixel(5, 14).0, [255, 255, 255]);
    }

    #[test]
    fn trim_removes_exact_and_fuzzy_borders() {
        let mut buf = RgbImage::from_pixel(20, 16, Rgb([250, 250, 250]));
        // Add slight JPEG-like noise in border (within 5% fuzz)
        buf.put_pixel(1, 1, Rgb([245, 248, 252]));
        // Put a dark 6x4 subject at (5..11, 4..8)
        for y in 4..8 {
            for x in 5..11 {
                buf.put_pixel(x, y, Rgb([20, 30, 40]));
            }
        }
        let mut img = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgb8(buf),
            properties: InputProperties {
                filename: "trim.png".into(),
                color_type: ExtendedColorType::Rgb8,
            },
            animation: Default::default(),
        };
        trim(&mut img, &TrimConfig { fuzz: FuzzDistance(0.05) }).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (6, 4));
        assert_eq!(img.pixels.as_rgb8().unwrap().get_pixel(0, 0).0, [20, 30, 40]);
    }

    #[test]
    fn trim_transparent_border() {
        let mut buf = RgbaImage::from_pixel(16, 16, Rgba([0, 0, 0, 0]));
        buf.put_pixel(0, 0, Rgba([255, 128, 0, 0])); // different RGB, still fully transparent
        for y in 3..7 {
            for x in 4..9 {
                buf.put_pixel(x, y, Rgba([100, 150, 200, 255]));
            }
        }
        let mut img = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgba8(buf),
            properties: InputProperties {
                filename: "trim_alpha.png".into(),
                color_type: ExtendedColorType::Rgba8,
            },
            animation: Default::default(),
        };
        trim(&mut img, &TrimConfig { fuzz: FuzzDistance(0.0) }).unwrap();
        assert_eq!((img.pixels.width(), img.pixels.height()), (5, 4));
    }
}
