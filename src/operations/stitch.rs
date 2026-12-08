//! Multi-image stitching (`-append`/`+append`, `-smush`/`+smush`), grid contact sheets
//! (`-montage`), and tile-splitting crop (`-crop WxH` without offsets).

use image::{DynamicImage, Rgba, RgbaImage};
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr,
    arg_parsers::{Color, CropGeometry, Filter, Gravity},
    error::MagickError,
    image::Image,
    operations::{
        pixel_format::{BitPrecision, from_rgba_f32_raw, to_rgba_f32_raw},
        resize::resize_to_exact,
    },
    wm_err,
};

// -----------------------------------------------------------------------------
// -append / +append and -smush / +smush
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AppendDirection {
    /// `-append` / `-smush`: top-to-bottom.
    Vertical,
    /// `+append` / `+smush`: left-to-right.
    Horizontal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppendConfig {
    pub direction: AppendDirection,
    /// Pixel spacing between images (0 for `-append`, positive = gap, negative = overlap).
    pub spacing: i32,
    pub gravity: Gravity,
    pub background: Color,
}

fn alpha_over_rgba8(dst: &mut [u8; 4], src: [u8; 4]) {
    let sa = f32::from(src[3]) / 255.0;
    if sa >= 1.0 {
        *dst = src;
        return;
    }
    if sa <= 0.0 {
        return;
    }
    let da = f32::from(dst[3]) / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        *dst = [0, 0, 0, 0];
        return;
    }
    let inv = 1.0 / out_a;
    for c in 0..3 {
        let s = f32::from(src[c]) / 255.0;
        let d = f32::from(dst[c]) / 255.0;
        dst[c] = (((s * sa + d * da * (1.0 - sa)) * inv).clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    dst[3] = (out_a.clamp(0.0, 1.0) * 255.0).round() as u8;
}

/// Blits `src` onto `canvas` at `(ox, oy)` using alpha-over blending (so negative smush overlaps
/// and transparent images blend smoothly over `-background`).
fn blit_over(canvas: &mut RgbaImage, src: &RgbaImage, ox: i64, oy: i64) {
    let (cw, ch) = canvas.dimensions();
    let (sw, sh) = src.dimensions();
    let x0 = ox.max(0);
    let x1 = (ox + i64::from(sw)).min(i64::from(cw));
    let y0 = oy.max(0);
    let y1 = (oy + i64::from(sh)).min(i64::from(ch));
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let row_stride = (cw as usize) * 4;
    let ys = y0 as usize;
    let ye = y1 as usize;
    canvas.as_mut()[ys * row_stride..ye * row_stride]
        .par_chunks_exact_mut(row_stride)
        .enumerate()
        .for_each(|(ri, row)| {
            let y = ys + ri;
            let sy = (y as i64 - oy) as u32;
            for x in x0..x1 {
                let sx = (x - ox) as u32;
                let di = (x as usize) * 4;
                let mut d_px = [row[di], row[di + 1], row[di + 2], row[di + 3]];
                alpha_over_rgba8(&mut d_px, src.get_pixel(sx, sy).0);
                row[di..di + 4].copy_from_slice(&d_px);
            }
        });
}

fn has_transparency(buf: &RgbaImage) -> bool {
    buf.as_raw().as_chunks::<4>().0.iter().any(|px| px[3] < 255)
}

fn has_transparency_f32(raw: &[f32]) -> bool {
    raw.as_chunks::<4>().0.iter().any(|px| px[3] < 1.0 - 1e-6)
}

#[inline]
fn alpha_over_f32(dst: &mut [f32], src: &[f32]) {
    let sa = src[3];
    if sa <= 0.0 {
        return;
    }
    if sa >= 1.0 {
        dst.copy_from_slice(src);
        return;
    }
    let da = dst[3];
    let oa = sa + da * (1.0 - sa);
    if oa <= 1e-6 {
        dst.copy_from_slice(&[0.0, 0.0, 0.0, 0.0]);
        return;
    }
    for c in 0..3 {
        dst[c] = (src[c] * sa + dst[c] * da * (1.0 - sa)) / oa;
    }
    dst[3] = oa.clamp(0.0, 1.0);
}

fn blit_over_f32(
    canvas: &mut [f32],
    canvas_dims: (u32, u32),
    src: &[f32],
    src_dims: (u32, u32),
    offset: (i64, i64),
) {
    let (cw, ch) = canvas_dims;
    let (sw, sh) = src_dims;
    let (ox, oy) = offset;
    let y0 = oy.max(0) as u32;
    let y1 = (oy + i64::from(sh)).clamp(0, i64::from(ch)) as u32;
    let x0 = ox.max(0) as u32;
    let x1 = (ox + i64::from(sw)).clamp(0, i64::from(cw)) as u32;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let row_stride = (cw as usize) * 4;
    let src_stride = (sw as usize) * 4;
    let start = (y0 as usize) * row_stride;
    let end = (y1 as usize) * row_stride;

    canvas[start..end].par_chunks_exact_mut(row_stride).enumerate().for_each(|(r, dst_row)| {
        let y = y0 + r as u32;
        let sy = (i64::from(y) - oy) as usize;
        for x in x0..x1 {
            let sx = (i64::from(x) - ox) as usize;
            let di = (x as usize) * 4;
            let si = sy * src_stride + sx * 4;
            alpha_over_f32(&mut dst_row[di..di + 4], &src[si..si + 4]);
        }
    });
}

pub fn append(sequence: &mut Vec<Image>, config: &AppendConfig) -> Result<(), MagickError> {
    if sequence.is_empty() {
        return Err(wm_err!("append/smush requires at least 1 image on the stack"));
    }
    if sequence.len() == 1 {
        return Ok(());
    }

    let layers = std::mem::take(sequence);
    let precision = BitPrecision::max_of(&layers);
    let spacing = i64::from(config.spacing);

    let (canvas_w, canvas_h, offsets): (u32, u32, Vec<(i64, i64)>) = match config.direction {
        AppendDirection::Vertical => {
            let max_w = layers.iter().map(|b| b.pixels.width()).max().unwrap_or(1).max(1);
            let mut y_cursor = 0i64;
            let mut min_y = 0i64;
            let mut max_y = 0i64;
            let mut raw_offs = Vec::with_capacity(layers.len());
            for (idx, b) in layers.iter().enumerate() {
                if idx > 0 {
                    y_cursor += spacing;
                }
                let (bw, bh) = (b.pixels.width(), b.pixels.height());
                let (x, _) = config.gravity.resolve_offset(max_w, bh, bw, bh, 0, 0);
                raw_offs.push((x, y_cursor));
                min_y = min_y.min(y_cursor);
                max_y = max_y.max(y_cursor + i64::from(bh));
                y_cursor += i64::from(bh);
            }
            let total_h = (max_y - min_y).max(1);
            let total_h_u32 =
                u32::try_from(total_h).map_err(|_| wm_err!("appended height overflows u32"))?;
            let shifted = raw_offs.into_iter().map(|(x, y)| (x, y - min_y)).collect();
            (max_w, total_h_u32, shifted)
        }
        AppendDirection::Horizontal => {
            let max_h = layers.iter().map(|b| b.pixels.height()).max().unwrap_or(1).max(1);
            let mut x_cursor = 0i64;
            let mut min_x = 0i64;
            let mut max_x = 0i64;
            let mut raw_offs = Vec::with_capacity(layers.len());
            for (idx, b) in layers.iter().enumerate() {
                if idx > 0 {
                    x_cursor += spacing;
                }
                let (bw, bh) = (b.pixels.width(), b.pixels.height());
                let (_, y) = config.gravity.resolve_offset(bw, max_h, bw, bh, 0, 0);
                raw_offs.push((x_cursor, y));
                min_x = min_x.min(x_cursor);
                max_x = max_x.max(x_cursor + i64::from(bw));
                x_cursor += i64::from(bw);
            }
            let total_w = (max_x - min_x).max(1);
            let total_w_u32 =
                u32::try_from(total_w).map_err(|_| wm_err!("appended width overflows u32"))?;
            let shifted = raw_offs.into_iter().map(|(x, y)| (x - min_x, y)).collect();
            (total_w_u32, max_h, shifted)
        }
    };

    if precision != BitPrecision::U8 {
        let bg_f = config.background.to_rgba_f32();
        let mut canvas = vec![0.0f32; (canvas_w as usize) * (canvas_h as usize) * 4];
        canvas.par_chunks_exact_mut(4).for_each(|px| px.copy_from_slice(&bg_f));
        for (layer, (ox, oy)) in layers.iter().zip(offsets) {
            let src = to_rgba_f32_raw(&layer.pixels);
            blit_over_f32(
                &mut canvas,
                (canvas_w, canvas_h),
                &src,
                (layer.pixels.width(), layer.pixels.height()),
                (ox, oy),
            );
        }
        let strip_alpha = !config.background.has_transparency() && !has_transparency_f32(&canvas);
        let mut base = layers.into_iter().next().ok_or_else(|| wm_err!("empty sequence"))?;
        base.pixels = from_rgba_f32_raw(&canvas, canvas_w, canvas_h, precision, strip_alpha)
            .ok_or_else(|| wm_err!("failed to allocate appended output buffer"))?;
        base.set_color_type_from_pixels();
        sequence.push(base);
        return Ok(());
    }

    let rgbas: Vec<RgbaImage> = layers.iter().map(|i| i.pixels.to_rgba8()).collect();
    let mut canvas = RgbaImage::from_pixel(canvas_w, canvas_h, Rgba(config.background.to_rgba8()));
    for (img_buf, (ox, oy)) in rgbas.iter().zip(offsets) {
        blit_over(&mut canvas, img_buf, ox, oy);
    }

    let mut base = layers.into_iter().next().ok_or_else(|| wm_err!("empty sequence"))?;
    if !config.background.has_transparency() && !has_transparency(&canvas) {
        base.pixels = DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(canvas).to_rgb8());
    } else {
        base.pixels = DynamicImage::ImageRgba8(canvas);
    }
    base.set_color_type_from_pixels();
    sequence.push(base);
    Ok(())
}

// -----------------------------------------------------------------------------
// -montage (grid contact sheet)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MontageConfig {
    /// Columns in grid (`None` = auto square `ceil(sqrt(n))`).
    pub cols: Option<u32>,
    /// Rows in grid (`None` = computed from `cols` and image count).
    pub rows: Option<u32>,
    /// Horizontal & vertical gap between cells and outer margin, in pixels.
    pub gap_x: u32,
    pub gap_y: u32,
    /// Optional fixed cell size (images are scaled down/fitted preserving aspect ratio).
    pub cell_w: Option<u32>,
    pub cell_h: Option<u32>,
    pub gravity: Gravity,
    pub background: Color,
}

impl MontageConfig {
    /// Parses `'default'` or comma-separated options:
    /// `tile=<cols>x<rows>`, `spacing=<px | WxH>`, `cell=<WxH>`.
    /// Example: `'default'`, `'tile=4x,spacing=8'`, `'tile=3x2,cell=200x150,spacing=12'`.
    pub fn parse_arg(s: &str, gravity: Gravity, background: Color) -> Result<Self, ArgParseErr> {
        let mut cfg = Self {
            cols: None,
            rows: None,
            gap_x: 8,
            gap_y: 8,
            cell_w: None,
            cell_h: None,
            gravity,
            background,
        };
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
            return Ok(cfg);
        }

        for token in trimmed.split(',') {
            let tok = token.trim();
            if tok.is_empty() {
                continue;
            }
            let Some((k, v)) = tok.split_once('=') else {
                return Err(ArgParseErr::with_msg(format!(
                    "montage expects 'default' or key=value pairs (tile=, spacing=, cell=), got `{tok}`"
                )));
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "tile" | "grid" => {
                    if let Some((cs, rs)) = val.split_once(['x', 'X']) {
                        if !cs.trim().is_empty() {
                            let c: u32 = cs.trim().parse().map_err(|_| {
                                ArgParseErr::with_msg(format!("invalid montage columns `{cs}`"))
                            })?;
                            if c == 0 {
                                return Err(ArgParseErr::with_msg("montage columns must be >= 1"));
                            }
                            cfg.cols = Some(c);
                        }
                        if !rs.trim().is_empty() {
                            let r: u32 = rs.trim().parse().map_err(|_| {
                                ArgParseErr::with_msg(format!("invalid montage rows `{rs}`"))
                            })?;
                            if r == 0 {
                                return Err(ArgParseErr::with_msg("montage rows must be >= 1"));
                            }
                            cfg.rows = Some(r);
                        }
                    } else {
                        let c: u32 = val.parse().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid montage tile `{val}`"))
                        })?;
                        if c == 0 {
                            return Err(ArgParseErr::with_msg("montage columns must be >= 1"));
                        }
                        cfg.cols = Some(c);
                    }
                }
                "spacing" | "gap" => {
                    if let Some((gx, gy)) = val.split_once(['x', 'X']) {
                        cfg.gap_x = gx.trim().parse().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid montage gap_x `{gx}`"))
                        })?;
                        cfg.gap_y = gy.trim().parse().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid montage gap_y `{gy}`"))
                        })?;
                    } else {
                        let g: u32 = val.parse().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid montage spacing `{val}`"))
                        })?;
                        cfg.gap_x = g;
                        cfg.gap_y = g;
                    }
                }
                "cell" | "size" => {
                    let (ws, hs) = val.split_once(['x', 'X']).ok_or_else(|| {
                        ArgParseErr::with_msg("montage cell must be WxH (e.g. cell=200x150)")
                    })?;
                    let w: u32 = ws.trim().parse().map_err(|_| {
                        ArgParseErr::with_msg(format!("invalid montage cell width `{ws}`"))
                    })?;
                    let h: u32 = hs.trim().parse().map_err(|_| {
                        ArgParseErr::with_msg(format!("invalid montage cell height `{hs}`"))
                    })?;
                    if w == 0 || h == 0 {
                        return Err(ArgParseErr::with_msg("montage cell dimensions must be >= 1"));
                    }
                    cfg.cell_w = Some(w);
                    cfg.cell_h = Some(h);
                }
                _ => {
                    return Err(ArgParseErr::with_msg(format!(
                        "unknown montage option `{key}` (expected: tile, spacing, cell)"
                    )));
                }
            }
        }
        Ok(cfg)
    }
}

pub fn montage(sequence: &mut Vec<Image>, config: &MontageConfig) -> Result<(), MagickError> {
    if sequence.is_empty() {
        return Err(wm_err!("-montage requires at least 1 image on the stack"));
    }

    let layers = std::mem::take(sequence);
    let n = layers.len() as u32;

    let (cols, rows) = match (config.cols, config.rows) {
        (Some(c), Some(r)) => (c, r),
        (Some(c), None) => (c, n.div_ceil(c).max(1)),
        (None, Some(r)) => (n.div_ceil(r).max(1), r),
        (None, None) => {
            let c = (f64::from(n)).sqrt().ceil().max(1.0) as u32;
            (c, n.div_ceil(c).max(1))
        }
    };

    let cell_w = config
        .cell_w
        .unwrap_or_else(|| layers.iter().map(|i| i.pixels.width()).max().unwrap_or(1).max(1));
    let cell_h = config
        .cell_h
        .unwrap_or_else(|| layers.iter().map(|i| i.pixels.height()).max().unwrap_or(1).max(1));

    let total_w = cols
        .checked_mul(cell_w)
        .and_then(|v| v.checked_add((cols + 1).saturating_mul(config.gap_x)))
        .ok_or_else(|| wm_err!("montage width overflows u32"))?;
    let total_h = rows
        .checked_mul(cell_h)
        .and_then(|v| v.checked_add((rows + 1).saturating_mul(config.gap_y)))
        .ok_or_else(|| wm_err!("montage height overflows u32"))?;

    let precision = BitPrecision::max_of(&layers);
    let capacity = (cols as usize).saturating_mul(rows as usize);

    if precision != BitPrecision::U8 {
        let bg_f = config.background.to_rgba_f32();
        let mut canvas = vec![0.0f32; (total_w as usize) * (total_h as usize) * 4];
        canvas.par_chunks_exact_mut(4).for_each(|px| px.copy_from_slice(&bg_f));

        for (idx, img) in layers.iter().take(capacity).enumerate() {
            let col = (idx as u32) % cols;
            let row = (idx as u32) / cols;

            let mut tile = img.pixels.clone();
            if (config.cell_w.is_some() || config.cell_h.is_some())
                && (tile.width() != cell_w || tile.height() != cell_h)
            {
                let scale = (f64::from(cell_w) / f64::from(tile.width().max(1)))
                    .min(f64::from(cell_h) / f64::from(tile.height().max(1)));
                let tw = (f64::from(tile.width()) * scale).round().max(1.0) as u32;
                let th = (f64::from(tile.height()) * scale).round().max(1.0) as u32;
                resize_to_exact(&mut tile, tw, th, Some(Filter::Catrom))?;
            }

            let cell_x =
                i64::from(config.gap_x) + i64::from(col) * i64::from(cell_w + config.gap_x);
            let cell_y =
                i64::from(config.gap_y) + i64::from(row) * i64::from(cell_h + config.gap_y);
            let (dx, dy) =
                config.gravity.resolve_offset(cell_w, cell_h, tile.width(), tile.height(), 0, 0);
            let src = to_rgba_f32_raw(&tile);
            blit_over_f32(
                &mut canvas,
                (total_w, total_h),
                &src,
                (tile.width(), tile.height()),
                (cell_x + dx, cell_y + dy),
            );
        }

        let strip_alpha = !config.background.has_transparency() && !has_transparency_f32(&canvas);
        let mut base = layers.into_iter().next().ok_or_else(|| wm_err!("empty sequence"))?;
        base.pixels = from_rgba_f32_raw(&canvas, total_w, total_h, precision, strip_alpha)
            .ok_or_else(|| wm_err!("failed to allocate montage output buffer"))?;
        base.set_color_type_from_pixels();
        sequence.push(base);
        return Ok(());
    }

    let mut canvas = RgbaImage::from_pixel(total_w, total_h, Rgba(config.background.to_rgba8()));

    for (idx, img) in layers.iter().take(capacity).enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;

        let mut rgba = img.pixels.to_rgba8();
        if (config.cell_w.is_some() || config.cell_h.is_some())
            && (rgba.width() != cell_w || rgba.height() != cell_h)
        {
            let scale = (f64::from(cell_w) / f64::from(rgba.width().max(1)))
                .min(f64::from(cell_h) / f64::from(rgba.height().max(1)));
            let tw = (f64::from(rgba.width()) * scale).round().max(1.0) as u32;
            let th = (f64::from(rgba.height()) * scale).round().max(1.0) as u32;
            rgba = image::imageops::resize(&rgba, tw, th, image::imageops::FilterType::CatmullRom);
        }

        let cell_x = i64::from(config.gap_x) + i64::from(col) * i64::from(cell_w + config.gap_x);
        let cell_y = i64::from(config.gap_y) + i64::from(row) * i64::from(cell_h + config.gap_y);
        let (dx, dy) =
            config.gravity.resolve_offset(cell_w, cell_h, rgba.width(), rgba.height(), 0, 0);
        blit_over(&mut canvas, &rgba, cell_x + dx, cell_y + dy);
    }

    let mut base = layers.into_iter().next().ok_or_else(|| wm_err!("empty sequence"))?;
    if !config.background.has_transparency() && !has_transparency(&canvas) {
        base.pixels = DynamicImage::ImageRgb8(DynamicImage::ImageRgba8(canvas).to_rgb8());
    } else {
        base.pixels = DynamicImage::ImageRgba8(canvas);
    }
    base.set_color_type_from_pixels();
    sequence.push(base);
    Ok(())
}

// -----------------------------------------------------------------------------
// Tile-splitting -crop WxH (no offset)
// -----------------------------------------------------------------------------

/// Slices each image in `sequence` into a grid of tiles of size `geom.area.(width, height)`
/// (or percentage of image dimensions when `geom.percentage_mode` is true).
pub fn tile_crop(sequence: &mut Vec<Image>, geom: &CropGeometry) -> Result<(), MagickError> {
    if sequence.is_empty() {
        return Err(wm_err!("-crop requires at least 1 image on the stack"));
    }

    let inputs = std::mem::take(sequence);
    let mut tiles = Vec::new();

    for img in inputs {
        let w = img.pixels.width();
        let h = img.pixels.height();
        if w == 0 || h == 0 {
            continue;
        }

        let tile_w = match geom.area.width {
            Some(tw) if geom.percentage_mode => {
                ((f64::from(w) * f64::from(tw) / 100.0).round() as u32).max(1)
            }
            Some(tw) if tw > 0 => tw,
            _ => w,
        };
        let tile_h = match geom.area.height {
            Some(th) if geom.percentage_mode => {
                ((f64::from(h) * f64::from(th) / 100.0).round() as u32).max(1)
            }
            Some(th) if th > 0 => th,
            _ => h,
        };

        let mut y = 0u32;
        while y < h {
            let ch = (h - y).min(tile_h);
            let mut x = 0u32;
            while x < w {
                let cw = (w - x).min(tile_w);
                let mut tile = img.clone();
                tile.pixels = img.pixels.crop(image::math::Rect { x, y, width: cw, height: ch });
                tiles.push(tile);
                x += tile_w;
            }
            y += tile_h;
        }
    }

    *sequence = tiles;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, InputProperties};
    use image::ExtendedColorType;

    fn make_solid(w: u32, h: u32, rgba: [u8; 4]) -> Image {
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgba8(RgbaImage::from_pixel(w, h, Rgba(rgba))),
            properties: InputProperties {
                filename: "s.png".into(),
                color_type: ExtendedColorType::Rgba8,
            },
            animation: FrameMeta::default(),
        }
    }

    #[test]
    fn append_horizontal_vertical_and_smush() {
        let mut seq =
            vec![make_solid(10, 8, [255, 0, 0, 255]), make_solid(6, 12, [0, 0, 255, 255])];
        append(
            &mut seq,
            &AppendConfig {
                direction: AppendDirection::Horizontal,
                spacing: 4,
                gravity: Gravity::Center,
                background: Color::WHITE,
            },
        )
        .unwrap();
        assert_eq!(seq.len(), 1);
        assert_eq!((seq[0].pixels.width(), seq[0].pixels.height()), (20, 12));
        let rgb = seq[0].pixels.as_rgb8().unwrap();
        // Gap at x=10..14 is white
        assert_eq!(rgb.get_pixel(11, 6).0, [255, 255, 255]);
        // First image centered vertically -> top row (y=0) at x=0 is white, y=6 is red
        assert_eq!(rgb.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(rgb.get_pixel(0, 6).0, [255, 0, 0]);
        // Second image at x=14..20 is blue
        assert_eq!(rgb.get_pixel(15, 0).0, [0, 0, 255]);
    }

    #[test]
    fn montage_packs_grid_with_spacing() {
        let mut seq = vec![
            make_solid(10, 10, [255, 0, 0, 255]),
            make_solid(10, 10, [0, 255, 0, 255]),
            make_solid(10, 10, [0, 0, 255, 255]),
            make_solid(10, 10, [255, 255, 0, 255]),
        ];
        let cfg =
            MontageConfig::parse_arg("tile=2x2,spacing=4", Gravity::Center, Color::BLACK).unwrap();
        montage(&mut seq, &cfg).unwrap();
        assert_eq!(seq.len(), 1);
        // 2*10 + 3*4 = 32x32
        assert_eq!((seq[0].pixels.width(), seq[0].pixels.height()), (32, 32));
        let rgb = seq[0].pixels.as_rgb8().unwrap();
        assert_eq!(rgb.get_pixel(0, 0).0, [0, 0, 0]);
        assert_eq!(rgb.get_pixel(5, 5).0, [255, 0, 0]);
        assert_eq!(rgb.get_pixel(20, 5).0, [0, 255, 0]);
        assert_eq!(rgb.get_pixel(5, 20).0, [0, 0, 255]);
        assert_eq!(rgb.get_pixel(20, 20).0, [255, 255, 0]);
    }

    #[test]
    fn tile_crop_splits_into_grid_with_remainders() {
        let mut seq = vec![make_solid(25, 16, [100, 150, 200, 255])];
        let geom = CropGeometry::try_from(std::ffi::OsStr::new("10x10")).unwrap();
        assert!(geom.slice_into_many);
        tile_crop(&mut seq, &geom).unwrap();
        // 3 columns (10, 10, 5) x 2 rows (10, 6) = 6 tiles
        assert_eq!(seq.len(), 6);
        assert_eq!((seq[0].pixels.width(), seq[0].pixels.height()), (10, 10));
        assert_eq!((seq[2].pixels.width(), seq[2].pixels.height()), (5, 10));
        assert_eq!((seq[5].pixels.width(), seq[5].pixels.height()), (5, 6));
    }
}
