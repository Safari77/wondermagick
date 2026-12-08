//! Perspective / quadrilateral dewarp and projective homography (`-perspective`).
//!
//! Supports:
//! - 4-corner quad-to-rectangle rectification: `x0,y0,x1,y1,x2,y2,x3,y3` (TL, TR, BR, BL; px or `%`)
//! - 4-point-to-4-point ImageMagick-style homography: 16 coordinates (`sx0,sy0,dx0,dy0,...`)
//! - Automatic page-quad detection & dewarp: `auto[,margin=px]`

use image::{
    DynamicImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, RgbImage, Rgba, Rgba32FImage,
    RgbaImage,
};
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr, arg_parsers::Color, error::MagickError, image::Image,
    operations::resize::resize_to_exact, wm_err,
};

/// Pixel interpolation filter for `-perspective`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PerspectiveInterp {
    /// Catmull-Rom bicubic interpolation (default; sharp text edges without ringing).
    #[default]
    Bicubic,
    /// Bilinear interpolation.
    Bilinear,
    /// Nearest-neighbor sampling.
    Nearest,
}

impl PerspectiveInterp {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bicubic" | "cubic" | "catrom" => Ok(Self::Bicubic),
            "bilinear" | "linear" => Ok(Self::Bilinear),
            "nearest" | "point" => Ok(Self::Nearest),
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported perspective interpolation `{other}` (expected: bicubic, bilinear, nearest)"
            ))),
        }
    }
}

/// A 1D coordinate specified either in pixels or as a percentage of the corresponding image axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Coord {
    Pixels(f64),
    Percent(f64),
}

impl Coord {
    fn parse(s: &str) -> Result<Self, ArgParseErr> {
        let s = s.trim();
        if let Some(pct) = s.strip_suffix('%') {
            let v = pct.trim().parse::<f64>().map_err(|_| {
                ArgParseErr::with_msg(format!("invalid percentage coordinate `{s}`"))
            })?;
            if !v.is_finite() {
                return Err(ArgParseErr::with_msg("perspective coordinate must be finite"));
            }
            Ok(Self::Percent(v))
        } else {
            let v = s
                .parse::<f64>()
                .map_err(|_| ArgParseErr::with_msg(format!("invalid coordinate `{s}`")))?;
            if !v.is_finite() {
                return Err(ArgParseErr::with_msg("perspective coordinate must be finite"));
            }
            Ok(Self::Pixels(v))
        }
    }

    #[inline]
    fn resolve(self, extent: u32) -> f64 {
        match self {
            Self::Pixels(px) => px,
            Self::Percent(pct) => f64::from(extent) * (pct / 100.0),
        }
    }
}

/// Perspective transformation mode.
#[derive(Debug, Clone, PartialEq)]
pub enum PerspectiveMode {
    /// Rectify 4 source corners `[TL, TR, BR, BL]` into a rectangular page.
    Quad([(Coord, Coord); 4]),
    /// General 4-point-to-4-point projective transform: `[(src, dst); 4]`.
    ControlPoints([((Coord, Coord), (Coord, Coord)); 4]),
    /// Automatically detect a bright document quadrilateral against a contrasting desk/background.
    Auto { margin: f64 },
}

/// Configuration for `-perspective`.
#[derive(Debug, Clone, PartialEq)]
pub struct PerspectiveConfig {
    pub mode: PerspectiveMode,
    /// Optional explicit output canvas dimensions `(width, height)`.
    pub output_size: Option<(u32, u32)>,
    pub interp: PerspectiveInterp,
    /// Background color used for out-of-bounds samples (populated from `-background`).
    pub background: Color,
}

impl PerspectiveConfig {
    /// Parses `-perspective <auto | 8 coords (TL,TR,BR,BL) | 16 coords (src->dst pairs)>[,size=WxH][,interp=...][,margin=px]`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "perspective requires `auto`, 8 quad coordinates (TL,TR,BR,BL), or 16 control-point coordinates",
            ));
        }

        let mut is_auto = false;
        let mut margin = 0.0f64;
        let mut output_size: Option<(u32, u32)> = None;
        let mut interp = PerspectiveInterp::Bicubic;
        let mut coords: Vec<Coord> = Vec::new();

        for token in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            if let Some((key, val)) = token.split_once('=') {
                let key = key.trim().to_ascii_lowercase();
                let val = val.trim();
                match key.as_str() {
                    "size" | "output" => {
                        let (w_s, h_s) = val
                            .split_once('x')
                            .or_else(|| val.split_once('X'))
                            .ok_or_else(|| {
                                ArgParseErr::with_msg(format!(
                                    "invalid perspective size `{val}` (expected WxH)"
                                ))
                            })?;
                        let w = w_s.trim().parse::<u32>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid perspective width `{w_s}`"))
                        })?;
                        let h = h_s.trim().parse::<u32>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid perspective height `{h_s}`"))
                        })?;
                        if w == 0 || h == 0 {
                            return Err(ArgParseErr::with_msg(
                                "perspective output size must be positive",
                            ));
                        }
                        output_size = Some((w, h));
                    }
                    "interp" | "interpolation" | "filter" => {
                        interp = PerspectiveInterp::parse(val)?;
                    }
                    "margin" | "pad" => {
                        let m = val.parse::<f64>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid perspective margin `{val}`"))
                        })?;
                        if !m.is_finite() {
                            return Err(ArgParseErr::with_msg("perspective margin must be finite"));
                        }
                        margin = m;
                    }
                    other => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown perspective option `{other}` (expected: size, interp, margin)"
                        )));
                    }
                }
            } else if token.eq_ignore_ascii_case("auto") {
                is_auto = true;
            } else {
                // Support space-separated coordinates inside comma groups as well
                for sub in token.split_whitespace() {
                    coords.push(Coord::parse(sub)?);
                }
            }
        }

        let mode = if is_auto {
            if !coords.is_empty() {
                return Err(ArgParseErr::with_msg(
                    "perspective `auto` cannot be combined with explicit coordinates",
                ));
            }
            PerspectiveMode::Auto { margin }
        } else {
            match coords.len() {
                8 => PerspectiveMode::Quad([
                    (coords[0], coords[1]),
                    (coords[2], coords[3]),
                    (coords[4], coords[5]),
                    (coords[6], coords[7]),
                ]),
                16 => PerspectiveMode::ControlPoints([
                    ((coords[0], coords[1]), (coords[2], coords[3])),
                    ((coords[4], coords[5]), (coords[6], coords[7])),
                    ((coords[8], coords[9]), (coords[10], coords[11])),
                    ((coords[12], coords[13]), (coords[14], coords[15])),
                ]),
                n => {
                    return Err(ArgParseErr::with_msg(format!(
                        "perspective expects `auto`, 8 coordinates (quad TL,TR,BR,BL), or 16 coordinates (4 src->dst pairs); got {n}"
                    )));
                }
            }
        };

        Ok(Self { mode, output_size, interp, background: Color::WHITE })
    }
}

/// Applies perspective dewarp / projective homography to `image`.
pub fn perspective(image: &mut Image, config: &PerspectiveConfig) -> Result<(), MagickError> {
    let src_w = image.pixels.width();
    let src_h = image.pixels.height();
    if src_w == 0 || src_h == 0 {
        return Ok(());
    }

    let (src_pts, dst_pts, dst_w, dst_h) = match &config.mode {
        PerspectiveMode::Quad(quad) => {
            let s = [
                (quad[0].0.resolve(src_w), quad[0].1.resolve(src_h)),
                (quad[1].0.resolve(src_w), quad[1].1.resolve(src_h)),
                (quad[2].0.resolve(src_w), quad[2].1.resolve(src_h)),
                (quad[3].0.resolve(src_w), quad[3].1.resolve(src_h)),
            ];
            let (dw, dh) = config.output_size.unwrap_or_else(|| natural_quad_size(s));
            let d = rect_corners(dw, dh);
            (s, d, dw, dh)
        }
        PerspectiveMode::ControlPoints(pairs) => {
            let (dw, dh) = config.output_size.unwrap_or((src_w, src_h));
            let s = [
                (pairs[0].0.0.resolve(src_w), pairs[0].0.1.resolve(src_h)),
                (pairs[1].0.0.resolve(src_w), pairs[1].0.1.resolve(src_h)),
                (pairs[2].0.0.resolve(src_w), pairs[2].0.1.resolve(src_h)),
                (pairs[3].0.0.resolve(src_w), pairs[3].0.1.resolve(src_h)),
            ];
            let d = [
                (pairs[0].1.0.resolve(dw), pairs[0].1.1.resolve(dh)),
                (pairs[1].1.0.resolve(dw), pairs[1].1.1.resolve(dh)),
                (pairs[2].1.0.resolve(dw), pairs[2].1.1.resolve(dh)),
                (pairs[3].1.0.resolve(dw), pairs[3].1.1.resolve(dh)),
            ];
            (s, d, dw, dh)
        }
        PerspectiveMode::Auto { margin } => {
            let Some(mut s) = detect_document_quad(&image.pixels)? else {
                // No clear page quadrilateral detected; leave image untouched cleanly
                return Ok(());
            };
            if margin.abs() > 1e-6 {
                expand_quad(&mut s, *margin, f64::from(src_w - 1), f64::from(src_h - 1));
            }
            let (dw, dh) = config.output_size.unwrap_or_else(|| natural_quad_size(s));
            let d = rect_corners(dw, dh);
            (s, d, dw, dh)
        }
    };

    // Compute inverse homography mapping destination (u, v) -> source (x, y)
    let h_inv = solve_homography(dst_pts, src_pts).ok_or_else(|| {
        wm_err!("degenerate perspective control points: cannot compute projective transform")
    })?;

    image.pixels =
        warp_dynamic_image(&image.pixels, dst_w, dst_h, h_inv, config.interp, config.background);
    Ok(())
}

fn rect_corners(w: u32, h: u32) -> [(f64, f64); 4] {
    let wf = f64::from(w.saturating_sub(1));
    let hf = f64::from(h.saturating_sub(1));
    [(0.0, 0.0), (wf, 0.0), (wf, hf), (0.0, hf)]
}

fn natural_quad_size(s: [(f64, f64); 4]) -> (u32, u32) {
    let dist = |a: (f64, f64), b: (f64, f64)| -> f64 {
        ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt()
    };
    let w_top = dist(s[0], s[1]);
    let w_bot = dist(s[3], s[2]);
    let h_left = dist(s[0], s[3]);
    let h_right = dist(s[1], s[2]);
    let dw = (w_top.max(w_bot).round() as u32).max(1);
    let dh = (h_left.max(h_right).round() as u32).max(1);
    (dw, dh)
}

fn expand_quad(quad: &mut [(f64, f64); 4], margin: f64, max_x: f64, max_y: f64) {
    let cx = (quad[0].0 + quad[1].0 + quad[2].0 + quad[3].0) * 0.25;
    let cy = (quad[0].1 + quad[1].1 + quad[2].1 + quad[3].1) * 0.25;
    for pt in quad.iter_mut() {
        let dx = pt.0 - cx;
        let dy = pt.1 - cy;
        let len = (dx * dx + dy * dy).sqrt();
        if len > 1e-6 {
            pt.0 = (pt.0 + (dx / len) * margin).clamp(0.0, max_x);
            pt.1 = (pt.1 + (dy / len) * margin).clamp(0.0, max_y);
        }
    }
}

/// Solves for the 3x3 projective homography `H` mapping `from[i] -> to[i]` (with `h[8] = 1.0`).
fn solve_homography(from: [(f64, f64); 4], to: [(f64, f64); 4]) -> Option<[f64; 9]> {
    let mut a = [[0.0f64; 9]; 8]; // Augmented matrix [A | b]

    for i in 0..4 {
        let (x, y) = from[i];
        let (u, v) = to[i];

        let r0 = 2 * i;
        a[r0] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];

        let r1 = 2 * i + 1;
        a[r1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }

    // Gaussian elimination with partial pivoting
    for col in 0..8 {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            let val = r_vals[col].abs();
            if val > max_val {
                max_val = val;
                pivot_row = row;
            }
        }
        if max_val < 1e-12 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
        }

        let pivot = a[col][col];
        for val in &mut a[col][col..9] {
            *val /= pivot;
        }

        for row in 0..8 {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            if factor.abs() > 0.0 {
                for c in col..9 {
                    a[row][c] -= factor * a[col][c];
                }
            }
        }
    }

    let h = [a[0][8], a[1][8], a[2][8], a[3][8], a[4][8], a[5][8], a[6][8], a[7][8], 1.0];
    if h.iter().all(|v| v.is_finite()) { Some(h) } else { None }
}

/// Automatically detects a bright document page quadrilateral against a contrasting desk background.
fn detect_document_quad(src: &DynamicImage) -> Result<Option<[(f64, f64); 4]>, MagickError> {
    const MAX_DIM: u32 = 320;
    let img_w = src.width();
    let img_h = src.height();
    if img_w < 8 || img_h < 8 {
        return Ok(None);
    }

    let max_dim = img_w.max(img_h);
    let (work_w, work_h) = if max_dim > MAX_DIM {
        let scale = f64::from(MAX_DIM) / f64::from(max_dim);
        (
            ((f64::from(img_w) * scale).round() as u32).max(8),
            ((f64::from(img_h) * scale).round() as u32).max(8),
        )
    } else {
        (img_w, img_h)
    };

    let mut work = DynamicImage::ImageLuma8(src.to_luma8());
    if work_w != img_w || work_h != img_h {
        resize_to_exact(&mut work, work_w, work_h, Some(crate::arg_parsers::Filter::Triangle))?;
    }
    let gray = work.to_luma8();
    let raw = gray.as_raw();

    // Compute Otsu threshold to separate bright page foreground from darker desk background
    let mut hist = [0u64; 256];
    for &v in raw {
        hist[usize::from(v)] += 1;
    }
    let total = raw.len() as f64;
    let total_sum: f64 = hist.iter().enumerate().map(|(i, &c)| (i as f64) * (c as f64)).sum();

    let mut w_bg = 0.0f64;
    let mut sum_bg = 0.0f64;
    let mut best_var = -1.0f64;
    let mut best_thresh = 128u8;
    for (t, &count) in hist.iter().enumerate() {
        w_bg += count as f64;
        if w_bg == 0.0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg == 0.0 {
            break;
        }
        sum_bg += (t as f64) * (count as f64);
        let mean_bg = sum_bg / w_bg;
        let mean_fg = (total_sum - sum_bg) / w_fg;
        let diff = mean_bg - mean_fg;
        let var = w_bg * w_fg * diff * diff;
        if var > best_var {
            best_var = var;
            best_thresh = t as u8;
        }
    }

    // Decide whether the page is brighter or darker than border average
    let mut border_sum = 0u64;
    let mut border_cnt = 0u64;
    for x in 0..work_w {
        border_sum += u64::from(gray.get_pixel(x, 0)[0]);
        border_sum += u64::from(gray.get_pixel(x, work_h - 1)[0]);
        border_cnt += 2;
    }
    for y in 0..work_h {
        border_sum += u64::from(gray.get_pixel(0, y)[0]);
        border_sum += u64::from(gray.get_pixel(work_w - 1, y)[0]);
        border_cnt += 2;
    }
    let border_mean = (border_sum as f64) / (border_cnt.max(1) as f64);
    let page_is_bright = border_mean <= f64::from(best_thresh);

    // Build foreground mask and find the largest 4-connected component (the page itself)
    let ww = work_w as usize;
    let wh = work_h as usize;
    let mask: Vec<bool> = raw
        .iter()
        .map(|&v| if page_is_bright { v > best_thresh } else { v <= best_thresh })
        .collect();

    let mut visited = vec![false; ww * wh];
    let mut best_comp: Vec<(u32, u32)> = Vec::new();
    let mut queue: Vec<(usize, usize)> = Vec::new();

    for y in 0..wh {
        for x in 0..ww {
            let idx = y * ww + x;
            if !mask[idx] || visited[idx] {
                continue;
            }
            visited[idx] = true;
            queue.clear();
            queue.push((x, y));
            let mut comp = Vec::new();
            let mut head = 0;
            while head < queue.len() {
                let (cx, cy) = queue[head];
                head += 1;
                comp.push((cx as u32, cy as u32));
                if cx > 0 {
                    let ni = cy * ww + (cx - 1);
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push((cx - 1, cy));
                    }
                }
                if cx + 1 < ww {
                    let ni = cy * ww + (cx + 1);
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push((cx + 1, cy));
                    }
                }
                if cy > 0 {
                    let ni = (cy - 1) * ww + cx;
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push((cx, cy - 1));
                    }
                }
                if cy + 1 < wh {
                    let ni = (cy + 1) * ww + cx;
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push((cx, cy + 1));
                    }
                }
            }
            if comp.len() > best_comp.len() {
                best_comp = comp;
            }
        }
    }

    // Require the detected page to cover at least 8% of the frame and not 99.5% (already full-bleed)
    let area_ratio = (best_comp.len() as f64) / ((ww * wh) as f64);
    if !(0.08..=0.995).contains(&area_ratio) {
        return Ok(None);
    }

    // Extract extreme corners: TL = min(x+y), BR = max(x+y), TR = max(x-y), BL = min(x-y)
    let mut tl = (0i64, 0i64);
    let mut tr = (0i64, 0i64);
    let mut br = (0i64, 0i64);
    let mut bl = (0i64, 0i64);
    let mut min_sum = i64::MAX;
    let mut max_sum = i64::MIN;
    let mut max_diff = i64::MIN;
    let mut min_diff = i64::MAX;

    for &(px, py) in &best_comp {
        let x = i64::from(px);
        let y = i64::from(py);
        let sum = x + y;
        let diff = x - y;
        if sum < min_sum {
            min_sum = sum;
            tl = (x, y);
        }
        if sum > max_sum {
            max_sum = sum;
            br = (x, y);
        }
        if diff > max_diff {
            max_diff = diff;
            tr = (x, y);
        }
        if diff < min_diff {
            min_diff = diff;
            bl = (x, y);
        }
    }

    let sx = f64::from(img_w - 1) / f64::from(work_w - 1);
    let sy = f64::from(img_h - 1) / f64::from(work_h - 1);

    let quad = [
        (tl.0 as f64 * sx, tl.1 as f64 * sy),
        (tr.0 as f64 * sx, tr.1 as f64 * sy),
        (br.0 as f64 * sx, br.1 as f64 * sy),
        (bl.0 as f64 * sx, bl.1 as f64 * sy),
    ];

    Ok(Some(quad))
}

#[inline]
fn project_point(h: [f64; 9], u: f64, v: f64) -> Option<(f64, f64)> {
    let denom = h[6] * u + h[7] * v + h[8];
    if denom.abs() < 1e-12 {
        return None;
    }
    let x = (h[0] * u + h[1] * v + h[2]) / denom;
    let y = (h[3] * u + h[4] * v + h[5]) / denom;
    Some((x, y))
}

/// Catmull-Rom cubic kernel (`a = -0.5`).
#[inline]
fn catmull_rom(t: f64) -> f64 {
    let x = t.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

struct WarpParams {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    channels: usize,
    interp: PerspectiveInterp,
    bg: [f64; 4],
}

fn warp_f64_channels<M, S>(p: &WarpParams, map_dst_to_src: &M, sample_at: S) -> Vec<f64>
where
    M: Fn(f64, f64) -> Option<(f64, f64)> + Sync,
    S: Fn(i32, i32) -> [f64; 4] + Sync,
{
    let mut out = vec![0.0f64; (p.dst_w as usize) * (p.dst_h as usize) * p.channels];
    let row_stride = (p.dst_w as usize) * p.channels;
    let max_x = f64::from(p.src_w) - 1.0;
    let max_y = f64::from(p.src_h) - 1.0;

    out.par_chunks_exact_mut(row_stride).enumerate().for_each(|(y, row)| {
        let vf = y as f64;
        for x in 0..(p.dst_w as usize) {
            let uf = x as f64;
            let px = match map_dst_to_src(uf, vf) {
                Some((sx, sy))
                    if sx >= -0.5 && sy >= -0.5 && sx <= max_x + 0.5 && sy <= max_y + 0.5 =>
                {
                    let sx = sx.clamp(0.0, max_x);
                    let sy = sy.clamp(0.0, max_y);
                    match p.interp {
                        PerspectiveInterp::Nearest => {
                            sample_at(sx.round() as i32, sy.round() as i32)
                        }
                        PerspectiveInterp::Bilinear => {
                            let x0 = sx.floor() as i32;
                            let y0 = sy.floor() as i32;
                            let fx = sx - f64::from(x0);
                            let fy = sy - f64::from(y0);
                            let c00 = sample_at(x0, y0);
                            let c10 = sample_at(x0 + 1, y0);
                            let c01 = sample_at(x0, y0 + 1);
                            let c11 = sample_at(x0 + 1, y0 + 1);
                            let mut acc = [0.0f64; 4];
                            for c in 0..p.channels {
                                let top = c00[c] + fx * (c10[c] - c00[c]);
                                let bot = c01[c] + fx * (c11[c] - c01[c]);
                                acc[c] = top + fy * (bot - top);
                            }
                            acc
                        }
                        PerspectiveInterp::Bicubic => {
                            let ix = sx.floor() as i32;
                            let iy = sy.floor() as i32;
                            let fx = sx - f64::from(ix);
                            let fy = sy - f64::from(iy);

                            let wx = [
                                catmull_rom(fx + 1.0),
                                catmull_rom(fx),
                                catmull_rom(1.0 - fx),
                                catmull_rom(2.0 - fx),
                            ];
                            let wy = [
                                catmull_rom(fy + 1.0),
                                catmull_rom(fy),
                                catmull_rom(1.0 - fy),
                                catmull_rom(2.0 - fy),
                            ];

                            let mut acc = [0.0f64; 4];
                            for (j, &w_y) in wy.iter().enumerate() {
                                let sy_i = iy + (j as i32) - 1;
                                for (i, &w_x) in wx.iter().enumerate() {
                                    let w = w_x * w_y;
                                    let s = sample_at(ix + (i as i32) - 1, sy_i);
                                    for c in 0..p.channels {
                                        acc[c] += w * s[c];
                                    }
                                }
                            }
                            acc
                        }
                    }
                }
                _ => p.bg,
            };

            let base = x * p.channels;
            row[base..(base + p.channels)].copy_from_slice(&px[..p.channels]);
        }
    });

    out
}

fn warp_dynamic_image(
    src: &DynamicImage,
    dst_w: u32,
    dst_h: u32,
    h_inv: [f64; 9],
    interp: PerspectiveInterp,
    background: Color,
) -> DynamicImage {
    warp_dynamic_image_with_map(
        src,
        dst_w,
        dst_h,
        &|u, v| project_point(h_inv, u, v),
        interp,
        background,
    )
}

/// Resamples `src` into a `dst_w x dst_h` image using an inverse coordinate mapping
/// `(dst_x, dst_y) -> Option<(src_x, src_y)>`, preserving all native bit depths and alpha.
pub(crate) fn warp_dynamic_image_with_map<M>(
    src: &DynamicImage,
    dst_w: u32,
    dst_h: u32,
    map_dst_to_src: &M,
    interp: PerspectiveInterp,
    background: Color,
) -> DynamicImage
where
    M: Fn(f64, f64) -> Option<(f64, f64)> + Sync,
{
    let bg_r = f64::from(background.r) / 255.0;
    let bg_g = f64::from(background.g) / 255.0;
    let bg_b = f64::from(background.b) / 255.0;
    let bg_a = f64::from(background.a) / 255.0;
    let bg_luma = 0.2126 * bg_r + 0.7152 * bg_g + 0.0722 * bg_b;

    let make_params = |src_w: u32, src_h: u32, channels: usize, bg: [f64; 4]| WarpParams {
        src_w,
        src_h,
        dst_w,
        dst_h,
        channels,
        interp,
        bg,
    };

    match src {
        DynamicImage::ImageLuma8(buf) => {
            let (sw, sh) = buf.dimensions();
            let raw = buf.as_raw();
            let p = make_params(sw, sh, 1, [bg_luma * 255.0, 0.0, 0.0, 0.0]);
            let warped = warp_f64_channels(&p, map_dst_to_src, |x, y| {
                let cx = x.clamp(0, sw as i32 - 1) as usize;
                let cy = y.clamp(0, sh as i32 - 1) as usize;
                [f64::from(raw[cy * (sw as usize) + cx]), 0.0, 0.0, 0.0]
            });
            let pixels: Vec<u8> =
                warped.into_iter().map(|v| v.clamp(0.0, 255.0).round() as u8).collect();
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, _>::from_raw(dst_w, dst_h, pixels).unwrap(),
            )
        }
        DynamicImage::ImageLumaA8(buf) => {
            let (sw, sh) = buf.dimensions();
            let raw = buf.as_raw();
            let p = make_params(sw, sh, 2, [bg_luma * 255.0, bg_a * 255.0, 0.0, 0.0]);
            let warped = warp_f64_channels(&p, map_dst_to_src, |x, y| {
                let cx = x.clamp(0, sw as i32 - 1) as usize;
                let cy = y.clamp(0, sh as i32 - 1) as usize;
                let base = (cy * (sw as usize) + cx) * 2;
                [f64::from(raw[base]), f64::from(raw[base + 1]), 0.0, 0.0]
            });
            let pixels: Vec<u8> =
                warped.into_iter().map(|v| v.clamp(0.0, 255.0).round() as u8).collect();
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, _>::from_raw(dst_w, dst_h, pixels).unwrap(),
            )
        }
        DynamicImage::ImageRgb8(buf) => {
            let (sw, sh) = buf.dimensions();
            let raw = buf.as_raw();
            let p = make_params(sw, sh, 3, [bg_r * 255.0, bg_g * 255.0, bg_b * 255.0, 255.0]);
            let warped = warp_f64_channels(&p, map_dst_to_src, |x, y| {
                let cx = x.clamp(0, sw as i32 - 1) as usize;
                let cy = y.clamp(0, sh as i32 - 1) as usize;
                let base = (cy * (sw as usize) + cx) * 3;
                [f64::from(raw[base]), f64::from(raw[base + 1]), f64::from(raw[base + 2]), 255.0]
            });
            let pixels: Vec<u8> =
                warped.into_iter().map(|v| v.clamp(0.0, 255.0).round() as u8).collect();
            DynamicImage::ImageRgb8(RgbImage::from_raw(dst_w, dst_h, pixels).unwrap())
        }
        DynamicImage::ImageRgba8(buf) => {
            let (sw, sh) = buf.dimensions();
            let raw = buf.as_raw();
            let p =
                make_params(sw, sh, 4, [bg_r * 255.0, bg_g * 255.0, bg_b * 255.0, bg_a * 255.0]);
            let warped = warp_f64_channels(&p, map_dst_to_src, |x, y| {
                let cx = x.clamp(0, sw as i32 - 1) as usize;
                let cy = y.clamp(0, sh as i32 - 1) as usize;
                let base = (cy * (sw as usize) + cx) * 4;
                [
                    f64::from(raw[base]),
                    f64::from(raw[base + 1]),
                    f64::from(raw[base + 2]),
                    f64::from(raw[base + 3]),
                ]
            });
            let pixels: Vec<u8> =
                warped.into_iter().map(|v| v.clamp(0.0, 255.0).round() as u8).collect();
            DynamicImage::ImageRgba8(RgbaImage::from_raw(dst_w, dst_h, pixels).unwrap())
        }
        DynamicImage::ImageLuma16(buf) => {
            let (sw, sh) = buf.dimensions();
            let raw = buf.as_raw();
            let p = make_params(sw, sh, 1, [bg_luma * 65535.0, 0.0, 0.0, 0.0]);
            let warped = warp_f64_channels(&p, map_dst_to_src, |x, y| {
                let cx = x.clamp(0, sw as i32 - 1) as usize;
                let cy = y.clamp(0, sh as i32 - 1) as usize;
                [f64::from(raw[cy * (sw as usize) + cx]), 0.0, 0.0, 0.0]
            });
            let pixels: Vec<u16> =
                warped.into_iter().map(|v| v.clamp(0.0, 65535.0).round() as u16).collect();
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, _>::from_raw(dst_w, dst_h, pixels).unwrap(),
            )
        }
        DynamicImage::ImageLumaA16(buf) => {
            let (sw, sh) = buf.dimensions();
            let raw = buf.as_raw();
            let p = make_params(sw, sh, 2, [bg_luma * 65535.0, bg_a * 65535.0, 0.0, 0.0]);
            let warped = warp_f64_channels(&p, map_dst_to_src, |x, y| {
                let cx = x.clamp(0, sw as i32 - 1) as usize;
                let cy = y.clamp(0, sh as i32 - 1) as usize;
                let base = (cy * (sw as usize) + cx) * 2;
                [f64::from(raw[base]), f64::from(raw[base + 1]), 0.0, 0.0]
            });
            let pixels: Vec<u16> =
                warped.into_iter().map(|v| v.clamp(0.0, 65535.0).round() as u16).collect();
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, _>::from_raw(dst_w, dst_h, pixels).unwrap(),
            )
        }
        DynamicImage::ImageRgb16(buf) => {
            let (sw, sh) = buf.dimensions();
            let raw = buf.as_raw();
            let p =
                make_params(sw, sh, 3, [bg_r * 65535.0, bg_g * 65535.0, bg_b * 65535.0, 65535.0]);
            let warped = warp_f64_channels(&p, map_dst_to_src, |x, y| {
                let cx = x.clamp(0, sw as i32 - 1) as usize;
                let cy = y.clamp(0, sh as i32 - 1) as usize;
                let base = (cy * (sw as usize) + cx) * 3;
                [f64::from(raw[base]), f64::from(raw[base + 1]), f64::from(raw[base + 2]), 65535.0]
            });
            let pixels: Vec<u16> =
                warped.into_iter().map(|v| v.clamp(0.0, 65535.0).round() as u16).collect();
            DynamicImage::ImageRgb16(
                ImageBuffer::<Rgb<u16>, _>::from_raw(dst_w, dst_h, pixels).unwrap(),
            )
        }
        DynamicImage::ImageRgba16(buf) => {
            let (sw, sh) = buf.dimensions();
            let raw = buf.as_raw();
            let p = make_params(
                sw,
                sh,
                4,
                [bg_r * 65535.0, bg_g * 65535.0, bg_b * 65535.0, bg_a * 65535.0],
            );
            let warped = warp_f64_channels(&p, map_dst_to_src, |x, y| {
                let cx = x.clamp(0, sw as i32 - 1) as usize;
                let cy = y.clamp(0, sh as i32 - 1) as usize;
                let base = (cy * (sw as usize) + cx) * 4;
                [
                    f64::from(raw[base]),
                    f64::from(raw[base + 1]),
                    f64::from(raw[base + 2]),
                    f64::from(raw[base + 3]),
                ]
            });
            let pixels: Vec<u16> =
                warped.into_iter().map(|v| v.clamp(0.0, 65535.0).round() as u16).collect();
            DynamicImage::ImageRgba16(
                ImageBuffer::<Rgba<u16>, _>::from_raw(dst_w, dst_h, pixels).unwrap(),
            )
        }
        DynamicImage::ImageRgb32F(buf) => {
            let (sw, sh) = buf.dimensions();
            let raw = buf.as_raw();
            let p = make_params(sw, sh, 3, [bg_r, bg_g, bg_b, 1.0]);
            let warped = warp_f64_channels(&p, map_dst_to_src, |x, y| {
                let cx = x.clamp(0, sw as i32 - 1) as usize;
                let cy = y.clamp(0, sh as i32 - 1) as usize;
                let base = (cy * (sw as usize) + cx) * 3;
                [f64::from(raw[base]), f64::from(raw[base + 1]), f64::from(raw[base + 2]), 1.0]
            });
            let pixels: Vec<f32> = warped.into_iter().map(|v| v as f32).collect();
            DynamicImage::ImageRgb32F(Rgb32FImage::from_raw(dst_w, dst_h, pixels).unwrap())
        }
        DynamicImage::ImageRgba32F(buf) => {
            let (sw, sh) = buf.dimensions();
            let raw = buf.as_raw();
            let p = make_params(sw, sh, 4, [bg_r, bg_g, bg_b, bg_a]);
            let warped = warp_f64_channels(&p, map_dst_to_src, |x, y| {
                let cx = x.clamp(0, sw as i32 - 1) as usize;
                let cy = y.clamp(0, sh as i32 - 1) as usize;
                let base = (cy * (sw as usize) + cx) * 4;
                [
                    f64::from(raw[base]),
                    f64::from(raw[base + 1]),
                    f64::from(raw[base + 2]),
                    f64::from(raw[base + 3]),
                ]
            });
            let pixels: Vec<f32> = warped.into_iter().map(|v| v as f32).collect();
            DynamicImage::ImageRgba32F(Rgba32FImage::from_raw(dst_w, dst_h, pixels).unwrap())
        }
        other => warp_dynamic_image_with_map(
            &DynamicImage::ImageRgba8(other.to_rgba8()),
            dst_w,
            dst_h,
            map_dst_to_src,
            interp,
            background,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, Image, InputProperties};
    use image::GenericImageView;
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
    fn parses_perspective_quad_control_points_and_auto() {
        let q = PerspectiveConfig::parse_arg("10,20,90,15,95,85,5,90,size=80x60,interp=bilinear")
            .unwrap();
        assert_eq!(q.output_size, Some((80, 60)));
        assert_eq!(q.interp, PerspectiveInterp::Bilinear);
        assert!(matches!(q.mode, PerspectiveMode::Quad(_)));

        let a = PerspectiveConfig::parse_arg("auto,margin=4,interp=bicubic").unwrap();
        assert_eq!(a.mode, PerspectiveMode::Auto { margin: 4.0 });
    }

    #[test]
    fn quad_rectification_extracts_tilted_page() {
        // Create 100x100 dark canvas with a bright white rectangle inside [20..80, 15..85]
        let mut buf = RgbImage::from_pixel(100, 100, Rgb([20, 20, 20]));
        for y in 15..=85 {
            for x in 20..=80 {
                buf.put_pixel(x, y, Rgb([245, 245, 245]));
            }
        }
        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = PerspectiveConfig::parse_arg("20,15,80,15,80,85,20,85,size=60x70").unwrap();
        perspective(&mut img, &cfg).unwrap();

        assert_eq!(img.pixels.dimensions(), (60, 70));
        let rgb = img.pixels.to_rgb8();
        assert!(rgb.get_pixel(30, 35)[0] > 235);
        assert!(rgb.get_pixel(2, 2)[0] > 235);
    }

    #[test]
    fn auto_perspective_detects_bright_page_on_dark_desk() {
        let mut buf = RgbImage::from_pixel(120, 120, Rgb([25, 25, 25]));
        // Draw a bright trapezoidal "page" in the middle
        for y in 20..100 {
            let t = f64::from(y - 20) / 80.0;
            let x_left = (30.0 - 10.0 * t).round() as u32;
            let x_right = (90.0 + 10.0 * t).round() as u32;
            for x in x_left..=x_right {
                buf.put_pixel(x, y, Rgb([240, 240, 240]));
            }
        }
        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = PerspectiveConfig::parse_arg("auto").unwrap();
        perspective(&mut img, &cfg).unwrap();

        // Dewarped image should be smaller than 120x120 and overwhelmingly bright page pixels
        let (w, h) = img.pixels.dimensions();
        assert!(w >= 55 && w <= 95 && h >= 70 && h <= 95, "unexpected auto dewarp dims {w}x{h}");
        let bright = img.pixels.to_luma8().as_raw().iter().filter(|&&v| v > 200).count();
        let total = (w as usize) * (h as usize);
        assert!(
            bright * 100 / total >= 90,
            "expected >=90% bright page pixels, got {bright}/{total}"
        );
    }
}
