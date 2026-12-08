//! Non-planar document reconstruction & dewarping (`-dewarp`).
//!
//! Pure-Rust classical geometric dewarping (`#![forbid(unsafe_code)]`, zero ML weights):
//! - `contour`: border-calibrated OKLab page silhouette + arc-length Coons patch (fills curved edges)
//! - `fold`: sharp fold/crease detection + piecewise arc-length panel unwarping
//! - `book`: Wolf-Jolion text-line baseline tracing + 3D developable cubic/arc-length flattening
//! - `mesh`: unified boundary + interior text-line regularized 2D displacement grid (crumpled pages)
//! - `auto`: smart cascade choosing the right geometric solver automatically
//!
//! Also supports auto arc-length output sizing (`size=`, `aspect=`), color-preserving fold-shadow
//! removal (`de-shadow`), and `debug=overlay` visual diagnostics.

use image::{
    DynamicImage, GrayImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, RgbImage, Rgba,
    Rgba32FImage, RgbaImage, imageops,
};
use rayon::prelude::*;
use tiny_skia::{
    Color as SkiaColor, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke, Transform,
};

use crate::{
    arg_parse_err::ArgParseErr,
    arg_parsers::{Color, Filter},
    error::MagickError,
    image::Image,
    operations::{
        perspective::PerspectiveInterp,
        resize::resize_to_exact,
        wolf_jolion::{WolfJolionConfig, compute_wolf_jolion_stats},
    },
    wm_err,
};

const MAX_WORK_DIM: u32 = 360;
const CURVE_SAMPLES: usize = 256;

/// Non-planar dewarping mode for `-dewarp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DewarpMode {
    /// Smart cascade: curved contour + fold check + interior textlines, or book fallback when cropped.
    #[default]
    Auto,
    /// Curved-boundary arc-length Coons patch filling the detected paper contour.
    Contour,
    /// Fold/crease-aware piecewise arc-length panels for bi-fold sheets & open spreads.
    Fold,
    /// Text-line baseline tracing + 3D cubic/arc-length surface flattening (no outer borders needed).
    Book,
    /// Unified boundary + interior text-line regularized 2D displacement mesh (crumpled paper).
    Mesh,
}

impl DewarpMode {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Ok(Self::Auto),
            "contour" | "boundary" | "coons" => Ok(Self::Contour),
            "fold" | "crease" | "bifold" => Ok(Self::Fold),
            "book" | "textlines" | "spine" => Ok(Self::Book),
            "mesh" | "crumpled" | "full" => Ok(Self::Mesh),
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported dewarp mode `{other}` (expected: auto, contour, fold, book, mesh)"
            ))),
        }
    }
}

/// Optional target aspect ratio override for `-dewarp`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DewarpAspect {
    /// Use true integrated arc-length width/height.
    Auto,
    /// Explicit width:height ratio (e.g., `a4`, `letter`, or `W:H`).
    Ratio(f64),
}

impl DewarpAspect {
    fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "natural" => Ok(Self::Auto),
            "a3" | "a4" | "a5" => Ok(Self::Ratio(1.0 / std::f64::consts::SQRT_2)),
            "letter" | "us-letter" => Ok(Self::Ratio(8.5 / 11.0)),
            "legal" | "us-legal" => Ok(Self::Ratio(8.5 / 14.0)),
            other => {
                let (w_s, h_s) = other.split_once(':').ok_or_else(|| {
                    ArgParseErr::with_msg(format!(
                        "invalid dewarp aspect `{other}` (expected: auto, a4, letter, legal, or W:H)"
                    ))
                })?;
                let w = w_s.trim().parse::<f64>().map_err(|_| {
                    ArgParseErr::with_msg(format!("invalid aspect numerator `{w_s}`"))
                })?;
                let h = h_s.trim().parse::<f64>().map_err(|_| {
                    ArgParseErr::with_msg(format!("invalid aspect denominator `{h_s}`"))
                })?;
                if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
                    return Err(ArgParseErr::with_msg("dewarp aspect values must be positive"));
                }
                Ok(Self::Ratio(w / h))
            }
        }
    }
}

/// How strictly `-dewarp` tracks the raw foreground pixel contour vs. fitting a regularized paper shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContourFit {
    /// Default: convex-hull max-area corners + robust IRLS paper-edge curves (straight / smooth cubic / V-hinge)
    /// that bridge cleanly over dark blobs, shadows, fingers, or stains touching the paper edges.
    #[default]
    Paper,
    /// Follow the raw pixel-level foreground contour closely.
    Exact,
}

impl ContourFit {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "paper" | "smooth" | "regularized" | "auto" => Ok(Self::Paper),
            "exact" | "strict" | "raw" => Ok(Self::Exact),
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported dewarp fit `{other}` (expected: paper, exact)"
            ))),
        }
    }
}

/// Background segmentation assumption used by `-dewarp` when finding the document silhouette.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackgroundModel {
    /// Default: two-prototype white/light paper vs. multi-edge table segmentation (handles
    /// unevenly lit wooden benches and heavy table shadows cleanly for white/light sheets).
    #[default]
    Paper,
    /// Eagerly assumes a relatively uniform desk/table background around the document borders:
    /// anything clearly differing from the outer border background (including colored book covers,
    /// bright orange bands, illustrations, or dark covers) is included in the document.
    Uniform,
}

impl BackgroundModel {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "paper" | "white" | "light" | "auto" => Ok(Self::Paper),
            "uniform" | "solid" | "eager" | "book-cover" | "color" => Ok(Self::Uniform),
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported dewarp bg `{other}` (expected: paper, uniform)"
            ))),
        }
    }
}

/// Configuration for `-dewarp`.
#[derive(Debug, Clone, PartialEq)]
pub struct DewarpConfig {
    pub mode: DewarpMode,
    pub contour_fit: ContourFit,
    pub background_model: BackgroundModel,
    pub output_size: Option<(u32, u32)>,
    pub aspect: DewarpAspect,
    pub interp: PerspectiveInterp,
    /// Mesh resolution per axis (`grid x grid` quads; default 32).
    pub grid: usize,
    /// Optional radial margin expansion (>0) or inset (<0) in pixels on detected contour.
    pub margin: f64,
    /// Enable color-preserving illumination/fold-shadow flattening after dewarping.
    pub de_shadow: bool,
    /// Render diagnostic overlay (contour, fold, textlines, warp grid) on the source image instead of warping.
    pub debug_overlay: bool,
    /// Out-of-bounds fill color (populated from `-background`, default white).
    pub background: Color,
}

impl Default for DewarpConfig {
    fn default() -> Self {
        Self {
            mode: DewarpMode::Auto,
            contour_fit: ContourFit::Paper,
            background_model: BackgroundModel::Paper,
            output_size: None,
            aspect: DewarpAspect::Auto,
            interp: PerspectiveInterp::Bicubic,
            grid: 32,
            margin: 0.0,
            de_shadow: false,
            debug_overlay: false,
            background: Color::WHITE,
        }
    }
}

impl DewarpConfig {
    /// Parses `-dewarp <auto|contour|fold|book|mesh>[,size=WxH][,aspect=a4|letter|W:H][,interp=...][,grid=32][,margin=px][,de-shadow][,debug=overlay]`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Ok(Self::default());
        }

        let mut cfg = Self::default();

        for (idx, token) in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()).enumerate()
        {
            if let Some((key, val)) = token.split_once('=') {
                let key = key.trim().to_ascii_lowercase();
                let val = val.trim();
                match key.as_str() {
                    "mode" | "method" => {
                        cfg.mode = DewarpMode::parse(val)?;
                    }
                    "fit" | "contour-fit" | "contour_fit" => {
                        cfg.contour_fit = ContourFit::parse(val)?;
                    }
                    "bg" | "background" | "bg-model" | "bg_model" => {
                        cfg.background_model = BackgroundModel::parse(val)?;
                    }
                    "uniform-bg" | "uniform_bg" => {
                        cfg.background_model = if parse_bool(val, &key)? {
                            BackgroundModel::Uniform
                        } else {
                            BackgroundModel::Paper
                        };
                    }
                    "size" | "output" => {
                        let (w_s, h_s) = val
                            .split_once('x')
                            .or_else(|| val.split_once('X'))
                            .ok_or_else(|| {
                                ArgParseErr::with_msg(format!(
                                    "invalid dewarp size `{val}` (expected WxH)"
                                ))
                            })?;
                        let w = w_s.trim().parse::<u32>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid dewarp width `{w_s}`"))
                        })?;
                        let h = h_s.trim().parse::<u32>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid dewarp height `{h_s}`"))
                        })?;
                        if w == 0 || h == 0 {
                            return Err(ArgParseErr::with_msg("dewarp size must be positive"));
                        }
                        cfg.output_size = Some((w, h));
                    }
                    "aspect" | "page" => {
                        cfg.aspect = DewarpAspect::parse(val)?;
                    }
                    "interp" | "interpolation" | "filter" => {
                        cfg.interp = PerspectiveInterp::parse(val)?;
                    }
                    "grid" | "mesh" => {
                        let g = val.parse::<usize>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid dewarp grid `{val}`"))
                        })?;
                        if !(4..=128).contains(&g) {
                            return Err(ArgParseErr::with_msg(
                                "dewarp grid must be between 4 and 128",
                            ));
                        }
                        cfg.grid = g;
                    }
                    "margin" | "pad" => {
                        let m = val.parse::<f64>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid dewarp margin `{val}`"))
                        })?;
                        if !m.is_finite() {
                            return Err(ArgParseErr::with_msg("dewarp margin must be finite"));
                        }
                        cfg.margin = m;
                    }
                    "de-shadow" | "deshadow" | "flatten-lighting" | "flatten_lighting" => {
                        cfg.de_shadow = parse_bool(val, &key)?;
                    }
                    "debug" => {
                        cfg.debug_overlay = match val.to_ascii_lowercase().as_str() {
                            "overlay" | "mesh" | "true" | "1" | "on" => true,
                            "none" | "false" | "0" | "off" => false,
                            other => {
                                return Err(ArgParseErr::with_msg(format!(
                                    "unsupported dewarp debug value `{other}` (expected: overlay, mesh, none)"
                                )));
                            }
                        };
                    }
                    other => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown dewarp option `{other}` (expected: mode, fit, bg, uniform-bg, size, aspect, interp, grid, margin, de-shadow, debug)"
                        )));
                    }
                }
            } else {
                match token.to_ascii_lowercase().as_str() {
                    "de-shadow" | "deshadow" | "flatten-lighting" | "flatten_lighting" => {
                        cfg.de_shadow = true;
                    }
                    "debug" | "debug-overlay" => {
                        cfg.debug_overlay = true;
                    }
                    "exact-contour" | "strict-contour" => {
                        cfg.contour_fit = ContourFit::Exact;
                    }
                    "uniform-bg" | "uniform_bg" | "uniform" => {
                        cfg.background_model = BackgroundModel::Uniform;
                    }
                    _ if idx == 0 => {
                        cfg.mode = DewarpMode::parse(token)?;
                    }
                    other => {
                        if let Ok(m) = DewarpMode::parse(other) {
                            cfg.mode = m;
                        } else {
                            return Err(ArgParseErr::with_msg(format!(
                                "unrecognized dewarp option `{token}`"
                            )));
                        }
                    }
                }
            }
        }

        Ok(cfg)
    }
}

fn parse_bool(val: &str, name: &str) -> Result<bool, ArgParseErr> {
    match val.to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(ArgParseErr::with_msg(format!("invalid boolean `{other}` for `{name}`"))),
    }
}

// =============================================================================
// Core Geometric Structures
// =============================================================================

#[derive(Debug, Clone, Copy)]
struct Pt {
    x: f64,
    y: f64,
}

impl Pt {
    #[inline]
    fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    fn dist(self, other: Self) -> f64 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }

    #[inline]
    fn lerp(self, other: Self, t: f64) -> Self {
        Self { x: self.x + t * (other.x - self.x), y: self.y + t * (other.y - self.y) }
    }
}

/// Arc-length parameterized 2D curve sampled uniformly for `O(1)` lookup on `t in [0, 1]`.
#[derive(Debug, Clone)]
struct ArcCurve {
    samples: Vec<Pt>,
    arc_length: f64,
}

impl ArcCurve {
    fn from_polyline(pts: &[Pt], num_samples: usize) -> Self {
        let n = num_samples.max(2);
        if pts.is_empty() {
            return Self { samples: vec![Pt::new(0.0, 0.0); n], arc_length: 0.0 };
        }
        if pts.len() == 1 {
            return Self { samples: vec![pts[0]; n], arc_length: 0.0 };
        }

        let mut cum = Vec::with_capacity(pts.len());
        cum.push(0.0f64);
        let mut total = 0.0f64;
        for w in pts.windows(2) {
            total += w[0].dist(w[1]);
            cum.push(total);
        }

        if total < 1e-9 {
            return Self { samples: vec![pts[0]; n], arc_length: 0.0 };
        }

        let mut samples = Vec::with_capacity(n);
        let mut seg = 0usize;
        for i in 0..n {
            let target = (i as f64 / (n - 1) as f64) * total;
            while seg + 1 < cum.len() - 1 && cum[seg + 1] < target {
                seg += 1;
            }
            let seg_len = cum[seg + 1] - cum[seg];
            let frac =
                if seg_len > 1e-12 { ((target - cum[seg]) / seg_len).clamp(0.0, 1.0) } else { 0.0 };
            samples.push(pts[seg].lerp(pts[seg + 1], frac));
        }

        Self { samples, arc_length: total }
    }

    #[inline]
    fn eval(&self, t: f64) -> Pt {
        let n = self.samples.len();
        let pos = t.clamp(0.0, 1.0) * (n - 1) as f64;
        let i0 = (pos.floor() as usize).min(n - 1);
        let i1 = (i0 + 1).min(n - 1);
        let frac = pos - i0 as f64;
        self.samples[i0].lerp(self.samples[i1], frac)
    }

    /// Splits the curve at normalized parameter `t_split in (0, 1)` into left and right sub-curves.
    fn split(&self, t_split: f64, num_samples: usize) -> (Self, Self) {
        let t = t_split.clamp(0.05, 0.95);
        let n = num_samples.max(8);
        let left_pts: Vec<Pt> =
            (0..n).map(|i| self.eval(t * (i as f64 / (n - 1) as f64))).collect();
        let right_pts: Vec<Pt> =
            (0..n).map(|i| self.eval(t + (1.0 - t) * (i as f64 / (n - 1) as f64))).collect();
        (Self::from_polyline(&left_pts, n), Self::from_polyline(&right_pts, n))
    }
}

/// Detected 4-sided curved paper boundary in full-resolution source image coordinates.
#[derive(Debug, Clone)]
struct PaperContour {
    top: ArcCurve,
    bottom: ArcCurve,
    left: ArcCurve,
    right: ArcCurve,
    corners: [Pt; 4], // [TL, TR, BR, BL]
}

impl PaperContour {
    /// Evaluates the bilinearly blended Coons patch at `(u, v) in [0, 1]^2`.
    #[inline]
    fn eval_coons(&self, u: f64, v: f64) -> Pt {
        let tu = self.top.eval(u);
        let bu = self.bottom.eval(u);
        let lv = self.left.eval(v);
        let rv = self.right.eval(v);

        let c00 = self.corners[0];
        let c10 = self.corners[1];
        let c11 = self.corners[2];
        let c01 = self.corners[3];

        let u1 = 1.0 - u;
        let v1 = 1.0 - v;

        let x = v1 * tu.x + v * bu.x + u1 * lv.x + u * rv.x
            - (u1 * v1 * c00.x + u * v1 * c10.x + u1 * v * c01.x + u * v * c11.x);
        let y = v1 * tu.y + v * bu.y + u1 * lv.y + u * rv.y
            - (u1 * v1 * c00.y + u * v1 * c10.y + u1 * v * c01.y + u * v * c11.y);
        Pt::new(x, y)
    }

    fn natural_arc_dimensions(&self) -> (f64, f64) {
        let w = self.top.arc_length.max(self.bottom.arc_length).max(1.0);
        let h = self.left.arc_length.max(self.right.arc_length).max(1.0);
        (w, h)
    }

    fn apply_margin(&mut self, margin: f64, max_x: f64, max_y: f64) {
        if margin.abs() < 1e-6 {
            return;
        }
        let cx =
            (self.corners[0].x + self.corners[1].x + self.corners[2].x + self.corners[3].x) * 0.25;
        let cy =
            (self.corners[0].y + self.corners[1].y + self.corners[2].y + self.corners[3].y) * 0.25;

        let shift = |p: Pt| -> Pt {
            let dx = p.x - cx;
            let dy = p.y - cy;
            let len = (dx * dx + dy * dy).sqrt();
            if len > 1e-6 {
                Pt::new(
                    (p.x + (dx / len) * margin).clamp(0.0, max_x),
                    (p.y + (dy / len) * margin).clamp(0.0, max_y),
                )
            } else {
                p
            }
        };

        for c in &mut self.corners {
            *c = shift(*c);
        }
        for curve in [&mut self.top, &mut self.bottom, &mut self.left, &mut self.right] {
            let shifted: Vec<Pt> = curve.samples.iter().map(|&p| shift(p)).collect();
            *curve = ArcCurve::from_polyline(&shifted, curve.samples.len());
        }
    }
}

/// Detected fold crease splitting a paper sheet into two panels.
#[derive(Debug, Clone)]
enum FoldCrease {
    /// Vertical fold connecting `top(u_top)` to `bottom(u_bot)`.
    Vertical { u_top: f64, u_bot: f64, curve: ArcCurve },
    /// Horizontal fold connecting `left(v_left)` to `right(v_right)`.
    Horizontal { v_left: f64, v_right: f64, curve: ArcCurve },
}

/// Regular 2D backward-mapping mesh `(grid + 1) x (grid + 1)` mapping output `(u, v)` -> source `(x, y)`.
#[derive(Debug, Clone)]
struct WarpMesh {
    grid: usize,
    pts: Vec<Pt>, // row-major: (grid + 1) * (grid + 1)
}

impl WarpMesh {
    fn from_fn(grid: usize, mut f: impl FnMut(f64, f64) -> Pt) -> Self {
        let side = grid + 1;
        let mut pts = Vec::with_capacity(side * side);
        let inv = 1.0 / grid as f64;
        for j in 0..side {
            let v = j as f64 * inv;
            for i in 0..side {
                let u = i as f64 * inv;
                pts.push(f(u, v));
            }
        }
        Self { grid, pts }
    }

    #[inline]
    fn idx(&self, i: usize, j: usize) -> usize {
        j * (self.grid + 1) + i
    }

    #[inline]
    fn eval(&self, u: f64, v: f64) -> Pt {
        let g = self.grid;
        let gx = u.clamp(0.0, 1.0) * g as f64;
        let gy = v.clamp(0.0, 1.0) * g as f64;
        let i0 = (gx.floor() as usize).min(g - 1);
        let j0 = (gy.floor() as usize).min(g - 1);
        let fx = gx - i0 as f64;
        let fy = gy - j0 as f64;

        let p00 = self.pts[self.idx(i0, j0)];
        let p10 = self.pts[self.idx(i0 + 1, j0)];
        let p01 = self.pts[self.idx(i0, j0 + 1)];
        let p11 = self.pts[self.idx(i0 + 1, j0 + 1)];

        let top = p00.lerp(p10, fx);
        let bot = p01.lerp(p11, fx);
        top.lerp(bot, fy)
    }

    /// Approximate inverse lookup `(x_src, y_src) -> (u, v)` by nearest grid cell + 2 Newton steps.
    fn invert_point(&self, target: Pt) -> Option<(f64, f64)> {
        let side = self.grid + 1;
        let mut best_i = 0usize;
        let mut best_j = 0usize;
        let mut best_d2 = f64::INFINITY;

        for j in 0..side {
            for i in 0..side {
                let p = self.pts[self.idx(i, j)];
                let d2 = (p.x - target.x).powi(2) + (p.y - target.y).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_i = i;
                    best_j = j;
                }
            }
        }

        let mut u = best_i as f64 / self.grid as f64;
        let mut v = best_j as f64 / self.grid as f64;
        let eps = 0.5 / self.grid as f64;

        for _ in 0..4 {
            let p = self.eval(u, v);
            let rx = target.x - p.x;
            let ry = target.y - p.y;
            if rx * rx + ry * ry < 0.01 {
                break;
            }
            let pu = self.eval((u + eps).min(1.0), v);
            let pm_u = self.eval((u - eps).max(0.0), v);
            let du_span = (u + eps).min(1.0) - (u - eps).max(0.0);

            let pv = self.eval(u, (v + eps).min(1.0));
            let pm_v = self.eval(u, (v - eps).max(0.0));
            let dv_span = (v + eps).min(1.0) - (v - eps).max(0.0);

            if du_span < 1e-9 || dv_span < 1e-9 {
                break;
            }

            let j00 = (pu.x - pm_u.x) / du_span;
            let j10 = (pu.y - pm_u.y) / du_span;
            let j01 = (pv.x - pm_v.x) / dv_span;
            let j11 = (pv.y - pm_v.y) / dv_span;

            let det = j00 * j11 - j01 * j10;
            if det.abs() < 1e-9 {
                break;
            }
            let du = (j11 * rx - j01 * ry) / det;
            let dv = (-j10 * rx + j00 * ry) / det;
            u = (u + du.clamp(-0.15, 0.15)).clamp(0.0, 1.0);
            v = (v + dv.clamp(-0.15, 0.15)).clamp(0.0, 1.0);
        }

        let final_p = self.eval(u, v);
        // Reject points far outside the mesh footprint
        let cell_span = self.pts[self.idx(0, 0)].dist(self.pts[self.idx(self.grid, self.grid)])
            / (self.grid as f64);
        if final_p.dist(target) <= cell_span.max(8.0) * 1.5 { Some((u, v)) } else { None }
    }
}

/// A traced horizontal text-line baseline span in full-resolution source coordinates.
#[derive(Debug, Clone)]
struct TextLineSpan {
    points: Vec<Pt>,
}

// =============================================================================
// Public Entry Point
// =============================================================================

/// Applies non-planar document dewarping (`-dewarp`) to `image`.
pub fn dewarp(image: &mut Image, config: &DewarpConfig) -> Result<(), MagickError> {
    let src_w = image.pixels.width();
    let src_h = image.pixels.height();
    if src_w < 8 || src_h < 8 {
        return Ok(());
    }

    // Prepare downscaled working RGB image for fast geometry analysis
    let max_dim = src_w.max(src_h);
    let (work_w, work_h) = if max_dim > MAX_WORK_DIM {
        let scale = f64::from(MAX_WORK_DIM) / f64::from(max_dim);
        (
            ((f64::from(src_w) * scale).round() as u32).max(16),
            ((f64::from(src_h) * scale).round() as u32).max(16),
        )
    } else {
        (src_w, src_h)
    };

    let mut work_dyn = DynamicImage::ImageRgb8(image.pixels.to_rgb8());
    if work_w != src_w || work_h != src_h {
        resize_to_exact(&mut work_dyn, work_w, work_h, Some(Filter::Triangle))?;
    }
    let work_rgb = work_dyn.to_rgb8();

    // Detect curved paper silhouette when mode uses borders
    let mut contour = match config.mode {
        DewarpMode::Book => None,
        DewarpMode::Auto | DewarpMode::Contour | DewarpMode::Fold | DewarpMode::Mesh => {
            detect_paper_contour(
                &work_rgb,
                src_w,
                src_h,
                config.contour_fit,
                config.background_model,
            )
        }
    };
    if let Some(c) = contour.as_mut() {
        c.apply_margin(config.margin, f64::from(src_w - 1), f64::from(src_h - 1));
    }

    // Detect fold crease if a paper silhouette is present
    let fold = contour
        .as_ref()
        .filter(|_| matches!(config.mode, DewarpMode::Auto | DewarpMode::Fold | DewarpMode::Mesh))
        .and_then(|c| detect_fold_crease(c, config.mode == DewarpMode::Fold));

    // Extract text-line baselines when needed (Book, Mesh, or Auto)
    let text_spans = match config.mode {
        DewarpMode::Contour | DewarpMode::Fold => Vec::new(),
        DewarpMode::Book | DewarpMode::Mesh | DewarpMode::Auto => {
            extract_text_line_spans(&work_rgb, src_w, src_h, contour.as_ref())
        }
    };

    // Build the backward-mapping WarpMesh and natural output size
    let (mesh, natural_w, natural_h) = match config.mode {
        DewarpMode::Contour => {
            if let Some(c) = &contour {
                let (nw, nh) = c.natural_arc_dimensions();
                let m = WarpMesh::from_fn(config.grid, |u, v| c.eval_coons(u, v));
                (m, nw, nh)
            } else {
                (identity_mesh(config.grid, src_w, src_h), f64::from(src_w), f64::from(src_h))
            }
        }
        DewarpMode::Fold => {
            if let Some(c) = &contour {
                if let Some(f) = &fold {
                    build_fold_mesh(c, f, config.grid)
                } else {
                    let (nw, nh) = c.natural_arc_dimensions();
                    let m = WarpMesh::from_fn(config.grid, |u, v| c.eval_coons(u, v));
                    (m, nw, nh)
                }
            } else {
                (identity_mesh(config.grid, src_w, src_h), f64::from(src_w), f64::from(src_h))
            }
        }
        DewarpMode::Book => build_book_textline_mesh(&text_spans, src_w, src_h, config.grid),
        DewarpMode::Mesh => {
            let (mut base_mesh, nw, nh) = if let Some(c) = &contour {
                if let Some(f) = &fold {
                    build_fold_mesh(c, f, config.grid)
                } else {
                    let (w, h) = c.natural_arc_dimensions();
                    (WarpMesh::from_fn(config.grid, |u, v| c.eval_coons(u, v)), w, h)
                }
            } else {
                build_book_textline_mesh(&text_spans, src_w, src_h, config.grid)
            };
            if contour.is_some() && !text_spans.is_empty() {
                refine_mesh_with_textlines(&mut base_mesh, &text_spans, true);
            }
            (base_mesh, nw, nh)
        }
        DewarpMode::Auto => {
            if let Some(c) = &contour {
                let (mut base_mesh, nw, nh) = if let Some(f) = &fold {
                    build_fold_mesh(c, f, config.grid)
                } else {
                    let (w, h) = c.natural_arc_dimensions();
                    (WarpMesh::from_fn(config.grid, |u, v| c.eval_coons(u, v)), w, h)
                };
                if text_spans.len() >= 2 {
                    refine_mesh_with_textlines(&mut base_mesh, &text_spans, true);
                }
                (base_mesh, nw, nh)
            } else if !text_spans.is_empty() {
                // Tightly cropped open book page -> automatic fallback to Book 3D textline mode
                build_book_textline_mesh(&text_spans, src_w, src_h, config.grid)
            } else {
                (identity_mesh(config.grid, src_w, src_h), f64::from(src_w), f64::from(src_h))
            }
        }
    };

    // Debug overlay mode: draw detected geometry & mesh directly onto the source image
    if config.debug_overlay {
        let overlay = render_debug_overlay(
            &image.pixels,
            contour.as_ref(),
            fold.as_ref(),
            &text_spans,
            &mesh,
        )?;
        image.pixels = DynamicImage::ImageRgba8(overlay);
        image.set_color_type_from_pixels();
        return Ok(());
    }

    let (dst_w, dst_h) = resolve_output_dimensions(natural_w, natural_h, config);
    image.pixels =
        warp_image_with_mesh(&image.pixels, dst_w, dst_h, &mesh, config.interp, config.background);

    if config.de_shadow {
        apply_color_preserving_deshadow(&mut image.pixels);
    }

    Ok(())
}

fn identity_mesh(grid: usize, src_w: u32, src_h: u32) -> WarpMesh {
    let max_x = f64::from(src_w.saturating_sub(1));
    let max_y = f64::from(src_h.saturating_sub(1));
    WarpMesh::from_fn(grid, |u, v| Pt::new(u * max_x, v * max_y))
}

fn resolve_output_dimensions(natural_w: f64, natural_h: f64, config: &DewarpConfig) -> (u32, u32) {
    if let Some((w, h)) = config.output_size {
        return (w.max(1), h.max(1));
    }

    let nw = natural_w.max(1.0);
    let nh = natural_h.max(1.0);

    match config.aspect {
        DewarpAspect::Auto => ((nw.round() as u32).max(1), (nh.round() as u32).max(1)),
        DewarpAspect::Ratio(ratio) => {
            // Preserve landscape/portrait orientation relative to natural page dimensions
            let target_ratio = if (nw > nh) != (ratio > 1.0) { 1.0 / ratio } else { ratio };
            // Keep roughly equal pixel area (natural density)
            let area = nw * nh;
            let w = (area * target_ratio).sqrt().round().max(1.0) as u32;
            let h = (area / target_ratio).sqrt().round().max(1.0) as u32;
            (w, h)
        }
    }
}

// =============================================================================
// 1. Border-Calibrated OKLab Page Segmentation & Curved Contour Tracing
// =============================================================================

fn detect_paper_contour(
    work_rgb: &RgbImage,
    full_w: u32,
    full_h: u32,
    contour_fit: ContourFit,
    bg_model: BackgroundModel,
) -> Option<PaperContour> {
    let (ww, wh) = work_rgb.dimensions();
    let w = ww as usize;
    let h = wh as usize;
    if w < 12 || h < 12 {
        return None;
    }

    let raw = work_rgb.as_raw();
    let mut lab_l = vec![0.0f32; w * h];
    let mut lab_a = vec![0.0f32; w * h];
    let mut lab_b = vec![0.0f32; w * h];

    for i in 0..(w * h) {
        let lab = oklab::srgb_to_oklab(oklab::Rgb::new(raw[i * 3], raw[i * 3 + 1], raw[i * 3 + 2]));
        lab_l[i] = lab.l;
        lab_a[i] = lab.a;
        lab_b[i] = lab.b;
    }

    // 1. Estimate interior light-paper prototype (bright, low-chroma neutral pixels in central 70%)
    let ix0 = (w * 15) / 100;
    let ix1 = (w * 85) / 100;
    let iy0 = (h * 15) / 100;
    let iy1 = (h * 85) / 100;

    let mut interior_scored: Vec<(f32, usize)> = Vec::with_capacity((ix1 - ix0) * (iy1 - iy0));
    for y in iy0..iy1 {
        for x in ix0..ix1 {
            let i = y * w + x;
            let chroma = (lab_a[i] * lab_a[i] + lab_b[i] * lab_b[i]).sqrt();
            // Paper whiteness strongly favors bright, neutral/low-chroma pixels over colored wood/shadows
            let whiteness = lab_l[i] - 1.5 * chroma;
            interior_scored.push((whiteness, i));
        }
    }
    interior_scored.sort_by(|a, b| a.0.total_cmp(&b.0));

    let top_start = (interior_scored.len() * 3) / 4;
    let top_slice = &interior_scored[top_start..];
    let mut p_ls: Vec<f32> = top_slice.iter().map(|&(_, i)| lab_l[i]).collect();
    let mut p_as: Vec<f32> = top_slice.iter().map(|&(_, i)| lab_a[i]).collect();
    let mut p_bs: Vec<f32> = top_slice.iter().map(|&(_, i)| lab_b[i]).collect();
    let paper_l = median_f32(&mut p_ls);
    let paper_a = median_f32(&mut p_as);
    let paper_b = median_f32(&mut p_bs);
    let paper_chroma = (paper_a * paper_a + paper_b * paper_b).sqrt();
    let paper_whiteness = paper_l - 1.5 * paper_chroma;

    // 2. Sample each of the 4 outer borders separately so uneven table lighting (e.g. darker top,
    //    brighter bottom on a wooden bench) gets an accurate prototype per side!
    let border_thickness = 4usize.min(w / 6).min(h / 6).max(1);
    let mut all_b_l = Vec::new();
    let mut all_b_a = Vec::new();
    let mut all_b_b = Vec::new();

    let mut edge_protos: Vec<(f32, f32, f32)> = Vec::with_capacity(5);
    let collect_edge = |xs: std::ops::Range<usize>,
                        ys: std::ops::Range<usize>,
                        all_l: &mut Vec<f32>,
                        all_a: &mut Vec<f32>,
                        all_b: &mut Vec<f32>|
     -> Option<(f32, f32, f32)> {
        let mut el = Vec::new();
        let mut ea = Vec::new();
        let mut eb = Vec::new();
        for y in ys {
            for x in xs.clone() {
                let i = y * w + x;
                el.push(lab_l[i]);
                ea.push(lab_a[i]);
                eb.push(lab_b[i]);
                all_l.push(lab_l[i]);
                all_a.push(lab_a[i]);
                all_b.push(lab_b[i]);
            }
        }
        if el.is_empty() {
            return None;
        }
        Some((median_f32(&mut el), median_f32(&mut ea), median_f32(&mut eb)))
    };

    for proto in [
        collect_edge(0..w, 0..border_thickness, &mut all_b_l, &mut all_b_a, &mut all_b_b),
        collect_edge(0..w, (h - border_thickness)..h, &mut all_b_l, &mut all_b_a, &mut all_b_b),
        collect_edge(0..border_thickness, 0..h, &mut all_b_l, &mut all_b_a, &mut all_b_b),
        collect_edge((w - border_thickness)..w, 0..h, &mut all_b_l, &mut all_b_a, &mut all_b_b),
    ]
    .into_iter()
    .flatten()
    {
        edge_protos.push(proto);
    }

    let med_l = median_f32(&mut all_b_l);
    let med_a = median_f32(&mut all_b_a);
    let med_b = median_f32(&mut all_b_b);
    let med_chroma = (med_a * med_a + med_b * med_b).sqrt();
    let border_whiteness = med_l - 1.5 * med_chroma;
    edge_protos.push((med_l, med_a, med_b));

    let lab_dist = |i: usize, tl: f32, ta: f32, tb: f32, l_w: f32, c_w: f32| -> f32 {
        let dl = (lab_l[i] - tl) * l_w;
        let da = (lab_a[i] - ta) * c_w;
        let db = (lab_b[i] - tb) * c_w;
        (dl * dl + da * da + db * db).sqrt()
    };

    // Filter out any edge prototype that is actually paper (e.g. if the page touches one border)
    let table_protos: Vec<(f32, f32, f32)> = edge_protos
        .iter()
        .copied()
        .filter(|&(tl, ta, tb)| {
            let dl = (tl - paper_l) * 0.85;
            let da = (ta - paper_a) * 3.0;
            let db = (tb - paper_b) * 3.0;
            (dl * dl + da * da + db * db).sqrt() > 0.08
        })
        .collect();

    // If every border matches the interior paper color, the image is tightly cropped (no desk visible)
    let is_light_paper_on_table =
        paper_whiteness > border_whiteness + 0.06 && !table_protos.is_empty();

    let mut mask = if bg_model == BackgroundModel::Uniform {
        // Uniform-background mode: model the outer border background eagerly so ANY non-background
        // color on the document (e.g. orange book bands, dark graphics, full-color covers) stays
        // included instead of requiring white paper!
        let bg_protos: Vec<(f32, f32, f32)> = edge_protos
            .iter()
            .copied()
            .filter(|&(tl, ta, tb)| {
                let dl = tl - med_l;
                let da = (ta - med_a) * 2.0;
                let db = (tb - med_b) * 2.0;
                (dl * dl + da * da + db * db).sqrt() <= 0.22
            })
            .collect();
        let active_protos =
            if bg_protos.is_empty() { vec![(med_l, med_a, med_b)] } else { bg_protos };

        let mut d_bg = vec![0.0f32; w * h];
        let mut max_d = 0.0f32;
        for (i, slot) in d_bg.iter_mut().enumerate() {
            let mut best = f32::INFINITY;
            for &(tl, ta, tb) in &active_protos {
                best = best.min(lab_dist(i, tl, ta, tb, 1.0, 2.2));
            }
            *slot = best;
            if best > max_d {
                max_d = best;
            }
        }
        if max_d < 0.08 {
            return None;
        }

        // Measure the border's own natural spread (85th percentile on the outer frame) so the
        // threshold hugs the uniform background ceiling rather than splitting colorful covers!
        let mut border_dists = Vec::new();
        for y in 0..h {
            for x in 0..w {
                if x < border_thickness
                    || x >= w - border_thickness
                    || y < border_thickness
                    || y >= h - border_thickness
                {
                    border_dists.push(d_bg[y * w + x]);
                }
            }
        }
        border_dists.sort_by(|a, b| a.total_cmp(b));
        let bg_p85 = if border_dists.is_empty() {
            0.03
        } else {
            border_dists[(border_dists.len() * 85) / 100]
        };

        let inv_max = 255.0 / max_d;
        let mut hist = [0u64; 256];
        for &d in &d_bg {
            let q = (d * inv_max).round().clamp(0.0, 255.0) as u8;
            hist[usize::from(q)] += 1;
        }
        let otsu_d = f32::from(compute_otsu_threshold(&hist)) / inv_max;
        let upper_cap = (otsu_d * 0.85).max(0.065);
        let thresh_d = (bg_p85 * 1.65 + 0.02).clamp(0.055, upper_cap.max(0.055));

        d_bg.iter().map(|&d| d > thresh_d).collect::<Vec<bool>>()
    } else if is_light_paper_on_table {
        // Two-prototype classification: pixel is paper iff strictly closer to paper than to ANY
        // table-edge prototype. Dark shadows on the table match the dark table edge and are far
        // from white paper, so they NEVER get misclassified as paper!
        let mut scores = vec![0.0f32; w * h];
        let mut min_s = f32::INFINITY;
        let mut max_s = f32::NEG_INFINITY;

        for (i, slot) in scores.iter_mut().enumerate() {
            let d_paper = lab_dist(i, paper_l, paper_a, paper_b, 0.85, 3.0);
            let mut d_table = f32::INFINITY;
            for &(tl, ta, tb) in &table_protos {
                d_table = d_table.min(lab_dist(i, tl, ta, tb, 0.85, 3.0));
            }
            let s = d_table - d_paper;
            *slot = s;
            if s < min_s {
                min_s = s;
            }
            if s > max_s {
                max_s = s;
            }
        }

        if max_s - min_s < 0.08 || max_s <= 0.02 {
            return None;
        }

        // Refine threshold near 0 via Otsu on scores, clamped safely above negative table scores
        let inv_span = 255.0 / (max_s - min_s);
        let mut hist = [0u64; 256];
        for &s in &scores {
            let q = ((s - min_s) * inv_span).round().clamp(0.0, 255.0) as u8;
            hist[usize::from(q)] += 1;
        }
        let otsu_s = min_s + f32::from(compute_otsu_threshold(&hist)) / inv_span;
        // Clamp threshold so background table pixels (s < 0) are never accepted as paper
        let thresh_s = otsu_s.clamp(0.0, max_s * 0.45);
        // Minimum lightness floor relative to paper prevents very dark shadows from joining paper
        let min_paper_l = (paper_l - 0.50).max(0.22);

        scores
            .iter()
            .enumerate()
            .map(|(i, &s)| s > thresh_s && lab_l[i] >= min_paper_l)
            .collect::<Vec<bool>>()
    } else {
        // Fallback for dark page on bright white table: distance from border median
        let mut dists = vec![0.0f32; w * h];
        let mut max_d = 0.0f32;
        for (i, slot) in dists.iter_mut().enumerate() {
            let d = lab_dist(i, med_l, med_a, med_b, 1.0, 1.8);
            *slot = d;
            if d > max_d {
                max_d = d;
            }
        }
        if max_d < 0.09 {
            return None;
        }
        let inv_max = 255.0 / max_d;
        let mut hist = [0u64; 256];
        for &d in &dists {
            let q = (d * inv_max).round().clamp(0.0, 255.0) as u8;
            hist[usize::from(q)] += 1;
        }
        let otsu_q = compute_otsu_threshold(&hist);
        let thresh_d = (f32::from(otsu_q) / inv_max).max(0.06);
        dists.iter().map(|&d| d > thresh_d).collect()
    };

    // Morphological opening (erode -> dilate) breaks thin glare/grain bridges on the table first,
    // then closing (dilate -> erode) bridges dark fold shadows & text near paper margins.
    mask = morph_erode(&mask, w, h, 2);
    mask = morph_dilate(&mask, w, h, 2);
    mask = morph_dilate(&mask, w, h, 3);
    mask = morph_erode(&mask, w, h, 3);

    // Flood-fill background inward from the 4 outer borders so interior dark text/shadows fill solidly
    let solid = fill_interior_holes(&mask, w, h);

    // Extract largest 4-connected foreground component
    let comp_mask = keep_largest_component(&solid, w, h)?;
    let fg_count = comp_mask.iter().filter(|&&v| v).count();
    let area_ratio = fg_count as f64 / (w * h) as f64;
    if !(0.08..=0.97).contains(&area_ratio) {
        return None;
    }

    // Trace ordered outer contour loop using Moore-neighbor tracing
    let raw_loop = trace_outer_contour(&comp_mask, w, h)?;
    if raw_loop.len() < 16 {
        return None;
    }

    // Gently smooth 1-pixel staircase steps while keeping sharp corners & fold notches intact
    let smoothed = smooth_closed_polyline(&raw_loop, 2);

    // Split closed contour into 4 ordered sides [TL->TR, TR->BR, BL->BR, TL->BL]
    let sx = f64::from(full_w - 1) / f64::from(ww - 1);
    let sy = f64::from(full_h - 1) / f64::from(wh - 1);
    let scaled: Vec<Pt> = smoothed.into_iter().map(|p| Pt::new(p.x * sx, p.y * sy)).collect();

    split_contour_into_four_sides(&scaled, contour_fit)
}

fn median_f32(vals: &mut [f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

fn compute_otsu_threshold(hist: &[u64; 256]) -> u8 {
    let total: f64 = hist.iter().sum::<u64>() as f64;
    if total == 0.0 {
        return 128;
    }
    let total_sum: f64 = hist.iter().enumerate().map(|(i, &c)| (i as f64) * (c as f64)).sum();
    let mut w_bg = 0.0f64;
    let mut sum_bg = 0.0f64;
    let mut best_var = -1.0f64;
    let mut best_t = 128u8;
    for (t, &c) in hist.iter().enumerate() {
        w_bg += c as f64;
        if w_bg == 0.0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg == 0.0 {
            break;
        }
        sum_bg += (t as f64) * (c as f64);
        let mean_bg = sum_bg / w_bg;
        let mean_fg = (total_sum - sum_bg) / w_fg;
        let diff = mean_bg - mean_fg;
        let var = w_bg * w_fg * diff * diff;
        if var > best_var {
            best_var = var;
            best_t = t as u8;
        }
    }
    best_t
}

fn morph_dilate(mask: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut tmp = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            tmp[y * w + x] = (x0..=x1).any(|xx| mask[y * w + xx]);
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            out[y * w + x] = (y0..=y1).any(|yy| tmp[yy * w + x]);
        }
    }
    out
}

fn morph_erode(mask: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    let mut tmp = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            tmp[y * w + x] = (x0..=x1).all(|xx| mask[y * w + xx]);
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            out[y * w + x] = (y0..=y1).all(|yy| tmp[yy * w + x]);
        }
    }
    out
}

fn fill_interior_holes(mask: &[bool], w: usize, h: usize) -> Vec<bool> {
    let mut exterior = vec![false; w * h];
    let mut queue = Vec::new();

    let push_if_bg =
        |x: usize, y: usize, exterior: &mut [bool], queue: &mut Vec<(usize, usize)>| {
            let idx = y * w + x;
            if !mask[idx] && !exterior[idx] {
                exterior[idx] = true;
                queue.push((x, y));
            }
        };

    for x in 0..w {
        push_if_bg(x, 0, &mut exterior, &mut queue);
        push_if_bg(x, h - 1, &mut exterior, &mut queue);
    }
    for y in 0..h {
        push_if_bg(0, y, &mut exterior, &mut queue);
        push_if_bg(w - 1, y, &mut exterior, &mut queue);
    }

    let mut head = 0;
    while head < queue.len() {
        let (x, y) = queue[head];
        head += 1;
        if x > 0 {
            push_if_bg(x - 1, y, &mut exterior, &mut queue);
        }
        if x + 1 < w {
            push_if_bg(x + 1, y, &mut exterior, &mut queue);
        }
        if y > 0 {
            push_if_bg(x, y - 1, &mut exterior, &mut queue);
        }
        if y + 1 < h {
            push_if_bg(x, y + 1, &mut exterior, &mut queue);
        }
    }

    exterior.into_iter().map(|ext| !ext).collect()
}

fn keep_largest_component(mask: &[bool], w: usize, h: usize) -> Option<Vec<bool>> {
    let mut visited = vec![false; w * h];
    let mut best_indices: Vec<usize> = Vec::new();
    let mut queue = Vec::new();

    for y in 0..h {
        for x in 0..w {
            let start = y * w + x;
            if !mask[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.clear();
            queue.push((x, y));
            let mut comp = Vec::new();
            let mut head = 0;
            while head < queue.len() {
                let (cx, cy) = queue[head];
                head += 1;
                comp.push(cy * w + cx);
                for (nx, ny) in
                    [(cx.wrapping_sub(1), cy), (cx + 1, cy), (cx, cy.wrapping_sub(1)), (cx, cy + 1)]
                {
                    if nx < w && ny < h {
                        let ni = ny * w + nx;
                        if mask[ni] && !visited[ni] {
                            visited[ni] = true;
                            queue.push((nx, ny));
                        }
                    }
                }
            }
            if comp.len() > best_indices.len() {
                best_indices = comp;
            }
        }
    }

    if best_indices.is_empty() {
        return None;
    }

    let mut out = vec![false; w * h];
    for idx in best_indices {
        out[idx] = true;
    }
    Some(out)
}

/// Traces the ordered outer boundary of a single foreground component via Moore-neighbor tracing.
fn trace_outer_contour(mask: &[bool], w: usize, h: usize) -> Option<Vec<Pt>> {
    // Pad mask by 1 pixel of false border so Moore tracing never hits image bounds
    let pw = w + 2;
    let ph = h + 2;
    let mut pad = vec![false; pw * ph];
    let mut start: Option<(usize, usize)> = None;

    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                pad[(y + 1) * pw + (x + 1)] = true;
                if start.is_none() {
                    start = Some((x + 1, y + 1));
                }
            }
        }
    }
    let (sx, sy) = start?;

    // 8-neighborhood clockwise starting from West
    const DIRS: [(isize, isize); 8] =
        [(-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1)];

    let mut contour = Vec::with_capacity(w + h);
    let mut cx = sx;
    let mut cy = sy;
    // We entered `(sx, sy)` from its West neighbor `(sx - 1, sy)` which is guaranteed false
    let mut back_dir = 0usize;
    let max_steps = (w + h) * 8;

    for step in 0..max_steps {
        contour.push(Pt::new((cx - 1) as f64, (cy - 1) as f64));

        // Search clockwise starting from the neighbor immediately after back_dir
        let mut found = None;
        for offset in 1..=8 {
            let dir = (back_dir + offset) % 8;
            let nx = (cx as isize + DIRS[dir].0) as usize;
            let ny = (cy as isize + DIRS[dir].1) as usize;
            if pad[ny * pw + nx] {
                found = Some((nx, ny, dir));
                break;
            }
        }

        let Some((nx, ny, enter_dir)) = found else {
            break;
        };

        // The previous background pixel relative to `(nx, ny)` is opposite of `(enter_dir - 1)`
        back_dir = (enter_dir + 4) % 8;
        cx = nx;
        cy = ny;

        if step > 2 && cx == sx && cy == sy {
            break;
        }
    }

    Some(contour)
}

fn smooth_closed_polyline(pts: &[Pt], radius: usize) -> Vec<Pt> {
    let n = pts.len();
    if n < 2 * radius + 1 || radius == 0 {
        return pts.to_vec();
    }
    let denom = (2 * radius + 1) as f64;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut sx = 0.0;
        let mut sy = 0.0;
        for offset in -(radius as isize)..=(radius as isize) {
            let idx = (i as isize + offset).rem_euclid(n as isize) as usize;
            sx += pts[idx].x;
            sy += pts[idx].y;
        }
        out.push(Pt::new(sx / denom, sy / denom));
    }
    out
}

/// Computes the 2D convex hull of `pts` via Andrew's monotone chain, returning indices into `pts`
/// ordered clockwise in image coordinates (`+y` down).
fn convex_hull_indices(pts: &[Pt]) -> Vec<usize> {
    if pts.len() <= 3 {
        return (0..pts.len()).collect();
    }

    let mut order: Vec<usize> = (0..pts.len()).collect();
    order.sort_by(|&a, &b| {
        pts[a].x.total_cmp(&pts[b].x).then_with(|| pts[a].y.total_cmp(&pts[b].y))
    });

    let cross =
        |o: Pt, a: Pt, b: Pt| -> f64 { (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x) };

    let mut lower = Vec::new();
    for &idx in &order {
        while lower.len() >= 2
            && cross(pts[lower[lower.len() - 2]], pts[lower[lower.len() - 1]], pts[idx]) <= 0.0
        {
            lower.pop();
        }
        lower.push(idx);
    }

    let mut upper = Vec::new();
    for &idx in order.iter().rev() {
        while upper.len() >= 2
            && cross(pts[upper[upper.len() - 2]], pts[upper[upper.len() - 1]], pts[idx]) <= 0.0
        {
            upper.pop();
        }
        upper.push(idx);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);

    // Ensure clockwise orientation in image coordinates (+y down -> signed area > 0)
    let m = lower.len();
    let mut area = 0.0;
    for i in 0..m {
        let a = pts[lower[i]];
        let b = pts[lower[(i + 1) % m]];
        area += a.x * b.y - b.x * a.y;
    }
    if area < 0.0 {
        lower.reverse();
    }
    lower
}

#[inline]
fn quad_area(a: Pt, b: Pt, c: Pt, d: Pt) -> f64 {
    0.5 * ((a.x * b.y - b.x * a.y)
        + (b.x * c.y - c.x * b.y)
        + (c.x * d.y - d.x * c.y)
        + (d.x * a.y - a.x * d.y))
        .abs()
}

/// Finds the 4 dominant paper corners on the convex hull by maximizing inscribed quadrilateral area,
/// ordered canonically as `[TL, TR, BR, BL]` in clockwise contour order.
fn find_paper_corners_on_hull(ordered: &[Pt]) -> Option<[usize; 4]> {
    let hull = convex_hull_indices(ordered);
    let h = hull.len();
    if h < 4 {
        return None;
    }

    // Initialize with 4 evenly spaced hull vertices, then greedily maximize quad area
    let mut q = [0usize, h / 4, h / 2, (3 * h) / 4];

    for _pass in 0..4 {
        let mut improved = false;
        for slot in 0..4 {
            let prev = q[(slot + 3) % 4];
            let next = q[(slot + 1) % 4];
            let mut best_pos = q[slot];
            let mut best_area = quad_area(
                ordered[hull[q[0]]],
                ordered[hull[q[1]]],
                ordered[hull[q[2]]],
                ordered[hull[q[3]]],
            );

            let mut cand = (prev + 1) % h;
            while cand != next {
                let mut trial = q;
                trial[slot] = cand;
                let area = quad_area(
                    ordered[hull[trial[0]]],
                    ordered[hull[trial[1]]],
                    ordered[hull[trial[2]]],
                    ordered[hull[trial[3]]],
                );
                if area > best_area + 1e-6 {
                    best_area = area;
                    best_pos = cand;
                    improved = true;
                }
                cand = (cand + 1) % h;
            }
            q[slot] = best_pos;
        }
        if !improved {
            break;
        }
    }

    // Map hull positions back to indices in `ordered` and sort into cyclic order along `ordered`
    let mut contour_idxs = [hull[q[0]], hull[q[1]], hull[q[2]], hull[q[3]]];
    contour_idxs.sort_unstable();
    // Reject duplicates
    if contour_idxs.windows(2).any(|w| w[0] == w[1]) {
        return None;
    }

    // Rotate so index 0 is Top-Left (minimizing x + y) while preserving clockwise contour order
    let tl_slot = (0..4)
        .min_by(|&a, &b| {
            let pa = ordered[contour_idxs[a]];
            let pb = ordered[contour_idxs[b]];
            (pa.x + pa.y).total_cmp(&(pb.x + pb.y))
        })
        .unwrap_or(0);

    Some([
        contour_idxs[tl_slot],
        contour_idxs[(tl_slot + 1) % 4],
        contour_idxs[(tl_slot + 2) % 4],
        contour_idxs[(tl_slot + 3) % 4],
    ])
}

/// Evaluates an endpoint-pinned V-hinge basis function `tri(t; t_fold)` in `[0, 1]`.
#[inline]
fn eval_hinge_basis(t: f64, t_fold: f64) -> f64 {
    if t <= t_fold {
        if t_fold > 1e-9 { t / t_fold } else { 0.0 }
    } else if 1.0 - t_fold > 1e-9 {
        (1.0 - t) / (1.0 - t_fold)
    } else {
        0.0
    }
}

/// Fits a regularized paper-shape edge curve (`straight`, smooth endpoint-pinned cubic
/// `t(1-t)(a + b*t)`, or 2-segment V-hinge) to a raw traced side, using outer-envelope binning
/// and asymmetric IRLS so localized inward bites (blobs, stains, shadows, fingers on page margins)
/// are bridged smoothly instead of carved into.
fn fit_paper_edge(raw_side: &[Pt], page_centroid: Pt) -> ArcCurve {
    if raw_side.len() < 3 {
        return ArcCurve::from_polyline(raw_side, CURVE_SAMPLES);
    }

    let p0 = raw_side[0];
    let p1 = *raw_side.last().unwrap();
    let dx = p1.x - p0.x;
    let dy = p1.y - p0.y;
    let chord = (dx * dx + dy * dy).sqrt();
    if chord < 4.0 {
        return ArcCurve::from_polyline(raw_side, CURVE_SAMPLES);
    }

    let tx = dx / chord;
    let ty = dy / chord;
    let mid = p0.lerp(p1, 0.5);
    // Outward unit normal points AWAY from page_centroid (d > 0 = outward, d < 0 = inward bite)
    let mut nx = -ty;
    let mut ny = tx;
    if (mid.x - page_centroid.x) * nx + (mid.y - page_centroid.y) * ny < 0.0 {
        nx = -nx;
        ny = -ny;
    }

    // Bin edge samples along t in [0, 1] and keep the outermost point (max d) per bin to strip overhangs
    const BINS: usize = 64;
    let mut bin_t = [0.0f64; BINS];
    let mut bin_d = [f64::NEG_INFINITY; BINS];

    for &p in raw_side {
        let rx = p.x - p0.x;
        let ry = p.y - p0.y;
        let t = (rx * tx + ry * ty) / chord;
        if !(-0.02..=1.02).contains(&t) {
            continue;
        }
        let tc = t.clamp(0.0, 1.0);
        let d = rx * nx + ry * ny;
        let b = ((tc * (BINS - 1) as f64).round() as usize).min(BINS - 1);
        if d > bin_d[b] {
            bin_d[b] = d;
            bin_t[b] = tc;
        }
    }

    let samples: Vec<(f64, f64)> =
        (0..BINS).filter(|&b| bin_d[b].is_finite()).map(|b| (bin_t[b], bin_d[b])).collect();

    if samples.len() < 6 {
        return ArcCurve::from_polyline(&[p0, p1], CURVE_SAMPLES);
    }

    let tol = (chord * 0.022).clamp(2.5, 10.0);

    // 1. Model 1: Straight paper edge check (Occam's razor — prevents carving into margin blobs!)
    // If >= 58% of edge bins sit cleanly on the straight chord and <= 15% bulge outward, keep straight.
    let straight_inliers = samples.iter().filter(|&&(_, d)| d.abs() <= tol).count();
    let outward_bulge = samples.iter().filter(|&&(_, d)| d > tol * 1.4).count();
    let n_samp = samples.len();
    if straight_inliers * 100 >= n_samp * 58 && outward_bulge * 100 <= n_samp * 15 {
        return ArcCurve::from_polyline(&[p0, p1], CURVE_SAMPLES);
    }

    // 2. Model 2: Endpoint-pinned smooth cubic `d(t) = t * (1 - t) * (a + b * t)` via asymmetric IRLS
    let mut weights = vec![1.0f64; n_samp];
    let mut a_coeff = 0.0f64;
    let mut b_coeff = 0.0f64;

    for iter in 0..7 {
        let mut s00 = 1e-6;
        let mut s01 = 0.0;
        let mut s11 = 1e-6;
        let mut r0 = 0.0;
        let mut r1 = 0.0;

        for (idx, &(t, d)) in samples.iter().enumerate() {
            let w = weights[idx];
            let phi0 = t * (1.0 - t);
            let phi1 = phi0 * t;
            s00 += w * phi0 * phi0;
            s01 += w * phi0 * phi1;
            s11 += w * phi1 * phi1;
            r0 += w * phi0 * d;
            r1 += w * phi1 * d;
        }
        let det = s00 * s11 - s01 * s01;
        if det.abs() < 1e-12 {
            break;
        }
        a_coeff = (s11 * r0 - s01 * r1) / det;
        b_coeff = (-s01 * r0 + s00 * r1) / det;

        if iter < 6 {
            let mut abs_res: Vec<f32> = samples
                .iter()
                .map(|&(t, d)| {
                    let pred = t * (1.0 - t) * (a_coeff + b_coeff * t);
                    (d - pred).abs() as f32
                })
                .collect();
            let scale = (f64::from(median_f32(&mut abs_res)) * 1.4826).max(tol * 0.5);

            for (idx, &(t, d)) in samples.iter().enumerate() {
                let pred = t * (1.0 - t) * (a_coeff + b_coeff * t);
                let res = d - pred;
                if res < -1.5 * scale {
                    // Strong inward bite below smooth paper envelope -> aggressively reject blob outlier
                    let z = res / scale;
                    weights[idx] = 0.02 / (1.0 + z * z);
                } else if res.abs() > 1.5 * scale {
                    weights[idx] = (1.5 * scale) / res.abs();
                } else {
                    weights[idx] = 1.0;
                }
            }
        }
    }

    let eval_cubic_edge = |t: f64| -> f64 { t * (1.0 - t) * (a_coeff + b_coeff * t) };
    let mut cubic_res: Vec<f32> =
        samples.iter().map(|&(t, d)| (d - eval_cubic_edge(t)).abs() as f32).collect();
    let cubic_mad = f64::from(median_f32(&mut cubic_res));

    // 3. Model 3: Endpoint-pinned 2-segment V-hinge `d(t) = h * tri(t; t_fold)` via asymmetric IRLS
    let mut best_hinge_mad = f64::INFINITY;
    let mut best_hinge_t = 0.5f64;
    let mut best_hinge_h = 0.0f64;

    for fold_step in 5..=20 {
        let tf = fold_step as f64 * 0.04; // 0.20 .. 0.80
        let mut hw = vec![1.0f64; n_samp];
        let mut h_val = 0.0f64;

        for iter in 0..5 {
            let mut num = 0.0;
            let mut den = 1e-6;
            for (idx, &(t, d)) in samples.iter().enumerate() {
                let b = eval_hinge_basis(t, tf);
                num += hw[idx] * b * d;
                den += hw[idx] * b * b;
            }
            h_val = num / den;

            if iter < 4 {
                let mut abs_r: Vec<f32> = samples
                    .iter()
                    .map(|&(t, d)| (d - h_val * eval_hinge_basis(t, tf)).abs() as f32)
                    .collect();
                let sc = (f64::from(median_f32(&mut abs_r)) * 1.4826).max(tol * 0.5);
                for (idx, &(t, d)) in samples.iter().enumerate() {
                    let res = d - h_val * eval_hinge_basis(t, tf);
                    if res < -1.5 * sc {
                        let z = res / sc;
                        hw[idx] = 0.02 / (1.0 + z * z);
                    } else if res.abs() > 1.5 * sc {
                        hw[idx] = (1.5 * sc) / res.abs();
                    } else {
                        hw[idx] = 1.0;
                    }
                }
            }
        }

        let mut h_res: Vec<f32> = samples
            .iter()
            .map(|&(t, d)| (d - h_val * eval_hinge_basis(t, tf)).abs() as f32)
            .collect();
        let h_mad = f64::from(median_f32(&mut h_res));
        if h_mad < best_hinge_mad {
            best_hinge_mad = h_mad;
            best_hinge_t = tf;
            best_hinge_h = h_val;
        }
    }

    // Choose V-hinge only if it meaningfully beats smooth cubic on a genuine sharp fold
    let use_hinge = best_hinge_h.abs() > tol * 1.5 && best_hinge_mad < cubic_mad * 0.85;

    let fitted_pts: Vec<Pt> = (0..CURVE_SAMPLES)
        .map(|k| {
            let t = k as f64 / (CURVE_SAMPLES - 1) as f64;
            let d = if use_hinge {
                best_hinge_h * eval_hinge_basis(t, best_hinge_t)
            } else {
                eval_cubic_edge(t)
            };
            let base = p0.lerp(p1, t);
            Pt::new(base.x + d * nx, base.y + d * ny)
        })
        .collect();

    ArcCurve::from_polyline(&fitted_pts, CURVE_SAMPLES)
}

/// Splits an ordered closed paper boundary loop into 4 ordered sides `[top, bottom, left, right]`.
fn split_contour_into_four_sides(loop_pts: &[Pt], contour_fit: ContourFit) -> Option<PaperContour> {
    let n = loop_pts.len();
    if n < 12 {
        return None;
    }

    // Ensure clockwise orientation in image coordinates (+y down -> signed area > 0)
    let mut signed_area = 0.0f64;
    for i in 0..n {
        let a = loop_pts[i];
        let b = loop_pts[(i + 1) % n];
        signed_area += a.x * b.y - b.x * a.y;
    }
    let ordered: Vec<Pt> = if signed_area >= 0.0 {
        loop_pts.to_vec()
    } else {
        loop_pts.iter().rev().copied().collect()
    };

    // Locate the 4 paper corners via convex-hull max-area inscribed quad (with extreme-projection fallback)
    let [i_tl, i_tr, i_br, i_bl] = find_paper_corners_on_hull(&ordered).unwrap_or_else(|| {
        let mut i_tl = 0usize;
        let mut i_tr = 0usize;
        let mut i_br = 0usize;
        let mut i_bl = 0usize;
        let mut min_sum = f64::INFINITY;
        let mut max_sum = f64::NEG_INFINITY;
        let mut max_diff = f64::NEG_INFINITY;
        let mut min_diff = f64::INFINITY;
        for (i, &p) in ordered.iter().enumerate() {
            let sum = p.x + p.y;
            let diff = p.x - p.y;
            if sum < min_sum {
                min_sum = sum;
                i_tl = i;
            }
            if sum > max_sum {
                max_sum = sum;
                i_br = i;
            }
            if diff > max_diff {
                max_diff = diff;
                i_tr = i;
            }
            if diff < min_diff {
                min_diff = diff;
                i_bl = i;
            }
        }
        [i_tl, i_tr, i_br, i_bl]
    });

    // Extract cyclic slices TL -> TR -> BR -> BL -> TL
    let slice_cyclic = |start: usize, end: usize| -> Vec<Pt> {
        let mut pts = Vec::new();
        let mut idx = start;
        loop {
            pts.push(ordered[idx]);
            if idx == end {
                break;
            }
            idx = (idx + 1) % n;
            if pts.len() > n + 1 {
                break;
            }
        }
        pts
    };

    let top_pts = slice_cyclic(i_tl, i_tr);
    let right_pts = slice_cyclic(i_tr, i_br);
    let mut bottom_pts = slice_cyclic(i_br, i_bl);
    let mut left_pts = slice_cyclic(i_bl, i_tl);

    // Validate all 4 sides have non-trivial length and do not wrap degenerately
    if top_pts.len() < 3 || right_pts.len() < 3 || bottom_pts.len() < 3 || left_pts.len() < 3 {
        return None;
    }
    if top_pts.len() + right_pts.len() + bottom_pts.len() + left_pts.len() > n + 8 {
        return None;
    }

    // Orient bottom left-to-right (BL -> BR) and left top-to-bottom (TL -> BL)
    bottom_pts.reverse();
    left_pts.reverse();

    let corners = [ordered[i_tl], ordered[i_tr], ordered[i_br], ordered[i_bl]];
    let centroid = Pt::new(
        (corners[0].x + corners[1].x + corners[2].x + corners[3].x) * 0.25,
        (corners[0].y + corners[1].y + corners[2].y + corners[3].y) * 0.25,
    );

    let (top, bottom, left, right) = match contour_fit {
        ContourFit::Paper => (
            fit_paper_edge(&top_pts, centroid),
            fit_paper_edge(&bottom_pts, centroid),
            fit_paper_edge(&left_pts, centroid),
            fit_paper_edge(&right_pts, centroid),
        ),
        ContourFit::Exact => (
            ArcCurve::from_polyline(&top_pts, CURVE_SAMPLES),
            ArcCurve::from_polyline(&bottom_pts, CURVE_SAMPLES),
            ArcCurve::from_polyline(&left_pts, CURVE_SAMPLES),
            ArcCurve::from_polyline(&right_pts, CURVE_SAMPLES),
        ),
    };

    Some(PaperContour { top, bottom, left, right, corners })
}

// =============================================================================
// 2. Sharp Fold / Crease Detection & Piecewise Panel Unwarping
// =============================================================================

/// Finds maximum perpendicular deviation along `curve` in `[0.18, 0.82]` relative to its chord.
fn find_curve_fold_peak(curve: &ArcCurve) -> (f64, f64) {
    let p0 = curve.eval(0.0);
    let p1 = curve.eval(1.0);
    let dx = p1.x - p0.x;
    let dy = p1.y - p0.y;
    let chord = (dx * dx + dy * dy).sqrt();
    if chord < 1e-6 {
        return (0.5, 0.0);
    }

    let mut best_t = 0.5;
    let mut best_ratio = 0.0;
    for k in 18..=82 {
        let t = k as f64 / 100.0;
        let p = curve.eval(t);
        // Signed perpendicular distance from chord line p0 -> p1
        let perp = ((p.x - p0.x) * dy - (p.y - p0.y) * dx).abs() / chord;
        let ratio = perp / chord;
        if ratio > best_ratio {
            best_ratio = ratio;
            best_t = t;
        }
    }

    (best_t, best_ratio)
}

/// Detects a vertical or horizontal sharp fold crease from opposing curved paper edges.
fn detect_fold_crease(contour: &PaperContour, force_best: bool) -> Option<FoldCrease> {
    let (u_top, dev_top) = find_curve_fold_peak(&contour.top);
    let (u_bot, dev_bot) = find_curve_fold_peak(&contour.bottom);
    let vert_strength = dev_top.min(dev_bot);
    let vert_aligned = (u_top - u_bot).abs() < 0.22;

    let (v_left, dev_left) = find_curve_fold_peak(&contour.left);
    let (v_right, dev_right) = find_curve_fold_peak(&contour.right);
    let horiz_strength = dev_left.min(dev_right);
    let horiz_aligned = (v_left - v_right).abs() < 0.22;

    let min_threshold = if force_best { 0.008 } else { 0.022 };

    let vert_score = if vert_aligned { vert_strength } else { 0.0 };
    let horiz_score = if horiz_aligned { horiz_strength } else { 0.0 };

    if vert_score >= horiz_score && vert_score >= min_threshold {
        let p_top = contour.top.eval(u_top);
        let p_bot = contour.bottom.eval(u_bot);
        // Build interior crease curve interpolating edge curvature smoothly between left and right sides
        let mut pts = Vec::with_capacity(CURVE_SAMPLES);
        for k in 0..CURVE_SAMPLES {
            let v = k as f64 / (CURVE_SAMPLES - 1) as f64;
            let u_at_v = u_top + v * (u_bot - u_top);
            let straight = p_top.lerp(p_bot, v);
            let coons_pt = contour.eval_coons(u_at_v, v);
            // Blend 75% straight crease line + 25% Coons curvature so sharp folds remain crisp
            pts.push(straight.lerp(coons_pt, 0.25));
        }
        Some(FoldCrease::Vertical {
            u_top,
            u_bot,
            curve: ArcCurve::from_polyline(&pts, CURVE_SAMPLES),
        })
    } else if horiz_score > vert_score && horiz_score >= min_threshold {
        let p_left = contour.left.eval(v_left);
        let p_right = contour.right.eval(v_right);
        let mut pts = Vec::with_capacity(CURVE_SAMPLES);
        for k in 0..CURVE_SAMPLES {
            let u = k as f64 / (CURVE_SAMPLES - 1) as f64;
            let v_at_u = v_left + u * (v_right - v_left);
            let straight = p_left.lerp(p_right, u);
            let coons_pt = contour.eval_coons(u, v_at_u);
            pts.push(straight.lerp(coons_pt, 0.25));
        }
        Some(FoldCrease::Horizontal {
            v_left,
            v_right,
            curve: ArcCurve::from_polyline(&pts, CURVE_SAMPLES),
        })
    } else {
        None
    }
}

/// Builds a piecewise arc-length Coons mesh split cleanly along the detected fold crease.
fn build_fold_mesh(contour: &PaperContour, fold: &FoldCrease, grid: usize) -> (WarpMesh, f64, f64) {
    match fold {
        FoldCrease::Vertical { u_top, u_bot, curve } => {
            let (top_l, top_r) = contour.top.split(*u_top, CURVE_SAMPLES);
            let (bot_l, bot_r) = contour.bottom.split(*u_bot, CURVE_SAMPLES);

            let p_top = curve.eval(0.0);
            let p_bot = curve.eval(1.0);

            let left_panel = PaperContour {
                top: top_l,
                bottom: bot_l,
                left: contour.left.clone(),
                right: curve.clone(),
                corners: [contour.corners[0], p_top, p_bot, contour.corners[3]],
            };
            let right_panel = PaperContour {
                top: top_r,
                bottom: bot_r,
                left: curve.clone(),
                right: contour.right.clone(),
                corners: [p_top, contour.corners[1], contour.corners[2], p_bot],
            };

            let (wl, hl) = left_panel.natural_arc_dimensions();
            let (wr, hr) = right_panel.natural_arc_dimensions();
            let total_w = (wl + wr).max(1.0);
            let total_h = hl.max(hr).max(1.0);
            let split_u = (wl / total_w).clamp(0.1, 0.9);

            let mesh = WarpMesh::from_fn(grid, |u, v| {
                if u <= split_u {
                    left_panel.eval_coons(u / split_u, v)
                } else {
                    right_panel.eval_coons((u - split_u) / (1.0 - split_u), v)
                }
            });
            (mesh, total_w, total_h)
        }
        FoldCrease::Horizontal { v_left, v_right, curve } => {
            let (left_t, left_b) = contour.left.split(*v_left, CURVE_SAMPLES);
            let (right_t, right_b) = contour.right.split(*v_right, CURVE_SAMPLES);

            let p_left = curve.eval(0.0);
            let p_right = curve.eval(1.0);

            let top_panel = PaperContour {
                top: contour.top.clone(),
                bottom: curve.clone(),
                left: left_t,
                right: right_t,
                corners: [contour.corners[0], contour.corners[1], p_right, p_left],
            };
            let bot_panel = PaperContour {
                top: curve.clone(),
                bottom: contour.bottom.clone(),
                left: left_b,
                right: right_b,
                corners: [p_left, p_right, contour.corners[2], contour.corners[3]],
            };

            let (wt, ht) = top_panel.natural_arc_dimensions();
            let (wb, hb) = bot_panel.natural_arc_dimensions();
            let total_w = wt.max(wb).max(1.0);
            let total_h = (ht + hb).max(1.0);
            let split_v = (ht / total_h).clamp(0.1, 0.9);

            let mesh = WarpMesh::from_fn(grid, |u, v| {
                if v <= split_v {
                    top_panel.eval_coons(u, v / split_v)
                } else {
                    bot_panel.eval_coons(u, (v - split_v) / (1.0 - split_v))
                }
            });
            (mesh, total_w, total_h)
        }
    }
}

// =============================================================================
// 3. Text-Line Baseline Tracing (Wolf-Jolion) & Book 3D Surface Dewarp
// =============================================================================

#[derive(Debug, Clone, Copy)]
struct CharBox {
    cx: f64,
    cy: f64,
    h: f64,
}

/// Extracts curved horizontal text-line baselines using Wolf-Jolion adaptive foreground ink detection.
fn extract_text_line_spans(
    work_rgb: &RgbImage,
    full_w: u32,
    full_h: u32,
    contour: Option<&PaperContour>,
) -> Vec<TextLineSpan> {
    let (ww, wh) = work_rgb.dimensions();
    let w = ww as usize;
    let h = wh as usize;
    if w < 24 || h < 24 {
        return Vec::new();
    }

    let mut gray = GrayImage::new(ww, wh);
    for (dst, src) in gray.as_mut().iter_mut().zip(work_rgb.as_raw().as_chunks::<3>().0) {
        let l =
            0.2126 * f64::from(src[0]) + 0.7152 * f64::from(src[1]) + 0.0722 * f64::from(src[2]);
        *dst = l.round().clamp(0.0, 255.0) as u8;
    }

    let wj_cfg = WolfJolionConfig { window_size: 15, k: 0.45 };
    let stats = compute_wolf_jolion_stats(&gray, &wj_cfg);
    let raw = gray.as_raw();

    // Foreground ink mask (adaptive Wolf-Jolion + mild contrast floor to skip uniform noise)
    let mut ink = vec![false; w * h];
    for i in 0..(w * h) {
        let v = f64::from(raw[i]);
        if v + 10.0 < stats.thresholds[i] && stats.normalized_std_dev[i] > 0.08 {
            ink[i] = true;
        }
    }

    // Slight horizontal dilation bridges split glyphs into word/character blobs cleanly
    let mut bridged = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            bridged[y * w + x] = (x0..=x1).any(|xx| ink[y * w + xx]);
        }
    }

    let sx = f64::from(full_w - 1) / f64::from(ww - 1);
    let sy = f64::from(full_h - 1) / f64::from(wh - 1);

    // Optional bounding box filter from detected paper contour so desk clutter is ignored
    let (min_x, max_x, min_y, max_y) = if let Some(c) = contour {
        let mut lx = f64::INFINITY;
        let mut rx = f64::NEG_INFINITY;
        let mut ty = f64::INFINITY;
        let mut by = f64::NEG_INFINITY;
        for pt in c.top.samples.iter().chain(c.bottom.samples.iter()) {
            lx = lx.min(pt.x);
            rx = rx.max(pt.x);
            ty = ty.min(pt.y);
            by = by.max(pt.y);
        }
        (lx + 4.0, rx - 4.0, ty + 4.0, by - 4.0)
    } else {
        (2.0, f64::from(full_w) - 2.0, 2.0, f64::from(full_h) - 2.0)
    };

    // Connected components -> character/word bounding boxes
    let mut visited = vec![false; w * h];
    let mut queue = Vec::new();
    let mut boxes = Vec::new();
    let max_box_h = (h as f64) * 0.12;
    let max_box_w = (w as f64) * 0.45;

    for y in 0..h {
        for x in 0..w {
            let start = y * w + x;
            if !bridged[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.clear();
            queue.push((x, y));
            let mut head = 0;
            let mut bx0 = x;
            let mut bx1 = x;
            let mut by0 = y;
            let mut by1 = y;
            let mut area = 0usize;

            while head < queue.len() {
                let (cx, cy) = queue[head];
                head += 1;
                area += 1;
                bx0 = bx0.min(cx);
                bx1 = bx1.max(cx);
                by0 = by0.min(cy);
                by1 = by1.max(cy);
                for (nx, ny) in
                    [(cx.wrapping_sub(1), cy), (cx + 1, cy), (cx, cy.wrapping_sub(1)), (cx, cy + 1)]
                {
                    if nx < w && ny < h {
                        let ni = ny * w + nx;
                        if bridged[ni] && !visited[ni] {
                            visited[ni] = true;
                            queue.push((nx, ny));
                        }
                    }
                }
            }

            let bw = (bx1 - bx0 + 1) as f64;
            let bh = (by1 - by0 + 1) as f64;
            if area >= 4 && bh >= 2.0 && bh <= max_box_h && bw >= 2.0 && bw <= max_box_w {
                let cx_full = ((bx0 + bx1) as f64 * 0.5) * sx;
                let cy_full = ((by0 + by1) as f64 * 0.5) * sy;
                if cx_full >= min_x && cx_full <= max_x && cy_full >= min_y && cy_full <= max_y {
                    // For long horizontal bars/words, emit multiple sample points along the box
                    let steps = ((bw / (bh.max(3.0) * 1.5)).round() as usize).clamp(1, 16);
                    for s in 0..steps {
                        let frac = if steps == 1 { 0.5 } else { (s as f64 + 0.5) / steps as f64 };
                        let px = (bx0 as f64 + frac * bw) * sx;
                        boxes.push(CharBox { cx: px, cy: cy_full, h: bh * sy });
                    }
                }
            }
        }
    }

    if boxes.len() < 4 {
        return Vec::new();
    }

    // Sort boxes left-to-right for greedy horizontal span chaining
    boxes.sort_by(|a, b| a.cx.total_cmp(&b.cx));
    let mut heights: Vec<f32> = boxes.iter().map(|b| b.h as f32).collect();
    let med_h = f64::from(median_f32(&mut heights)).max(4.0);

    let max_dx = (med_h * 5.5).max(f64::from(full_w) * 0.06);
    let max_dy = med_h * 0.9;

    // Link each box to its best right neighbor
    let n = boxes.len();
    let mut next_link: Vec<Option<usize>> = vec![None; n];
    let mut has_prev = vec![false; n];

    for i in 0..n {
        let a = boxes[i];
        let mut best_j: Option<usize> = None;
        let mut best_cost = f64::INFINITY;

        for (j, &b) in boxes.iter().enumerate().skip(i + 1) {
            let dx = b.cx - a.cx;
            if dx <= 0.5 {
                continue;
            }
            if dx > max_dx {
                break;
            }
            let dy = (b.cy - a.cy).abs();
            if dy > max_dy {
                continue;
            }
            // Also reject wildly different heights
            let h_ratio = a.h.max(b.h) / a.h.min(b.h).max(1.0);
            if h_ratio > 2.8 {
                continue;
            }
            let cost = dx + 3.0 * dy;
            if cost < best_cost {
                best_cost = cost;
                best_j = Some(j);
            }
        }

        if let Some(j) = best_j
            && !has_prev[j]
        {
            next_link[i] = Some(j);
            has_prev[j] = true;
        }
    }

    // Assemble chains into TextLineSpans
    let min_span_width = f64::from(full_w) * 0.14;
    let mut spans = Vec::new();

    for (i, &is_linked) in has_prev.iter().enumerate() {
        if is_linked {
            continue;
        }
        let mut pts = Vec::new();
        let mut cur = Some(i);
        while let Some(idx) = cur {
            let b = boxes[idx];
            pts.push(Pt::new(b.cx, b.cy));
            cur = next_link[idx];
        }
        if pts.len() >= 4 {
            let span_w = pts.last().unwrap().x - pts.first().unwrap().x;
            if span_w >= min_span_width {
                spans.push(TextLineSpan { points: pts });
            }
        }
    }

    // Sort spans top-to-bottom by mean y
    spans.sort_by(|a, b| {
        let ma = a.points.iter().map(|p| p.y).sum::<f64>() / a.points.len() as f64;
        let mb = b.points.iter().map(|p| p.y).sum::<f64>() / b.points.len() as f64;
        ma.total_cmp(&mb)
    });

    spans
}

/// Fits a regularized cubic polynomial `y(u) = c0 + c1*u + c2*u^2 + c3*u^3` on normalized `u in [0, 1]`.
fn fit_cubic_1d(samples: &[(f64, f64)], ridge: f64) -> Option<[f64; 4]> {
    if samples.len() < 3 {
        return None;
    }
    let mut a = [[0.0f64; 5]; 4]; // [A | b]
    for &(u, y) in samples {
        let p = [1.0, u, u * u, u * u * u];
        for r in 0..4 {
            for c in 0..4 {
                a[r][c] += p[r] * p[c];
            }
            a[r][4] += p[r] * y;
        }
    }
    // Gentle Ridge regularization on higher-order terms (c2, c3) prevents wild edge extrapolation
    a[2][2] += ridge;
    a[3][3] += ridge * 4.0;

    // 4x4 Gaussian elimination with partial pivoting
    for col in 0..4 {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for (row, r_vals) in a.iter().enumerate().skip(col + 1) {
            if r_vals[col].abs() > max_val {
                max_val = r_vals[col].abs();
                pivot_row = row;
            }
        }
        if max_val < 1e-12 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
        }
        let piv = a[col][col];
        for val in &mut a[col][col..5] {
            *val /= piv;
        }
        for row in 0..4 {
            if row == col {
                continue;
            }
            let f = a[row][col];
            if f.abs() > 0.0 {
                for c in col..5 {
                    a[row][c] -= f * a[col][c];
                }
            }
        }
    }
    let coeffs = [a[0][4], a[1][4], a[2][4], a[3][4]];
    if coeffs.iter().all(|v| v.is_finite()) { Some(coeffs) } else { None }
}

#[inline]
fn eval_cubic(c: [f64; 4], u: f64) -> f64 {
    c[0] + u * (c[1] + u * (c[2] + u * c[3]))
}

#[inline]
fn eval_cubic_deriv(c: [f64; 4], u: f64) -> f64 {
    c[1] + u * (2.0 * c[2] + 3.0 * c[3] * u)
}

/// Builds a 3D developable cubic-strip / spline warp mesh directly from traced book text lines.
fn build_book_textline_mesh(
    spans: &[TextLineSpan],
    src_w: u32,
    src_h: u32,
    grid: usize,
) -> (WarpMesh, f64, f64) {
    let wf = f64::from(src_w.saturating_sub(1)).max(1.0);
    let hf = f64::from(src_h.saturating_sub(1)).max(1.0);

    // Fit each text span's vertical offset curve dy(u) = y(u) - y_mean
    struct FittedLine {
        v_norm: f64,
        dy_cubic: [f64; 4],
    }

    let mut fitted = Vec::new();
    for span in spans {
        let mean_y = span.points.iter().map(|p| p.y).sum::<f64>() / span.points.len() as f64;
        let samples: Vec<(f64, f64)> =
            span.points.iter().map(|p| (p.x / wf, p.y - mean_y)).collect();
        if let Some(c) = fit_cubic_1d(&samples, 1e-3) {
            fitted.push(FittedLine { v_norm: (mean_y / hf).clamp(0.0, 1.0), dy_cubic: c });
        }
    }

    if fitted.is_empty() {
        return (identity_mesh(grid, src_w, src_h), f64::from(src_w), f64::from(src_h));
    }

    // Evaluate smooth vertical displacement dy(u, v) via Gaussian kernel interpolation over v_norm
    let sigma_v = 0.22f64;
    let dy_at = |u: f64, v: f64| -> (f64, f64) {
        let mut w_sum = 0.0;
        let mut dy_sum = 0.0;
        let mut slope_sum = 0.0;
        for line in &fitted {
            let dv = (v - line.v_norm) / sigma_v;
            let weight = (-0.5 * dv * dv).exp() + 1e-4;
            w_sum += weight;
            dy_sum += weight * eval_cubic(line.dy_cubic, u);
            slope_sum += weight * eval_cubic_deriv(line.dy_cubic, u) / wf;
        }
        (dy_sum / w_sum, slope_sum / w_sum)
    };

    // Estimate average horizontal arc-length stretch factor across the page for foreshortening un-squish
    let mut arc_samples = [0.0f64; 65];
    let mut total_arc = 0.0f64;
    for k in 1..arc_samples.len() {
        let u_mid = (k as f64 - 0.5) / (arc_samples.len() - 1) as f64;
        let (_, slope) = dy_at(u_mid, 0.5);
        // Local 3D curvature arc element ds = sqrt(1 + (1.5 * dy/dx)^2) du
        let ds = (1.0 + (1.5 * slope).powi(2)).sqrt() / (arc_samples.len() - 1) as f64;
        total_arc += ds;
        arc_samples[k] = total_arc;
    }

    let u_from_arc = |u_out: f64| -> f64 {
        let target = u_out.clamp(0.0, 1.0) * total_arc;
        let mut seg = 0usize;
        while seg + 1 < arc_samples.len() - 1 && arc_samples[seg + 1] < target {
            seg += 1;
        }
        let span = arc_samples[seg + 1] - arc_samples[seg];
        let frac = if span > 1e-12 { (target - arc_samples[seg]) / span } else { 0.0 };
        ((seg as f64 + frac) / (arc_samples.len() - 1) as f64).clamp(0.0, 1.0)
    };

    let mesh = WarpMesh::from_fn(grid, |u_out, v_out| {
        let u_src = u_from_arc(u_out);
        let (dy, _) = dy_at(u_src, v_out);
        Pt::new(u_src * wf, (v_out * hf + dy).clamp(0.0, hf))
    });

    let natural_w = (f64::from(src_w) * total_arc.clamp(1.0, 1.35)).max(1.0);
    let natural_h = f64::from(src_h);
    (mesh, natural_w, natural_h)
}

// =============================================================================
// 4. Unified Dense Mesh Refinement (Crumpled Paper / Boundary + Textlines)
// =============================================================================

/// Refines a boundary-initialized `WarpMesh` so interior curved/wavy text lines flatten cleanly
/// while pinning the outer paper boundary (`pin_boundary = true`) so the paper shape remains filled.
fn refine_mesh_with_textlines(mesh: &mut WarpMesh, spans: &[TextLineSpan], pin_boundary: bool) {
    let g = mesh.grid;
    let side = g + 1;
    let n_nodes = side * side;

    // Accumulate target vertical residual constraints at mesh nodes from all text-line spans
    let mut target_dy = vec![0.0f64; n_nodes];
    let mut target_dx = vec![0.0f64; n_nodes];
    let mut weights = vec![0.0f64; n_nodes];

    for span in spans {
        // Map span points into current mesh (u, v) coordinates
        let mut uv_pts = Vec::with_capacity(span.points.len());
        for &p in &span.points {
            if let Some((u, v)) = mesh.invert_point(p) {
                uv_pts.push((u, v, p));
            }
        }
        if uv_pts.len() < 4 {
            continue;
        }

        // Target flat row in output UV space is the mean v of the span
        let mean_v = uv_pts.iter().map(|&(_, v, _)| v).sum::<f64>() / uv_pts.len() as f64;

        for &(u, _v_orig, actual_src) in &uv_pts {
            // Where the current mesh currently samples at `(u, mean_v)`
            let current_src = mesh.eval(u, mean_v);
            // We want `mesh(u, mean_v)` to move toward `actual_src` along the cross-line direction
            let dx = actual_src.x - current_src.x;
            let dy = actual_src.y - current_src.y;

            // Splat softly onto the 4 surrounding mesh nodes
            let gx = u.clamp(0.0, 1.0) * g as f64;
            let gy = mean_v.clamp(0.0, 1.0) * g as f64;
            let i0 = (gx.floor() as usize).min(g - 1);
            let j0 = (gy.floor() as usize).min(g - 1);
            let fx = gx - i0 as f64;
            let fy = gy - j0 as f64;

            for (di, wx) in [(0, 1.0 - fx), (1, fx)] {
                for (dj, wy) in [(0, 1.0 - fy), (1, fy)] {
                    let w = wx * wy;
                    let idx = mesh.idx(i0 + di, j0 + dj);
                    target_dx[idx] += w * dx;
                    target_dy[idx] += w * dy;
                    weights[idx] += w;
                }
            }
        }
    }

    if weights.iter().all(|&w| w < 1e-9) {
        return;
    }

    for i in 0..n_nodes {
        if weights[i] > 1e-9 {
            target_dx[i] /= weights[i];
            target_dy[i] /= weights[i];
        }
    }

    // Solve smooth regularized displacement field via Gauss-Seidel Laplacian relaxation:
    // minimize sum_i data_w_i ||delta_i - target_i||^2 + lambda * sum_{neighbors} ||delta_i - delta_j||^2
    let mut disp_x = vec![0.0f64; n_nodes];
    let mut disp_y = vec![0.0f64; n_nodes];
    let lambda = 2.5f64;

    for _iter in 0..80 {
        for j in 0..side {
            for i in 0..side {
                if pin_boundary && (i == 0 || j == 0 || i == g || j == g) {
                    continue;
                }
                let idx = mesh.idx(i, j);
                let mut nb_x = 0.0;
                let mut nb_y = 0.0;
                let mut nb_cnt = 0.0;

                if i > 0 {
                    let n_idx = mesh.idx(i - 1, j);
                    nb_x += disp_x[n_idx];
                    nb_y += disp_y[n_idx];
                    nb_cnt += 1.0;
                }
                if i < g {
                    let n_idx = mesh.idx(i + 1, j);
                    nb_x += disp_x[n_idx];
                    nb_y += disp_y[n_idx];
                    nb_cnt += 1.0;
                }
                if j > 0 {
                    let n_idx = mesh.idx(i, j - 1);
                    nb_x += disp_x[n_idx];
                    nb_y += disp_y[n_idx];
                    nb_cnt += 1.0;
                }
                if j < g {
                    let n_idx = mesh.idx(i, j + 1);
                    nb_x += disp_x[n_idx];
                    nb_y += disp_y[n_idx];
                    nb_cnt += 1.0;
                }

                let dw = weights[idx].min(4.0);
                let denom = dw + lambda * nb_cnt;
                if denom > 1e-12 {
                    disp_x[idx] = (dw * target_dx[idx] + lambda * nb_x) / denom;
                    disp_y[idx] = (dw * target_dy[idx] + lambda * nb_y) / denom;
                }
            }
        }
    }

    for i in 0..n_nodes {
        mesh.pts[i].x += disp_x[i];
        mesh.pts[i].y += disp_y[i];
    }
}

// =============================================================================
// 5. Parallel High-Quality Mesh Resampling (8-bit, 16-bit, 32F)
// =============================================================================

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

struct MeshWarpParams<'a> {
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    channels: usize,
    mesh: &'a WarpMesh,
    interp: PerspectiveInterp,
    bg: [f64; 4],
}

fn warp_mesh_channels(
    p: &MeshWarpParams<'_>,
    sample_at: impl Fn(i32, i32) -> [f64; 4] + Sync,
) -> Vec<f64> {
    let mut out = vec![0.0f64; (p.dst_w as usize) * (p.dst_h as usize) * p.channels];
    let row_stride = (p.dst_w as usize) * p.channels;
    let max_x = f64::from(p.src_w) - 1.0;
    let max_y = f64::from(p.src_h) - 1.0;
    let inv_w = if p.dst_w > 1 { 1.0 / f64::from(p.dst_w - 1) } else { 0.0 };
    let inv_h = if p.dst_h > 1 { 1.0 / f64::from(p.dst_h - 1) } else { 0.0 };

    out.par_chunks_exact_mut(row_stride).enumerate().for_each(|(y, row)| {
        let v = (y as f64) * inv_h;
        for x in 0..(p.dst_w as usize) {
            let u = (x as f64) * inv_w;
            let src_pt = p.mesh.eval(u, v);
            let px = if src_pt.x >= -0.5
                && src_pt.y >= -0.5
                && src_pt.x <= max_x + 0.5
                && src_pt.y <= max_y + 0.5
            {
                let sx = src_pt.x.clamp(0.0, max_x);
                let sy = src_pt.y.clamp(0.0, max_y);
                match p.interp {
                    PerspectiveInterp::Nearest => sample_at(sx.round() as i32, sy.round() as i32),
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
            } else {
                p.bg
            };

            let base = x * p.channels;
            row[base..(base + p.channels)].copy_from_slice(&px[..p.channels]);
        }
    });

    out
}

fn warp_image_with_mesh(
    src: &DynamicImage,
    dst_w: u32,
    dst_h: u32,
    mesh: &WarpMesh,
    interp: PerspectiveInterp,
    background: Color,
) -> DynamicImage {
    let bg_r = f64::from(background.r) / 255.0;
    let bg_g = f64::from(background.g) / 255.0;
    let bg_b = f64::from(background.b) / 255.0;
    let bg_a = f64::from(background.a) / 255.0;
    let bg_luma = 0.2126 * bg_r + 0.7152 * bg_g + 0.0722 * bg_b;

    let make = |src_w: u32, src_h: u32, channels: usize, bg: [f64; 4]| MeshWarpParams {
        src_w,
        src_h,
        dst_w,
        dst_h,
        channels,
        mesh,
        interp,
        bg,
    };

    match src {
        DynamicImage::ImageLuma8(buf) => {
            let (sw, sh) = buf.dimensions();
            let raw = buf.as_raw();
            let p = make(sw, sh, 1, [bg_luma * 255.0, 0.0, 0.0, 0.0]);
            let warped = warp_mesh_channels(&p, |x, y| {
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
            let p = make(sw, sh, 2, [bg_luma * 255.0, bg_a * 255.0, 0.0, 0.0]);
            let warped = warp_mesh_channels(&p, |x, y| {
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
            let p = make(sw, sh, 3, [bg_r * 255.0, bg_g * 255.0, bg_b * 255.0, 255.0]);
            let warped = warp_mesh_channels(&p, |x, y| {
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
            let p = make(sw, sh, 4, [bg_r * 255.0, bg_g * 255.0, bg_b * 255.0, bg_a * 255.0]);
            let warped = warp_mesh_channels(&p, |x, y| {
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
            let p = make(sw, sh, 1, [bg_luma * 65535.0, 0.0, 0.0, 0.0]);
            let warped = warp_mesh_channels(&p, |x, y| {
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
            let p = make(sw, sh, 2, [bg_luma * 65535.0, bg_a * 65535.0, 0.0, 0.0]);
            let warped = warp_mesh_channels(&p, |x, y| {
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
            let p = make(sw, sh, 3, [bg_r * 65535.0, bg_g * 65535.0, bg_b * 65535.0, 65535.0]);
            let warped = warp_mesh_channels(&p, |x, y| {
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
            let p =
                make(sw, sh, 4, [bg_r * 65535.0, bg_g * 65535.0, bg_b * 65535.0, bg_a * 65535.0]);
            let warped = warp_mesh_channels(&p, |x, y| {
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
            let p = make(sw, sh, 3, [bg_r, bg_g, bg_b, 1.0]);
            let warped = warp_mesh_channels(&p, |x, y| {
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
            let p = make(sw, sh, 4, [bg_r, bg_g, bg_b, bg_a]);
            let warped = warp_mesh_channels(&p, |x, y| {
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
        other => warp_image_with_mesh(
            &DynamicImage::ImageRgba8(other.to_rgba8()),
            dst_w,
            dst_h,
            mesh,
            interp,
            background,
        ),
    }
}

// =============================================================================
// 6. Color-Preserving Fold/Spine Shadow Removal (`de-shadow`)
// =============================================================================

fn apply_color_preserving_deshadow(pixels: &mut DynamicImage) {
    let w = pixels.width();
    let h = pixels.height();
    if w < 4 || h < 4 {
        return;
    }

    // Estimate smooth paper illumination map:
    // Use morphological closing (dilate to erase thin dark text ink, erode to preserve
    // fold-shadow valleys) followed by gentle Gaussian smoothing.
    let luma = pixels.to_luma8();
    let max_dim = w.max(h);
    let (sw, sh) = if max_dim > 320 {
        let scale = 320.0 / f64::from(max_dim);
        (
            ((f64::from(w) * scale).round() as u32).max(8),
            ((f64::from(h) * scale).round() as u32).max(8),
        )
    } else {
        (w, h)
    };
    let small = if sw != w || sh != h {
        imageops::resize(&luma, sw, sh, imageops::FilterType::Triangle)
    } else {
        luma
    };

    // Closing: radius 3 max-filter bridges dark text strokes, radius 3 min-filter restores
    // wider illumination valleys such as fold creases and book spine shadows.
    let dilated = max_filter_gray(&small, 3);
    let closed = min_filter_gray(&dilated, 3);
    let blurred = imageops::blur(&closed, 3.0);
    let illum = if sw != w || sh != h {
        imageops::resize(&blurred, w, h, imageops::FilterType::Triangle)
    } else {
        blurred
    };
    let illum_raw = illum.as_raw();

    // Target uniform paper brightness = 90th percentile of illumination map (bright paper tone)
    let mut sorted_bg = illum_raw.clone();
    sorted_bg.sort_unstable();
    let target = f32::from(sorted_bg[(sorted_bg.len() * 9) / 10]).max(220.0);

    match pixels {
        DynamicImage::ImageLuma8(buf) => {
            buf.as_mut().par_iter_mut().zip(illum_raw.par_iter()).for_each(|(p, &bg)| {
                let denom = f32::from(bg).max(24.0);
                *p = (f32::from(*p) / denom * target).round().clamp(0.0, 255.0) as u8;
            });
        }
        DynamicImage::ImageLumaA8(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).zip(illum_raw.par_iter()).for_each(|(px, &bg)| {
                let denom = f32::from(bg).max(24.0);
                px[0] = (f32::from(px[0]) / denom * target).round().clamp(0.0, 255.0) as u8;
            });
        }
        DynamicImage::ImageRgb8(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).zip(illum_raw.par_iter()).for_each(|(px, &bg)| {
                let gain = (target / f32::from(bg).max(24.0)).clamp(0.5, 4.0);
                px[0] = (f32::from(px[0]) * gain).round().clamp(0.0, 255.0) as u8;
                px[1] = (f32::from(px[1]) * gain).round().clamp(0.0, 255.0) as u8;
                px[2] = (f32::from(px[2]) * gain).round().clamp(0.0, 255.0) as u8;
            });
        }
        DynamicImage::ImageRgba8(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).zip(illum_raw.par_iter()).for_each(|(px, &bg)| {
                let gain = (target / f32::from(bg).max(24.0)).clamp(0.5, 4.0);
                px[0] = (f32::from(px[0]) * gain).round().clamp(0.0, 255.0) as u8;
                px[1] = (f32::from(px[1]) * gain).round().clamp(0.0, 255.0) as u8;
                px[2] = (f32::from(px[2]) * gain).round().clamp(0.0, 255.0) as u8;
            });
        }
        DynamicImage::ImageRgb16(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).zip(illum_raw.par_iter()).for_each(|(px, &bg)| {
                let gain = (target / f32::from(bg).max(24.0)).clamp(0.5, 4.0);
                px[0] = (f32::from(px[0]) * gain).round().clamp(0.0, 65535.0) as u16;
                px[1] = (f32::from(px[1]) * gain).round().clamp(0.0, 65535.0) as u16;
                px[2] = (f32::from(px[2]) * gain).round().clamp(0.0, 65535.0) as u16;
            });
        }
        DynamicImage::ImageRgba16(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).zip(illum_raw.par_iter()).for_each(|(px, &bg)| {
                let gain = (target / f32::from(bg).max(24.0)).clamp(0.5, 4.0);
                px[0] = (f32::from(px[0]) * gain).round().clamp(0.0, 65535.0) as u16;
                px[1] = (f32::from(px[1]) * gain).round().clamp(0.0, 65535.0) as u16;
                px[2] = (f32::from(px[2]) * gain).round().clamp(0.0, 65535.0) as u16;
            });
        }
        DynamicImage::ImageLuma16(buf) => {
            buf.as_mut().par_iter_mut().zip(illum_raw.par_iter()).for_each(|(p, &bg)| {
                let gain = (target / f32::from(bg).max(24.0)).clamp(0.5, 4.0);
                *p = (f32::from(*p) * gain).round().clamp(0.0, 65535.0) as u16;
            });
        }
        DynamicImage::ImageLumaA16(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).zip(illum_raw.par_iter()).for_each(|(px, &bg)| {
                let gain = (target / f32::from(bg).max(24.0)).clamp(0.5, 4.0);
                px[0] = (f32::from(px[0]) * gain).round().clamp(0.0, 65535.0) as u16;
            });
        }
        DynamicImage::ImageRgb32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).zip(illum_raw.par_iter()).for_each(|(px, &bg)| {
                let gain = (target / f32::from(bg).max(24.0)).clamp(0.5, 4.0);
                px[0] *= gain;
                px[1] *= gain;
                px[2] *= gain;
            });
        }
        DynamicImage::ImageRgba32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).zip(illum_raw.par_iter()).for_each(|(px, &bg)| {
                let gain = (target / f32::from(bg).max(24.0)).clamp(0.5, 4.0);
                px[0] *= gain;
                px[1] *= gain;
                px[2] *= gain;
            });
        }
        _ => {}
    }
}

fn max_filter_gray(gray: &GrayImage, r: usize) -> GrayImage {
    let (ww, wh) = gray.dimensions();
    let w = ww as usize;
    let h = wh as usize;
    let src = gray.as_raw();
    let mut tmp = vec![0u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut m = 0u8;
            for xx in x0..=x1 {
                m = m.max(src[y * w + xx]);
            }
            tmp[y * w + x] = m;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut m = 0u8;
            for yy in y0..=y1 {
                m = m.max(tmp[yy * w + x]);
            }
            out[y * w + x] = m;
        }
    }
    GrayImage::from_raw(ww, wh, out).unwrap()
}

fn min_filter_gray(gray: &GrayImage, r: usize) -> GrayImage {
    let (ww, wh) = gray.dimensions();
    let w = ww as usize;
    let h = wh as usize;
    let src = gray.as_raw();
    let mut tmp = vec![255u8; w * h];
    for y in 0..h {
        for x in 0..w {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(w - 1);
            let mut m = 255u8;
            for xx in x0..=x1 {
                m = m.min(src[y * w + xx]);
            }
            tmp[y * w + x] = m;
        }
    }
    let mut out = vec![255u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(r);
        let y1 = (y + r).min(h - 1);
        for x in 0..w {
            let mut m = 255u8;
            for yy in y0..=y1 {
                m = m.min(tmp[yy * w + x]);
            }
            out[y * w + x] = m;
        }
    }
    GrayImage::from_raw(ww, wh, out).unwrap()
}

// =============================================================================
// 7. Diagnostic Visual Overlay (`debug=overlay`)
// =============================================================================

fn render_debug_overlay(
    src: &DynamicImage,
    contour: Option<&PaperContour>,
    fold: Option<&FoldCrease>,
    spans: &[TextLineSpan],
    mesh: &WarpMesh,
) -> Result<RgbaImage, MagickError> {
    let rgba = src.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut pixmap = Pixmap::new(w, h)
        .ok_or_else(|| wm_err!("failed to allocate {}x{} debug overlay pixmap", w, h))?;

    // Copy source RGBA (converting straight -> premultiplied for tiny-skia)
    for (dst, s) in
        pixmap.data_mut().as_chunks_mut::<4>().0.iter_mut().zip(rgba.as_raw().as_chunks::<4>().0)
    {
        let a = u16::from(s[3]);
        dst[0] = ((u16::from(s[0]) * a + 127) / 255) as u8;
        dst[1] = ((u16::from(s[1]) * a + 127) / 255) as u8;
        dst[2] = ((u16::from(s[2]) * a + 127) / 255) as u8;
        dst[3] = s[3];
    }

    let stroke_w = ((w.max(h) as f32) / 300.0).clamp(1.2, 4.0);
    let make_stroke = |width: f32| Stroke {
        width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Stroke::default()
    };

    let stroke_polyline = |pm: &mut Pixmap, pts: &[Pt], color: SkiaColor, width: f32| {
        if pts.len() < 2 {
            return;
        }
        let mut pb = PathBuilder::new();
        pb.move_to(pts[0].x as f32, pts[0].y as f32);
        for p in &pts[1..] {
            pb.line_to(p.x as f32, p.y as f32);
        }
        if let Some(path) = pb.finish() {
            let mut paint = Paint { anti_alias: true, ..Paint::default() };
            paint.set_color(color);
            pm.stroke_path(&path, &paint, &make_stroke(width), Transform::identity(), None);
        }
    };

    // 1. Warp mesh grid (magenta, subsampled cleanly to ~8x8 lines)
    let step = (mesh.grid / 8).max(1);
    let mesh_color = SkiaColor::from_rgba8(230, 50, 220, 170);
    for j in (0..=mesh.grid).step_by(step) {
        let row: Vec<Pt> = (0..=mesh.grid).map(|i| mesh.pts[mesh.idx(i, j)]).collect();
        stroke_polyline(&mut pixmap, &row, mesh_color, stroke_w * 0.7);
    }
    for i in (0..=mesh.grid).step_by(step) {
        let col: Vec<Pt> = (0..=mesh.grid).map(|j| mesh.pts[mesh.idx(i, j)]).collect();
        stroke_polyline(&mut pixmap, &col, mesh_color, stroke_w * 0.7);
    }

    // 2. Traced text-line baselines (cyan)
    let text_color = SkiaColor::from_rgba8(0, 220, 255, 220);
    for span in spans {
        stroke_polyline(&mut pixmap, &span.points, text_color, stroke_w);
    }

    // 3. Curved paper contour (green) + 4 corners (red dots)
    if let Some(c) = contour {
        let contour_color = SkiaColor::from_rgba8(40, 235, 80, 240);
        for curve in [&c.top, &c.right, &c.bottom, &c.left] {
            stroke_polyline(&mut pixmap, &curve.samples, contour_color, stroke_w * 1.4);
        }
        let mut dot_paint = Paint { anti_alias: true, ..Paint::default() };
        dot_paint.set_color(SkiaColor::from_rgba8(255, 45, 45, 255));
        let dot_r = stroke_w * 2.5;
        for &pt in &c.corners {
            if let Some(path) = PathBuilder::from_circle(pt.x as f32, pt.y as f32, dot_r) {
                pixmap.fill_path(
                    &path,
                    &dot_paint,
                    tiny_skia::FillRule::Winding,
                    Transform::identity(),
                    None,
                );
            }
        }
    }

    // 4. Detected fold crease (yellow)
    if let Some(f) = fold {
        let curve = match f {
            FoldCrease::Vertical { curve, .. } | FoldCrease::Horizontal { curve, .. } => curve,
        };
        stroke_polyline(
            &mut pixmap,
            &curve.samples,
            SkiaColor::from_rgba8(255, 225, 30, 250),
            stroke_w * 1.8,
        );
    }

    // Unpremultiply tiny-skia output back to straight RGBA8
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    for (dst, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(pixmap.data().as_chunks::<4>().0) {
        let a = s[3];
        if a == 0 {
            *dst = [0, 0, 0, 0];
        } else if a == 255 {
            *dst = *s;
        } else {
            let af = f32::from(a) / 255.0;
            dst[0] = (f32::from(s[0]) / af).round().clamp(0.0, 255.0) as u8;
            dst[1] = (f32::from(s[1]) / af).round().clamp(0.0, 255.0) as u8;
            dst[2] = (f32::from(s[2]) / af).round().clamp(0.0, 255.0) as u8;
            dst[3] = a;
        }
    }

    Ok(RgbaImage::from_raw(w, h, out).unwrap())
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
            properties: InputProperties { filename: OsString::from("scan.png"), color_type },
            animation: FrameMeta::default(),
        }
    }

    #[test]
    fn parses_dewarp_options() {
        let cfg = DewarpConfig::parse_arg(
            "fold,aspect=a4,interp=bilinear,grid=24,margin=2,de-shadow,debug=overlay",
        )
        .unwrap();
        assert_eq!(cfg.mode, DewarpMode::Fold);
        assert_eq!(cfg.interp, PerspectiveInterp::Bilinear);
        assert_eq!(cfg.grid, 24);
        assert!((cfg.margin - 2.0).abs() < 1e-6);
        assert!(cfg.de_shadow);
        assert!(cfg.debug_overlay);
        assert!(matches!(cfg.aspect, DewarpAspect::Ratio(_)));
    }

    #[test]
    fn contour_mode_fills_curved_arched_paper_silhouette() {
        // 160x140 dark desk containing a white sheet whose top and bottom edges arch strongly downward
        let mut buf = RgbImage::from_pixel(160, 140, Rgb([25, 25, 35]));
        for x in 20..=140 {
            let u = (x - 20) as f64 / 120.0;
            // Pronounced arch (+18px dip in the center)
            let arch = 18.0 * (std::f64::consts::PI * u).sin();
            let y_top = (20.0 + arch).round() as u32;
            let y_bot = (100.0 + arch).round() as u32;
            for y in y_top..=y_bot {
                buf.put_pixel(x, y, Rgb([242, 242, 242]));
            }
        }

        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = DewarpConfig::parse_arg("contour").unwrap();
        dewarp(&mut img, &cfg).unwrap();

        let (w, h) = img.pixels.dimensions();
        // Arc-length along arched top edge (~128px) should exceed chord (~120px)
        assert!(w >= 115 && h >= 72, "unexpected arched dewarp size {w}x{h}");
        // Flattened output should be almost entirely bright white paper (filling the curved contour!)
        let rgb = img.pixels.to_rgb8();
        let bright = rgb.as_raw().as_chunks::<3>().0.iter().filter(|p| p[0] > 200).count();
        let total = (w as usize) * (h as usize);
        assert!(
            bright * 100 / total >= 93,
            "curved paper should fill >=93% of flattened output, got {bright}/{total}"
        );
    }

    #[test]
    fn fold_mode_detects_v_crease_and_unfolds_with_deshadow() {
        // 180x140 desk with a white sheet sharply V-folded vertically down the center (x=90)
        // plus a dark shadow band along the fold crease!
        let mut buf = RgbImage::from_pixel(180, 140, Rgb([30, 28, 25]));
        for x in 20..=160 {
            let dist_from_fold = ((x as f64) - 90.0).abs() / 70.0;
            // Sharp V-tent peak: center at fold dips +22px lower than left/right outer edges
            let v_shift = 22.0 * (1.0 - dist_from_fold);
            let y_top = (20.0 + v_shift).round() as u32;
            let y_bot = (100.0 + v_shift).round() as u32;
            // Fold shadow darkens paper near x=90 (down to ~135 gray instead of 240)
            let shade = (240.0 - 105.0 * (-((x as f64 - 90.0) / 14.0).powi(2)).exp()).round() as u8;
            for y in y_top..=y_bot {
                buf.put_pixel(x, y, Rgb([shade, shade, shade]));
            }
        }

        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = DewarpConfig::parse_arg("fold,de-shadow").unwrap();
        dewarp(&mut img, &cfg).unwrap();

        let (w, h) = img.pixels.dimensions();
        // True unfolded width of a V-fold with chord 140 and depth 22 is 2*sqrt(70^2 + 22^2) ≈ 146.7px
        assert!(w >= 136 && h >= 72, "unexpected folded sheet size {w}x{h}");
        // After de-shadow, even the fold center column should be bright (> 200)
        let center_px = img.pixels.to_rgb8().get_pixel(w / 2, h / 2).0;
        assert!(
            center_px[0] > 200,
            "fold shadow at center should be flattened by de-shadow, got {:?}",
            center_px
        );
    }

    #[test]
    fn book_mode_flattens_curved_textlines_without_outer_borders() {
        // 200x140 tightly cropped white book page (no dark desk!) with curved text lines bowing down
        let mut buf = RgbImage::from_pixel(200, 140, Rgb([245, 245, 245]));
        for &base_y in &[30.0f64, 60.0, 90.0, 115.0] {
            for x_word in (18..182).step_by(12) {
                let u = x_word as f64 / 200.0;
                let bow = 14.0 * (std::f64::consts::PI * u).sin();
                let cy = (base_y + bow).round() as u32;
                for dy in 0..4 {
                    for dx in 0..7 {
                        let px = (x_word + dx).min(199);
                        let py = (cy + dy).min(139);
                        buf.put_pixel(px, py, Rgb([15, 15, 15]));
                    }
                }
            }
        }

        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = DewarpConfig::parse_arg("book").unwrap();
        dewarp(&mut img, &cfg).unwrap();

        // Measure vertical spread of dark ink pixels in the middle text band: should flatten dramatically!
        let gray = img.pixels.to_luma8();
        let (w, h) = gray.dimensions();
        let mut ys_left = Vec::new();
        let mut ys_mid = Vec::new();
        for y in (h / 3)..(h * 2 / 3) {
            for x in (w / 10)..(w / 5) {
                if gray.get_pixel(x, y)[0] < 100 {
                    ys_left.push(y as f64);
                }
            }
            for x in (w * 45 / 100)..(w * 55 / 100) {
                if gray.get_pixel(x, y)[0] < 100 {
                    ys_mid.push(y as f64);
                }
            }
        }
        assert!(!ys_left.is_empty() && !ys_mid.is_empty());
        let mean_left = ys_left.iter().sum::<f64>() / ys_left.len() as f64;
        let mean_mid = ys_mid.iter().sum::<f64>() / ys_mid.len() as f64;
        assert!(
            (mean_mid - mean_left).abs() < 6.0,
            "book mode should straighten curved text baseline (left={mean_left:.1}, mid={mean_mid:.1})"
        );
    }

    #[test]
    fn debug_overlay_renders_annotations_preserving_source_dimensions() {
        let mut buf = RgbImage::from_pixel(120, 100, Rgb([20, 20, 20]));
        for y in 18..82 {
            for x in 20..100 {
                buf.put_pixel(x, y, Rgb([240, 240, 240]));
            }
        }
        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = DewarpConfig::parse_arg("auto,debug=overlay").unwrap();
        dewarp(&mut img, &cfg).unwrap();

        assert_eq!(img.pixels.dimensions(), (120, 100));
        // Should contain green/red/magenta diagnostic pixels (colored, not purely grayscale!)
        let rgba = img.pixels.to_rgba8();
        let colored = rgba
            .as_raw()
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[0].abs_diff(p[1]) > 50 || p[1].abs_diff(p[2]) > 50)
            .count();
        assert!(colored > 50, "debug overlay should render colored geometry lines, got {colored}");
    }

    #[test]
    fn paper_fit_bridges_over_left_edge_dark_blob_on_wooden_bench() {
        // Wooden bench background (warm brown with subtle wood-grain variation)
        let mut buf = RgbImage::new(180, 160);
        for y in 0..160 {
            for x in 0..180 {
                let grain = ((x as i32 * 3 + y as i32) % 11) as u8;
                buf.put_pixel(x, y, Rgb([115 + grain, 78 + grain / 2, 48 + grain / 3]));
            }
        }
        // White paper sheet at x=28..152, y=18..142
        for y in 18..=142 {
            for x in 28..=152 {
                buf.put_pixel(x, y, Rgb([242, 240, 236]));
            }
        }
        // Dark brown/black blob touching the left edge of the paper (x=28..56, y=55..95)
        // which looks like background wood color and would carve a 28px deep bite if traced blindly!
        for y in 55..=95 {
            for x in 28..=56 {
                buf.put_pixel(x, y, Rgb([95, 68, 44]));
            }
        }

        // Verify detected contour with default ContourFit::Paper stays near x=28 along the left edge
        let contour =
            detect_paper_contour(&buf, 180, 160, ContourFit::Paper, BackgroundModel::Paper)
                .expect("should detect paper silhouette");
        let mid_left = contour.left.eval(0.5);
        assert!(
            (mid_left.x - 28.0).abs() <= 5.0,
            "default paper fit must bridge straight over left-side blob (expected x≈28, got x={:.1})",
            mid_left.x
        );

        // Compare against ContourFit::Exact which follows the bite inward
        let exact = detect_paper_contour(&buf, 180, 160, ContourFit::Exact, BackgroundModel::Paper)
            .expect("should detect exact silhouette");
        let mid_left_exact = exact.left.eval(0.5);
        assert!(
            mid_left_exact.x > mid_left.x + 10.0,
            "exact fit should follow the blob bite while paper fit bridges it (paper={:.1}, exact={:.1})",
            mid_left.x,
            mid_left_exact.x
        );

        // Full -dewarp auto keeps the blob intact on the left margin instead of stretching it out
        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = DewarpConfig::parse_arg("auto").unwrap();
        dewarp(&mut img, &cfg).unwrap();
        let out = img.pixels.to_rgb8();
        let blob_sample = out.get_pixel(10, out.height() / 2).0;
        assert!(
            blob_sample[0] < 160,
            "left-edge blob should remain intact inside flattened page without being carved away, got {:?}",
            blob_sample
        );
    }

    #[test]
    fn folded_white_paper_on_variably_lit_wooden_table_ignores_dark_top_table_corners() {
        // 180x180 photo of a wooden table whose top is heavily shadowed/dark (L low) and whose
        // bottom is warmer/brighter wood — previously unsigned border distance misclassified the
        // dark top table as foreground paper, pulling both TOP corners to (0,0) and (W-1,0)!
        let mut buf = RgbImage::new(180, 180);
        for y in 0..180 {
            let t_y = f64::from(y) / 180.0;
            // Top of table is dark shadow (35,25,18), bottom is bright warm wood (165,118,75)
            let r = (35.0 + 130.0 * t_y).round() as u8;
            let g = (25.0 + 93.0 * t_y).round() as u8;
            let b = (18.0 + 57.0 * t_y).round() as u8;
            for x in 0..180 {
                let grain = ((x as i32 * 5 + y as i32) % 9) as u8;
                buf.put_pixel(x, y, Rgb([r.saturating_add(grain), g.saturating_add(grain / 2), b]));
            }
        }

        // White sheet folded across the horizontal middle (pinched thinner in the center!)
        // True paper occupies y = 36..152, x = 32..148 at top/bottom, pinching inward by 16px at y=94
        for y in 36..=152 {
            let v = (f64::from(y) - 36.0) / 116.0;
            let pinch = 16.0 * (1.0 - (2.0 * v - 1.0).abs());
            let x_l = (32.0 + pinch).round() as u32;
            let x_r = (148.0 - pinch).round() as u32;
            for x in x_l..=x_r {
                // Slight fold shading near the center crease (still neutral paper color)
                let shade = (242.0 - 38.0 * (-((v - 0.5) / 0.08).powi(2)).exp()).round() as u8;
                buf.put_pixel(x, y, Rgb([shade, shade, shade]));
            }
        }

        let contour =
            detect_paper_contour(&buf, 180, 180, ContourFit::Paper, BackgroundModel::Paper)
                .expect("should detect white folded paper cleanly");
        let [tl, tr, br, bl] = contour.corners;

        // Top corners must stay on the actual paper (~y=36, x=32..148), NOT jump to image corners (0,0)/(179,0)
        assert!(
            tl.y >= 28.0 && tl.y <= 46.0 && tl.x >= 24.0 && tl.x <= 44.0,
            "TL corner must match paper top-left (~32,36), got ({:.1},{:.1})",
            tl.x,
            tl.y
        );
        assert!(
            tr.y >= 28.0 && tr.y <= 46.0 && tr.x >= 136.0 && tr.x <= 156.0,
            "TR corner must match paper top-right (~148,36), got ({:.1},{:.1})",
            tr.x,
            tr.y
        );
        assert!(
            bl.y >= 142.0 && bl.y <= 160.0 && br.y >= 142.0 && br.y <= 160.0,
            "bottom corners must match paper bottom (~y=152), got BL=({:.1},{:.1}) BR=({:.1},{:.1})",
            bl.x,
            bl.y,
            br.x,
            br.y
        );

        // Pinched center on left and right sides should track inward cleanly (not drift outward onto table)
        let mid_left = contour.left.eval(0.5);
        let mid_right = contour.right.eval(0.5);
        assert!(
            mid_left.x > tl.x + 8.0 && mid_right.x < tr.x - 8.0,
            "should track pinched middle fold inward (mid_left.x={:.1}, mid_right.x={:.1})",
            mid_left.x,
            mid_right.x
        );

        // Full auto dewarp should unfold the pinched sheet into a clean bright paper rectangle
        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = DewarpConfig::parse_arg("auto").unwrap();
        dewarp(&mut img, &cfg).unwrap();
        let rgb = img.pixels.to_rgb8();
        let (w, h) = rgb.dimensions();
        let bright = rgb
            .as_raw()
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|p| p[0] > 180 && p[1] > 180 && p[2] > 180)
            .count();
        let total = (w as usize) * (h as usize);
        assert!(
            bright * 100 / total >= 92,
            "unfolded output should be >=92% white paper without table corners, got {bright}/{total}"
        );
    }

    #[test]
    fn uniform_bg_preserves_orange_penguin_book_cover_band() {
        // 180x220 relatively uniform table/bench with subtle grain
        let mut buf = RgbImage::new(180, 220);
        for y in 0..220 {
            for x in 0..180 {
                let grain = ((x as i32 * 3 + y as i32 * 2) % 9) as u8;
                buf.put_pixel(x, y, Rgb([110 + grain, 86 + grain / 2, 66 + grain / 3]));
            }
        }
        // Book cover at x=35..145 (width 110), y=20..200 (height 180):
        // Upper 75% (y=20..155) is white/cream cover, bottom 25% (y=156..200) is bright Penguin orange!
        for y in 20..=155 {
            for x in 35..=145 {
                buf.put_pixel(x, y, Rgb([244, 240, 232]));
            }
        }
        for y in 156..=200 {
            for x in 35..=145 {
                buf.put_pixel(x, y, Rgb([236, 112, 32]));
            }
        }

        // With `uniform-bg` (BackgroundModel::Uniform), the entire cover including the orange
        // bottom band (y=20..200) must be preserved with true book aspect ratio!
        let contour =
            detect_paper_contour(&buf, 180, 220, ContourFit::Paper, BackgroundModel::Uniform)
                .expect("uniform-bg should detect full book cover");
        let [tl, _tr, br, bl] = contour.corners;
        assert!(
            tl.y <= 26.0 && bl.y >= 192.0 && br.y >= 192.0,
            "uniform-bg must include orange Penguin bottom band down to y≈200 (got TL.y={:.1}, BL.y={:.1}, BR.y={:.1})",
            tl.y,
            bl.y,
            br.y
        );

        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = DewarpConfig::parse_arg("auto,uniform-bg").unwrap();
        assert_eq!(cfg.background_model, BackgroundModel::Uniform);
        dewarp(&mut img, &cfg).unwrap();

        let out = img.pixels.to_rgb8();
        let (w, h) = out.dimensions();
        // True book is ~110x180 (portrait, h > w * 1.45), NOT cropped short/wide!
        assert!(
            h as f64 > w as f64 * 1.45,
            "book cover should preserve full tall aspect ratio including orange band, got {w}x{h}"
        );
        // Bottom 15% of the dewarped book must still be bright Penguin orange (R >> B)
        let bottom_px = out.get_pixel(w / 2, (h * 90) / 100).0;
        assert!(
            bottom_px[0] > 200 && bottom_px[2] < 80,
            "bottom band of dewarped book should remain Penguin orange, got {:?}",
            bottom_px
        );
    }
}
