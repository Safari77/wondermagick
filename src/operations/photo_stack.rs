//! Photographic multi-image stacking operations:
//! - `-exposure-fuse` / `+exposure-fuse <opts>`: Mertens multi-resolution Laplacian pyramid
//!   exposure fusion for natural SDR blending of exposure brackets without harsh HDR halos.
//! - `-median-stack` / `+median-stack <opts>`: Temporal statistics stacking (median, mean,
//!   trimmed mean, sigma-clipped mean, min, max) for moving-object removal and noise reduction.
//! - `-focus-stack` / `+focus-stack <opts>`: Multi-resolution Laplacian pyramid focus stacking
//!   driven by local Sum-Modified-Laplacian + Tenengrad focus maps.

use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr,
    error::MagickError,
    image::Image,
    operations::{
        blur::gaussian_blur_plane_f32,
        pixel_format::{BitPrecision, from_rgba_f32_raw, to_rgba_f32_raw},
    },
    wm_err,
};

// -----------------------------------------------------------------------------
// Shared parsing, validation & precision helpers
// -----------------------------------------------------------------------------

fn parse_range_f32(val: &str, lo: f32, hi: f32, label: &str) -> Result<f32, ArgParseErr> {
    let trimmed = val.trim().trim_end_matches('%');
    let parsed: f32 =
        trimmed.parse().map_err(|_| ArgParseErr::with_msg(format!("invalid {label} `{val}`")))?;
    if !parsed.is_finite() || parsed < lo || parsed > hi {
        return Err(ArgParseErr::with_msg(format!("{label} must be in {lo}..={hi}, got `{val}`")));
    }
    Ok(parsed)
}

fn parse_levels(val: &str, label: &str) -> Result<Option<usize>, ArgParseErr> {
    let trimmed = val.trim();
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let n: usize =
        trimmed.parse().map_err(|_| ArgParseErr::with_msg(format!("invalid {label} `{val}`")))?;
    if !(1..=12).contains(&n) {
        return Err(ArgParseErr::with_msg(format!("{label} must be in 1..=12 (or auto), got {n}")));
    }
    Ok(Some(n))
}

fn parse_bool(val: &str, label: &str) -> Result<bool, ArgParseErr> {
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(ArgParseErr::with_msg(format!(
            "invalid boolean `{val}` for {label} (expected true/false)"
        ))),
    }
}

fn validate_stack_dimensions(sequence: &[Image], op_name: &str) -> Result<(u32, u32), MagickError> {
    if sequence.len() < 2 {
        return Err(wm_err!("{op_name} requires at least 2 images on the stack"));
    }
    let w = sequence[0].pixels.width();
    let h = sequence[0].pixels.height();
    if w == 0 || h == 0 {
        return Err(wm_err!("{op_name} cannot stack empty images"));
    }
    for (idx, img) in sequence.iter().enumerate().skip(1) {
        let (iw, ih) = (img.pixels.width(), img.pixels.height());
        if iw != w || ih != h {
            return Err(wm_err!(
                "{op_name} requires all images to share dimensions: frame 0 is {w}x{h}, frame {idx} is {iw}x{ih}"
            ));
        }
    }
    Ok((w, h))
}

fn any_varying_alpha(frames_rgba: &[Vec<f32>]) -> bool {
    frames_rgba.iter().any(|raw| raw.as_chunks::<4>().0.iter().any(|px| px[3] < 1.0 - 1e-6))
}

fn finish_stacked_output(
    sequence: &mut Vec<Image>,
    out_rgba: &[f32],
    w: u32,
    h: u32,
    precision: BitPrecision,
    strip_alpha: bool,
) -> Result<(), MagickError> {
    let mut base = sequence.drain(..).next().ok_or_else(|| wm_err!("empty image stack"))?;
    base.pixels = from_rgba_f32_raw(out_rgba, w, h, precision, strip_alpha)
        .ok_or_else(|| wm_err!("failed to allocate stacked output image buffer"))?;
    base.set_color_type_from_pixels();
    sequence.push(base);
    Ok(())
}

// -----------------------------------------------------------------------------
// Burt-Adelson Gaussian & Laplacian Pyramid Engine
// -----------------------------------------------------------------------------

struct PyramidLevel {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

/// Separable 5-tap Burt-Adelson `[1, 4, 6, 4, 1] / 16` downsample by 2x (ceil dimensions).
fn downsample_plane(src: &[f32], w: usize, h: usize) -> PyramidLevel {
    let dw = w.div_ceil(2);
    let dh = h.div_ceil(2);
    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;

    // Horizontal blur + 2x subsample -> (dw x h)
    let mut tmp = vec![0.0f32; dw * h];
    tmp.par_chunks_exact_mut(dw).enumerate().for_each(|(y, out_row)| {
        let in_row = &src[y * w..(y + 1) * w];
        for (dx, out) in out_row.iter_mut().enumerate() {
            let cx = (dx * 2) as isize;
            let s0 = in_row[(cx - 2).clamp(0, max_x) as usize];
            let s1 = in_row[(cx - 1).clamp(0, max_x) as usize];
            let s2 = in_row[cx.clamp(0, max_x) as usize];
            let s3 = in_row[(cx + 1).clamp(0, max_x) as usize];
            let s4 = in_row[(cx + 2).clamp(0, max_x) as usize];
            *out = (s0 + 4.0 * s1 + 6.0 * s2 + 4.0 * s3 + s4) * 0.0625;
        }
    });

    // Vertical blur + 2x subsample -> (dw x dh)
    let mut dst = vec![0.0f32; dw * dh];
    dst.par_chunks_exact_mut(dw).enumerate().for_each(|(dy, out_row)| {
        let cy = (dy * 2) as isize;
        let r0 = &tmp[((cy - 2).clamp(0, max_y) as usize) * dw..][..dw];
        let r1 = &tmp[((cy - 1).clamp(0, max_y) as usize) * dw..][..dw];
        let r2 = &tmp[(cy.clamp(0, max_y) as usize) * dw..][..dw];
        let r3 = &tmp[((cy + 1).clamp(0, max_y) as usize) * dw..][..dw];
        let r4 = &tmp[((cy + 2).clamp(0, max_y) as usize) * dw..][..dw];
        for x in 0..dw {
            out_row[x] = (r0[x] + 4.0 * r1[x] + 6.0 * r2[x] + 4.0 * r3[x] + r4[x]) * 0.0625;
        }
    });

    PyramidLevel { w: dw, h: dh, data: dst }
}

/// Separable Burt-Adelson 2x upsample preserving constant planes exactly on arbitrary dimensions.
fn upsample_plane(src: &[f32], sw: usize, sh: usize, dst_w: usize, dst_h: usize) -> Vec<f32> {
    let max_sx = (sw - 1) as isize;
    let max_sy = (sh - 1) as isize;

    // Horizontal expand: (sw x sh) -> (dst_w x sh)
    let mut tmp = vec![0.0f32; dst_w * sh];
    tmp.par_chunks_exact_mut(dst_w).enumerate().for_each(|(sy, out_row)| {
        let in_row = &src[sy * sw..(sy + 1) * sw];
        for (dx, out) in out_row.iter_mut().enumerate() {
            let k = (dx / 2) as isize;
            *out = if dx.is_multiple_of(2) {
                let a = in_row[(k - 1).clamp(0, max_sx) as usize];
                let b = in_row[k.clamp(0, max_sx) as usize];
                let c = in_row[(k + 1).clamp(0, max_sx) as usize];
                (a + 6.0 * b + c) * 0.125
            } else {
                let a = in_row[k.clamp(0, max_sx) as usize];
                let b = in_row[(k + 1).clamp(0, max_sx) as usize];
                0.5 * (a + b)
            };
        }
    });

    // Vertical expand: (dst_w x sh) -> (dst_w x dst_h)
    let mut dst = vec![0.0f32; dst_w * dst_h];
    dst.par_chunks_exact_mut(dst_w).enumerate().for_each(|(dy, out_row)| {
        let k = (dy / 2) as isize;
        if dy.is_multiple_of(2) {
            let ra = &tmp[((k - 1).clamp(0, max_sy) as usize) * dst_w..][..dst_w];
            let rb = &tmp[(k.clamp(0, max_sy) as usize) * dst_w..][..dst_w];
            let rc = &tmp[((k + 1).clamp(0, max_sy) as usize) * dst_w..][..dst_w];
            for x in 0..dst_w {
                out_row[x] = (ra[x] + 6.0 * rb[x] + rc[x]) * 0.125;
            }
        } else {
            let ra = &tmp[(k.clamp(0, max_sy) as usize) * dst_w..][..dst_w];
            let rb = &tmp[((k + 1).clamp(0, max_sy) as usize) * dst_w..][..dst_w];
            for x in 0..dst_w {
                out_row[x] = 0.5 * (ra[x] + rb[x]);
            }
        }
    });

    dst
}

fn auto_pyramid_levels(w: usize, h: usize, requested: Option<usize>) -> usize {
    let min_dim = w.min(h).max(1) as f32;
    let max_useful = (min_dim.log2().floor() as usize).saturating_sub(1).clamp(1, 10);
    requested.map_or(max_useful, |r| r.clamp(1, max_useful))
}

fn build_gaussian_pyramid(plane: Vec<f32>, w: usize, h: usize, levels: usize) -> Vec<PyramidLevel> {
    let mut pyr = Vec::with_capacity(levels);
    pyr.push(PyramidLevel { w, h, data: plane });
    for _ in 1..levels {
        let prev = pyr.last().expect("pyramid has at least one level");
        if prev.w <= 2 || prev.h <= 2 {
            break;
        }
        pyr.push(downsample_plane(&prev.data, prev.w, prev.h));
    }
    pyr
}

fn build_laplacian_pyramid(
    plane: Vec<f32>,
    w: usize,
    h: usize,
    levels: usize,
) -> Vec<PyramidLevel> {
    let mut gauss = build_gaussian_pyramid(plane, w, h, levels);
    let n_levels = gauss.len();
    let mut lap = Vec::with_capacity(n_levels);

    for l in 0..(n_levels - 1) {
        let up = upsample_plane(
            &gauss[l + 1].data,
            gauss[l + 1].w,
            gauss[l + 1].h,
            gauss[l].w,
            gauss[l].h,
        );
        let diff: Vec<f32> =
            gauss[l].data.par_iter().zip(up.par_iter()).map(|(&g, &u)| g - u).collect();
        lap.push(PyramidLevel { w: gauss[l].w, h: gauss[l].h, data: diff });
    }
    // Top-level low-pass residual
    lap.push(gauss.pop().expect("gaussian pyramid is non-empty"));
    lap
}

fn collapse_laplacian_pyramid(lap: &[PyramidLevel]) -> Vec<f32> {
    let mut acc = lap.last().expect("laplacian pyramid is non-empty").data.clone();
    let mut cur_w = lap.last().expect("laplacian pyramid is non-empty").w;
    let mut cur_h = lap.last().expect("laplacian pyramid is non-empty").h;

    for level in lap.iter().rev().skip(1) {
        let up = upsample_plane(&acc, cur_w, cur_h, level.w, level.h);
        acc = level.data.par_iter().zip(up.par_iter()).map(|(&l, &u)| l + u).collect();
        cur_w = level.w;
        cur_h = level.h;
    }
    acc
}

/// Fuses `frames_rgba` using normalized per-frame weight maps `weights` via multi-resolution
/// Burt-Adelson Laplacian pyramid blending. Accumulates frame-by-frame to bound memory to O(W*H).
fn fuse_frames_laplacian_pyramid(
    frames_rgba: &[Vec<f32>],
    weights: &[Vec<f32>],
    w: usize,
    h: usize,
    levels: usize,
) -> Vec<f32> {
    let n = w * h;

    // Pre-allocate empty target Laplacian pyramids for R, G, B.
    let shape_pyr = build_gaussian_pyramid(vec![0.0; n], w, h, levels);
    let n_levels = shape_pyr.len();
    let mut acc_channels: [Vec<PyramidLevel>; 3] = std::array::from_fn(|_| {
        shape_pyr
            .iter()
            .map(|lvl| PyramidLevel { w: lvl.w, h: lvl.h, data: vec![0.0; lvl.w * lvl.h] })
            .collect()
    });
    let mut acc_alpha = vec![0.0f32; n];

    for (frame, weight_map) in frames_rgba.iter().zip(weights.iter()) {
        let w_pyr = build_gaussian_pyramid(weight_map.clone(), w, h, n_levels);

        // Weighted alpha blend directly at full resolution.
        acc_alpha.par_iter_mut().enumerate().for_each(|(i, a_out)| {
            *a_out += weight_map[i] * frame[i * 4 + 3];
        });

        for (ch, acc_lap) in acc_channels.iter_mut().enumerate() {
            let mut plane = Vec::with_capacity(n);
            for i in 0..n {
                plane.push(frame[i * 4 + ch]);
            }
            let lap = build_laplacian_pyramid(plane, w, h, n_levels);
            for l in 0..n_levels {
                acc_lap[l]
                    .data
                    .par_iter_mut()
                    .zip(lap[l].data.par_iter())
                    .zip(w_pyr[l].data.par_iter())
                    .for_each(|((acc, &lp), &wt)| {
                        *acc += wt * lp;
                    });
            }
        }
    }

    let r_out = collapse_laplacian_pyramid(&acc_channels[0]);
    let g_out = collapse_laplacian_pyramid(&acc_channels[1]);
    let b_out = collapse_laplacian_pyramid(&acc_channels[2]);

    let mut out_rgba = vec![0.0f32; n * 4];
    out_rgba.par_chunks_exact_mut(4).enumerate().for_each(|(i, px)| {
        px[0] = r_out[i].clamp(0.0, 1.0);
        px[1] = g_out[i].clamp(0.0, 1.0);
        px[2] = b_out[i].clamp(0.0, 1.0);
        px[3] = acc_alpha[i].clamp(0.0, 1.0);
    });
    out_rgba
}

/// Normalizes a set of non-negative weight planes across frames so each pixel sums to `1.0`.
fn normalize_weight_maps(weights: &mut [Vec<f32>]) {
    let k = weights.len();
    if k == 0 {
        return;
    }
    let n = weights[0].len();
    let inv_k = 1.0 / k as f32;

    let mut sums = vec![0.0f32; n];
    for w in weights.iter() {
        sums.par_iter_mut().zip(w.par_iter()).for_each(|(s, &v)| *s += v);
    }
    for w in weights.iter_mut() {
        w.par_iter_mut().zip(sums.par_iter()).for_each(|(v, &s)| {
            *v = if s > 1e-12 { *v / s } else { inv_k };
        });
    }
}

// -----------------------------------------------------------------------------
// -exposure-fuse: Mertens Exposure Fusion
// -----------------------------------------------------------------------------

/// Configuration for Mertens multi-resolution exposure fusion (`-exposure-fuse`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExposureFuseConfig {
    /// Contrast quality exponent in `[0.0, 5.0]` (default `1.0`).
    pub contrast: f32,
    /// Saturation quality exponent in `[0.0, 5.0]` (default `1.0`).
    pub saturation: f32,
    /// Well-exposedness quality exponent in `[0.0, 5.0]` (default `1.0`).
    pub exposure: f32,
    /// Well-exposedness Gaussian width around `0.5` in `[0.05, 1.0]` (default `0.2`).
    pub sigma: f32,
    /// Optional explicit Laplacian pyramid depth in `1..=12` (`None` = automatic).
    pub levels: Option<usize>,
}

impl Default for ExposureFuseConfig {
    fn default() -> Self {
        Self { contrast: 1.0, saturation: 1.0, exposure: 1.0, sigma: 0.2, levels: None }
    }
}

impl ExposureFuseConfig {
    /// Parses `'default'` or comma-separated options:
    /// `[contrast=0..5][,saturation=0..5][,exposure=0..5][,sigma=0.05..1][,levels=1..12|auto]`.
    ///
    /// # Errors
    /// Returns [`ArgParseErr`] if any parameter is malformed or out of range.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
            return Ok(Self::default());
        }

        let mut cfg = Self::default();
        for token in trimmed.split(',') {
            let tok = token.trim();
            if tok.is_empty() {
                continue;
            }
            let Some((raw_key, raw_val)) = tok.split_once('=') else {
                return Err(ArgParseErr::with_msg(format!(
                    "unexpected exposure-fuse token `{tok}` (use key=value such as contrast=1.0,saturation=1.2,exposure=1.0,sigma=0.2)"
                )));
            };
            let key = raw_key.trim().to_ascii_lowercase().replace('-', "_");
            let val = raw_val.trim();
            match key.as_str() {
                "contrast" | "wc" => {
                    cfg.contrast = parse_range_f32(val, 0.0, 5.0, "exposure-fuse contrast")?;
                }
                "saturation" | "sat" | "ws" => {
                    cfg.saturation = parse_range_f32(val, 0.0, 5.0, "exposure-fuse saturation")?;
                }
                "exposure" | "well_exposedness" | "we" => {
                    cfg.exposure = parse_range_f32(val, 0.0, 5.0, "exposure-fuse exposure")?;
                }
                "sigma" => {
                    cfg.sigma = parse_range_f32(val, 0.05, 1.0, "exposure-fuse sigma")?;
                }
                "levels" | "pyramid" => {
                    cfg.levels = parse_levels(val, "exposure-fuse levels")?;
                }
                _ => {
                    return Err(ArgParseErr::with_msg(format!(
                        "unknown exposure-fuse option `{raw_key}` (expected contrast, saturation, exposure, sigma, levels)"
                    )));
                }
            }
        }

        Ok(cfg)
    }
}

/// Computes the unnormalized Mertens (2007) quality weight map for a single RGBA frame.
fn mertens_weight_map(
    frame_rgba: &[f32],
    w: usize,
    h: usize,
    cfg: &ExposureFuseConfig,
) -> Vec<f32> {
    const METRIC_FLOOR: f32 = 1e-3;
    let n = w * h;

    // 1. Luminance plane for discrete 4-neighbor Laplacian contrast measure.
    let luma: Vec<f32> = frame_rgba
        .par_chunks_exact(4)
        .map(|px| 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2])
        .collect();

    let inv_two_sigma_sq = 1.0 / (2.0 * cfg.sigma * cfg.sigma);
    let max_x = w - 1;
    let max_y = h - 1;

    let mut weights = vec![0.0f32; n];
    weights.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(max_y);
        for (x, out) in out_row.iter_mut().enumerate() {
            let idx = y * w + x;
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(max_x);

            // Contrast: |4-neighbor Laplacian(Y)|
            let lap = (4.0 * luma[idx]
                - luma[y * w + xm1]
                - luma[y * w + xp1]
                - luma[ym1 * w + x]
                - luma[yp1 * w + x])
                .abs();

            let base = idx * 4;
            let r = frame_rgba[base];
            let g = frame_rgba[base + 1];
            let b = frame_rgba[base + 2];

            // Saturation: RGB channel standard deviation
            let mean = (r + g + b) / 3.0;
            let dr = r - mean;
            let dg = g - mean;
            let db = b - mean;
            let sat = ((dr * dr + dg * dg + db * db) / 3.0).sqrt();

            // Well-exposedness: Gaussian proximity to 0.5 across R, G, B
            let er = r - 0.5;
            let eg = g - 0.5;
            let eb = b - 0.5;
            let exp_q = (-(er * er + eg * eg + eb * eb) * inv_two_sigma_sq).exp();

            let wc = if cfg.contrast > 0.0 { (lap + METRIC_FLOOR).powf(cfg.contrast) } else { 1.0 };
            let ws =
                if cfg.saturation > 0.0 { (sat + METRIC_FLOOR).powf(cfg.saturation) } else { 1.0 };
            let we = if cfg.exposure > 0.0 { (exp_q + 1e-6).powf(cfg.exposure) } else { 1.0 };
            *out = wc * ws * we;
        }
    });

    weights
}

/// Blends bracketed exposures on the image stack directly into a natural SDR image using
/// Mertens multi-resolution Laplacian pyramid exposure fusion (`-exposure-fuse`).
pub fn exposure_fuse(
    sequence: &mut Vec<Image>,
    config: &ExposureFuseConfig,
) -> Result<(), MagickError> {
    let (w_u32, h_u32) = validate_stack_dimensions(sequence, "-exposure-fuse")?;
    let (w, h) = (w_u32 as usize, h_u32 as usize);
    let precision = BitPrecision::max_of(sequence.iter());

    let frames_rgba: Vec<Vec<f32>> =
        sequence.par_iter().map(|img| to_rgba_f32_raw(&img.pixels)).collect();
    let strip_alpha = !any_varying_alpha(&frames_rgba);

    let mut weights: Vec<Vec<f32>> =
        frames_rgba.par_iter().map(|f| mertens_weight_map(f, w, h, config)).collect();
    normalize_weight_maps(&mut weights);

    let levels = auto_pyramid_levels(w, h, config.levels);
    let out_rgba = fuse_frames_laplacian_pyramid(&frames_rgba, &weights, w, h, levels);

    finish_stacked_output(sequence, &out_rgba, w_u32, h_u32, precision, strip_alpha)
}

// -----------------------------------------------------------------------------
// -median-stack: Temporal Statistics Stacking (Median / Mean / Trimmed / Sigma-Clip)
// -----------------------------------------------------------------------------

/// Per-pixel statistical reduction mode for multi-frame stacking (`-median-stack`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StackStatMode {
    /// Exact per-channel median (vanishes transient moving objects and crushes impulse noise).
    #[default]
    Median,
    /// Arithmetic mean across all frames (maximum Gaussian noise reduction for static scenes).
    Mean,
    /// Trimmed mean discarding the lowest and highest `trim` fraction of samples.
    TrimmedMean,
    /// Robust median/MAD sigma-clipped mean (rejects outliers then averages inliers).
    SigmaClip,
    /// Per-channel minimum across frames.
    Min,
    /// Per-channel maximum across frames (star trails / light painting).
    Max,
}

impl StackStatMode {
    fn parse(val: &str) -> Result<Self, ArgParseErr> {
        let norm: String =
            val.trim().to_ascii_lowercase().chars().filter(|&c| c != '-' && c != '_').collect();
        match norm.as_str() {
            "median" => Ok(Self::Median),
            "mean" | "average" | "avg" => Ok(Self::Mean),
            "trimmed" | "trimmedmean" | "trim" => Ok(Self::TrimmedMean),
            "sigmaclip" | "sigma" | "kappa" | "kappasigma" => Ok(Self::SigmaClip),
            "min" | "minimum" | "darken" => Ok(Self::Min),
            "max" | "maximum" | "lighten" => Ok(Self::Max),
            _ => Err(ArgParseErr::with_msg(format!(
                "invalid median-stack mode `{val}` (expected median, mean, trimmed, sigma-clip, min, or max)"
            ))),
        }
    }
}

/// Configuration for multi-frame statistical stacking (`-median-stack`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MedianStackConfig {
    /// Reduction statistic (default [`StackStatMode::Median`]).
    pub mode: StackStatMode,
    /// Fraction to drop from each tail for `TrimmedMean` in `[0.0, 0.45]` (default `0.2`).
    pub trim: f32,
    /// Outlier rejection threshold in robust standard deviations for `SigmaClip` in `[0.5, 10.0]`
    /// (default `2.0`).
    pub sigma: f32,
}

impl Default for MedianStackConfig {
    fn default() -> Self {
        Self { mode: StackStatMode::Median, trim: 0.2, sigma: 2.0 }
    }
}

impl MedianStackConfig {
    /// Parses `'default'`, a mode name (`median`, `mean`, `trimmed`, `sigma-clip`, `min`, `max`),
    /// or comma-separated options: `[mode=...][,trim=0..0.45][,sigma=0.5..10]`.
    ///
    /// # Errors
    /// Returns [`ArgParseErr`] if any parameter is malformed or out of range.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
            return Ok(Self::default());
        }

        let mut cfg = Self::default();
        for token in trimmed.split(',') {
            let tok = token.trim();
            if tok.is_empty() {
                continue;
            }
            if let Some((raw_key, raw_val)) = tok.split_once('=') {
                let key = raw_key.trim().to_ascii_lowercase().replace('-', "_");
                let val = raw_val.trim();
                match key.as_str() {
                    "mode" | "stat" | "method" => {
                        cfg.mode = StackStatMode::parse(val)?;
                    }
                    "trim" => {
                        cfg.trim = parse_range_f32(val, 0.0, 0.45, "median-stack trim")?;
                    }
                    "sigma" | "kappa" => {
                        cfg.sigma = parse_range_f32(val, 0.5, 10.0, "median-stack sigma")?;
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown median-stack option `{raw_key}` (expected mode, trim, sigma)"
                        )));
                    }
                }
            } else {
                cfg.mode = StackStatMode::parse(tok)?;
            }
        }

        Ok(cfg)
    }
}

#[inline]
fn reduce_samples(samples: &mut [f32], cfg: &MedianStackConfig) -> f32 {
    let k = samples.len();
    match cfg.mode {
        StackStatMode::Mean => samples.iter().copied().sum::<f32>() / k as f32,
        StackStatMode::Min => samples.iter().copied().fold(f32::INFINITY, f32::min),
        StackStatMode::Max => samples.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        StackStatMode::Median => {
            samples.sort_unstable_by(f32::total_cmp);
            let mid = k / 2;
            if k.is_multiple_of(2) { 0.5 * (samples[mid - 1] + samples[mid]) } else { samples[mid] }
        }
        StackStatMode::TrimmedMean => {
            samples.sort_unstable_by(f32::total_cmp);
            let drop_n = ((k as f32) * cfg.trim).floor() as usize;
            let drop_n = drop_n.min((k - 1) / 2);
            let slice = &samples[drop_n..(k - drop_n)];
            slice.iter().copied().sum::<f32>() / slice.len() as f32
        }
        StackStatMode::SigmaClip => {
            samples.sort_unstable_by(f32::total_cmp);
            let mid = k / 2;
            let med = if k.is_multiple_of(2) {
                0.5 * (samples[mid - 1] + samples[mid])
            } else {
                samples[mid]
            };
            // Robust standard deviation via Median Absolute Deviation (MAD * 1.4826).
            let mut devs: Vec<f32> = samples.iter().map(|&v| (v - med).abs()).collect();
            devs.sort_unstable_by(f32::total_cmp);
            let mad =
                if k.is_multiple_of(2) { 0.5 * (devs[mid - 1] + devs[mid]) } else { devs[mid] };
            let thresh = (mad * 1.4826 * cfg.sigma).max(1e-5);

            let mut sum = 0.0f32;
            let mut count = 0usize;
            for &v in samples.iter() {
                if (v - med).abs() <= thresh {
                    sum += v;
                    count += 1;
                }
            }
            if count > 0 { sum / count as f32 } else { med }
        }
    }
}

/// Combines all frames on the image stack via per-pixel temporal statistics (`-median-stack`),
/// removing transient moving subjects and suppressing noise while preserving 8/16/32F precision.
pub fn median_stack(
    sequence: &mut Vec<Image>,
    config: &MedianStackConfig,
) -> Result<(), MagickError> {
    let (w_u32, h_u32) = validate_stack_dimensions(sequence, "-median-stack")?;
    let (w, h) = (w_u32 as usize, h_u32 as usize);
    let precision = BitPrecision::max_of(sequence.iter());

    let frames_rgba: Vec<Vec<f32>> =
        sequence.par_iter().map(|img| to_rgba_f32_raw(&img.pixels)).collect();
    let strip_alpha = !any_varying_alpha(&frames_rgba);
    let k = frames_rgba.len();

    let row_stride = w * 4;
    let mut out_rgba = vec![0.0f32; w * h * 4];
    out_rgba.par_chunks_exact_mut(row_stride).enumerate().for_each(|(y, out_row)| {
        let mut scratch = vec![0.0f32; k];
        let row_offset = y * row_stride;
        for (i, out_val) in out_row.iter_mut().enumerate() {
            let idx = row_offset + i;
            for (slot, frame) in scratch.iter_mut().zip(frames_rgba.iter()) {
                *slot = frame[idx];
            }
            *out_val = reduce_samples(&mut scratch, config).clamp(0.0, 1.0);
        }
    });

    finish_stacked_output(sequence, &out_rgba, w_u32, h_u32, precision, strip_alpha)
}

// -----------------------------------------------------------------------------
// -focus-stack: Local Laplacian / Gradient Focus Stacking
// -----------------------------------------------------------------------------

/// Configuration for multi-resolution focus stacking (`-focus-stack`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FocusStackConfig {
    /// Gaussian aggregation radius (pixels) for the local focus measure in `[0.5, 30.0]`
    /// (default `3.0`).
    pub radius: f32,
    /// Weight-map smoothing sigma (pixels) in `[0.0, 20.0]` (default `1.5`).
    pub smoothness: f32,
    /// Sharpness selectivity exponent in `[1.0, 16.0]` for soft focus weighting (default `4.0`).
    pub power: f32,
    /// When `true`, uses winner-take-all hard selection (smoothed by `smoothness`) before pyramid
    /// blending; when `false` (default), uses soft power-weighted focus maps.
    pub hard: bool,
    /// Optional explicit Laplacian pyramid depth in `1..=12` (`None` = automatic).
    pub levels: Option<usize>,
}

impl Default for FocusStackConfig {
    fn default() -> Self {
        Self { radius: 3.0, smoothness: 1.5, power: 4.0, hard: false, levels: None }
    }
}

impl FocusStackConfig {
    /// Parses `'default'` or comma-separated options:
    /// `[radius=0.5..30][,smoothness=0..20][,power=1..16][,hard=true|false][,levels=1..12|auto]`.
    ///
    /// # Errors
    /// Returns [`ArgParseErr`] if any parameter is malformed or out of range.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
            return Ok(Self::default());
        }

        let mut cfg = Self::default();
        for token in trimmed.split(',') {
            let tok = token.trim();
            if tok.is_empty() {
                continue;
            }
            if let Some((raw_key, raw_val)) = tok.split_once('=') {
                let key = raw_key.trim().to_ascii_lowercase().replace('-', "_");
                let val = raw_val.trim();
                match key.as_str() {
                    "radius" | "window" => {
                        cfg.radius = parse_range_f32(val, 0.5, 30.0, "focus-stack radius")?;
                    }
                    "smoothness" | "smooth" | "feather" => {
                        cfg.smoothness = parse_range_f32(val, 0.0, 20.0, "focus-stack smoothness")?;
                    }
                    "power" | "sharpness" | "contrast_power" => {
                        cfg.power = parse_range_f32(val, 1.0, 16.0, "focus-stack power")?;
                    }
                    "hard" | "wta" => {
                        cfg.hard = parse_bool(val, "focus-stack hard")?;
                    }
                    "levels" | "pyramid" => {
                        cfg.levels = parse_levels(val, "focus-stack levels")?;
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown focus-stack option `{raw_key}` (expected radius, smoothness, power, hard, levels)"
                        )));
                    }
                }
            } else if matches!(tok.to_ascii_lowercase().as_str(), "hard" | "wta") {
                cfg.hard = true;
            } else if matches!(tok.to_ascii_lowercase().as_str(), "soft") {
                cfg.hard = false;
            } else {
                return Err(ArgParseErr::with_msg(format!(
                    "unexpected focus-stack token `{tok}` (use key=value such as radius=3,smoothness=1.5,power=4)"
                )));
            }
        }

        Ok(cfg)
    }
}

/// Computes a local Sum-Modified-Laplacian + Tenengrad sharpness focus map for one RGBA frame.
fn compute_focus_map(frame_rgba: &[f32], w: usize, h: usize, radius: f32) -> Vec<f32> {
    let luma: Vec<f32> = frame_rgba
        .par_chunks_exact(4)
        .map(|px| 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2])
        .collect();

    let max_x = w - 1;
    let max_y = h - 1;
    let mut raw_focus = vec![0.0f32; w * h];

    raw_focus.par_chunks_exact_mut(w).enumerate().for_each(|(y, out_row)| {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(max_y);
        let top = &luma[ym1 * w..(ym1 + 1) * w];
        let mid = &luma[y * w..(y + 1) * w];
        let bot = &luma[yp1 * w..(yp1 + 1) * w];

        for (x, out) in out_row.iter_mut().enumerate() {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(max_x);
            let c = mid[x];

            // Modified Laplacian (Nayar & Nakagawa): |d2I/dx2| + |d2I/dy2|
            let ml = (2.0 * c - mid[xm1] - mid[xp1]).abs() + (2.0 * c - top[x] - bot[x]).abs();

            // Tenengrad Sobel gradient magnitude
            let gx = (-top[xm1] + top[xp1] - 2.0 * mid[xm1] + 2.0 * mid[xp1] - bot[xm1] + bot[xp1])
                * 0.25;
            let gy =
                (-top[xm1] - 2.0 * top[x] - top[xp1] + bot[xm1] + 2.0 * bot[x] + bot[xp1]) * 0.25;

            *out = ml + 0.5 * gx.hypot(gy);
        }
    });

    gaussian_blur_plane_f32(&raw_focus, w, h, radius)
}

/// Merges macro/landscape focus brackets on the image stack via local Laplacian/gradient focus
/// maps and multi-resolution Laplacian pyramid blending (`-focus-stack`).
pub fn focus_stack(
    sequence: &mut Vec<Image>,
    config: &FocusStackConfig,
) -> Result<(), MagickError> {
    let (w_u32, h_u32) = validate_stack_dimensions(sequence, "-focus-stack")?;
    let (w, h) = (w_u32 as usize, h_u32 as usize);
    let precision = BitPrecision::max_of(sequence.iter());

    let frames_rgba: Vec<Vec<f32>> =
        sequence.par_iter().map(|img| to_rgba_f32_raw(&img.pixels)).collect();
    let strip_alpha = !any_varying_alpha(&frames_rgba);
    let k = frames_rgba.len();
    let n = w * h;

    // 1. Compute local focus sharpness map for each frame.
    let focus_maps: Vec<Vec<f32>> =
        frames_rgba.par_iter().map(|f| compute_focus_map(f, w, h, config.radius)).collect();

    // 2. Build per-frame focus weights from local sharpness maxima.
    let inv_k = 1.0 / k as f32;
    let power = config.power;
    let hard = config.hard;
    let mut weights: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0f32; n]).collect();

    // Compute per-pixel max focus and winning index in parallel across pixels.
    let pixel_winners: Vec<(f32, usize)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut best_val = -1.0f32;
            let mut best_idx = 0usize;
            for (f_idx, fmap) in focus_maps.iter().enumerate() {
                if fmap[i] > best_val {
                    best_val = fmap[i];
                    best_idx = f_idx;
                }
            }
            (best_val, best_idx)
        })
        .collect();

    weights.par_iter_mut().enumerate().for_each(|(f_idx, w_plane)| {
        let fmap = &focus_maps[f_idx];
        for (i, w_out) in w_plane.iter_mut().enumerate() {
            let (max_f, best_idx) = pixel_winners[i];
            if max_f <= 1e-5 {
                *w_out = inv_k;
            } else if hard {
                *w_out = if f_idx == best_idx { 1.0 } else { 0.0 };
            } else {
                *w_out = (fmap[i] / max_f).clamp(0.0, 1.0).powf(power);
            }
        }
    });

    if config.smoothness > 0.0 {
        weights = weights
            .into_par_iter()
            .map(|w_plane| gaussian_blur_plane_f32(&w_plane, w, h, config.smoothness))
            .collect();
    }
    normalize_weight_maps(&mut weights);

    // 3. Fuse via Laplacian pyramid to prevent focus-boundary halos.
    let levels = auto_pyramid_levels(w, h, config.levels);
    let out_rgba = fuse_frames_laplacian_pyramid(&frames_rgba, &weights, w, h, levels);

    finish_stacked_output(sequence, &out_rgba, w_u32, h_u32, precision, strip_alpha)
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
                filename: "frame.png".into(),
                color_type: ExtendedColorType::Rgb8,
            },
            animation: Default::default(),
        }
    }

    #[test]
    fn parse_photo_stack_configs() {
        assert_eq!(
            ExposureFuseConfig::parse_arg("default").unwrap(),
            ExposureFuseConfig::default()
        );
        let ef = ExposureFuseConfig::parse_arg(
            "contrast=1.5,saturation=0.8,exposure=1.2,sigma=0.25,levels=5",
        )
        .unwrap();
        assert!((ef.contrast - 1.5).abs() < 1e-6);
        assert!((ef.saturation - 0.8).abs() < 1e-6);
        assert!((ef.exposure - 1.2).abs() < 1e-6);
        assert!((ef.sigma - 0.25).abs() < 1e-6);
        assert_eq!(ef.levels, Some(5));
        assert!(ExposureFuseConfig::parse_arg("levels=0").is_err());

        assert_eq!(MedianStackConfig::parse_arg("default").unwrap(), MedianStackConfig::default());
        let ms = MedianStackConfig::parse_arg("sigma-clip,sigma=2.5").unwrap();
        assert_eq!(ms.mode, StackStatMode::SigmaClip);
        assert!((ms.sigma - 2.5).abs() < 1e-6);
        let tm = MedianStackConfig::parse_arg("mode=trimmed,trim=0.25").unwrap();
        assert_eq!(tm.mode, StackStatMode::TrimmedMean);
        assert!((tm.trim - 0.25).abs() < 1e-6);
        assert!(MedianStackConfig::parse_arg("mode=bogus").is_err());

        assert_eq!(FocusStackConfig::parse_arg("default").unwrap(), FocusStackConfig::default());
        let fs =
            FocusStackConfig::parse_arg("radius=4.5,smoothness=2.0,power=6,hard=true,levels=4")
                .unwrap();
        assert!((fs.radius - 4.5).abs() < 1e-6);
        assert!((fs.smoothness - 2.0).abs() < 1e-6);
        assert!((fs.power - 6.0).abs() < 1e-6);
        assert!(fs.hard);
        assert_eq!(fs.levels, Some(4));
        assert!(FocusStackConfig::parse_arg("radius=0").is_err());
    }

    #[test]
    fn laplacian_pyramid_reconstructs_arbitrary_odd_dimensions_accurately() {
        let (w, h) = (37usize, 29usize);
        let src: Vec<f32> = (0..(w * h))
            .map(|i| {
                let x = (i % w) as f32 / w as f32;
                let y = (i / w) as f32 / h as f32;
                (0.5 + 0.4 * (x * 11.0).sin() * (y * 7.0).cos()).clamp(0.0, 1.0)
            })
            .collect();
        let lap = build_laplacian_pyramid(src.clone(), w, h, 5);
        let recon = collapse_laplacian_pyramid(&lap);
        let max_err =
            src.iter().zip(recon.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "pyramid reconstruction error too large: {max_err}");
    }

    #[test]
    fn exposure_fuse_selects_well_exposed_regions_from_bracketed_frames() {
        // 64x32 scene: left half = bright window, right half = dark interior.
        // Frame 0 (short exposure): window well-exposed (135), interior crushed black (8).
        // Frame 1 (long exposure): window blown white (254), interior well-exposed (130).
        let mut short_exp = RgbImage::new(64, 32);
        let mut long_exp = RgbImage::new(64, 32);
        for y in 0..32u32 {
            for x in 0..64u32 {
                if x < 32 {
                    let stripe = if (x + y).is_multiple_of(4) { 20 } else { 0 };
                    short_exp.put_pixel(x, y, Rgb([125 + stripe, 130 + stripe, 145 + stripe]));
                    long_exp.put_pixel(x, y, Rgb([254, 254, 254]));
                } else {
                    let stripe = if (x + y).is_multiple_of(4) { 20 } else { 0 };
                    short_exp.put_pixel(x, y, Rgb([6, 6, 8]));
                    long_exp.put_pixel(x, y, Rgb([120 + stripe, 115 + stripe, 105 + stripe]));
                }
            }
        }

        let mut seq = vec![make_rgb8(short_exp), make_rgb8(long_exp)];
        exposure_fuse(&mut seq, &ExposureFuseConfig::default()).unwrap();
        assert_eq!(seq.len(), 1);
        let out = seq[0].pixels.as_rgb8().unwrap();

        // Left half should retain well-exposed window (~125..165), not blown 254.
        let win = out.get_pixel(10, 16).0[0];
        assert!((100..=185).contains(&win), "expected well-exposed window on left, got {win}");
        // Right half should retain well-exposed interior (~105..160), not crushed 6.
        let interior = out.get_pixel(54, 16).0[0];
        assert!(
            (90..=170).contains(&interior),
            "expected well-exposed interior on right, got {interior}"
        );
    }

    #[test]
    fn median_stack_vanishes_moving_subject_and_preserves_16bit() {
        // 5 tripod frames of a static 16-bit gray background [25000, 26000, 27000],
        // with a bright red moving tourist appearing at a different x-position in each frame.
        let mut seq = Vec::new();
        for f in 0..5u32 {
            let tx = 4 + f * 6;
            let buf = ImageBuffer::from_fn(40, 20, |x, y| {
                if (tx..(tx + 4)).contains(&x) && (6..14).contains(&y) {
                    Rgba([62000u16, 4000, 4000, 65535])
                } else {
                    Rgba([25000u16, 26000, 27000, 65535])
                }
            });
            seq.push(Image {
                format: None,
                exif: None,
                xmp: None,
                icc: None,
                cicp: None,
                pixels: DynamicImage::ImageRgba16(buf),
                properties: InputProperties {
                    filename: format!("tripod_{f}.png").into(),
                    color_type: ExtendedColorType::Rgba16,
                },
                animation: Default::default(),
            });
        }

        median_stack(&mut seq, &MedianStackConfig::default()).unwrap();
        assert_eq!(seq.len(), 1);
        // All inputs were opaque, so output strips alpha and stays 16-bit RGB.
        let out = seq[0].pixels.as_rgb16().expect("16-bit RGB output preserved");
        for y in 0..20 {
            for x in 0..40 {
                assert_eq!(
                    out.get_pixel(x, y).0,
                    [25000, 26000, 27000],
                    "moving tourist at ({x},{y}) should vanish completely"
                );
            }
        }
    }

    #[test]
    fn focus_stack_merges_sharp_halves_from_two_focus_brackets() {
        // 64x32 checkerboard pattern:
        // Frame 0: crisp left half, blurred right half.
        // Frame 1: blurred left half, crisp right half.
        let sharp = RgbImage::from_fn(64, 32, |x, y| {
            let v = if ((x / 2) + (y / 2)).is_multiple_of(2) { 230 } else { 30 };
            Rgb([v, v, v])
        });
        let blurred_plane = gaussian_blur_plane_f32(
            &sharp.pixels().iter().map(|p| f32::from(p[0]) / 255.0).collect::<Vec<_>>(),
            64,
            32,
            4.0,
        );
        let blur_px = |x: u32, y: u32| -> Rgb<u8> {
            let v = (blurred_plane[(y as usize) * 64 + (x as usize)] * 255.0).round() as u8;
            Rgb([v, v, v])
        };

        let frame_near =
            RgbImage::from_fn(
                64,
                32,
                |x, y| {
                    if x < 32 { *sharp.get_pixel(x, y) } else { blur_px(x, y) }
                },
            );
        let frame_far =
            RgbImage::from_fn(
                64,
                32,
                |x, y| {
                    if x >= 32 { *sharp.get_pixel(x, y) } else { blur_px(x, y) }
                },
            );

        let mut seq = vec![make_rgb8(frame_near), make_rgb8(frame_far)];
        focus_stack(&mut seq, &FocusStackConfig::default()).unwrap();
        assert_eq!(seq.len(), 1);
        let out = seq[0].pixels.as_rgb8().unwrap();

        // Compute local contrast (mean abs diff from 128) on BOTH left and right halves.
        let contrast_in = |x_range: std::ops::Range<u32>| -> f32 {
            let mut sum = 0.0f32;
            let mut cnt = 0usize;
            for y in 4..28 {
                for x in x_range.clone() {
                    sum += f32::from(out.get_pixel(x, y).0[0].abs_diff(128));
                    cnt += 1;
                }
            }
            sum / cnt as f32
        };
        let left_c = contrast_in(4..26);
        let right_c = contrast_in(38..60);
        assert!(left_c > 75.0, "left half should preserve sharp near-focus detail, got {left_c}");
        assert!(right_c > 75.0, "right half should preserve sharp far-focus detail, got {right_c}");
    }

    #[test]
    fn stacking_rejects_mismatched_dimensions_and_single_frame() {
        let mut single = vec![make_rgb8(RgbImage::new(8, 8))];
        assert!(exposure_fuse(&mut single, &ExposureFuseConfig::default()).is_err());
        assert!(median_stack(&mut single, &MedianStackConfig::default()).is_err());
        assert!(focus_stack(&mut single, &FocusStackConfig::default()).is_err());

        let mut mismatch = vec![make_rgb8(RgbImage::new(8, 8)), make_rgb8(RgbImage::new(10, 8))];
        assert!(exposure_fuse(&mut mismatch, &ExposureFuseConfig::default()).is_err());
        assert!(median_stack(&mut mismatch, &MedianStackConfig::default()).is_err());
        assert!(focus_stack(&mut mismatch, &FocusStackConfig::default()).is_err());
    }
}
