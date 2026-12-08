//! Photographic film and optical glow effects:
//! - `-grain`: Luminance-weighted organic film grain (amount, size, roughness, monochrome/color)
//!   backed by multi-octave `noise::Fbm<Perlin>`.
//! - `-halation`: Linear-light highlight-thresholded red/orange film scatter (or custom-tinted
//!   optical bloom).
//! - `-orton`: Linear-light soft-focus dreamy glow combining sharp detail with blurred luminous
//!   highlights.

use noise::{Fbm, MultiFractal, NoiseFn, Perlin};
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr,
    arg_parsers::Color,
    error::MagickError,
    image::Image,
    operations::{
        blur::gaussian_blur_plane_f32,
        pixel_format::{
            ensure_rgb_preserving_depth, extract_rgb_f32, linear_to_srgb, srgb_to_linear,
            write_rgb_f32,
        },
    },
};

// -----------------------------------------------------------------------------
// Shared parsing & math helpers
// -----------------------------------------------------------------------------

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom <= 1e-7 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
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

fn parse_unit_or_pct_f32(val: &str, lo: f32, hi: f32, label: &str) -> Result<f32, ArgParseErr> {
    let trimmed = val.trim();
    let parsed = if let Some(pct) = trimmed.strip_suffix('%') {
        let p: f32 = pct
            .trim()
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid {label} `{val}`")))?;
        p / 100.0
    } else {
        trimmed
            .parse::<f32>()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid {label} `{val}`")))?
    };
    if !parsed.is_finite() || parsed < lo || parsed > hi {
        return Err(ArgParseErr::with_msg(format!(
            "{label} must be in {lo}..={hi} (or {}%..={}%), got `{val}`",
            lo * 100.0,
            hi * 100.0
        )));
    }
    Ok(parsed)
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

/// Fast deterministic spatial hash in `[-1.0, 1.0]` used as high-frequency silver-halide micro-grain.
#[inline]
fn micro_grain_hash(x: u32, y: u32, seed: u32) -> f32 {
    let mut h = x
        .wrapping_mul(0x9E37_79B1)
        .wrapping_add(y.wrapping_mul(0x85EB_CA77))
        .wrapping_add(seed.wrapping_mul(0xC2B2_AE3D));
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    // Map u32 to [-1.0, 1.0] using two independent 16-bit halves for a triangular-like distribution
    // closer to Gaussian silver-halide clumping than uniform white noise.
    let u1 = (h & 0xFFFF) as f32 / 65535.0;
    let u2 = ((h >> 16) & 0xFFFF) as f32 / 65535.0;
    (u1 + u2) - 1.0
}

// -----------------------------------------------------------------------------
// -grain: Luminance-Weighted Organic Film Grain
// -----------------------------------------------------------------------------

/// Configuration for organic photographic film grain (`-grain`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrainConfig {
    /// Grain intensity in `[0.0, 100.0]` (`0` = no-op, default `25.0`).
    pub amount: f32,
    /// Grain particle scale in `[0.0, 100.0]` (`0` = fine, `100` = coarse; default `25.0`).
    pub size: f32,
    /// Grain clumping irregularity in `[0.0, 100.0]` (`0` = smooth, `100` = rough; default `50.0`).
    pub roughness: f32,
    /// When `true` (default), applies luminance-only monochrome grain; when `false`, adds coherent
    /// 3-channel color dye-cloud grain.
    pub monochrome: bool,
    /// Deterministic PRNG/noise seed (default `42`).
    pub seed: u32,
}

impl Default for GrainConfig {
    fn default() -> Self {
        Self { amount: 25.0, size: 25.0, roughness: 50.0, monochrome: true, seed: 42 }
    }
}

impl GrainConfig {
    /// Parses `'default'`, a positional amount (`30`), or comma-separated options:
    /// `[amount=0..100][,size=0..100][,roughness=0..100][,monochrome|color][,seed=u32]`.
    ///
    /// # Errors
    /// Returns [`ArgParseErr`] if any parameter is malformed or out of range.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "grain requires a value (e.g. `default`, `30`, or `amount=35,size=30,roughness=55,monochrome`)",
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
                    "amount" | "strength" | "intensity" => {
                        cfg.amount = parse_range_f32(val, 0.0, 100.0, "grain amount")?;
                        amount_set = true;
                    }
                    "size" | "scale" => {
                        cfg.size = parse_range_f32(val, 0.0, 100.0, "grain size")?;
                    }
                    "roughness" | "rough" | "clump" => {
                        cfg.roughness = parse_range_f32(val, 0.0, 100.0, "grain roughness")?;
                    }
                    "monochrome" | "mono" => {
                        cfg.monochrome = parse_bool(val, "grain monochrome")?;
                    }
                    "color" | "colour" | "chroma" => {
                        cfg.monochrome = !parse_bool(val, "grain color")?;
                    }
                    "mode" => match val.to_ascii_lowercase().as_str() {
                        "mono" | "monochrome" | "luma" | "bw" => cfg.monochrome = true,
                        "color" | "colour" | "rgb" | "chroma" => cfg.monochrome = false,
                        _ => {
                            return Err(ArgParseErr::with_msg(format!(
                                "invalid grain mode `{val}` (expected monochrome or color)"
                            )));
                        }
                    },
                    "seed" => {
                        cfg.seed = val.parse::<u32>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid grain seed `{val}`"))
                        })?;
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown grain option `{raw_key}` (expected amount, size, roughness, monochrome, color, seed)"
                        )));
                    }
                }
            } else {
                match tok.to_ascii_lowercase().as_str() {
                    "monochrome" | "mono" | "bw" => cfg.monochrome = true,
                    "color" | "colour" | "rgb" | "chroma" => cfg.monochrome = false,
                    _ if !amount_set => {
                        cfg.amount = parse_range_f32(tok, 0.0, 100.0, "grain amount")?;
                        amount_set = true;
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unexpected grain token `{tok}` (use key=value such as size=30,roughness=55,color)"
                        )));
                    }
                }
            }
        }

        Ok(cfg)
    }
}

/// Applies luminance-weighted organic film grain (`-grain`) preserving native bit depth
/// (8-bit, 16-bit, 32-bit float) and alpha channels.
pub fn apply_grain(image: &mut Image, config: &GrainConfig) -> Result<(), MagickError> {
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 || config.amount <= 1e-6 {
        return Ok(());
    }

    if !config.monochrome {
        ensure_rgb_preserving_depth(image);
    }

    let mut rgb = extract_rgb_f32(&image.pixels);

    let amt = (config.amount / 100.0).clamp(0.0, 1.0);
    let size_norm = (config.size / 100.0).clamp(0.0, 1.0);
    let rough_norm = (config.roughness / 100.0).clamp(0.0, 1.0);

    // Physical grain diameter in pixels: ~0.75px (size=0) to ~6.0px (size=100).
    let grain_px = 0.75 + 5.25 * size_norm as f64;
    let base_freq = 1.0 / grain_px;

    // Roughness controls FBM persistence, lacunarity, and fine micro-grain mix.
    let octaves = if rough_norm < 0.2 { 2 } else { 3 };
    let persistence = 0.25 + 0.55 * rough_norm as f64;
    let lacunarity = 1.9 + 0.55 * rough_norm as f64;

    let make_fbm = |seed: u32| {
        Fbm::<Perlin>::new(seed)
            .set_octaves(octaves)
            .set_frequency(base_freq)
            .set_lacunarity(lacunarity)
            .set_persistence(persistence)
    };

    let fbm_l = make_fbm(config.seed);
    let fbm_r = make_fbm(config.seed.wrapping_add(1013));
    let fbm_g = make_fbm(config.seed.wrapping_add(2027));
    let fbm_b = make_fbm(config.seed.wrapping_add(3041));

    // Rotate sampling coordinates to eliminate Perlin grid axis alignment.
    const COS_R: f64 = 0.917_120_822_8; // cos(0.41 rad)
    const SIN_R: f64 = 0.398_609_327_9; // sin(0.41 rad)

    // Normalize overall amplitude so roughness changes texture character without shifting total RMS.
    let micro_mix = 0.20 + 0.45 * rough_norm;
    let fbm_mix = 1.0 - 0.45 * micro_mix;
    let fbm_norm = 1.0 / (1.0 + persistence * 0.5) as f32;
    let max_delta = amt * 0.24;
    let monochrome = config.monochrome;
    let seed = config.seed;

    rgb.par_chunks_exact_mut(width).enumerate().for_each(|(y, row)| {
        let yf = y as f64 + 13.7;
        for (x, px) in row.iter_mut().enumerate() {
            let xf = x as f64 + 29.3;
            let u = xf * COS_R - yf * SIN_R;
            let v = xf * SIN_R + yf * COS_R;

            let c = *px;
            let luma = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).clamp(0.0, 1.0);
            // Bell-shaped film grain envelope: peaks in midtones, rolls off cleanly in blacks/whites.
            let mid_bell = (4.0 * luma * (1.0 - luma)).max(0.0).powf(0.65);
            let end_rolloff = smoothstep(0.0, 0.06, luma) * smoothstep(0.0, 0.06, 1.0 - luma);
            let env = (0.15 + 0.85 * mid_bell) * end_rolloff;
            if env <= 1e-6 {
                continue;
            }

            let scale = max_delta * env;
            let f_l = (fbm_l.get([u, v]) as f32) * fbm_norm;
            let m_l = micro_grain_hash(x as u32, y as u32, seed);
            let g_l = fbm_mix * f_l + micro_mix * m_l;

            if monochrome {
                let d = g_l * scale;
                *px = [
                    (c[0] + d).clamp(0.0, 1.0),
                    (c[1] + d).clamp(0.0, 1.0),
                    (c[2] + d).clamp(0.0, 1.0),
                ];
            } else {
                // Coherent dye-cloud color grain: 60% shared luminance structure + 40% per-channel dye.
                let g_r = fbm_mix * ((fbm_r.get([u, v]) as f32) * fbm_norm)
                    + micro_mix * micro_grain_hash(x as u32, y as u32, seed.wrapping_add(1013));
                let g_g = fbm_mix * ((fbm_g.get([u, v]) as f32) * fbm_norm)
                    + micro_mix * micro_grain_hash(x as u32, y as u32, seed.wrapping_add(2027));
                let g_b = fbm_mix * ((fbm_b.get([u, v]) as f32) * fbm_norm)
                    + micro_mix * micro_grain_hash(x as u32, y as u32, seed.wrapping_add(3041));

                let dr = (0.60 * g_l + 0.40 * g_r) * scale;
                let dg = (0.60 * g_l + 0.40 * g_g) * scale;
                let db = (0.60 * g_l + 0.40 * g_b) * scale;
                *px = [
                    (c[0] + dr).clamp(0.0, 1.0),
                    (c[1] + dg).clamp(0.0, 1.0),
                    (c[2] + db).clamp(0.0, 1.0),
                ];
            }
        }
    });

    write_rgb_f32(image, &rgb);
    Ok(())
}

// -----------------------------------------------------------------------------
// -halation: Linear-Light Highlight-Thresholded Film Halation & Bloom
// -----------------------------------------------------------------------------

/// Configuration for linear-light film halation and optical bloom (`-halation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HalationConfig {
    /// Halation scatter intensity in `[0.0, 100.0]` (`0` = no-op, default `45.0`).
    pub amount: f32,
    /// Outer optical scatter sigma in pixels in `[0.5, 200.0]` (default `12.0`).
    pub radius: f32,
    /// Highlight trigger threshold in sRGB-equivalent `[0.0, 1.0]` (default `0.75`).
    pub threshold: f32,
    /// Optional custom scatter tint (`None` = authentic two-tone cinema red/orange scatter;
    /// e.g. `Some(Color::WHITE)` for neutral lens bloom).
    pub color: Option<Color>,
}

impl Default for HalationConfig {
    fn default() -> Self {
        Self { amount: 45.0, radius: 12.0, threshold: 0.75, color: None }
    }
}

impl HalationConfig {
    /// Parses `'default'`, a positional amount (`50`), or comma-separated options:
    /// `[amount=0..100][,radius=0.5..200][,threshold=0..1|0..100%][,color=<color>]`.
    ///
    /// # Errors
    /// Returns [`ArgParseErr`] if any parameter is malformed or out of range.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "halation requires a value (e.g. `default`, `50`, or `amount=50,radius=14,threshold=75%`)",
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
                    "amount" | "strength" | "intensity" => {
                        cfg.amount = parse_range_f32(val, 0.0, 100.0, "halation amount")?;
                        amount_set = true;
                    }
                    "radius" | "sigma" | "spread" => {
                        cfg.radius = parse_range_f32(val, 0.5, 200.0, "halation radius")?;
                    }
                    "threshold" | "thresh" => {
                        cfg.threshold = parse_unit_or_pct_f32(val, 0.0, 1.0, "halation threshold")?;
                    }
                    "color" | "colour" | "tint" => {
                        if matches!(val.to_ascii_lowercase().as_str(), "film" | "default" | "none")
                        {
                            cfg.color = None;
                        } else {
                            let parsed = val.parse::<Color>().map_err(|_| {
                                ArgParseErr::with_msg(format!("invalid halation color `{val}`"))
                            })?;
                            cfg.color = Some(parsed);
                        }
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown halation option `{raw_key}` (expected amount, radius, threshold, color)"
                        )));
                    }
                }
            } else if !amount_set {
                cfg.amount = parse_range_f32(tok, 0.0, 100.0, "halation amount")?;
                amount_set = true;
            } else {
                return Err(ArgParseErr::with_msg(format!(
                    "unexpected halation token `{tok}` (use key=value such as radius=14,threshold=75%)"
                )));
            }
        }

        Ok(cfg)
    }
}

/// Applies linear-light highlight-thresholded red/orange film halation or custom-tinted optical
/// bloom (`-halation`), preserving native bit depth (8-bit, 16-bit, 32-bit float) and alpha.
pub fn apply_halation(image: &mut Image, config: &HalationConfig) -> Result<(), MagickError> {
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 || config.amount <= 1e-6 {
        return Ok(());
    }

    // Halation introduces warm red/orange scatter unless explicitly configured with a neutral tint.
    let is_neutral_tint = config.color.is_some_and(|c| c.r == c.g && c.g == c.b);
    if !is_neutral_tint {
        ensure_rgb_preserving_depth(image);
    }

    let rgb = extract_rgb_f32(&image.pixels);
    let lin_rgb: Vec<[f32; 3]> = rgb
        .par_iter()
        .map(|&c| [srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2])])
        .collect();

    let thresh_lin = srgb_to_linear(config.threshold);
    let t0 = (thresh_lin - 0.08).max(0.0);
    let t1 = (thresh_lin + 0.08).min(1.0);
    let inv_norm = 1.0 / (1.0 - t0).max(0.1);

    // Extract highlight excess in linear light.
    let excess: Vec<f32> = lin_rgb
        .par_iter()
        .map(|&c| {
            let luma = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            let peak = c[0].max(c[1]).max(c[2]);
            let hi = 0.4 * luma + 0.6 * peak;
            let gate = smoothstep(t0, t1, hi);
            gate * ((hi - t0).max(0.0) * inv_norm)
        })
        .collect();

    // Two-scale optical scatter: tight bright inner glow + broader outer film-base halo.
    let tight = gaussian_blur_plane_f32(&excess, width, height, (config.radius * 0.38).max(0.5));
    let wide = gaussian_blur_plane_f32(&excess, width, height, config.radius);

    let (tint_inner, tint_outer) = if let Some(col) = config.color {
        let lin = [
            srgb_to_linear(f32::from(col.r) / 255.0),
            srgb_to_linear(f32::from(col.g) / 255.0),
            srgb_to_linear(f32::from(col.b) / 255.0),
        ];
        (lin, lin)
    } else {
        // Authentic cinema halation: warm orange-red inner scatter, deeper crimson outer scatter.
        ([1.0f32, 0.30, 0.04], [1.0f32, 0.10, 0.01])
    };

    let strength = (config.amount / 100.0).clamp(0.0, 1.0) * 1.15;

    let out_rgb: Vec<[f32; 3]> = lin_rgb
        .par_iter()
        .enumerate()
        .map(|(i, &c)| {
            let s_in = tight[i];
            let s_out = wide[i];
            let mut res = [0.0f32; 3];
            for ch in 0..3 {
                let scatter =
                    strength * (0.45 * s_in * tint_inner[ch] + 0.55 * s_out * tint_outer[ch]);
                // Additive linear scatter with gentle highlight shoulder so pure white stays clean.
                let combined = c[ch] + scatter * (1.0 - 0.25 * c[ch]);
                res[ch] = linear_to_srgb(combined);
            }
            res
        })
        .collect();

    write_rgb_f32(image, &out_rgb);
    Ok(())
}

// -----------------------------------------------------------------------------
// -orton: Soft-Focus Dreamy Landscape Glow (Orton Effect)
// -----------------------------------------------------------------------------

/// Configuration for the soft-focus Orton Glow effect (`-orton`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrtonConfig {
    /// Blend intensity in `[0.0, 100.0]` (`0` = no-op, default `35.0`).
    pub amount: f32,
    /// Soft-focus Gaussian blur radius in pixels in `[0.5, 200.0]` (default `16.0`).
    pub radius: f32,
    /// Exposure lift of the blurred glow layer in `[-50.0, 50.0]` (default `10.0`).
    pub brightness: f32,
    /// Dreamy contrast richness in `[0.0, 100.0]` (default `40.0`).
    pub contrast: f32,
    /// Saturation shift of the blurred glow layer in `[-100.0, 100.0]` (default `15.0`).
    pub saturation: f32,
}

impl Default for OrtonConfig {
    fn default() -> Self {
        Self { amount: 35.0, radius: 16.0, brightness: 10.0, contrast: 40.0, saturation: 15.0 }
    }
}

impl OrtonConfig {
    /// Parses `'default'`, a positional amount (`40`), or comma-separated options:
    /// `[amount=0..100][,radius=0.5..200][,brightness=-50..50][,contrast=0..100][,saturation=-100..100]`.
    ///
    /// # Errors
    /// Returns [`ArgParseErr`] if any parameter is malformed or out of range.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "orton requires a value (e.g. `default`, `40`, or `amount=40,radius=18,contrast=45`)",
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
                    "amount" | "strength" | "intensity" => {
                        cfg.amount = parse_range_f32(val, 0.0, 100.0, "orton amount")?;
                        amount_set = true;
                    }
                    "radius" | "sigma" | "blur" => {
                        cfg.radius = parse_range_f32(val, 0.5, 200.0, "orton radius")?;
                    }
                    "brightness" | "lift" | "exposure" => {
                        cfg.brightness = parse_range_f32(val, -50.0, 50.0, "orton brightness")?;
                    }
                    "contrast" => {
                        cfg.contrast = parse_range_f32(val, 0.0, 100.0, "orton contrast")?;
                    }
                    "saturation" | "sat" => {
                        cfg.saturation = parse_range_f32(val, -100.0, 100.0, "orton saturation")?;
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown orton option `{raw_key}` (expected amount, radius, brightness, contrast, saturation)"
                        )));
                    }
                }
            } else if !amount_set {
                cfg.amount = parse_range_f32(tok, 0.0, 100.0, "orton amount")?;
                amount_set = true;
            } else {
                return Err(ArgParseErr::with_msg(format!(
                    "unexpected orton token `{tok}` (use key=value such as radius=18,contrast=45)"
                )));
            }
        }

        Ok(cfg)
    }
}

/// Applies the soft-focus Orton Glow effect (`-orton`) in linear light, preserving sharp fine
/// detail while blooming highlights into a dreamy glow across 8-bit, 16-bit, and 32-bit float
/// images.
pub fn apply_orton(image: &mut Image, config: &OrtonConfig) -> Result<(), MagickError> {
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 || config.amount <= 1e-6 {
        return Ok(());
    }

    let rgb = extract_rgb_f32(&image.pixels);
    let n = width * height;

    let amount = (config.amount / 100.0).clamp(0.0, 1.0);
    let bright_gain = (config.brightness / 50.0).exp2(); // ~0.5x..2.0x linear exposure on glow layer
    let contrast_w = (config.contrast / 100.0).clamp(0.0, 1.0);
    let sat_scale = (1.0 + config.saturation / 100.0).clamp(0.0, 2.0);

    // 1. Build brightened, optionally saturation-boosted linear-light glow source.
    let mut glow_planes = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
    let lin_orig: Vec<[f32; 3]> = rgb
        .par_iter()
        .map(|&c| [srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2])])
        .collect();

    for &c in &lin_orig {
        // Screen-like highlight lift in linear light (overexposed slide look) + exposure gain.
        let r = (1.0 - (1.0 - c[0]) * (1.0 - c[0])) * bright_gain;
        let g = (1.0 - (1.0 - c[1]) * (1.0 - c[1])) * bright_gain;
        let b = (1.0 - (1.0 - c[2]) * (1.0 - c[2])) * bright_gain;

        let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        glow_planes[0].push((luma + (r - luma) * sat_scale).clamp(0.0, 2.0));
        glow_planes[1].push((luma + (g - luma) * sat_scale).clamp(0.0, 2.0));
        glow_planes[2].push((luma + (b - luma) * sat_scale).clamp(0.0, 2.0));
    }

    // 2. Blur the 3 linear-light glow planes in parallel for authentic optical defocus scatter.
    let radius = config.radius;
    let blurred: Vec<Vec<f32>> = glow_planes
        .into_par_iter()
        .map(|plane| gaussian_blur_plane_f32(&plane, width, height, radius))
        .collect();

    // 3. Combine sharp detail with soft-focus glow: SoftLight/Multiply contrast depth + highlight bloom.
    let out_rgb: Vec<[f32; 3]> = rgb
        .par_iter()
        .enumerate()
        .map(|(i, &orig_srgb)| {
            let mut out = [0.0f32; 3];
            for ch in 0..3 {
                let d = orig_srgb[ch];
                let blur_lin = blurred[ch][i];
                let s = linear_to_srgb(blur_lin.min(1.0));

                // W3C SoftLight brings dreamy luminous depth without crushing shadows.
                let soft = if s <= 0.5 {
                    d - (1.0 - 2.0 * s) * d * (1.0 - d)
                } else {
                    let g = if d <= 0.25 { ((16.0 * d - 12.0) * d + 4.0) * d } else { d.sqrt() };
                    d + (2.0 * s - 1.0) * (g - d)
                };
                // Classic Orton screen-bloom component spreads soft highlights into adjacent darks.
                let screen = 1.0 - (1.0 - d) * (1.0 - s * 0.65);
                let orton_val = contrast_w * soft + (1.0 - contrast_w) * screen;

                out[ch] = (d * (1.0 - amount) + orton_val * amount).clamp(0.0, 1.0);
            }
            out
        })
        .collect();

    write_rgb_f32(image, &out_rgb);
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
                filename: "film.png".into(),
                color_type: ExtendedColorType::Rgb8,
            },
            animation: Default::default(),
        }
    }

    #[test]
    fn parse_grain_halation_and_orton_configs() {
        assert_eq!(GrainConfig::parse_arg("default").unwrap(), GrainConfig::default());
        let g = GrainConfig::parse_arg("40,size=60,roughness=75,color,seed=99").unwrap();
        assert!((g.amount - 40.0).abs() < 1e-6);
        assert!((g.size - 60.0).abs() < 1e-6);
        assert!((g.roughness - 75.0).abs() < 1e-6);
        assert!(!g.monochrome);
        assert_eq!(g.seed, 99);
        assert!(GrainConfig::parse_arg("").is_err());
        assert!(GrainConfig::parse_arg("amount=150").is_err());

        assert_eq!(HalationConfig::parse_arg("default").unwrap(), HalationConfig::default());
        let h = HalationConfig::parse_arg("65,radius=18,threshold=80%,color=#ffffff").unwrap();
        assert!((h.amount - 65.0).abs() < 1e-6);
        assert!((h.radius - 18.0).abs() < 1e-6);
        assert!((h.threshold - 0.80).abs() < 1e-6);
        assert_eq!(h.color, Some(Color::WHITE));
        assert!(HalationConfig::parse_arg("").is_err());
        assert!(HalationConfig::parse_arg("radius=0").is_err());

        assert_eq!(OrtonConfig::parse_arg("default").unwrap(), OrtonConfig::default());
        let o =
            OrtonConfig::parse_arg("50,radius=20,brightness=15,contrast=60,saturation=25").unwrap();
        assert!((o.amount - 50.0).abs() < 1e-6);
        assert!((o.radius - 20.0).abs() < 1e-6);
        assert!((o.brightness - 15.0).abs() < 1e-6);
        assert!((o.contrast - 60.0).abs() < 1e-6);
        assert!((o.saturation - 25.0).abs() < 1e-6);
        assert!(OrtonConfig::parse_arg("").is_err());
        assert!(OrtonConfig::parse_arg("brightness=90").is_err());
    }

    #[test]
    fn grain_peaks_in_midtones_keeps_blacks_clean_and_supports_mono_vs_color() {
        // Left third: pure black; middle third: 50% gray; right third: pure white.
        let mut buf = RgbImage::new(90, 30);
        for y in 0..30 {
            for x in 0..90 {
                let v = if x < 30 {
                    0
                } else if x < 60 {
                    128
                } else {
                    255
                };
                buf.put_pixel(x, y, Rgb([v, v, v]));
            }
        }

        // Monochrome grain on midtones keeps R == G == B and leaves pure black/white clean.
        let mut mono = make_rgb8(buf.clone());
        apply_grain(
            &mut mono,
            &GrainConfig { amount: 60.0, size: 25.0, roughness: 60.0, monochrome: true, seed: 7 },
        )
        .unwrap();
        let m_out = mono.pixels.as_rgb8().unwrap();
        assert_eq!(m_out.get_pixel(10, 15).0, [0, 0, 0], "pure black should stay clean");
        assert_eq!(m_out.get_pixel(80, 15).0, [255, 255, 255], "pure white should stay clean");

        let mut mid_var = 0u32;
        for y in 0..30 {
            for x in 30..60 {
                let p = m_out.get_pixel(x, y).0;
                assert_eq!(p[0], p[1], "monochrome grain must keep R == G");
                assert_eq!(p[1], p[2], "monochrome grain must keep G == B");
                mid_var += u32::from(p[0].abs_diff(128));
            }
        }
        assert!(mid_var > 2000, "midtone region should carry strong organic grain, got {mid_var}");

        // Color grain produces genuine chroma variation across R, G, B channels.
        let mut color = make_rgb8(buf);
        apply_grain(
            &mut color,
            &GrainConfig { amount: 60.0, size: 25.0, roughness: 60.0, monochrome: false, seed: 7 },
        )
        .unwrap();
        let c_out = color.pixels.as_rgb8().unwrap();
        let chroma_pixels = (30..60)
            .flat_map(|x| (0..30).map(move |y| c_out.get_pixel(x, y).0))
            .filter(|p| p[0] != p[1] || p[1] != p[2])
            .count();
        assert!(chroma_pixels > 400, "color grain should introduce RGB dye-cloud variation");
    }

    #[test]
    fn halation_scatters_red_orange_glow_only_from_bright_highlights() {
        // Dark background [10, 10, 10] with a bright white lamp on the left and a mid-gray square on the right.
        let mut buf = RgbImage::from_pixel(64, 32, Rgb([10, 10, 10]));
        for y in 12..20 {
            for x in 12..20 {
                buf.put_pixel(x, y, Rgb([255, 255, 255]));
            }
            for x in 44..52 {
                buf.put_pixel(x, y, Rgb([120, 120, 120]));
            }
        }

        let mut img = make_rgb8(buf);
        apply_halation(
            &mut img,
            &HalationConfig { amount: 80.0, radius: 6.0, threshold: 0.75, color: None },
        )
        .unwrap();
        let out = img.pixels.as_rgb8().unwrap();

        // Pixel adjacent to bright white lamp (x=22, y=16) gets a warm red/orange halation halo: R > G > B.
        let halo_px = out.get_pixel(22, 16).0;
        assert!(
            halo_px[0] > 40 && halo_px[0] > halo_px[1] && halo_px[1] > halo_px[2],
            "expected warm red/orange halation next to bright highlight, got {halo_px:?}"
        );

        // Pixel adjacent to mid-gray square (x=54, y=16) is below threshold -> no halation scatter.
        let mid_adj = out.get_pixel(54, 16).0;
        assert_eq!(mid_adj, [10, 10, 10], "sub-threshold midtones must not produce halation");
    }

    #[test]
    fn orton_blooms_highlights_and_preserves_16bit_alpha() {
        // 16-bit RGBA image: dark left half, bright sunlit right half.
        let buf = ImageBuffer::from_fn(48, 24, |x, _| {
            if x < 24 {
                Rgba([8000u16, 10000, 12000, 48000])
            } else {
                Rgba([60000u16, 58000, 50000, 48000])
            }
        });
        let mut img = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgba16(buf),
            properties: InputProperties {
                filename: "orton16.png".into(),
                color_type: ExtendedColorType::Rgba16,
            },
            animation: Default::default(),
        };

        apply_orton(
            &mut img,
            &OrtonConfig {
                amount: 60.0,
                radius: 6.0,
                brightness: 15.0,
                contrast: 30.0,
                saturation: 10.0,
            },
        )
        .unwrap();
        let out = img.pixels.as_rgba16().expect("16-bit RGBA preserved");
        assert_eq!(out.get_pixel(20, 12).0[3], 48000, "alpha must be preserved");
        // Dark region right beside the bright sunlit edge receives soft highlight bloom.
        assert!(
            out.get_pixel(21, 12).0[0] > 11000,
            "Orton glow should bloom bright edge into adjacent dark area, got {}",
            out.get_pixel(21, 12).0[0]
        );
        // Underlying sharp edge transition is still clearly preserved (x=24 brighter than x=23).
        assert!(out.get_pixel(24, 12).0[0] > out.get_pixel(23, 12).0[0] + 15000);
    }
}
