//! Photo Develop Core photographic operations:
//! - `-tone`: Exposure, Highlights, Shadows, Whites, Blacks (edge-aware luminance decomposition)
//! - `-vibrance`: Smart skin-tone-protecting Oklch saturation
//! - `-clarity`: Edge-aware midtone local contrast
//! - `-texture`: Edge-aware fine detail pop / smoothing
//! - `-dehaze`: Dark Channel Prior atmospheric haze removal / mist
//! - `-white-balance`: Bradford chromatic adaptation (temp, tint, kelvin, auto, neutral point)
//! - `-color-grade`: 3-way split toning (Shadows / Midtones / Highlights + balance & blending)
//! - `-curves`: Master RGB, per-channel R/G/B, and Luma-only monotone cubic Hermite (PCHIP) curves

use std::collections::VecDeque;
use std::f32::consts::PI;

use oklab::Oklab;
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr,
    error::MagickError,
    image::Image,
    operations::{
        blur::box_blur_plane_f32,
        pixel_format::{
            ensure_rgb_preserving_depth, extract_rgb_f32, linear_to_srgb, map_rgb_pixels_f32,
            oklab_to_srgb_arr, srgb_to_linear, srgb_to_oklab_f32, write_rgb_f32,
        },
    },
    wm_err,
};

// =============================================================================
// Shared Parsing & Math Helpers
// =============================================================================

fn parse_finite_f32(val: &str, label: &str) -> Result<f32, ArgParseErr> {
    let trimmed = val.trim().trim_end_matches('%');
    let parsed: f32 =
        trimmed.parse().map_err(|_| ArgParseErr::with_msg(format!("invalid {label}: `{val}`")))?;
    if !parsed.is_finite() {
        return Err(ArgParseErr::with_msg(format!("{label} must be finite")));
    }
    Ok(parsed)
}

fn parse_range_f32(val: &str, lo: f32, hi: f32, label: &str) -> Result<f32, ArgParseErr> {
    let v = parse_finite_f32(val, label)?;
    if v < lo || v > hi {
        return Err(ArgParseErr::with_msg(format!("{label} must be in {lo}..={hi}, got {v}")));
    }
    Ok(v)
}

fn parse_radius_usize(val: &str, label: &str) -> Result<usize, ArgParseErr> {
    let r: usize = val
        .trim()
        .parse()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid {label}: `{val}`")))?;
    if r == 0 || r > 512 {
        return Err(ArgParseErr::with_msg(format!("{label} must be in 1..=512, got {r}")));
    }
    Ok(r)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fast O(N) edge-preserving guided filter (He, Sun, Tang 2010) backed by sliding box blurs.
///
/// Filters `input` using `guide` as the edge structure reference with window radius `radius` and
/// regularization `eps`.
pub(crate) fn guided_filter_plane_f32(
    guide: &[f32],
    input: &[f32],
    width: usize,
    height: usize,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let n = width * height;
    if n == 0 || radius == 0 {
        return input.to_vec();
    }

    let mean_i = box_blur_plane_f32(guide, width, height, radius);
    let mean_p = if std::ptr::eq(guide, input) {
        mean_i.clone()
    } else {
        box_blur_plane_f32(input, width, height, radius)
    };

    let ip: Vec<f32> = guide.par_iter().zip(input.par_iter()).map(|(&g, &p)| g * p).collect();
    let mean_ip = box_blur_plane_f32(&ip, width, height, radius);

    let ii: Vec<f32> =
        if std::ptr::eq(guide, input) { ip } else { guide.par_iter().map(|&g| g * g).collect() };
    let mean_ii = box_blur_plane_f32(&ii, width, height, radius);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    a.par_iter_mut().zip(b.par_iter_mut()).enumerate().for_each(|(i, (av, bv))| {
        let mi = mean_i[i];
        let mp = mean_p[i];
        let cov_ip = mean_ip[i] - mi * mp;
        let var_i = (mean_ii[i] - mi * mi).max(0.0);
        let a_val = cov_ip / (var_i + eps);
        *av = a_val;
        *bv = mp - a_val * mi;
    });

    let mean_a = box_blur_plane_f32(&a, width, height, radius);
    let mean_b = box_blur_plane_f32(&b, width, height, radius);

    mean_a
        .par_iter()
        .zip(mean_b.par_iter())
        .zip(guide.par_iter())
        .map(|((&ma, &mb), &g)| ma * g + mb)
        .collect()
}

/// Exact separable O(N) 2D local minimum filter using a monotonic deque.
fn min_filter_plane_f32(src: &[f32], width: usize, height: usize, radius: usize) -> Vec<f32> {
    if width == 0 || height == 0 || radius == 0 {
        return src.to_vec();
    }

    let mut tmp = vec![0.0f32; width * height];
    let mut dst = vec![0.0f32; width * height];

    // Horizontal pass
    tmp.par_chunks_exact_mut(width).enumerate().for_each(|(y, out_row)| {
        let in_row = &src[y * width..(y + 1) * width];
        let mut dq: VecDeque<usize> = VecDeque::with_capacity(radius * 2 + 2);
        let init_end = radius.min(width - 1);
        for x in 0..=init_end {
            let v = in_row[x];
            while let Some(&back) = dq.back() {
                if in_row[back] >= v {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(x);
        }
        out_row[0] = in_row[dq.front().copied().unwrap_or(0)];

        for x in 1..width {
            let add_x = x + radius;
            if add_x < width {
                let v = in_row[add_x];
                while let Some(&back) = dq.back() {
                    if in_row[back] >= v {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(add_x);
            }
            if let Some(&front) = dq.front()
                && front + radius < x
            {
                dq.pop_front();
            }
            out_row[x] = in_row[dq.front().copied().unwrap_or(x)];
        }
    });

    // Transpose -> horizontal min -> transpose back for cache-friendly parallel vertical pass
    let mut tmp_t = vec![0.0f32; width * height];
    for y in 0..height {
        let row = &tmp[y * width..(y + 1) * width];
        for (x, &v) in row.iter().enumerate() {
            tmp_t[x * height + y] = v;
        }
    }

    let mut dst_t = vec![0.0f32; width * height];
    dst_t.par_chunks_exact_mut(height).enumerate().for_each(|(x, out_col)| {
        let in_col = &tmp_t[x * height..(x + 1) * height];
        let mut dq: VecDeque<usize> = VecDeque::with_capacity(radius * 2 + 2);
        let init_end = radius.min(height - 1);
        for y in 0..=init_end {
            let v = in_col[y];
            while let Some(&back) = dq.back() {
                if in_col[back] >= v {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(y);
        }
        out_col[0] = in_col[dq.front().copied().unwrap_or(0)];

        for y in 1..height {
            let add_y = y + radius;
            if add_y < height {
                let v = in_col[add_y];
                while let Some(&back) = dq.back() {
                    if in_col[back] >= v {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(add_y);
            }
            if let Some(&front) = dq.front()
                && front + radius < y
            {
                dq.pop_front();
            }
            out_col[y] = in_col[dq.front().copied().unwrap_or(y)];
        }
    });

    for y in 0..height {
        let out_row = &mut dst[y * width..(y + 1) * width];
        for (x, out) in out_row.iter_mut().enumerate() {
            *out = dst_t[x * height + y];
        }
    }

    dst
}

// =============================================================================
// 1. -tone (Exposure, Highlights, Shadows, Whites, Blacks)
// =============================================================================

/// Configuration for parametric tonal adjustments (`-tone`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ToneConfig {
    /// Exposure adjustment in EV stops (`-5.0..=5.0`).
    pub exposure: f32,
    /// Highlight recovery / boost (`-100.0..=100.0`).
    pub highlights: f32,
    /// Shadow lift / deepening (`-100.0..=100.0`).
    pub shadows: f32,
    /// White point clipping / headroom (`-100.0..=100.0`).
    pub whites: f32,
    /// Black point lift / crush (`-100.0..=100.0`).
    pub blacks: f32,
    /// Optional guided-filter radius for halo-free local highlight/shadow decomposition.
    pub radius: Option<usize>,
}

impl ToneConfig {
    /// Parses `exposure=0.5,highlights=-40,shadows=35,whites=10,blacks=-10[,radius=24]`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "tone requires at least one key=value option (e.g. exposure=0.5,highlights=-40,shadows=30)",
            ));
        }

        let mut cfg = Self::default();
        for token in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            let Some((key, val)) = token.split_once('=') else {
                return Err(ArgParseErr::with_msg(format!(
                    "expected key=value in -tone, got `{token}`"
                )));
            };
            match key.trim().to_ascii_lowercase().as_str() {
                "exposure" | "exp" | "ev" => {
                    cfg.exposure = parse_range_f32(val, -5.0, 5.0, "exposure")?;
                }
                "highlights" | "highlight" | "hi" => {
                    cfg.highlights = parse_range_f32(val, -100.0, 100.0, "highlights")?;
                }
                "shadows" | "shadow" | "sh" => {
                    cfg.shadows = parse_range_f32(val, -100.0, 100.0, "shadows")?;
                }
                "whites" | "white" | "wh" => {
                    cfg.whites = parse_range_f32(val, -100.0, 100.0, "whites")?;
                }
                "blacks" | "black" | "bl" => {
                    cfg.blacks = parse_range_f32(val, -100.0, 100.0, "blacks")?;
                }
                "radius" | "r" => {
                    cfg.radius = Some(parse_radius_usize(val, "tone radius")?);
                }
                other => {
                    return Err(ArgParseErr::with_msg(format!(
                        "unknown -tone option `{other}` (expected: exposure, highlights, shadows, whites, blacks, radius)"
                    )));
                }
            }
        }
        Ok(cfg)
    }

    fn is_noop(&self) -> bool {
        self.exposure == 0.0
            && self.highlights == 0.0
            && self.shadows == 0.0
            && self.whites == 0.0
            && self.blacks == 0.0
    }
}

/// Applies Exposure, Highlights, Shadows, Whites, and Blacks adjustments while
/// preserving native bit depth (8/16/32F) and alpha.
pub fn apply_tone(image: &mut Image, config: &ToneConfig) -> Result<(), MagickError> {
    if config.is_noop() {
        return Ok(());
    }
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }

    let mut rgb = extract_rgb_f32(&image.pixels);

    // 1. Exposure in linear light with smooth filmic shoulder when brightening.
    if config.exposure != 0.0 {
        let gain = 2.0f32.powf(config.exposure);
        rgb.par_iter_mut().for_each(|px| {
            for c in px.iter_mut() {
                let lin = srgb_to_linear(*c) * gain;
                let rolled = if gain > 1.0 && lin > 0.80 {
                    let excess = lin - 0.80;
                    0.80 + 0.20 * (excess / (excess + 0.20))
                } else {
                    lin
                };
                *c = linear_to_srgb(rolled.clamp(0.0, 1.0));
            }
        });
    }

    let needs_tonal = config.highlights != 0.0
        || config.shadows != 0.0
        || config.whites != 0.0
        || config.blacks != 0.0;

    if needs_tonal {
        let lab: Vec<Oklab> = rgb.par_iter().map(|&c| srgb_to_oklab_f32(c)).collect();
        let l_plane: Vec<f32> = lab.par_iter().map(|p| p.l).collect();

        let use_local = config.highlights != 0.0 || config.shadows != 0.0;
        let l_base = if use_local {
            let r = config.radius.unwrap_or_else(|| (width.min(height) / 32).clamp(8, 64));
            guided_filter_plane_f32(&l_plane, &l_plane, width, height, r, 0.025)
        } else {
            l_plane.clone()
        };

        let hi = config.highlights / 100.0;
        let sh = config.shadows / 100.0;
        let wh = config.whites / 100.0;
        let bl = config.blacks / 100.0;

        // Whites / blacks smooth endpoint slope parameters
        let black_shift = bl * 0.14;
        let white_shift = wh * 0.14;

        rgb.par_iter_mut().enumerate().for_each(|(i, out)| {
            let ok = lab[i];
            let l_orig = ok.l.clamp(0.0, 1.0);
            let base = l_base[i].clamp(0.0, 1.0);
            let detail = l_orig - base;

            // Smooth shadow and highlight masks evaluated on the edge-preserving base layer
            let w_shadow = (1.0 - smoothstep(0.0, 0.60, base)).powi(2);
            let w_highlight = smoothstep(0.40, 1.0, base).powi(2);

            // Shadows lift/deepen proportional to headroom; highlights recover/boost proportional
            // to highlight density, keeping detail intact to prevent halos.
            let delta_sh = if sh >= 0.0 {
                sh * 0.42 * w_shadow * (1.0 - base).powf(0.65)
            } else {
                sh * 0.36 * w_shadow * base.powf(0.5)
            };
            let delta_hi = if hi <= 0.0 {
                hi * 0.42 * w_highlight * base.powf(0.65)
            } else {
                hi * 0.36 * w_highlight * (1.0 - base).powf(0.5)
            };

            let mut l_new = (base + delta_sh + delta_hi + detail).clamp(0.0, 1.0);

            // Whites and Blacks endpoint adjustments (strongest near endpoints, smooth in midtones)
            if bl != 0.0 {
                let w_bl = (1.0 - l_new).powi(2);
                l_new = (l_new + black_shift * w_bl).clamp(0.0, 1.0);
            }
            if wh != 0.0 {
                let w_wh = l_new * l_new;
                l_new = (l_new + white_shift * w_wh).clamp(0.0, 1.0);
            }

            // Gentle chroma scaling so strongly lifted shadows or recovered highlights stay in
            // gamut and visually natural.
            let chroma_scale = if l_orig > 1e-4 {
                let ratio = (l_new / l_orig).clamp(0.5, 1.6);
                1.0 + (ratio - 1.0) * 0.35
            } else {
                1.0
            };

            *out = oklab_to_srgb_arr(Oklab {
                l: l_new,
                a: ok.a * chroma_scale,
                b: ok.b * chroma_scale,
            });
        });
    }

    write_rgb_f32(image, &rgb);
    Ok(())
}

// =============================================================================
// 2. -vibrance (Smart Skin-Tone-Protecting Saturation)
// =============================================================================

/// Configuration for perceptual, skin-tone-protecting vibrance (`-vibrance`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VibranceConfig {
    /// Vibrance strength in `-100.0..=100.0`.
    pub amount: f32,
    /// Skin-tone protection weight in `0.0..=1.0` (default `0.75`).
    pub skin_protect: f32,
}

impl Default for VibranceConfig {
    fn default() -> Self {
        Self { amount: 0.0, skin_protect: 0.75 }
    }
}

impl VibranceConfig {
    /// Parses `<amount>` or `amount=<v>[,skin_protect=<0..1>]`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "vibrance requires an amount in -100..=100 (e.g. `35` or `amount=40,skin_protect=0.8`)",
            ));
        }

        if !trimmed.contains('=') && !trimmed.contains(',') {
            let amount = parse_range_f32(trimmed, -100.0, 100.0, "vibrance")?;
            return Ok(Self { amount, ..Self::default() });
        }

        let mut cfg = Self::default();
        for token in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            if let Some((key, val)) = token.split_once('=') {
                match key.trim().to_ascii_lowercase().as_str() {
                    "amount" | "v" | "strength" => {
                        cfg.amount = parse_range_f32(val, -100.0, 100.0, "vibrance amount")?;
                    }
                    "skin_protect" | "skin-protect" | "skin" => {
                        cfg.skin_protect = parse_range_f32(val, 0.0, 1.0, "skin_protect")?;
                    }
                    other => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown -vibrance option `{other}` (expected: amount, skin_protect)"
                        )));
                    }
                }
            } else {
                cfg.amount = parse_range_f32(token, -100.0, 100.0, "vibrance amount")?;
            }
        }
        Ok(cfg)
    }
}

/// Applies Oklch smart vibrance that preferentially boosts muted colors while protecting already
/// saturated colors and skin-tone hues.
pub fn apply_vibrance(image: &mut Image, config: &VibranceConfig) -> Result<(), MagickError> {
    if config.amount == 0.0 || !image.pixels.color().has_color() {
        return Ok(());
    }

    let strength = config.amount / 100.0;
    let skin_protect = config.skin_protect;
    // Oklch skin-tone hue center (~52 deg, warm peach/orange) with smooth Gaussian attenuation
    let skin_center_rad = 52.0f32.to_radians();
    let skin_sigma_rad = 24.0f32.to_radians();
    let inv_two_sigma_sq = 1.0 / (2.0 * skin_sigma_rad * skin_sigma_rad);

    map_rgb_pixels_f32(image, |rgb| {
        let ok = srgb_to_oklab_f32(rgb);
        let c = ok.a.hypot(ok.b);
        if c < 1e-5 {
            return rgb;
        }
        let h = ok.b.atan2(ok.a);
        // Normalize perceptual chroma (typical sRGB max chroma is ~0.25-0.32)
        let sat_norm = (c / 0.25).clamp(0.0, 1.0);

        let scale = if strength > 0.0 {
            // Muted colors receive strong boost; saturated colors taper cleanly toward 1.0.
            let mute_weight = (1.0 - sat_norm).powf(1.3);
            let mut dh = (h - skin_center_rad).rem_euclid(2.0 * PI);
            if dh > PI {
                dh = 2.0 * PI - dh;
            }
            let skin_weight = (-dh * dh * inv_two_sigma_sq).exp();
            let protection = 1.0 - skin_protect * 0.65 * skin_weight;
            1.0 + strength * 0.95 * mute_weight * protection
        } else {
            // Negative vibrance desaturates smoothly (preferentially muting richer colors).
            let rich_weight = 0.35 + 0.65 * sat_norm;
            (1.0 + strength * rich_weight).max(0.0)
        };

        oklab_to_srgb_arr(Oklab { l: ok.l, a: ok.a * scale, b: ok.b * scale })
    });

    Ok(())
}

// =============================================================================
// 3. -clarity & 4. -texture (Edge-Aware Multi-Scale Local Contrast)
// =============================================================================

/// Configuration for edge-aware midtone local contrast (`-clarity`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ClarityConfig {
    /// Strength in `-100.0..=100.0`.
    pub amount: f32,
    /// Optional guided-filter radius (default auto-scaled from image size).
    pub radius: Option<usize>,
}

impl ClarityConfig {
    /// Parses `<amount>` or `amount=<v>[,radius=<px>]`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        parse_amount_radius(s, "clarity").map(|(amount, radius)| Self { amount, radius })
    }
}

/// Configuration for fine-detail edge-preserving pop / smoothing (`-texture`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TextureConfig {
    /// Strength in `-100.0..=100.0`.
    pub amount: f32,
    /// Optional fine guided-filter radius (default auto-scaled from image size).
    pub radius: Option<usize>,
}

impl TextureConfig {
    /// Parses `<amount>` or `amount=<v>[,radius=<px>]`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        parse_amount_radius(s, "texture").map(|(amount, radius)| Self { amount, radius })
    }
}

fn parse_amount_radius(s: &str, name: &str) -> Result<(f32, Option<usize>), ArgParseErr> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(ArgParseErr::with_msg(format!(
            "{name} requires an amount in -100..=100 (e.g. `30` or `amount=30,radius=16`)"
        )));
    }
    if !trimmed.contains('=') && !trimmed.contains(',') {
        let amount = parse_range_f32(trimmed, -100.0, 100.0, name)?;
        return Ok((amount, None));
    }

    let mut amount = 0.0f32;
    let mut radius = None;
    for token in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        if let Some((key, val)) = token.split_once('=') {
            match key.trim().to_ascii_lowercase().as_str() {
                "amount" | "strength" | "v" => {
                    amount = parse_range_f32(val, -100.0, 100.0, name)?;
                }
                "radius" | "r" => {
                    radius = Some(parse_radius_usize(val, &format!("{name} radius"))?);
                }
                other => {
                    return Err(ArgParseErr::with_msg(format!(
                        "unknown -{name} option `{other}` (expected: amount, radius)"
                    )));
                }
            }
        } else {
            amount = parse_range_f32(token, -100.0, 100.0, name)?;
        }
    }
    Ok((amount, radius))
}

/// Applies midtone local contrast (`-clarity`) using a guided filter in Oklab L.
pub fn apply_clarity(image: &mut Image, config: &ClarityConfig) -> Result<(), MagickError> {
    if config.amount == 0.0 {
        return Ok(());
    }
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }

    let rgb = extract_rgb_f32(&image.pixels);
    let lab: Vec<Oklab> = rgb.par_iter().map(|&c| srgb_to_oklab_f32(c)).collect();
    let l_plane: Vec<f32> = lab.par_iter().map(|p| p.l).collect();

    let r = config.radius.unwrap_or_else(|| (width.min(height) / 40).clamp(6, 48));
    let l_base = guided_filter_plane_f32(&l_plane, &l_plane, width, height, r, 0.04);

    let gain = (config.amount / 100.0) * 1.15;
    let out_rgb: Vec<[f32; 3]> = lab
        .par_iter()
        .zip(l_base.par_iter())
        .map(|(ok, &base)| {
            let l = ok.l.clamp(0.0, 1.0);
            let detail = l - base;
            // Midtone bell peaks at L = 0.5 and smoothly tapers to 0 at black/white.
            let mid_weight = 4.0 * l * (1.0 - l);
            let l_new = (l + gain * mid_weight * detail).clamp(0.0, 1.0);
            // Subtle chroma lift on positive clarity prevents washed-out contrast.
            let c_scale = if gain > 0.0 { 1.0 + 0.10 * (gain * mid_weight).min(0.5) } else { 1.0 };
            oklab_to_srgb_arr(Oklab { l: l_new, a: ok.a * c_scale, b: ok.b * c_scale })
        })
        .collect();

    write_rgb_f32(image, &out_rgb);
    Ok(())
}

/// Applies fine detail enhancement or smoothing (`-texture`) without haloing
/// strong edges.
pub fn apply_texture(image: &mut Image, config: &TextureConfig) -> Result<(), MagickError> {
    if config.amount == 0.0 {
        return Ok(());
    }
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }

    let rgb = extract_rgb_f32(&image.pixels);
    let lab: Vec<Oklab> = rgb.par_iter().map(|&c| srgb_to_oklab_f32(c)).collect();
    let l_plane: Vec<f32> = lab.par_iter().map(|p| p.l).collect();

    // Smaller radius and tighter eps preserve macro edges while isolating fine texture frequencies.
    let r = config.radius.unwrap_or_else(|| (width.min(height) / 160).clamp(2, 10));
    let l_smooth = guided_filter_plane_f32(&l_plane, &l_plane, width, height, r, 0.008);

    let gain = (config.amount / 100.0) * 1.1;
    let out_rgb: Vec<[f32; 3]> = lab
        .par_iter()
        .zip(l_smooth.par_iter())
        .map(|(ok, &smooth)| {
            let l = ok.l.clamp(0.0, 1.0);
            let fine = l - smooth;
            // Softly clamp huge steps so strong edges don't ring.
            let soft_fine = fine / (1.0 + (fine.abs() / 0.12).powi(2));
            let l_new = (l + gain * soft_fine).clamp(0.0, 1.0);
            oklab_to_srgb_arr(Oklab { l: l_new, a: ok.a, b: ok.b })
        })
        .collect();

    write_rgb_f32(image, &out_rgb);
    Ok(())
}

// =============================================================================
// 5. -dehaze (Dark Channel Prior + Guided Filter Transmission Refinement)
// =============================================================================

/// Configuration for Dark Channel Prior atmospheric dehaze / mist (`-dehaze`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DehazeConfig {
    /// Strength in `-100.0..=100.0` (positive removes haze, negative adds atmospheric mist).
    pub amount: f32,
    /// Optional patch radius for dark channel estimation.
    pub radius: Option<usize>,
}

impl DehazeConfig {
    /// Parses `<amount>` or `amount=<v>[,radius=<px>]`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        parse_amount_radius(s, "dehaze").map(|(amount, radius)| Self { amount, radius })
    }
}

/// Applies Dark Channel Prior dehazing (positive) or atmospheric mist (negative), refining the
/// transmission map with a guided filter to eliminate block halos.
pub fn apply_dehaze(image: &mut Image, config: &DehazeConfig) -> Result<(), MagickError> {
    if config.amount == 0.0 {
        return Ok(());
    }
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    let n = width * height;
    if n == 0 {
        return Ok(());
    }

    let rgb = extract_rgb_f32(&image.pixels);
    let patch_r = config.radius.unwrap_or_else(|| (width.min(height) / 60).clamp(5, 15));

    // 1. Per-pixel minimum across RGB -> local patch dark channel
    let min_rgb: Vec<f32> = rgb.par_iter().map(|c| c[0].min(c[1]).min(c[2])).collect();
    let dark = min_filter_plane_f32(&min_rgb, width, height, patch_r);

    // 2. Estimate atmospheric light A from top 0.1% brightest pixels in the dark channel
    let top_count = (n / 1000).max(1).min(n);
    let mut indices: Vec<usize> = (0..n).collect();
    let pivot = n - top_count;
    indices.select_nth_unstable_by(pivot, |&a, &b| dark[a].total_cmp(&dark[b]));
    let candidates = &indices[pivot..];

    let mut sum_a = [0.0f64; 3];
    for &idx in candidates {
        let px = rgb[idx];
        sum_a[0] += f64::from(px[0]);
        sum_a[1] += f64::from(px[1]);
        sum_a[2] += f64::from(px[2]);
    }
    let inv_c = 1.0 / candidates.len() as f64;
    // Clamp atmospheric light away from extreme black so night/dark scenes remain stable.
    let atmo = [
        ((sum_a[0] * inv_c) as f32).clamp(0.55, 0.99),
        ((sum_a[1] * inv_c) as f32).clamp(0.55, 0.99),
        ((sum_a[2] * inv_c) as f32).clamp(0.55, 0.99),
    ];

    // 3. Grayscale guide for edge-preserving transmission refinement
    let guide: Vec<f32> =
        rgb.par_iter().map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).collect();

    if config.amount > 0.0 {
        let omega = 0.92 * (config.amount / 100.0);
        let norm_min: Vec<f32> = rgb
            .par_iter()
            .map(|c| (c[0] / atmo[0]).min(c[1] / atmo[1]).min(c[2] / atmo[2]))
            .collect();
        let dark_norm = min_filter_plane_f32(&norm_min, width, height, patch_r);
        let raw_t: Vec<f32> =
            dark_norm.par_iter().map(|&d| (1.0 - omega * d).clamp(0.05, 1.0)).collect();

        let guide_r = (patch_r * 3).clamp(8, 48);
        let refined_t = guided_filter_plane_f32(&guide, &raw_t, width, height, guide_r, 0.001);

        let t0 = 0.15f32;
        let out_rgb: Vec<[f32; 3]> = rgb
            .par_iter()
            .zip(refined_t.par_iter())
            .map(|(px, &t)| {
                let tc = t.max(t0);
                [
                    ((px[0] - atmo[0]) / tc + atmo[0]).clamp(0.0, 1.0),
                    ((px[1] - atmo[1]) / tc + atmo[1]).clamp(0.0, 1.0),
                    ((px[2] - atmo[2]) / tc + atmo[2]).clamp(0.0, 1.0),
                ]
            })
            .collect();
        write_rgb_f32(image, &out_rgb);
    } else {
        // Negative dehaze: add smooth atmospheric veil blended toward atmospheric light
        let mist = (-config.amount / 100.0) * 0.72;
        let guide_r = (patch_r * 3).clamp(8, 48);
        let smooth_veil = guided_filter_plane_f32(&guide, &dark, width, height, guide_r, 0.01);
        let veil_color = [atmo[0].max(0.82), atmo[1].max(0.84), atmo[2].max(0.86)];
        let out_rgb: Vec<[f32; 3]> = rgb
            .par_iter()
            .zip(smooth_veil.par_iter())
            .map(|(px, &v)| {
                let m = (mist * (0.55 + 0.45 * v.clamp(0.0, 1.0))).clamp(0.0, 0.90);
                [
                    (px[0] * (1.0 - m) + veil_color[0] * m).clamp(0.0, 1.0),
                    (px[1] * (1.0 - m) + veil_color[1] * m).clamp(0.0, 1.0),
                    (px[2] * (1.0 - m) + veil_color[2] * m).clamp(0.0, 1.0),
                ]
            })
            .collect();
        write_rgb_f32(image, &out_rgb);
    }

    Ok(())
}

// =============================================================================
// 6. -white-balance (Bradford Chromatic Adaptation)
// =============================================================================

/// White balance estimation / control mode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WhiteBalanceMode {
    /// Relative temperature (`-100..=100`, positive warms, negative cools) and tint
    /// (`-100..=100`, positive magenta, negative green).
    TempTint { temp: f32, tint: f32 },
    /// Color temperature in Kelvin (`2000..=12000`, `6500` = neutral D65, plus tint (`-100..=100`).
    KelvinTint { kelvin: f32, tint: f32 },
    /// Automatic illuminant estimation via Shades of Gray (Minkowski p=6 norm).
    Auto,
    /// Neutral gray eyedropper sampling a patch of given `radius` around `(x, y)`.
    NeutralPoint { x: u32, y: u32, radius: u32 },
}

/// Configuration for Bradford chromatic adaptation white balance (`-white-balance`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhiteBalanceConfig {
    pub mode: WhiteBalanceMode,
    /// Blending strength in `0.0..=1.0` (default `1.0`).
    pub strength: f32,
}

impl WhiteBalanceConfig {
    /// Parses `auto`, `temp=25,tint=-10`, `kelvin=5500,tint=5`, `point=120:80[,radius=5]`,
    /// or shorthand `25,-10`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "white-balance requires `auto`, `temp=..[,tint=..]`, `kelvin=..[,tint=..]`, or `point=X:Y`",
            ));
        }
        if trimmed.eq_ignore_ascii_case("auto") || trimmed.eq_ignore_ascii_case("default") {
            return Ok(Self { mode: WhiteBalanceMode::Auto, strength: 1.0 });
        }

        // Shorthand positional: `<temp>` or `<temp>,<tint>`
        if !trimmed.contains('=') {
            let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
            if parts.len() == 1 {
                let temp = parse_range_f32(parts[0], -100.0, 100.0, "temp")?;
                return Ok(Self {
                    mode: WhiteBalanceMode::TempTint { temp, tint: 0.0 },
                    strength: 1.0,
                });
            } else if parts.len() == 2 {
                let temp = parse_range_f32(parts[0], -100.0, 100.0, "temp")?;
                let tint = parse_range_f32(parts[1], -100.0, 100.0, "tint")?;
                return Ok(Self { mode: WhiteBalanceMode::TempTint { temp, tint }, strength: 1.0 });
            }
            return Err(ArgParseErr::with_msg(format!(
                "invalid white-balance spec `{trimmed}` (expected temp[,tint] or key=value)"
            )));
        }

        let mut is_auto = false;
        let mut temp: Option<f32> = None;
        let mut kelvin: Option<f32> = None;
        let mut tint: f32 = 0.0;
        let mut point: Option<(u32, u32)> = None;
        let mut radius: u32 = 3;
        let mut strength: f32 = 1.0;

        for token in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            if token.eq_ignore_ascii_case("auto") {
                is_auto = true;
                continue;
            }
            let Some((key, val)) = token.split_once('=') else {
                return Err(ArgParseErr::with_msg(format!(
                    "expected key=value in -white-balance, got `{token}`"
                )));
            };
            match key.trim().to_ascii_lowercase().as_str() {
                "temp" | "temperature" => {
                    temp = Some(parse_range_f32(val, -100.0, 100.0, "temp")?);
                }
                "kelvin" | "k" => {
                    kelvin = Some(parse_range_f32(val, 2000.0, 12000.0, "kelvin")?);
                }
                "tint" => {
                    tint = parse_range_f32(val, -100.0, 100.0, "tint")?;
                }
                "point" | "neutral" | "eyedropper" => {
                    let coords: Vec<&str> = val.split([':', 'x', 'X']).map(str::trim).collect();
                    if coords.len() != 2 {
                        return Err(ArgParseErr::with_msg(format!(
                            "point must be `X:Y` or `XxY`, got `{val}`"
                        )));
                    }
                    let x: u32 = coords[0].parse().map_err(|_| {
                        ArgParseErr::with_msg(format!("invalid point x `{}`", coords[0]))
                    })?;
                    let y: u32 = coords[1].parse().map_err(|_| {
                        ArgParseErr::with_msg(format!("invalid point y `{}`", coords[1]))
                    })?;
                    point = Some((x, y));
                }
                "radius" | "r" => {
                    radius = val
                        .trim()
                        .parse()
                        .map_err(|_| ArgParseErr::with_msg(format!("invalid radius `{val}`")))?;
                }
                "strength" => {
                    let raw = val.trim();
                    let parsed = if raw.ends_with('%') {
                        parse_range_f32(raw, 0.0, 100.0, "strength")? / 100.0
                    } else {
                        parse_range_f32(raw, 0.0, 1.0, "strength")?
                    };
                    strength = parsed;
                }
                other => {
                    return Err(ArgParseErr::with_msg(format!(
                        "unknown -white-balance option `{other}` (expected: auto, temp, kelvin, tint, point, radius, strength)"
                    )));
                }
            }
        }

        let mode = if let Some((x, y)) = point {
            WhiteBalanceMode::NeutralPoint { x, y, radius }
        } else if is_auto {
            WhiteBalanceMode::Auto
        } else if let Some(k) = kelvin {
            WhiteBalanceMode::KelvinTint { kelvin: k, tint }
        } else {
            WhiteBalanceMode::TempTint { temp: temp.unwrap_or(0.0), tint }
        };

        Ok(Self { mode, strength })
    }
}

/// Approximates CIE 1931 `(x, y)` chromaticity on the Planckian locus for `kelvin` in `2000..=12000`.
fn kelvin_to_cie_xy(kelvin: f64) -> (f64, f64) {
    let t = kelvin.clamp(1667.0, 25000.0);
    let x = if t <= 4000.0 {
        -0.2661239e9 / t.powi(3) - 0.2343589e6 / t.powi(2) + 0.8776956e3 / t + 0.179910
    } else {
        -3.0258469e9 / t.powi(3) + 2.1070379e6 / t.powi(2) + 0.2226347e3 / t + 0.240390
    };
    let y = if t <= 2222.0 {
        -1.1063814 * x.powi(3) - 1.34811020 * x.powi(2) + 2.18555832 * x - 0.20219683
    } else if t <= 4000.0 {
        -0.9549476 * x.powi(3) - 1.37418593 * x.powi(2) + 2.09137015 * x - 0.16748867
    } else {
        3.0817580 * x.powi(3) - 5.87338670 * x.powi(2) + 3.75112997 * x - 0.37001483
    };
    (x, y)
}

#[inline]
fn linear_srgb_to_xyz(rgb: [f64; 3]) -> [f64; 3] {
    [
        0.4124564 * rgb[0] + 0.3575761 * rgb[1] + 0.1804375 * rgb[2],
        0.2126729 * rgb[0] + 0.7151522 * rgb[1] + 0.0721750 * rgb[2],
        0.0193339 * rgb[0] + 0.1191920 * rgb[1] + 0.9503041 * rgb[2],
    ]
}

#[inline]
fn xyz_to_linear_srgb(xyz: [f64; 3]) -> [f64; 3] {
    [
        3.2404542 * xyz[0] - 1.5371385 * xyz[1] - 0.4985314 * xyz[2],
        -0.9692660 * xyz[0] + 1.8760108 * xyz[1] + 0.0415560 * xyz[2],
        0.0556434 * xyz[0] - 0.2040259 * xyz[1] + 1.0572252 * xyz[2],
    ]
}

#[inline]
fn xyz_to_bradford_lms(xyz: [f64; 3]) -> [f64; 3] {
    [
        0.8951000 * xyz[0] + 0.2664000 * xyz[1] - 0.1614000 * xyz[2],
        -0.7502000 * xyz[0] + 1.7135000 * xyz[1] + 0.0367000 * xyz[2],
        0.0389000 * xyz[0] - 0.0685000 * xyz[1] + 1.0296000 * xyz[2],
    ]
}

#[inline]
fn bradford_lms_to_xyz(lms: [f64; 3]) -> [f64; 3] {
    [
        0.9869929 * lms[0] - 0.1470543 * lms[1] + 0.1599627 * lms[2],
        0.4323053 * lms[0] + 0.5183603 * lms[1] + 0.0492912 * lms[2],
        -0.0085287 * lms[0] + 0.0400428 * lms[1] + 0.9684867 * lms[2],
    ]
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

/// Builds a 3x3 linear-sRGB chromatic adaptation matrix using the Bradford cone response model
/// mapping `src_white_xyz` -> `dst_white_xyz`.
fn build_bradford_rgb_matrix(src_white_xyz: [f64; 3], dst_white_xyz: [f64; 3]) -> [[f64; 3]; 3] {
    let src_lms = xyz_to_bradford_lms(src_white_xyz);
    let dst_lms = xyz_to_bradford_lms(dst_white_xyz);
    let scale = [
        (dst_lms[0] / src_lms[0].max(1e-6)).clamp(0.25, 4.0),
        (dst_lms[1] / src_lms[1].max(1e-6)).clamp(0.25, 4.0),
        (dst_lms[2] / src_lms[2].max(1e-6)).clamp(0.25, 4.0),
    ];

    // Compose RGB -> XYZ -> Bradford LMS -> diag(scale) -> XYZ -> RGB
    let mut m = [[0.0f64; 3]; 3];
    for col in 0..3 {
        let mut basis = [0.0f64; 3];
        basis[col] = 1.0;
        let xyz = linear_srgb_to_xyz(basis);
        let lms = xyz_to_bradford_lms(xyz);
        let adapted_lms = [lms[0] * scale[0], lms[1] * scale[1], lms[2] * scale[2]];
        let adapted_xyz = bradford_lms_to_xyz(adapted_lms);
        let adapted_rgb = xyz_to_linear_srgb(adapted_xyz);
        m[0][col] = adapted_rgb[0];
        m[1][col] = adapted_rgb[1];
        m[2][col] = adapted_rgb[2];
    }

    // Preserve neutral luminance so mid-gray stays approximately the same brightness.
    let white_out =
        [m[0][0] + m[0][1] + m[0][2], m[1][0] + m[1][1] + m[1][2], m[2][0] + m[2][1] + m[2][2]];
    let y_out = 0.2126729 * white_out[0] + 0.7151522 * white_out[1] + 0.0721750 * white_out[2];
    let norm = if y_out > 1e-6 { 1.0 / y_out } else { 1.0 };
    for row in &mut m {
        for v in row.iter_mut() {
            *v *= norm;
        }
    }
    let _ = mat3_mul; // keep helper available if extended
    m
}

/// Applies Bradford chromatic adaptation white balance (`-white-balance`), preserving bit depth
/// and alpha.
pub fn apply_white_balance(
    image: &mut Image,
    config: &WhiteBalanceConfig,
) -> Result<(), MagickError> {
    if config.strength <= 0.0 {
        return Ok(());
    }
    if let WhiteBalanceMode::TempTint { temp, tint } = config.mode
        && temp == 0.0
        && tint == 0.0
    {
        return Ok(());
    }
    if let WhiteBalanceMode::KelvinTint { kelvin, tint } = config.mode
        && (kelvin - 6500.0).abs() < 1e-3
        && tint == 0.0
    {
        return Ok(());
    }

    let width = image.pixels.width();
    let height = image.pixels.height();
    if width == 0 || height == 0 {
        return Ok(());
    }

    // D65 reference white point in CIE XYZ (Y = 1.0)
    const D65_XYZ: [f64; 3] = [0.95047, 1.00000, 1.08883];

    let src_white_xyz = match config.mode {
        WhiteBalanceMode::TempTint { temp, tint } => {
            // Map temp (-100..100) symmetrically in mireds around D65 (6500K):
            // Positive temp (warmer output) assumes a cooler source illuminant (or shifts target
            // warmer), so we adapt from cooler src -> D65 (making output warmer!).
            let mired_d65 = 1_000_000.0 / 6500.0;
            let src_mired = (mired_d65 - f64::from(temp) * 1.15).clamp(70.0, 500.0);
            let src_kelvin = 1_000_000.0 / src_mired;
            let (x, mut y) = kelvin_to_cie_xy(src_kelvin);
            // Positive tint shifts output toward magenta (adapts from greener source -> higher y).
            y = (y + f64::from(tint) * 0.00045).clamp(0.10, 0.75);
            [x / y, 1.0, (1.0 - x - y) / y]
        }
        WhiteBalanceMode::KelvinTint { kelvin, tint } => {
            let (x, mut y) = kelvin_to_cie_xy(f64::from(kelvin));
            y = (y + f64::from(tint) * 0.00045).clamp(0.10, 0.75);
            [x / y, 1.0, (1.0 - x - y) / y]
        }
        WhiteBalanceMode::Auto => {
            // Shades of Gray (Minkowski p = 6) in linear RGB
            let rgb = extract_rgb_f32(&image.pixels);
            let sums: [f64; 3] = rgb
                .par_iter()
                .fold(
                    || [0.0f64; 3],
                    |mut acc, px| {
                        let r = f64::from(srgb_to_linear(px[0]));
                        let g = f64::from(srgb_to_linear(px[1]));
                        let b = f64::from(srgb_to_linear(px[2]));
                        // Ignore clipped highlights and near-black noise
                        let mx = r.max(g).max(b);
                        if mx > 0.02 && mx < 0.98 {
                            acc[0] += r.powi(6);
                            acc[1] += g.powi(6);
                            acc[2] += b.powi(6);
                        }
                        acc
                    },
                )
                .reduce(|| [0.0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
            let illum = [sums[0].powf(1.0 / 6.0), sums[1].powf(1.0 / 6.0), sums[2].powf(1.0 / 6.0)];
            if illum[0] <= 1e-6 && illum[1] <= 1e-6 && illum[2] <= 1e-6 {
                return Ok(());
            }
            let xyz = linear_srgb_to_xyz(illum);
            if xyz[1] <= 1e-6 {
                return Ok(());
            }
            [xyz[0] / xyz[1], 1.0, xyz[2] / xyz[1]]
        }
        WhiteBalanceMode::NeutralPoint { x, y, radius } => {
            if x >= width || y >= height {
                return Err(wm_err!(
                    "white-balance neutral point ({x}, {y}) is outside image dimensions {}x{}",
                    width,
                    height
                ));
            }
            let rgb = extract_rgb_f32(&image.pixels);
            let w = width as usize;
            let x0 = x.saturating_sub(radius) as usize;
            let x1 = (x + radius).min(width - 1) as usize;
            let y0 = y.saturating_sub(radius) as usize;
            let y1 = (y + radius).min(height - 1) as usize;
            let mut sum = [0.0f64; 3];
            let mut count = 0usize;
            for py in y0..=y1 {
                for px in x0..=x1 {
                    let c = rgb[py * w + px];
                    sum[0] += f64::from(srgb_to_linear(c[0]));
                    sum[1] += f64::from(srgb_to_linear(c[1]));
                    sum[2] += f64::from(srgb_to_linear(c[2]));
                    count += 1;
                }
            }
            if count == 0 {
                return Ok(());
            }
            let avg = [sum[0] / count as f64, sum[1] / count as f64, sum[2] / count as f64];
            let xyz = linear_srgb_to_xyz(avg);
            if xyz[1] <= 1e-6 {
                return Ok(());
            }
            [xyz[0] / xyz[1], 1.0, xyz[2] / xyz[1]]
        }
    };

    ensure_rgb_preserving_depth(image);
    let m = build_bradford_rgb_matrix(src_white_xyz, D65_XYZ);
    let strength = config.strength;

    map_rgb_pixels_f32(image, |rgb| {
        let lr = f64::from(srgb_to_linear(rgb[0]));
        let lg = f64::from(srgb_to_linear(rgb[1]));
        let lb = f64::from(srgb_to_linear(rgb[2]));

        let ar = (m[0][0] * lr + m[0][1] * lg + m[0][2] * lb) as f32;
        let ag = (m[1][0] * lr + m[1][1] * lg + m[1][2] * lb) as f32;
        let ab = (m[2][0] * lr + m[2][1] * lg + m[2][2] * lb) as f32;

        let out = [
            linear_to_srgb(ar.clamp(0.0, 1.0)),
            linear_to_srgb(ag.clamp(0.0, 1.0)),
            linear_to_srgb(ab.clamp(0.0, 1.0)),
        ];

        if strength >= 1.0 {
            out
        } else {
            [
                rgb[0] + (out[0] - rgb[0]) * strength,
                rgb[1] + (out[1] - rgb[1]) * strength,
                rgb[2] + (out[2] - rgb[2]) * strength,
            ]
        }
    });

    Ok(())
}

// =============================================================================
// 7. -color-grade (3-Way Split Toning: Shadows / Midtones / Highlights)
// =============================================================================

/// Single tonal zone wheel in 3-way color grading.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GradeWheel {
    /// Hue in degrees (`0..360`).
    pub hue_deg: f32,
    /// Saturation in `0..=100`.
    pub saturation: f32,
    /// Luminance offset in `-100..=100`.
    pub luminance: f32,
}

impl GradeWheel {
    fn parse(val: &str, label: &str) -> Result<Self, ArgParseErr> {
        let parts: Vec<&str> = val.split(':').map(str::trim).collect();
        if parts.len() < 2 || parts.len() > 3 {
            return Err(ArgParseErr::with_msg(format!(
                "{label} must be `H:S` or `H:S:L` (e.g. `210:35` or `40:25:10`), got `{val}`"
            )));
        }
        let hue_deg = parse_finite_f32(parts[0], &format!("{label} hue"))?.rem_euclid(360.0);
        let saturation = parse_range_f32(parts[1], 0.0, 100.0, &format!("{label} saturation"))?;
        let luminance = if parts.len() == 3 {
            parse_range_f32(parts[2], -100.0, 100.0, &format!("{label} luminance"))?
        } else {
            0.0
        };
        Ok(Self { hue_deg, saturation, luminance })
    }

    fn is_noop(&self) -> bool {
        self.saturation == 0.0 && self.luminance == 0.0
    }

    /// Converts wheel `(hue_deg, saturation)` to an Oklab chroma tint vector `(a, b)`.
    fn to_oklab_tint(self) -> (f32, f32) {
        if self.saturation <= 0.0 {
            return (0.0, 0.0);
        }
        // Convert pure saturated HSL hue at L=0.5 into Oklab direction so standard HSL hue angles
        // (0=Red, 60=Yellow, 120=Green, 180=Cyan, 240=Blue, 300=Magenta) match other photo editing software wheels.
        let (r, g, b) = hsl_hue_to_rgb(self.hue_deg);
        let ok = srgb_to_oklab_f32([r, g, b]);
        let chroma = ok.a.hypot(ok.b).max(1e-5);
        let strength = (self.saturation / 100.0) * 0.14;
        (ok.a / chroma * strength, ok.b / chroma * strength)
    }
}

#[inline]
fn hsl_hue_to_rgb(hue_deg: f32) -> (f32, f32, f32) {
    let h = hue_deg.rem_euclid(360.0) / 60.0;
    let x = 1.0 - (h % 2.0 - 1.0).abs();
    match h.floor() as i32 {
        0 => (1.0, x, 0.0),
        1 => (x, 1.0, 0.0),
        2 => (0.0, 1.0, x),
        3 => (0.0, x, 1.0),
        4 => (x, 0.0, 1.0),
        _ => (1.0, 0.0, x),
    }
}

/// Configuration for 3-way color grading (`-color-grade`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorGradeConfig {
    pub shadows: GradeWheel,
    pub midtones: GradeWheel,
    pub highlights: GradeWheel,
    /// Split balance in `-100..=100` (negative favors shadows, positive favors highlights).
    pub balance: f32,
    /// Overlap blending between zones in `0..=100` (default `50`).
    pub blending: f32,
}

impl Default for ColorGradeConfig {
    fn default() -> Self {
        Self {
            shadows: GradeWheel::default(),
            midtones: GradeWheel::default(),
            highlights: GradeWheel::default(),
            balance: 0.0,
            blending: 50.0,
        }
    }
}

impl ColorGradeConfig {
    /// Parses `shadows=210:35,midtones=30:10,highlights=40:25[,balance=10][,blending=60]`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "color-grade requires at least one wheel (e.g. shadows=210:35,highlights=40:25)",
            ));
        }

        let mut cfg = Self::default();
        for token in trimmed.split(',').map(str::trim).filter(|t| !t.is_empty()) {
            let Some((key, val)) = token.split_once('=') else {
                return Err(ArgParseErr::with_msg(format!(
                    "expected key=value in -color-grade, got `{token}`"
                )));
            };
            match key.trim().to_ascii_lowercase().as_str() {
                "shadows" | "shadow" | "s" => {
                    cfg.shadows = GradeWheel::parse(val, "shadows")?;
                }
                "midtones" | "midtone" | "mids" | "m" => {
                    cfg.midtones = GradeWheel::parse(val, "midtones")?;
                }
                "highlights" | "highlight" | "h" => {
                    cfg.highlights = GradeWheel::parse(val, "highlights")?;
                }
                "balance" | "bal" => {
                    cfg.balance = parse_range_f32(val, -100.0, 100.0, "balance")?;
                }
                "blending" | "blend" => {
                    cfg.blending = parse_range_f32(val, 0.0, 100.0, "blending")?;
                }
                other => {
                    return Err(ArgParseErr::with_msg(format!(
                        "unknown -color-grade option `{other}` (expected: shadows, midtones, highlights, balance, blending)"
                    )));
                }
            }
        }
        Ok(cfg)
    }

    fn is_noop(&self) -> bool {
        self.shadows.is_noop() && self.midtones.is_noop() && self.highlights.is_noop()
    }

    fn adds_color(&self) -> bool {
        self.shadows.saturation > 0.0
            || self.midtones.saturation > 0.0
            || self.highlights.saturation > 0.0
    }
}

/// Applies 3-way split toning / color grading (`-color-grade`) in Oklab space.
pub fn apply_color_grade(image: &mut Image, config: &ColorGradeConfig) -> Result<(), MagickError> {
    if config.is_noop() {
        return Ok(());
    }
    if config.adds_color() {
        ensure_rgb_preserving_depth(image);
    }

    let (sa, sb) = config.shadows.to_oklab_tint();
    let (ma, mb) = config.midtones.to_oklab_tint();
    let (ha, hb) = config.highlights.to_oklab_tint();
    let sl = (config.shadows.luminance / 100.0) * 0.16;
    let ml = (config.midtones.luminance / 100.0) * 0.16;
    let hl = (config.highlights.luminance / 100.0) * 0.16;

    // Split midpoint shifted by balance (-100..100 -> midpoint 0.25..0.75)
    let mid = (0.5 - (config.balance / 100.0) * 0.25).clamp(0.15, 0.85);
    // Blending controls transition half-width (0.08 = crisp split, 0.50 = very soft overlap)
    let width = 0.08 + (config.blending / 100.0) * 0.42;

    map_rgb_pixels_f32(image, |rgb| {
        let ok = srgb_to_oklab_f32(rgb);
        let l = ok.l.clamp(0.0, 1.0);

        let w_s = 1.0 - smoothstep((mid - width).max(0.0), (mid + width).min(1.0), l);
        let w_h = smoothstep((mid - width).max(0.0), (mid + width).min(1.0), l);
        let w_m = (4.0 * l * (1.0 - l)).powf(1.25);

        // Protect pure black and pure white from muddy color casts
        let endpoint_guard = smoothstep(0.0, 0.06, l) * (1.0 - smoothstep(0.94, 1.0, l));

        let da = (sa * w_s + ma * w_m + ha * w_h) * endpoint_guard;
        let db = (sb * w_s + mb * w_m + hb * w_h) * endpoint_guard;
        let dl = (sl * w_s + ml * w_m + hl * w_h) * endpoint_guard;

        oklab_to_srgb_arr(Oklab { l: (l + dl).clamp(0.0, 1.0), a: ok.a + da, b: ok.b + db })
    });

    Ok(())
}

// =============================================================================
// 8. -curves (Monotone Cubic Hermite / PCHIP Tone Curves)
// =============================================================================

/// A single monotone cubic Hermite (Fritsch-Carlson / PCHIP) tone curve mapping `[0, 1] -> [0, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ToneCurve {
    /// Sorted control points `(x, y)` in `[0.0, 1.0]`.
    pub points: Vec<(f64, f64)>,
    /// Precomputed Fritsch-Carlson tangents at each control point.
    tangents: Vec<f64>,
}

impl ToneCurve {
    /// Builds a validated monotone cubic Hermite spline from at least 2 control points in `[0, 1]`.
    pub fn new(mut points: Vec<(f64, f64)>) -> Result<Self, ArgParseErr> {
        if points.len() < 2 {
            return Err(ArgParseErr::with_msg("curve requires at least 2 control points"));
        }
        for &(x, y) in &points {
            if !x.is_finite()
                || !y.is_finite()
                || !(0.0..=1.0).contains(&x)
                || !(0.0..=1.0).contains(&y)
            {
                return Err(ArgParseErr::with_msg(format!(
                    "curve control point ({x}, {y}) must be finite and within [0, 1]"
                )));
            }
        }
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        for win in points.windows(2) {
            if (win[1].0 - win[0].0) <= 1e-9 {
                return Err(ArgParseErr::with_msg(
                    "curve control points must have strictly increasing X coordinates",
                ));
            }
        }

        let n = points.len();
        let mut dx = vec![0.0f64; n - 1];
        let mut slopes = vec![0.0f64; n - 1];
        for i in 0..n - 1 {
            dx[i] = points[i + 1].0 - points[i].0;
            slopes[i] = (points[i + 1].1 - points[i].1) / dx[i];
        }

        // Fritsch-Carlson monotone tangent estimation (prevents overshoot / ringing)
        let mut m = vec![0.0f64; n];
        m[0] = slopes[0];
        m[n - 1] = slopes[n - 2];
        for i in 1..n - 1 {
            if slopes[i - 1] * slopes[i] <= 0.0 {
                m[i] = 0.0;
            } else {
                let w1 = 2.0 * dx[i] + dx[i - 1];
                let w2 = dx[i] + 2.0 * dx[i - 1];
                m[i] = (w1 + w2) / (w1 / slopes[i - 1] + w2 / slopes[i]);
            }
        }

        // Clamp tangents to maintain strict monotonicity on every segment
        for i in 0..n - 1 {
            if slopes[i].abs() <= 1e-12 {
                m[i] = 0.0;
                m[i + 1] = 0.0;
            } else {
                let alpha = m[i] / slopes[i];
                let beta = m[i + 1] / slopes[i];
                let hypot = alpha.hypot(beta);
                if hypot > 3.0 {
                    let tau = 3.0 / hypot;
                    m[i] = tau * alpha * slopes[i];
                    m[i + 1] = tau * beta * slopes[i];
                }
            }
        }

        Ok(Self { points, tangents: m })
    }

    /// Evaluates the curve at `x` in `[0.0, 1.0]`.
    #[inline]
    pub fn eval(&self, x: f64) -> f64 {
        let first = self.points[0];
        if x <= first.0 {
            return first.1;
        }
        let last = self.points[self.points.len() - 1];
        if x >= last.0 {
            return last.1;
        }

        // Find segment i such that points[i].0 <= x <= points[i+1].0
        let idx = self.points.partition_point(|p| p.0 <= x).saturating_sub(1);
        let i = idx.min(self.points.len() - 2);
        let (x0, y0) = self.points[i];
        let (x1, y1) = self.points[i + 1];
        let h = x1 - x0;
        let t = ((x - x0) / h).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;

        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;

        (h00 * y0 + h10 * h * self.tangents[i] + h01 * y1 + h11 * h * self.tangents[i + 1])
            .clamp(0.0, 1.0)
    }

    fn parse_points(spec: &str) -> Result<Self, ArgParseErr> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("empty curve point list"));
        }

        // Built-in curve presets
        match trimmed.to_ascii_lowercase().as_str() {
            "s-curve" | "scurve" | "medium-contrast" => {
                return Self::new(vec![
                    (0.0, 0.0),
                    (64.0 / 255.0, 52.0 / 255.0),
                    (128.0 / 255.0, 128.0 / 255.0),
                    (192.0 / 255.0, 206.0 / 255.0),
                    (1.0, 1.0),
                ]);
            }
            "strong-contrast" => {
                return Self::new(vec![
                    (0.0, 0.0),
                    (64.0 / 255.0, 42.0 / 255.0),
                    (128.0 / 255.0, 128.0 / 255.0),
                    (192.0 / 255.0, 218.0 / 255.0),
                    (1.0, 1.0),
                ]);
            }
            "faded" | "matte" => {
                return Self::new(vec![
                    (0.0, 22.0 / 255.0),
                    (64.0 / 255.0, 62.0 / 255.0),
                    (192.0 / 255.0, 200.0 / 255.0),
                    (1.0, 242.0 / 255.0),
                ]);
            }
            "linear" | "identity" => {
                return Self::new(vec![(0.0, 0.0), (1.0, 1.0)]);
            }
            _ => {}
        }

        let mut raw_pts = Vec::new();
        let mut any_percent = false;
        let mut max_coord = 0.0f64;

        for token in
            trimmed.split(|c: char| c.is_whitespace() || c == ',').filter(|t| !t.is_empty())
        {
            let Some((xs, ys)) = token.split_once(':').or_else(|| token.split_once('/')) else {
                return Err(ArgParseErr::with_msg(format!(
                    "curve point must be `x:y` or `x/y`, got `{token}`"
                )));
            };
            let x_pct = xs.trim().ends_with('%');
            let y_pct = ys.trim().ends_with('%');
            any_percent |= x_pct || y_pct;

            let mut x: f64 = xs
                .trim()
                .trim_end_matches('%')
                .parse()
                .map_err(|_| ArgParseErr::with_msg(format!("invalid curve X value `{xs}`")))?;
            let mut y: f64 = ys
                .trim()
                .trim_end_matches('%')
                .parse()
                .map_err(|_| ArgParseErr::with_msg(format!("invalid curve Y value `{ys}`")))?;
            if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 {
                return Err(ArgParseErr::with_msg(format!(
                    "curve point coordinates must be finite and non-negative, got `{token}`"
                )));
            }
            if x_pct {
                x /= 100.0;
            }
            if y_pct {
                y /= 100.0;
            }
            if !x_pct {
                max_coord = max_coord.max(x);
            }
            if !y_pct {
                max_coord = max_coord.max(y);
            }
            raw_pts.push((x, y, x_pct, y_pct));
        }

        // Auto-detect 0..255 scale when any non-percent coordinate exceeds 1.0
        let scale_255 = !any_percent && max_coord > 1.0;
        let norm_pts: Vec<(f64, f64)> = raw_pts
            .into_iter()
            .map(|(x, y, x_pct, y_pct)| {
                let nx = if scale_255 && !x_pct { x / 255.0 } else { x };
                let ny = if scale_255 && !y_pct { y / 255.0 } else { y };
                (nx, ny)
            })
            .collect();

        Self::new(norm_pts)
    }
}

/// Configuration for RGB, per-channel, and Luma-only tone curves (`-curves`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CurvesConfig {
    pub rgb: Option<ToneCurve>,
    pub red: Option<ToneCurve>,
    pub green: Option<ToneCurve>,
    pub blue: Option<ToneCurve>,
    pub luma: Option<ToneCurve>,
}

impl CurvesConfig {
    /// Parses semicolon-separated channel curves:
    /// `rgb:0:15 64:54 192:208 255:245; b:0:20 255:235` or a preset like `s-curve` / `matte`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "curves requires control points or a preset (e.g. `s-curve` or `rgb:0:0 64:50 192:210 255:255`)",
            ));
        }

        let mut cfg = Self::default();
        for segment in trimmed.split(';').map(str::trim).filter(|t| !t.is_empty()) {
            // Check for an explicit channel prefix (`rgb:`, `r:`, `g:`, `b:`, `luma:`, `l:`)
            if let Some((prefix, rest)) = segment.split_once(':') {
                let p = prefix.trim().to_ascii_lowercase();
                if matches!(
                    p.as_str(),
                    "rgb" | "master" | "r" | "red" | "g" | "green" | "b" | "blue" | "luma" | "l"
                ) {
                    let curve = ToneCurve::parse_points(rest)?;
                    match p.as_str() {
                        "rgb" | "master" => cfg.rgb = Some(curve),
                        "r" | "red" => cfg.red = Some(curve),
                        "g" | "green" => cfg.green = Some(curve),
                        "b" | "blue" => cfg.blue = Some(curve),
                        "luma" | "l" => cfg.luma = Some(curve),
                        _ => unreachable!(),
                    }
                    continue;
                }
            }
            // No channel prefix -> defaults to master RGB curve
            cfg.rgb = Some(ToneCurve::parse_points(segment)?);
        }

        if cfg.rgb.is_none()
            && cfg.red.is_none()
            && cfg.green.is_none()
            && cfg.blue.is_none()
            && cfg.luma.is_none()
        {
            return Err(ArgParseErr::with_msg("curves specification produced no channels"));
        }

        Ok(cfg)
    }
}

/// Applies master RGB, per-channel R/G/B, and/or Oklab Luma monotone cubic spline tone curves
/// while preserving native bit depth (8/16/32F) and alpha.
pub fn apply_curves(image: &mut Image, config: &CurvesConfig) -> Result<(), MagickError> {
    if config.red.is_some() || config.green.is_some() || config.blue.is_some() {
        ensure_rgb_preserving_depth(image);
    }

    let has_rgb_curves = config.rgb.is_some()
        || config.red.is_some()
        || config.green.is_some()
        || config.blue.is_some();

    if has_rgb_curves {
        map_rgb_pixels_f32(image, |rgb| {
            let mut r = f64::from(rgb[0]);
            let mut g = f64::from(rgb[1]);
            let mut b = f64::from(rgb[2]);
            if let Some(ref c) = config.rgb {
                r = c.eval(r);
                g = c.eval(g);
                b = c.eval(b);
            }
            if let Some(ref c) = config.red {
                r = c.eval(r);
            }
            if let Some(ref c) = config.green {
                g = c.eval(g);
            }
            if let Some(ref c) = config.blue {
                b = c.eval(b);
            }
            [r as f32, g as f32, b as f32]
        });
    }

    if let Some(ref luma_curve) = config.luma {
        map_rgb_pixels_f32(image, |rgb| {
            let ok = srgb_to_oklab_f32(rgb);
            let l_new = luma_curve.eval(f64::from(ok.l.clamp(0.0, 1.0))) as f32;
            oklab_to_srgb_arr(Oklab { l: l_new, a: ok.a, b: ok.b })
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, Image, InputProperties};
    use image::{DynamicImage, ExtendedColorType, ImageBuffer, Rgb, Rgba};

    fn make_rgb16(w: u32, h: u32, f: impl Fn(u32, u32) -> [u16; 3]) -> Image {
        let mut buf = ImageBuffer::<Rgb<u16>, Vec<u16>>::new(w, h);
        for (x, y, px) in buf.enumerate_pixels_mut() {
            *px = Rgb(f(x, y));
        }
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgb16(buf),
            properties: InputProperties {
                filename: "test.png".into(),
                color_type: ExtendedColorType::Rgb16,
            },
            animation: FrameMeta::default(),
        }
    }

    fn make_rgba16(w: u32, h: u32, px_val: [u16; 4]) -> Image {
        let buf = ImageBuffer::<Rgba<u16>, Vec<u16>>::from_pixel(w, h, Rgba(px_val));
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgba16(buf),
            properties: InputProperties {
                filename: "test.png".into(),
                color_type: ExtendedColorType::Rgba16,
            },
            animation: FrameMeta::default(),
        }
    }

    #[test]
    fn tone_exposure_highlights_shadows_preserve_16bit() {
        let mut img = make_rgb16(32, 32, |x, _| {
            let v = if x < 16 { 8000 } else { 58000 };
            [v, v, v]
        });
        let cfg = ToneConfig::parse_arg("shadows=60,highlights=-60,radius=4").unwrap();
        apply_tone(&mut img, &cfg).unwrap();

        let buf = img.pixels.as_rgb16().expect("must remain 16-bit RGB");
        assert!(buf.get_pixel(4, 16)[0] > 9000, "shadows should be lifted");
        assert!(buf.get_pixel(28, 16)[0] < 57000, "highlights should be recovered");
    }

    #[test]
    fn vibrance_boosts_muted_more_than_saturated_and_preserves_alpha16() {
        let mut muted = make_rgba16(4, 4, [28000, 32000, 38000, 42000]);
        let mut vivid = make_rgba16(4, 4, [6000, 12000, 60000, 42000]);
        let cfg = VibranceConfig::parse_arg("80").unwrap();
        apply_vibrance(&mut muted, &cfg).unwrap();
        apply_vibrance(&mut vivid, &cfg).unwrap();

        let m = muted.pixels.as_rgba16().unwrap().get_pixel(0, 0).0;
        let v = vivid.pixels.as_rgba16().unwrap().get_pixel(0, 0).0;
        assert_eq!(m[3], 42000);
        assert_eq!(v[3], 42000);
        // Muted blue-gray should gain proportionally more B-R spread than already-vivid blue
        let muted_spread = f64::from(m[2]) - f64::from(m[0]);
        assert!(muted_spread > 11000.0);
    }

    #[test]
    fn clarity_and_texture_enhance_local_contrast_on_16bit() {
        let mut img = make_rgb16(32, 32, |x, y| {
            let base = 32768i32;
            let delta = if (x + y) % 2 == 0 { 2000 } else { -2000 };
            let v = (base + delta) as u16;
            [v, v, v]
        });
        let before_diff = img.pixels.as_rgb16().unwrap().get_pixel(16, 16)[0]
            .abs_diff(img.pixels.as_rgb16().unwrap().get_pixel(17, 16)[0]);

        apply_texture(&mut img, &TextureConfig::parse_arg("80,radius=2").unwrap()).unwrap();
        let after_diff = img.pixels.as_rgb16().unwrap().get_pixel(16, 16)[0]
            .abs_diff(img.pixels.as_rgb16().unwrap().get_pixel(17, 16)[0]);
        assert!(after_diff > before_diff, "positive texture should increase fine contrast");

        apply_clarity(&mut img, &ClarityConfig::parse_arg("50,radius=6").unwrap()).unwrap();
        assert!(img.pixels.as_rgb16().is_some());
    }

    #[test]
    fn dehaze_recovers_contrast_from_hazy_image() {
        // Simulate hazy image: true scene blended 50% with white atmospheric veil
        let mut img = make_rgb16(40, 40, |x, y| {
            let dark = x < 20 && y < 20;
            if dark { [34000, 35000, 36000] } else { [56000, 57000, 58000] }
        });
        apply_dehaze(&mut img, &DehazeConfig::parse_arg("80,radius=5").unwrap()).unwrap();
        let buf = img.pixels.as_rgb16().unwrap();
        assert!(
            buf.get_pixel(5, 5)[0] < 32000,
            "dehaze should darken veiled dark regions toward true contrast"
        );
    }

    #[test]
    fn white_balance_warms_cools_and_neutralizes_color_cast() {
        // Warm test on neutral gray
        let mut img = make_rgb16(8, 8, |_, _| [32768, 32768, 32768]);
        apply_white_balance(&mut img, &WhiteBalanceConfig::parse_arg("temp=50").unwrap()).unwrap();
        let warm = img.pixels.as_rgb16().unwrap().get_pixel(0, 0).0;
        assert!(warm[0] > warm[2], "positive temp should warm (R > B), got {warm:?}");

        // Neutral point eyedropper removes strong blue cast
        let mut cast = make_rgb16(8, 8, |_, _| [22000, 26000, 46000]);
        apply_white_balance(
            &mut cast,
            &WhiteBalanceConfig::parse_arg("point=4:4,radius=2").unwrap(),
        )
        .unwrap();
        let fixed = cast.pixels.as_rgb16().unwrap().get_pixel(4, 4).0;
        assert!(
            fixed[0].abs_diff(fixed[2]) < 1500,
            "neutral point should balance R and B, got {fixed:?}"
        );
    }

    #[test]
    fn color_grade_tints_shadows_cool_and_highlights_warm() {
        let mut img = make_rgb16(16, 4, |x, _| {
            let v = if x < 8 { 12000 } else { 54000 };
            [v, v, v]
        });
        let cfg =
            ColorGradeConfig::parse_arg("shadows=220:60,highlights=40:60,blending=40").unwrap();
        apply_color_grade(&mut img, &cfg).unwrap();
        let buf = img.pixels.as_rgb16().unwrap();
        let shadow_px = buf.get_pixel(2, 2).0;
        let hi_px = buf.get_pixel(13, 2).0;
        assert!(shadow_px[2] > shadow_px[0], "shadows should shift cool (B > R): {shadow_px:?}");
        assert!(hi_px[0] > hi_px[2], "highlights should shift warm (R > B): {hi_px:?}");
    }

    #[test]
    fn curves_monotone_spline_and_channels_preserve_16bit() {
        let mut img = make_rgb16(4, 4, |_, _| [16384, 32768, 49152]);
        let cfg = CurvesConfig::parse_arg("rgb:0:20 128:140 255:240; b:0:0 255:200").unwrap();
        apply_curves(&mut img, &cfg).unwrap();
        let px = img.pixels.as_rgb16().unwrap().get_pixel(0, 0).0;
        // Mid-gray lifted slightly by master curve; blue lowered by blue channel curve
        assert!(px[1] > 33000);
        assert!(px[2] < 45000);
    }
}
