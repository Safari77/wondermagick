//! 8-band HSL Color Mixer (`-hsl`) and B&W Color Mix (`-bw-mix`).
//!
//! Uses a C1-smooth raised-cosine partition of unity across the 8 hue bands
//! (Red, Orange, Yellow, Green, Aqua, Blue, Purple, Magenta) so adjacent bands blend seamlessly
//! without hue banding, while keeping neutral grays untouched and preserving 8/16/32F bit depth.

use std::f32::consts::PI;

use oklab::Oklab;
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr,
    error::MagickError,
    image::Image,
    operations::pixel_format::{
        extract_rgb_f32, luma_f32_matching, map_rgb_pixels_f32, oklab_to_srgb_arr,
        srgb_to_oklab_f32,
    },
    wm_err,
};

/// The 8 hue band centers in degrees `[0, 360)`.
const BAND_CENTERS: [f32; 8] = [
    0.0,   // Red
    30.0,  // Orange
    60.0,  // Yellow
    120.0, // Green
    180.0, // Aqua / Cyan
    225.0, // Blue
    275.0, // Purple
    320.0, // Magenta
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum ColorBand {
    Red = 0,
    Orange = 1,
    Yellow = 2,
    Green = 3,
    Aqua = 4,
    Blue = 5,
    Purple = 6,
    Magenta = 7,
}

impl ColorBand {
    fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "red" | "reds" | "r" => Some(Self::Red),
            "orange" | "oranges" | "o" => Some(Self::Orange),
            "yellow" | "yellows" | "y" => Some(Self::Yellow),
            "green" | "greens" | "g" => Some(Self::Green),
            "aqua" | "aquas" | "cyan" | "cyans" | "a" | "c" => Some(Self::Aqua),
            "blue" | "blues" | "b" => Some(Self::Blue),
            "purple" | "purples" | "violet" | "p" => Some(Self::Purple),
            "magenta" | "magentas" | "pink" | "m" => Some(Self::Magenta),
            _ => None,
        }
    }
}

fn parse_range_f32(val: &str, lo: f32, hi: f32, label: &str) -> Result<f32, ArgParseErr> {
    let trimmed = val.trim().trim_end_matches('%');
    let v: f32 =
        trimmed.parse().map_err(|_| ArgParseErr::with_msg(format!("invalid {label}: `{val}`")))?;
    if !v.is_finite() || v < lo || v > hi {
        return Err(ArgParseErr::with_msg(format!("{label} must be in {lo}..={hi}, got {v}")));
    }
    Ok(v)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Computes C1-smooth raised-cosine partition-of-unity weights across the 8 hue bands.
///
/// The weights are non-negative, sum to `1.0`, and equal `1.0` at each band's center hue.
#[inline]
fn hue_band_weights(hue_deg: f32) -> [f32; 8] {
    let h = hue_deg.rem_euclid(360.0);
    let mut w = [0.0f32; 8];

    // Locate the bracketing pair of band centers on the circle (wrapping 320 -> 360/0).
    let (i0, i1, c0, c1) = if h < BAND_CENTERS[1] {
        (0, 1, BAND_CENTERS[0], BAND_CENTERS[1])
    } else if h < BAND_CENTERS[2] {
        (1, 2, BAND_CENTERS[1], BAND_CENTERS[2])
    } else if h < BAND_CENTERS[3] {
        (2, 3, BAND_CENTERS[2], BAND_CENTERS[3])
    } else if h < BAND_CENTERS[4] {
        (3, 4, BAND_CENTERS[3], BAND_CENTERS[4])
    } else if h < BAND_CENTERS[5] {
        (4, 5, BAND_CENTERS[4], BAND_CENTERS[5])
    } else if h < BAND_CENTERS[6] {
        (5, 6, BAND_CENTERS[5], BAND_CENTERS[6])
    } else if h < BAND_CENTERS[7] {
        (6, 7, BAND_CENTERS[6], BAND_CENTERS[7])
    } else {
        (7, 0, BAND_CENTERS[7], 360.0)
    };

    let t = ((h - c0) / (c1 - c0)).clamp(0.0, 1.0);
    let w1 = 0.5 * (1.0 - (PI * t).cos());
    w[i0] = 1.0 - w1;
    w[i1] = w1;
    w
}

#[inline]
fn rgb_to_hsl_deg(rgb: [f32; 3]) -> (f32, f32, f32) {
    let (r, g, b) = (rgb[0], rgb[1], rgb[2]);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = 0.5 * (max + min);
    let d = max - min;
    if d <= 1e-6 {
        return (0.0, 0.0, l);
    }
    let s = if l > 0.5 { d / (2.0 - max - min).max(1e-6) } else { d / (max + min).max(1e-6) };
    let mut h = if (max - r).abs() <= 1e-6 {
        (g - b) / d + if g < b { 6.0 } else { 0.0 }
    } else if (max - g).abs() <= 1e-6 {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h = (h * 60.0).rem_euclid(360.0);
    (h, s.clamp(0.0, 1.0), l.clamp(0.0, 1.0))
}

#[inline]
fn hue_to_rgb_channel(p: f32, q: f32, mut t: f32) -> f32 {
    if t < 0.0 {
        t += 1.0;
    }
    if t > 1.0 {
        t -= 1.0;
    }
    if t < 1.0 / 6.0 {
        p + (q - p) * 6.0 * t
    } else if t < 0.5 {
        q
    } else if t < 2.0 / 3.0 {
        p + (q - p) * (2.0 / 3.0 - t) * 6.0
    } else {
        p
    }
}

#[inline]
fn hsl_deg_to_rgb(h_deg: f32, s: f32, l: f32) -> [f32; 3] {
    if s <= 1e-6 {
        return [l, l, l];
    }
    let h = h_deg.rem_euclid(360.0) / 360.0;
    let q = if l < 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let p = 2.0 * l - q;
    [
        hue_to_rgb_channel(p, q, h + 1.0 / 3.0).clamp(0.0, 1.0),
        hue_to_rgb_channel(p, q, h).clamp(0.0, 1.0),
        hue_to_rgb_channel(p, q, h - 1.0 / 3.0).clamp(0.0, 1.0),
    ]
}

// =============================================================================
// 1. -hsl (8-Band HSL / Color Mixer)
// =============================================================================

/// Hue, saturation, and luminance adjustments for one color band (`-100..=100` each).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BandAdjust {
    pub hue: f32,
    pub saturation: f32,
    pub luminance: f32,
}

impl BandAdjust {
    fn is_noop(&self) -> bool {
        self.hue == 0.0 && self.saturation == 0.0 && self.luminance == 0.0
    }
}

/// Configuration for the 8-band HSL Color Mixer (`-hsl`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HslConfig {
    pub bands: [BandAdjust; 8],
}

impl HslConfig {
    /// Parses band adjustments using either `band=H:S:L` triples or dotted keys `band.h=V`,
    /// `band.s=V`, `band.l=V`:
    /// - `blue=0:30:-25,orange=5:10:15`
    /// - `blue.l=-25,blue.s=30,green.h=-20,aqua.s=15`
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "hsl requires at least one band adjustment (e.g. `blue.l=-25,blue.s=20` or `blue=0:20:-25`)",
            ));
        }

        let mut cfg = Self::default();
        for token in trimmed.split([',', ';']).map(str::trim).filter(|t| !t.is_empty()) {
            let Some((lhs, rhs)) = token.split_once('=') else {
                return Err(ArgParseErr::with_msg(format!(
                    "expected `band=H:S:L` or `band.<h|s|l>=V` in -hsl, got `{token}`"
                )));
            };
            let lhs = lhs.trim();
            if let Some((band_name, channel)) = lhs.split_once('.') {
                let band = ColorBand::parse(band_name).ok_or_else(|| {
                    ArgParseErr::with_msg(format!(
                        "unknown HSL color band `{band_name}` (expected: red, orange, yellow, green, aqua, blue, purple, magenta)"
                    ))
                })?;
                let v = parse_range_f32(rhs, -100.0, 100.0, lhs)?;
                let slot = &mut cfg.bands[band as usize];
                match channel.trim().to_ascii_lowercase().as_str() {
                    "h" | "hue" => slot.hue = v,
                    "s" | "sat" | "saturation" => slot.saturation = v,
                    "l" | "lum" | "luminance" | "lightness" => slot.luminance = v,
                    other => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown HSL channel `{other}` on `{band_name}` (expected: h, s, l)"
                        )));
                    }
                }
            } else {
                let band = ColorBand::parse(lhs).ok_or_else(|| {
                    ArgParseErr::with_msg(format!(
                        "unknown HSL color band `{lhs}` (expected: red, orange, yellow, green, aqua, blue, purple, magenta)"
                    ))
                })?;
                let parts: Vec<&str> = rhs.split(':').map(str::trim).collect();
                if parts.len() != 3 {
                    return Err(ArgParseErr::with_msg(format!(
                        "band triple `{lhs}={rhs}` must have 3 colon-separated values `H:S:L`"
                    )));
                }
                cfg.bands[band as usize] = BandAdjust {
                    hue: parse_range_f32(parts[0], -100.0, 100.0, "hue")?,
                    saturation: parse_range_f32(parts[1], -100.0, 100.0, "saturation")?,
                    luminance: parse_range_f32(parts[2], -100.0, 100.0, "luminance")?,
                };
            }
        }
        Ok(cfg)
    }

    fn is_noop(&self) -> bool {
        self.bands.iter().all(BandAdjust::is_noop)
    }
}

/// Applies the 8-band HSL Color Mixer (`-hsl`), preserving 8/16/32F bit depth and alpha.
pub fn apply_hsl(image: &mut Image, config: &HslConfig) -> Result<(), MagickError> {
    if config.is_noop() || !image.pixels.color().has_color() {
        return Ok(());
    }

    let bands = config.bands;
    map_rgb_pixels_f32(image, |rgb| {
        let (h_deg, s, l) = rgb_to_hsl_deg(rgb);
        if s <= 1e-5 {
            return rgb;
        }
        let weights = hue_band_weights(h_deg);

        let mut dh = 0.0f32;
        let mut ds = 0.0f32;
        let mut dl = 0.0f32;
        for i in 0..8 {
            let wi = weights[i];
            if wi > 0.0 {
                dh += wi * bands[i].hue;
                ds += wi * bands[i].saturation;
                dl += wi * bands[i].luminance;
            }
        }

        if dh.abs() <= 1e-5 && ds.abs() <= 1e-5 && dl.abs() <= 1e-5 {
            return rgb;
        }

        // Smooth saturation gate keeps near-gray pixels clean.
        let sat_gate = smoothstep(0.0, 0.14, s);

        // Hue shift: -100..=100 maps to -30 deg..+30 deg
        let h_new = (h_deg + dh * 0.30 * sat_gate).rem_euclid(360.0);

        // Saturation: negative scales smoothly to 0; positive lifts smoothly with headroom
        let ds_norm = ds / 100.0;
        let s_new = if ds_norm >= 0.0 {
            let boosted = s * (1.0 + ds_norm * 0.90) + (1.0 - s) * s * ds_norm * 0.35;
            (s + (boosted - s) * sat_gate).clamp(0.0, 1.0)
        } else {
            (s * (1.0 + ds_norm).max(0.0)).clamp(0.0, 1.0)
        };

        let mut out = hsl_deg_to_rgb(h_new, s_new, l);

        // Apply luminance adjustment in Oklab L for perceptually clean sky darkening / skin lift,
        // scaling chroma proportionally when darkening to stay cleanly inside the sRGB gamut.
        if dl.abs() > 1e-5 {
            let ok = srgb_to_oklab_f32(out);
            let dl_norm = (dl / 100.0) * 0.42 * sat_gate;
            let l_ok = ok.l.clamp(0.0, 1.0);
            let l_new = if dl_norm >= 0.0 {
                (l_ok + dl_norm * (1.0 - l_ok).powf(0.65)).clamp(0.0, 1.0)
            } else {
                (l_ok + dl_norm * l_ok.powf(0.65)).clamp(0.0, 1.0)
            };
            let c_scale =
                if l_new < l_ok && l_ok > 1e-4 { (l_new / l_ok).clamp(0.25, 1.0) } else { 1.0 };
            out = oklab_to_srgb_arr(Oklab { l: l_new, a: ok.a * c_scale, b: ok.b * c_scale });
        }

        out
    });

    Ok(())
}

// =============================================================================
// 2. -bw-mix (B&W Color Mix)
// =============================================================================

/// Configuration for hue-targeted B&W conversion (`-bw-mix`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BwMixConfig {
    /// Per-band luminance weights in `-200..=200` (`0` = neutral perceptual Oklab luminance).
    pub weights: [f32; 8],
}

impl BwMixConfig {
    fn preset(name: &str) -> Option<Self> {
        let weights = match name.trim().to_ascii_lowercase().as_str() {
            "default" | "neutral" => [0.0; 8],
            // [Red, Orange, Yellow, Green, Aqua, Blue, Purple, Magenta]
            "red" => [60.0, 35.0, 10.0, -35.0, -60.0, -75.0, -25.0, 20.0],
            "orange" => [40.0, 55.0, 30.0, -15.0, -45.0, -60.0, -20.0, 10.0],
            "yellow" => [20.0, 35.0, 50.0, 15.0, -20.0, -40.0, -15.0, 0.0],
            "green" => [-25.0, -10.0, 35.0, 65.0, 25.0, -25.0, -30.0, -35.0],
            "blue" => [-45.0, -40.0, -30.0, -10.0, 35.0, 65.0, 30.0, -15.0],
            "cyan" | "aqua" => [-50.0, -35.0, -10.0, 30.0, 65.0, 45.0, 0.0, -30.0],
            "infrared" | "ir" => [25.0, 15.0, 70.0, 90.0, -50.0, -95.0, -60.0, -20.0],
            "portrait" => [15.0, 30.0, 15.0, -10.0, -10.0, -15.0, -5.0, 5.0],
            "landscape" => [10.0, 20.0, 35.0, 25.0, -30.0, -55.0, -25.0, 0.0],
            "high-contrast" | "high_contrast" | "contrast" => {
                [35.0, 25.0, 20.0, -15.0, -35.0, -55.0, -25.0, 15.0]
            }
            _ => return None,
        };
        Some(Self { weights })
    }

    /// Parses a preset name and/or per-band `band=weight` overrides:
    /// - `red`, `orange`, `yellow`, `green`, `blue`, `infrared`, `portrait`, `landscape`, `high-contrast`, `default`
    /// - `red=40,orange=20,blue=-60,aqua=-40`
    /// - `landscape,blue=-80`
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "bw-mix requires a preset (e.g. `red`, `infrared`, `landscape`) or band weights (e.g. `red=40,blue=-60`)",
            ));
        }

        let mut cfg = Self::default();
        for token in trimmed.split([',', ';']).map(str::trim).filter(|t| !t.is_empty()) {
            if let Some((key, val)) = token.split_once('=') {
                let band = ColorBand::parse(key).ok_or_else(|| {
                    ArgParseErr::with_msg(format!(
                        "unknown -bw-mix band `{key}` (expected: red, orange, yellow, green, aqua, blue, purple, magenta)"
                    ))
                })?;
                cfg.weights[band as usize] = parse_range_f32(val, -200.0, 200.0, key)?;
            } else if let Some(p) = Self::preset(token) {
                cfg = p;
            } else {
                return Err(ArgParseErr::with_msg(format!(
                    "unknown -bw-mix preset `{token}` (expected: default, red, orange, yellow, green, blue, cyan, infrared, portrait, landscape, high-contrast)"
                )));
            }
        }
        Ok(cfg)
    }
}

/// Converts an image to black-and-white using 8-band hue luminance weights,
/// preserving 16-bit depth (`Luma16`/`LumaA16`) and alpha.
pub fn apply_bw_mix(image: &mut Image, config: &BwMixConfig) -> Result<(), MagickError> {
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }

    let rgb = extract_rgb_f32(&image.pixels);
    let weights = config.weights;

    let luma: Vec<f32> = rgb
        .par_iter()
        .map(|&px| {
            let base_l = srgb_to_oklab_f32(px).l.clamp(0.0, 1.0);
            let (h_deg, s, _) = rgb_to_hsl_deg(px);
            if s <= 1e-5 {
                return base_l;
            }
            let bw = hue_band_weights(h_deg);
            let mut offset = 0.0f32;
            for i in 0..8 {
                offset += bw[i] * weights[i];
            }
            // Scale by saturation so neutral gray pixels stay strictly unchanged
            let delta = (offset / 100.0) * 0.40 * s;
            (base_l + delta).clamp(0.0, 1.0)
        })
        .collect();

    image.pixels = luma_f32_matching(&luma, &image.pixels)
        .ok_or_else(|| wm_err!("failed to allocate bw-mix output buffer"))?;
    image.set_color_type_from_pixels();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, Image, InputProperties};
    use image::{DynamicImage, ExtendedColorType, ImageBuffer, Rgb, Rgba};

    fn make_rgb16(px: [u16; 3]) -> Image {
        let buf = ImageBuffer::<Rgb<u16>, Vec<u16>>::from_pixel(4, 4, Rgb(px));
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

    #[test]
    fn band_weights_form_partition_of_unity() {
        for deg in 0..360 {
            let w = hue_band_weights(deg as f32);
            let sum: f32 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "sum at {deg} deg was {sum}");
            assert!(w.iter().all(|&v| v >= 0.0));
        }
        // Exact center checks
        assert!((hue_band_weights(0.0)[ColorBand::Red as usize] - 1.0).abs() < 1e-6);
        assert!((hue_band_weights(120.0)[ColorBand::Green as usize] - 1.0).abs() < 1e-6);
        assert!((hue_band_weights(225.0)[ColorBand::Blue as usize] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn hsl_darkens_blue_without_affecting_red_or_gray_on_16bit() {
        let mut blue = make_rgb16([8000, 18000, 58000]);
        let mut red = make_rgb16([58000, 10000, 8000]);
        let mut gray = make_rgb16([32768, 32768, 32768]);

        let cfg = HslConfig::parse_arg("blue.l=-80,blue.s=30").unwrap();
        apply_hsl(&mut blue, &cfg).unwrap();
        apply_hsl(&mut red, &cfg).unwrap();
        apply_hsl(&mut gray, &cfg).unwrap();

        let b_px = blue.pixels.as_rgb16().unwrap().get_pixel(0, 0).0;
        let r_px = red.pixels.as_rgb16().unwrap().get_pixel(0, 0).0;
        let g_px = gray.pixels.as_rgb16().unwrap().get_pixel(0, 0).0;

        assert!(b_px[2] < 48000, "blue luminance should drop significantly, got {b_px:?}");
        assert_eq!(r_px, [58000, 10000, 8000], "red should be untouched");
        assert_eq!(g_px, [32768, 32768, 32768], "neutral gray should be untouched");
    }

    #[test]
    fn bw_mix_red_filter_brightens_red_darkens_blue_and_preserves_16bit_alpha() {
        let mut buf = ImageBuffer::<Rgba<u16>, Vec<u16>>::new(3, 1);
        buf.put_pixel(0, 0, Rgba([58000, 8000, 8000, 40000])); // Red
        buf.put_pixel(1, 0, Rgba([8000, 12000, 58000, 50000])); // Blue
        buf.put_pixel(2, 0, Rgba([32768, 32768, 32768, 60000])); // Gray
        let mut img = Image {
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
        };

        apply_bw_mix(&mut img, &BwMixConfig::parse_arg("red").unwrap()).unwrap();
        let out = img.pixels.as_luma_alpha16().expect("should preserve 16-bit alpha grayscale");
        assert!(out.get_pixel(0, 0)[0] > out.get_pixel(1, 0)[0], "red filter: red > blue");
        assert_eq!(out.get_pixel(0, 0)[1], 40000);
        assert_eq!(out.get_pixel(1, 0)[1], 50000);
        assert_eq!(out.get_pixel(2, 0)[1], 60000);
    }
}
