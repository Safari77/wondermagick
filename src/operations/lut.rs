//! Adobe `.cube` 1D and 3D Look-Up Table (`-lut`) parser and color-grading engine.
//!
//! Supports `TITLE`, `DOMAIN_MIN`, `DOMAIN_MAX`, `LUT_1D_SIZE`, `LUT_3D_SIZE`,
//! `LUT_1D_INPUT_RANGE`, `LUT_3D_INPUT_RANGE`, tetrahedral (default) and trilinear 3D
//! interpolation, partial strength mixing, and native 8-bit, 16-bit, and 32-bit float images.

use std::{fs, path::PathBuf};

use image::DynamicImage;
use rayon::prelude::*;

use crate::{arg_parse_err::ArgParseErr, error::MagickError, image::Image, wm_err};

/// Maximum accepted 3D LUT grid dimension per axis (256^3 = 16.7M RGB triplets).
const MAX_LUT_3D_SIZE: usize = 256;
/// Maximum accepted 1D LUT table length.
const MAX_LUT_1D_SIZE: usize = 65_536;

/// 3D LUT interpolation algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LutInterpolation {
    /// 6-tetrahedron simplex interpolation (default; preserves neutral gray axis cleanly).
    #[default]
    Tetrahedral,
    /// Standard 8-corner trilinear interpolation.
    Trilinear,
}

impl LutInterpolation {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tetrahedral" | "tetra" => Ok(Self::Tetrahedral),
            "trilinear" | "linear" => Ok(Self::Trilinear),
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported LUT interpolation `{other}` (expected: tetrahedral, trilinear)"
            ))),
        }
    }
}

/// Configuration for `-lut`.
#[derive(Debug, Clone, PartialEq)]
pub struct LutConfig {
    pub path: PathBuf,
    /// Mix intensity in `[0.0, 1.0]` (`1.0` = full LUT output, `0.0` = original image).
    pub strength: f32,
    pub interpolation: LutInterpolation,
}

impl LutConfig {
    /// Parses `-lut <path.cube>[,strength=0..1|0..100%][,interp=tetrahedral|trilinear]`.
    ///
    /// Trailing known `key=value` options are peeled from the right so file paths containing
    /// commas remain intact.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "lut requires a `.cube` file path (e.g. `film.cube` or `film.cube,strength=0.75,interp=tetrahedral`)",
            ));
        }

        let mut remaining = trimmed;
        let mut strength = 1.0f32;
        let mut interpolation = LutInterpolation::Tetrahedral;

        // Peel trailing recognized `key=value` options from the right
        while let Some((prefix, tail)) = remaining.rsplit_once(',') {
            let Some((raw_key, raw_val)) = tail.trim().split_once('=') else {
                break;
            };
            let key = raw_key.trim().to_ascii_lowercase();
            let val = raw_val.trim();
            match key.as_str() {
                "strength" | "mix" | "intensity" | "amount" => {
                    strength = parse_strength(val)?;
                    remaining = prefix.trim();
                }
                "interp" | "interpolation" | "method" => {
                    interpolation = LutInterpolation::parse(val)?;
                    remaining = prefix.trim();
                }
                _ => break,
            }
        }

        if remaining.is_empty() {
            return Err(ArgParseErr::with_msg("lut requires a `.cube` file path"));
        }

        Ok(Self { path: PathBuf::from(remaining), strength, interpolation })
    }
}

fn parse_strength(val: &str) -> Result<f32, ArgParseErr> {
    let parsed = if let Some(pct) = val.strip_suffix('%') {
        let p = pct
            .trim()
            .parse::<f32>()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid lut strength `{val}`")))?;
        p / 100.0
    } else {
        val.parse::<f32>()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid lut strength `{val}`")))?
    };

    if !parsed.is_finite() || !(0.0..=1.0).contains(&parsed) {
        return Err(ArgParseErr::with_msg(
            "lut strength must be between 0.0 and 1.0 (or 0% and 100%)",
        ));
    }
    Ok(parsed)
}

#[derive(Debug, Clone)]
enum CubeTable {
    Lut1D { size: usize, entries: Vec<[f32; 3]> },
    Lut3D { size: usize, entries: Vec<[f32; 3]> },
}

/// Parsed Adobe `.cube` LUT ready for fast evaluation.
#[derive(Debug, Clone)]
pub(crate) struct CubeLut {
    #[allow(dead_code)]
    pub title: Option<String>,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    table: CubeTable,
}

impl CubeLut {
    /// Parses an Adobe `.cube` LUT from UTF-8 text.
    pub fn parse_str(text: &str) -> Result<Self, MagickError> {
        let mut title: Option<String> = None;
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [1.0f32; 3];
        let mut size_1d: Option<usize> = None;
        let mut size_3d: Option<usize> = None;
        let mut entries: Vec<[f32; 3]> = Vec::new();

        for (line_idx, raw_line) in text.lines().enumerate() {
            let line_num = line_idx + 1;
            // Strip comments starting with '#'
            let line = match raw_line.split_once('#') {
                Some((before, _)) => before.trim(),
                None => raw_line.trim(),
            };
            if line.is_empty() {
                continue;
            }

            let first_byte = line.as_bytes()[0];
            // Data lines start with a digit, sign, or decimal point
            if first_byte.is_ascii_digit() || matches!(first_byte, b'+' | b'-' | b'.') {
                let mut parts = line.split_whitespace();
                let r = parse_cube_f32(parts.next(), line_num, "R")?;
                let g = parse_cube_f32(parts.next(), line_num, "G")?;
                let b = parse_cube_f32(parts.next(), line_num, "B")?;
                if parts.next().is_some() {
                    return Err(wm_err!(
                        "invalid .cube data on line {line_num}: expected exactly 3 RGB values"
                    ));
                }
                entries.push([r, g, b]);
                continue;
            }

            // Keyword line
            let (keyword, rest) = match line.split_once(char::is_whitespace) {
                Some((k, r)) => (k.trim(), r.trim()),
                None => (line, ""),
            };

            match keyword.to_ascii_uppercase().as_str() {
                "TITLE" => {
                    let cleaned = rest.trim().trim_matches('"').to_string();
                    title = Some(cleaned);
                }
                "DOMAIN_MIN" => {
                    domain_min = parse_triple_f32(rest, line_num, "DOMAIN_MIN")?;
                }
                "DOMAIN_MAX" => {
                    domain_max = parse_triple_f32(rest, line_num, "DOMAIN_MAX")?;
                }
                "LUT_1D_INPUT_RANGE" | "LUT_3D_INPUT_RANGE" => {
                    let mut parts = rest.split_whitespace();
                    let lo = parse_cube_f32(parts.next(), line_num, "min")?;
                    let hi = parse_cube_f32(parts.next(), line_num, "max")?;
                    if parts.next().is_some() {
                        return Err(wm_err!(
                            "invalid {keyword} on line {line_num}: expected 2 values"
                        ));
                    }
                    domain_min = [lo, lo, lo];
                    domain_max = [hi, hi, hi];
                }
                "LUT_1D_SIZE" => {
                    let n = parse_cube_usize(rest, line_num, "LUT_1D_SIZE")?;
                    if !(2..=MAX_LUT_1D_SIZE).contains(&n) {
                        return Err(wm_err!(
                            "LUT_1D_SIZE {n} out of supported range [2, {MAX_LUT_1D_SIZE}]"
                        ));
                    }
                    if size_3d.is_some() {
                        return Err(wm_err!(
                            "combined 1D+3D tables in one .cube file are not supported"
                        ));
                    }
                    size_1d = Some(n);
                    entries.reserve(n);
                }
                "LUT_3D_SIZE" => {
                    let n = parse_cube_usize(rest, line_num, "LUT_3D_SIZE")?;
                    if !(2..=MAX_LUT_3D_SIZE).contains(&n) {
                        return Err(wm_err!(
                            "LUT_3D_SIZE {n} out of supported range [2, {MAX_LUT_3D_SIZE}]"
                        ));
                    }
                    if size_1d.is_some() {
                        return Err(wm_err!(
                            "combined 1D+3D tables in one .cube file are not supported"
                        ));
                    }
                    size_3d = Some(n);
                    entries.reserve(n * n * n);
                }
                other => {
                    return Err(wm_err!("unsupported .cube keyword `{other}` on line {line_num}"));
                }
            }
        }

        for c in 0..3 {
            if !domain_min[c].is_finite()
                || !domain_max[c].is_finite()
                || domain_min[c] >= domain_max[c]
            {
                return Err(wm_err!(
                    "invalid .cube domain: DOMAIN_MIN ({:?}) must be strictly less than DOMAIN_MAX ({:?})",
                    domain_min,
                    domain_max
                ));
            }
        }

        let table = match (size_1d, size_3d) {
            (Some(n), None) => {
                if entries.len() != n {
                    return Err(wm_err!(
                        ".cube 1D LUT expected {n} entries, found {}",
                        entries.len()
                    ));
                }
                CubeTable::Lut1D { size: n, entries }
            }
            (None, Some(n)) => {
                let expected = n * n * n;
                if entries.len() != expected {
                    return Err(wm_err!(
                        ".cube 3D LUT of size {n} expected {expected} entries, found {}",
                        entries.len()
                    ));
                }
                CubeTable::Lut3D { size: n, entries }
            }
            (None, None) => {
                return Err(wm_err!(
                    ".cube file is missing both LUT_1D_SIZE and LUT_3D_SIZE declarations"
                ));
            }
            (Some(_), Some(_)) => {
                return Err(wm_err!("combined 1D+3D tables in one .cube file are not supported"));
            }
        };

        Ok(Self { title, domain_min, domain_max, table })
    }

    /// Evaluates the LUT for a single `[r, g, b]` triplet.
    #[inline]
    pub fn evaluate(&self, rgb: [f32; 3], interp: LutInterpolation) -> [f32; 3] {
        let u = [
            ((rgb[0] - self.domain_min[0]) / (self.domain_max[0] - self.domain_min[0]))
                .clamp(0.0, 1.0),
            ((rgb[1] - self.domain_min[1]) / (self.domain_max[1] - self.domain_min[1]))
                .clamp(0.0, 1.0),
            ((rgb[2] - self.domain_min[2]) / (self.domain_max[2] - self.domain_min[2]))
                .clamp(0.0, 1.0),
        ];

        match &self.table {
            CubeTable::Lut1D { size, entries } => {
                let max_idx = (*size - 1) as f32;
                let mut out = [0.0f32; 3];
                for c in 0..3 {
                    let pos = u[c] * max_idx;
                    let i0 = (pos.floor() as usize).min(*size - 1);
                    let i1 = (i0 + 1).min(*size - 1);
                    let t = pos - (i0 as f32);
                    let v0 = entries[i0][c];
                    let v1 = entries[i1][c];
                    out[c] = v0 + t * (v1 - v0);
                }
                out
            }
            CubeTable::Lut3D { size, entries } => {
                let n = *size;
                let max_idx = (n - 1) as f32;

                let rx = u[0] * max_idx;
                let gx = u[1] * max_idx;
                let bx = u[2] * max_idx;

                let r0 = (rx.floor() as usize).min(n - 1);
                let g0 = (gx.floor() as usize).min(n - 1);
                let b0 = (bx.floor() as usize).min(n - 1);
                let r1 = (r0 + 1).min(n - 1);
                let g1 = (g0 + 1).min(n - 1);
                let b1 = (b0 + 1).min(n - 1);

                let dr = rx - (r0 as f32);
                let dg = gx - (g0 as f32);
                let db = bx - (b0 as f32);

                // Adobe .cube 3D layout: R varies fastest, then G, then B slowest.
                let at =
                    |r: usize, g: usize, b: usize| -> [f32; 3] { entries[(b * n + g) * n + r] };

                let c000 = at(r0, g0, b0);
                let c111 = at(r1, g1, b1);

                match interp {
                    LutInterpolation::Tetrahedral => {
                        // Partition the unit cube into 6 tetrahedra along the c000 -> c111 diagonal
                        if dr >= dg {
                            if dg >= db {
                                // dr >= dg >= db
                                let c100 = at(r1, g0, b0);
                                let c110 = at(r1, g1, b0);
                                tetra_combine(c000, c100, c110, c111, dr, dg, db)
                            } else if dr >= db {
                                // dr >= db > dg
                                let c100 = at(r1, g0, b0);
                                let c101 = at(r1, g0, b1);
                                tetra_combine(c000, c100, c101, c111, dr, db, dg)
                            } else {
                                // db > dr >= dg
                                let c001 = at(r0, g0, b1);
                                let c101 = at(r1, g0, b1);
                                tetra_combine(c000, c001, c101, c111, db, dr, dg)
                            }
                        } else if db > dg {
                            // db > dg > dr
                            let c001 = at(r0, g0, b1);
                            let c011 = at(r0, g1, b1);
                            tetra_combine(c000, c001, c011, c111, db, dg, dr)
                        } else if db > dr {
                            // dg >= db > dr
                            let c010 = at(r0, g1, b0);
                            let c011 = at(r0, g1, b1);
                            tetra_combine(c000, c010, c011, c111, dg, db, dr)
                        } else {
                            // dg > dr >= db
                            let c010 = at(r0, g1, b0);
                            let c110 = at(r1, g1, b0);
                            tetra_combine(c000, c010, c110, c111, dg, dr, db)
                        }
                    }
                    LutInterpolation::Trilinear => {
                        let c100 = at(r1, g0, b0);
                        let c010 = at(r0, g1, b0);
                        let c110 = at(r1, g1, b0);
                        let c001 = at(r0, g0, b1);
                        let c101 = at(r1, g0, b1);
                        let c011 = at(r0, g1, b1);

                        let c00 = lerp3(c000, c100, dr);
                        let c10 = lerp3(c010, c110, dr);
                        let c01 = lerp3(c001, c101, dr);
                        let c11 = lerp3(c011, c111, dr);

                        let c0 = lerp3(c00, c10, dg);
                        let c1 = lerp3(c01, c11, dg);
                        lerp3(c0, c1, db)
                    }
                }
            }
        }
    }
}

#[inline]
fn tetra_combine(
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
    v3: [f32; 3],
    w1: f32,
    w2: f32,
    w3: f32,
) -> [f32; 3] {
    [
        v0[0] + w1 * (v1[0] - v0[0]) + w2 * (v2[0] - v1[0]) + w3 * (v3[0] - v2[0]),
        v0[1] + w1 * (v1[1] - v0[1]) + w2 * (v2[1] - v1[1]) + w3 * (v3[1] - v2[1]),
        v0[2] + w1 * (v1[2] - v0[2]) + w2 * (v2[2] - v1[2]) + w3 * (v3[2] - v2[2]),
    ]
}

#[inline]
fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])]
}

fn parse_cube_f32(token: Option<&str>, line_num: usize, label: &str) -> Result<f32, MagickError> {
    let s = token.ok_or_else(|| wm_err!("missing {label} value on .cube line {line_num}"))?;
    let v = s
        .parse::<f32>()
        .map_err(|_| wm_err!("invalid float `{s}` for {label} on .cube line {line_num}"))?;
    if !v.is_finite() {
        return Err(wm_err!("non-finite float `{s}` for {label} on .cube line {line_num}"));
    }
    Ok(v)
}

fn parse_triple_f32(rest: &str, line_num: usize, keyword: &str) -> Result<[f32; 3], MagickError> {
    let mut parts = rest.split_whitespace();
    let r = parse_cube_f32(parts.next(), line_num, keyword)?;
    let g = parse_cube_f32(parts.next(), line_num, keyword)?;
    let b = parse_cube_f32(parts.next(), line_num, keyword)?;
    if parts.next().is_some() {
        return Err(wm_err!("invalid {keyword} on .cube line {line_num}: expected 3 values"));
    }
    Ok([r, g, b])
}

fn parse_cube_usize(rest: &str, line_num: usize, keyword: &str) -> Result<usize, MagickError> {
    let mut parts = rest.split_whitespace();
    let s = parts
        .next()
        .ok_or_else(|| wm_err!("missing integer value for {keyword} on .cube line {line_num}"))?;
    if parts.next().is_some() {
        return Err(wm_err!("unexpected trailing tokens for {keyword} on .cube line {line_num}"));
    }
    s.parse::<usize>()
        .map_err(|_| wm_err!("invalid integer `{s}` for {keyword} on .cube line {line_num}"))
}

/// Applies a `.cube` 1D or 3D LUT to `image`.
pub fn apply_lut(image: &mut Image, config: &LutConfig) -> Result<(), MagickError> {
    let text = fs::read_to_string(&config.path)
        .map_err(|e| wm_err!("failed to read .cube LUT `{}`: {e}", config.path.display()))?;
    let lut = CubeLut::parse_str(&text)?;
    apply_parsed_lut(image, &lut, config.strength, config.interpolation);
    Ok(())
}

pub(crate) fn apply_parsed_lut(
    image: &mut Image,
    lut: &CubeLut,
    strength: f32,
    interp: LutInterpolation,
) {
    if strength <= 0.0 {
        return;
    }

    // Promote grayscale images to RGB/RGBA so color-grading LUTs can apply full color transforms
    let promoted = match &image.pixels {
        DynamicImage::ImageLuma8(_) => Some(DynamicImage::ImageRgb8(image.pixels.to_rgb8())),
        DynamicImage::ImageLumaA8(_) => Some(DynamicImage::ImageRgba8(image.pixels.to_rgba8())),
        DynamicImage::ImageLuma16(_) => Some(DynamicImage::ImageRgb16(image.pixels.to_rgb16())),
        DynamicImage::ImageLumaA16(_) => Some(DynamicImage::ImageRgba16(image.pixels.to_rgba16())),
        _ => None,
    };
    if let Some(p) = promoted {
        image.pixels = p;
        image.set_color_type_from_pixels();
    }

    let mix = |orig: [f32; 3], mapped: [f32; 3]| -> [f32; 3] {
        if strength >= 1.0 { mapped } else { lerp3(orig, mapped, strength) }
    };

    match &mut image.pixels {
        DynamicImage::ImageRgb8(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let orig =
                    [f32::from(px[0]) / 255.0, f32::from(px[1]) / 255.0, f32::from(px[2]) / 255.0];
                let out = mix(orig, lut.evaluate(orig, interp));
                px[0] = (out[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                px[1] = (out[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                px[2] = (out[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            });
        }
        DynamicImage::ImageRgba8(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let orig =
                    [f32::from(px[0]) / 255.0, f32::from(px[1]) / 255.0, f32::from(px[2]) / 255.0];
                let out = mix(orig, lut.evaluate(orig, interp));
                px[0] = (out[0].clamp(0.0, 1.0) * 255.0).round() as u8;
                px[1] = (out[1].clamp(0.0, 1.0) * 255.0).round() as u8;
                px[2] = (out[2].clamp(0.0, 1.0) * 255.0).round() as u8;
            });
        }
        DynamicImage::ImageRgb16(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let orig = [
                    f32::from(px[0]) / 65535.0,
                    f32::from(px[1]) / 65535.0,
                    f32::from(px[2]) / 65535.0,
                ];
                let out = mix(orig, lut.evaluate(orig, interp));
                px[0] = (out[0].clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[1] = (out[1].clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[2] = (out[2].clamp(0.0, 1.0) * 65535.0).round() as u16;
            });
        }
        DynamicImage::ImageRgba16(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let orig = [
                    f32::from(px[0]) / 65535.0,
                    f32::from(px[1]) / 65535.0,
                    f32::from(px[2]) / 65535.0,
                ];
                let out = mix(orig, lut.evaluate(orig, interp));
                px[0] = (out[0].clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[1] = (out[1].clamp(0.0, 1.0) * 65535.0).round() as u16;
                px[2] = (out[2].clamp(0.0, 1.0) * 65535.0).round() as u16;
            });
        }
        DynamicImage::ImageRgb32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let orig = [px[0], px[1], px[2]];
                let out = mix(orig, lut.evaluate(orig, interp));
                px[0] = out[0];
                px[1] = out[1];
                px[2] = out[2];
            });
        }
        DynamicImage::ImageRgba32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let orig = [px[0], px[1], px[2]];
                let out = mix(orig, lut.evaluate(orig, interp));
                px[0] = out[0];
                px[1] = out[1];
                px[2] = out[2];
            });
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, Image, InputProperties};
    use image::{ImageBuffer, Rgb, RgbImage, Rgba};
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
    fn parses_lut_cli_args_including_commas_in_path() {
        let cfg = LutConfig::parse_arg("luts/film,v2.cube,strength=65%,interp=trilinear").unwrap();
        assert_eq!(cfg.path, PathBuf::from("luts/film,v2.cube"));
        assert!((cfg.strength - 0.65).abs() < 1e-6);
        assert_eq!(cfg.interpolation, LutInterpolation::Trilinear);

        let cfg2 = LutConfig::parse_arg("grade.cube").unwrap();
        assert_eq!(cfg2.path, PathBuf::from("grade.cube"));
        assert!((cfg2.strength - 1.0).abs() < 1e-6);
        assert_eq!(cfg2.interpolation, LutInterpolation::Tetrahedral);
    }

    #[test]
    fn cube_3d_identity_and_channel_swap_both_interpolations() {
        // 2x2x2 3D LUT swapping R and B channels (Adobe .cube order: R fastest, G middle, B slowest)
        let cube = "\
# Channel swap R <-> B
TITLE \"SwapRB\"
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0
LUT_3D_SIZE 2
0.0 0.0 0.0
0.0 0.0 1.0
0.0 1.0 0.0
0.0 1.0 1.0
1.0 0.0 0.0
1.0 0.0 1.0
1.0 1.0 0.0
1.0 1.0 1.0
";
        let lut = CubeLut::parse_str(cube).unwrap();
        assert_eq!(lut.title.as_deref(), Some("SwapRB"));

        // Verify tetrahedral & trilinear agree on affine transform across all 6 simplex regions
        let samples = [
            [0.8, 0.5, 0.2], // dr >= dg >= db
            [0.8, 0.2, 0.5], // dr >= db > dg
            [0.5, 0.2, 0.8], // db > dr >= dg
            [0.5, 0.8, 0.2], // dg > dr >= db
            [0.2, 0.8, 0.5], // dg >= db > dr
            [0.2, 0.5, 0.8], // db > dg > dr
        ];
        for rgb in samples {
            for interp in [LutInterpolation::Tetrahedral, LutInterpolation::Trilinear] {
                let out = lut.evaluate(rgb, interp);
                assert!((out[0] - rgb[2]).abs() < 1e-5, "{interp:?} {rgb:?} -> {out:?}");
                assert!((out[1] - rgb[1]).abs() < 1e-5, "{interp:?} {rgb:?} -> {out:?}");
                assert!((out[2] - rgb[0]).abs() < 1e-5, "{interp:?} {rgb:?} -> {out:?}");
            }
        }
    }

    #[test]
    fn cube_1d_lut_and_strength_mixing_preserve_16bit_and_alpha() {
        // 1D LUT that inverts all channels
        let cube_1d = "\
LUT_1D_SIZE 2
1.0 1.0 1.0
0.0 0.0 0.0
";
        let lut = CubeLut::parse_str(cube_1d).unwrap();

        let buf: ImageBuffer<Rgba<u16>, Vec<u16>> =
            ImageBuffer::from_pixel(4, 4, Rgba([65535, 0, 32768, 12345]));
        let mut img = test_image(DynamicImage::ImageRgba16(buf));
        apply_parsed_lut(&mut img, &lut, 1.0, LutInterpolation::Tetrahedral);

        let rgba16 = img.pixels.as_rgba16().expect("RGBA16 must stay RGBA16");
        let px = rgba16.get_pixel(0, 0);
        assert_eq!(px[0], 0);
        assert_eq!(px[1], 65535);
        assert!(px[2].abs_diff(32767) <= 1);
        assert_eq!(px[3], 12345, "alpha must be preserved untouched");

        // 50% strength on R=0 -> should become mid-gray ~128
        let mut img8 =
            test_image(DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 2, Rgb([0, 0, 0]))));
        apply_parsed_lut(&mut img8, &lut, 0.5, LutInterpolation::Tetrahedral);
        let p8 = img8.pixels.as_rgb8().unwrap().get_pixel(0, 0);
        assert!(p8[0].abs_diff(128) <= 1);
    }
}
