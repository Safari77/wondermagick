//! Shared pixel-format and precision helpers for 8-bit, 16-bit, and 32-bit float images.

use image::{DynamicImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, Rgba, Rgba32FImage};
use oklab::{Oklab, Rgb as OkRgb, oklab_to_srgb_f32, srgb_f32_to_oklab};
use rayon::prelude::*;

use crate::image::Image;

/// Numeric precision tier of a [`DynamicImage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum BitPrecision {
    U8,
    U16,
    F32,
}

impl BitPrecision {
    #[inline]
    pub(crate) fn of(pixels: &DynamicImage) -> Self {
        match pixels {
            DynamicImage::ImageLuma16(_)
            | DynamicImage::ImageLumaA16(_)
            | DynamicImage::ImageRgb16(_)
            | DynamicImage::ImageRgba16(_) => Self::U16,
            DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_) => Self::F32,
            _ => Self::U8,
        }
    }

    #[inline]
    pub(crate) fn max_of<'a>(images: impl IntoIterator<Item = &'a Image>) -> Self {
        images.into_iter().map(|img| Self::of(&img.pixels)).max().unwrap_or(Self::U8)
    }
}

#[inline]
pub(crate) fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[inline]
pub(crate) fn f32_to_u16(v: f32) -> u16 {
    (v.clamp(0.0, 1.0) * 65535.0).round() as u16
}

/// Decodes a single sRGB channel in `[0, 1]` to linear light `[0, 1]`.
#[inline]
pub(crate) fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// Encodes a single linear-light channel in `[0, 1]` to sRGB `[0, 1]`.
#[inline]
pub(crate) fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

#[inline]
pub(crate) fn srgb_to_oklab_f32(rgb: [f32; 3]) -> Oklab {
    srgb_f32_to_oklab(OkRgb::new(
        rgb[0].clamp(0.0, 1.0),
        rgb[1].clamp(0.0, 1.0),
        rgb[2].clamp(0.0, 1.0),
    ))
}

#[inline]
pub(crate) fn oklab_to_srgb_arr(lab: Oklab) -> [f32; 3] {
    let rgb = oklab_to_srgb_f32(lab);
    [rgb.r.clamp(0.0, 1.0), rgb.g.clamp(0.0, 1.0), rgb.b.clamp(0.0, 1.0)]
}

/// Converts an Oklab color to sRGB `[0, 1]^3`, bisecting chroma at constant `(L, h)` if out of
/// gamut so lightness and hue are preserved without channel-clipping shifts.
#[inline]
pub(crate) fn oklab_to_srgb_gamut_mapped(lab: Oklab) -> [f32; 3] {
    const GAMUT_EPS: f32 = 1e-5;

    let l = lab.l.clamp(0.0, 1.0);
    if l <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    if l >= 1.0 {
        return [1.0, 1.0, 1.0];
    }

    let lin = oklab::oklab_to_linear_srgb(Oklab { l, a: lab.a, b: lab.b });
    let in_gamut_fast = lin.r >= -GAMUT_EPS
        && lin.r <= 1.0 + GAMUT_EPS
        && lin.g >= -GAMUT_EPS
        && lin.g <= 1.0 + GAMUT_EPS
        && lin.b >= -GAMUT_EPS
        && lin.b <= 1.0 + GAMUT_EPS;

    let mapped = if in_gamut_fast {
        lin
    } else {
        let mut lo = 0.0f32;
        let mut hi = 1.0f32;
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            let probe = oklab::oklab_to_linear_srgb(Oklab { l, a: lab.a * mid, b: lab.b * mid });
            if (0.0..=1.0).contains(&probe.r)
                && (0.0..=1.0).contains(&probe.g)
                && (0.0..=1.0).contains(&probe.b)
            {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        oklab::oklab_to_linear_srgb(Oklab { l, a: lab.a * lo, b: lab.b * lo })
    };

    [linear_to_srgb(mapped.r), linear_to_srgb(mapped.g), linear_to_srgb(mapped.b)]
}

/// Applies a per-pixel normalized `[0, 1]` RGB transform in parallel, preserving native bit depth
/// (8-bit, 16-bit, 32-bit float) and alpha channels.
///
/// Grayscale images are passed as `[y, y, y]` and written back using Rec. 709 luma of the result.
pub(crate) fn map_rgb_pixels_f32<F>(image: &mut Image, f: F)
where
    F: Fn([f32; 3]) -> [f32; 3] + Sync,
{
    let luma_of = |rgb: [f32; 3]| -> f32 { 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] };

    match &mut image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            buf.as_mut().par_iter_mut().for_each(|v| {
                let y = f32::from(*v) / 255.0;
                *v = f32_to_u8(luma_of(f([y, y, y])));
            });
        }
        DynamicImage::ImageLumaA8(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                let y = f32::from(px[0]) / 255.0;
                px[0] = f32_to_u8(luma_of(f([y, y, y])));
            });
        }
        DynamicImage::ImageRgb8(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let out = f([
                    f32::from(px[0]) / 255.0,
                    f32::from(px[1]) / 255.0,
                    f32::from(px[2]) / 255.0,
                ]);
                px[0] = f32_to_u8(out[0]);
                px[1] = f32_to_u8(out[1]);
                px[2] = f32_to_u8(out[2]);
            });
        }
        DynamicImage::ImageRgba8(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let out = f([
                    f32::from(px[0]) / 255.0,
                    f32::from(px[1]) / 255.0,
                    f32::from(px[2]) / 255.0,
                ]);
                px[0] = f32_to_u8(out[0]);
                px[1] = f32_to_u8(out[1]);
                px[2] = f32_to_u8(out[2]);
            });
        }
        DynamicImage::ImageLuma16(buf) => {
            buf.as_mut().par_iter_mut().for_each(|v| {
                let y = f32::from(*v) / 65535.0;
                *v = f32_to_u16(luma_of(f([y, y, y])));
            });
        }
        DynamicImage::ImageLumaA16(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                let y = f32::from(px[0]) / 65535.0;
                px[0] = f32_to_u16(luma_of(f([y, y, y])));
            });
        }
        DynamicImage::ImageRgb16(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let out = f([
                    f32::from(px[0]) / 65535.0,
                    f32::from(px[1]) / 65535.0,
                    f32::from(px[2]) / 65535.0,
                ]);
                px[0] = f32_to_u16(out[0]);
                px[1] = f32_to_u16(out[1]);
                px[2] = f32_to_u16(out[2]);
            });
        }
        DynamicImage::ImageRgba16(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let out = f([
                    f32::from(px[0]) / 65535.0,
                    f32::from(px[1]) / 65535.0,
                    f32::from(px[2]) / 65535.0,
                ]);
                px[0] = f32_to_u16(out[0]);
                px[1] = f32_to_u16(out[1]);
                px[2] = f32_to_u16(out[2]);
            });
        }
        DynamicImage::ImageRgb32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let out = f([px[0], px[1], px[2]]);
                px[0] = out[0].clamp(0.0, 1.0);
                px[1] = out[1].clamp(0.0, 1.0);
                px[2] = out[2].clamp(0.0, 1.0);
            });
        }
        DynamicImage::ImageRgba32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let out = f([px[0], px[1], px[2]]);
                px[0] = out[0].clamp(0.0, 1.0);
                px[1] = out[1].clamp(0.0, 1.0);
                px[2] = out[2].clamp(0.0, 1.0);
            });
        }
        _ => {
            let mut rgba = image.pixels.to_rgba16();
            rgba.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let out = f([
                    f32::from(px[0]) / 65535.0,
                    f32::from(px[1]) / 65535.0,
                    f32::from(px[2]) / 65535.0,
                ]);
                px[0] = f32_to_u16(out[0]);
                px[1] = f32_to_u16(out[1]);
                px[2] = f32_to_u16(out[2]);
            });
            image.pixels = DynamicImage::ImageRgba16(rgba);
            image.set_color_type_from_pixels();
        }
    }
}

/// Extracts normalized `[0, 1]` interleaved `[r, g, b]` pixels from any [`DynamicImage`] at full
/// precision. Grayscale images expand to `[y, y, y]`.
pub(crate) fn extract_rgb_f32(pixels: &DynamicImage) -> Vec<[f32; 3]> {
    match pixels {
        DynamicImage::ImageLuma8(buf) => {
            buf.as_raw().par_iter().map(|&v| [f32::from(v) / 255.0; 3]).collect()
        }
        DynamicImage::ImageLumaA8(buf) => {
            buf.as_raw().par_chunks_exact(2).map(|px| [f32::from(px[0]) / 255.0; 3]).collect()
        }
        DynamicImage::ImageRgb8(buf) => buf
            .as_raw()
            .par_chunks_exact(3)
            .map(|px| {
                [f32::from(px[0]) / 255.0, f32::from(px[1]) / 255.0, f32::from(px[2]) / 255.0]
            })
            .collect(),
        DynamicImage::ImageRgba8(buf) => buf
            .as_raw()
            .par_chunks_exact(4)
            .map(|px| {
                [f32::from(px[0]) / 255.0, f32::from(px[1]) / 255.0, f32::from(px[2]) / 255.0]
            })
            .collect(),
        DynamicImage::ImageLuma16(buf) => {
            buf.as_raw().par_iter().map(|&v| [f32::from(v) / 65535.0; 3]).collect()
        }
        DynamicImage::ImageLumaA16(buf) => {
            buf.as_raw().par_chunks_exact(2).map(|px| [f32::from(px[0]) / 65535.0; 3]).collect()
        }
        DynamicImage::ImageRgb16(buf) => buf
            .as_raw()
            .par_chunks_exact(3)
            .map(|px| {
                [f32::from(px[0]) / 65535.0, f32::from(px[1]) / 65535.0, f32::from(px[2]) / 65535.0]
            })
            .collect(),
        DynamicImage::ImageRgba16(buf) => buf
            .as_raw()
            .par_chunks_exact(4)
            .map(|px| {
                [f32::from(px[0]) / 65535.0, f32::from(px[1]) / 65535.0, f32::from(px[2]) / 65535.0]
            })
            .collect(),
        DynamicImage::ImageRgb32F(buf) => {
            buf.as_raw().par_chunks_exact(3).map(|px| [px[0], px[1], px[2]]).collect()
        }
        DynamicImage::ImageRgba32F(buf) => {
            buf.as_raw().par_chunks_exact(4).map(|px| [px[0], px[1], px[2]]).collect()
        }
        _ => pixels
            .to_rgb16()
            .as_raw()
            .par_chunks_exact(3)
            .map(|px| {
                [f32::from(px[0]) / 65535.0, f32::from(px[1]) / 65535.0, f32::from(px[2]) / 65535.0]
            })
            .collect(),
    }
}

/// Writes modified normalized `[0, 1]` `[r, g, b]` pixels back into `image.pixels`, preserving
/// exact native bit depth, alpha channel, and grayscale-vs-RGB representation.
pub(crate) fn write_rgb_f32(image: &mut Image, rgb: &[[f32; 3]]) {
    let luma_of = |c: [f32; 3]| -> f32 { 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] };

    match &mut image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            buf.as_mut().par_iter_mut().zip(rgb.par_iter()).for_each(|(v, &c)| {
                *v = f32_to_u8(luma_of(c));
            });
        }
        DynamicImage::ImageLumaA8(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).zip(rgb.par_iter()).for_each(|(px, &c)| {
                px[0] = f32_to_u8(luma_of(c));
            });
        }
        DynamicImage::ImageRgb8(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).zip(rgb.par_iter()).for_each(|(px, &c)| {
                px[0] = f32_to_u8(c[0]);
                px[1] = f32_to_u8(c[1]);
                px[2] = f32_to_u8(c[2]);
            });
        }
        DynamicImage::ImageRgba8(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).zip(rgb.par_iter()).for_each(|(px, &c)| {
                px[0] = f32_to_u8(c[0]);
                px[1] = f32_to_u8(c[1]);
                px[2] = f32_to_u8(c[2]);
            });
        }
        DynamicImage::ImageLuma16(buf) => {
            buf.as_mut().par_iter_mut().zip(rgb.par_iter()).for_each(|(v, &c)| {
                *v = f32_to_u16(luma_of(c));
            });
        }
        DynamicImage::ImageLumaA16(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).zip(rgb.par_iter()).for_each(|(px, &c)| {
                px[0] = f32_to_u16(luma_of(c));
            });
        }
        DynamicImage::ImageRgb16(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).zip(rgb.par_iter()).for_each(|(px, &c)| {
                px[0] = f32_to_u16(c[0]);
                px[1] = f32_to_u16(c[1]);
                px[2] = f32_to_u16(c[2]);
            });
        }
        DynamicImage::ImageRgba16(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).zip(rgb.par_iter()).for_each(|(px, &c)| {
                px[0] = f32_to_u16(c[0]);
                px[1] = f32_to_u16(c[1]);
                px[2] = f32_to_u16(c[2]);
            });
        }
        DynamicImage::ImageRgb32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).zip(rgb.par_iter()).for_each(|(px, &c)| {
                px[0] = c[0].clamp(0.0, 1.0);
                px[1] = c[1].clamp(0.0, 1.0);
                px[2] = c[2].clamp(0.0, 1.0);
            });
        }
        DynamicImage::ImageRgba32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).zip(rgb.par_iter()).for_each(|(px, &c)| {
                px[0] = c[0].clamp(0.0, 1.0);
                px[1] = c[1].clamp(0.0, 1.0);
                px[2] = c[2].clamp(0.0, 1.0);
            });
        }
        _ => {
            let (w, h) = (image.pixels.width(), image.pixels.height());
            let mut raw = vec![0u16; rgb.len() * 3];
            raw.par_chunks_exact_mut(3).zip(rgb.par_iter()).for_each(|(px, &c)| {
                px[0] = f32_to_u16(c[0]);
                px[1] = f32_to_u16(c[1]);
                px[2] = f32_to_u16(c[2]);
            });
            if let Some(buf) = ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(w, h, raw) {
                image.pixels = DynamicImage::ImageRgb16(buf);
                image.set_color_type_from_pixels();
            }
        }
    }
}

/// Promotes a grayscale image to RGB at its native bit depth if an operation introduces color
/// (e.g. color grading / white balance), preserving alpha.
pub(crate) fn ensure_rgb_preserving_depth(image: &mut Image) {
    let next = match &image.pixels {
        DynamicImage::ImageLuma8(_) => Some(DynamicImage::ImageRgb8(image.pixels.to_rgb8())),
        DynamicImage::ImageLumaA8(_) => Some(DynamicImage::ImageRgba8(image.pixels.to_rgba8())),
        DynamicImage::ImageLuma16(_) => Some(DynamicImage::ImageRgb16(image.pixels.to_rgb16())),
        DynamicImage::ImageLumaA16(_) => Some(DynamicImage::ImageRgba16(image.pixels.to_rgba16())),
        _ => None,
    };
    if let Some(p) = next {
        image.pixels = p;
        image.set_color_type_from_pixels();
    }
}

/// Converts any [`DynamicImage`] to normalized `f32` RGBA pixels (`width * height * 4`).
pub(crate) fn to_rgba_f32_raw(pixels: &DynamicImage) -> Vec<f32> {
    match pixels {
        DynamicImage::ImageLuma8(buf) => buf
            .as_raw()
            .par_iter()
            .flat_map_iter(|&v| {
                let y = f32::from(v) / 255.0;
                [y, y, y, 1.0]
            })
            .collect(),
        DynamicImage::ImageLumaA8(buf) => buf
            .as_raw()
            .par_chunks_exact(2)
            .flat_map_iter(|px| {
                let y = f32::from(px[0]) / 255.0;
                [y, y, y, f32::from(px[1]) / 255.0]
            })
            .collect(),
        DynamicImage::ImageRgb8(buf) => buf
            .as_raw()
            .par_chunks_exact(3)
            .flat_map_iter(|px| {
                [f32::from(px[0]) / 255.0, f32::from(px[1]) / 255.0, f32::from(px[2]) / 255.0, 1.0]
            })
            .collect(),
        DynamicImage::ImageRgba8(buf) => {
            buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect()
        }
        DynamicImage::ImageLuma16(buf) => buf
            .as_raw()
            .par_iter()
            .flat_map_iter(|&v| {
                let y = f32::from(v) / 65535.0;
                [y, y, y, 1.0]
            })
            .collect(),
        DynamicImage::ImageLumaA16(buf) => buf
            .as_raw()
            .par_chunks_exact(2)
            .flat_map_iter(|px| {
                let y = f32::from(px[0]) / 65535.0;
                [y, y, y, f32::from(px[1]) / 65535.0]
            })
            .collect(),
        DynamicImage::ImageRgb16(buf) => buf
            .as_raw()
            .par_chunks_exact(3)
            .flat_map_iter(|px| {
                [
                    f32::from(px[0]) / 65535.0,
                    f32::from(px[1]) / 65535.0,
                    f32::from(px[2]) / 65535.0,
                    1.0,
                ]
            })
            .collect(),
        DynamicImage::ImageRgba16(buf) => {
            buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect()
        }
        DynamicImage::ImageRgb32F(buf) => buf
            .as_raw()
            .par_chunks_exact(3)
            .flat_map_iter(|px| [px[0], px[1], px[2], 1.0])
            .collect(),
        DynamicImage::ImageRgba32F(buf) => buf.as_raw().clone(),
        _ => pixels.to_rgba16().as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect(),
    }
}

/// Builds a [`DynamicImage`] from normalized `f32` RGBA data at the requested [`BitPrecision`],
/// optionally stripping the alpha channel when `strip_alpha` is `true`.
pub(crate) fn from_rgba_f32_raw(
    raw: &[f32],
    width: u32,
    height: u32,
    precision: BitPrecision,
    strip_alpha: bool,
) -> Option<DynamicImage> {
    match (precision, strip_alpha) {
        (BitPrecision::U8, true) => {
            let out: Vec<u8> = raw
                .par_chunks_exact(4)
                .flat_map_iter(|px| [f32_to_u8(px[0]), f32_to_u8(px[1]), f32_to_u8(px[2])])
                .collect();
            ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(width, height, out)
                .map(DynamicImage::ImageRgb8)
        }
        (BitPrecision::U8, false) => {
            let out: Vec<u8> = raw.par_iter().map(|&v| f32_to_u8(v)).collect();
            ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width, height, out)
                .map(DynamicImage::ImageRgba8)
        }
        (BitPrecision::U16, true) => {
            let out: Vec<u16> = raw
                .par_chunks_exact(4)
                .flat_map_iter(|px| [f32_to_u16(px[0]), f32_to_u16(px[1]), f32_to_u16(px[2])])
                .collect();
            ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width, height, out)
                .map(DynamicImage::ImageRgb16)
        }
        (BitPrecision::U16, false) => {
            let out: Vec<u16> = raw.par_iter().map(|&v| f32_to_u16(v)).collect();
            ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(width, height, out)
                .map(DynamicImage::ImageRgba16)
        }
        (BitPrecision::F32, true) => {
            let out: Vec<f32> = raw
                .par_chunks_exact(4)
                .flat_map_iter(|px| {
                    [px[0].clamp(0.0, 1.0), px[1].clamp(0.0, 1.0), px[2].clamp(0.0, 1.0)]
                })
                .collect();
            Rgb32FImage::from_raw(width, height, out).map(DynamicImage::ImageRgb32F)
        }
        (BitPrecision::F32, false) => {
            let out: Vec<f32> = raw.par_iter().map(|&v| v.clamp(0.0, 1.0)).collect();
            Rgba32FImage::from_raw(width, height, out).map(DynamicImage::ImageRgba32F)
        }
    }
}

/// Converts a grayscale plane `[0, 1]` into a [`DynamicImage`] matching the precision/alpha
/// structure of `template` (preserving 16-bit for U16/F32 inputs and alpha when present).
pub(crate) fn luma_f32_matching(plane: &[f32], template: &DynamicImage) -> Option<DynamicImage> {
    let (w, h) = (template.width(), template.height());
    match template {
        DynamicImage::ImageLumaA8(buf) => {
            let raw: Vec<u8> = plane
                .par_iter()
                .zip(buf.as_raw().par_chunks_exact(2))
                .flat_map_iter(|(&y, px)| [f32_to_u8(y), px[1]])
                .collect();
            ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(w, h, raw).map(DynamicImage::ImageLumaA8)
        }
        DynamicImage::ImageRgba8(buf) => {
            let raw: Vec<u8> = plane
                .par_iter()
                .zip(buf.as_raw().par_chunks_exact(4))
                .flat_map_iter(|(&y, px)| [f32_to_u8(y), px[3]])
                .collect();
            ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(w, h, raw).map(DynamicImage::ImageLumaA8)
        }
        DynamicImage::ImageLuma16(_)
        | DynamicImage::ImageRgb16(_)
        | DynamicImage::ImageRgb32F(_) => {
            let raw: Vec<u16> = plane.par_iter().map(|&y| f32_to_u16(y)).collect();
            ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(w, h, raw).map(DynamicImage::ImageLuma16)
        }
        DynamicImage::ImageLumaA16(buf) => {
            let raw: Vec<u16> = plane
                .par_iter()
                .zip(buf.as_raw().par_chunks_exact(2))
                .flat_map_iter(|(&y, px)| [f32_to_u16(y), px[1]])
                .collect();
            ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(w, h, raw).map(DynamicImage::ImageLumaA16)
        }
        DynamicImage::ImageRgba16(buf) => {
            let raw: Vec<u16> = plane
                .par_iter()
                .zip(buf.as_raw().par_chunks_exact(4))
                .flat_map_iter(|(&y, px)| [f32_to_u16(y), px[3]])
                .collect();
            ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(w, h, raw).map(DynamicImage::ImageLumaA16)
        }
        DynamicImage::ImageRgba32F(buf) => {
            let raw: Vec<u16> = plane
                .par_iter()
                .zip(buf.as_raw().par_chunks_exact(4))
                .flat_map_iter(|(&y, px)| [f32_to_u16(y), f32_to_u16(px[3])])
                .collect();
            ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(w, h, raw).map(DynamicImage::ImageLumaA16)
        }
        _ => {
            let raw: Vec<u8> = plane.par_iter().map(|&y| f32_to_u8(y)).collect();
            ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(w, h, raw).map(DynamicImage::ImageLuma8)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arg_parsers::{BlurGeometry, Color, Gravity, GrayscaleMethod, UnsharpenGeometry},
        image::{FrameMeta, Image, InputProperties},
        operations::{
            AlphaConfig, AlphaMethod, AppendConfig, AppendDirection, Bm3dConfig, Bm3dDebConfig,
            ComposeMethod, CompositeConfig, DespeckleConfig, FxConfig, MontageConfig,
            MorphologyConfig, NormalizeBackgroundConfig, alpha, animation, blur, bm3d, bm3d_deb,
            combine, composite, contrast, despeckle, fx, grayscale, morphology,
            normalize_background, stitch, unsharpen,
        },
    };
    use image::{ExtendedColorType, ImageBuffer, Luma, Rgb, Rgba};

    fn make_img(pixels: DynamicImage) -> Image {
        let color_type = ExtendedColorType::from(pixels.color());
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels,
            properties: InputProperties { filename: "test16.png".into(), color_type },
            animation: FrameMeta::default(),
        }
    }

    fn rgb16_gradient(w: u32, h: u32) -> Image {
        let mut buf = ImageBuffer::<Rgb<u16>, Vec<u16>>::new(w, h);
        for (x, y, px) in buf.enumerate_pixels_mut() {
            // Non-multiples of 257 so 16-bit precision loss is detectable
            let r = (x * 1023 + y * 137 + 17) as u16;
            let g = (y * 1231 + x * 89 + 41) as u16;
            let b = ((x + y) * 773 + 99) as u16;
            *px = Rgb([r, g, b]);
        }
        make_img(DynamicImage::ImageRgb16(buf))
    }

    fn rgba16_solid(w: u32, h: u32, px: [u16; 4]) -> Image {
        make_img(DynamicImage::ImageRgba16(ImageBuffer::from_pixel(w, h, Rgba(px))))
    }

    fn luma16_gradient(w: u32, h: u32) -> Image {
        let mut buf = ImageBuffer::<Luma<u16>, Vec<u16>>::new(w, h);
        for (x, y, px) in buf.enumerate_pixels_mut() {
            *px = Luma([(x * 911 + y * 577 + 123) as u16]);
        }
        make_img(DynamicImage::ImageLuma16(buf))
    }

    #[test]
    fn blur_and_unsharpen_preserve_16bit_and_alpha() {
        let mut img = rgb16_gradient(16, 16);
        let blur_geom = BlurGeometry::try_from(std::ffi::OsStr::new("0x1.5")).unwrap();
        blur::blur(&mut img, &blur_geom).unwrap();
        assert!(img.pixels.as_rgb16().is_some());

        let gblur_geom = BlurGeometry::try_from(std::ffi::OsStr::new("0x1.2")).unwrap();
        blur::gaussian_blur(&mut img, &gblur_geom).unwrap();
        assert!(img.pixels.as_rgb16().is_some());

        let unsharp_geom = UnsharpenGeometry::try_from(std::ffi::OsStr::new("0x1.0+1+0")).unwrap();
        unsharpen::unsharpen(&mut img, &unsharp_geom).unwrap();
        assert!(img.pixels.as_rgb16().is_some());

        let mut rgba = rgba16_solid(8, 8, [40000, 20000, 10000, 32768]);
        let rgba_blur = BlurGeometry::try_from(std::ffi::OsStr::new("0x1.0")).unwrap();
        blur::gaussian_blur(&mut rgba, &rgba_blur).unwrap();
        let out = rgba.pixels.as_rgba16().expect("Rgba16 should remain Rgba16");
        assert_eq!(out.get_pixel(4, 4)[3], 32768);
    }

    #[test]
    fn grayscale_methods_preserve_16bit_depth_and_update_color_type() {
        for method in [
            GrayscaleMethod::Rec709Luma,
            GrayscaleMethod::OklabLuminance,
            GrayscaleMethod::Rec601Luma,
            GrayscaleMethod::Average,
            GrayscaleMethod::Mean,
            GrayscaleMethod::Lightness,
        ] {
            let mut img = rgb16_gradient(8, 8);
            grayscale::grayscale(&mut img, &method).unwrap();
            assert!(img.pixels.as_luma16().is_some(), "{method:?} must output Luma16");
            assert_eq!(img.properties.color_type, ExtendedColorType::L16);

            let mut img_a = rgba16_solid(8, 8, [50000, 30000, 10000, 44444]);
            grayscale::grayscale(&mut img_a, &method).unwrap();
            let out = img_a.pixels.as_luma_alpha16().expect("Rgba16 must output LumaA16");
            assert_eq!(out.get_pixel(0, 0)[1], 44444);
            assert_eq!(img_a.properties.color_type, ExtendedColorType::La16);
        }
    }

    #[test]
    fn bm3d_and_bm3d_deb_preserve_16bit_and_alpha() {
        let mut img = rgba16_solid(16, 16, [30000, 40000, 50000, 45678]);
        bm3d::bm3d(&mut img, &Bm3dConfig::parse_arg("luma=0.01,chroma=0.01,quality=1").unwrap())
            .unwrap();
        let out = img.pixels.as_rgba16().expect("bm3d must preserve Rgba16");
        assert_eq!(out.get_pixel(8, 8)[3], 45678);

        let mut gat_img = rgba16_solid(16, 16, [30000, 40000, 50000, 45678]);
        bm3d::bm3d(&mut gat_img, &Bm3dConfig::parse_arg("gat,quality=1").unwrap()).unwrap();
        let gat_out = gat_img.pixels.as_rgba16().expect("bm3d GAT must preserve Rgba16");
        assert_eq!(gat_out.get_pixel(8, 8)[3], 45678);

        let mut g16 = luma16_gradient(16, 16);
        bm3d_deb::bm3d_deb(&mut g16, &Bm3dDebConfig::parse_arg("0.01,4,2,8,8,gauss:0.8").unwrap())
            .unwrap();
        assert!(g16.pixels.as_luma16().is_some(), "bm3d_deb must preserve Luma16");
    }

    #[test]
    fn composite_flatten_stitch_and_animation_preserve_16bit() {
        let dst = rgba16_solid(8, 8, [10000, 20000, 30000, u16::MAX]);
        let src = rgba16_solid(4, 4, [50000, 40000, 10000, 32768]);
        let mut seq = vec![dst.clone(), src.clone()];
        composite::composite(
            &mut seq,
            &CompositeConfig {
                method: ComposeMethod::Over,
                gravity: Gravity::Center,
                geometry: None,
                dissolve: None,
            },
        )
        .unwrap();
        assert!(seq[0].pixels.as_rgba16().is_some(), "composite must preserve Rgba16");

        let mut flat_seq = vec![dst.clone(), src.clone()];
        composite::flatten(&mut flat_seq, Color::WHITE, ComposeMethod::Over).unwrap();
        assert!(flat_seq[0].pixels.as_rgb16().is_some(), "opaque flatten must output Rgb16");

        let mut app_seq = vec![rgb16_gradient(4, 4), rgb16_gradient(4, 4)];
        stitch::append(
            &mut app_seq,
            &AppendConfig {
                direction: AppendDirection::Horizontal,
                spacing: 0,
                gravity: Gravity::NorthWest,
                background: Color::WHITE,
            },
        )
        .unwrap();
        assert!(app_seq[0].pixels.as_rgb16().is_some(), "append must preserve Rgb16");

        let mut mont_seq = vec![rgb16_gradient(4, 4), rgb16_gradient(4, 4)];
        stitch::montage(
            &mut mont_seq,
            &MontageConfig::parse_arg("tile=2x1,spacing=2", Gravity::Center, Color::BLACK).unwrap(),
        )
        .unwrap();
        assert!(mont_seq[0].pixels.as_rgb16().is_some(), "montage must preserve Rgb16");

        // Two 16-bit frames differing ONLY in the low byte must NOT be treated as duplicates!
        let f1 = rgba16_solid(4, 4, [32000, 32000, 32000, u16::MAX]);
        let f2 = rgba16_solid(4, 4, [32010, 32000, 32000, u16::MAX]);
        let mut anim = vec![f1, f2];
        animation::remove_dups(&mut anim).unwrap();
        assert_eq!(anim.len(), 2, "distinct 16-bit frames must not be deduplicated");
        animation::coalesce(&mut anim).unwrap();
        assert!(anim[0].pixels.as_rgba16().is_some());
    }

    #[test]
    fn despeckle_fx_normalize_alpha_shape_contrast_morphology_and_combine_preserve_16bit() {
        let mut d_img = rgb16_gradient(8, 8);
        despeckle::despeckle(&mut d_img, &DespeckleConfig { kernel_size: 3 }).unwrap();
        assert!(d_img.pixels.as_rgb16().is_some());

        let mut fx_img = rgb16_gradient(4, 4);
        fx::fx(&mut fx_img, &FxConfig::parse_arg("le,50,50,50,0,0,0").unwrap()).unwrap();
        assert!(fx_img.pixels.as_rgb16().is_some());

        let mut nb_img = luma16_gradient(16, 16);
        normalize_background::normalize_background(
            &mut nb_img,
            &NormalizeBackgroundConfig { radius: 8 },
        )
        .unwrap();
        assert!(nb_img.pixels.as_luma16().is_some());

        let mut sh_img = rgb16_gradient(4, 4);
        alpha::alpha(
            &mut sh_img,
            &AlphaConfig { method: AlphaMethod::Shape, background: Color::WHITE },
        )
        .unwrap();
        assert!(sh_img.pixels.as_rgba16().is_some());

        let mut eq_img = luma16_gradient(16, 16);
        contrast::equalize_histogram(&mut eq_img).unwrap();
        assert!(eq_img.pixels.as_luma16().is_some());

        let mut otsu_img = luma16_gradient(16, 16);
        contrast::otsu(&mut otsu_img).unwrap();
        assert!(otsu_img.pixels.as_luma16().is_some());

        let mut morph_img = luma16_gradient(8, 8);
        morphology::morphology(
            &mut morph_img,
            &MorphologyConfig::parse_arg("close,square,3").unwrap(),
        )
        .unwrap();
        assert!(morph_img.pixels.as_luma16().is_some());

        // Combine fallback with 3 Luma16 inputs when target color is L8 -> upgrades to Rgb16
        let combined = combine::combine(
            vec![luma16_gradient(4, 4), luma16_gradient(4, 4), luma16_gradient(4, 4)],
            image::ColorType::L8,
            true,
        )
        .unwrap();
        assert!(combined.pixels.as_rgb16().is_some());
    }
}
