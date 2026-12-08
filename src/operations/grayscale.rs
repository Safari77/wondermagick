use crate::{arg_parsers::GrayscaleMethod, error::MagickError, image::Image, wm_err};
use image::{DynamicImage, ImageBuffer, Luma, LumaA};
use rayon::prelude::*;

pub fn grayscale(image: &mut Image, method: &GrayscaleMethod) -> Result<(), MagickError> {
    if matches!(method, GrayscaleMethod::Rec709Luma) {
        image.pixels = image.pixels.grayscale();
        image.set_color_type_from_pixels();
        return Ok(());
    }

    let (width, height) = (image.pixels.width(), image.pixels.height());
    let alloc_err = || wm_err!("failed to allocate grayscale output buffer");

    let eval = |r: f64, g: f64, b: f64| -> f64 {
        match method {
            GrayscaleMethod::Rec709Luma => (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0),
            GrayscaleMethod::OklabLuminance => srgb_f64_to_oklab_l(r, g, b).clamp(0.0, 1.0),
            GrayscaleMethod::Rec601Luma => (0.299 * r + 0.587 * g + 0.114 * b).clamp(0.0, 1.0),
            GrayscaleMethod::Average | GrayscaleMethod::Mean => ((r + g + b) / 3.0).clamp(0.0, 1.0),
            GrayscaleMethod::Lightness => {
                let max_v = r.max(g).max(b);
                let min_v = r.min(g).min(b);
                ((max_v + min_v) * 0.5).clamp(0.0, 1.0)
            }
        }
    };

    let next = match &image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            if matches!(method, GrayscaleMethod::OklabLuminance) {
                let raw: Vec<u8> = buf
                    .as_raw()
                    .par_iter()
                    .map(|&v| {
                        let f = f64::from(v) / 255.0;
                        (eval(f, f, f) * 255.0).round() as u8
                    })
                    .collect();
                DynamicImage::ImageLuma8(
                    ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width, height, raw)
                        .ok_or_else(alloc_err)?,
                )
            } else {
                return Ok(());
            }
        }
        DynamicImage::ImageLumaA8(buf) => {
            if matches!(method, GrayscaleMethod::OklabLuminance) {
                let raw: Vec<u8> = buf
                    .as_raw()
                    .par_chunks_exact(2)
                    .flat_map_iter(|px| {
                        let f = f64::from(px[0]) / 255.0;
                        [(eval(f, f, f) * 255.0).round() as u8, px[1]]
                    })
                    .collect();
                DynamicImage::ImageLumaA8(
                    ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(width, height, raw)
                        .ok_or_else(alloc_err)?,
                )
            } else {
                return Ok(());
            }
        }
        DynamicImage::ImageRgb8(buf) => {
            let raw: Vec<u8> = buf
                .as_raw()
                .par_chunks_exact(3)
                .map(|px| {
                    let y = eval(
                        f64::from(px[0]) / 255.0,
                        f64::from(px[1]) / 255.0,
                        f64::from(px[2]) / 255.0,
                    );
                    (y * 255.0).round() as u8
                })
                .collect();
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width, height, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba8(buf) => {
            let raw: Vec<u8> = buf
                .as_raw()
                .par_chunks_exact(4)
                .flat_map_iter(|px| {
                    let y = eval(
                        f64::from(px[0]) / 255.0,
                        f64::from(px[1]) / 255.0,
                        f64::from(px[2]) / 255.0,
                    );
                    [(y * 255.0).round() as u8, px[3]]
                })
                .collect();
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(width, height, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLuma16(buf) => {
            if matches!(method, GrayscaleMethod::OklabLuminance) {
                let raw: Vec<u16> = buf
                    .as_raw()
                    .par_iter()
                    .map(|&v| {
                        let f = f64::from(v) / 65535.0;
                        (eval(f, f, f) * 65535.0).round() as u16
                    })
                    .collect();
                DynamicImage::ImageLuma16(
                    ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width, height, raw)
                        .ok_or_else(alloc_err)?,
                )
            } else {
                return Ok(());
            }
        }
        DynamicImage::ImageLumaA16(buf) => {
            if matches!(method, GrayscaleMethod::OklabLuminance) {
                let raw: Vec<u16> = buf
                    .as_raw()
                    .par_chunks_exact(2)
                    .flat_map_iter(|px| {
                        let f = f64::from(px[0]) / 65535.0;
                        [(eval(f, f, f) * 65535.0).round() as u16, px[1]]
                    })
                    .collect();
                DynamicImage::ImageLumaA16(
                    ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width, height, raw)
                        .ok_or_else(alloc_err)?,
                )
            } else {
                return Ok(());
            }
        }
        DynamicImage::ImageRgb16(buf) => {
            let raw: Vec<u16> = buf
                .as_raw()
                .par_chunks_exact(3)
                .map(|px| {
                    let y = eval(
                        f64::from(px[0]) / 65535.0,
                        f64::from(px[1]) / 65535.0,
                        f64::from(px[2]) / 65535.0,
                    );
                    (y * 65535.0).round() as u16
                })
                .collect();
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width, height, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba16(buf) => {
            let raw: Vec<u16> = buf
                .as_raw()
                .par_chunks_exact(4)
                .flat_map_iter(|px| {
                    let y = eval(
                        f64::from(px[0]) / 65535.0,
                        f64::from(px[1]) / 65535.0,
                        f64::from(px[2]) / 65535.0,
                    );
                    [(y * 65535.0).round() as u16, px[3]]
                })
                .collect();
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width, height, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb32F(buf) => {
            let raw: Vec<u16> = buf
                .as_raw()
                .par_chunks_exact(3)
                .map(|px| {
                    let y = eval(
                        f64::from(px[0].clamp(0.0, 1.0)),
                        f64::from(px[1].clamp(0.0, 1.0)),
                        f64::from(px[2].clamp(0.0, 1.0)),
                    );
                    (y * 65535.0).round() as u16
                })
                .collect();
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width, height, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba32F(buf) => {
            let raw: Vec<u16> = buf
                .as_raw()
                .par_chunks_exact(4)
                .flat_map_iter(|px| {
                    let y = eval(
                        f64::from(px[0].clamp(0.0, 1.0)),
                        f64::from(px[1].clamp(0.0, 1.0)),
                        f64::from(px[2].clamp(0.0, 1.0)),
                    );
                    [(y * 65535.0).round() as u16, (px[3].clamp(0.0, 1.0) * 65535.0).round() as u16]
                })
                .collect();
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width, height, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        _ => {
            let rgb = image.pixels.to_rgb8();
            let raw: Vec<u8> = rgb
                .as_raw()
                .par_chunks_exact(3)
                .map(|px| {
                    let y = eval(
                        f64::from(px[0]) / 255.0,
                        f64::from(px[1]) / 255.0,
                        f64::from(px[2]) / 255.0,
                    );
                    (y * 255.0).round() as u8
                })
                .collect();
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width, height, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
    };

    image.pixels = next;
    image.set_color_type_from_pixels();
    Ok(())
}

/// Convert a normalized sRGB `[0, 1]` triplet to Oklab L (perceptual luminance in `[0, 1]`).
#[inline]
fn srgb_f64_to_oklab_l(r: f64, g: f64, b: f64) -> f64 {
    let r_lin = srgb_to_linear(r);
    let g_lin = srgb_to_linear(g);
    let b_lin = srgb_to_linear(b);

    let l = 0.4122214708 * r_lin + 0.5363325363 * g_lin + 0.0514459929 * b_lin;
    let m = 0.2119034982 * r_lin + 0.6806995451 * g_lin + 0.1073969566 * b_lin;
    let s = 0.0883024619 * r_lin + 0.2817188376 * g_lin + 0.6299787005 * b_lin;

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
}

/// sRGB gamma decoding: normalized `[0, 1]` sRGB -> linear `[0, 1]`.
#[inline]
fn srgb_to_linear(c: f64) -> f64 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}
