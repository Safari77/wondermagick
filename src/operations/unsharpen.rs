use image::{DynamicImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, Rgba, Rgba32FImage};
use rayon::prelude::*;

use crate::{
    arg_parsers::UnsharpenGeometry, error::MagickError, image::Image,
    operations::blur::gaussian_blur_plane_f32, wm_err,
};

/// Unsharp mask preserving native pixel format and bit depth (8-bit, 16-bit, 32-bit float).
pub fn unsharpen(image: &mut Image, geom: &UnsharpenGeometry) -> Result<(), MagickError> {
    if !geom.sigma.is_finite() || geom.sigma <= 0.0 {
        return Ok(());
    }
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }

    let threshold_norm = (geom.threshold.max(0) as f32) / 255.0;
    let sigma = geom.sigma;
    let alloc_err = || wm_err!("failed to allocate unsharpened image buffer");

    let sharpen_plane = |plane: &[f32]| -> Vec<f32> {
        let blurred = gaussian_blur_plane_f32(plane, width, height, sigma);
        plane
            .par_iter()
            .zip(blurred.par_iter())
            .map(|(&orig, &blur)| {
                let diff = orig - blur;
                if diff.abs() >= threshold_norm { orig + diff } else { orig }
            })
            .collect()
    };

    let sharpen_interleaved = |raw: &[f32], channels: usize, color_channels: usize| -> Vec<f32> {
        let n = width * height;
        let mut out = raw.to_vec();
        let sharpened: Vec<Vec<f32>> = (0..color_channels)
            .into_par_iter()
            .map(|ch| {
                let mut plane = Vec::with_capacity(n);
                for i in 0..n {
                    plane.push(raw[i * channels + ch]);
                }
                sharpen_plane(&plane)
            })
            .collect();
        out.par_chunks_exact_mut(channels).enumerate().for_each(|(i, px)| {
            for (ch, plane) in sharpened.iter().enumerate() {
                px[ch] = plane[i];
            }
        });
        out
    };

    let next = match &image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = sharpen_plane(&src);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = sharpen_interleaved(&src, 2, 1);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = sharpen_interleaved(&src, 3, 3);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageRgb8(
                ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = sharpen_interleaved(&src, 4, 3);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageRgba8(
                ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLuma16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = sharpen_plane(&src);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = sharpen_interleaved(&src, 2, 1);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = sharpen_interleaved(&src, 3, 3);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageRgb16(
                ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = sharpen_interleaved(&src, 4, 3);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageRgba16(
                ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb32F(buf) => {
            let out = sharpen_interleaved(buf.as_raw(), 3, 3);
            DynamicImage::ImageRgb32F(
                Rgb32FImage::from_raw(width as u32, height as u32, out).ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba32F(buf) => {
            let out = sharpen_interleaved(buf.as_raw(), 4, 3);
            DynamicImage::ImageRgba32F(
                Rgba32FImage::from_raw(width as u32, height as u32, out).ok_or_else(alloc_err)?,
            )
        }
        _ => image.pixels.unsharpen(geom.sigma, geom.threshold),
    };

    image.pixels = next;
    image.set_color_type_from_pixels();
    Ok(())
}
