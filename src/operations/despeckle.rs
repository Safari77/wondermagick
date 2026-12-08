use crate::{arg_parse_err::ArgParseErr, error::MagickError, image::Image, wm_err};
use image::{DynamicImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, Rgba, Rgba32FImage};
use rayon::prelude::*;

#[derive(Debug, Clone, PartialEq)]
pub struct DespeckleConfig {
    pub kernel_size: u32,
}

impl Default for DespeckleConfig {
    fn default() -> Self {
        Self { kernel_size: 3 }
    }
}

impl DespeckleConfig {
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let s = s.trim();
        if s.eq_ignore_ascii_case("default") {
            return Ok(Self::default());
        }

        let kernel_size = s.parse::<u32>().map_err(|_| {
            ArgParseErr::with_msg("invalid despeckle size (must be a positive odd integer)")
        })?;

        if kernel_size % 2 == 0 {
            return Err(ArgParseErr::with_msg(
                "despeckle size should be an odd number (e.g., 3, 5)",
            ));
        }

        Ok(Self { kernel_size })
    }
}

/// Applies a median filter per color channel (preserving alpha) on interleaved raw data.
fn median_filter_interleaved<T: Copy + Send + Sync>(
    src: &[T],
    width: usize,
    height: usize,
    channels: usize,
    color_channels: usize,
    half_k: usize,
    cmp: impl Fn(&T, &T) -> std::cmp::Ordering + Sync,
) -> Vec<T> {
    let mut dst = src.to_vec();
    let row_stride = width * channels;
    let cap = (2 * half_k + 1) * (2 * half_k + 1);

    dst.par_chunks_exact_mut(row_stride).enumerate().for_each(|(y, out_row)| {
        let mut window = Vec::with_capacity(cap);
        let y_start = y.saturating_sub(half_k);
        let y_end = (y + half_k).min(height - 1);

        for x in 0..width {
            let x_start = x.saturating_sub(half_k);
            let x_end = (x + half_k).min(width - 1);

            for ch in 0..color_channels {
                window.clear();
                for ky in y_start..=y_end {
                    let row_off = ky * row_stride + ch;
                    for kx in x_start..=x_end {
                        window.push(src[row_off + kx * channels]);
                    }
                }
                let mid = window.len() / 2;
                window.select_nth_unstable_by(mid, &cmp);
                out_row[x * channels + ch] = window[mid];
            }
        }
    });

    dst
}

pub fn despeckle(image: &mut Image, config: &DespeckleConfig) -> Result<(), MagickError> {
    if config.kernel_size <= 1 {
        return Ok(());
    }

    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let half_k = (config.kernel_size / 2) as usize;
    let alloc_err = || wm_err!("failed to allocate despeckle output buffer");

    let next = match &image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            let raw = median_filter_interleaved(buf.as_raw(), width, height, 1, 1, half_k, u8::cmp);
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA8(buf) => {
            let raw = median_filter_interleaved(buf.as_raw(), width, height, 2, 1, half_k, u8::cmp);
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb8(buf) => {
            let raw = median_filter_interleaved(buf.as_raw(), width, height, 3, 3, half_k, u8::cmp);
            DynamicImage::ImageRgb8(
                ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba8(buf) => {
            let raw = median_filter_interleaved(buf.as_raw(), width, height, 4, 3, half_k, u8::cmp);
            DynamicImage::ImageRgba8(
                ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLuma16(buf) => {
            let raw =
                median_filter_interleaved(buf.as_raw(), width, height, 1, 1, half_k, u16::cmp);
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA16(buf) => {
            let raw =
                median_filter_interleaved(buf.as_raw(), width, height, 2, 1, half_k, u16::cmp);
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb16(buf) => {
            let raw =
                median_filter_interleaved(buf.as_raw(), width, height, 3, 3, half_k, u16::cmp);
            DynamicImage::ImageRgb16(
                ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba16(buf) => {
            let raw =
                median_filter_interleaved(buf.as_raw(), width, height, 4, 3, half_k, u16::cmp);
            DynamicImage::ImageRgba16(
                ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb32F(buf) => {
            let raw = median_filter_interleaved(
                buf.as_raw(),
                width,
                height,
                3,
                3,
                half_k,
                f32::total_cmp,
            );
            DynamicImage::ImageRgb32F(
                Rgb32FImage::from_raw(width as u32, height as u32, raw).ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba32F(buf) => {
            let raw = median_filter_interleaved(
                buf.as_raw(),
                width,
                height,
                4,
                3,
                half_k,
                f32::total_cmp,
            );
            DynamicImage::ImageRgba32F(
                Rgba32FImage::from_raw(width as u32, height as u32, raw).ok_or_else(alloc_err)?,
            )
        }
        _ => {
            let luma = image.pixels.to_luma8();
            let raw =
                median_filter_interleaved(luma.as_raw(), width, height, 1, 1, half_k, u8::cmp);
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
    };

    image.pixels = next;
    image.set_color_type_from_pixels();
    Ok(())
}
