use image::{DynamicImage, ImageBuffer, Luma, LumaA, Rgb, Rgb32FImage, Rgba, Rgba32FImage};
use rayon::prelude::*;

use crate::{arg_parsers::BlurGeometry, error::MagickError, image::Image, wm_err};

/// Fast blur (`-blur`) preserving native pixel format and bit depth (8-bit, 16-bit, 32-bit float).
pub fn blur(image: &mut Image, geometry: &BlurGeometry) -> Result<(), MagickError> {
    if !geometry.sigma.is_finite() || geometry.sigma <= 0.0 {
        return Ok(());
    }
    apply_separable_blur(image, geometry.sigma, BlurKernel::FastBox)
}

/// Gaussian blur (`-gaussian-blur`) preserving native pixel format and bit depth.
pub fn gaussian_blur(image: &mut Image, geometry: &BlurGeometry) -> Result<(), MagickError> {
    if !geometry.sigma.is_finite() || geometry.sigma <= 0.0 {
        return Ok(());
    }
    apply_separable_blur(image, geometry.sigma, BlurKernel::Gaussian)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlurKernel {
    Gaussian,
    FastBox,
}

/// Builds a normalized 1D Gaussian kernel for `sigma`.
fn build_gaussian_kernel(sigma: f32) -> Vec<f32> {
    let radius = (sigma * 3.0).ceil().max(1.0) as usize;
    let len = radius * 2 + 1;
    let mut kernel = Vec::with_capacity(len);
    let inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f64;

    for i in 0..len {
        let d = i as f32 - radius as f32;
        let w = (-(d * d) * inv_two_sigma_sq).exp();
        kernel.push(w);
        sum += f64::from(w);
    }

    let inv_sum = (1.0 / sum) as f32;
    for w in &mut kernel {
        *w *= inv_sum;
    }
    kernel
}

/// Computes three box-filter radii approximating a Gaussian of standard deviation `sigma`
/// (Peter Kovesi's `boxesForGauss` formula).
fn box_radii_for_gauss(sigma: f32) -> [usize; 3] {
    let n = 3.0f32;
    let w_ideal = ((12.0 * sigma * sigma / n) + 1.0).sqrt();
    let mut wl = w_ideal.floor() as usize;
    if wl.is_multiple_of(2) {
        wl = wl.saturating_sub(1);
    }
    wl = wl.max(1);
    let wu = wl + 2;

    let wl_f = wl as f32;
    let m_ideal =
        (12.0 * sigma * sigma - n * wl_f * wl_f - 4.0 * n * wl_f - 3.0 * n) / (-4.0 * wl_f - 4.0);
    let m = m_ideal.round().clamp(0.0, n) as usize;

    let mut radii = [0usize; 3];
    for (i, slot) in radii.iter_mut().enumerate() {
        let width = if i < m { wl } else { wu };
        *slot = width / 2;
    }
    radii
}

/// Separable 1D horizontal + vertical Gaussian blur on a single `f32` plane.
pub(crate) fn gaussian_blur_plane_f32(
    src: &[f32],
    width: usize,
    height: usize,
    sigma: f32,
) -> Vec<f32> {
    if width == 0 || height == 0 || !sigma.is_finite() || sigma <= 0.0 {
        return src.to_vec();
    }

    let kernel = build_gaussian_kernel(sigma);
    let radius = kernel.len() / 2;
    let mut tmp = vec![0.0f32; width * height];
    let mut dst = vec![0.0f32; width * height];

    // Horizontal pass
    tmp.par_chunks_exact_mut(width).enumerate().for_each(|(y, out_row)| {
        let in_row = &src[y * width..(y + 1) * width];
        let max_x = width - 1;
        for (x, out) in out_row.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (k, &w) in kernel.iter().enumerate() {
                let sx =
                    (x as isize + k as isize - radius as isize).clamp(0, max_x as isize) as usize;
                acc += in_row[sx] * w;
            }
            *out = acc;
        }
    });

    // Vertical pass
    let max_y = height - 1;
    dst.par_chunks_exact_mut(width).enumerate().for_each(|(y, out_row)| {
        for (x, out) in out_row.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (k, &w) in kernel.iter().enumerate() {
                let sy =
                    (y as isize + k as isize - radius as isize).clamp(0, max_y as isize) as usize;
                acc += tmp[sy * width + x] * w;
            }
            *out = acc;
        }
    });

    dst
}

/// Fast 1D + 1D box blur (O(1) per pixel via sliding sum) on a single `f32` plane.
pub(crate) fn box_blur_plane_f32(
    src: &[f32],
    width: usize,
    height: usize,
    radius: usize,
) -> Vec<f32> {
    if width == 0 || height == 0 || radius == 0 {
        return src.to_vec();
    }

    let inv_len = 1.0 / (2 * radius + 1) as f64;
    let mut tmp = vec![0.0f32; width * height];
    let mut dst = vec![0.0f32; width * height];

    // Horizontal sliding window
    tmp.par_chunks_exact_mut(width).enumerate().for_each(|(y, out_row)| {
        let in_row = &src[y * width..(y + 1) * width];
        let max_x = width - 1;
        let r = radius as isize;

        let mut acc = 0.0f64;
        for dx in -r..=r {
            let sx = dx.clamp(0, max_x as isize) as usize;
            acc += f64::from(in_row[sx]);
        }
        out_row[0] = (acc * inv_len) as f32;

        for (x, out) in out_row.iter_mut().enumerate().skip(1) {
            let add_x = (x as isize + r).min(max_x as isize) as usize;
            let sub_x = (x as isize - r - 1).max(0) as usize;
            acc += f64::from(in_row[add_x]) - f64::from(in_row[sub_x]);
            *out = (acc * inv_len) as f32;
        }
    });

    // Vertical pass (row-parallel via transposed-free column chunks? Parallelize over row blocks or
    // compute per column using parallel strips for cache locality).
    let max_y = height - 1;
    let r = radius as isize;
    // Process columns in parallel using a temporary column-major or strip layout; for simplicity
    // and zero contention, transpose -> horizontal box -> transpose back.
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
        let mut acc = 0.0f64;
        for dy in -r..=r {
            let sy = dy.clamp(0, max_y as isize) as usize;
            acc += f64::from(in_col[sy]);
        }
        out_col[0] = (acc * inv_len) as f32;

        for (y, out) in out_col.iter_mut().enumerate().skip(1) {
            let add_y = (y as isize + r).min(max_y as isize) as usize;
            let sub_y = (y as isize - r - 1).max(0) as usize;
            acc += f64::from(in_col[add_y]) - f64::from(in_col[sub_y]);
            *out = (acc * inv_len) as f32;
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

fn fast_blur_plane_f32(src: &[f32], width: usize, height: usize, sigma: f32) -> Vec<f32> {
    if sigma < 1.0 {
        return gaussian_blur_plane_f32(src, width, height, sigma);
    }
    let radii = box_radii_for_gauss(sigma);
    let mut cur = src.to_vec();
    for r in radii {
        if r > 0 {
            cur = box_blur_plane_f32(&cur, width, height, r);
        }
    }
    cur
}

fn blur_plane(src: &[f32], width: usize, height: usize, sigma: f32, kind: BlurKernel) -> Vec<f32> {
    match kind {
        BlurKernel::Gaussian => gaussian_blur_plane_f32(src, width, height, sigma),
        BlurKernel::FastBox => fast_blur_plane_f32(src, width, height, sigma),
    }
}

/// Blurs interleaved `C`-channel normalized `[0, 1]` pixels, premultiplying by the last channel
/// when `has_alpha` is `true` so transparent pixels never bleed dark fringes.
fn blur_interleaved_f32<const C: usize>(
    data: &[f32],
    width: usize,
    height: usize,
    sigma: f32,
    kind: BlurKernel,
    has_alpha: bool,
) -> Vec<f32> {
    let n = width * height;
    let mut planes = vec![vec![0.0f32; n]; C];

    if has_alpha {
        let a_ch = C - 1;
        for i in 0..n {
            let a = data[i * C + a_ch];
            for ch in 0..a_ch {
                planes[ch][i] = data[i * C + ch] * a;
            }
            planes[a_ch][i] = a;
        }
    } else {
        for i in 0..n {
            for ch in 0..C {
                planes[ch][i] = data[i * C + ch];
            }
        }
    }

    let blurred: Vec<Vec<f32>> =
        planes.into_par_iter().map(|p| blur_plane(&p, width, height, sigma, kind)).collect();

    let mut out = vec![0.0f32; n * C];
    if has_alpha {
        let a_ch = C - 1;
        out.par_chunks_exact_mut(C).enumerate().for_each(|(i, px)| {
            let a = blurred[a_ch][i];
            if a > 1e-6 {
                let inv_a = 1.0 / a;
                for ch in 0..a_ch {
                    px[ch] = blurred[ch][i] * inv_a;
                }
            } else {
                px[..a_ch].fill(0.0);
            }
            px[a_ch] = a;
        });
    } else {
        out.par_chunks_exact_mut(C).enumerate().for_each(|(i, px)| {
            for ch in 0..C {
                px[ch] = blurred[ch][i];
            }
        });
    }

    out
}

fn apply_separable_blur(
    image: &mut Image,
    sigma: f32,
    kind: BlurKernel,
) -> Result<(), MagickError> {
    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }
    let alloc_err = || wm_err!("failed to allocate blurred image buffer");

    let next = match &image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = blur_plane(&src, width, height, sigma, kind);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = blur_interleaved_f32::<2>(&src, width, height, sigma, kind, true);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = blur_interleaved_f32::<3>(&src, width, height, sigma, kind, false);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageRgb8(
                ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba8(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 255.0).collect();
            let out = blur_interleaved_f32::<4>(&src, width, height, sigma, kind, true);
            let raw: Vec<u8> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            DynamicImage::ImageRgba8(
                ImageBuffer::<Rgba<u8>, Vec<u8>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLuma16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = blur_plane(&src, width, height, sigma, kind);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageLumaA16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = blur_interleaved_f32::<2>(&src, width, height, sigma, kind, true);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = blur_interleaved_f32::<3>(&src, width, height, sigma, kind, false);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageRgb16(
                ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba16(buf) => {
            let src: Vec<f32> = buf.as_raw().par_iter().map(|&v| f32::from(v) / 65535.0).collect();
            let out = blur_interleaved_f32::<4>(&src, width, height, sigma, kind, true);
            let raw: Vec<u16> =
                out.par_iter().map(|&v| (v.clamp(0.0, 1.0) * 65535.0).round() as u16).collect();
            DynamicImage::ImageRgba16(
                ImageBuffer::<Rgba<u16>, Vec<u16>>::from_raw(width as u32, height as u32, raw)
                    .ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgb32F(buf) => {
            let out = blur_interleaved_f32::<3>(buf.as_raw(), width, height, sigma, kind, false);
            DynamicImage::ImageRgb32F(
                Rgb32FImage::from_raw(width as u32, height as u32, out).ok_or_else(alloc_err)?,
            )
        }
        DynamicImage::ImageRgba32F(buf) => {
            let out = blur_interleaved_f32::<4>(buf.as_raw(), width, height, sigma, kind, true);
            DynamicImage::ImageRgba32F(
                Rgba32FImage::from_raw(width as u32, height as u32, out).ok_or_else(alloc_err)?,
            )
        }
        _ => match kind {
            BlurKernel::FastBox => image.pixels.fast_blur(sigma),
            BlurKernel::Gaussian => image.pixels.blur(sigma),
        },
    };

    image.pixels = next;
    image.set_color_type_from_pixels();
    Ok(())
}
