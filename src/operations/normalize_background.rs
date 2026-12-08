use crate::{
    arg_parse_err::ArgParseErr,
    error::MagickError,
    image::Image,
    operations::{
        blur::gaussian_blur_plane_f32,
        pixel_format::{extract_rgb_f32, luma_f32_matching},
    },
    wm_err,
};
use rayon::prelude::*;

#[derive(Debug, Clone, PartialEq)]
pub struct NormalizeBackgroundConfig {
    pub radius: u32,
}

impl Default for NormalizeBackgroundConfig {
    fn default() -> Self {
        // 50 is usually a good radius to destroy text but keep the lighting gradients
        Self { radius: 50 }
    }
}

impl NormalizeBackgroundConfig {
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let s = s.trim();
        if s.eq_ignore_ascii_case("default") {
            return Ok(Self::default());
        }

        let radius = s.parse::<u32>().map_err(|_| {
            ArgParseErr::with_msg("invalid normalize radius (must be a positive integer)")
        })?;

        Ok(Self { radius })
    }
}

/// Bilinearly resamples a single `f32` plane from `(src_w, src_h)` to `(dst_w, dst_h)`.
fn resize_plane_bilinear(
    src: &[f32],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f32> {
    let mut dst = vec![0.0f32; dst_w * dst_h];
    let sx_scale = src_w as f32 / dst_w as f32;
    let sy_scale = src_h as f32 / dst_h as f32;
    let max_x = src_w - 1;
    let max_y = src_h - 1;

    dst.par_chunks_exact_mut(dst_w).enumerate().for_each(|(y, row)| {
        let sy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_y as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(max_y);
        let fy = sy - y0 as f32;
        let row0 = &src[y0 * src_w..(y0 + 1) * src_w];
        let row1 = &src[y1 * src_w..(y1 + 1) * src_w];

        for (x, out) in row.iter_mut().enumerate() {
            let sx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_x as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(max_x);
            let fx = sx - x0 as f32;
            let top = row0[x0] + (row0[x1] - row0[x0]) * fx;
            let bot = row1[x0] + (row1[x1] - row1[x0]) * fx;
            *out = top + (bot - top) * fy;
        }
    });

    dst
}

pub fn normalize_background(
    image: &mut Image,
    config: &NormalizeBackgroundConfig,
) -> Result<(), MagickError> {
    if config.radius == 0 {
        return Ok(());
    }

    let width = image.pixels.width() as usize;
    let height = image.pixels.height() as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }

    let rgb = extract_rgb_f32(&image.pixels);
    let luma: Vec<f32> =
        rgb.par_iter().map(|c| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).collect();

    // STEP 1: Fast Background Estimation at 1/4 resolution in full f32 precision.
    let small_w = (width / 4).max(1);
    let small_h = (height / 4).max(1);
    let small = resize_plane_bilinear(&luma, width, height, small_w, small_h);
    let blur_sigma = (config.radius as f32) / 4.0;
    let blurred_small = gaussian_blur_plane_f32(&small, small_w, small_h, blur_sigma);
    let bg_map = resize_plane_bilinear(&blurred_small, small_w, small_h, width, height);

    // STEP 2: Reflectance = Original / Background
    let norm: Vec<f32> = luma
        .par_iter()
        .zip(bg_map.par_iter())
        .map(|(&orig, &bg)| if bg > 1e-6 { (orig / bg).clamp(0.0, 1.0) } else { orig })
        .collect();

    image.pixels = luma_f32_matching(&norm, &image.pixels)
        .ok_or_else(|| wm_err!("failed to allocate normalize-background buffer"))?;
    image.set_color_type_from_pixels();
    Ok(())
}
