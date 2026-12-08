use crate::{error::MagickError, image::Image, operations::pixel_format::BitPrecision, wm_err};
use image::{DynamicImage, ImageBuffer, Luma};
use imageproc::contrast::{self, ThresholdType};
use rayon::prelude::*;

pub fn otsu(image: &mut Image) -> Result<(), MagickError> {
    if BitPrecision::of(&image.pixels) != BitPrecision::U8 {
        let gray16 = image.pixels.to_luma16();
        let (w, h) = gray16.dimensions();
        let raw = gray16.as_raw();
        let level = otsu_level_u16(raw);
        let out: Vec<u16> = raw.par_iter().map(|&v| if v > level { u16::MAX } else { 0 }).collect();
        image.pixels = DynamicImage::ImageLuma16(
            ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(w, h, out)
                .ok_or_else(|| wm_err!("failed to allocate otsu output buffer"))?,
        );
        image.set_color_type_from_pixels();
        return Ok(());
    }

    let gray_img = image.pixels.to_luma8();
    let level = contrast::otsu_level(&gray_img);
    let thresholded = contrast::threshold(&gray_img, level, ThresholdType::Binary);
    image.pixels = thresholded.into();
    image.set_color_type_from_pixels();
    Ok(())
}

pub fn kapur(image: &mut Image) -> Result<(), MagickError> {
    if BitPrecision::of(&image.pixels) != BitPrecision::U8 {
        let gray16 = image.pixels.to_luma16();
        let (w, h) = gray16.dimensions();
        let raw = gray16.as_raw();
        let level = kapur_level_u16(raw);
        let out: Vec<u16> = raw.par_iter().map(|&v| if v > level { u16::MAX } else { 0 }).collect();
        image.pixels = DynamicImage::ImageLuma16(
            ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(w, h, out)
                .ok_or_else(|| wm_err!("failed to allocate kapur output buffer"))?,
        );
        image.set_color_type_from_pixels();
        return Ok(());
    }

    let gray_img = image.pixels.to_luma8();
    let level = contrast::kapur_level(&gray_img);
    let thresholded = contrast::threshold(&gray_img, level, ThresholdType::Binary);
    image.pixels = thresholded.into();
    image.set_color_type_from_pixels();
    Ok(())
}

pub fn equalize_histogram(image: &mut Image) -> Result<(), MagickError> {
    if BitPrecision::of(&image.pixels) != BitPrecision::U8 {
        let gray16 = image.pixels.to_luma16();
        let (w, h) = gray16.dimensions();
        let raw = gray16.as_raw();
        let total = raw.len();
        if total == 0 {
            image.pixels = DynamicImage::ImageLuma16(gray16);
            image.set_color_type_from_pixels();
            return Ok(());
        }
        let mut hist = vec![0u64; 65536];
        for &v in raw {
            hist[usize::from(v)] += 1;
        }
        let mut cdf = vec![0u64; 65536];
        let mut acc = 0u64;
        let mut cdf_min = 0u64;
        for (i, &c) in hist.iter().enumerate() {
            acc += c;
            cdf[i] = acc;
            if cdf_min == 0 && acc > 0 {
                cdf_min = acc;
            }
        }
        let denom = (total as u64).saturating_sub(cdf_min);
        let lut: Vec<u16> = cdf
            .iter()
            .map(|&c| {
                if denom == 0 || c <= cdf_min {
                    0
                } else {
                    (((c - cdf_min) as f64 / denom as f64) * 65535.0).round().clamp(0.0, 65535.0)
                        as u16
                }
            })
            .collect();
        let out: Vec<u16> = raw.par_iter().map(|&v| lut[usize::from(v)]).collect();
        image.pixels = DynamicImage::ImageLuma16(
            ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(w, h, out)
                .ok_or_else(|| wm_err!("failed to allocate equalized output buffer"))?,
        );
        image.set_color_type_from_pixels();
        return Ok(());
    }

    let gray_img = image.pixels.to_luma8();
    let equalized = contrast::equalize_histogram(&gray_img);
    image.pixels = equalized.into();
    image.set_color_type_from_pixels();
    Ok(())
}

fn otsu_level_u16(raw: &[u16]) -> u16 {
    if raw.is_empty() {
        return 0;
    }
    let mut hist = vec![0u64; 65536];
    let mut sum_total = 0.0f64;
    for &v in raw {
        hist[usize::from(v)] += 1;
        sum_total += f64::from(v);
    }
    let total = raw.len() as f64;
    let mut w_bg = 0.0f64;
    let mut sum_bg = 0.0f64;
    let mut best_var = -1.0f64;
    let mut best_t = 0u16;

    for (t, &count) in hist.iter().enumerate() {
        w_bg += count as f64;
        if w_bg == 0.0 {
            continue;
        }
        let w_fg = total - w_bg;
        if w_fg == 0.0 {
            break;
        }
        sum_bg += (t as f64) * (count as f64);
        let mean_bg = sum_bg / w_bg;
        let mean_fg = (sum_total - sum_bg) / w_fg;
        let diff = mean_bg - mean_fg;
        let var_between = w_bg * w_fg * diff * diff;
        if var_between > best_var {
            best_var = var_between;
            best_t = t as u16;
        }
    }
    best_t
}

fn kapur_level_u16(raw: &[u16]) -> u16 {
    if raw.is_empty() {
        return 0;
    }
    let mut hist = vec![0u64; 65536];
    for &v in raw {
        hist[usize::from(v)] += 1;
    }
    let total = raw.len() as f64;
    let mut p = vec![0.0f64; 65536];
    let mut cum_p = vec![0.0f64; 65536];
    let mut cum_ent = vec![0.0f64; 65536];
    let mut acc_p = 0.0f64;
    let mut acc_e = 0.0f64;
    for i in 0..65536 {
        let pi = hist[i] as f64 / total;
        p[i] = pi;
        acc_p += pi;
        if pi > 0.0 {
            acc_e -= pi * pi.ln();
        }
        cum_p[i] = acc_p;
        cum_ent[i] = acc_e;
    }
    let total_ent = acc_e;

    let mut best_ent = f64::NEG_INFINITY;
    let mut best_t = 0u16;
    for t in 0..65535 {
        let p0 = cum_p[t];
        let p1 = 1.0 - p0;
        if p0 <= 1e-12 || p1 <= 1e-12 {
            continue;
        }
        let h0 = cum_ent[t] / p0 + p0.ln();
        let h1 = (total_ent - cum_ent[t]) / p1 + p1.ln();
        let total_h = h0 + h1;
        if total_h > best_ent {
            best_ent = total_h;
            best_t = t as u16;
        }
    }
    best_t
}
