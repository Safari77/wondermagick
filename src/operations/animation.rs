//! Animation & multi-page sequence operations: `-delay`, `-loop`, `-coalesce`,
//! `-deconstruct`, and `-layers`.

use std::{ffi::OsStr, str::FromStr};

use image::{DynamicImage, Rgba, RgbaImage};
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr, arg_parsers::Color, error::MagickError, image::Image,
    operations::ComposeMethod, wm_err,
};

/// Parses ImageMagick `-delay <ticks>[x<ticks_per_second>]` (or `<N>ms`) into milliseconds.
///
/// Default ticks-per-second is `100` (centiseconds), so `-delay 10` is `100ms` and `-delay 1x30`
/// is `33ms` (~30 fps).
pub fn parse_delay_ms(s: &str) -> Result<u32, ArgParseErr> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(ArgParseErr::with_msg("delay requires a value (e.g. 10, 1x30, or 50ms)"));
    }

    if let Some(ms_str) = trimmed.strip_suffix("ms").or_else(|| trimmed.strip_suffix("MS")) {
        let ms: f64 = ms_str
            .trim()
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid delay `{trimmed}`")))?;
        if !ms.is_finite() || ms < 0.0 {
            return Err(ArgParseErr::with_msg("delay must be non-negative"));
        }
        return Ok(ms.round().min(f64::from(u32::MAX)) as u32);
    }

    let (ticks, tps) = if let Some((t_str, tps_str)) = trimmed.split_once(['x', 'X']) {
        let t: f64 = t_str
            .trim()
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid delay ticks `{t_str}`")))?;
        let d: f64 = tps_str
            .trim()
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid delay rate `{tps_str}`")))?;
        if !d.is_finite() || d <= 0.0 {
            return Err(ArgParseErr::with_msg("delay ticks-per-second must be positive"));
        }
        (t, d)
    } else {
        let t: f64 = trimmed
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid delay `{trimmed}`")))?;
        (t, 100.0)
    };

    if !ticks.is_finite() || ticks < 0.0 {
        return Err(ArgParseErr::with_msg("delay must be non-negative"));
    }
    let ms = (ticks * 1000.0 / tps).round();
    Ok(ms.min(f64::from(u32::MAX)) as u32)
}

/// Parses ImageMagick `-loop <count>` (`0` = infinite).
pub fn parse_loop_count(s: &str) -> Result<u16, ArgParseErr> {
    s.trim()
        .parse::<u16>()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid loop count `{s}` (expected 0..65535)")))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayersMethod {
    Coalesce,
    Optimize,
    OptimizeTransparency,
    Flatten,
    Merge,
    RemoveDups,
}

impl FromStr for LayersMethod {
    type Err = ArgParseErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let norm: String =
            s.trim().to_ascii_lowercase().chars().filter(|&c| c != '-' && c != '_').collect();
        match norm.as_str() {
            "coalesce" => Ok(Self::Coalesce),
            "optimize" | "optimizeplus" => Ok(Self::Optimize),
            "optimizetransparency" => Ok(Self::OptimizeTransparency),
            "flatten" => Ok(Self::Flatten),
            "merge" => Ok(Self::Merge),
            "removedups" => Ok(Self::RemoveDups),
            _ => Err(ArgParseErr::with_msg(format!(
                "unsupported layers method `{s}` (expected: coalesce, optimize, optimize-transparency, flatten, merge, remove-dups)"
            ))),
        }
    }
}

impl TryFrom<&OsStr> for LayersMethod {
    type Error = ArgParseErr;

    fn try_from(s: &OsStr) -> Result<Self, Self::Error> {
        s.to_str()
            .ok_or_else(|| ArgParseErr::with_msg("layers method is not valid UTF-8"))
            .and_then(Self::from_str)
    }
}

/// Normalizes all frames onto a uniform RGBA8 canvas (`max_w x max_h`) so every frame is a
/// self-contained image ready for resizing, cropping, filtering, or splitting.
pub fn coalesce(sequence: &mut [Image]) -> Result<(), MagickError> {
    if sequence.is_empty() {
        return Err(wm_err!("-coalesce requires at least 1 image on the stack"));
    }
    let max_w = sequence.iter().map(|i| i.pixels.width()).max().unwrap_or(1).max(1);
    let max_h = sequence.iter().map(|i| i.pixels.height()).max().unwrap_or(1).max(1);

    for img in sequence.iter_mut() {
        let rgba = img.pixels.to_rgba8();
        let full = if rgba.width() == max_w && rgba.height() == max_h {
            rgba
        } else {
            let mut canvas = RgbaImage::from_pixel(max_w, max_h, Rgba([0, 0, 0, 0]));
            image::imageops::replace(&mut canvas, &rgba, 0, 0);
            canvas
        };
        img.pixels = DynamicImage::ImageRgba8(full);
        img.set_color_type_from_pixels();
    }
    Ok(())
}

/// Optimizes consecutive animation frames by turning pixels identical to the previous frame
/// transparent (for smaller GIF/APNG/WebP delta encoding).
pub fn deconstruct(sequence: &mut [Image]) -> Result<(), MagickError> {
    if sequence.len() <= 1 {
        return Ok(());
    }
    coalesce(sequence)?;

    let prev_buffers: Vec<Vec<u8>> =
        sequence.iter().map(|i| i.pixels.to_rgba8().into_raw()).collect();

    for idx in 1..sequence.len() {
        let prev = &prev_buffers[idx - 1];
        if let DynamicImage::ImageRgba8(cur) = &mut sequence[idx].pixels {
            cur.as_mut().par_chunks_exact_mut(4).zip(prev.par_chunks_exact(4)).for_each(
                |(c_px, p_px)| {
                    if c_px == p_px {
                        c_px.copy_from_slice(&[0, 0, 0, 0]);
                    }
                },
            );
        }
    }
    Ok(())
}

/// Removes consecutive pixel-identical frames and accumulates their delays into the kept frame.
pub fn remove_dups(sequence: &mut Vec<Image>) -> Result<(), MagickError> {
    if sequence.len() <= 1 {
        return Ok(());
    }
    let mut kept: Vec<Image> = Vec::with_capacity(sequence.len());
    for img in sequence.drain(..) {
        if let Some(last) = kept.last_mut()
            && last.pixels.width() == img.pixels.width()
            && last.pixels.height() == img.pixels.height()
            && last.pixels.to_rgba8().as_raw() == img.pixels.to_rgba8().as_raw()
        {
            last.animation.delay_ms =
                last.animation.delay_ms.saturating_add(img.animation.delay_ms);
            continue;
        }
        kept.push(img);
    }
    *sequence = kept;
    Ok(())
}

pub fn layers(
    sequence: &mut Vec<Image>,
    method: LayersMethod,
    background: Color,
    compose: ComposeMethod,
) -> Result<(), MagickError> {
    match method {
        LayersMethod::Coalesce => coalesce(sequence),
        LayersMethod::Optimize | LayersMethod::OptimizeTransparency => deconstruct(sequence),
        LayersMethod::Flatten => {
            crate::operations::composite::flatten(sequence, background, compose)
        }
        LayersMethod::Merge => {
            coalesce(sequence)?;
            crate::operations::composite::flatten(sequence, background, compose)
        }
        LayersMethod::RemoveDups => remove_dups(sequence),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, InputProperties};
    use image::ExtendedColorType;

    fn make_frame(w: u32, h: u32, rgba: [u8; 4], delay_ms: u32) -> Image {
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            pixels: DynamicImage::ImageRgba8(RgbaImage::from_pixel(w, h, Rgba(rgba))),
            properties: InputProperties {
                filename: "f.gif".into(),
                color_type: ExtendedColorType::Rgba8,
            },
            animation: FrameMeta { delay_ms, loop_count: Some(0) },
        }
    }

    #[test]
    fn parses_delay_and_loop() {
        assert_eq!(parse_delay_ms("10").unwrap(), 100);
        assert_eq!(parse_delay_ms("1x30").unwrap(), 33);
        assert_eq!(parse_delay_ms("250ms").unwrap(), 250);
        assert_eq!(parse_loop_count("0").unwrap(), 0);
        assert_eq!(parse_loop_count("3").unwrap(), 3);
        assert!(parse_delay_ms("-5").is_err());
        assert!(parse_delay_ms("1x0").is_err());
    }

    #[test]
    fn coalesce_deconstruct_and_remove_dups() {
        let mut seq = vec![
            make_frame(8, 8, [255, 0, 0, 255], 100),
            make_frame(8, 8, [255, 0, 0, 255], 150),
            make_frame(12, 10, [0, 255, 0, 255], 200),
        ];

        remove_dups(&mut seq).unwrap();
        assert_eq!(seq.len(), 2);
        assert_eq!(seq[0].animation.delay_ms, 250);

        coalesce(&mut seq).unwrap();
        assert_eq!((seq[0].pixels.width(), seq[0].pixels.height()), (12, 10));
        assert_eq!((seq[1].pixels.width(), seq[1].pixels.height()), (12, 10));

        // Deconstruct two frames sharing a region zeroes identical pixels in frame 1.
        let mut dseq = vec![
            make_frame(4, 4, [10, 20, 30, 255], 100),
            make_frame(4, 4, [10, 20, 30, 255], 100),
        ];
        dseq[1].pixels.as_mut_rgba8().unwrap().put_pixel(3, 3, Rgba([200, 100, 50, 255]));
        deconstruct(&mut dseq).unwrap();
        let f1 = dseq[1].pixels.as_rgba8().unwrap();
        assert_eq!(f1.get_pixel(0, 0).0, [0, 0, 0, 0]);
        assert_eq!(f1.get_pixel(3, 3).0, [200, 100, 50, 255]);
    }
}
