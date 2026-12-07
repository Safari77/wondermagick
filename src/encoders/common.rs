//! Helpers shared between all encoders

use std::borrow::Cow;

use image::{DynamicImage, ImageEncoder};

use crate::arg_parsers::BitDepth;
use crate::image::Image;

mod pixel_format_optimization;

pub(crate) use pixel_format_optimization::{
    optimize_pixel_format, optimize_pixel_format_and_precision, to_8bit_rgb_maybe_a,
};

pub fn write_metadata(encoder: &mut impl ImageEncoder, image: &Image) {
    if let Some(exif) = image.exif.clone() {
        let _ = encoder.set_exif_metadata(exif); // ignore UnsupportedError
    };
    if let Some(xmp) = image.xmp.clone() {
        let _ = encoder.set_xmp_metadata(xmp); // ignore UnsupportedError
    };
    if let Some(icc) = image.icc.clone() {
        let _ = encoder.set_icc_profile(icc); // ignore UnsupportedError
    };
}

/// Converts `pixels` to the requested output [`BitDepth`] if specified, preserving channel count
/// (grayscale vs RGB, opaque vs alpha) where representable.
pub(crate) fn apply_bit_depth(
    pixels: &DynamicImage,
    depth: Option<BitDepth>,
) -> Cow<'_, DynamicImage> {
    let Some(depth) = depth else {
        return Cow::Borrowed(pixels);
    };

    match depth {
        BitDepth::U8 => match pixels {
            DynamicImage::ImageLuma8(_)
            | DynamicImage::ImageLumaA8(_)
            | DynamicImage::ImageRgb8(_)
            | DynamicImage::ImageRgba8(_) => Cow::Borrowed(pixels),
            DynamicImage::ImageLuma16(_) => Cow::Owned(DynamicImage::ImageLuma8(pixels.to_luma8())),
            DynamicImage::ImageLumaA16(_) => {
                Cow::Owned(DynamicImage::ImageLumaA8(pixels.to_luma_alpha8()))
            }
            DynamicImage::ImageRgb16(_) | DynamicImage::ImageRgb32F(_) => {
                Cow::Owned(DynamicImage::ImageRgb8(pixels.to_rgb8()))
            }
            DynamicImage::ImageRgba16(_) | DynamicImage::ImageRgba32F(_) => {
                Cow::Owned(DynamicImage::ImageRgba8(pixels.to_rgba8()))
            }
            _ => Cow::Owned(DynamicImage::ImageRgba8(pixels.to_rgba8())),
        },
        BitDepth::U16 => match pixels {
            DynamicImage::ImageLuma16(_)
            | DynamicImage::ImageLumaA16(_)
            | DynamicImage::ImageRgb16(_)
            | DynamicImage::ImageRgba16(_) => Cow::Borrowed(pixels),
            DynamicImage::ImageLuma8(_) => {
                Cow::Owned(DynamicImage::ImageLuma16(pixels.to_luma16()))
            }
            DynamicImage::ImageLumaA8(_) => {
                Cow::Owned(DynamicImage::ImageLumaA16(pixels.to_luma_alpha16()))
            }
            DynamicImage::ImageRgb8(_) | DynamicImage::ImageRgb32F(_) => {
                Cow::Owned(DynamicImage::ImageRgb16(pixels.to_rgb16()))
            }
            DynamicImage::ImageRgba8(_) | DynamicImage::ImageRgba32F(_) => {
                Cow::Owned(DynamicImage::ImageRgba16(pixels.to_rgba16()))
            }
            _ => Cow::Owned(DynamicImage::ImageRgba16(pixels.to_rgba16())),
        },
        BitDepth::F32 => match pixels {
            DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_) => Cow::Borrowed(pixels),
            DynamicImage::ImageLumaA8(_)
            | DynamicImage::ImageRgba8(_)
            | DynamicImage::ImageLumaA16(_)
            | DynamicImage::ImageRgba16(_) => {
                Cow::Owned(DynamicImage::ImageRgba32F(pixels.to_rgba32f()))
            }
            _ => Cow::Owned(DynamicImage::ImageRgb32F(pixels.to_rgb32f())),
        },
    }
}
