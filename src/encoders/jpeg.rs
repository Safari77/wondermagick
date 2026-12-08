use std::borrow::Cow;
use std::io::Write;
use std::str::FromStr;

use image::codecs::jpeg::{ChromaSubsampling, JpegEncoder, PixelDensity, PixelDensityUnit};
use image::{DynamicImage, ImageEncoder};

use crate::arg_parsers::{DensityUnits, SamplingFactor};
use crate::cicp::Cicp;
use crate::encoders::common::{optimize_pixel_format, write_metadata};
use crate::{error::MagickError, image::Image, plan::Modifiers, wm_err, wm_try};

pub fn encode<W: Write>(
    image: &Image,
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    // imagemagick estimates the quality of the input JPEG somehow according to
    // https://www.imagemagick.org/script/command-line-options.php#quality
    // but we don't do that yet
    let quality = match modifiers.quality {
        Some(q) => convert_quality(q),
        None => 92, // imagemagick default
    };
    let mut encoder = JpegEncoder::new_with_quality(writer, quality);

    // Progressive JPEG (-interlace Plane/JPEG or -define jpeg:progressive=true)
    let progressive = modifiers
        .define_bool("jpeg:progressive")?
        .unwrap_or_else(|| modifiers.interlace.is_progressive_jpeg());
    if progressive {
        encoder.set_progressive(true);
    }

    // Huffman table optimization (-define jpeg:optimize-coding=true|false)
    if let Some(opt) = modifiers.define_bool("jpeg:optimize-coding")? {
        encoder.set_optimize_huffman_tables(opt);
    }

    // Chroma subsampling (-sampling-factor or -define jpeg:sampling-factor=...)
    let sampling = if let Some(s) = modifiers.define_str("jpeg:sampling-factor") {
        Some(SamplingFactor::from_str(s).map_err(|e| {
            wm_err!("invalid jpeg:sampling-factor `{s}`: {}", e.message.unwrap_or_default())
        })?)
    } else {
        modifiers.sampling_factor
    };
    if let Some(sf) = sampling {
        let sub = match sf {
            SamplingFactor::S444 => ChromaSubsampling::S444,
            SamplingFactor::S422 => ChromaSubsampling::S422,
            SamplingFactor::S420 => ChromaSubsampling::S420,
        };
        encoder.set_chroma_subsampling(sub);
    }

    // JFIF pixel density (-density + -units)
    if let Some(density) = modifiers.density {
        let unit = match modifiers.units {
            DensityUnits::Undefined => PixelDensityUnit::PixelAspectRatio,
            DensityUnits::PixelsPerInch => PixelDensityUnit::Inches,
            DensityUnits::PixelsPerCentimeter => PixelDensityUnit::Centimeters,
        };
        encoder.set_pixel_density(PixelDensity { density: (density.x, density.y), unit });
    }

    write_metadata(&mut encoder, image);
    // When no ICC profile is attached but non-sRGB cICP metadata is present (e.g. from an HDR
    // PNG/AVIF or an explicit -cicp override), synthesize a matching ICC v4.4 profile with a
    // `cicp` tag so JPEG preserves the color space.
    if image.icc.is_none()
        && let Some(cicp) = image.cicp
        && cicp != Cicp::SRGB
        && let Ok(profile) = cicp.to_moxcms_profile()
        && let Ok(icc_bytes) = profile.encode()
    {
        let _ = encoder.set_icc_profile(icc_bytes);
    }
    let optimized = optimize_pixel_format(&image.pixels);
    // JPEG only supports 8-bit Luma8 and Rgb8 (no alpha, no 16-bit/32F).
    let pixels_to_write: Cow<'_, DynamicImage> = match optimized.as_ref() {
        DynamicImage::ImageLuma8(_) | DynamicImage::ImageRgb8(_) => optimized,
        DynamicImage::ImageLumaA8(_)
        | DynamicImage::ImageLuma16(_)
        | DynamicImage::ImageLumaA16(_) => {
            Cow::Owned(DynamicImage::ImageLuma8(optimized.to_luma8()))
        }
        _ => Cow::Owned(DynamicImage::ImageRgb8(optimized.to_rgb8())),
    };
    wm_try!(pixels_to_write.write_with_encoder(encoder));
    Ok(())
}

fn convert_quality(input: f64) -> u8 {
    // `as` is a saturating cast that rounds down.
    // This appears to match the behavior of imagemagick
    let quality = input as i64;
    // For JPEG you can set negative quality and it maps to 100.
    // Qualities above it are also set to 100.
    match quality {
        0..=100 => quality as u8,
        _ => 100,
    }
}
