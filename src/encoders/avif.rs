use std::io::Write;

use image::codecs::avif::{AvifEncoder, ColorSpace};

use crate::encoders::common::write_metadata;
use crate::{error::MagickError, image::Image, plan::Modifiers, wm_err, wm_try};

pub fn encode<W: Write>(
    image: &Image,
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    // TODO: quality conversion might not be bug-compatible with imagemagick
    let quality = modifiers.quality.map(|q| q.clamp(0.0, 100.0) as u8).unwrap_or(50);

    let speed = match modifiers.define_u8("avif:speed")?.or(modifiers.define_u8("heic:speed")?) {
        Some(s) if (1..=10).contains(&s) => s,
        Some(s) => return Err(wm_err!("avif:speed must be in 1..=10, got {s}")),
        None => 4,
    };

    let mut encoder = AvifEncoder::new_with_speed_quality(writer, speed, quality);

    if let Some(cs) = modifiers.define_str("avif:colorspace") {
        let color_space = match cs.to_ascii_lowercase().as_str() {
            "srgb" | "rgb" => ColorSpace::Srgb,
            "bt709" | "rec709" | "ycbcr" => ColorSpace::Bt709,
            other => {
                return Err(wm_err!(
                    "unsupported avif:colorspace `{other}` (expected: srgb, bt709)"
                ));
            }
        };
        encoder = encoder.with_colorspace(color_space);
    }

    if let Some(threads) = modifiers.define_usize("avif:threads")? {
        encoder = encoder.with_num_threads(Some(threads));
    }

    write_metadata(&mut encoder, image);
    // ravif already discards alpha channel automatically if all pixels are opaque,
    // so no need to explicitly convert on our end
    wm_try!(image.pixels.write_with_encoder(encoder));
    Ok(())
}
