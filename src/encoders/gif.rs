use std::io::Write;

use image::codecs::gif::{GifEncoder, Repeat};
use image::{Delay, Frame, Rgba, RgbaImage};

use crate::{error::MagickError, image::Image, plan::Modifiers, wm_try};

fn gif_speed(modifiers: &Modifiers) -> Result<i32, MagickError> {
    match modifiers.define_u8("gif:speed")? {
        Some(s) if (1..=30).contains(&s) => Ok(i32::from(s)),
        Some(s) => Err(crate::wm_err!("gif:speed must be in 1..=30, got {s}")),
        None => Ok(10),
    }
}

pub fn encode<W: Write>(
    image: &Image,
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    // speed needs to be set manually due to https://github.com/image-rs/image/issues/2506
    let encoder = GifEncoder::new_with_speed(writer, gif_speed(modifiers)?);
    wm_try!(image.pixels.write_with_encoder(encoder));
    Ok(())
}

/// Encodes a sequence of frames as an animated GIF, respecting per-frame delays and `-loop`.
pub fn encode_sequence<W: Write>(
    images: &[Image],
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    let mut encoder = GifEncoder::new_with_speed(writer, gif_speed(modifiers)?);
    let repeat = match modifiers
        .loop_count
        .or_else(|| images.first().and_then(|i| i.animation.loop_count))
    {
        None | Some(0) => Repeat::Infinite,
        Some(n) => Repeat::Finite(n),
    };
    wm_try!(encoder.set_repeat(repeat));

    let max_w = images.iter().map(|i| i.pixels.width()).max().unwrap_or(1).max(1);
    let max_h = images.iter().map(|i| i.pixels.height()).max().unwrap_or(1).max(1);

    let frames: Vec<Frame> = images
        .iter()
        .map(|img| {
            let rgba = img.pixels.to_rgba8();
            let buf = if rgba.width() == max_w && rgba.height() == max_h {
                rgba
            } else {
                let mut canvas = RgbaImage::from_pixel(max_w, max_h, Rgba([0, 0, 0, 0]));
                image::imageops::replace(&mut canvas, &rgba, 0, 0);
                canvas
            };
            let delay_ms = img.animation.delay_ms.max(1);
            Frame::from_parts(buf, 0, 0, Delay::from_numer_denom_ms(delay_ms, 1))
        })
        .collect();

    wm_try!(encoder.encode_frames(frames));
    Ok(())
}
