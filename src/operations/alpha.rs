//! Alpha channel operations (`-alpha`), color-to-transparent (`-transparent` / `+transparent`),
//! and fuzzy color replacement (`-opaque` / `+opaque`).

use std::{ffi::OsStr, str::FromStr};

use image::{DynamicImage, ImageBuffer, Luma, Rgb, Rgb32FImage, RgbImage, Rgba32FImage, RgbaImage};
use rayon::prelude::*;

use crate::{
    arg_parse_err::ArgParseErr,
    arg_parsers::{Color, FuzzDistance},
    error::MagickError,
    image::Image,
    wm_err,
};

// -----------------------------------------------------------------------------
// -alpha <method>
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlphaMethod {
    /// Ensure image has an alpha channel (initialize to opaque if none existed).
    On,
    /// Drop alpha channel without compositing over background.
    Off,
    /// Ensure image has an alpha channel and fill it with 100% opaque.
    Opaque,
    /// Ensure image has an alpha channel and fill it with 0% (fully transparent).
    Transparent,
    /// Composite over `-background` color and remove the alpha channel.
    Remove,
    /// Set RGB of fully transparent pixels (`alpha == 0`) to `-background` color.
    Background,
    /// Extract alpha channel as a grayscale mask image (white = opaque, black = transparent).
    Extract,
    /// Copy grayscale luminance of the image into its alpha channel.
    Copy,
    /// Set all pixel RGB to `-background` color and copy grayscale luminance into alpha.
    Shape,
    /// Invert alpha channel (`a -> 1 - a`).
    Negate,
    /// Premultiply color channels by alpha (`c *= a`).
    Premultiply,
    /// Unpremultiply color channels by alpha (`c /= a` where `a > 0`).
    Unpremultiply,
}

impl FromStr for AlphaMethod {
    type Err = ArgParseErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "on" | "activate" | "set" => Ok(Self::On),
            "off" | "deactivate" => Ok(Self::Off),
            "opaque" => Ok(Self::Opaque),
            "transparent" => Ok(Self::Transparent),
            "remove" | "flatten" => Ok(Self::Remove),
            "background" => Ok(Self::Background),
            "extract" => Ok(Self::Extract),
            "copy" => Ok(Self::Copy),
            "shape" => Ok(Self::Shape),
            "negate" => Ok(Self::Negate),
            "premultiply" | "associate" => Ok(Self::Premultiply),
            "unpremultiply" | "disassociate" => Ok(Self::Unpremultiply),
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported alpha method `{other}` (expected: on, off, opaque, transparent, set, remove, background, extract, copy, shape, negate, premultiply, unpremultiply)"
            ))),
        }
    }
}

impl TryFrom<&OsStr> for AlphaMethod {
    type Error = ArgParseErr;

    fn try_from(s: &OsStr) -> Result<Self, Self::Error> {
        s.to_str()
            .ok_or_else(|| ArgParseErr::with_msg("alpha method is not valid UTF-8"))
            .and_then(Self::from_str)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlphaConfig {
    pub method: AlphaMethod,
    pub background: Color,
}

fn ensure_has_alpha(image: &mut Image) {
    let promoted = match &image.pixels {
        DynamicImage::ImageLuma8(_) => {
            Some(DynamicImage::ImageLumaA8(image.pixels.to_luma_alpha8()))
        }
        DynamicImage::ImageRgb8(_) => Some(DynamicImage::ImageRgba8(image.pixels.to_rgba8())),
        DynamicImage::ImageLuma16(_) => {
            Some(DynamicImage::ImageLumaA16(image.pixels.to_luma_alpha16()))
        }
        DynamicImage::ImageRgb16(_) => Some(DynamicImage::ImageRgba16(image.pixels.to_rgba16())),
        DynamicImage::ImageRgb32F(_) => Some(DynamicImage::ImageRgba32F(image.pixels.to_rgba32f())),
        _ => None,
    };
    if let Some(p) = promoted {
        image.pixels = p;
    }
}

fn fill_alpha_channel(image: &mut Image, alpha_norm: f64) {
    ensure_has_alpha(image);
    let a8 = (alpha_norm.clamp(0.0, 1.0) * 255.0).round() as u8;
    let a16 = (alpha_norm.clamp(0.0, 1.0) * 65535.0).round() as u16;
    let af = alpha_norm.clamp(0.0, 1.0) as f32;

    match &mut image.pixels {
        DynamicImage::ImageLumaA8(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).for_each(|px| px[1] = a8);
        }
        DynamicImage::ImageRgba8(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| px[3] = a8);
        }
        DynamicImage::ImageLumaA16(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).for_each(|px| px[1] = a16);
        }
        DynamicImage::ImageRgba16(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| px[3] = a16);
        }
        DynamicImage::ImageRgba32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| px[3] = af);
        }
        _ => {}
    }
}

pub fn alpha(image: &mut Image, config: &AlphaConfig) -> Result<(), MagickError> {
    let alloc_err = || wm_err!("failed to allocate alpha output buffer");
    let bg8 = config.background.to_rgba8();
    let bg16 = config.background.to_rgba16();
    let bgf = config.background.to_rgba_f32();
    let bg_luma8 =
        (0.2126 * f64::from(bg8[0]) + 0.7152 * f64::from(bg8[1]) + 0.0722 * f64::from(bg8[2]))
            .round() as u8;
    let bg_luma16 =
        (0.2126 * f64::from(bg16[0]) + 0.7152 * f64::from(bg16[1]) + 0.0722 * f64::from(bg16[2]))
            .round() as u16;

    match config.method {
        AlphaMethod::On => {
            ensure_has_alpha(image);
        }
        AlphaMethod::Off => {
            let dropped = match &image.pixels {
                DynamicImage::ImageLumaA8(_) => {
                    Some(DynamicImage::ImageLuma8(image.pixels.to_luma8()))
                }
                DynamicImage::ImageRgba8(_) => {
                    Some(DynamicImage::ImageRgb8(image.pixels.to_rgb8()))
                }
                DynamicImage::ImageLumaA16(_) => {
                    Some(DynamicImage::ImageLuma16(image.pixels.to_luma16()))
                }
                DynamicImage::ImageRgba16(_) => {
                    Some(DynamicImage::ImageRgb16(image.pixels.to_rgb16()))
                }
                DynamicImage::ImageRgba32F(_) => {
                    Some(DynamicImage::ImageRgb32F(image.pixels.to_rgb32f()))
                }
                _ => None,
            };
            if let Some(d) = dropped {
                image.pixels = d;
            }
        }
        AlphaMethod::Opaque => fill_alpha_channel(image, 1.0),
        AlphaMethod::Transparent => fill_alpha_channel(image, 0.0),
        AlphaMethod::Remove => {
            let w = image.pixels.width();
            let h = image.pixels.height();
            let replaced = match &image.pixels {
                DynamicImage::ImageLumaA8(buf) => {
                    let mut raw = vec![0u8; (w as usize) * (h as usize)];
                    raw.par_iter_mut().zip(buf.as_raw().par_chunks_exact(2)).for_each(|(d, px)| {
                        let a = f64::from(px[1]) / 255.0;
                        let out = f64::from(px[0]) * a + f64::from(bg_luma8) * (1.0 - a);
                        *d = out.round().clamp(0.0, 255.0) as u8;
                    });
                    Some(DynamicImage::ImageLuma8(
                        ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(w, h, raw)
                            .ok_or_else(alloc_err)?,
                    ))
                }
                DynamicImage::ImageRgba8(buf) => {
                    let mut raw = vec![0u8; (w as usize) * (h as usize) * 3];
                    raw.par_chunks_exact_mut(3).zip(buf.as_raw().par_chunks_exact(4)).for_each(
                        |(d, px)| {
                            let a = f64::from(px[3]) / 255.0;
                            let inv = 1.0 - a;
                            d[0] = (f64::from(px[0]) * a + f64::from(bg8[0]) * inv)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                            d[1] = (f64::from(px[1]) * a + f64::from(bg8[1]) * inv)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                            d[2] = (f64::from(px[2]) * a + f64::from(bg8[2]) * inv)
                                .round()
                                .clamp(0.0, 255.0) as u8;
                        },
                    );
                    Some(DynamicImage::ImageRgb8(
                        RgbImage::from_raw(w, h, raw).ok_or_else(alloc_err)?,
                    ))
                }
                DynamicImage::ImageLumaA16(buf) => {
                    let mut raw = vec![0u16; (w as usize) * (h as usize)];
                    raw.par_iter_mut().zip(buf.as_raw().par_chunks_exact(2)).for_each(|(d, px)| {
                        let a = f64::from(px[1]) / 65535.0;
                        let out = f64::from(px[0]) * a + f64::from(bg_luma16) * (1.0 - a);
                        *d = out.round().clamp(0.0, 65535.0) as u16;
                    });
                    Some(DynamicImage::ImageLuma16(
                        ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(w, h, raw)
                            .ok_or_else(alloc_err)?,
                    ))
                }
                DynamicImage::ImageRgba16(buf) => {
                    let mut raw = vec![0u16; (w as usize) * (h as usize) * 3];
                    raw.par_chunks_exact_mut(3).zip(buf.as_raw().par_chunks_exact(4)).for_each(
                        |(d, px)| {
                            let a = f64::from(px[3]) / 65535.0;
                            let inv = 1.0 - a;
                            d[0] = (f64::from(px[0]) * a + f64::from(bg16[0]) * inv)
                                .round()
                                .clamp(0.0, 65535.0) as u16;
                            d[1] = (f64::from(px[1]) * a + f64::from(bg16[1]) * inv)
                                .round()
                                .clamp(0.0, 65535.0) as u16;
                            d[2] = (f64::from(px[2]) * a + f64::from(bg16[2]) * inv)
                                .round()
                                .clamp(0.0, 65535.0) as u16;
                        },
                    );
                    Some(DynamicImage::ImageRgb16(
                        ImageBuffer::<Rgb<u16>, Vec<u16>>::from_raw(w, h, raw)
                            .ok_or_else(alloc_err)?,
                    ))
                }
                DynamicImage::ImageRgba32F(buf) => {
                    let mut raw = vec![0.0f32; (w as usize) * (h as usize) * 3];
                    raw.par_chunks_exact_mut(3).zip(buf.as_raw().par_chunks_exact(4)).for_each(
                        |(d, px)| {
                            let a = px[3].clamp(0.0, 1.0);
                            let inv = 1.0 - a;
                            d[0] = px[0] * a + bgf[0] * inv;
                            d[1] = px[1] * a + bgf[1] * inv;
                            d[2] = px[2] * a + bgf[2] * inv;
                        },
                    );
                    Some(DynamicImage::ImageRgb32F(
                        Rgb32FImage::from_raw(w, h, raw).ok_or_else(alloc_err)?,
                    ))
                }
                _ => None,
            };
            if let Some(r) = replaced {
                image.pixels = r;
            }
        }
        AlphaMethod::Background => match &mut image.pixels {
            DynamicImage::ImageLumaA8(buf) => {
                buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                    if px[1] == 0 {
                        px[0] = bg_luma8;
                    }
                });
            }
            DynamicImage::ImageRgba8(buf) => {
                buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                    if px[3] == 0 {
                        px[0] = bg8[0];
                        px[1] = bg8[1];
                        px[2] = bg8[2];
                    }
                });
            }
            DynamicImage::ImageLumaA16(buf) => {
                buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                    if px[1] == 0 {
                        px[0] = bg_luma16;
                    }
                });
            }
            DynamicImage::ImageRgba16(buf) => {
                buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                    if px[3] == 0 {
                        px[0] = bg16[0];
                        px[1] = bg16[1];
                        px[2] = bg16[2];
                    }
                });
            }
            DynamicImage::ImageRgba32F(buf) => {
                buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                    if px[3] <= 0.0 {
                        px[0] = bgf[0];
                        px[1] = bgf[1];
                        px[2] = bgf[2];
                    }
                });
            }
            _ => {}
        },
        AlphaMethod::Extract => {
            let w = image.pixels.width();
            let h = image.pixels.height();
            let extracted = match &image.pixels {
                DynamicImage::ImageLuma8(_) | DynamicImage::ImageRgb8(_) => {
                    DynamicImage::ImageLuma8(ImageBuffer::from_pixel(w, h, Luma([255u8])))
                }
                DynamicImage::ImageLumaA8(buf) => {
                    let raw: Vec<u8> = buf.as_raw().par_chunks_exact(2).map(|p| p[1]).collect();
                    DynamicImage::ImageLuma8(
                        ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(w, h, raw)
                            .ok_or_else(alloc_err)?,
                    )
                }
                DynamicImage::ImageRgba8(buf) => {
                    let raw: Vec<u8> = buf.as_raw().par_chunks_exact(4).map(|p| p[3]).collect();
                    DynamicImage::ImageLuma8(
                        ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(w, h, raw)
                            .ok_or_else(alloc_err)?,
                    )
                }
                DynamicImage::ImageLuma16(_) | DynamicImage::ImageRgb16(_) => {
                    DynamicImage::ImageLuma16(ImageBuffer::from_pixel(w, h, Luma([u16::MAX])))
                }
                DynamicImage::ImageLumaA16(buf) => {
                    let raw: Vec<u16> = buf.as_raw().par_chunks_exact(2).map(|p| p[1]).collect();
                    DynamicImage::ImageLuma16(
                        ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(w, h, raw)
                            .ok_or_else(alloc_err)?,
                    )
                }
                DynamicImage::ImageRgba16(buf) => {
                    let raw: Vec<u16> = buf.as_raw().par_chunks_exact(4).map(|p| p[3]).collect();
                    DynamicImage::ImageLuma16(
                        ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(w, h, raw)
                            .ok_or_else(alloc_err)?,
                    )
                }
                DynamicImage::ImageRgb32F(_) => {
                    DynamicImage::ImageLuma16(ImageBuffer::from_pixel(w, h, Luma([u16::MAX])))
                }
                DynamicImage::ImageRgba32F(buf) => {
                    let raw: Vec<u16> = buf
                        .as_raw()
                        .par_chunks_exact(4)
                        .map(|p| (p[3].clamp(0.0, 1.0) * 65535.0).round() as u16)
                        .collect();
                    DynamicImage::ImageLuma16(
                        ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(w, h, raw)
                            .ok_or_else(alloc_err)?,
                    )
                }
                _ => {
                    let rgba = image.pixels.to_rgba8();
                    let raw: Vec<u8> = rgba.as_raw().par_chunks_exact(4).map(|p| p[3]).collect();
                    DynamicImage::ImageLuma8(
                        ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(w, h, raw)
                            .ok_or_else(alloc_err)?,
                    )
                }
            };
            image.pixels = extracted;
        }
        AlphaMethod::Copy => {
            ensure_has_alpha(image);
            match &mut image.pixels {
                DynamicImage::ImageLumaA8(buf) => {
                    buf.as_mut().par_chunks_exact_mut(2).for_each(|px| px[1] = px[0]);
                }
                DynamicImage::ImageRgba8(buf) => {
                    buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                        let y = (0.2126 * f64::from(px[0])
                            + 0.7152 * f64::from(px[1])
                            + 0.0722 * f64::from(px[2]))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                        px[3] = y;
                    });
                }
                DynamicImage::ImageLumaA16(buf) => {
                    buf.as_mut().par_chunks_exact_mut(2).for_each(|px| px[1] = px[0]);
                }
                DynamicImage::ImageRgba16(buf) => {
                    buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                        let y = (0.2126 * f64::from(px[0])
                            + 0.7152 * f64::from(px[1])
                            + 0.0722 * f64::from(px[2]))
                        .round()
                        .clamp(0.0, 65535.0) as u16;
                        px[3] = y;
                    });
                }
                DynamicImage::ImageRgba32F(buf) => {
                    buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                        px[3] = (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]).clamp(0.0, 1.0);
                    });
                }
                _ => {}
            }
        }
        AlphaMethod::Shape => {
            // Set RGB to -background and copy grayscale luminance into alpha, preserving bit depth.
            let next = match &image.pixels {
                DynamicImage::ImageLuma16(_)
                | DynamicImage::ImageLumaA16(_)
                | DynamicImage::ImageRgb16(_)
                | DynamicImage::ImageRgba16(_) => {
                    let mut rgba = image.pixels.to_rgba16();
                    rgba.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                        let y = (0.2126 * f64::from(px[0])
                            + 0.7152 * f64::from(px[1])
                            + 0.0722 * f64::from(px[2]))
                        .round()
                        .clamp(0.0, 65535.0) as u16;
                        px[0] = bg16[0];
                        px[1] = bg16[1];
                        px[2] = bg16[2];
                        px[3] = y;
                    });
                    DynamicImage::ImageRgba16(rgba)
                }
                DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_) => {
                    let mut rgba = image.pixels.to_rgba32f();
                    rgba.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                        let y = (0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]).clamp(0.0, 1.0);
                        px[0] = bgf[0];
                        px[1] = bgf[1];
                        px[2] = bgf[2];
                        px[3] = y;
                    });
                    DynamicImage::ImageRgba32F(rgba)
                }
                _ => {
                    let mut rgba = image.pixels.to_rgba8();
                    rgba.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                        let y = (0.2126 * f64::from(px[0])
                            + 0.7152 * f64::from(px[1])
                            + 0.0722 * f64::from(px[2]))
                        .round()
                        .clamp(0.0, 255.0) as u8;
                        px[0] = bg8[0];
                        px[1] = bg8[1];
                        px[2] = bg8[2];
                        px[3] = y;
                    });
                    DynamicImage::ImageRgba8(rgba)
                }
            };
            image.pixels = next;
        }
        AlphaMethod::Negate => {
            ensure_has_alpha(image);
            match &mut image.pixels {
                DynamicImage::ImageLumaA8(buf) => {
                    buf.as_mut().par_chunks_exact_mut(2).for_each(|px| px[1] = 255 - px[1]);
                }
                DynamicImage::ImageRgba8(buf) => {
                    buf.as_mut().par_chunks_exact_mut(4).for_each(|px| px[3] = 255 - px[3]);
                }
                DynamicImage::ImageLumaA16(buf) => {
                    buf.as_mut().par_chunks_exact_mut(2).for_each(|px| px[1] = u16::MAX - px[1]);
                }
                DynamicImage::ImageRgba16(buf) => {
                    buf.as_mut().par_chunks_exact_mut(4).for_each(|px| px[3] = u16::MAX - px[3]);
                }
                DynamicImage::ImageRgba32F(buf) => {
                    buf.as_mut()
                        .par_chunks_exact_mut(4)
                        .for_each(|px| px[3] = (1.0 - px[3]).clamp(0.0, 1.0));
                }
                _ => {}
            }
        }
        AlphaMethod::Premultiply => match &mut image.pixels {
            DynamicImage::ImageLumaA8(buf) => {
                buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                    px[0] = ((u16::from(px[0]) * u16::from(px[1]) + 127) / 255) as u8;
                });
            }
            DynamicImage::ImageRgba8(buf) => {
                buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                    let a = u16::from(px[3]);
                    px[0] = ((u16::from(px[0]) * a + 127) / 255) as u8;
                    px[1] = ((u16::from(px[1]) * a + 127) / 255) as u8;
                    px[2] = ((u16::from(px[2]) * a + 127) / 255) as u8;
                });
            }
            DynamicImage::ImageLumaA16(buf) => {
                buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                    px[0] = ((u32::from(px[0]) * u32::from(px[1]) + 32767) / 65535) as u16;
                });
            }
            DynamicImage::ImageRgba16(buf) => {
                buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                    let a = u32::from(px[3]);
                    px[0] = ((u32::from(px[0]) * a + 32767) / 65535) as u16;
                    px[1] = ((u32::from(px[1]) * a + 32767) / 65535) as u16;
                    px[2] = ((u32::from(px[2]) * a + 32767) / 65535) as u16;
                });
            }
            DynamicImage::ImageRgba32F(buf) => {
                buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                    let a = px[3];
                    px[0] *= a;
                    px[1] *= a;
                    px[2] *= a;
                });
            }
            _ => {}
        },
        AlphaMethod::Unpremultiply => match &mut image.pixels {
            DynamicImage::ImageLumaA8(buf) => {
                buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                    if px[1] > 0 && px[1] < 255 {
                        px[0] = ((f64::from(px[0]) * 255.0 / f64::from(px[1])).round())
                            .clamp(0.0, 255.0) as u8;
                    }
                });
            }
            DynamicImage::ImageRgba8(buf) => {
                buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                    if px[3] > 0 && px[3] < 255 {
                        let scale = 255.0 / f64::from(px[3]);
                        px[0] = (f64::from(px[0]) * scale).round().clamp(0.0, 255.0) as u8;
                        px[1] = (f64::from(px[1]) * scale).round().clamp(0.0, 255.0) as u8;
                        px[2] = (f64::from(px[2]) * scale).round().clamp(0.0, 255.0) as u8;
                    }
                });
            }
            DynamicImage::ImageLumaA16(buf) => {
                buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                    if px[1] > 0 && px[1] < u16::MAX {
                        px[0] = ((f64::from(px[0]) * 65535.0 / f64::from(px[1])).round())
                            .clamp(0.0, 65535.0) as u16;
                    }
                });
            }
            DynamicImage::ImageRgba16(buf) => {
                buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                    if px[3] > 0 && px[3] < u16::MAX {
                        let scale = 65535.0 / f64::from(px[3]);
                        px[0] = (f64::from(px[0]) * scale).round().clamp(0.0, 65535.0) as u16;
                        px[1] = (f64::from(px[1]) * scale).round().clamp(0.0, 65535.0) as u16;
                        px[2] = (f64::from(px[2]) * scale).round().clamp(0.0, 65535.0) as u16;
                    }
                });
            }
            DynamicImage::ImageRgba32F(buf) => {
                buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                    if px[3] > 1e-6 {
                        let inv = 1.0 / px[3];
                        px[0] = (px[0] * inv).clamp(0.0, 1.0);
                        px[1] = (px[1] * inv).clamp(0.0, 1.0);
                        px[2] = (px[2] * inv).clamp(0.0, 1.0);
                    }
                });
            }
            _ => {}
        },
    }

    image.set_color_type_from_pixels();
    Ok(())
}

// -----------------------------------------------------------------------------
// -transparent / +transparent
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransparentConfig {
    pub target: Color,
    pub fuzz: FuzzDistance,
    /// When `true` (`+transparent`), makes all pixels *not* matching `target` transparent.
    pub invert: bool,
}

pub fn transparent(image: &mut Image, config: &TransparentConfig) -> Result<(), MagickError> {
    ensure_has_alpha(image);
    let tf = config.target.to_rgba_f32();
    let target = [f64::from(tf[0]), f64::from(tf[1]), f64::from(tf[2]), f64::from(tf[3])];
    let fuzz = config.fuzz;
    let invert = config.invert;

    match &mut image.pixels {
        DynamicImage::ImageLumaA8(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                let v = f64::from(px[0]) / 255.0;
                let a = f64::from(px[1]) / 255.0;
                if fuzz.matches_rgba([v, v, v, a], target) ^ invert {
                    px[1] = 0;
                }
            });
        }
        DynamicImage::ImageRgba8(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let c = [
                    f64::from(px[0]) / 255.0,
                    f64::from(px[1]) / 255.0,
                    f64::from(px[2]) / 255.0,
                    f64::from(px[3]) / 255.0,
                ];
                if fuzz.matches_rgba(c, target) ^ invert {
                    px[3] = 0;
                }
            });
        }
        DynamicImage::ImageLumaA16(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                let v = f64::from(px[0]) / 65535.0;
                let a = f64::from(px[1]) / 65535.0;
                if fuzz.matches_rgba([v, v, v, a], target) ^ invert {
                    px[1] = 0;
                }
            });
        }
        DynamicImage::ImageRgba16(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let c = [
                    f64::from(px[0]) / 65535.0,
                    f64::from(px[1]) / 65535.0,
                    f64::from(px[2]) / 65535.0,
                    f64::from(px[3]) / 65535.0,
                ];
                if fuzz.matches_rgba(c, target) ^ invert {
                    px[3] = 0;
                }
            });
        }
        DynamicImage::ImageRgba32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let c = [f64::from(px[0]), f64::from(px[1]), f64::from(px[2]), f64::from(px[3])];
                if fuzz.matches_rgba(c, target) ^ invert {
                    px[3] = 0.0;
                }
            });
        }
        _ => {
            let mut rgba: RgbaImage = image.pixels.to_rgba8();
            rgba.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let c = [
                    f64::from(px[0]) / 255.0,
                    f64::from(px[1]) / 255.0,
                    f64::from(px[2]) / 255.0,
                    f64::from(px[3]) / 255.0,
                ];
                if fuzz.matches_rgba(c, target) ^ invert {
                    px[3] = 0;
                }
            });
            image.pixels = DynamicImage::ImageRgba8(rgba);
        }
    }

    image.set_color_type_from_pixels();
    Ok(())
}

// -----------------------------------------------------------------------------
// -opaque / +opaque (fuzzy color replacement using -fill)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OpaqueConfig {
    pub target: Color,
    pub fill: Color,
    pub fuzz: FuzzDistance,
    /// When `true` (`+opaque`), replaces pixels *not* matching `target`.
    pub invert: bool,
}

pub fn opaque(image: &mut Image, config: &OpaqueConfig) -> Result<(), MagickError> {
    if config.fill.has_transparency() {
        ensure_has_alpha(image);
    }
    if config.fill.r != config.fill.g || config.fill.g != config.fill.b {
        match &image.pixels {
            DynamicImage::ImageLuma8(_) => {
                image.pixels = DynamicImage::ImageRgb8(image.pixels.to_rgb8());
            }
            DynamicImage::ImageLumaA8(_) => {
                image.pixels = DynamicImage::ImageRgba8(image.pixels.to_rgba8());
            }
            DynamicImage::ImageLuma16(_) => {
                image.pixels = DynamicImage::ImageRgb16(image.pixels.to_rgb16());
            }
            DynamicImage::ImageLumaA16(_) => {
                image.pixels = DynamicImage::ImageRgba16(image.pixels.to_rgba16());
            }
            _ => {}
        }
    }

    let tf = config.target.to_rgba_f32();
    let target = [f64::from(tf[0]), f64::from(tf[1]), f64::from(tf[2]), f64::from(tf[3])];
    let f8 = config.fill.to_rgba8();
    let f16 = config.fill.to_rgba16();
    let ff = config.fill.to_rgba_f32();
    let fluma8 = (0.2126 * f64::from(f8[0]) + 0.7152 * f64::from(f8[1]) + 0.0722 * f64::from(f8[2]))
        .round() as u8;
    let fluma16 =
        (0.2126 * f64::from(f16[0]) + 0.7152 * f64::from(f16[1]) + 0.0722 * f64::from(f16[2]))
            .round() as u16;
    let fuzz = config.fuzz;
    let invert = config.invert;

    match &mut image.pixels {
        DynamicImage::ImageLuma8(buf) => {
            buf.as_mut().par_iter_mut().for_each(|v| {
                let n = f64::from(*v) / 255.0;
                if fuzz.matches_rgba([n, n, n, 1.0], target) ^ invert {
                    *v = fluma8;
                }
            });
        }
        DynamicImage::ImageLumaA8(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                let n = f64::from(px[0]) / 255.0;
                let a = f64::from(px[1]) / 255.0;
                if fuzz.matches_rgba([n, n, n, a], target) ^ invert {
                    px[0] = fluma8;
                    px[1] = f8[3];
                }
            });
        }
        DynamicImage::ImageRgb8(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let c = [
                    f64::from(px[0]) / 255.0,
                    f64::from(px[1]) / 255.0,
                    f64::from(px[2]) / 255.0,
                    1.0,
                ];
                if fuzz.matches_rgba(c, target) ^ invert {
                    px[0] = f8[0];
                    px[1] = f8[1];
                    px[2] = f8[2];
                }
            });
        }
        DynamicImage::ImageRgba8(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let c = [
                    f64::from(px[0]) / 255.0,
                    f64::from(px[1]) / 255.0,
                    f64::from(px[2]) / 255.0,
                    f64::from(px[3]) / 255.0,
                ];
                if fuzz.matches_rgba(c, target) ^ invert {
                    px.copy_from_slice(&f8);
                }
            });
        }
        DynamicImage::ImageLuma16(buf) => {
            buf.as_mut().par_iter_mut().for_each(|v| {
                let n = f64::from(*v) / 65535.0;
                if fuzz.matches_rgba([n, n, n, 1.0], target) ^ invert {
                    *v = fluma16;
                }
            });
        }
        DynamicImage::ImageLumaA16(buf) => {
            buf.as_mut().par_chunks_exact_mut(2).for_each(|px| {
                let n = f64::from(px[0]) / 65535.0;
                let a = f64::from(px[1]) / 65535.0;
                if fuzz.matches_rgba([n, n, n, a], target) ^ invert {
                    px[0] = fluma16;
                    px[1] = f16[3];
                }
            });
        }
        DynamicImage::ImageRgb16(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let c = [
                    f64::from(px[0]) / 65535.0,
                    f64::from(px[1]) / 65535.0,
                    f64::from(px[2]) / 65535.0,
                    1.0,
                ];
                if fuzz.matches_rgba(c, target) ^ invert {
                    px[0] = f16[0];
                    px[1] = f16[1];
                    px[2] = f16[2];
                }
            });
        }
        DynamicImage::ImageRgba16(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let c = [
                    f64::from(px[0]) / 65535.0,
                    f64::from(px[1]) / 65535.0,
                    f64::from(px[2]) / 65535.0,
                    f64::from(px[3]) / 65535.0,
                ];
                if fuzz.matches_rgba(c, target) ^ invert {
                    px.copy_from_slice(&f16);
                }
            });
        }
        DynamicImage::ImageRgb32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(3).for_each(|px| {
                let c = [f64::from(px[0]), f64::from(px[1]), f64::from(px[2]), 1.0];
                if fuzz.matches_rgba(c, target) ^ invert {
                    px[0] = ff[0];
                    px[1] = ff[1];
                    px[2] = ff[2];
                }
            });
        }
        DynamicImage::ImageRgba32F(buf) => {
            buf.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let c = [f64::from(px[0]), f64::from(px[1]), f64::from(px[2]), f64::from(px[3])];
                if fuzz.matches_rgba(c, target) ^ invert {
                    px.copy_from_slice(&ff);
                }
            });
        }
        _ => {
            let mut rgba: Rgba32FImage = image.pixels.to_rgba32f();
            rgba.as_mut().par_chunks_exact_mut(4).for_each(|px| {
                let c = [f64::from(px[0]), f64::from(px[1]), f64::from(px[2]), f64::from(px[3])];
                if fuzz.matches_rgba(c, target) ^ invert {
                    px.copy_from_slice(&ff);
                }
            });
            image.pixels = DynamicImage::ImageRgba32F(rgba);
        }
    }

    image.set_color_type_from_pixels();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::InputProperties;
    use image::{ExtendedColorType, Rgba};

    fn make_rgba(px: [u8; 4]) -> Image {
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgba8(RgbaImage::from_pixel(4, 4, Rgba(px))),
            properties: InputProperties {
                filename: "a.png".into(),
                color_type: ExtendedColorType::Rgba8,
            },
            animation: Default::default(),
        }
    }

    #[test]
    fn alpha_remove_composites_over_background() {
        let mut img = make_rgba([255, 0, 0, 128]);
        alpha(&mut img, &AlphaConfig { method: AlphaMethod::Remove, background: Color::WHITE })
            .unwrap();
        let rgb = img.pixels.as_rgb8().unwrap();
        let p = rgb.get_pixel(0, 0).0;
        assert_eq!(p[0], 255);
        assert!(p[1].abs_diff(127) <= 1);
        assert!(p[2].abs_diff(127) <= 1);
    }

    #[test]
    fn alpha_extract_and_negate_and_background() {
        let mut img = make_rgba([100, 150, 200, 64]);
        alpha(&mut img, &AlphaConfig { method: AlphaMethod::Negate, background: Color::WHITE })
            .unwrap();
        assert_eq!(img.pixels.as_rgba8().unwrap().get_pixel(0, 0).0[3], 191);

        let mut extracted = img.clone();
        alpha(
            &mut extracted,
            &AlphaConfig { method: AlphaMethod::Extract, background: Color::WHITE },
        )
        .unwrap();
        assert_eq!(extracted.pixels.as_luma8().unwrap().get_pixel(0, 0).0[0], 191);

        let mut clear = make_rgba([10, 20, 30, 0]);
        alpha(
            &mut clear,
            &AlphaConfig {
                method: AlphaMethod::Background,
                background: Color::from_rgba8(200, 210, 220, 255),
            },
        )
        .unwrap();
        assert_eq!(clear.pixels.as_rgba8().unwrap().get_pixel(0, 0).0, [200, 210, 220, 0]);
    }

    #[test]
    fn alpha_premultiply_and_unpremultiply_round_trip() {
        let mut img = make_rgba([200, 100, 50, 128]);
        alpha(
            &mut img,
            &AlphaConfig { method: AlphaMethod::Premultiply, background: Color::WHITE },
        )
        .unwrap();
        let pre = img.pixels.as_rgba8().unwrap().get_pixel(0, 0).0;
        assert!(pre[0].abs_diff(100) <= 1 && pre[1].abs_diff(50) <= 1 && pre[3] == 128);

        alpha(
            &mut img,
            &AlphaConfig { method: AlphaMethod::Unpremultiply, background: Color::WHITE },
        )
        .unwrap();
        let unpre = img.pixels.as_rgba8().unwrap().get_pixel(0, 0).0;
        assert!(unpre[0].abs_diff(200) <= 2 && unpre[1].abs_diff(100) <= 2 && unpre[3] == 128);
    }

    #[test]
    fn transparent_and_opaque_with_fuzz() {
        let mut buf = RgbImage::from_pixel(4, 2, Rgb([250, 252, 248]));
        buf.put_pixel(3, 1, Rgb([20, 30, 40]));
        let mut img = Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgb8(buf),
            properties: InputProperties {
                filename: "t.png".into(),
                color_type: ExtendedColorType::Rgb8,
            },
            animation: Default::default(),
        };

        let mut img_t = img.clone();
        transparent(
            &mut img_t,
            &TransparentConfig { target: Color::WHITE, fuzz: FuzzDistance(0.05), invert: false },
        )
        .unwrap();
        let rgba = img_t.pixels.as_rgba8().unwrap();
        assert_eq!(rgba.get_pixel(0, 0).0[3], 0);
        assert_eq!(rgba.get_pixel(3, 1).0[3], 255);

        opaque(
            &mut img,
            &OpaqueConfig {
                target: Color::WHITE,
                fill: Color::from_rgba8(0, 0, 255, 255),
                fuzz: FuzzDistance(0.05),
                invert: false,
            },
        )
        .unwrap();
        let rgb = img.pixels.as_rgb8().unwrap();
        assert_eq!(rgb.get_pixel(0, 0).0, [0, 0, 255]);
        assert_eq!(rgb.get_pixel(3, 1).0, [20, 30, 40]);
    }
}
