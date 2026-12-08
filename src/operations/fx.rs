use crate::{arg_parse_err::ArgParseErr, error::MagickError, image::Image};
use image::DynamicImage;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FxOperator {
    LessThanEqual,
    GreaterThanEqual,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FxMode {
    Rgb { cond_r: u8, cond_g: u8, cond_b: u8, replace_r: u8, replace_g: u8, replace_b: u8 },
    Gray { cond: u8, replace: u8 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct FxConfig {
    pub op: FxOperator,
    pub mode: FxMode,
}

impl FxConfig {
    /// Parse from a comma-separated string.
    /// Grayscale format (3 args): "operator,cond,replace" (e.g., "le,10,0")
    /// RGB format (7 args): "operator,cond_r,cond_g,cond_b,replace_r,replace_g,replace_b" (e.g., "le,5,5,5,0,0,0")
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let s = s.trim();
        let parts: Vec<&str> = s.split(',').collect();

        let len = parts.len();
        if len != 3 && len != 7 {
            return Err(ArgParseErr::with_msg(
                "fx requires either 3 values for Grayscale (op,val,replace) or 7 values for RGB (op,r,g,b,repl_r,repl_g,repl_b)",
            ));
        }

        let op_str = parts[0].trim().to_lowercase();
        let op = match op_str.as_str() {
            "le" | "<=" => FxOperator::LessThanEqual,
            "ge" | ">=" => FxOperator::GreaterThanEqual,
            _ => return Err(ArgParseErr::with_msg("fx operator must be 'le' (<=) or 'ge' (>=)")),
        };

        let mode = if len == 7 {
            let cond_r = parts[1]
                .trim()
                .parse::<u8>()
                .map_err(|_| ArgParseErr::with_msg("invalid condition r value"))?;
            let cond_g = parts[2]
                .trim()
                .parse::<u8>()
                .map_err(|_| ArgParseErr::with_msg("invalid condition g value"))?;
            let cond_b = parts[3]
                .trim()
                .parse::<u8>()
                .map_err(|_| ArgParseErr::with_msg("invalid condition b value"))?;
            let replace_r = parts[4]
                .trim()
                .parse::<u8>()
                .map_err(|_| ArgParseErr::with_msg("invalid replace r value"))?;
            let replace_g = parts[5]
                .trim()
                .parse::<u8>()
                .map_err(|_| ArgParseErr::with_msg("invalid replace g value"))?;
            let replace_b = parts[6]
                .trim()
                .parse::<u8>()
                .map_err(|_| ArgParseErr::with_msg("invalid replace b value"))?;

            FxMode::Rgb { cond_r, cond_g, cond_b, replace_r, replace_g, replace_b }
        } else {
            let cond = parts[1]
                .trim()
                .parse::<u8>()
                .map_err(|_| ArgParseErr::with_msg("invalid grayscale condition value"))?;
            let replace = parts[2]
                .trim()
                .parse::<u8>()
                .map_err(|_| ArgParseErr::with_msg("invalid grayscale replace value"))?;

            FxMode::Gray { cond, replace }
        };

        Ok(Self { op, mode })
    }
}

pub fn fx(image: &mut Image, config: &FxConfig) -> Result<(), MagickError> {
    let is_color = image.pixels.color().has_color();

    match &config.mode {
        FxMode::Rgb { cond_r, cond_g, cond_b, replace_r, replace_g, replace_b } => {
            if !is_color {
                return Err(crate::wm_err!(
                    "fx RGB mode (7 arguments) requires an RGB image, but a grayscale image was loaded."
                ));
            }

            let op = config.op;
            let cmp_u8 = |r: u8, g: u8, b: u8| match op {
                FxOperator::LessThanEqual => r <= *cond_r && g <= *cond_g && b <= *cond_b,
                FxOperator::GreaterThanEqual => r >= *cond_r && g >= *cond_g && b >= *cond_b,
            };
            let (c16_r, c16_g, c16_b) =
                (u16::from(*cond_r) * 257, u16::from(*cond_g) * 257, u16::from(*cond_b) * 257);
            let (r16_r, r16_g, r16_b) = (
                u16::from(*replace_r) * 257,
                u16::from(*replace_g) * 257,
                u16::from(*replace_b) * 257,
            );
            let cmp_u16 = |r: u16, g: u16, b: u16| match op {
                FxOperator::LessThanEqual => r <= c16_r && g <= c16_g && b <= c16_b,
                FxOperator::GreaterThanEqual => r >= c16_r && g >= c16_g && b >= c16_b,
            };
            let (cf_r, cf_g, cf_b) = (
                f32::from(*cond_r) / 255.0,
                f32::from(*cond_g) / 255.0,
                f32::from(*cond_b) / 255.0,
            );
            let (rf_r, rf_g, rf_b) = (
                f32::from(*replace_r) / 255.0,
                f32::from(*replace_g) / 255.0,
                f32::from(*replace_b) / 255.0,
            );
            let cmp_f32 = |r: f32, g: f32, b: f32| match op {
                FxOperator::LessThanEqual => r <= cf_r && g <= cf_g && b <= cf_b,
                FxOperator::GreaterThanEqual => r >= cf_r && g >= cf_g && b >= cf_b,
            };

            match &mut image.pixels {
                DynamicImage::ImageRgb8(buf) => {
                    for px in buf.pixels_mut() {
                        if cmp_u8(px[0], px[1], px[2]) {
                            px[0] = *replace_r;
                            px[1] = *replace_g;
                            px[2] = *replace_b;
                        }
                    }
                }
                DynamicImage::ImageRgba8(buf) => {
                    for px in buf.pixels_mut() {
                        if cmp_u8(px[0], px[1], px[2]) {
                            px[0] = *replace_r;
                            px[1] = *replace_g;
                            px[2] = *replace_b;
                        }
                    }
                }
                DynamicImage::ImageRgb16(buf) => {
                    for px in buf.pixels_mut() {
                        if cmp_u16(px[0], px[1], px[2]) {
                            px[0] = r16_r;
                            px[1] = r16_g;
                            px[2] = r16_b;
                        }
                    }
                }
                DynamicImage::ImageRgba16(buf) => {
                    for px in buf.pixels_mut() {
                        if cmp_u16(px[0], px[1], px[2]) {
                            px[0] = r16_r;
                            px[1] = r16_g;
                            px[2] = r16_b;
                        }
                    }
                }
                DynamicImage::ImageRgb32F(buf) => {
                    for px in buf.pixels_mut() {
                        if cmp_f32(px[0], px[1], px[2]) {
                            px[0] = rf_r;
                            px[1] = rf_g;
                            px[2] = rf_b;
                        }
                    }
                }
                DynamicImage::ImageRgba32F(buf) => {
                    for px in buf.pixels_mut() {
                        if cmp_f32(px[0], px[1], px[2]) {
                            px[0] = rf_r;
                            px[1] = rf_g;
                            px[2] = rf_b;
                        }
                    }
                }
                _ => {
                    let mut output = image.pixels.to_rgba8();
                    for px in output.pixels_mut() {
                        if cmp_u8(px[0], px[1], px[2]) {
                            px[0] = *replace_r;
                            px[1] = *replace_g;
                            px[2] = *replace_b;
                        }
                    }
                    image.pixels = DynamicImage::ImageRgba8(output);
                    image.set_color_type_from_pixels();
                }
            }
        }
        FxMode::Gray { cond, replace } => {
            if is_color {
                return Err(crate::wm_err!(
                    "fx Grayscale mode (3 arguments) requires a grayscale image, but an RGB image was loaded."
                ));
            }

            let op = config.op;
            let c16 = u16::from(*cond) * 257;
            let r16 = u16::from(*replace) * 257;
            let cmp_u8 = |v: u8| match op {
                FxOperator::LessThanEqual => v <= *cond,
                FxOperator::GreaterThanEqual => v >= *cond,
            };
            let cmp_u16 = |v: u16| match op {
                FxOperator::LessThanEqual => v <= c16,
                FxOperator::GreaterThanEqual => v >= c16,
            };

            match &mut image.pixels {
                DynamicImage::ImageLuma8(buf) => {
                    for px in buf.pixels_mut() {
                        if cmp_u8(px[0]) {
                            px[0] = *replace;
                        }
                    }
                }
                DynamicImage::ImageLumaA8(buf) => {
                    for px in buf.pixels_mut() {
                        if cmp_u8(px[0]) {
                            px[0] = *replace;
                        }
                    }
                }
                DynamicImage::ImageLuma16(buf) => {
                    for px in buf.pixels_mut() {
                        if cmp_u16(px[0]) {
                            px[0] = r16;
                        }
                    }
                }
                DynamicImage::ImageLumaA16(buf) => {
                    for px in buf.pixels_mut() {
                        if cmp_u16(px[0]) {
                            px[0] = r16;
                        }
                    }
                }
                _ => {
                    let mut output = image.pixels.to_luma8();
                    for px in output.pixels_mut() {
                        if cmp_u8(px[0]) {
                            px[0] = *replace;
                        }
                    }
                    image.pixels = DynamicImage::ImageLuma8(output);
                    image.set_color_type_from_pixels();
                }
            }
        }
    }

    Ok(())
}
