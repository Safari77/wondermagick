//! ImageMagick-compatible color parser for `-background`, `-bordercolor`, `-mattecolor`, etc.

use std::{ffi::OsStr, str::FromStr};

use crate::arg_parse_err::ArgParseErr;

/// An RGBA color stored in 16-bit per channel precision (losslessly representing both 8-bit and
/// 16-bit colors).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Color {
    pub r: u16,
    pub g: u16,
    pub b: u16,
    pub a: u16,
}

impl Default for Color {
    /// ImageMagick's default `-background` color is opaque white.
    fn default() -> Self {
        Self::WHITE
    }
}

impl Color {
    pub const TRANSPARENT: Self = Self { r: 0, g: 0, b: 0, a: 0 };
    pub const BLACK: Self = Self { r: 0, g: 0, b: 0, a: u16::MAX };
    pub const WHITE: Self = Self { r: u16::MAX, g: u16::MAX, b: u16::MAX, a: u16::MAX };

    #[inline]
    pub const fn from_rgba8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r: expand8(r), g: expand8(g), b: expand8(b), a: expand8(a) }
    }

    #[inline]
    pub const fn to_rgba8(self) -> [u8; 4] {
        [(self.r >> 8) as u8, (self.g >> 8) as u8, (self.b >> 8) as u8, (self.a >> 8) as u8]
    }

    #[inline]
    pub const fn to_rgba16(self) -> [u16; 4] {
        [self.r, self.g, self.b, self.a]
    }

    #[inline]
    pub fn to_rgba_f32(self) -> [f32; 4] {
        [
            f32::from(self.r) / 65535.0,
            f32::from(self.g) / 65535.0,
            f32::from(self.b) / 65535.0,
            f32::from(self.a) / 65535.0,
        ]
    }

    #[inline]
    pub const fn has_transparency(self) -> bool {
        self.a < u16::MAX
    }
}

#[inline]
const fn expand4(v: u8) -> u16 {
    let b = (v << 4) | v;
    ((b as u16) << 8) | (b as u16)
}

#[inline]
const fn expand8(v: u8) -> u16 {
    ((v as u16) << 8) | (v as u16)
}

fn hex_digit(c: u8) -> Result<u8, ArgParseErr> {
    match c {
        b'0'..=b'9' => Ok(c - b'0'),
        b'a'..=b'f' => Ok(c - b'a' + 10),
        b'A'..=b'F' => Ok(c - b'A' + 10),
        _ => Err(ArgParseErr::with_msg("invalid hex digit in color")),
    }
}

fn hex_byte(hi: u8, lo: u8) -> Result<u8, ArgParseErr> {
    Ok((hex_digit(hi)? << 4) | hex_digit(lo)?)
}

fn hex_u16(d: &[u8]) -> Result<u16, ArgParseErr> {
    Ok((u16::from(hex_byte(d[0], d[1])?) << 8) | u16::from(hex_byte(d[2], d[3])?))
}

fn parse_hex(hex: &str) -> Result<Color, ArgParseErr> {
    let b = hex.as_bytes();
    match b.len() {
        3 => Ok(Color {
            r: expand4(hex_digit(b[0])?),
            g: expand4(hex_digit(b[1])?),
            b: expand4(hex_digit(b[2])?),
            a: u16::MAX,
        }),
        4 => Ok(Color {
            r: expand4(hex_digit(b[0])?),
            g: expand4(hex_digit(b[1])?),
            b: expand4(hex_digit(b[2])?),
            a: expand4(hex_digit(b[3])?),
        }),
        6 => Ok(Color::from_rgba8(
            hex_byte(b[0], b[1])?,
            hex_byte(b[2], b[3])?,
            hex_byte(b[4], b[5])?,
            255,
        )),
        8 => Ok(Color::from_rgba8(
            hex_byte(b[0], b[1])?,
            hex_byte(b[2], b[3])?,
            hex_byte(b[4], b[5])?,
            hex_byte(b[6], b[7])?,
        )),
        12 => Ok(Color {
            r: hex_u16(&b[0..4])?,
            g: hex_u16(&b[4..8])?,
            b: hex_u16(&b[8..12])?,
            a: u16::MAX,
        }),
        16 => Ok(Color {
            r: hex_u16(&b[0..4])?,
            g: hex_u16(&b[4..8])?,
            b: hex_u16(&b[8..12])?,
            a: hex_u16(&b[12..16])?,
        }),
        _ => Err(ArgParseErr::with_msg(
            "invalid hex color (expected #RGB, #RGBA, #RRGGBB, #RRGGBBAA, #RRRRGGGGBBBB, or #RRRRGGGGBBBBAAAA)",
        )),
    }
}

fn parse_channel(s: &str) -> Result<u16, ArgParseErr> {
    let t = s.trim();
    if let Some(pct) = t.strip_suffix('%') {
        let v: f64 = pct.trim().parse().map_err(|_| ArgParseErr::with_msg("invalid percentage"))?;
        if !v.is_finite() {
            return Err(ArgParseErr::with_msg("color channel must be finite"));
        }
        Ok(((v / 100.0).clamp(0.0, 1.0) * 65535.0).round() as u16)
    } else {
        let v: f64 = t.parse().map_err(|_| ArgParseErr::with_msg("invalid color channel"))?;
        if !v.is_finite() {
            return Err(ArgParseErr::with_msg("color channel must be finite"));
        }
        Ok(expand8(v.clamp(0.0, 255.0).round() as u8))
    }
}

fn parse_alpha(s: &str) -> Result<u16, ArgParseErr> {
    let t = s.trim();
    if let Some(pct) = t.strip_suffix('%') {
        let v: f64 = pct.trim().parse().map_err(|_| ArgParseErr::with_msg("invalid alpha"))?;
        if !v.is_finite() {
            return Err(ArgParseErr::with_msg("alpha must be finite"));
        }
        Ok(((v / 100.0).clamp(0.0, 1.0) * 65535.0).round() as u16)
    } else {
        let v: f64 = t.parse().map_err(|_| ArgParseErr::with_msg("invalid alpha"))?;
        if !v.is_finite() {
            return Err(ArgParseErr::with_msg("alpha must be finite"));
        }
        Ok((v.clamp(0.0, 1.0) * 65535.0).round() as u16)
    }
}

fn parse_rgb_func(inner: &str, expect_alpha: bool) -> Result<Color, ArgParseErr> {
    let parts: Vec<&str> = inner.split(',').collect();
    match (parts.as_slice(), expect_alpha) {
        ([r, g, b], false) => Ok(Color {
            r: parse_channel(r)?,
            g: parse_channel(g)?,
            b: parse_channel(b)?,
            a: u16::MAX,
        }),
        ([r, g, b, a], true) => Ok(Color {
            r: parse_channel(r)?,
            g: parse_channel(g)?,
            b: parse_channel(b)?,
            a: parse_alpha(a)?,
        }),
        _ => Err(ArgParseErr::with_msg("invalid rgb()/rgba() color syntax")),
    }
}

impl FromStr for Color {
    type Err = ArgParseErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if let Some(hex) = trimmed.strip_prefix('#') {
            return parse_hex(hex);
        }

        let lower = trimmed.to_ascii_lowercase();
        if let Some(inner) = lower
            .strip_prefix("rgb(")
            .or_else(|| lower.strip_prefix("srgb("))
            .and_then(|r| r.strip_suffix(')'))
        {
            return parse_rgb_func(inner, false);
        }
        if let Some(inner) = lower
            .strip_prefix("rgba(")
            .or_else(|| lower.strip_prefix("srgba("))
            .and_then(|r| r.strip_suffix(')'))
        {
            return parse_rgb_func(inner, true);
        }

        let named = match lower.as_str() {
            "none" | "transparent" => Self::TRANSPARENT,
            "black" => Self::BLACK,
            "white" => Self::WHITE,
            "red" => Self::from_rgba8(255, 0, 0, 255),
            "lime" => Self::from_rgba8(0, 255, 0, 255),
            "green" => Self::from_rgba8(0, 128, 0, 255),
            "blue" => Self::from_rgba8(0, 0, 255, 255),
            "yellow" => Self::from_rgba8(255, 255, 0, 255),
            "cyan" | "aqua" => Self::from_rgba8(0, 255, 255, 255),
            "magenta" | "fuchsia" => Self::from_rgba8(255, 0, 255, 255),
            "gray" | "grey" => Self::from_rgba8(128, 128, 128, 255),
            "silver" => Self::from_rgba8(192, 192, 192, 255),
            "maroon" => Self::from_rgba8(128, 0, 0, 255),
            "olive" => Self::from_rgba8(128, 128, 0, 255),
            "navy" => Self::from_rgba8(0, 0, 128, 255),
            "purple" => Self::from_rgba8(128, 0, 128, 255),
            "teal" => Self::from_rgba8(0, 128, 128, 255),
            "orange" => Self::from_rgba8(255, 165, 0, 255),
            "pink" => Self::from_rgba8(255, 192, 203, 255),
            "brown" => Self::from_rgba8(165, 42, 42, 255),
            _ => {
                return Err(ArgParseErr::with_msg(format!(
                    "unrecognized color `{trimmed}` (use named color, #RRGGBB[AA], or rgb()/rgba())"
                )));
            }
        };
        Ok(named)
    }
}

impl TryFrom<&OsStr> for Color {
    type Error = ArgParseErr;

    fn try_from(s: &OsStr) -> Result<Self, Self::Error> {
        s.to_str()
            .ok_or_else(|| ArgParseErr::with_msg("color is not valid UTF-8"))
            .and_then(Self::from_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_named_hex_and_rgb() {
        assert_eq!(Color::from_str("none").unwrap(), Color::TRANSPARENT);
        assert_eq!(Color::from_str("WHITE").unwrap(), Color::WHITE);
        assert_eq!(Color::from_str("#f0a").unwrap().to_rgba8(), [255, 0, 170, 255]);
        assert_eq!(Color::from_str("#11223380").unwrap().to_rgba8(), [0x11, 0x22, 0x33, 0x80]);
        assert_eq!(Color::from_str("rgb(10, 20, 30)").unwrap().to_rgba8(), [10, 20, 30, 255]);
        assert_eq!(Color::from_str("rgba(10, 20, 30, 0.5)").unwrap().to_rgba8(), [10, 20, 30, 128]);
        assert!(Color::from_str("notacolor").is_err());
    }
}
