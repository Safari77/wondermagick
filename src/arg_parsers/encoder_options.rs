//! Parsers for encoder control modifiers: `-depth`, `-interlace`, `-sampling-factor`,
//! `-density`, `-units`, and `-define`.

use std::{ffi::OsStr, str::FromStr};

use crate::arg_parse_err::ArgParseErr;

/// Output channel bit depth (`-depth 8|16|32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitDepth {
    U8,
    U16,
    F32,
}

impl FromStr for BitDepth {
    type Err = ArgParseErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "8" => Ok(Self::U8),
            "16" => Ok(Self::U16),
            "32" => Ok(Self::F32),
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported bit depth `{other}` (expected: 8, 16, or 32)"
            ))),
        }
    }
}

impl TryFrom<&OsStr> for BitDepth {
    type Error = ArgParseErr;

    fn try_from(s: &OsStr) -> Result<Self, Self::Error> {
        s.to_str()
            .ok_or_else(|| ArgParseErr::with_msg("depth is not valid UTF-8"))
            .and_then(Self::from_str)
    }
}

/// ImageMagick `-interlace` mode (enables progressive JPEG when set to Plane/Line/Partition/JPEG).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InterlaceMode {
    #[default]
    None,
    Line,
    Plane,
    Partition,
    Jpeg,
    Png,
    Gif,
}

impl InterlaceMode {
    pub fn is_progressive_jpeg(self) -> bool {
        matches!(self, Self::Line | Self::Plane | Self::Partition | Self::Jpeg)
    }
}

impl FromStr for InterlaceMode {
    type Err = ArgParseErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" | "no" | "false" => Ok(Self::None),
            "line" => Ok(Self::Line),
            "plane" => Ok(Self::Plane),
            "partition" => Ok(Self::Partition),
            "jpeg" | "jpg" | "progressive" => Ok(Self::Jpeg),
            "png" => Ok(Self::Png),
            "gif" => Ok(Self::Gif),
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported interlace mode `{other}` (expected: None, Line, Plane, Partition, JPEG, PNG, GIF)"
            ))),
        }
    }
}

impl TryFrom<&OsStr> for InterlaceMode {
    type Error = ArgParseErr;

    fn try_from(s: &OsStr) -> Result<Self, Self::Error> {
        s.to_str()
            .ok_or_else(|| ArgParseErr::with_msg("interlace mode is not valid UTF-8"))
            .and_then(Self::from_str)
    }
}

/// JPEG chroma subsampling (`-sampling-factor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplingFactor {
    S444,
    S422,
    S420,
}

impl FromStr for SamplingFactor {
    type Err = ArgParseErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "4:4:4" | "444" | "1x1" | "1x1,1x1,1x1" => Ok(Self::S444),
            "4:2:2" | "422" | "2x1" | "2x1,1x1,1x1" => Ok(Self::S422),
            "4:2:0" | "420" | "2x2" | "2x2,1x1,1x1" => Ok(Self::S420),
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported sampling factor `{other}` (expected: 4:4:4, 4:2:2, 4:2:0, 1x1, 2x1, or 2x2)"
            ))),
        }
    }
}

impl TryFrom<&OsStr> for SamplingFactor {
    type Error = ArgParseErr;

    fn try_from(s: &OsStr) -> Result<Self, Self::Error> {
        s.to_str()
            .ok_or_else(|| ArgParseErr::with_msg("sampling-factor is not valid UTF-8"))
            .and_then(Self::from_str)
    }
}

/// Horizontal and vertical pixel density (`-density <x>[x<y>]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Density {
    pub x: u16,
    pub y: u16,
}

impl FromStr for Density {
    type Err = ArgParseErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "density requires a positive value (e.g. 300 or 300x300)",
            ));
        }
        let parse_val = |raw: &str| -> Result<u16, ArgParseErr> {
            let v: f64 = raw
                .trim()
                .parse()
                .map_err(|_| ArgParseErr::with_msg(format!("invalid density `{raw}`")))?;
            if !v.is_finite() || v < 1.0 || v > f64::from(u16::MAX) {
                return Err(ArgParseErr::with_msg("density must be in [1, 65535]"));
            }
            Ok(v.round() as u16)
        };
        if let Some((xs, ys)) = trimmed.split_once(['x', 'X']) {
            Ok(Self { x: parse_val(xs)?, y: parse_val(ys)? })
        } else {
            let d = parse_val(trimmed)?;
            Ok(Self { x: d, y: d })
        }
    }
}

impl TryFrom<&OsStr> for Density {
    type Error = ArgParseErr;

    fn try_from(s: &OsStr) -> Result<Self, Self::Error> {
        s.to_str()
            .ok_or_else(|| ArgParseErr::with_msg("density is not valid UTF-8"))
            .and_then(Self::from_str)
    }
}

/// Resolution units (`-units`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DensityUnits {
    Undefined,
    #[default]
    PixelsPerInch,
    PixelsPerCentimeter,
}

impl FromStr for DensityUnits {
    type Err = ArgParseErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "undefined" | "none" => Ok(Self::Undefined),
            "pixelsperinch" | "ppi" | "dpi" | "inch" | "inches" => Ok(Self::PixelsPerInch),
            "pixelspercentimeter" | "ppcm" | "dpcm" | "cm" | "centimeter" | "centimeters" => {
                Ok(Self::PixelsPerCentimeter)
            }
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported units `{other}` (expected: Undefined, PixelsPerInch, PixelsPerCentimeter)"
            ))),
        }
    }
}

impl TryFrom<&OsStr> for DensityUnits {
    type Error = ArgParseErr;

    fn try_from(s: &OsStr) -> Result<Self, Self::Error> {
        s.to_str()
            .ok_or_else(|| ArgParseErr::with_msg("units is not valid UTF-8"))
            .and_then(Self::from_str)
    }
}

/// Parses a `-define key[=value]` argument into a lowercased `(key, value)` pair.
pub fn parse_define(s: &str) -> Result<(String, String), ArgParseErr> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(ArgParseErr::with_msg("define requires key or key=value"));
    }
    let (key, val) = match trimmed.split_once('=') {
        Some((k, v)) => (k.trim().to_ascii_lowercase(), v.trim().to_string()),
        None => (trimmed.to_ascii_lowercase(), "true".to_string()),
    };
    if key.is_empty() {
        return Err(ArgParseErr::with_msg("define key cannot be empty"));
    }
    Ok((key, val))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_encoder_options() {
        assert_eq!(BitDepth::from_str("8").unwrap(), BitDepth::U8);
        assert_eq!(BitDepth::from_str("16").unwrap(), BitDepth::U16);
        assert_eq!(BitDepth::from_str("32").unwrap(), BitDepth::F32);
        assert!(BitDepth::from_str("12").is_err());

        assert!(InterlaceMode::from_str("Plane").unwrap().is_progressive_jpeg());
        assert!(!InterlaceMode::from_str("None").unwrap().is_progressive_jpeg());

        assert_eq!(SamplingFactor::from_str("4:2:0").unwrap(), SamplingFactor::S420);
        assert_eq!(SamplingFactor::from_str("1x1").unwrap(), SamplingFactor::S444);
        assert_eq!(SamplingFactor::from_str("2x1").unwrap(), SamplingFactor::S422);

        assert_eq!(Density::from_str("300").unwrap(), Density { x: 300, y: 300 });
        assert_eq!(Density::from_str("150x200").unwrap(), Density { x: 150, y: 200 });
        assert_eq!(
            DensityUnits::from_str("PixelsPerCentimeter").unwrap(),
            DensityUnits::PixelsPerCentimeter
        );

        assert_eq!(
            parse_define("webp:lossless=true").unwrap(),
            ("webp:lossless".into(), "true".into())
        );
        assert_eq!(
            parse_define("jpeg:progressive").unwrap(),
            ("jpeg:progressive".into(), "true".into())
        );
    }
}
