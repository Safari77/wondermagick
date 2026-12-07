//! ImageMagick 9-point `-gravity` parser and placement offset resolver.

use std::{ffi::OsStr, str::FromStr};

use crate::arg_parse_err::ArgParseErr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Gravity {
    #[default]
    NorthWest,
    North,
    NorthEast,
    West,
    Center,
    East,
    SouthWest,
    South,
    SouthEast,
}

impl Gravity {
    /// Computes the top-left `(x, y)` placement of an item `(item_w, item_h)` inside a canvas
    /// `(canvas_w, canvas_h)` given ImageMagick-style gravity and geometry offsets `(dx, dy)`.
    pub fn resolve_offset(
        self,
        canvas_w: u32,
        canvas_h: u32,
        item_w: u32,
        item_h: u32,
        dx: i64,
        dy: i64,
    ) -> (i64, i64) {
        let cw = i64::from(canvas_w);
        let ch = i64::from(canvas_h);
        let iw = i64::from(item_w);
        let ih = i64::from(item_h);

        let x = match self {
            Self::NorthWest | Self::West | Self::SouthWest => dx,
            Self::North | Self::Center | Self::South => (cw - iw) / 2 + dx,
            Self::NorthEast | Self::East | Self::SouthEast => cw - iw - dx,
        };
        let y = match self {
            Self::NorthWest | Self::North | Self::NorthEast => dy,
            Self::West | Self::Center | Self::East => (ch - ih) / 2 + dy,
            Self::SouthWest | Self::South | Self::SouthEast => ch - ih - dy,
        };
        (x, y)
    }
}

impl FromStr for Gravity {
    type Err = ArgParseErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "northwest" | "north-west" | "none" | "forget" => Ok(Self::NorthWest),
            "north" => Ok(Self::North),
            "northeast" | "north-east" => Ok(Self::NorthEast),
            "west" => Ok(Self::West),
            "center" | "centre" => Ok(Self::Center),
            "east" => Ok(Self::East),
            "southwest" | "south-west" => Ok(Self::SouthWest),
            "south" => Ok(Self::South),
            "southeast" | "south-east" => Ok(Self::SouthEast),
            other => Err(ArgParseErr::with_msg(format!(
                "unrecognized gravity `{other}` (expected: NorthWest, North, NorthEast, West, Center, East, SouthWest, South, SouthEast)"
            ))),
        }
    }
}

impl TryFrom<&OsStr> for Gravity {
    type Error = ArgParseErr;

    fn try_from(s: &OsStr) -> Result<Self, Self::Error> {
        s.to_str()
            .ok_or_else(|| ArgParseErr::with_msg("gravity is not valid UTF-8"))
            .and_then(Self::from_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_offsets_matching_imagemagick() {
        assert_eq!(Gravity::NorthWest.resolve_offset(100, 80, 20, 10, 5, 7), (5, 7));
        assert_eq!(Gravity::Center.resolve_offset(100, 80, 20, 10, 5, -3), (45, 32));
        assert_eq!(Gravity::SouthEast.resolve_offset(100, 80, 20, 10, 5, 7), (75, 63));
        assert_eq!(Gravity::NorthEast.resolve_offset(100, 80, 20, 10, 10, 4), (70, 4));
        assert_eq!(Gravity::SouthWest.resolve_offset(100, 80, 20, 10, 10, 4), (10, 66));
    }
}
