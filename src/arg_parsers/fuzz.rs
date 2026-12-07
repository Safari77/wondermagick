//! ImageMagick `-fuzz` color-distance threshold parser and fuzzy pixel matcher.

use std::{ffi::OsStr, str::FromStr};

use crate::arg_parse_err::ArgParseErr;

/// Normalized color-matching tolerance in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FuzzDistance(pub f64);

impl FuzzDistance {
    /// Returns `true` when two normalized RGBA pixels `[r, g, b, a]` in `[0, 1]` match within
    /// this fuzz tolerance.
    ///
    /// Uses premultiplied-alpha RGB + alpha RMS distance so any two fully transparent pixels
    /// (`a == 0`) always match even when `fuzz == 0`.
    #[inline]
    pub fn matches_rgba(self, a: [f64; 4], b: [f64; 4]) -> bool {
        if a[3] <= 1e-6 && b[3] <= 1e-6 {
            return true;
        }
        let dr = a[0] * a[3] - b[0] * b[3];
        let dg = a[1] * a[3] - b[1] * b[3];
        let db = a[2] * a[3] - b[2] * b[3];
        let da = a[3] - b[3];
        let tol_sq = self.0 * self.0;
        // When both pixels are opaque, evaluate pure 3-channel RGB RMS matching ImageMagick.
        if (a[3] - 1.0).abs() <= 1e-6 && (b[3] - 1.0).abs() <= 1e-6 {
            (dr * dr + dg * dg + db * db) / 3.0 <= tol_sq + 1e-12
        } else {
            (dr * dr + dg * dg + db * db + da * da) / 4.0 <= tol_sq + 1e-12
        }
    }
}

impl FromStr for FuzzDistance {
    type Err = ArgParseErr;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("fuzz requires a distance value (e.g. 5% or 0.05)"));
        }
        let norm = if let Some(pct) = trimmed.strip_suffix('%') {
            let v: f64 = pct.trim().parse().map_err(|_| {
                ArgParseErr::with_msg(format!("invalid fuzz percentage `{trimmed}`"))
            })?;
            v / 100.0
        } else {
            let v: f64 = trimmed
                .parse()
                .map_err(|_| ArgParseErr::with_msg(format!("invalid fuzz value `{trimmed}`")))?;
            v
        };

        if !norm.is_finite() || !(0.0..=1.0).contains(&norm) {
            return Err(ArgParseErr::with_msg("fuzz must be in [0, 1] or [0%, 100%]"));
        }
        Ok(Self(norm))
    }
}

impl TryFrom<&OsStr> for FuzzDistance {
    type Error = ArgParseErr;

    fn try_from(s: &OsStr) -> Result<Self, Self::Error> {
        s.to_str()
            .ok_or_else(|| ArgParseErr::with_msg("fuzz value is not valid UTF-8"))
            .and_then(Self::from_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fuzz_and_matches_colors() {
        assert_eq!(FuzzDistance::from_str("0").unwrap(), FuzzDistance(0.0));
        assert!((FuzzDistance::from_str("10%").unwrap().0 - 0.1).abs() < 1e-9);
        assert!(FuzzDistance::from_str("-1%").is_err());
        assert!(FuzzDistance::from_str("101%").is_err());

        let exact = FuzzDistance(0.0);
        assert!(exact.matches_rgba([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]));
        assert!(!exact.matches_rgba([1.0, 0.0, 0.0, 1.0], [0.95, 0.0, 0.0, 1.0]));

        let fuzzy = FuzzDistance(0.1);
        assert!(fuzzy.matches_rgba([1.0, 0.0, 0.0, 1.0], [0.95, 0.0, 0.0, 1.0]));
        assert!(!fuzzy.matches_rgba([1.0, 0.0, 0.0, 1.0], [0.5, 0.0, 0.0, 1.0]));
    }
}
