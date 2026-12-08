//! ITU-T H.273 Coding-Independent Code Points (cICP) representation, detection, and override parsing.

use std::fmt::{Display, Formatter};

use image::ImageFormat;
use moxcms::{
    CicpColorPrimaries, CicpProfile, ColorProfile, DataColorSpace, MatrixCoefficients,
    ToneReprCurve, TransferCharacteristics,
};

use crate::{arg_parse_err::ArgParseErr, error::MagickError, wm_err};

/// ITU-T H.273 Coding-Independent Code Points (cICP) color metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Cicp {
    /// Colour primaries (H.273 Table 2, e.g. 1 = BT.709/sRGB, 9 = BT.2020, 12 = Display P3).
    pub primaries: u8,
    /// Transfer characteristics (H.273 Table 3, e.g. 13 = sRGB, 16 = PQ, 18 = HLG).
    pub transfer: u8,
    /// Matrix coefficients (H.273 Table 4, e.g. 0 = Identity/RGB).
    pub matrix: u8,
    /// Video full range flag (`true` = full range, `false` = narrow/broadcast range).
    pub full_range: bool,
}

impl Cicp {
    /// sRGB (BT.709 primaries, sRGB transfer, RGB identity matrix, full range).
    pub const SRGB: Self = Self { primaries: 1, transfer: 13, matrix: 0, full_range: true };
    /// BT.2020 + PQ (SMPTE ST 2084), RGB identity matrix, full range.
    pub const BT2020_PQ: Self = Self { primaries: 9, transfer: 16, matrix: 0, full_range: true };
    /// BT.2020 + HLG (ARIB STD-B67), RGB identity matrix, full range.
    pub const BT2020_HLG: Self = Self { primaries: 9, transfer: 18, matrix: 0, full_range: true };
    /// Display P3 + sRGB transfer, RGB identity matrix, full range.
    pub const DISPLAY_P3: Self = Self { primaries: 12, transfer: 13, matrix: 0, full_range: true };
    /// Display P3 + PQ (SMPTE ST 2084), RGB identity matrix, full range.
    pub const DISPLAY_P3_PQ: Self =
        Self { primaries: 12, transfer: 16, matrix: 0, full_range: true };
    /// Display P3 + HLG (ARIB STD-B67), RGB identity matrix, full range.
    pub const DISPLAY_P3_HLG: Self =
        Self { primaries: 12, transfer: 18, matrix: 0, full_range: true };

    /// Returns the 4-byte wire representation used by PNG `cICP` and ICC `cicp` tags.
    #[must_use]
    pub const fn to_bytes(self) -> [u8; 4] {
        [self.primaries, self.transfer, self.matrix, if self.full_range { 1 } else { 0 }]
    }

    /// Parses a 4-byte cICP tuple `[primaries, transfer, matrix, full_range_flag]`.
    pub fn from_bytes(bytes: [u8; 4]) -> Result<Self, ArgParseErr> {
        if bytes[3] > 1 {
            return Err(ArgParseErr::with_msg(
                "cICP video full range flag must be 0 (narrow) or 1 (full)",
            ));
        }
        Ok(Self {
            primaries: bytes[0],
            transfer: bytes[1],
            matrix: bytes[2],
            full_range: bytes[3] == 1,
        })
    }

    /// Checks whether a `(primaries, transfer)` pair can be mapped to a `moxcms` RGB `ColorProfile`.
    #[must_use]
    pub fn is_supported_rgb_pair(primaries: u8, transfer: u8) -> bool {
        let Ok(cp) = CicpColorPrimaries::try_from(primaries) else {
            return false;
        };
        let Ok(tc) = TransferCharacteristics::try_from(transfer) else {
            return false;
        };
        !matches!(cp, CicpColorPrimaries::Reserved | CicpColorPrimaries::Unspecified)
            && !matches!(
                tc,
                TransferCharacteristics::Reserved | TransferCharacteristics::Unspecified
            )
    }

    /// Validates that this cICP describes an RGB pixel buffer (`matrix == 0`) with known primaries
    /// and transfer characteristics supported by `moxcms`.
    pub fn validate_for_rgb_arg(self) -> Result<(), ArgParseErr> {
        if self.matrix != 0 {
            return Err(ArgParseErr::with_msg(
                "cICP matrix coefficients must be 0 (RGB); YCbCr/ICtCp is not supported",
            ));
        }
        if !Self::is_supported_rgb_pair(self.primaries, self.transfer) {
            return Err(ArgParseErr::with_msg(format!(
                "unsupported cICP primaries={} transfer={} (common: 9-16 BT.2020 PQ, \
                 9-18 BT.2020 HLG, 12-16 Display P3 PQ, 12-18 Display P3 HLG, \
                 12-13 Display P3, 1-13 sRGB)",
                self.primaries, self.transfer
            )));
        }
        Ok(())
    }

    /// Builds a `moxcms::ColorProfile` for this cICP.
    ///
    /// Returns an error if `matrix != 0` or if `primaries`/`transfer` are reserved or unspecified.
    pub fn to_moxcms_profile(self) -> Result<ColorProfile, MagickError> {
        if self.matrix != 0 {
            return Err(wm_err!(
                "unsupported cICP matrix coefficients {} (must be 0 / RGB)",
                self.matrix
            ));
        }

        let cp = CicpColorPrimaries::try_from(self.primaries)
            .map_err(|_| wm_err!("unsupported cICP primaries {}", self.primaries))?;
        let tc = TransferCharacteristics::try_from(self.transfer)
            .map_err(|_| wm_err!("unsupported cICP transfer {}", self.transfer))?;

        if matches!(cp, CicpColorPrimaries::Reserved | CicpColorPrimaries::Unspecified)
            || matches!(
                tc,
                TransferCharacteristics::Reserved | TransferCharacteristics::Unspecified
            )
        {
            return Err(wm_err!(
                "unsupported cICP profile: primaries={}, transfer={}. Common: 9-16 (BT.2020 PQ), \
                 9-18 (BT.2020 HLG), 12-16 (Display P3 PQ), 12-18 (Display P3 HLG), \
                 12-13 (Display P3), 1-13 (sRGB)",
                self.primaries,
                self.transfer
            ));
        }

        let cicp_profile = CicpProfile {
            color_primaries: cp,
            transfer_characteristics: tc,
            matrix_coefficients: MatrixCoefficients::Identity,
            full_range: self.full_range,
        };

        let mut profile = match (self.primaries, self.transfer) {
            (9, 16) => ColorProfile::new_bt2020_pq(),
            (9, 18) => ColorProfile::new_bt2020_hlg(),
            (1, 13) => ColorProfile::new_srgb(),
            (12, 16) => ColorProfile::new_display_p3_pq(),
            (12, 13) => ColorProfile::new_display_p3(),
            _ => ColorProfile::new_from_cicp(cicp_profile),
        };

        if profile.red_trc.is_none() || profile.green_trc.is_none() || profile.blue_trc.is_none() {
            return Err(wm_err!(
                "failed to construct color profile for cICP primaries={}, transfer={}",
                self.primaries,
                self.transfer
            ));
        }

        // Normalize the embedded `cicp` tag to match the exact RGB identity + range requested.
        profile.cicp = Some(cicp_profile);
        Ok(profile)
    }
}

impl Display for Cicp {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "primaries={} transfer={} matrix={} full_range={}",
            self.primaries, self.transfer, self.matrix, self.full_range
        )
    }
}

/// Partial or full override for cICP fields.
///
/// Any `Some(...)` field overrides the corresponding auto-detected value; `None` keeps the
/// auto-detected (or fallback) value.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CicpOverride {
    pub primaries: Option<u8>,
    pub transfer: Option<u8>,
    pub matrix: Option<u8>,
    pub full_range: Option<bool>,
}

impl CicpOverride {
    /// Constructs a full override specifying all 4 fields from `cicp`.
    #[must_use]
    pub const fn from_cicp(cicp: Cicp) -> Self {
        Self {
            primaries: Some(cicp.primaries),
            transfer: Some(cicp.transfer),
            matrix: Some(cicp.matrix),
            full_range: Some(cicp.full_range),
        }
    }

    /// Returns `true` when no field override is set (pure auto-detection).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.primaries.is_none()
            && self.transfer.is_none()
            && self.matrix.is_none()
            && self.full_range.is_none()
    }

    /// Applies any overridden fields on top of `base`.
    #[must_use]
    pub const fn apply(&self, base: Cicp) -> Cicp {
        Cicp {
            primaries: match self.primaries {
                Some(v) => v,
                None => base.primaries,
            },
            transfer: match self.transfer {
                Some(v) => v,
                None => base.transfer,
            },
            matrix: match self.matrix {
                Some(v) => v,
                None => base.matrix,
            },
            full_range: match self.full_range {
                Some(v) => v,
                None => base.full_range,
            },
        }
    }

    /// Applies this override to `detected` if present, or to `fallback` otherwise.
    #[must_use]
    pub const fn resolve(&self, detected: Option<Cicp>, fallback: Cicp) -> Cicp {
        let base = match detected {
            Some(c) => c,
            None => fallback,
        };
        self.apply(base)
    }

    /// Applies this override to an image's existing `Option<Cicp>` for `-cicp`.
    ///
    /// When the image has no detected cICP yet and the override is partial, missing `primaries`
    /// or `transfer` default to `2` (Unspecified), `matrix` defaults to `0` (RGB), and
    /// `full_range` defaults to `true`.
    #[must_use]
    pub const fn apply_to_image(&self, current: Option<Cicp>) -> Option<Cicp> {
        if self.is_empty() {
            return current;
        }
        let base = match current {
            Some(c) => c,
            None => Cicp { primaries: 2, transfer: 2, matrix: 0, full_range: true },
        };
        Some(self.apply(base))
    }

    /// Parses a `-cicp` argument string.
    ///
    /// Accepted formats:
    /// - `auto` (keep auto-detected values)
    /// - Named presets: `srgb`, `bt2020-pq` (`hdr10`), `bt2020-hlg`, `display-p3`,
    ///   `display-p3-pq`, `display-p3-hlg`
    /// - 4-value tuple: `9,16,0,1`, `9:16:0:1`, `9/16/0/1`, `9-16-0-1`, `9,16,0,true`
    /// - Key-value pairs separated by commas or whitespace (partial or full):
    ///   `primaries=9 transfer=16 matrix=0 full_range=true` or
    ///   `primaries=9,transfer=16,matrix=0,full_range=true`
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "cicp requires a specification (e.g. '9,16,0,1' or \
                 'primaries=9,transfer=16,matrix=0,full_range=true')",
            ));
        }
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(Self::default());
        }
        if let Some(preset) = parse_cicp_preset(trimmed) {
            return Ok(Self::from_cicp(preset));
        }

        if !trimmed.contains('=') {
            let cicp = parse_cicp_tuple(trimmed)?;
            return Ok(Self::from_cicp(cicp));
        }

        let mut ov = Self::default();
        for token in trimmed.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
            let token = token.trim();
            if token.is_empty() {
                continue;
            }
            if !ov.apply_kv_token(token)? {
                return Err(ArgParseErr::with_msg(format!(
                    "unknown cicp field `{token}` (expected: primaries, transfer, matrix, full_range)"
                )));
            }
        }
        Ok(ov)
    }

    /// Parses a single `key=value` token if `key` is a cICP field (`primaries`, `transfer`,
    /// `matrix`, `full_range`, or their aliases).
    ///
    /// Returns `Ok(true)` if the token matched a cICP key, `Ok(false)` if the key is unrelated,
    /// or `Err(...)` if the key matched but its value was invalid.
    pub fn apply_kv_token(&mut self, token: &str) -> Result<bool, ArgParseErr> {
        let Some((raw_key, raw_val)) = token.split_once('=') else {
            return Ok(false);
        };
        let key = raw_key.trim().to_ascii_lowercase().replace('-', "_");
        let val = raw_val.trim();

        match key.as_str() {
            "primaries" | "color_primaries" | "colour_primaries" | "cp" => {
                self.primaries = Some(parse_cicp_u8(val, "primaries")?);
                Ok(true)
            }
            "transfer" | "transfer_characteristics" | "transfer_function" | "trc" | "tc" => {
                self.transfer = Some(parse_cicp_u8(val, "transfer")?);
                Ok(true)
            }
            "matrix" | "matrix_coefficients" | "mc" => {
                self.matrix = Some(parse_cicp_u8(val, "matrix")?);
                Ok(true)
            }
            "full_range" | "fullrange" | "video_full_range_flag" | "range" => {
                self.full_range = Some(parse_full_range(val)?);
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// Parses a single cICP integer byte (`0..=255`).
pub fn parse_cicp_u8(val: &str, field_name: &str) -> Result<u8, ArgParseErr> {
    val.trim().parse::<u8>().map_err(|_| {
        ArgParseErr::with_msg(format!("invalid cicp {field_name} `{val}` (must be integer 0-255)"))
    })
}

/// Parses a cICP full-range flag (`1`/`true`/`full`/`pc` -> `true`, `0`/`false`/`narrow`/`limited`/`tv` -> `false`).
pub fn parse_full_range(val: &str) -> Result<bool, ArgParseErr> {
    match val.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "full" | "pc" | "yes" | "on" => Ok(true),
        "0" | "false" | "narrow" | "limited" | "tv" | "no" | "off" => Ok(false),
        other => Err(ArgParseErr::with_msg(format!(
            "invalid cicp full_range `{other}` (expected: true/false, 1/0, full/narrow/limited)"
        ))),
    }
}

/// Parses a named cICP preset such as `srgb`, `bt2020-pq`, `bt2020-hlg`, `display-p3`,
/// `display-p3-pq`, or `display-p3-hlg`.
#[must_use]
pub fn parse_cicp_preset(val: &str) -> Option<Cicp> {
    match val.trim().to_ascii_lowercase().replace('_', "-").as_str() {
        "srgb" => Some(Cicp::SRGB),
        "bt2020-pq" | "rec2020-pq" | "hdr10" => Some(Cicp::BT2020_PQ),
        "bt2020-hlg" | "rec2020-hlg" | "hlg" => Some(Cicp::BT2020_HLG),
        "display-p3" | "displayp3" | "p3" => Some(Cicp::DISPLAY_P3),
        "display-p3-pq" | "displayp3-pq" | "p3-pq" => Some(Cicp::DISPLAY_P3_PQ),
        "display-p3-hlg" | "displayp3-hlg" | "p3-hlg" => Some(Cicp::DISPLAY_P3_HLG),
        _ => None,
    }
}

/// Parses a 4-value cICP tuple separated by `,`, `:`, `/`, `-`, or `_`.
///
/// The 4th field accepts `0`/`1`/`true`/`false`/`full`/`narrow`/`limited`.
pub fn parse_cicp_tuple(val: &str) -> Result<Cicp, ArgParseErr> {
    let mut pieces = val
        .trim()
        .split(|c: char| matches!(c, ',' | ':' | '/' | '-' | '_') || c.is_ascii_whitespace())
        .filter(|s| !s.is_empty());
    let (Some(p1), Some(p2), Some(p3), Some(p4), None) =
        (pieces.next(), pieces.next(), pieces.next(), pieces.next(), pieces.next())
    else {
        return Err(ArgParseErr::with_msg("cicp requires 4 values"));
    };
    Ok(Cicp {
        primaries: parse_cicp_u8(p1, "primaries")?,
        transfer: parse_cicp_u8(p2, "transfer")?,
        matrix: parse_cicp_u8(p3, "matrix")?,
        full_range: parse_full_range(p4)?,
    })
}

// =============================================================================
// Automatic cICP detection from encoded image bytes + ICC metadata
// =============================================================================

/// Automatically detects cICP color metadata from encoded source bytes and/or an already-extracted
/// ICC profile.
///
/// Format-specific handling:
/// - **PNG**: `cICP` chunk > `iCCP` (ICC `cicp` tag or matrix/TRC match) > `sRGB` chunk.
/// - **AVIF**: Primary item `colr` (`nclx`) box + AV1 Sequence Header OBU `color_config()`
///   fallback > embedded ICC profile. Because `image`'s AVIF decoder always outputs full-range RGB,
///   the returned cICP reflects the decoded RGB buffer (`matrix = 0, full_range = true`).
/// - **JPEG**: `APP2` `ICC_PROFILE` (ICC `cicp` tag or matrix/TRC match). Because `zune-jpeg`
///   decodes YCbCr to RGB, `matrix` is normalized to `0`.
/// - **Other formats**: falls back to inspecting `icc` via `moxcms` if present.
#[must_use]
pub fn detect_cicp(bytes: &[u8], format: Option<ImageFormat>, icc: Option<&[u8]>) -> Option<Cicp> {
    match format {
        Some(ImageFormat::Png) => detect_png_cicp(bytes, icc),
        Some(ImageFormat::Avif) => detect_avif_cicp(bytes, icc),
        Some(ImageFormat::Jpeg) => detect_jpeg_cicp(bytes, icc),
        _ => icc.and_then(|profile| detect_cicp_from_icc(profile, false)),
    }
}

// -----------------------------------------------------------------------------
// PNG detection
// -----------------------------------------------------------------------------

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Detects cICP metadata from PNG bytes (and optionally pre-extracted `iCCP` bytes).
///
/// Follows W3C PNG Third Edition precedence: `cICP` > `iCCP` > `sRGB`.
#[must_use]
pub fn detect_png_cicp(bytes: &[u8], icc: Option<&[u8]>) -> Option<Cicp> {
    let mut has_srgb_chunk = false;

    if bytes.len() >= PNG_SIGNATURE.len() && bytes[..PNG_SIGNATURE.len()] == PNG_SIGNATURE {
        let mut pos = PNG_SIGNATURE.len();
        while let Some(header) = bytes.get(pos..pos + 8) {
            let len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
            let ctype = [header[4], header[5], header[6], header[7]];
            let Some(data_start) = pos.checked_add(8) else { break };
            let Some(data_end) = data_start.checked_add(len) else { break };
            let Some(next_pos) = data_end.checked_add(4) else { break };
            let Some(data) = bytes.get(data_start..data_end) else { break };
            if next_pos > bytes.len() {
                break;
            }

            match &ctype {
                b"cICP" if data.len() == 4 && data[3] <= 1 => {
                    return Some(Cicp {
                        primaries: data[0],
                        transfer: data[1],
                        matrix: data[2],
                        full_range: data[3] == 1,
                    });
                }
                b"sRGB" if data.len() == 1 => {
                    has_srgb_chunk = true;
                }
                b"IDAT" | b"IEND" => break,
                _ => {}
            }

            pos = next_pos;
        }
    }

    if let Some(icc_bytes) = icc.filter(|b| !b.is_empty())
        && let Some(cicp) = detect_cicp_from_icc(icc_bytes, false)
    {
        return Some(cicp);
    }

    if has_srgb_chunk { Some(Cicp::SRGB) } else { None }
}

// -----------------------------------------------------------------------------
// AVIF (ISOBMFF + AV1 Sequence Header OBU) detection
// -----------------------------------------------------------------------------

/// Detects cICP metadata from AVIF bytes (and optionally pre-extracted ICC bytes).
///
/// Follows AVIF §4.2 precedence for the primary image item (`pitm` + `ipma` + `ipco`):
/// 1. `colr` (`nclx`) box associated with the primary item.
/// 2. AV1 Sequence Header OBU `color_config()` (from `av1C` `configOBUs` or `iloc`-located
///    primary item bitstream) to supply missing or `Unspecified (2)` primaries/transfer values.
/// 3. Embedded ICC profile (`prof`/`rICC` or `icc`).
///
/// Because `image`'s AVIF decoder converts YUV (including limited/TV range) to full-range RGB,
/// the returned `Cicp` always carries `matrix = 0, full_range = true` matching the decoded pixels.
#[must_use]
pub fn detect_avif_cicp(bytes: &[u8], icc: Option<&[u8]>) -> Option<Cicp> {
    let parsed = parse_avif_meta(bytes);

    let mut primaries = parsed.nclx.map(|n| n.primaries).unwrap_or(2);
    let mut transfer = parsed.nclx.map(|n| n.transfer).unwrap_or(2);

    // Fill missing or Unspecified (2) primaries/transfer from the AV1 sequence header OBU.
    if primaries == 2 || transfer == 2 {
        let obu_color = parsed
            .av1c_config_obus
            .and_then(parse_av1_seq_hdr_color)
            .or_else(|| parsed.primary_coded_data.and_then(parse_av1_seq_hdr_color));

        if let Some((cp, tc)) = obu_color {
            if primaries == 2 && cp != 2 {
                primaries = cp;
            }
            if transfer == 2 && tc != 2 {
                transfer = tc;
            }
        }
    }

    if primaries != 2 || transfer != 2 {
        return Some(Cicp { primaries, transfer, matrix: 0, full_range: true });
    }

    let icc_slice = icc.filter(|b| !b.is_empty()).or(parsed.icc_from_colr);
    icc_slice.and_then(|profile| detect_cicp_from_icc(profile, true))
}

#[derive(Default)]
struct ParsedAvifMeta<'a> {
    nclx: Option<Cicp>,
    icc_from_colr: Option<&'a [u8]>,
    av1c_config_obus: Option<&'a [u8]>,
    primary_coded_data: Option<&'a [u8]>,
}

struct IsoBox<'a> {
    box_type: [u8; 4],
    payload: &'a [u8],
}

fn iter_iso_boxes(mut data: &[u8]) -> impl Iterator<Item = IsoBox<'_>> {
    std::iter::from_fn(move || {
        if data.len() < 8 {
            return None;
        }
        let size32 = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
        let box_type = [data[4], data[5], data[6], data[7]];

        let (header_len, total_size) = if size32 == 1 {
            let ext = data.get(8..16)?;
            let size64 = u64::from_be_bytes([
                ext[0], ext[1], ext[2], ext[3], ext[4], ext[5], ext[6], ext[7],
            ]);
            let total = usize::try_from(size64).ok()?;
            (16usize, total)
        } else if size32 == 0 {
            (8usize, data.len())
        } else {
            (8usize, size32 as usize)
        };

        if total_size < header_len || total_size > data.len() {
            return None;
        }

        let payload = &data[header_len..total_size];
        data = &data[total_size..];
        Some(IsoBox { box_type, payload })
    })
}

fn parse_avif_meta(bytes: &[u8]) -> ParsedAvifMeta<'_> {
    let mut out = ParsedAvifMeta::default();

    let Some(meta_box) = iter_iso_boxes(bytes).find(|b| &b.box_type == b"meta") else {
        return out;
    };
    // `meta` is a FullBox: 1-byte version + 3-byte flags precede its child boxes.
    let Some(meta_children) = meta_box.payload.get(4..) else {
        return out;
    };

    let mut primary_item_id: Option<u32> = None;
    let mut ipco_props: Vec<IsoBox<'_>> = Vec::new();
    let mut ipma_boxes: Vec<&[u8]> = Vec::new();
    let mut iloc_payload: Option<&[u8]> = None;
    let mut idat_payload: Option<&[u8]> = None;

    for child in iter_iso_boxes(meta_children) {
        match &child.box_type {
            b"pitm" => {
                primary_item_id = parse_pitm(child.payload);
            }
            b"iprp" => {
                for sub in iter_iso_boxes(child.payload) {
                    match &sub.box_type {
                        b"ipco" => {
                            ipco_props.extend(iter_iso_boxes(sub.payload));
                        }
                        b"ipma" => ipma_boxes.push(sub.payload),
                        _ => {}
                    }
                }
            }
            b"iloc" => iloc_payload = Some(child.payload),
            b"idat" => idat_payload = Some(child.payload),
            _ => {}
        }
    }

    // Collect 1-based property indices associated with the primary item.
    let mut primary_prop_indices: Vec<usize> = Vec::new();
    if let Some(pid) = primary_item_id {
        for ipma in &ipma_boxes {
            collect_ipma_indices(ipma, pid, &mut primary_prop_indices);
        }
    }

    if !primary_prop_indices.is_empty() {
        for &idx in &primary_prop_indices {
            if let Some(prop) = idx.checked_sub(1).and_then(|i| ipco_props.get(i)) {
                inspect_avif_prop(prop, &mut out);
            }
        }
    } else {
        // Fallback if `pitm` or `ipma` was omitted: inspect `ipco` in order.
        for prop in &ipco_props {
            inspect_avif_prop(prop, &mut out);
        }
    }

    if let (Some(pid), Some(iloc)) = (primary_item_id, iloc_payload) {
        out.primary_coded_data = locate_iloc_item(iloc, pid, bytes, idat_payload);
    }

    out
}

fn inspect_avif_prop<'a>(prop: &IsoBox<'a>, out: &mut ParsedAvifMeta<'a>) {
    match &prop.box_type {
        b"colr" => {
            if let Some(colour_type) = prop.payload.get(0..4) {
                match colour_type {
                    b"nclx" if out.nclx.is_none() => {
                        out.nclx = parse_nclx(prop.payload);
                    }
                    b"prof" | b"rICC" if out.icc_from_colr.is_none() => {
                        out.icc_from_colr = prop.payload.get(4..);
                    }
                    _ => {}
                }
            }
        }
        b"av1C" if out.av1c_config_obus.is_none() => {
            // AV1CodecConfigurationRecord has a 4-byte fixed header followed by configOBUs.
            if let Some(obus) = prop.payload.get(4..)
                && !obus.is_empty()
            {
                out.av1c_config_obus = Some(obus);
            }
        }
        _ => {}
    }
}

fn parse_pitm(payload: &[u8]) -> Option<u32> {
    let version = *payload.first()?;
    if version == 0 {
        let b = payload.get(4..6)?;
        Some(u32::from(u16::from_be_bytes([b[0], b[1]])))
    } else {
        let b = payload.get(4..8)?;
        Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
}

fn parse_nclx(colr_payload: &[u8]) -> Option<Cicp> {
    if colr_payload.len() < 11 || &colr_payload[0..4] != b"nclx" {
        return None;
    }
    let primaries_u16 = u16::from_be_bytes([colr_payload[4], colr_payload[5]]);
    let transfer_u16 = u16::from_be_bytes([colr_payload[6], colr_payload[7]]);
    let matrix_u16 = u16::from_be_bytes([colr_payload[8], colr_payload[9]]);
    let full_range = (colr_payload[10] & 0x80) != 0;

    Some(Cicp {
        primaries: u8::try_from(primaries_u16).ok()?,
        transfer: u8::try_from(transfer_u16).ok()?,
        matrix: u8::try_from(matrix_u16).ok()?,
        full_range,
    })
}

fn collect_ipma_indices(payload: &[u8], target_item_id: u32, out: &mut Vec<usize>) {
    if payload.len() < 8 {
        return;
    }
    let version = payload[0];
    let flags = u32::from_be_bytes([0, payload[1], payload[2], payload[3]]);
    let entry_count = u32::from_be_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let mut pos = 8usize;

    for _ in 0..entry_count {
        let item_id = if version < 1 {
            let Some(b) = payload.get(pos..pos + 2) else { return };
            pos += 2;
            u32::from(u16::from_be_bytes([b[0], b[1]]))
        } else {
            let Some(b) = payload.get(pos..pos + 4) else { return };
            pos += 4;
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        };

        let Some(&assoc_count) = payload.get(pos) else { return };
        pos += 1;

        for _ in 0..assoc_count {
            let prop_index = if (flags & 1) != 0 {
                let Some(b) = payload.get(pos..pos + 2) else { return };
                pos += 2;
                usize::from(u16::from_be_bytes([b[0], b[1]]) & 0x7FFF)
            } else {
                let Some(&b) = payload.get(pos) else { return };
                pos += 1;
                usize::from(b & 0x7F)
            };

            if item_id == target_item_id && prop_index > 0 {
                out.push(prop_index);
            }
        }
    }
}

fn read_be_uint(slice: &[u8], pos: &mut usize, byte_len: u8) -> Option<u64> {
    match byte_len {
        0 => Some(0),
        4 => {
            let b = slice.get(*pos..*pos + 4)?;
            *pos += 4;
            Some(u64::from(u32::from_be_bytes([b[0], b[1], b[2], b[3]])))
        }
        8 => {
            let b = slice.get(*pos..*pos + 8)?;
            *pos += 8;
            Some(u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        }
        _ => None,
    }
}

fn locate_iloc_item<'a>(
    payload: &[u8],
    target_item_id: u32,
    file_bytes: &'a [u8],
    idat_payload: Option<&'a [u8]>,
) -> Option<&'a [u8]> {
    if payload.len() < 8 {
        return None;
    }
    let version = payload[0];
    let offset_size = payload[4] >> 4;
    let length_size = payload[4] & 0x0F;
    let base_offset_size = payload[5] >> 4;
    let index_size = if version == 1 || version == 2 { payload[5] & 0x0F } else { 0 };

    let mut pos = 6usize;
    let item_count = if version < 2 {
        let b = payload.get(pos..pos + 2)?;
        pos += 2;
        u32::from(u16::from_be_bytes([b[0], b[1]]))
    } else if version == 2 {
        let b = payload.get(pos..pos + 4)?;
        pos += 4;
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    } else {
        return None;
    };

    for _ in 0..item_count {
        let item_id = if version < 2 {
            let b = payload.get(pos..pos + 2)?;
            pos += 2;
            u32::from(u16::from_be_bytes([b[0], b[1]]))
        } else {
            let b = payload.get(pos..pos + 4)?;
            pos += 4;
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        };

        let construction_method = if version == 1 || version == 2 {
            let b = payload.get(pos..pos + 2)?;
            pos += 2;
            u16::from_be_bytes([b[0], b[1]]) & 0x000F
        } else {
            0
        };

        let dref_bytes = payload.get(pos..pos + 2)?;
        pos += 2;
        let data_reference_index = u16::from_be_bytes([dref_bytes[0], dref_bytes[1]]);

        let base_offset = read_be_uint(payload, &mut pos, base_offset_size)?;
        let ec_bytes = payload.get(pos..pos + 2)?;
        pos += 2;
        let extent_count = u16::from_be_bytes([ec_bytes[0], ec_bytes[1]]);

        for extent_idx in 0..extent_count {
            if version == 1 || version == 2 {
                let _ = read_be_uint(payload, &mut pos, index_size)?;
            }
            let extent_offset = read_be_uint(payload, &mut pos, offset_size)?;
            let extent_length = read_be_uint(payload, &mut pos, length_size)?;

            if item_id == target_item_id && extent_idx == 0 && data_reference_index == 0 {
                let source = match construction_method {
                    0 => file_bytes,
                    1 => idat_payload?,
                    _ => return None,
                };
                let start = usize::try_from(base_offset.checked_add(extent_offset)?).ok()?;
                if extent_length == 0 {
                    return source.get(start..);
                }
                let len = usize::try_from(extent_length).ok()?;
                let end = start.checked_add(len)?;
                return source.get(start..end);
            }
        }
    }

    None
}

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bit(&mut self) -> Option<bool> {
        let byte_idx = self.bit_pos / 8;
        let bit_idx = 7 - (self.bit_pos % 8);
        let byte = *self.data.get(byte_idx)?;
        self.bit_pos += 1;
        Some(((byte >> bit_idx) & 1) != 0)
    }

    fn read_bits(&mut self, n: u8) -> Option<u32> {
        let mut acc = 0u32;
        for _ in 0..n {
            acc = (acc << 1) | u32::from(self.read_bit()?);
        }
        Some(acc)
    }

    fn skip_bits(&mut self, n: usize) -> Option<()> {
        let next = self.bit_pos.checked_add(n)?;
        if next > self.data.len().checked_mul(8)? {
            return None;
        }
        self.bit_pos = next;
        Some(())
    }

    /// Reads an AV1 unsigned variable-length code (AV1 spec §4.10.3).
    fn skip_uvlc(&mut self) -> Option<()> {
        let mut leading_zeros = 0usize;
        while !self.read_bit()? {
            leading_zeros += 1;
            if leading_zeros >= 32 {
                return Some(());
            }
        }
        self.skip_bits(leading_zeros)
    }
}

fn read_leb128(data: &[u8], pos: &mut usize) -> Option<usize> {
    let mut value = 0u64;
    for i in 0..8 {
        let byte = *data.get(*pos)?;
        *pos += 1;
        value |= u64::from(byte & 0x7F) << (i * 7);
        if (byte & 0x80) == 0 {
            return usize::try_from(value).ok();
        }
    }
    None
}

/// Scans an AV1 OBU stream for `OBU_SEQUENCE_HEADER` (type 1) and returns `(primaries, transfer)`.
fn parse_av1_seq_hdr_color(obus: &[u8]) -> Option<(u8, u8)> {
    const OBU_SEQUENCE_HEADER: u8 = 1;

    let mut pos = 0usize;
    while pos < obus.len() {
        let header = *obus.get(pos)?;
        pos += 1;
        if (header & 0x80) != 0 {
            // `obu_forbidden_bit` must be 0.
            return None;
        }
        let obu_type = (header >> 3) & 0x0F;
        let has_extension = (header & 0x04) != 0;
        let has_size = (header & 0x02) != 0;

        if has_extension {
            pos = pos.checked_add(1)?;
            if pos > obus.len() {
                return None;
            }
        }

        let payload_len =
            if has_size { read_leb128(obus, &mut pos)? } else { obus.len().saturating_sub(pos) };
        let end = pos.checked_add(payload_len)?;
        let payload = obus.get(pos..end)?;
        pos = end;

        if obu_type == OBU_SEQUENCE_HEADER {
            return parse_av1_seq_hdr_payload(payload);
        }
    }
    None
}

/// Parses an AV1 `sequence_header_obu()` payload (AV1 spec §5.5.1–§5.5.2) to extract
/// `(color_primaries, transfer_characteristics)`.
fn parse_av1_seq_hdr_payload(payload: &[u8]) -> Option<(u8, u8)> {
    let mut r = BitReader::new(payload);
    let seq_profile = r.read_bits(3)?;
    let _still_picture = r.read_bit()?;
    let reduced_still_picture_header = r.read_bit()?;

    if reduced_still_picture_header {
        // seq_level_idx[0]
        r.skip_bits(5)?;
    } else {
        let timing_info_present = r.read_bit()?;
        let mut decoder_model_info_present = false;
        let mut buffer_delay_length_minus_1 = 0usize;
        if timing_info_present {
            r.skip_bits(64)?; // num_units_in_display_tick + time_scale
            if r.read_bit()? {
                r.skip_uvlc()?; // num_ticks_per_picture_minus_1
            }
            decoder_model_info_present = r.read_bit()?;
            if decoder_model_info_present {
                buffer_delay_length_minus_1 = r.read_bits(5)? as usize;
                r.skip_bits(32 + 5 + 5)?;
            }
        }
        let initial_display_delay_present = r.read_bit()?;
        let operating_points_cnt_minus_1 = r.read_bits(5)?;
        for _ in 0..=operating_points_cnt_minus_1 {
            r.skip_bits(12)?; // operating_point_idc
            let seq_level_idx = r.read_bits(5)?;
            if seq_level_idx > 7 {
                r.skip_bits(1)?; // seq_tier
            }
            if decoder_model_info_present && r.read_bit()? {
                let n = buffer_delay_length_minus_1 + 1;
                r.skip_bits(n * 2 + 1)?;
            }
            if initial_display_delay_present && r.read_bit()? {
                r.skip_bits(4)?;
            }
        }
    }

    let frame_width_bits = (r.read_bits(4)? as usize) + 1;
    let frame_height_bits = (r.read_bits(4)? as usize) + 1;
    r.skip_bits(frame_width_bits + frame_height_bits)?;

    if !reduced_still_picture_header && r.read_bit()? {
        // frame_id_numbers_present_flag
        r.skip_bits(4 + 3)?;
    }

    r.skip_bits(3)?; // use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter

    if !reduced_still_picture_header {
        r.skip_bits(4)?; // interintra, masked, warped, dual_filter
        let enable_order_hint = r.read_bit()?;
        if enable_order_hint {
            r.skip_bits(2)?; // enable_jnt_comp, enable_ref_frame_mvs
        }
        let seq_force_screen_content_tools =
            if r.read_bit()? { 2u32 } else { u32::from(r.read_bit()?) };
        if seq_force_screen_content_tools > 0 && !r.read_bit()? {
            r.skip_bits(1)?; // seq_force_integer_mv
        }
        if enable_order_hint {
            r.skip_bits(3)?; // order_hint_bits_minus_1
        }
    }

    r.skip_bits(3)?; // enable_superres, enable_cdef, enable_restoration

    // color_config()
    let high_bitdepth = r.read_bit()?;
    if seq_profile == 2 && high_bitdepth {
        let _twelve_bit = r.read_bit()?;
    }
    if seq_profile != 1 {
        let _mono_chrome = r.read_bit()?;
    }
    let color_description_present = r.read_bit()?;
    if !color_description_present {
        return None;
    }
    let primaries = u8::try_from(r.read_bits(8)?).ok()?;
    let transfer = u8::try_from(r.read_bits(8)?).ok()?;
    let _matrix = r.read_bits(8)?;
    Some((primaries, transfer))
}

// -----------------------------------------------------------------------------
// JPEG detection
// -----------------------------------------------------------------------------

/// Detects cICP metadata from JPEG bytes (and optionally pre-extracted ICC bytes).
///
/// Inspects the embedded `APP2` `ICC_PROFILE` (ICC v4.4 `cicp` tag first, then matrix+TRC
/// identification for standard RGB profiles).
#[must_use]
pub fn detect_jpeg_cicp(bytes: &[u8], icc: Option<&[u8]>) -> Option<Cicp> {
    if let Some(icc_bytes) = icc.filter(|b| !b.is_empty()) {
        return detect_cicp_from_icc(icc_bytes, true);
    }
    let extracted = extract_jpeg_icc(bytes)?;
    detect_cicp_from_icc(&extracted, true)
}

/// Reassembles an embedded ICC profile from JPEG `APP2` (`0xFFE2`) `ICC_PROFILE\0` segments.
fn extract_jpeg_icc(bytes: &[u8]) -> Option<Vec<u8>> {
    const ICC_MARKER: &[u8] = b"ICC_PROFILE\0";

    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }

    let mut pos = 2usize;
    let mut chunks: Vec<(u8, &[u8])> = Vec::new();
    let mut expected_total: Option<u8> = None;

    while pos < bytes.len() {
        // Advance to marker prefix 0xFF.
        while pos < bytes.len() && bytes[pos] != 0xFF {
            pos += 1;
        }
        // Skip fill bytes 0xFF.
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        let marker = *bytes.get(pos)?;
        pos += 1;

        match marker {
            // Start of Scan / End of Image: metadata markers precede SOS.
            0xDA | 0xD9 => break,
            // Standalone markers with no length field (RST0..RST7, SOI, TEM).
            0x01 | 0xD0..=0xD8 => continue,
            _ => {}
        }

        let len_bytes = bytes.get(pos..pos + 2)?;
        let seg_len = usize::from(u16::from_be_bytes([len_bytes[0], len_bytes[1]]));
        if seg_len < 2 {
            break;
        }
        let payload_start = pos + 2;
        let payload_end = pos.checked_add(seg_len)?;
        let payload = bytes.get(payload_start..payload_end)?;
        pos = payload_end;

        if marker == 0xE2
            && payload.len() > ICC_MARKER.len() + 2
            && &payload[..ICC_MARKER.len()] == ICC_MARKER
        {
            let seq_no = payload[ICC_MARKER.len()];
            let total = payload[ICC_MARKER.len() + 1];
            if seq_no >= 1 && total >= 1 && seq_no <= total {
                expected_total.get_or_insert(total);
                if expected_total == Some(total) {
                    chunks.push((seq_no, &payload[ICC_MARKER.len() + 2..]));
                }
            }
        }
    }

    let total = usize::from(expected_total?);
    chunks.sort_by_key(|(seq, _)| *seq);
    chunks.dedup_by_key(|(seq, _)| *seq);
    if chunks.len() != total {
        return None;
    }

    let total_len: usize = chunks.iter().map(|(_, data)| data.len()).sum();
    let mut icc = Vec::with_capacity(total_len);
    for (_, data) in chunks {
        icc.extend_from_slice(data);
    }
    Some(icc)
}

// -----------------------------------------------------------------------------
// ICC profile -> cICP extraction (via `moxcms`)
// -----------------------------------------------------------------------------

/// Extracts cICP metadata from raw ICC profile bytes using `moxcms`.
///
/// 1. Prefers an explicit ICC v4.4 `cicp` tag (`profile.cicp`).
/// 2. Falls back to matching standard RGB primaries (BT.709/sRGB, BT.2020, Display P3, DCI P3)
///    and transfer curves (sRGB, PQ, HLG, Linear, BT.709) when no `cicp` tag is present.
///
/// When `decoded_as_rgb` is `true` (e.g. JPEG/AVIF where the codec decoder already converted
/// YCbCr to RGB), `matrix` is normalized to `0`.
#[must_use]
pub fn detect_cicp_from_icc(icc: &[u8], decoded_as_rgb: bool) -> Option<Cicp> {
    let profile = ColorProfile::new_from_slice(icc).ok()?;

    if let Some(c) = profile.cicp {
        let primaries = c.color_primaries as u8;
        let transfer = c.transfer_characteristics as u8;
        let raw_matrix = c.matrix_coefficients as u8;

        let primaries_valid = !matches!(
            c.color_primaries,
            CicpColorPrimaries::Reserved | CicpColorPrimaries::Unspecified
        );
        let transfer_valid = !matches!(
            c.transfer_characteristics,
            TransferCharacteristics::Reserved | TransferCharacteristics::Unspecified
        );

        if primaries_valid || transfer_valid {
            // Per ICC.1:2022 §10.2, RGB ICC profiles describe RGB pixel values (matrix = 0).
            // Some writers (including moxcms's default profile constructors) emit matrix = 1 and
            // full_range = false on RGB profiles; normalize those to full-range RGB.
            let is_rgb_profile = profile.color_space == DataColorSpace::Rgb;
            let (matrix, full_range) = if decoded_as_rgb || is_rgb_profile {
                let full_range = if raw_matrix == 0 { c.full_range } else { true };
                (0u8, full_range)
            } else {
                (raw_matrix, c.full_range)
            };
            return Some(Cicp { primaries, transfer, matrix, full_range });
        }
    }

    detect_cicp_from_icc_matrix_trc(&profile)
}

fn colorants_match(a: &ColorProfile, b: &ColorProfile) -> bool {
    const TOL: f64 = 0.005;
    let diffs = [
        (a.red_colorant.x - b.red_colorant.x).abs(),
        (a.red_colorant.y - b.red_colorant.y).abs(),
        (a.red_colorant.z - b.red_colorant.z).abs(),
        (a.green_colorant.x - b.green_colorant.x).abs(),
        (a.green_colorant.y - b.green_colorant.y).abs(),
        (a.green_colorant.z - b.green_colorant.z).abs(),
        (a.blue_colorant.x - b.blue_colorant.x).abs(),
        (a.blue_colorant.y - b.blue_colorant.y).abs(),
        (a.blue_colorant.z - b.blue_colorant.z).abs(),
    ];
    diffs.into_iter().all(|d| d <= TOL)
}

fn detect_primaries_from_colorants(profile: &ColorProfile) -> Option<u8> {
    let candidates: [(u8, ColorProfile); 4] = [
        (1, ColorProfile::new_srgb()),
        (9, ColorProfile::new_bt2020()),
        (12, ColorProfile::new_display_p3()),
        (11, ColorProfile::new_dci_p3()),
    ];
    for (code, reference) in &candidates {
        if colorants_match(profile, reference) {
            return Some(*code);
        }
    }
    None
}

fn detect_transfer_from_trc(profile: &ColorProfile) -> Option<u8> {
    const SAMPLES: [f32; 10] = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 1.0];
    const TOL: f32 = 0.008;

    let red = profile.red_trc.as_ref()?.make_linear_evaluator().ok()?;
    let green = profile.green_trc.as_ref()?.make_linear_evaluator().ok()?;
    let blue = profile.blue_trc.as_ref()?.make_linear_evaluator().ok()?;

    // Verify all 3 RGB channels share essentially the same transfer curve.
    let mut red_vals = [0.0f32; SAMPLES.len()];
    for (idx, &x) in SAMPLES.iter().enumerate() {
        let rv = red.evaluate_value(x);
        let gv = green.evaluate_value(x);
        let bv = blue.evaluate_value(x);
        if (rv - gv).abs() > TOL || (rv - bv).abs() > TOL {
            return None;
        }
        red_vals[idx] = rv;
    }

    let candidates = [
        (13u8, TransferCharacteristics::Srgb),
        (16u8, TransferCharacteristics::Smpte2084),
        (18u8, TransferCharacteristics::Hlg),
        (8u8, TransferCharacteristics::Linear),
        (1u8, TransferCharacteristics::Bt709),
    ];

    for (code, tc) in candidates {
        let Ok(ref_eval) = ToneReprCurve::make_cicp_linear_evaluator(tc) else {
            continue;
        };
        let all_match = SAMPLES
            .iter()
            .zip(red_vals)
            .all(|(&x, actual)| (actual - ref_eval.evaluate_value(x)).abs() <= TOL);
        if all_match {
            return Some(code);
        }
    }

    let hlg_profile = ColorProfile::new_bt2020_hlg();
    if let Some(hlg_trc) = &hlg_profile.red_trc
        && let Ok(ref_eval) = hlg_trc.make_linear_evaluator()
        && SAMPLES
            .iter()
            .zip(red_vals)
            .all(|(&x, actual)| (actual - ref_eval.evaluate_value(x)).abs() <= TOL)
    {
        return Some(18);
    }

    None
}

fn detect_cicp_from_icc_matrix_trc(profile: &ColorProfile) -> Option<Cicp> {
    if profile.color_space != DataColorSpace::Rgb {
        return None;
    }
    let primaries = detect_primaries_from_colorants(profile)?;
    let transfer = detect_transfer_from_trc(profile)?;
    Some(Cicp { primaries, transfer, matrix: 0, full_range: true })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_png_chunk(ctype: &[u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(ctype);
        out.extend_from_slice(data);
        out.extend_from_slice(&0u32.to_be_bytes());
        out
    }

    fn make_iso_box(btype: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let total = (8 + payload.len()) as u32;
        let mut out = Vec::with_capacity(total as usize);
        out.extend_from_slice(&total.to_be_bytes());
        out.extend_from_slice(btype);
        out.extend_from_slice(payload);
        out
    }

    fn make_full_box(btype: &[u8; 4], version: u8, flags: [u8; 3], payload: &[u8]) -> Vec<u8> {
        let mut body = Vec::with_capacity(4 + payload.len());
        body.push(version);
        body.extend_from_slice(&flags);
        body.extend_from_slice(payload);
        make_iso_box(btype, &body)
    }

    #[test]
    fn parse_cicp_override_variants() {
        let kv_spaces =
            CicpOverride::parse_arg("primaries=9 transfer=16 matrix=0 full_range=true").unwrap();
        assert_eq!(kv_spaces, CicpOverride::from_cicp(Cicp::BT2020_PQ));

        let kv_commas =
            CicpOverride::parse_arg("primaries=12,transfer=18,matrix=0,full_range=false").unwrap();
        assert_eq!(
            kv_commas,
            CicpOverride {
                primaries: Some(12),
                transfer: Some(18),
                matrix: Some(0),
                full_range: Some(false),
            }
        );

        let partial = CicpOverride::parse_arg("transfer=18,full_range=narrow").unwrap();
        assert_eq!(
            partial.apply(Cicp::BT2020_PQ),
            Cicp { primaries: 9, transfer: 18, matrix: 0, full_range: false }
        );

        let tuple = CicpOverride::parse_arg("9:16:0:1").unwrap();
        assert_eq!(tuple, CicpOverride::from_cicp(Cicp::BT2020_PQ));

        let preset = CicpOverride::parse_arg("display-p3-hlg").unwrap();
        assert_eq!(preset, CicpOverride::from_cicp(Cicp::DISPLAY_P3_HLG));

        assert!(CicpOverride::parse_arg("auto").unwrap().is_empty());
        assert!(CicpOverride::parse_arg("9,16,0,2").is_err());
    }

    #[test]
    fn png_detects_cicp_chunk_over_srgb() {
        let mut png = Vec::from(PNG_SIGNATURE);
        png.extend_from_slice(&make_png_chunk(b"IHDR", &[0u8; 13]));
        png.extend_from_slice(&make_png_chunk(b"sRGB", &[0]));
        png.extend_from_slice(&make_png_chunk(b"cICP", &[9, 16, 0, 1]));
        png.extend_from_slice(&make_png_chunk(b"IDAT", &[]));
        png.extend_from_slice(&make_png_chunk(b"IEND", &[]));

        assert_eq!(detect_png_cicp(&png, None), Some(Cicp::BT2020_PQ));
    }

    #[test]
    fn png_detects_narrow_range_cicp_chunk() {
        let mut png = Vec::from(PNG_SIGNATURE);
        png.extend_from_slice(&make_png_chunk(b"IHDR", &[0u8; 13]));
        png.extend_from_slice(&make_png_chunk(b"cICP", &[9, 18, 0, 0]));
        png.extend_from_slice(&make_png_chunk(b"IDAT", &[]));

        assert_eq!(
            detect_png_cicp(&png, None),
            Some(Cicp { primaries: 9, transfer: 18, matrix: 0, full_range: false })
        );
    }

    #[test]
    fn png_falls_back_to_srgb_chunk() {
        let mut png = Vec::from(PNG_SIGNATURE);
        png.extend_from_slice(&make_png_chunk(b"IHDR", &[0u8; 13]));
        png.extend_from_slice(&make_png_chunk(b"sRGB", &[0]));
        png.extend_from_slice(&make_png_chunk(b"IDAT", &[]));

        assert_eq!(detect_png_cicp(&png, None), Some(Cicp::SRGB));
    }

    #[test]
    fn avif_detects_primary_item_nclx_ignoring_alpha_item() {
        // Property #1: colr nclx for alpha/aux item (sRGB)
        let mut colr_alpha = Vec::from(*b"nclx");
        colr_alpha.extend_from_slice(&1u16.to_be_bytes());
        colr_alpha.extend_from_slice(&13u16.to_be_bytes());
        colr_alpha.extend_from_slice(&0u16.to_be_bytes());
        colr_alpha.push(0x80);
        let prop1 = make_iso_box(b"colr", &colr_alpha);

        // Property #2: colr nclx for primary item (BT.2020 PQ, YCbCr BT.2020 NCL, limited range)
        let mut colr_primary = Vec::from(*b"nclx");
        colr_primary.extend_from_slice(&9u16.to_be_bytes());
        colr_primary.extend_from_slice(&16u16.to_be_bytes());
        colr_primary.extend_from_slice(&9u16.to_be_bytes());
        colr_primary.push(0x00);
        let prop2 = make_iso_box(b"colr", &colr_primary);

        let mut ipco_body = Vec::new();
        ipco_body.extend_from_slice(&prop1);
        ipco_body.extend_from_slice(&prop2);
        let ipco = make_iso_box(b"ipco", &ipco_body);

        // ipma: item 1 -> prop 2; item 2 -> prop 1
        let mut ipma_body = Vec::new();
        ipma_body.extend_from_slice(&2u32.to_be_bytes()); // entry_count = 2
        ipma_body.extend_from_slice(&1u16.to_be_bytes()); // item_id = 1 (primary)
        ipma_body.push(1); // association_count = 1
        ipma_body.push(2); // prop index 2
        ipma_body.extend_from_slice(&2u16.to_be_bytes()); // item_id = 2 (aux)
        ipma_body.push(1);
        ipma_body.push(1); // prop index 1
        let ipma = make_full_box(b"ipma", 0, [0, 0, 0], &ipma_body);

        let mut iprp_body = Vec::new();
        iprp_body.extend_from_slice(&ipco);
        iprp_body.extend_from_slice(&ipma);
        let iprp = make_iso_box(b"iprp", &iprp_body);

        let pitm = make_full_box(b"pitm", 0, [0, 0, 0], &1u16.to_be_bytes());

        let mut meta_body = Vec::new();
        meta_body.extend_from_slice(&pitm);
        meta_body.extend_from_slice(&iprp);
        let meta = make_full_box(b"meta", 0, [0, 0, 0], &meta_body);

        let ftyp = make_iso_box(b"ftyp", b"avif\0\0\0\0avifmif1");
        let mut avif = Vec::new();
        avif.extend_from_slice(&ftyp);
        avif.extend_from_slice(&meta);

        // Decoded AVIF pixels are full-range RGB even when bitstream was BT.2020 NCL limited range.
        assert_eq!(detect_avif_cicp(&avif, None), Some(Cicp::BT2020_PQ));
    }

    #[test]
    fn av1_seq_hdr_obu_extracts_primaries_and_transfer() {
        // Minimal reduced_still_picture_header AV1 sequence header OBU:
        // seq_profile=0 (3b), still_picture=1 (1b), reduced=1 (1b), seq_level_idx=0 (5b),
        // frame_width_bits_minus_1=0 (4b), frame_height_bits_minus_1=0 (4b),
        // max_w=0 (1b), max_h=0 (1b),
        // use_128=0, filter_intra=0, intra_edge=0 (3b),
        // superres=0, cdef=0, restoration=0 (3b),
        // high_bitdepth=1 (1b), mono_chrome=0 (1b), color_desc_present=1 (1b),
        // primaries=9 (8b), transfer=16 (8b), matrix=9 (8b), color_range=1 (1b)
        let mut bits: Vec<bool> = Vec::new();
        let push_bits = |bits: &mut Vec<bool>, val: u32, n: u8| {
            for i in (0..n).rev() {
                bits.push(((val >> i) & 1) != 0);
            }
        };
        push_bits(&mut bits, 0, 3); // seq_profile = 0
        push_bits(&mut bits, 1, 1); // still_picture = 1
        push_bits(&mut bits, 1, 1); // reduced_still_picture_header = 1
        push_bits(&mut bits, 0, 5); // seq_level_idx[0]
        push_bits(&mut bits, 0, 4); // frame_width_bits_minus_1 = 0 -> 1 bit
        push_bits(&mut bits, 0, 4); // frame_height_bits_minus_1 = 0 -> 1 bit
        push_bits(&mut bits, 0, 1); // max_frame_width_minus_1
        push_bits(&mut bits, 0, 1); // max_frame_height_minus_1
        push_bits(&mut bits, 0, 3); // superblock, filter_intra, intra_edge
        push_bits(&mut bits, 0, 3); // superres, cdef, restoration
        push_bits(&mut bits, 1, 1); // high_bitdepth = 1
        push_bits(&mut bits, 0, 1); // mono_chrome = 0
        push_bits(&mut bits, 1, 1); // color_description_present_flag = 1
        push_bits(&mut bits, 9, 8); // primaries = BT.2020
        push_bits(&mut bits, 16, 8); // transfer = PQ
        push_bits(&mut bits, 9, 8); // matrix = BT.2020 NCL
        push_bits(&mut bits, 1, 1); // color_range = full

        let mut payload = vec![0u8; bits.len().div_ceil(8)];
        for (i, bit) in bits.into_iter().enumerate() {
            if bit {
                payload[i / 8] |= 1 << (7 - (i % 8));
            }
        }

        // OBU header: forbidden=0, type=1 (SEQ_HDR), extension=0, has_size=1, reserved=0 -> 0x0A
        let mut obu = vec![0x0A, payload.len() as u8];
        obu.extend_from_slice(&payload);

        assert_eq!(parse_av1_seq_hdr_color(&obu), Some((9, 16)));
    }

    #[test]
    fn icc_detects_explicit_cicp_and_matrix_trc_fallbacks() {
        // 1. Explicit cicp tag (BT.2020 PQ)
        let pq_icc = Cicp::BT2020_PQ.to_moxcms_profile().unwrap().encode().unwrap();
        assert_eq!(detect_cicp_from_icc(&pq_icc, true), Some(Cicp::BT2020_PQ));

        // 2. Display P3 HLG via ColorProfile::new_from_cicp
        let p3_hlg_icc = Cicp::DISPLAY_P3_HLG.to_moxcms_profile().unwrap().encode().unwrap();
        assert_eq!(detect_cicp_from_icc(&p3_hlg_icc, true), Some(Cicp::DISPLAY_P3_HLG));

        // 3. Matrix+TRC fallback without cicp tag (Display P3)
        let mut p3 = ColorProfile::new_display_p3();
        p3.cicp = None;
        let p3_bytes = p3.encode().unwrap();
        assert_eq!(detect_cicp_from_icc(&p3_bytes, true), Some(Cicp::DISPLAY_P3));

        // 4. Matrix+TRC fallback without cicp tag (BT.2020 HLG)
        let mut hlg = ColorProfile::new_bt2020_hlg();
        hlg.cicp = None;
        let hlg_bytes = hlg.encode().unwrap();
        assert_eq!(detect_cicp_from_icc(&hlg_bytes, true), Some(Cicp::BT2020_HLG));

        // 5. Adobe RGB has no H.273 primaries code point -> must return None (no false match!)
        let mut adobe = ColorProfile::new_adobe_rgb();
        adobe.cicp = None;
        let adobe_bytes = adobe.encode().unwrap();
        assert_eq!(detect_cicp_from_icc(&adobe_bytes, true), None);
    }
}
