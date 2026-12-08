use crate::{
    arg_parse_err::ArgParseErr,
    cicp::{
        Cicp, CicpOverride, parse_cicp_preset, parse_cicp_tuple, parse_cicp_u8, parse_full_range,
    },
    error::MagickError,
    image::Image,
    wm_err,
};
use gainforge::{
    AgxCustomLook, AgxLook, CommonToneMapperParameters, FilmicSplineParameters, ForgeError,
    GainHdrMetadata, GamutClipping, JzazbzToneMapperParameters, MappingColorSpace,
    RgbToneMapperParameters, ToneMappingMethod, create_tone_mapper_rgb, create_tone_mapper_rgb16,
    create_tone_mapper_rgba, create_tone_mapper_rgba16,
};
use image::{
    DynamicImage, ImageBuffer, Luma, LumaA, Rgb as ImgRgb, Rgb32FImage, RgbImage, Rgba as ImgRgba,
    Rgba32FImage, RgbaImage,
};
use moxcms::{ColorProfile, Rgb};
use rayon::prelude::*;

// -----------------------------------------------------------------------------
// Configuration data-model
// -----------------------------------------------------------------------------

/// All knobs for the Blender Filmic / Darktable-style spline tone mapper.
/// Defaults follow the `Default` impl in `gainforge::FilmicSplineParameters`.
#[derive(Debug, Clone, PartialEq)]
pub struct FilmicSplineConfig {
    pub output_power: f32,
    pub latitude: f32,           // 0.01 .. 99     -- 33.0
    pub white_point_source: f32, // 0.1  .. 16     -- 3.0
    pub black_point_source: f32, // -16  .. -0.1   -- -8.0
    pub contrast: f32,           // 0    .. 5      -- 1.18
    pub black_point_target: f32, // 0    .. 20     -- 0.01517634
    pub grey_point_target: f32,  // 1    .. 50     -- 18.45
    pub white_point_target: f32, // 0    .. 1600   -- 100.0
    pub balance: f32,            // -50  .. 50     -- 0.0
    pub saturation: f32,         // -200 .. 200    -- 0.0
}

impl Default for FilmicSplineConfig {
    fn default() -> Self {
        // Mirror gainforge's own defaults so we never silently drift from the
        // crate when it retunes them.
        let d = FilmicSplineParameters::default();
        Self {
            output_power: d.output_power,
            latitude: d.latitude,
            white_point_source: d.white_point_source,
            black_point_source: d.black_point_source,
            contrast: d.contrast,
            black_point_target: d.black_point_target,
            grey_point_target: d.grey_point_target,
            white_point_target: d.white_point_target,
            balance: d.balance,
            saturation: d.saturation,
        }
    }
}

impl FilmicSplineConfig {
    /// Range-checks every knob against the documented gainforge limits so an
    /// out-of-range value fails at parse time instead of producing garbage or
    /// panicking deep inside the mapper.
    fn validate(&self) -> Result<(), ArgParseErr> {
        check_positive_finite(self.output_power, "fs_output_power must be positive and finite")?;
        check_range(self.latitude, 0.01, 99.0, "fs_latitude out of range (0.01 .. 99)")?;
        check_range(
            self.white_point_source,
            0.1,
            16.0,
            "fs_white_source out of range (0.1 .. 16)",
        )?;
        check_range(
            self.black_point_source,
            -16.0,
            -0.1,
            "fs_black_source out of range (-16 .. -0.1)",
        )?;
        check_range(self.contrast, 0.0, 5.0, "fs_contrast out of range (0 .. 5)")?;
        check_range(self.black_point_target, 0.0, 20.0, "fs_black_target out of range (0 .. 20)")?;
        check_range(self.grey_point_target, 1.0, 50.0, "fs_grey_target out of range (1 .. 50)")?;
        check_range(
            self.white_point_target,
            0.0,
            1600.0,
            "fs_white_target out of range (0 .. 1600)",
        )?;
        if self.black_point_target >= self.grey_point_target {
            return Err(ArgParseErr::with_msg("fs_black_target must be less than fs_grey_target"));
        }
        if self.grey_point_target >= self.white_point_target {
            return Err(ArgParseErr::with_msg("fs_grey_target must be less than fs_white_target"));
        }
        check_range(self.balance, -50.0, 50.0, "fs_balance out of range (-50 .. 50)")?;
        check_range(self.saturation, -200.0, 200.0, "fs_saturation out of range (-200 .. 200)")?;
        Ok(())
    }
}

/// Pre-parsed form of `AgxCustomLook`: each per-channel value may be either a
/// single f32 (broadcast) or `r:g:b` triple.  Conversion to the gainforge
/// `Rgb<f32>` type happens at call time.
#[derive(Debug, Clone, PartialEq)]
pub struct AgxCustomLookConfig {
    pub slope: [f32; 3],
    pub power: [f32; 3],
    pub saturation: [f32; 3],
    pub offset: [f32; 3],
}

impl Default for AgxCustomLookConfig {
    fn default() -> Self {
        Self {
            slope: [1.0, 1.0, 1.0],
            power: [1.0, 1.0, 1.0],
            saturation: [1.0, 1.0, 1.0],
            offset: [0.0, 0.0, 0.0],
        }
    }
}

impl AgxCustomLookConfig {
    /// gainforge doesn't publish hard ranges for the ASC-CDL-style AgX knobs,
    /// so we apply conservative sanity limits: every value must be finite,
    /// slope/saturation non-negative, and power strictly positive (a zero or
    /// negative exponent is degenerate). Offset may be any finite value.
    fn validate(&self) -> Result<(), ArgParseErr> {
        for &v in &self.slope {
            if !v.is_finite() || v < 0.0 {
                return Err(ArgParseErr::with_msg("agx_slope values must be finite and >= 0"));
            }
        }
        for &v in &self.power {
            if !v.is_finite() || v <= 0.0 {
                return Err(ArgParseErr::with_msg("agx_power values must be finite and > 0"));
            }
        }
        for &v in &self.saturation {
            if !v.is_finite() || v < 0.0 {
                return Err(ArgParseErr::with_msg("agx_saturation values must be finite and >= 0"));
            }
        }
        for &v in &self.offset {
            if !v.is_finite() {
                return Err(ArgParseErr::with_msg("agx_offset values must be finite"));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TonemapConfig {
    /// Optional cICP overrides applied on top of the auto-detected source cICP.
    /// When empty (default), uses the cICP detected from PNG/AVIF/JPEG metadata and falls back
    /// to BT.2020 PQ full range (`9,16,0,1`) when no cICP metadata is present.
    pub cicp: CicpOverride,
    /// Source content peak luminance in nits (cd/m^2).
    pub nits: f32,
    /// Output (display) target peak luminance in nits, defaults to 100 (SDR).
    pub display_max_brightness: f32,
    /// Tone-mapping algorithm (case-insensitive).
    pub method: String,
    /// Linear exposure multiplier applied *during* tone mapping.
    pub exposure: f32,
    /// Which color space the mapper operates in: `rgb`, `yrg`, or `jzazbz`.
    pub color_space: String,
    /// `noclip` (default) or `clip`.
    pub gamut_clipping: String,
    /// `ExtendedReinhard` max luma.
    pub max_luma: f32,
    /// `Jzazbz` content brightness in nits; if `None` we reuse `nits`.
    pub content_brightness: Option<f32>,
    /// Filmic-spline parameters.
    pub filmic_spline: FilmicSplineConfig,
    /// `AgxLook` preset name (`default`/`punchy`/`golden`/`custom`).
    pub agx_look: String,
    /// Per-channel AgX custom look values.
    pub agx_custom: AgxCustomLookConfig,
}

impl Default for TonemapConfig {
    fn default() -> Self {
        Self {
            cicp: CicpOverride::default(), // auto-detect from source file, fallback BT.2020 PQ
            nits: 1000.0,                  // default content peak nits
            display_max_brightness: 100.0, // SDR target
            method: "itu2408".to_string(),
            exposure: 1.0,
            color_space: "yrg".to_string(),
            gamut_clipping: "noclip".to_string(),
            max_luma: 3.0,
            content_brightness: None,
            filmic_spline: FilmicSplineConfig::default(),
            agx_look: "default".to_string(),
            agx_custom: AgxCustomLookConfig::default(),
        }
    }
}

impl TonemapConfig {
    /// Parse from string format:
    /// ```text
    /// cicp=9,16,0,1,nits=1000,tonemapping=itu2408,exposure=1.2,colorspace=yrg
    /// ```
    /// Or the literal `default`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let s = s.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("default") {
            return Ok(Self::default());
        }

        let mut config = Self::default();
        let mut custom_agx_specified = false;
        let mut explicit_agx_look = false;
        let mut parts = s.split(|c: char| c == ',' || c.is_ascii_whitespace());

        while let Some(part) = parts.next() {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }

            if let Some(val) = part.strip_prefix("cicp=") {
                let val = val.trim();
                if val.eq_ignore_ascii_case("auto") {
                    config.cicp = CicpOverride::default();
                } else if let Some(preset) = parse_cicp_preset(val) {
                    preset.validate_for_rgb_arg()?;
                    config.cicp = CicpOverride::from_cicp(preset);
                } else {
                    let cicp = if val.contains([':', '/', '-', '_']) {
                        parse_cicp_tuple(val)?
                    } else {
                        let p1 = parse_cicp_u8(val, "primaries")?;
                        let p2_val = parts
                            .next()
                            .ok_or_else(|| ArgParseErr::with_msg("cicp requires 4 values"))?;
                        let p2 = parse_cicp_u8(p2_val, "transfer")?;
                        let p3_val = parts
                            .next()
                            .ok_or_else(|| ArgParseErr::with_msg("cicp requires 4 values"))?;
                        let p3 = parse_cicp_u8(p3_val, "matrix")?;
                        let p4_val = parts
                            .next()
                            .ok_or_else(|| ArgParseErr::with_msg("cicp requires 4 values"))?;
                        let p4 = parse_full_range(p4_val)?;
                        Cicp { primaries: p1, transfer: p2, matrix: p3, full_range: p4 }
                    };

                    // Reject unsupported/ill-formed cICP now, before we spend
                    // CPU decoding an image we can't tone-map anyway.
                    cicp.validate_for_rgb_arg()?;
                    config.cicp = CicpOverride::from_cicp(cicp);
                }
            } else if config.cicp.apply_kv_token(part)? {
                // Individual cICP field override (`primaries=`, `transfer=`, `matrix=`, `full_range=`).
            } else if let Some(val) = part.strip_prefix("nits=") {
                config.nits = parse_f32(val, "invalid nits value (must be float)")?;
            } else if let Some(val) = part
                .strip_prefix("tonemapping=")
                .or_else(|| part.strip_prefix("method="))
                .or_else(|| part.strip_prefix("tm="))
            {
                config.method = normalize_ident(val);
            } else if let Some(val) =
                part.strip_prefix("exposure=").or_else(|| part.strip_prefix("exp="))
            {
                config.exposure = parse_f32(val, "invalid exposure value (must be float)")?;
            } else if let Some(val) = part
                .strip_prefix("colorspace=")
                .or_else(|| part.strip_prefix("color_space="))
                .or_else(|| part.strip_prefix("color-space="))
                .or_else(|| part.strip_prefix("cs="))
            {
                config.color_space = normalize_ident(val);
            } else if let Some(val) = part
                .strip_prefix("gamut_clipping=")
                .or_else(|| part.strip_prefix("gamut-clipping="))
                .or_else(|| part.strip_prefix("gamutclipping="))
                .or_else(|| part.strip_prefix("gc="))
            {
                config.gamut_clipping = normalize_ident(val);
            } else if let Some(val) = part
                .strip_prefix("max_luma=")
                .or_else(|| part.strip_prefix("max-luma="))
                .or_else(|| part.strip_prefix("maxluma="))
            {
                config.max_luma = parse_f32(val, "invalid max_luma value (must be float)")?;
            } else if let Some(val) = part
                .strip_prefix("content_brightness=")
                .or_else(|| part.strip_prefix("content-brightness="))
                .or_else(|| part.strip_prefix("contentbrightness="))
                .or_else(|| part.strip_prefix("cb="))
            {
                config.content_brightness =
                    Some(parse_f32(val, "invalid content_brightness value (must be float)")?);
            } else if let Some(val) = part
                .strip_prefix("display_max_brightness=")
                .or_else(|| part.strip_prefix("display-max-brightness="))
                .or_else(|| part.strip_prefix("displaymaxbrightness="))
                .or_else(|| part.strip_prefix("display_nits="))
                .or_else(|| part.strip_prefix("display-nits="))
                .or_else(|| part.strip_prefix("display_brightness="))
            {
                config.display_max_brightness =
                    parse_f32(val, "invalid display_max_brightness value (must be float)")?;
            // --- Filmic Spline parameters ---
            } else if let Some(val) = part
                .strip_prefix("fs_output_power=")
                .or_else(|| part.strip_prefix("fs-output-power="))
            {
                config.filmic_spline.output_power =
                    parse_f32(val, "invalid fs_output_power value (must be float)")?;
            } else if let Some(val) =
                part.strip_prefix("fs_latitude=").or_else(|| part.strip_prefix("fs-latitude="))
            {
                config.filmic_spline.latitude =
                    parse_f32(val, "invalid fs_latitude value (must be float)")?;
            } else if let Some(val) = part
                .strip_prefix("fs_white_source=")
                .or_else(|| part.strip_prefix("fs_white_point_source="))
                .or_else(|| part.strip_prefix("fs-white-source="))
                .or_else(|| part.strip_prefix("fs-white-point-source="))
            {
                config.filmic_spline.white_point_source =
                    parse_f32(val, "invalid fs_white_source value (must be float)")?;
            } else if let Some(val) = part
                .strip_prefix("fs_black_source=")
                .or_else(|| part.strip_prefix("fs_black_point_source="))
                .or_else(|| part.strip_prefix("fs-black-source="))
                .or_else(|| part.strip_prefix("fs-black-point-source="))
            {
                config.filmic_spline.black_point_source =
                    parse_f32(val, "invalid fs_black_source value (must be float)")?;
            } else if let Some(val) =
                part.strip_prefix("fs_contrast=").or_else(|| part.strip_prefix("fs-contrast="))
            {
                config.filmic_spline.contrast =
                    parse_f32(val, "invalid fs_contrast value (must be float)")?;
            } else if let Some(val) = part
                .strip_prefix("fs_black_target=")
                .or_else(|| part.strip_prefix("fs_black_point_target="))
                .or_else(|| part.strip_prefix("fs-black-target="))
                .or_else(|| part.strip_prefix("fs-black-point-target="))
            {
                config.filmic_spline.black_point_target =
                    parse_f32(val, "invalid fs_black_target value (must be float)")?;
            } else if let Some(val) = part
                .strip_prefix("fs_grey_target=")
                .or_else(|| part.strip_prefix("fs_gray_target="))
                .or_else(|| part.strip_prefix("fs_grey_point_target="))
                .or_else(|| part.strip_prefix("fs_gray_point_target="))
                .or_else(|| part.strip_prefix("fs-grey-target="))
                .or_else(|| part.strip_prefix("fs-gray-target="))
                .or_else(|| part.strip_prefix("fs-grey-point-target="))
                .or_else(|| part.strip_prefix("fs-gray-point-target="))
            {
                config.filmic_spline.grey_point_target =
                    parse_f32(val, "invalid fs_grey_target value (must be float)")?;
            } else if let Some(val) = part
                .strip_prefix("fs_white_target=")
                .or_else(|| part.strip_prefix("fs_white_point_target="))
                .or_else(|| part.strip_prefix("fs-white-target="))
                .or_else(|| part.strip_prefix("fs-white-point-target="))
            {
                config.filmic_spline.white_point_target =
                    parse_f32(val, "invalid fs_white_target value (must be float)")?;
            } else if let Some(val) =
                part.strip_prefix("fs_balance=").or_else(|| part.strip_prefix("fs-balance="))
            {
                config.filmic_spline.balance =
                    parse_f32(val, "invalid fs_balance value (must be float)")?;
            } else if let Some(val) =
                part.strip_prefix("fs_saturation=").or_else(|| part.strip_prefix("fs-saturation="))
            {
                config.filmic_spline.saturation =
                    parse_f32(val, "invalid fs_saturation value (must be float)")?;
            // --- Agx look & custom overrides ---
            } else if let Some(val) =
                part.strip_prefix("agx_look=").or_else(|| part.strip_prefix("agx-look="))
            {
                config.agx_look = normalize_ident(val);
                explicit_agx_look = true;
            } else if let Some(val) =
                part.strip_prefix("agx_slope=").or_else(|| part.strip_prefix("agx-slope="))
            {
                config.agx_custom.slope = parse_rgb3(val, "invalid agx_slope value")?;
                custom_agx_specified = true;
            } else if let Some(val) =
                part.strip_prefix("agx_power=").or_else(|| part.strip_prefix("agx-power="))
            {
                config.agx_custom.power = parse_rgb3(val, "invalid agx_power value")?;
                custom_agx_specified = true;
            } else if let Some(val) = part
                .strip_prefix("agx_saturation=")
                .or_else(|| part.strip_prefix("agx-saturation="))
            {
                config.agx_custom.saturation = parse_rgb3(val, "invalid agx_saturation value")?;
                custom_agx_specified = true;
            } else if let Some(val) =
                part.strip_prefix("agx_offset=").or_else(|| part.strip_prefix("agx-offset="))
            {
                config.agx_custom.offset = parse_rgb3(val, "invalid agx_offset value")?;
                custom_agx_specified = true;
            } else {
                return Err(ArgParseErr::with_msg(
                    "unknown tonemap parameter. Expected cicp, primaries, transfer, matrix, \
                     full_range, nits, tonemapping, exposure, colorspace, \
                     gamut_clipping, max_luma, content_brightness, display_max_brightness, \
                     fs_* (filmic spline), agx_look, agx_slope, agx_power, agx_saturation, or agx_offset",
                ));
            }
        }

        validate_cicp_override(&config.cicp)?;

        if custom_agx_specified && !explicit_agx_look {
            config.agx_look = "custom".to_string();
        }

        // Sanity-check the most important numericals and enum identifiers.
        check_positive_finite(config.nits, "nits must be a positive, finite number")?;
        check_positive_finite(config.exposure, "exposure must be a positive, finite number")?;
        check_positive_finite(
            config.display_max_brightness,
            "display_max_brightness must be a positive, finite number",
        )?;
        check_positive_finite(config.max_luma, "max_luma must be positive and finite")?;
        if let Some(cb) = config.content_brightness {
            check_positive_finite(cb, "content_brightness must be positive and finite")?;
        }

        // Validate string enum options early at parse time.
        let _ = parse_color_space_kind(&config.color_space).map_err(|_| {
            ArgParseErr::with_msg("unsupported color_space (use rgb, yrg, or jzazbz)")
        })?;
        let _ = parse_gamut_clipping(&config.gamut_clipping).map_err(|_| {
            ArgParseErr::with_msg("unsupported gamut_clipping (use noclip or clip)")
        })?;
        let _ = build_agx_look(&config).map_err(|_| {
            ArgParseErr::with_msg("unsupported agx_look (use default, punchy, golden, or custom)")
        })?;
        let _ = build_tone_mapping_method(&config).map_err(|_| {
            ArgParseErr::with_msg(
                "unsupported tonemapping method (options: itu2408, tuned_reinhard, \
                 extended_reinhard, reinhard, reinhard_jodie, filmic, aces, clamp, \
                 filmic_spline, agx)",
            )
        })?;

        // Filmic-spline and AgX knobs feed straight into gainforge, so range-check
        // them here too rather than trusting the mapper to handle garbage.
        config.filmic_spline.validate()?;
        config.agx_custom.validate()?;
        Ok(config)
    }
}

// -----------------------------------------------------------------------------
// Small parsing helpers
// -----------------------------------------------------------------------------

fn normalize_ident(val: &str) -> String {
    val.trim().to_ascii_lowercase().replace('-', "_")
}

fn parse_f32(val: &str, err_label: &'static str) -> Result<f32, ArgParseErr> {
    val.trim().parse::<f32>().map_err(|_| ArgParseErr::with_msg(err_label))
}

/// Parse a 3-tuple either as a broadcast `v` or as `r:g:b` without heap allocation.
fn parse_rgb3(val: &str, err_label: &'static str) -> Result<[f32; 3], ArgParseErr> {
    let mut pieces = val.split([':', '/', 'x']);
    match (pieces.next(), pieces.next(), pieces.next(), pieces.next()) {
        (Some(p0), None, None, None) => {
            let v = parse_f32(p0, err_label)?;
            Ok([v, v, v])
        }
        (Some(p0), Some(p1), Some(p2), None) => {
            let r = parse_f32(p0, err_label)?;
            let g = parse_f32(p1, err_label)?;
            let b = parse_f32(p2, err_label)?;
            Ok([r, g, b])
        }
        _ => Err(ArgParseErr::with_msg(
            "expected 1 broadcast value or 3 colon-separated values (r:g:b)",
        )),
    }
}

/// Inclusive `[lo, hi]` range check that also rejects NaN/inf.
fn check_range(v: f32, lo: f32, hi: f32, err: &'static str) -> Result<(), ArgParseErr> {
    if !v.is_finite() || v < lo || v > hi {
        return Err(ArgParseErr::with_msg(err));
    }
    Ok(())
}

/// Rejects NaN/inf and anything `<= 0`.
fn check_positive_finite(v: f32, err: &'static str) -> Result<(), ArgParseErr> {
    if !v.is_finite() || v <= 0.0 {
        return Err(ArgParseErr::with_msg(err));
    }
    Ok(())
}

/// Parse-time validation for explicitly overridden cICP fields. Unspecified fields are resolved
/// later from detected image metadata (falling back to BT.2020 PQ).
fn validate_cicp_override(ov: &CicpOverride) -> Result<(), ArgParseErr> {
    if let Some(matrix) = ov.matrix
        && matrix != 0
    {
        return Err(ArgParseErr::with_msg(
            "cICP matrix coefficients must be 0 (RGB); YCbCr/ICtCp is not supported",
        ));
    }
    if let Some(primaries) = ov.primaries
        && !Cicp::is_supported_rgb_pair(primaries, 13)
    {
        return Err(ArgParseErr::with_msg(format!(
            "unsupported cICP primaries={primaries} (common: 1 sRGB/BT.709, 9 BT.2020, 12 Display P3)"
        )));
    }
    if let Some(transfer) = ov.transfer
        && !Cicp::is_supported_rgb_pair(1, transfer)
    {
        return Err(ArgParseErr::with_msg(format!(
            "unsupported cICP transfer={transfer} (common: 13 sRGB, 16 PQ, 18 HLG, 8 Linear, 1 BT.709)"
        )));
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Color space + tone-mapping enum mirroring (validated once up front)
// -----------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ColorSpaceKind {
    Rgb,
    Yrg,
    Jzazbz,
}

fn parse_color_space_kind(s: &str) -> Result<ColorSpaceKind, MagickError> {
    match s {
        "rgb" => Ok(ColorSpaceKind::Rgb),
        "yrg" | "default" => Ok(ColorSpaceKind::Yrg),
        "jzazbz" | "jz_azbz" | "jzczaz" => Ok(ColorSpaceKind::Jzazbz),
        other => Err(wm_err!("unsupported color_space: {} (use rgb, yrg, or jzazbz)", other)),
    }
}

fn parse_gamut_clipping(s: &str) -> Result<GamutClipping, MagickError> {
    match s {
        "noclip" | "none" | "off" | "false" => Ok(GamutClipping::NoClip),
        "clip" | "soft" | "on" | "true" => Ok(GamutClipping::Clip),
        other => Err(wm_err!("unsupported gamut_clipping: {} (use noclip or clip)", other)),
    }
}

fn build_tone_mapping_method(config: &TonemapConfig) -> Result<ToneMappingMethod, MagickError> {
    let gain_metadata = GainHdrMetadata {
        content_max_brightness: config.nits,
        display_max_brightness: config.display_max_brightness,
    };

    match config.method.as_str() {
        // ITU-R BT.2408 broadcast tone curve (default).
        "itu2408" | "rec2408" | "bt2408" | "default" => {
            Ok(ToneMappingMethod::Itu2408(gain_metadata))
        }

        // Tuned Reinhard (fast/accurate, tuned for typical HDR sources).
        "tuned_reinhard" | "tuned" => Ok(ToneMappingMethod::TunedReinhard(gain_metadata)),

        // Plain Erik Reinhard operator.
        "reinhard" => Ok(ToneMappingMethod::Reinhard),

        // Same as Reinhard but scaled to the full dynamic range of the image
        // (max_luma is in linear scene-referred units, e.g. 3.0 = ~3x nominal exposure).
        "extended_reinhard" | "extended" => {
            Ok(ToneMappingMethod::ExtendedReinhard { max_luma: config.max_luma })
        }

        // Reinhard + colour preservation hybrid.
        "reinhard_jodie" | "reinhardjodie" | "jodie" => Ok(ToneMappingMethod::ReinhardJodie),

        // Uncharted 2 filmic curve.
        "filmic" | "uncharted" | "uncharted2" => Ok(ToneMappingMethod::Filmic),

        // Academy Color Encoding System filmic.
        "aces" => Ok(ToneMappingMethod::Aces),

        // Simple hard clamp.
        "clamp" => Ok(ToneMappingMethod::Clamp),

        // Blender Ansel/Darktable-style filmic spline.
        "filmic_spline" | "filmicspline" | "spline" => {
            Ok(ToneMappingMethod::FilmicSpline(FilmicSplineParameters {
                output_power: config.filmic_spline.output_power,
                latitude: config.filmic_spline.latitude,
                white_point_source: config.filmic_spline.white_point_source,
                black_point_source: config.filmic_spline.black_point_source,
                contrast: config.filmic_spline.contrast,
                black_point_target: config.filmic_spline.black_point_target,
                grey_point_target: config.filmic_spline.grey_point_target,
                white_point_target: config.filmic_spline.white_point_target,
                balance: config.filmic_spline.balance,
                saturation: config.filmic_spline.saturation,
            }))
        }

        // Blender AgX.
        "agx" | "ag_x" => {
            let look = build_agx_look(config)?;
            Ok(ToneMappingMethod::Agx(look))
        }

        other => Err(wm_err!(
            "unsupported tonemapping method: {} (options: itu2408, tuned_reinhard, \
             extended_reinhard, reinhard, reinhard_jodie, filmic, aces, clamp, \
             filmic_spline, agx)",
            other
        )),
    }
}

// -----------------------------------------------------------------------------
// Narrow-range expansion helpers
// -----------------------------------------------------------------------------

/// Expands H.273 narrow (broadcast) range color samples to full range in place.
/// Narrow range stores values in [16, 235] * 2^(n-8) for an n-bit image.
/// `channels` is the interleave stride; `color_channels` is how many leading
/// channels are colour (1 for luma, 3 for RGB). Alpha is always full range in
/// PNG, so trailing channels beyond `color_channels` are left untouched.
fn expand_narrow_lane_u8(data: &mut [u8], channels: usize, color_channels: usize) {
    if channels == 0 || color_channels == 0 || channels < color_channels {
        return;
    }
    let scale = |v: u8| -> u8 {
        let x = (i32::from(v) - 16).clamp(0, 219) as u32;
        ((x * 255 + 109) / 219) as u8 // +109 rounds to nearest
    };
    if channels == color_channels {
        data.par_iter_mut().for_each(|v| *v = scale(*v));
    } else {
        data.par_chunks_exact_mut(channels).for_each(|px| {
            for v in &mut px[..color_channels] {
                *v = scale(*v);
            }
        });
    }
}

fn expand_narrow_lane_u16(data: &mut [u16], channels: usize, color_channels: usize) {
    const LO: i32 = 16 << 8; // 4096
    const SPAN: u32 = 219 << 8; // 56064
    if channels == 0 || color_channels == 0 || channels < color_channels {
        return;
    }
    // 56064 * 65535 + 28032 = 3_674_182_272, which fits inside u32::MAX (4_294_967_295).
    let scale = |v: u16| -> u16 {
        let x = (i32::from(v) - LO).clamp(0, SPAN as i32) as u32;
        ((x * 65535 + SPAN / 2) / SPAN) as u16
    };
    if channels == color_channels {
        data.par_iter_mut().for_each(|v| *v = scale(*v));
    } else {
        data.par_chunks_exact_mut(channels).for_each(|px| {
            for v in &mut px[..color_channels] {
                *v = scale(*v);
            }
        });
    }
}

fn expand_narrow_lane_f32(data: &mut [f32], channels: usize, color_channels: usize) {
    const LO: f32 = 16.0 / 255.0;
    const INV_SPAN: f32 = 255.0 / 219.0;
    if channels == 0 || color_channels == 0 || channels < color_channels {
        return;
    }
    let scale = |v: f32| -> f32 { ((v - LO) * INV_SPAN).clamp(0.0, 1.0) };
    if channels == color_channels {
        data.par_iter_mut().for_each(|v| *v = scale(*v));
    } else {
        data.par_chunks_exact_mut(channels).for_each(|px| {
            for v in &mut px[..color_channels] {
                *v = scale(*v);
            }
        });
    }
}

fn expand_narrow_range(image: &mut Image) -> Result<(), MagickError> {
    match &mut image.pixels {
        DynamicImage::ImageRgb8(buf) => expand_narrow_lane_u8(buf, 3, 3),
        DynamicImage::ImageRgba8(buf) => expand_narrow_lane_u8(buf, 4, 3),
        DynamicImage::ImageLuma8(buf) => expand_narrow_lane_u8(buf, 1, 1),
        DynamicImage::ImageLumaA8(buf) => expand_narrow_lane_u8(buf, 2, 1),
        DynamicImage::ImageRgb16(buf) => expand_narrow_lane_u16(buf, 3, 3),
        DynamicImage::ImageRgba16(buf) => expand_narrow_lane_u16(buf, 4, 3),
        DynamicImage::ImageLuma16(buf) => expand_narrow_lane_u16(buf, 1, 1),
        DynamicImage::ImageLumaA16(buf) => expand_narrow_lane_u16(buf, 2, 1),
        DynamicImage::ImageRgb32F(buf) => expand_narrow_lane_f32(buf, 3, 3),
        DynamicImage::ImageRgba32F(buf) => expand_narrow_lane_f32(buf, 4, 3),
        DynamicImage::ImageLuma32F(buf) => expand_narrow_lane_f32(buf, 1, 1),
        DynamicImage::ImageLumaA32F(buf) => expand_narrow_lane_f32(buf, 2, 1),
        _ => return Err(wm_err!("narrow range expansion is not supported for this pixel format")),
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Tone-mapping core
// -----------------------------------------------------------------------------

fn map_rows<T: Copy + Default + Send + Sync>(
    src: &[T],
    row_len: usize,
    lane: impl Fn(&[T], &mut [T]) -> Result<(), ForgeError> + Sync + Send,
) -> Result<Vec<T>, MagickError> {
    if row_len == 0 || src.is_empty() {
        return Ok(Vec::new());
    }
    let mut dst = vec![T::default(); src.len()];
    src.par_chunks_exact(row_len).zip(dst.par_chunks_exact_mut(row_len)).enumerate().try_for_each(
        |(y, (src_row, dst_row))| {
            lane(src_row, dst_row).map_err(|e| wm_err!("Tone mapping failed on row {}: {}", y, e))
        },
    )?;
    Ok(dst)
}

/// Tone-maps grayscale (1ch Luma or 2ch LumaA) rows directly without allocating
/// full-frame RGB/RGBA intermediate images. Each worker thread expands one row
/// into a small per-row RGB(A) buffer, tone-maps it, and collapses neutral R
/// (plus alpha if present) back into `dst`.
fn map_gray_rows<T: Copy + Default + Send + Sync, const HAS_ALPHA: bool>(
    src: &[T],
    width: usize,
    lane: impl Fn(&[T], &mut [T]) -> Result<(), ForgeError> + Sync + Send,
) -> Result<Vec<T>, MagickError> {
    let gray_ch = if HAS_ALPHA { 2 } else { 1 };
    let rgb_ch = if HAS_ALPHA { 4 } else { 3 };
    let gray_row_len = width * gray_ch;
    let rgb_row_len = width * rgb_ch;

    if gray_row_len == 0 || src.is_empty() {
        return Ok(Vec::new());
    }

    let mut dst = vec![T::default(); src.len()];
    src.par_chunks_exact(gray_row_len)
        .zip(dst.par_chunks_exact_mut(gray_row_len))
        .enumerate()
        .try_for_each_init(
            || (vec![T::default(); rgb_row_len], vec![T::default(); rgb_row_len]),
            |(rgb_src, rgb_dst), (y, (src_row, dst_row))| {
                if HAS_ALPHA {
                    for (g, rgb) in
                        src_row.as_chunks::<2>().0.iter().zip(rgb_src.as_chunks_mut::<4>().0)
                    {
                        rgb[0] = g[0];
                        rgb[1] = g[0];
                        rgb[2] = g[0];
                        rgb[3] = g[1];
                    }
                } else {
                    for (&g, rgb) in src_row.iter().zip(rgb_src.as_chunks_mut::<3>().0) {
                        rgb[0] = g;
                        rgb[1] = g;
                        rgb[2] = g;
                    }
                }

                lane(rgb_src, rgb_dst)
                    .map_err(|e| wm_err!("Tone mapping failed on row {}: {}", y, e))?;

                if HAS_ALPHA {
                    for (rgb, g) in
                        rgb_dst.as_chunks::<4>().0.iter().zip(dst_row.as_chunks_mut::<2>().0)
                    {
                        g[0] = rgb[0];
                        g[1] = rgb[3];
                    }
                } else {
                    for (rgb, g) in rgb_dst.as_chunks::<3>().0.iter().zip(dst_row.iter_mut()) {
                        *g = rgb[0];
                    }
                }
                Ok(())
            },
        )?;
    Ok(dst)
}

pub fn tonemap(image: &mut Image, config: &TonemapConfig) -> Result<(), MagickError> {
    // 1. Determine source color profile from auto-detected image cICP + CLI overrides,
    // falling back to BT.2020 PQ full range when the source has no cICP metadata.
    let cicp = config.cicp.resolve(image.cicp, Cicp::BT2020_PQ);
    let src_profile = cicp.to_moxcms_profile()?;
    // Narrow (broadcast) range data must be expanded to full range before the
    // transfer function is undone, otherwise every level is decoded wrong.
    if !cicp.full_range {
        expand_narrow_range(image)?;
    }

    // sRGB-tagged input with default broadcast settings is already standard SDR;
    // nothing useful to do unless custom exposure, gamut clipping, brightness scaling,
    // or tone curves are requested.
    let is_default_curve =
        matches!(config.method.as_str(), "itu2408" | "rec2408" | "bt2408" | "default");
    let is_noclip = matches!(config.gamut_clipping.as_str(), "noclip" | "none" | "off" | "false");
    if cicp.primaries == 1
        && cicp.transfer == 13
        && (config.exposure - 1.0).abs() <= f32::EPSILON
        && (config.nits - config.display_max_brightness).abs() <= f32::EPSILON
        && is_default_curve
        && is_noclip
    {
        if !cicp.full_range {
            image.cicp = Some(Cicp::SRGB);
        }
        return Ok(());
    }

    let dst_profile = ColorProfile::new_srgb();

    // --- 2. Select Tone Mapping Method --------------------------------------
    let tone_mapping_method = build_tone_mapping_method(config)?;

    // --- 3. Build the Mapping Color Space -----------------------------------
    let gamut_clipping = parse_gamut_clipping(&config.gamut_clipping)?;
    let exposure = config.exposure;
    let content_brightness = config.content_brightness.unwrap_or(config.nits);
    let color_space_kind = parse_color_space_kind(&config.color_space)?;

    // We construct a fresh `MappingColorSpace` per call site so the type
    // doesn't need to be `Copy`.
    let make_mapping = || match color_space_kind {
        ColorSpaceKind::Rgb => {
            MappingColorSpace::Rgb(RgbToneMapperParameters { gamut_clipping, exposure })
        }
        ColorSpaceKind::Yrg => {
            MappingColorSpace::Yrg(CommonToneMapperParameters { exposure, gamut_clipping })
        }
        ColorSpaceKind::Jzazbz => MappingColorSpace::Jzazbz(JzazbzToneMapperParameters {
            content_brightness,
            exposure,
            gamut_clipping,
        }),
    };

    let map_creation_err = |e: ForgeError| wm_err!("Failed to create tone mapper: {}", e);
    let alloc_err = || wm_err!("Failed to allocate SDR output image buffer");

    // --- 4. Tone-map at the native bit depth of the image -------------------
    // gainforge only exposes RGB/RGBA lanes, so grayscale is tone-mapped by
    // replicating L into RGB per row and collapsing back to luma afterwards.
    // A neutral (R=G=B) pixel stays neutral through every mapper/working space,
    // so the round-trip is lossless for the grey axis.
    let mapped = match &image.pixels {
        DynamicImage::ImageRgb8(buf) => {
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgb(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_rows(buf.as_raw(), width as usize * 3, |s, d| mapper.tonemap_lane(s, d))?;
            DynamicImage::ImageRgb8(RgbImage::from_raw(width, height, dst).ok_or_else(alloc_err)?)
        }

        DynamicImage::ImageRgba8(buf) => {
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgba(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_rows(buf.as_raw(), width as usize * 4, |s, d| mapper.tonemap_lane(s, d))?;
            DynamicImage::ImageRgba8(RgbaImage::from_raw(width, height, dst).ok_or_else(alloc_err)?)
        }

        DynamicImage::ImageLuma8(buf) => {
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgb(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_gray_rows::<u8, false>(buf.as_raw(), width as usize, |s, d| {
                mapper.tonemap_lane(s, d)
            })?;
            DynamicImage::ImageLuma8(
                ImageBuffer::<Luma<u8>, Vec<u8>>::from_raw(width, height, dst)
                    .ok_or_else(alloc_err)?,
            )
        }

        DynamicImage::ImageLumaA8(buf) => {
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgba(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_gray_rows::<u8, true>(buf.as_raw(), width as usize, |s, d| {
                mapper.tonemap_lane(s, d)
            })?;
            DynamicImage::ImageLumaA8(
                ImageBuffer::<LumaA<u8>, Vec<u8>>::from_raw(width, height, dst)
                    .ok_or_else(alloc_err)?,
            )
        }

        DynamicImage::ImageRgb16(buf) => {
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgb16(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_rows(buf.as_raw(), width as usize * 3, |s, d| mapper.tonemap_lane(s, d))?;
            DynamicImage::ImageRgb16(
                ImageBuffer::<ImgRgb<u16>, Vec<u16>>::from_raw(width, height, dst)
                    .ok_or_else(alloc_err)?,
            )
        }

        DynamicImage::ImageRgba16(buf) => {
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgba16(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_rows(buf.as_raw(), width as usize * 4, |s, d| mapper.tonemap_lane(s, d))?;
            DynamicImage::ImageRgba16(
                ImageBuffer::<ImgRgba<u16>, Vec<u16>>::from_raw(width, height, dst)
                    .ok_or_else(alloc_err)?,
            )
        }

        DynamicImage::ImageLuma16(buf) => {
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgb16(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_gray_rows::<u16, false>(buf.as_raw(), width as usize, |s, d| {
                mapper.tonemap_lane(s, d)
            })?;
            DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width, height, dst)
                    .ok_or_else(alloc_err)?,
            )
        }

        DynamicImage::ImageLumaA16(buf) => {
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgba16(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_gray_rows::<u16, true>(buf.as_raw(), width as usize, |s, d| {
                mapper.tonemap_lane(s, d)
            })?;
            DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width, height, dst)
                    .ok_or_else(alloc_err)?,
            )
        }

        // 32-bit float. gainforge has no f32 lane (its highest-precision mapper
        // is 16-bit), so we quantize to u16, map that, and convert back to f32
        // so the DynamicImage variant stays consistent. NOTE: this treats the
        // float samples as the source-encoded signal in [0, 1]; linear
        // scene-referred values above 1.0 (e.g. from EXR/Radiance) will be
        // clamped by to_rgb16/to_rgba16. If that's your case, encode to the
        // source transfer function before this step.
        DynamicImage::ImageRgb32F(_) => {
            let buf = image.pixels.to_rgb16();
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgb16(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_rows(buf.as_raw(), width as usize * 3, |s, d| mapper.tonemap_lane(s, d))?;
            let mapped16 = DynamicImage::ImageRgb16(
                ImageBuffer::<ImgRgb<u16>, Vec<u16>>::from_raw(width, height, dst)
                    .ok_or_else(alloc_err)?,
            );
            DynamicImage::ImageRgb32F(Rgb32FImage::from(mapped16.to_rgb32f()))
        }

        DynamicImage::ImageRgba32F(_) => {
            let buf = image.pixels.to_rgba16();
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgba16(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_rows(buf.as_raw(), width as usize * 4, |s, d| mapper.tonemap_lane(s, d))?;
            let mapped16 = DynamicImage::ImageRgba16(
                ImageBuffer::<ImgRgba<u16>, Vec<u16>>::from_raw(width, height, dst)
                    .ok_or_else(alloc_err)?,
            );
            DynamicImage::ImageRgba32F(Rgba32FImage::from(mapped16.to_rgba32f()))
        }

        DynamicImage::ImageLuma32F(_) => {
            let buf = image.pixels.to_luma16();
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgb16(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_gray_rows::<u16, false>(buf.as_raw(), width as usize, |s, d| {
                mapper.tonemap_lane(s, d)
            })?;
            let mapped16 = DynamicImage::ImageLuma16(
                ImageBuffer::<Luma<u16>, Vec<u16>>::from_raw(width, height, dst)
                    .ok_or_else(alloc_err)?,
            );
            DynamicImage::ImageLuma32F(mapped16.to_luma32f())
        }

        DynamicImage::ImageLumaA32F(_) => {
            let buf = image.pixels.to_luma_alpha16();
            let (width, height) = buf.dimensions();
            let mapper = create_tone_mapper_rgba16(
                &src_profile,
                &dst_profile,
                tone_mapping_method,
                make_mapping(),
            )
            .map_err(map_creation_err)?;
            let dst = map_gray_rows::<u16, true>(buf.as_raw(), width as usize, |s, d| {
                mapper.tonemap_lane(s, d)
            })?;
            let mapped16 = DynamicImage::ImageLumaA16(
                ImageBuffer::<LumaA<u16>, Vec<u16>>::from_raw(width, height, dst)
                    .ok_or_else(alloc_err)?,
            );
            DynamicImage::ImageLumaA32F(mapped16.to_luma_alpha32f())
        }

        // Catch-all for any future DynamicImage variants: convert to 16-bit first.
        // (Grayscale and float are handled explicitly above.)
        other => {
            if other.color().has_alpha() {
                let buf = other.to_rgba16();
                let (width, height) = buf.dimensions();
                let mapper = create_tone_mapper_rgba16(
                    &src_profile,
                    &dst_profile,
                    tone_mapping_method,
                    make_mapping(),
                )
                .map_err(map_creation_err)?;
                let dst =
                    map_rows(buf.as_raw(), width as usize * 4, |s, d| mapper.tonemap_lane(s, d))?;
                DynamicImage::ImageRgba16(
                    ImageBuffer::<ImgRgba<u16>, Vec<u16>>::from_raw(width, height, dst)
                        .ok_or_else(alloc_err)?,
                )
            } else {
                let buf = other.to_rgb16();
                let (width, height) = buf.dimensions();
                let mapper = create_tone_mapper_rgb16(
                    &src_profile,
                    &dst_profile,
                    tone_mapping_method,
                    make_mapping(),
                )
                .map_err(map_creation_err)?;
                let dst =
                    map_rows(buf.as_raw(), width as usize * 3, |s, d| mapper.tonemap_lane(s, d))?;
                DynamicImage::ImageRgb16(
                    ImageBuffer::<ImgRgb<u16>, Vec<u16>>::from_raw(width, height, dst)
                        .ok_or_else(alloc_err)?,
                )
            }
        }
    };

    image.pixels = mapped;

    // Retag color metadata to sRGB now that HDR pixels have been tone-mapped to SDR sRGB.
    image.cicp = Some(Cicp::SRGB);
    image.icc = None;

    Ok(())
}

// -----------------------------------------------------------------------------
// AgX look construction helper
// -----------------------------------------------------------------------------

fn build_agx_look(config: &TonemapConfig) -> Result<AgxLook, MagickError> {
    let look = match config.agx_look.as_str() {
        "" | "default" | "agx" | "ag_x" | "none" => AgxLook::Agx,
        "punchy" => AgxLook::Punchy,
        "golden" => AgxLook::Golden,

        "custom" => AgxLook::Custom(AgxCustomLook {
            slope: Rgb::new(
                config.agx_custom.slope[0],
                config.agx_custom.slope[1],
                config.agx_custom.slope[2],
            ),
            power: Rgb::new(
                config.agx_custom.power[0],
                config.agx_custom.power[1],
                config.agx_custom.power[2],
            ),
            saturation: Rgb::new(
                config.agx_custom.saturation[0],
                config.agx_custom.saturation[1],
                config.agx_custom.saturation[2],
            ),
            offset: Rgb::new(
                config.agx_custom.offset[0],
                config.agx_custom.offset[1],
                config.agx_custom.offset[2],
            ),
        }),
        other => {
            return Err(wm_err!(
                "unsupported agx_look: {} (use default, punchy, golden, or custom)",
                other
            ));
        }
    };
    Ok(look)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, InputProperties};
    use image::ExtendedColorType;

    fn make_rgb16_image(rgb: [u16; 3], cicp: Option<Cicp>) -> Image {
        Image {
            format: Some(image::ImageFormat::Png),
            exif: None,
            xmp: None,
            icc: Some(vec![1, 2, 3]),
            cicp,
            pixels: DynamicImage::ImageRgb16(ImageBuffer::from_pixel(4, 4, ImgRgb(rgb))),
            properties: InputProperties {
                filename: "hdr.png".into(),
                color_type: ExtendedColorType::Rgb16,
            },
            animation: FrameMeta::default(),
        }
    }

    #[test]
    fn default_tonemap_config_uses_auto_cicp() {
        let cfg = TonemapConfig::default();
        assert!(cfg.cicp.is_empty());
        let parsed = TonemapConfig::parse_arg("default").unwrap();
        assert!(parsed.cicp.is_empty());
    }

    #[test]
    fn parse_arg_supports_full_and_partial_cicp_overrides() {
        // Space-separated key=value syntax
        let cfg =
            TonemapConfig::parse_arg("primaries=9 transfer=16 matrix=0 full_range=true nits=1000")
                .unwrap();
        assert_eq!(cfg.cicp, CicpOverride::from_cicp(Cicp::BT2020_PQ));

        // Partial override of individual fields
        let partial = TonemapConfig::parse_arg("transfer=18,full_range=false").unwrap();
        assert_eq!(
            partial.cicp.resolve(Some(Cicp::BT2020_PQ), Cicp::BT2020_PQ),
            Cicp { primaries: 9, transfer: 18, matrix: 0, full_range: false }
        );

        // Display P3 HLG (12-18) is now supported
        let p3_hlg = TonemapConfig::parse_arg("cicp=12:18:0:1").unwrap();
        assert_eq!(p3_hlg.cicp, CicpOverride::from_cicp(Cicp::DISPLAY_P3_HLG));

        // Non-RGB matrix must fail at parse time
        assert!(TonemapConfig::parse_arg("matrix=9").is_err());
        assert!(TonemapConfig::parse_arg("cicp=9,16,9,1").is_err());
    }

    #[test]
    fn tonemap_auto_detects_source_cicp_and_retags_srgb() {
        let mut pq_img = make_rgb16_image([40_000, 28_000, 16_000], Some(Cicp::BT2020_PQ));
        let mut hlg_img = make_rgb16_image([40_000, 28_000, 16_000], Some(Cicp::BT2020_HLG));

        let cfg = TonemapConfig::default();
        tonemap(&mut pq_img, &cfg).unwrap();
        tonemap(&mut hlg_img, &cfg).unwrap();

        // PQ and HLG EOTFs are dramatically different -> auto-detected outputs must differ.
        assert_ne!(pq_img.pixels.to_rgb16().as_raw(), hlg_img.pixels.to_rgb16().as_raw());
        // After tone-mapping to SDR, metadata is retagged to sRGB and stale ICC is cleared.
        assert_eq!(pq_img.cicp, Some(Cicp::SRGB));
        assert!(pq_img.icc.is_none());
        assert_eq!(hlg_img.cicp, Some(Cicp::SRGB));
        assert!(hlg_img.icc.is_none());
    }

    #[test]
    fn tonemap_override_beats_detected_cicp() {
        let mut detected_pq = make_rgb16_image([40_000, 28_000, 16_000], Some(Cicp::BT2020_PQ));
        let mut overridden_to_pq =
            make_rgb16_image([40_000, 28_000, 16_000], Some(Cicp::BT2020_HLG));

        tonemap(&mut detected_pq, &TonemapConfig::default()).unwrap();
        let override_cfg =
            TonemapConfig::parse_arg("primaries=9 transfer=16 matrix=0 full_range=true").unwrap();
        tonemap(&mut overridden_to_pq, &override_cfg).unwrap();

        assert_eq!(
            detected_pq.pixels.to_rgb16().as_raw(),
            overridden_to_pq.pixels.to_rgb16().as_raw()
        );
    }

    #[test]
    fn tonemap_supports_display_p3_hlg() {
        let mut img = make_rgb16_image([45_000, 30_000, 15_000], Some(Cicp::DISPLAY_P3_HLG));
        tonemap(&mut img, &TonemapConfig::default()).unwrap();
        assert_eq!(img.cicp, Some(Cicp::SRGB));
    }
}
