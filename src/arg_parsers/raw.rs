//! Parsers and configuration types for camera RAW decoding (`-raw`, `-raw-preview`,
//! and `-define raw:...`), exposing all `flashraw::DecodeOptions` controls plus embedded
//! preview selection.

use std::path::PathBuf;

use crate::arg_parse_err::ArgParseErr;

/// Embedded preview selection mode for RAW files (`-raw-preview`, `-raw preview=...`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawPreviewMode {
    /// Decode the RAW sensor data (default).
    #[default]
    Off,
    /// Decode the largest decodable embedded preview (typically full-size JPEG).
    Largest,
    /// Decode the smallest decodable embedded preview (thumbnail).
    Smallest,
    /// Decode a specific embedded preview by zero-based index (`raw.previews()[index]`).
    Index(usize),
}

/// Execution backend mirroring `flashraw::Backend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawBackend {
    #[default]
    Auto,
    Cpu,
    CpuSimd,
    Gpu,
}

impl RawBackend {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" | "scalar" => Ok(Self::Cpu),
            "simd" | "cpu-simd" | "cpusimd" => Ok(Self::CpuSimd),
            "gpu" | "webgpu" => Ok(Self::Gpu),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW backend `{other}` (expected: auto, cpu, simd, gpu)"
            ))),
        }
    }
}

/// Output pixel format mirroring `flashraw::OutputFormat`.
///
/// Defaults to [`Self::Rgb16`]: 16-bit display-ready RGB with EXIF orientation and
/// standard photographic tone applied, preserving full sensor tonal precision while
/// mapping directly into `DynamicImage::ImageRgb16`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawOutputFormat {
    RawU16,
    RawF32,
    NormalizedF32,
    LinearRgbF32,
    Rgba8,
    #[default]
    Rgb16,
    LinearRgb16,
    LinearRgbF16,
    GpuRawU16,
    GpuNormalizedF32,
    GpuLinearRgbF32,
    GpuRgba8,
}

impl RawOutputFormat {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "raw" | "raw-u16" | "u16" => Ok(Self::RawU16),
            "raw-f32" | "f32" => Ok(Self::RawF32),
            "normalized" | "normalized-f32" => Ok(Self::NormalizedF32),
            "linear-rgb" | "linear-rgb-f32" | "rgb-f32" => Ok(Self::LinearRgbF32),
            "rgba8" | "rgba" | "imagedata" => Ok(Self::Rgba8),
            "rgb16" | "srgb16" | "rgb-u16" => Ok(Self::Rgb16),
            "linear-rgb16" | "linear-rgb-u16" => Ok(Self::LinearRgb16),
            "linear-rgb-f16" | "rgb-f16" | "linear-rgb-half" => Ok(Self::LinearRgbF16),
            "gpu-raw-u16" | "gpu-raw" | "gpu-u16" => Ok(Self::GpuRawU16),
            "gpu-normalized" | "gpu-normalized-f32" => Ok(Self::GpuNormalizedF32),
            "gpu-linear-rgb" | "gpu-linear-rgb-f32" => Ok(Self::GpuLinearRgbF32),
            "gpu-rgba8" | "gpu-rgba" => Ok(Self::GpuRgba8),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW output format `{other}` (expected: rgb16, rgba8, linear-rgb, \
                 linear-rgb16, linear-rgb-f16, raw-u16, raw-f32, normalized, gpu-*)"
            ))),
        }
    }
}

/// Demosaic algorithm mirroring `flashraw::Demosaic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawDemosaic {
    Bilinear,
    HalfSize,
    EdgeAware,
    Ahd,
    Ppg,
    Rcd,
    #[default]
    Auto,
}

impl RawDemosaic {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "bilinear" => Ok(Self::Bilinear),
            "half" | "half-size" | "halfsize" => Ok(Self::HalfSize),
            "edge-aware" | "edgeaware" => Ok(Self::EdgeAware),
            "ahd" => Ok(Self::Ahd),
            "ppg" => Ok(Self::Ppg),
            "rcd" => Ok(Self::Rcd),
            "auto" => Ok(Self::Auto),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW demosaic `{other}` (expected: auto, ahd, edge-aware, bilinear, \
                 half-size, ppg, rcd)"
            ))),
        }
    }
}

/// Highlight handling mode mirroring `flashraw::Highlights`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawHighlights {
    #[default]
    Auto,
    Clip,
    Neutral,
    Blend,
    Reconstruct,
}

impl RawHighlights {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "clip" => Ok(Self::Clip),
            "neutral" => Ok(Self::Neutral),
            "blend" => Ok(Self::Blend),
            "reconstruct" => Ok(Self::Reconstruct),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW highlight mode `{other}` (expected: auto, clip, neutral, blend, \
                 reconstruct)"
            ))),
        }
    }
}

/// Tone curve mode mirroring `flashraw::Tone`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawTone {
    #[default]
    Auto,
    Linear,
    Standard,
}

impl RawTone {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "linear" => Ok(Self::Linear),
            "standard" => Ok(Self::Standard),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW tone mode `{other}` (expected: auto, linear, standard)"
            ))),
        }
    }
}

/// White balance mode mirroring `flashraw::WhiteBalanceMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawWhiteBalance {
    #[default]
    AsShot,
    Auto,
    Daylight,
}

impl RawWhiteBalance {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "as-shot" | "asshot" | "camera" => Ok(Self::AsShot),
            "auto" => Ok(Self::Auto),
            "daylight" | "d65" => Ok(Self::Daylight),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW white balance mode `{other}` (expected: as-shot, auto, daylight)"
            ))),
        }
    }
}

/// Edge-aware demosaic noise reduction mirroring `flashraw::NoiseReduction`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawNoiseReduction {
    #[default]
    Auto,
    Off,
    Low,
    Medium,
    High,
}

impl RawNoiseReduction {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "off" | "none" => Ok(Self::Off),
            "low" => Ok(Self::Low),
            "medium" | "med" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW noise reduction `{other}` (expected: auto, off, low, medium, high)"
            ))),
        }
    }
}

/// Corruption handling policy mirroring `flashraw::CorruptionPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawCorruptionPolicy {
    #[default]
    Recover,
    Strict,
}

impl RawCorruptionPolicy {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "recover" => Ok(Self::Recover),
            "strict" => Ok(Self::Strict),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW corruption policy `{other}` (expected: recover, strict)"
            ))),
        }
    }
}

/// Output color space mirroring `flashraw::ColorSpace`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawColorSpace {
    #[default]
    Srgb,
    DisplayP3,
    AdobeRgb,
    ProPhoto,
    Rec2020,
}

impl RawColorSpace {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().replace(['_', ' '], "-").as_str() {
            "srgb" | "s-rgb" => Ok(Self::Srgb),
            "display-p3" | "displayp3" | "p3" | "p3-d65" => Ok(Self::DisplayP3),
            "adobe-rgb" | "adobergb" | "adobe" | "adobe-rgb-1998" => Ok(Self::AdobeRgb),
            "prophoto" | "prophoto-rgb" | "romm" | "romm-rgb" => Ok(Self::ProPhoto),
            "rec2020" | "rec-2020" | "bt2020" | "bt-2020" => Ok(Self::Rec2020),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW color space `{other}` (expected: srgb, display-p3, adobe-rgb, \
                 prophoto, rec2020)"
            ))),
        }
    }
}

/// ICC rendering intent mirroring `flashraw::RenderingIntent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawRenderingIntent {
    #[default]
    Perceptual,
    RelativeColorimetric,
    Saturation,
    AbsoluteColorimetric,
}

impl RawRenderingIntent {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "perceptual" | "p" => Ok(Self::Perceptual),
            "relative" | "relative-colorimetric" | "rel" | "r" => Ok(Self::RelativeColorimetric),
            "saturation" | "s" => Ok(Self::Saturation),
            "absolute" | "absolute-colorimetric" | "abs" | "a" => Ok(Self::AbsoluteColorimetric),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW rendering intent `{other}` (expected: perceptual, relative, \
                 saturation, absolute)"
            ))),
        }
    }
}

/// Lens correction policy mirroring `flashraw::lens::LensPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawLensPolicy {
    Off,
    Camera,
    #[default]
    On,
}

impl RawLensPolicy {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "false" | "0" | "no" | "none" => Ok(Self::Off),
            "camera" | "auto" => Ok(Self::Camera),
            "on" | "true" | "1" | "yes" => Ok(Self::On),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW lens policy `{other}` (expected: off, camera, on)"
            ))),
        }
    }
}

/// Lens correction canvas crop mirroring `flashraw::lens::LensCrop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawLensCrop {
    #[default]
    PreserveCanvas,
    AutoCrop,
    ExpandCanvas,
}

impl RawLensCrop {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "preserve" | "preserve-canvas" => Ok(Self::PreserveCanvas),
            "auto" | "auto-crop" | "autocrop" => Ok(Self::AutoCrop),
            "expand" | "expand-canvas" => Ok(Self::ExpandCanvas),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW lens crop `{other}` (expected: preserve, auto, expand)"
            ))),
        }
    }
}

/// Lens correction resampling filter mirroring `flashraw::lens::Resampling`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RawLensResampling {
    Bilinear,
    #[default]
    Bicubic,
    Lanczos3,
}

impl RawLensResampling {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bilinear" => Ok(Self::Bilinear),
            "bicubic" => Ok(Self::Bicubic),
            "lanczos3" | "lanczos" => Ok(Self::Lanczos3),
            other => Err(ArgParseErr::with_msg(format!(
                "unknown RAW lens resampling `{other}` (expected: bilinear, bicubic, lanczos3)"
            ))),
        }
    }
}

/// Embedded lens calibration correction options mirroring `flashraw::lens::LensCorrectionOptions`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawLensCorrectionConfig {
    pub policy: RawLensPolicy,
    pub distortion: bool,
    pub chromatic_aberration: bool,
    pub vignetting: bool,
    pub distortion_strength: f32,
    pub chromatic_aberration_strength: f32,
    pub vignetting_strength: f32,
    pub crop: RawLensCrop,
    pub resampling: RawLensResampling,
    pub allow_experimental: bool,
}

impl Default for RawLensCorrectionConfig {
    fn default() -> Self {
        Self {
            policy: RawLensPolicy::On,
            distortion: true,
            chromatic_aberration: true,
            vignetting: true,
            distortion_strength: 1.0,
            chromatic_aberration_strength: 1.0,
            vignetting_strength: 1.0,
            crop: RawLensCrop::PreserveCanvas,
            resampling: RawLensResampling::Bicubic,
            allow_experimental: false,
        }
    }
}

/// Sensor-buffer decode region (`WxH+X+Y`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RawRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl RawRegion {
    /// Parses `WxH+X+Y` or `WxH` (defaulting `X=0, Y=0`).
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        let (size_part, rest) = match trimmed.split_once('+') {
            Some((sz, offsets)) => (sz, Some(offsets)),
            None => (trimmed, None),
        };
        let (ws, hs) = size_part.split_once(['x', 'X']).ok_or_else(|| {
            ArgParseErr::with_msg(format!(
                "invalid RAW region `{s}` (expected WxH+X+Y or WxH, e.g. 1024x768+100+200)"
            ))
        })?;
        let width: u32 = ws
            .trim()
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid RAW region width `{ws}`")))?;
        let height: u32 = hs
            .trim()
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid RAW region height `{hs}`")))?;
        if width == 0 || height == 0 {
            return Err(ArgParseErr::with_msg("RAW region width and height must be > 0"));
        }
        let (x, y) =
            match rest {
                Some(offsets) => {
                    let (xs, ys) = offsets.split_once('+').ok_or_else(|| {
                        ArgParseErr::with_msg(format!(
                            "invalid RAW region offsets `{offsets}` (expected +X+Y)"
                        ))
                    })?;
                    let x: u32 = xs.trim().parse().map_err(|_| {
                        ArgParseErr::with_msg(format!("invalid RAW region x `{xs}`"))
                    })?;
                    let y: u32 = ys.trim().parse().map_err(|_| {
                        ArgParseErr::with_msg(format!("invalid RAW region y `{ys}`"))
                    })?;
                    (x, y)
                }
                None => (0, 0),
            };
        Ok(Self { x, y, width, height })
    }
}

/// DNG camera profile source (`embedded` or `.dcp` file path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawCameraProfile {
    /// Use the profile embedded in the DNG (`FlashRaw::embedded_camera_profile`).
    Embedded,
    /// Load a `.dcp` DNG Camera Profile from disk (`CameraProfile::from_dcp`).
    Path(PathBuf),
}

/// Explicit flashraw safety-limit overrides (combined with server-side `ResourceLimits`
/// using the stricter bound when both are present).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RawLimitsConfig {
    pub max_samples: Option<u64>,
    pub max_dimension: Option<u32>,
    pub max_output_pixels: Option<u64>,
    pub max_memory: Option<u64>,
}

/// Complete RAW decoding configuration covering embedded preview selection and all
/// `flashraw::DecodeOptions` settings.
#[derive(Debug, Clone, PartialEq)]
pub struct RawDecodeConfig {
    /// Use an embedded JPEG/RGB preview instead of decoding sensor data.
    pub preview: RawPreviewMode,
    pub backend: RawBackend,
    pub allow_software_gpu: bool,
    pub output: RawOutputFormat,
    pub threads: Option<usize>,
    pub region: Option<RawRegion>,
    pub tile: Option<usize>,
    pub crop: bool,
    pub demosaic: RawDemosaic,
    pub highlights: RawHighlights,
    pub tone: RawTone,
    pub white_balance: RawWhiteBalance,
    pub white_balance_multipliers: Option<[f32; 3]>,
    pub noise_reduction: RawNoiseReduction,
    pub luma_noise_reduction: f32,
    pub chroma_noise_reduction: f32,
    pub chromatic_aberration: bool,
    pub apply_opcodes: bool,
    pub lens_correction: Option<RawLensCorrectionConfig>,
    pub apply_gain_table_map: bool,
    pub limits: RawLimitsConfig,
    pub corruption_policy: RawCorruptionPolicy,
    pub exposure: f32,
    pub black_point: f32,
    pub white_point: f32,
    pub preview_fallback: bool,
    pub color_space: RawColorSpace,
    pub output_profile: Option<PathBuf>,
    pub output_intent: Option<RawRenderingIntent>,
    pub black_point_compensation: bool,
    pub camera_profile: Option<RawCameraProfile>,
    /// Print `flashraw::DecodeStatistics` (per-stage timings and backend) to stderr.
    pub stats: bool,
}

impl Default for RawDecodeConfig {
    fn default() -> Self {
        Self {
            preview: RawPreviewMode::Off,
            backend: RawBackend::Auto,
            allow_software_gpu: false,
            output: RawOutputFormat::Rgb16,
            threads: None,
            region: None,
            tile: None,
            crop: true,
            demosaic: RawDemosaic::Auto,
            highlights: RawHighlights::Auto,
            tone: RawTone::Auto,
            white_balance: RawWhiteBalance::AsShot,
            white_balance_multipliers: None,
            noise_reduction: RawNoiseReduction::Auto,
            luma_noise_reduction: 0.0,
            chroma_noise_reduction: 0.0,
            chromatic_aberration: false,
            apply_opcodes: true,
            lens_correction: None,
            apply_gain_table_map: false,
            limits: RawLimitsConfig::default(),
            corruption_policy: RawCorruptionPolicy::Recover,
            exposure: 0.0,
            black_point: 0.0,
            white_point: 1.0,
            preview_fallback: false,
            color_space: RawColorSpace::Srgb,
            output_profile: None,
            output_intent: None,
            black_point_compensation: false,
            camera_profile: None,
            stats: false,
        }
    }
}

impl RawDecodeConfig {
    /// Applies a comma-separated `-raw <spec>` string onto `self`.
    ///
    /// Accepts `default` / `reset` as well as `key=value` and bare boolean flags such as
    /// `preview`, `lens`, `ca`, `preview-fallback`, `stats`.
    pub fn apply_spec(&mut self, spec: &str) -> Result<(), ArgParseErr> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "raw requires one or more options (e.g. 'preview', 'output=rgb16,demosaic=ahd')",
            ));
        }

        for token in trimmed.split(',') {
            let tok = token.trim();
            if tok.is_empty() {
                continue;
            }
            if tok.eq_ignore_ascii_case("default") || tok.eq_ignore_ascii_case("reset") {
                *self = Self::default();
                continue;
            }
            match tok.split_once('=') {
                Some((k, v)) => self.apply_kv(k, v)?,
                None => self.apply_kv(tok, "true")?,
            }
        }
        Ok(())
    }

    /// Applies a single option key/value pair (shared by `-raw` and `-define raw:<key>=<val>`).
    pub fn apply_kv(&mut self, raw_key: &str, raw_val: &str) -> Result<(), ArgParseErr> {
        let key = raw_key.trim().to_ascii_lowercase().replace('_', "-");
        let val = raw_val.trim();

        match key.as_str() {
            "preview" | "embedded-preview" | "jpeg-preview" => {
                self.preview = parse_preview_mode(val)?;
            }
            "backend" => {
                self.backend = RawBackend::parse(val)?;
            }
            "allow-software-gpu" => {
                self.allow_software_gpu = parse_bool(val, &key)?;
            }
            "output" | "output-format" | "format" => {
                self.output = RawOutputFormat::parse(val)?;
            }
            "threads" => {
                self.threads = parse_optional_threads(val)?;
            }
            "region" => {
                self.region = if is_none_token(val) { None } else { Some(RawRegion::parse(val)?) };
            }
            "tile" => {
                self.tile = if is_none_token(val) {
                    None
                } else {
                    Some(val.parse::<usize>().map_err(|_| {
                        ArgParseErr::with_msg(format!("invalid RAW tile index `{val}`"))
                    })?)
                };
            }
            "crop" => {
                self.crop = parse_bool(val, &key)?;
            }
            "demosaic" => {
                self.demosaic = RawDemosaic::parse(val)?;
            }
            "highlights" | "highlight" => {
                self.highlights = RawHighlights::parse(val)?;
            }
            "tone" => {
                self.tone = RawTone::parse(val)?;
            }
            "white-balance" | "wb" => {
                self.white_balance = RawWhiteBalance::parse(val)?;
            }
            "white-balance-multipliers" | "wb-multipliers" | "wb-mul" => {
                self.white_balance_multipliers =
                    if is_none_token(val) { None } else { Some(parse_wb_multipliers(val)?) };
            }
            "noise-reduction" | "nr" => {
                self.noise_reduction = RawNoiseReduction::parse(val)?;
            }
            "luma-noise-reduction" | "luma-nr" => {
                let v = parse_finite_f32(val, &key)?;
                if !(0.0..=1.0).contains(&v) {
                    return Err(ArgParseErr::with_msg(format!("{key} must be in 0..=1, got {v}")));
                }
                self.luma_noise_reduction = v;
            }
            "chroma-noise-reduction" | "chroma-nr" => {
                let v = parse_finite_f32(val, &key)?;
                if !(0.0..=1.0).contains(&v) {
                    return Err(ArgParseErr::with_msg(format!("{key} must be in 0..=1, got {v}")));
                }
                self.chroma_noise_reduction = v;
            }
            "chromatic-aberration" | "ca" => {
                self.chromatic_aberration = parse_bool(val, &key)?;
            }
            "apply-opcodes" | "opcodes" => {
                self.apply_opcodes = parse_bool(val, &key)?;
            }
            "lens-correction" | "lens" => {
                let policy = RawLensPolicy::parse(val)?;
                if policy == RawLensPolicy::Off {
                    self.lens_correction = None;
                } else {
                    let cfg = self.lens_correction.get_or_insert_with(Default::default);
                    cfg.policy = policy;
                }
            }
            "lens-distortion" => {
                let cfg = self.lens_correction.get_or_insert_with(Default::default);
                cfg.distortion = parse_bool(val, &key)?;
            }
            "lens-distortion-strength" => {
                let v = parse_strength_0_to_2(val, &key)?;
                let cfg = self.lens_correction.get_or_insert_with(Default::default);
                cfg.distortion_strength = v;
            }
            "lens-ca" | "lens-chromatic-aberration" => {
                let cfg = self.lens_correction.get_or_insert_with(Default::default);
                cfg.chromatic_aberration = parse_bool(val, &key)?;
            }
            "lens-ca-strength" | "lens-chromatic-aberration-strength" => {
                let v = parse_strength_0_to_2(val, &key)?;
                let cfg = self.lens_correction.get_or_insert_with(Default::default);
                cfg.chromatic_aberration_strength = v;
            }
            "lens-vignetting" => {
                let cfg = self.lens_correction.get_or_insert_with(Default::default);
                cfg.vignetting = parse_bool(val, &key)?;
            }
            "lens-vignetting-strength" => {
                let v = parse_strength_0_to_2(val, &key)?;
                let cfg = self.lens_correction.get_or_insert_with(Default::default);
                cfg.vignetting_strength = v;
            }
            "lens-crop" => {
                let crop = RawLensCrop::parse(val)?;
                let cfg = self.lens_correction.get_or_insert_with(Default::default);
                cfg.crop = crop;
            }
            "lens-resampling" => {
                let resampling = RawLensResampling::parse(val)?;
                let cfg = self.lens_correction.get_or_insert_with(Default::default);
                cfg.resampling = resampling;
            }
            "lens-experimental" | "lens-allow-experimental" => {
                let cfg = self.lens_correction.get_or_insert_with(Default::default);
                cfg.allow_experimental = parse_bool(val, &key)?;
            }
            "apply-gain-table-map" | "gain-table-map" | "gain-map" => {
                self.apply_gain_table_map = parse_bool(val, &key)?;
            }
            "max-samples" => {
                self.limits.max_samples = parse_optional_u64(val, &key)?;
            }
            "max-dimension" => {
                self.limits.max_dimension = parse_optional_u32(val, &key)?;
            }
            "max-output-pixels" => {
                self.limits.max_output_pixels = parse_optional_u64(val, &key)?;
            }
            "max-memory" => {
                self.limits.max_memory = parse_optional_u64(val, &key)?;
            }
            "corruption-policy" | "corruption" => {
                self.corruption_policy = RawCorruptionPolicy::parse(val)?;
            }
            "exposure" | "ev" => {
                let v = parse_finite_f32(val, &key)?;
                if !(-32.0..=32.0).contains(&v) {
                    return Err(ArgParseErr::with_msg(format!(
                        "exposure must be in -32..=32 EV, got {v}"
                    )));
                }
                self.exposure = v;
            }
            "black-point" => {
                self.black_point = parse_finite_f32(val, &key)?;
            }
            "white-point" => {
                self.white_point = parse_finite_f32(val, &key)?;
            }
            "preview-fallback" => {
                self.preview_fallback = parse_bool(val, &key)?;
            }
            "color-space" | "colorspace" => {
                self.color_space = RawColorSpace::parse(val)?;
            }
            "output-profile" | "icc-profile" => {
                self.output_profile =
                    if is_none_token(val) { None } else { Some(PathBuf::from(val)) };
            }
            "output-intent" | "rendering-intent" | "intent" => {
                self.output_intent =
                    if is_none_token(val) { None } else { Some(RawRenderingIntent::parse(val)?) };
            }
            "black-point-compensation" | "bpc" => {
                self.black_point_compensation = parse_bool(val, &key)?;
            }
            "camera-profile" | "dcp" => {
                self.camera_profile = if is_none_token(val) {
                    None
                } else if val.eq_ignore_ascii_case("embedded") {
                    Some(RawCameraProfile::Embedded)
                } else {
                    Some(RawCameraProfile::Path(PathBuf::from(val)))
                };
            }
            "stats" => {
                self.stats = parse_bool(val, &key)?;
            }
            _ => {
                return Err(ArgParseErr::with_msg(format!(
                    "unknown RAW option `{raw_key}` (run `wm-convert -list raw` for supported options)"
                )));
            }
        }
        Ok(())
    }

    /// Validates cross-field invariants that cannot be checked per-key.
    pub fn validate(&self) -> Result<(), ArgParseErr> {
        if self.white_point <= self.black_point {
            return Err(ArgParseErr::with_msg(format!(
                "RAW white-point ({}) must be greater than black-point ({})",
                self.white_point, self.black_point
            )));
        }
        if self.region.is_some() && self.tile.is_some() {
            return Err(ArgParseErr::with_msg(
                "RAW `region` and `tile` options cannot be used together",
            ));
        }
        Ok(())
    }
}

fn is_none_token(s: &str) -> bool {
    matches!(s.trim().to_ascii_lowercase().as_str(), "none" | "off" | "clear" | "auto" | "")
}

fn parse_bool(s: &str, key: &str) -> Result<bool, ArgParseErr> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        other => Err(ArgParseErr::with_msg(format!("invalid boolean for RAW `{key}`: `{other}`"))),
    }
}

fn parse_preview_mode(s: &str) -> Result<RawPreviewMode, ArgParseErr> {
    match s.trim().to_ascii_lowercase().as_str() {
        "false" | "0" | "no" | "off" | "none" => Ok(RawPreviewMode::Off),
        "true" | "1" | "yes" | "on" | "largest" | "full" | "jpeg" => Ok(RawPreviewMode::Largest),
        "smallest" | "thumb" | "thumbnail" => Ok(RawPreviewMode::Smallest),
        other => {
            if let Ok(idx) = other.parse::<usize>() {
                Ok(RawPreviewMode::Index(idx))
            } else {
                Err(ArgParseErr::with_msg(format!(
                    "invalid RAW preview mode `{s}` (expected: off, on/largest/full, \
                     smallest/thumbnail, or numeric index)"
                )))
            }
        }
    }
}

fn parse_optional_threads(s: &str) -> Result<Option<usize>, ArgParseErr> {
    let lower = s.trim().to_ascii_lowercase();
    if matches!(lower.as_str(), "auto" | "none" | "0") {
        return Ok(None);
    }
    let n: usize = lower
        .parse()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid RAW thread count `{s}`")))?;
    Ok(Some(n))
}

fn parse_wb_multipliers(s: &str) -> Result<[f32; 3], ArgParseErr> {
    let parts: Vec<&str> = s.split([':', '/', ';', ',', ' ']).filter(|p| !p.is_empty()).collect();
    if parts.len() != 3 {
        return Err(ArgParseErr::with_msg(format!(
            "white-balance-multipliers expects 3 positive values R:G:B (e.g. 2.1:1.0:1.5), got `{s}`"
        )));
    }
    let mut vals = [0.0f32; 3];
    for (dst, part) in vals.iter_mut().zip(parts) {
        let v: f32 = part.parse().map_err(|_| {
            ArgParseErr::with_msg(format!("invalid white balance multiplier `{part}`"))
        })?;
        if !v.is_finite() || v <= 0.0 {
            return Err(ArgParseErr::with_msg(
                "white-balance-multipliers values must be positive and finite",
            ));
        }
        *dst = v;
    }
    Ok(vals)
}

fn parse_finite_f32(s: &str, key: &str) -> Result<f32, ArgParseErr> {
    let v: f32 = s
        .trim()
        .parse()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid float for RAW `{key}`: `{s}`")))?;
    if !v.is_finite() {
        return Err(ArgParseErr::with_msg(format!("RAW `{key}` must be finite")));
    }
    Ok(v)
}

fn parse_strength_0_to_2(s: &str, key: &str) -> Result<f32, ArgParseErr> {
    let v = parse_finite_f32(s, key)?;
    if !(0.0..=2.0).contains(&v) {
        return Err(ArgParseErr::with_msg(format!("RAW `{key}` must be in 0..=2, got {v}")));
    }
    Ok(v)
}

fn parse_optional_u64(s: &str, key: &str) -> Result<Option<u64>, ArgParseErr> {
    if is_none_token(s) {
        return Ok(None);
    }
    let v: u64 = s
        .trim()
        .parse()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid integer for RAW `{key}`: `{s}`")))?;
    if v == 0 {
        return Err(ArgParseErr::with_msg(format!("RAW `{key}` must be > 0")));
    }
    Ok(Some(v))
}

fn parse_optional_u32(s: &str, key: &str) -> Result<Option<u32>, ArgParseErr> {
    if is_none_token(s) {
        return Ok(None);
    }
    let v: u32 = s
        .trim()
        .parse()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid integer for RAW `{key}`: `{s}`")))?;
    if v == 0 {
        return Err(ArgParseErr::with_msg(format!("RAW `{key}` must be > 0")));
    }
    Ok(Some(v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_16bit_rgb16() {
        let cfg = RawDecodeConfig::default();
        assert_eq!(cfg.output, RawOutputFormat::Rgb16);
        assert_eq!(cfg.preview, RawPreviewMode::Off);
        assert!(cfg.crop);
        assert!(cfg.apply_opcodes);
        assert_eq!(cfg.white_point, 1.0);
        assert_eq!(cfg.black_point, 0.0);
    }

    #[test]
    fn parses_comprehensive_spec() {
        let mut cfg = RawDecodeConfig::default();
        cfg.apply_spec(
            "backend=simd,output=linear-rgb-f16,threads=4,region=800x600+10+20,crop=false,\
             demosaic=edge-aware,highlights=reconstruct,tone=linear,wb=daylight,\
             wb-mul=2.1:1.0:1.4,nr=medium,luma-nr=0.4,chroma-nr=0.5,ca=true,opcodes=false,\
             lens=camera,lens-distortion-strength=0.8,lens-ca=false,lens-vignetting-strength=1.2,\
             lens-crop=auto,lens-resampling=lanczos3,lens-experimental=true,gain-map=true,\
             corruption=strict,exposure=1.5,black-point=0.01,white-point=0.98,\
             preview-fallback=true,color-space=display-p3,output-profile=monitor.icc,\
             output-intent=relative,bpc=true,camera-profile=embedded,stats=true,\
             max-samples=1000000,max-dimension=4096,max-output-pixels=500000,max-memory=67108864",
        )
        .unwrap();
        cfg.validate().unwrap();

        assert_eq!(cfg.backend, RawBackend::CpuSimd);
        assert_eq!(cfg.output, RawOutputFormat::LinearRgbF16);
        assert_eq!(cfg.threads, Some(4));
        assert_eq!(cfg.region, Some(RawRegion { x: 10, y: 20, width: 800, height: 600 }));
        assert!(!cfg.crop);
        assert_eq!(cfg.demosaic, RawDemosaic::EdgeAware);
        assert_eq!(cfg.highlights, RawHighlights::Reconstruct);
        assert_eq!(cfg.tone, RawTone::Linear);
        assert_eq!(cfg.white_balance, RawWhiteBalance::Daylight);
        assert_eq!(cfg.white_balance_multipliers, Some([2.1, 1.0, 1.4]));
        assert_eq!(cfg.noise_reduction, RawNoiseReduction::Medium);
        assert_eq!(cfg.luma_noise_reduction, 0.4);
        assert_eq!(cfg.chroma_noise_reduction, 0.5);
        assert!(cfg.chromatic_aberration);
        assert!(!cfg.apply_opcodes);
        let lens = cfg.lens_correction.unwrap();
        assert_eq!(lens.policy, RawLensPolicy::Camera);
        assert_eq!(lens.distortion_strength, 0.8);
        assert!(!lens.chromatic_aberration);
        assert_eq!(lens.vignetting_strength, 1.2);
        assert_eq!(lens.crop, RawLensCrop::AutoCrop);
        assert_eq!(lens.resampling, RawLensResampling::Lanczos3);
        assert!(lens.allow_experimental);
        assert!(cfg.apply_gain_table_map);
        assert_eq!(cfg.corruption_policy, RawCorruptionPolicy::Strict);
        assert_eq!(cfg.exposure, 1.5);
        assert_eq!(cfg.black_point, 0.01);
        assert_eq!(cfg.white_point, 0.98);
        assert!(cfg.preview_fallback);
        assert_eq!(cfg.color_space, RawColorSpace::DisplayP3);
        assert_eq!(cfg.output_profile, Some(PathBuf::from("monitor.icc")));
        assert_eq!(cfg.output_intent, Some(RawRenderingIntent::RelativeColorimetric));
        assert!(cfg.black_point_compensation);
        assert_eq!(cfg.camera_profile, Some(RawCameraProfile::Embedded));
        assert!(cfg.stats);
        assert_eq!(cfg.limits.max_samples, Some(1_000_000));
        assert_eq!(cfg.limits.max_dimension, Some(4096));
        assert_eq!(cfg.limits.max_output_pixels, Some(500_000));
        assert_eq!(cfg.limits.max_memory, Some(67_108_864));
    }

    #[test]
    fn parses_preview_modes_and_rejects_invalid_values() {
        let mut cfg = RawDecodeConfig::default();
        cfg.apply_spec("preview").unwrap();
        assert_eq!(cfg.preview, RawPreviewMode::Largest);

        cfg.apply_spec("preview=thumbnail").unwrap();
        assert_eq!(cfg.preview, RawPreviewMode::Smallest);

        cfg.apply_spec("preview=2").unwrap();
        assert_eq!(cfg.preview, RawPreviewMode::Index(2));

        cfg.apply_spec("preview=off").unwrap();
        assert_eq!(cfg.preview, RawPreviewMode::Off);

        assert!(cfg.apply_spec("unknown-key=1").is_err());
        assert!(cfg.apply_spec("exposure=50").is_err());
        assert!(cfg.apply_spec("luma-nr=1.5").is_err());
        assert!(cfg.apply_spec("wb-mul=0:1:1").is_err());

        cfg.apply_spec("black-point=0.8,white-point=0.5").unwrap();
        assert!(cfg.validate().is_err());
    }
}
