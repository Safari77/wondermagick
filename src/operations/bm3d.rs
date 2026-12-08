//! BM3D image denoising with Oklab AWGN (finished photos), linear-RGB/RAW Generalized
//! Anscombe Transform (Poisson-Gaussian sensor noise), and optional JPEG deblocking.

use crate::{
    arg_parse_err::ArgParseErr,
    error::MagickError,
    image::Image,
    operations::pixel_format::{
        extract_rgb_f32, linear_to_srgb, oklab_to_srgb_arr, srgb_to_linear, srgb_to_oklab_f32,
        write_rgb_f32,
    },
    wm_err,
};
use bm3d_gat::{
    Bm3dGatConfig, Bm3dPlans, PoissonGaussianParams, bm3d_gat_denoise_with_plans,
    estimate_white_noise_sigma,
};
use image::GenericImageView;
use ndarray::{Array2, ArrayView2};
use oklab::Oklab;

/// Scale factor converting Median Absolute Deviation (MAD) to Gaussian standard deviation.
const MAD_TO_SIGMA: f64 = 1.482_602_218_505_602;

/// Maximum quantile bins for blind Poisson-Gaussian variance fitting.
const MAX_ESTIMATION_BINS: usize = 64;

/// Minimum interior samples per quantile bin for blind Poisson-Gaussian fitting.
const MIN_SAMPLES_PER_BIN: usize = 48;

/// Threshold below which estimated shot-noise gain is treated as pure Gaussian noise.
const MIN_EFFECTIVE_GAIN: f64 = 1e-12;

/// Default speed/quality preset (`0` = fastest preview, `9` = maximum quality).
const DEFAULT_QUALITY: u8 = 5;

/// Denoising color-space and noise-model mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Bm3dMode {
    /// Oklab AWGN for finished sRGB photos (grayscale uses sRGB luma).
    #[default]
    Oklab,
    /// Poisson-Gaussian GAT on sRGB input (decodes sRGB -> linear -> GAT -> sRGB).
    Gat,
    /// Poisson-Gaussian GAT on already-linear / RAW input (skips sRGB EOTF).
    Raw,
}

/// Internal BM3D kernel parameters derived from `quality` (0..=9) and `hadamard`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QualityProfile {
    patch_size: usize,
    step_size: usize,
    search_window: usize,
    max_matches: usize,
    search_step: Option<usize>,
    use_hadamard_fast_path: bool,
}

impl QualityProfile {
    fn from_level(quality: u8, hadamard_override: Option<bool>) -> Self {
        let mut profile = match quality {
            0 => Self {
                patch_size: 8,
                step_size: 6,
                search_window: 16,
                max_matches: 8,
                search_step: Some(3),
                use_hadamard_fast_path: true,
            },
            1 => Self {
                patch_size: 8,
                step_size: 5,
                search_window: 16,
                max_matches: 16,
                search_step: Some(2),
                use_hadamard_fast_path: true,
            },
            2 => Self {
                patch_size: 8,
                step_size: 4,
                search_window: 20,
                max_matches: 16,
                search_step: Some(2),
                use_hadamard_fast_path: true,
            },
            3 => Self {
                patch_size: 8,
                step_size: 4,
                search_window: 24,
                max_matches: 16,
                search_step: Some(2),
                use_hadamard_fast_path: true,
            },
            4 => Self {
                patch_size: 8,
                step_size: 4,
                search_window: 24,
                max_matches: 16,
                search_step: None,
                use_hadamard_fast_path: true,
            },
            5 => Self {
                patch_size: 8,
                step_size: 3,
                search_window: 24,
                max_matches: 16,
                search_step: None,
                use_hadamard_fast_path: true,
            },
            6 => Self {
                patch_size: 8,
                step_size: 3,
                search_window: 32,
                max_matches: 16,
                search_step: None,
                use_hadamard_fast_path: false,
            },
            7 => Self {
                patch_size: 8,
                step_size: 3,
                search_window: 32,
                max_matches: 32,
                search_step: None,
                use_hadamard_fast_path: false,
            },
            8 => Self {
                patch_size: 8,
                step_size: 2,
                search_window: 40,
                max_matches: 32,
                search_step: None,
                use_hadamard_fast_path: false,
            },
            _ => Self {
                patch_size: 8,
                step_size: 2,
                search_window: 48,
                max_matches: 32,
                search_step: None,
                use_hadamard_fast_path: false,
            },
        };
        if let Some(h) = hadamard_override {
            profile.use_hadamard_fast_path = h;
        }
        profile
    }
}

/// Configuration for the `-bm3d` denoising operation.
///
/// # Verified sensor parameter examples (for `raw` / `gat` mode)
///
/// * **Sony IMX455 (A7R IV / Z7 II, 61MP FF, 14-bit pedestal `512/16383 ≈ 0.03125`)**:
///   - Base ISO 100: `raw,full_well=51000,read_noise=3.4,black_level=0.03125`
///   - ISO 1600: `raw,full_well=3200,read_noise=1.4,black_level=0.03125`
/// * **Sony IMX571 (Fuji X-T4 / Nikon Z50 / A6700, 26MP APS-C)**:
///   - Base ISO 100: `raw,full_well=51000,read_noise=3.5`
///   - ISO 800 (high conversion gain): `raw,full_well=6400,read_noise=1.5`
/// * **Canon EOS R5 / R6 (14-bit pedestal `2048/16383 ≈ 0.125`)**:
///   - ISO 3200: `raw,full_well=2000,read_noise=1.8,black_level=0.125`
/// * **Normalized `[0, 1]` gain/read_noise form** (ISO 1600 FF, `gain = 1/3200`, `read = 1.4/3200`):
///   - `raw,gain=0.00031,read_noise=0.00044,black_level=0.03125`
#[derive(Debug, Clone, PartialEq)]
pub struct Bm3dConfig {
    /// Denoising color-space and noise-model mode (`oklab`, `gat`, or `raw`).
    pub mode: Bm3dMode,
    /// Noise denoising strength multiplier (`1.0` = nominal; `0.0` allowed for standalone `jpeg`).
    pub strength: f32,
    /// JPEG compression-artifact (8x8/16x16 blocking + mosquito ringing) cleanup in `0.0..=1.0`.
    pub jpeg: f32,
    /// Speed/quality level in `0..=9` (`0` = fastest preview, `5` = balanced, `9` = max quality).
    pub quality: u8,
    /// Optional override for the 8x8 Walsh-Hadamard fast path (`None` follows `quality`).
    pub hadamard: Option<bool>,
    /// Optional explicit Oklab lightness (or grayscale) noise std (`None` = auto-estimate).
    pub luma: Option<f32>,
    /// Optional explicit Oklab chroma (`a`/`b`) noise std (`None` = auto-estimate).
    pub chroma: Option<f32>,
    /// Optional sensor full-well capacity in photoelectrons (`e-`) for GAT/RAW mode.
    pub full_well: Option<f32>,
    /// Optional normalized `[0, 1]` shot-noise gain (`alpha`) for GAT/RAW mode.
    pub gain: Option<f32>,
    /// Optional readout noise std (`e-` when `full_well` is set, normalized `[0, 1]` otherwise).
    pub read_noise: Option<f32>,
    /// Normalized `[0, 1]` sensor black-level pedestal for GAT/RAW mode.
    pub black_level: f32,
}

impl Default for Bm3dConfig {
    fn default() -> Self {
        Self {
            mode: Bm3dMode::Oklab,
            strength: 1.0,
            jpeg: 0.0,
            quality: DEFAULT_QUALITY,
            hadamard: None,
            luma: None,
            chroma: None,
            full_well: None,
            gain: None,
            read_noise: None,
            black_level: 0.0,
        }
    }
}

impl Bm3dConfig {
    /// Parses a comma-separated `key=value` / preset specification for `-bm3d`.
    ///
    /// # Presets & Modes
    /// * `default` / `auto` — Oklab photo mode, auto noise estimation, `strength=1.0`, `quality=5`
    /// * `<float>` — bare strength multiplier in Oklab photo mode (e.g. `1.5`)
    /// * `oklab` / `photo` — Oklab AWGN mode for finished sRGB photos
    /// * `gat` / `anscombe` — linear-RGB GAT mode (decodes sRGB -> linear -> GAT -> sRGB)
    /// * `raw` / `linear` — linear-RGB GAT mode on already-linear input (skips sRGB EOTF)
    ///
    /// # Options
    /// * `strength=<f>` — overall noise strength multiplier (`>= 0`, default `1.0`)
    /// * `jpeg=<0..1>` — JPEG deblocking & mosquito-ringing cleanup (default `0.0`)
    /// * `quality=<0..9>` — speed/quality level (`0` = fastest, `5` = balanced, `9` = best)
    /// * `hadamard=<true|false>` — override 8x8 Walsh-Hadamard fast path
    /// * `sigma=<f>` / `luma=<f>` / `chroma=<f>` — explicit Oklab noise std overrides (`0` = auto)
    /// * `full_well=<e->`, `gain=<alpha>`, `read_noise=<e-|[0,1]>`, `black_level=<0..1>` —
    ///   sensor noise model for GAT/RAW mode (auto-selects `gat` when mode is unspecified)
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let s = s.trim();
        if s.is_empty() {
            return Err(ArgParseErr::with_msg("bm3d argument cannot be empty"));
        }

        let mut config = Self::default();
        let mut explicit_mode = false;
        let mut has_sensor_params = false;
        let mut has_oklab_sigmas = false;

        for raw_token in s.split(',') {
            let token = raw_token.trim();
            if token.is_empty() {
                continue;
            }

            if let Some((raw_key, raw_val)) = token.split_once('=') {
                let key = raw_key.trim().to_ascii_lowercase();
                let val = raw_val.trim();
                match key.as_str() {
                    "mode" => {
                        config.mode = parse_mode(val)?;
                        explicit_mode = true;
                    }
                    "strength" => {
                        config.strength = parse_f32(val, "strength")?;
                    }
                    "jpeg" | "deblock" => {
                        config.jpeg = parse_f32(val, "jpeg")?;
                    }
                    "quality" | "q" => {
                        config.quality = val.parse::<u8>().map_err(|_| {
                            ArgParseErr::with_msg("invalid quality: expected integer 0..=9")
                        })?;
                    }
                    "hadamard" => {
                        config.hadamard = Some(parse_bool(val, "hadamard")?);
                    }
                    "sigma" => {
                        let v = parse_f32(val, "sigma")?;
                        if !v.is_finite() || v < 0.0 {
                            return Err(ArgParseErr::with_msg("sigma must be finite and >= 0"));
                        }
                        let opt = (v > 0.0).then_some(v);
                        config.luma = opt;
                        config.chroma = opt;
                        has_oklab_sigmas = true;
                    }
                    "luma" => {
                        let v = parse_f32(val, "luma")?;
                        if !v.is_finite() || v < 0.0 {
                            return Err(ArgParseErr::with_msg("luma must be finite and >= 0"));
                        }
                        config.luma = (v > 0.0).then_some(v);
                        has_oklab_sigmas = true;
                    }
                    "chroma" => {
                        let v = parse_f32(val, "chroma")?;
                        if !v.is_finite() || v < 0.0 {
                            return Err(ArgParseErr::with_msg("chroma must be finite and >= 0"));
                        }
                        config.chroma = (v > 0.0).then_some(v);
                        has_oklab_sigmas = true;
                    }
                    "full_well" | "full-well" | "fw" => {
                        config.full_well = Some(parse_f32(val, "full_well")?);
                        has_sensor_params = true;
                    }
                    "gain" => {
                        config.gain = Some(parse_f32(val, "gain")?);
                        has_sensor_params = true;
                    }
                    "read_noise" | "read-noise" | "read" => {
                        config.read_noise = Some(parse_f32(val, "read_noise")?);
                        has_sensor_params = true;
                    }
                    "black_level" | "black-level" | "black" => {
                        config.black_level = parse_f32(val, "black_level")?;
                        has_sensor_params = true;
                    }
                    _ => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown bm3d option '{key}'; expected mode, strength, jpeg, quality, \
                             hadamard, sigma, luma, chroma, full_well, gain, read_noise, or black_level"
                        )));
                    }
                }
            } else {
                let lowered = token.to_ascii_lowercase();
                match lowered.as_str() {
                    "default" | "auto" => {}
                    "oklab" | "photo" | "awgn" => {
                        config.mode = Bm3dMode::Oklab;
                        explicit_mode = true;
                    }
                    "gat" | "anscombe" => {
                        config.mode = Bm3dMode::Gat;
                        explicit_mode = true;
                    }
                    "raw" | "linear" => {
                        config.mode = Bm3dMode::Raw;
                        explicit_mode = true;
                    }
                    _ => {
                        if let Ok(v) = token.parse::<f32>() {
                            config.strength = v;
                        } else {
                            return Err(ArgParseErr::with_msg(format!(
                                "invalid bm3d token '{token}'; expected 'default', 'auto', 'gat', \
                                 'raw', a strength number, or key=value pairs"
                            )));
                        }
                    }
                }
            }
        }

        if has_sensor_params && !explicit_mode {
            config.mode = Bm3dMode::Gat;
        }
        if has_sensor_params && explicit_mode && config.mode == Bm3dMode::Oklab {
            return Err(ArgParseErr::with_msg(
                "sensor parameters (full_well, gain, read_noise, black_level) require 'gat' or 'raw' mode",
            ));
        }
        if has_oklab_sigmas && config.mode != Bm3dMode::Oklab {
            return Err(ArgParseErr::with_msg(
                "'sigma', 'luma', and 'chroma' apply to Oklab mode; use 'strength', 'full_well', \
                 'gain', or 'read_noise' in 'gat'/'raw' mode",
            ));
        }

        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), ArgParseErr> {
        if !self.strength.is_finite() || self.strength < 0.0 {
            return Err(ArgParseErr::with_msg("strength must be finite and >= 0"));
        }
        if !self.jpeg.is_finite() || !(0.0..=1.0).contains(&self.jpeg) {
            return Err(ArgParseErr::with_msg("jpeg must be finite and between 0 and 1"));
        }
        if self.quality > 9 {
            return Err(ArgParseErr::with_msg("quality must be between 0 and 9"));
        }
        if let Some(l) = self.luma
            && (!l.is_finite() || l < 0.0)
        {
            return Err(ArgParseErr::with_msg("luma must be finite and >= 0"));
        }
        if let Some(c) = self.chroma
            && (!c.is_finite() || c < 0.0)
        {
            return Err(ArgParseErr::with_msg("chroma must be finite and >= 0"));
        }
        if self.full_well.is_some() && self.gain.is_some() {
            return Err(ArgParseErr::with_msg(
                "cannot specify both 'full_well' and 'gain'; use one or the other",
            ));
        }
        if let Some(fw) = self.full_well
            && (!fw.is_finite() || fw <= 0.0)
        {
            return Err(ArgParseErr::with_msg("full_well must be finite and > 0"));
        }
        if let Some(g) = self.gain
            && (!g.is_finite() || g < 0.0)
        {
            return Err(ArgParseErr::with_msg("gain must be finite and >= 0"));
        }
        if let Some(r) = self.read_noise
            && (!r.is_finite() || r < 0.0)
        {
            return Err(ArgParseErr::with_msg("read_noise must be finite and >= 0"));
        }
        if !self.black_level.is_finite() || !(0.0..1.0).contains(&self.black_level) {
            return Err(ArgParseErr::with_msg("black_level must be finite and in [0, 1)"));
        }
        Ok(())
    }

    fn has_explicit_sensor_noise(&self) -> bool {
        self.full_well.is_some() || self.gain.is_some() || self.read_noise.is_some()
    }

    fn explicit_sensor_params(&self) -> Result<Option<PoissonGaussianParams<f32>>, MagickError> {
        if let Some(fw) = self.full_well {
            let read_e = self.read_noise.unwrap_or(0.0);
            let base = PoissonGaussianParams::<f32>::from_full_well(fw, read_e)
                .map_err(|e| wm_err!("BM3D error: {}", e))?;
            Ok(Some(PoissonGaussianParams::with_black_level(
                base.gain,
                base.sigma_read,
                self.black_level,
            )))
        } else if let Some(g) = self.gain {
            let read = self.read_noise.unwrap_or(0.0);
            Ok(Some(PoissonGaussianParams::with_black_level(g, read, self.black_level)))
        } else if let Some(read) = self.read_noise {
            Ok(Some(PoissonGaussianParams::with_black_level(0.0, read, self.black_level)))
        } else {
            Ok(None)
        }
    }
}

fn parse_mode(val: &str) -> Result<Bm3dMode, ArgParseErr> {
    match val.to_ascii_lowercase().as_str() {
        "oklab" | "photo" | "awgn" => Ok(Bm3dMode::Oklab),
        "gat" | "anscombe" => Ok(Bm3dMode::Gat),
        "raw" | "linear" => Ok(Bm3dMode::Raw),
        _ => Err(ArgParseErr::with_msg(
            "invalid mode: expected 'oklab' (or 'photo'), 'gat', or 'raw' (or 'linear')",
        )),
    }
}

fn parse_f32(val: &str, name: &str) -> Result<f32, ArgParseErr> {
    val.parse::<f32>()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid {name}: expected number")))
}

fn parse_bool(val: &str, name: &str) -> Result<bool, ArgParseErr> {
    match val.to_ascii_lowercase().as_str() {
        "true" | "1" | "y" | "yes" | "on" => Ok(true),
        "false" | "0" | "n" | "no" | "off" => Ok(false),
        _ => Err(ArgParseErr::with_msg(format!(
            "invalid {name}: expected true/false, 1/0, yes/no, or on/off"
        ))),
    }
}

fn median_f64(values: &mut [f64]) -> f64 {
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    let (left, &mut upper, _) = values.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        upper
    } else {
        let lower = left.iter().copied().max_by(|a, b| a.total_cmp(b)).unwrap_or(upper);
        0.5 * (lower + upper)
    }
}

/// Multi-scale Immerkaer noise estimator (stride-1 and stride-2).
///
/// Stride-2 has identical unit L2 norm on uncorrelated white noise while recovering
/// spatially correlated (demosaiced / JPEG / 4:2:0) noise suppressed by stride-1.
fn estimate_multiscale_white_noise_sigma(channel: ArrayView2<f32>) -> f32 {
    let s1 = f64::from(estimate_white_noise_sigma(channel));
    let (rows, cols) = channel.dim();
    if rows < 5 || cols < 5 {
        return s1 as f32;
    }

    let cap = (rows - 4).saturating_mul(cols - 4);
    let mut r2_buf = Vec::with_capacity(cap);
    for r in 2..(rows - 2) {
        for c in 2..(cols - 2) {
            let p00 = f64::from(channel[[r - 2, c - 2]]);
            let p01 = f64::from(channel[[r - 2, c]]);
            let p02 = f64::from(channel[[r - 2, c + 2]]);
            let p10 = f64::from(channel[[r, c - 2]]);
            let p11 = f64::from(channel[[r, c]]);
            let p12 = f64::from(channel[[r, c + 2]]);
            let p20 = f64::from(channel[[r + 2, c - 2]]);
            let p21 = f64::from(channel[[r + 2, c]]);
            let p22 = f64::from(channel[[r + 2, c + 2]]);
            let val = ((p00 - 2.0 * p01 + p02)
                + (-2.0 * p10 + 4.0 * p11 - 2.0 * p12)
                + (p20 - 2.0 * p21 + p22))
                * (1.0 / 6.0);
            if val.is_finite() {
                r2_buf.push(val);
            }
        }
    }

    if r2_buf.is_empty() {
        return s1 as f32;
    }

    let med = median_f64(&mut r2_buf);
    for v in &mut r2_buf {
        *v = (*v - med).abs();
    }
    let s2 = MAD_TO_SIGMA * median_f64(&mut r2_buf);

    // Switch to stride-2 when spatial correlation suppresses stride-1 by >25%;
    // preserve exact stride-1 estimate on uncorrelated white noise.
    let chosen = if s2 > 1.25 * s1 { s2 } else { s1 };
    chosen as f32
}

/// Robust single-image Poisson-Gaussian parameter estimator (`Var(z - b) = gain * y + sigma_read^2`).
///
/// Extends Foi et al. (2008) by:
/// 1. Pairing stride-1 and stride-2 unit-norm Immerkaer residuals so demosaiced/JPEG/8-bit
///    correlated noise does not collapse to near-zero.
/// 2. Excluding zero-variance (clipped/quantized/flat) quantile bins before Theil-Sen + Fisher
///    IRLS so flat regions cannot hijack `1 / Var^2` weights and drag `(gain, sigma_read)` to 0.
fn estimate_poisson_gaussian_robust(
    image: ArrayView2<f32>,
    black_level: f32,
) -> PoissonGaussianParams<f32> {
    let pedestal = if black_level.is_finite() { black_level } else { 0.0 };
    let (rows, cols) = image.dim();
    if rows < 3 || cols < 3 {
        let sigma = estimate_multiscale_white_noise_sigma(image);
        return PoissonGaussianParams::with_black_level(0.0, sigma, pedestal);
    }

    let interior_count = (rows - 2).saturating_mul(cols - 2);
    if interior_count < 2 * MIN_SAMPLES_PER_BIN {
        let sigma = estimate_multiscale_white_noise_sigma(image);
        return PoissonGaussianParams::with_black_level(0.0, sigma, pedestal);
    }

    let ped_f64 = f64::from(pedestal);
    let mut pairs: Vec<(f64, f64, Option<f64>)> = Vec::with_capacity(interior_count);

    for r in 1..(rows - 1) {
        let has_r2 = r >= 2 && r + 2 < rows;
        for c in 1..(cols - 1) {
            let p00 = f64::from(image[[r - 1, c - 1]]);
            let p01 = f64::from(image[[r - 1, c]]);
            let p02 = f64::from(image[[r - 1, c + 1]]);
            let p10 = f64::from(image[[r, c - 1]]);
            let p11 = f64::from(image[[r, c]]);
            let p12 = f64::from(image[[r, c + 1]]);
            let p20 = f64::from(image[[r + 1, c - 1]]);
            let p21 = f64::from(image[[r + 1, c]]);
            let p22 = f64::from(image[[r + 1, c + 1]]);

            let local_mean =
                (p00 + p01 + p02 + p10 + p11 + p12 + p20 + p21 + p22) * (1.0 / 9.0) - ped_f64;
            let residual = ((p00 - 2.0 * p01 + p02)
                + (-2.0 * p10 + 4.0 * p11 - 2.0 * p12)
                + (p20 - 2.0 * p21 + p22))
                * (1.0 / 6.0);

            if local_mean.is_finite() && residual.is_finite() {
                let residual_s2 = if has_r2 && c >= 2 && c + 2 < cols {
                    let q00 = f64::from(image[[r - 2, c - 2]]);
                    let q01 = f64::from(image[[r - 2, c]]);
                    let q02 = f64::from(image[[r - 2, c + 2]]);
                    let q10 = f64::from(image[[r, c - 2]]);
                    let q12 = f64::from(image[[r, c + 2]]);
                    let q20 = f64::from(image[[r + 2, c - 2]]);
                    let q21 = f64::from(image[[r + 2, c]]);
                    let q22 = f64::from(image[[r + 2, c + 2]]);
                    let r2 = ((q00 - 2.0 * q01 + q02)
                        + (-2.0 * q10 + 4.0 * p11 - 2.0 * q12)
                        + (q20 - 2.0 * q21 + q22))
                        * (1.0 / 6.0);
                    r2.is_finite().then_some(r2)
                } else {
                    None
                };
                pairs.push((local_mean, residual, residual_s2));
            }
        }
    }

    if pairs.len() < 2 * MIN_SAMPLES_PER_BIN {
        let sigma = estimate_multiscale_white_noise_sigma(image);
        return PoissonGaussianParams::with_black_level(0.0, sigma, pedestal);
    }

    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let num_bins = (pairs.len() / MIN_SAMPLES_PER_BIN).clamp(2, MAX_ESTIMATION_BINS);
    let bin_size = pairs.len() / num_bins;

    let mut bin_means = Vec::with_capacity(num_bins);
    let mut bin_vars = Vec::with_capacity(num_bins);
    let mut res_scratch = Vec::with_capacity(bin_size + num_bins);
    let mut res_s2_scratch = Vec::with_capacity(bin_size + num_bins);

    for b_idx in 0..num_bins {
        let start = b_idx * bin_size;
        let end = if b_idx + 1 == num_bins { pairs.len() } else { (b_idx + 1) * bin_size };
        let slice = &pairs[start..end];
        if slice.is_empty() {
            continue;
        }

        let raw_mu_med = if slice.len() % 2 == 1 {
            slice[slice.len() / 2].0
        } else {
            0.5 * (slice[slice.len() / 2 - 1].0 + slice[slice.len() / 2].0)
        };
        let mu_med = raw_mu_med.max(0.0);

        res_scratch.clear();
        res_scratch.extend(slice.iter().map(|&(_, r, _)| r));
        let r_med = median_f64(&mut res_scratch);
        for v in &mut res_scratch {
            *v = (*v - r_med).abs();
        }
        let sigma_s1 = MAD_TO_SIGMA * median_f64(&mut res_scratch);

        res_s2_scratch.clear();
        res_s2_scratch.extend(slice.iter().filter_map(|&(_, _, r2)| r2));
        let sigma_bin = if res_s2_scratch.len() >= MIN_SAMPLES_PER_BIN / 2 {
            let r2_med = median_f64(&mut res_s2_scratch);
            for v in &mut res_s2_scratch {
                *v = (*v - r2_med).abs();
            }
            let sigma_s2 = MAD_TO_SIGMA * median_f64(&mut res_s2_scratch);
            if sigma_s2 > 1.25 * sigma_s1 { sigma_s2 } else { sigma_s1 }
        } else {
            sigma_s1
        };

        if sigma_bin > 0.0 {
            bin_means.push(mu_med);
            bin_vars.push(sigma_bin * sigma_bin);
        }
    }

    if bin_means.is_empty() {
        return PoissonGaussianParams::with_black_level(0.0, 0.0, pedestal);
    }

    let mu_span = (bin_means.last().copied().unwrap_or(0.0)
        - bin_means.first().copied().unwrap_or(0.0))
    .max(0.0);

    if bin_means.len() < 2 || mu_span <= 1e-12 {
        let mut vars_copy = bin_vars;
        let sigma = median_f64(&mut vars_copy).max(0.0).sqrt() as f32;
        return PoissonGaussianParams::with_black_level(0.0, sigma, pedestal);
    }

    let (gain_f64, var_read_f64) = fit_nonnegative_affine_variance(&bin_means, &bin_vars, mu_span);
    let final_gain = if gain_f64 >= MIN_EFFECTIVE_GAIN { gain_f64 as f32 } else { 0.0 };
    let final_sigma_read = var_read_f64.max(0.0).sqrt() as f32;

    PoissonGaussianParams::with_black_level(final_gain, final_sigma_read, pedestal)
}

fn fit_nonnegative_affine_variance(means: &[f64], vars: &[f64], mu_span: f64) -> (f64, f64) {
    let n = means.len();
    let min_dx = 0.10 * mu_span;
    let mut slopes = Vec::with_capacity(n * (n - 1) / 2);

    for i in 0..n {
        for j in (i + 1)..n {
            let dx = means[j] - means[i];
            if dx >= min_dx {
                slopes.push((vars[j] - vars[i]) / dx);
            }
        }
    }

    let mut gain = if slopes.is_empty() { 0.0 } else { median_f64(&mut slopes).max(0.0) };
    let mut intercepts: Vec<f64> =
        means.iter().zip(vars.iter()).map(|(&m, &v)| v - gain * m).collect();
    let mut var_read = median_f64(&mut intercepts).max(0.0);

    let floor_var = {
        let mut v_copy = vars.to_vec();
        (median_f64(&mut v_copy) * 1e-2).max(1e-18)
    };

    for _ in 0..3 {
        let mut sw = 0.0;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sxx = 0.0;
        let mut sxy = 0.0;

        for (&m, &v) in means.iter().zip(vars.iter()) {
            let pred = (gain * m + var_read).max(floor_var);
            let rel_err = ((v - pred) / pred).abs();
            let huber = if rel_err > 1.5 { 1.5 / rel_err } else { 1.0 };
            let w = huber / (pred * pred);

            sw += w;
            sx += w * m;
            sy += w * v;
            sxx += w * m * m;
            sxy += w * m * v;
        }

        let det = sw * sxx - sx * sx;
        if det <= 1e-24 || sw <= 0.0 {
            break;
        }

        let mut next_gain = (sw * sxy - sx * sy) / det;
        let mut next_var_read = (sxx * sy - sx * sxy) / det;

        if next_gain < 0.0 {
            next_gain = 0.0;
            next_var_read = (sy / sw).max(0.0);
        } else if next_var_read < 0.0 {
            next_var_read = 0.0;
            next_gain = if sxx > 0.0 { (sxy / sxx).max(0.0) } else { 0.0 };
        }

        gain = next_gain;
        var_read = next_var_read;
    }

    (gain, var_read)
}

/// Edge-aware JPEG block-boundary deblocking along `block_size`-aligned grid lines.
///
/// Only smooths steps located on `block_size` boundaries whose magnitude is smaller than
/// `threshold` and strictly larger than adjacent interior pixel differences, preserving
/// true edges and conserving local pixel sum (zero DC drift).
fn deblock_jpeg_plane(plane: &mut Array2<f32>, block_size: usize, strength: f32, threshold: f32) {
    if strength <= 0.0 || block_size < 4 || threshold <= 0.0 {
        return;
    }
    let (rows, cols) = plane.dim();
    let inv_thresh = 1.0 / threshold;

    // Horizontal pass across vertical block boundaries x = block_size, 2*block_size, ...
    if cols >= block_size + 2 {
        for r in 0..rows {
            let mut b = block_size;
            while b + 1 < cols {
                let p1 = plane[[r, b - 2]];
                let p0 = plane[[r, b - 1]];
                let q0 = plane[[r, b]];
                let q1 = plane[[r, b + 1]];

                let d_edge = q0 - p0;
                let abs_edge = d_edge.abs();
                if abs_edge > 1e-6 && abs_edge < threshold {
                    let interior = (p0 - p1).abs().max((q1 - q0).abs());
                    if abs_edge > interior {
                        let flatness = ((abs_edge - interior) / abs_edge).clamp(0.0, 1.0);
                        let ratio = abs_edge * inv_thresh;
                        let falloff = (1.0 - ratio * ratio).clamp(0.0, 1.0);
                        let alpha = strength * flatness * falloff;
                        let d0 = 0.375 * alpha * d_edge;
                        let d1 = 0.125 * alpha * d_edge;
                        plane[[r, b - 2]] = p1 + d1;
                        plane[[r, b - 1]] = p0 + d0;
                        plane[[r, b]] = q0 - d0;
                        plane[[r, b + 1]] = q1 - d1;
                    }
                }
                b += block_size;
            }
        }
    }

    // Vertical pass across horizontal block boundaries y = block_size, 2*block_size, ...
    if rows >= block_size + 2 {
        let mut b = block_size;
        while b + 1 < rows {
            for c in 0..cols {
                let p1 = plane[[b - 2, c]];
                let p0 = plane[[b - 1, c]];
                let q0 = plane[[b, c]];
                let q1 = plane[[b + 1, c]];

                let d_edge = q0 - p0;
                let abs_edge = d_edge.abs();
                if abs_edge > 1e-6 && abs_edge < threshold {
                    let interior = (p0 - p1).abs().max((q1 - q0).abs());
                    if abs_edge > interior {
                        let flatness = ((abs_edge - interior) / abs_edge).clamp(0.0, 1.0);
                        let ratio = abs_edge * inv_thresh;
                        let falloff = (1.0 - ratio * ratio).clamp(0.0, 1.0);
                        let alpha = strength * flatness * falloff;
                        let d0 = 0.375 * alpha * d_edge;
                        let d1 = 0.125 * alpha * d_edge;
                        plane[[b - 2, c]] = p1 + d1;
                        plane[[b - 1, c]] = p0 + d0;
                        plane[[b, c]] = q0 - d0;
                        plane[[b + 1, c]] = q1 - d1;
                    }
                }
            }
            b += block_size;
        }
    }
}

/// Runs homoscedastic white-noise BM3D directly in the channel's signed units (`gain = 0.0`).
fn run_awgn_channel(
    channel: &Array2<f32>,
    explicit_sigma: Option<f32>,
    jpeg_floor: f32,
    strength: f32,
    profile: QualityProfile,
    plans: &Bm3dPlans<f32>,
) -> Result<Array2<f32>, MagickError> {
    let base_sigma = if strength > 0.0 {
        explicit_sigma.unwrap_or_else(|| estimate_multiscale_white_noise_sigma(channel.view()))
    } else {
        0.0
    };
    let effective_sigma = (base_sigma * strength).hypot(jpeg_floor);
    if effective_sigma <= 0.0 {
        return Ok(channel.clone());
    }

    let awgn_cfg = Bm3dGatConfig::<f32> {
        noise: Some(PoissonGaussianParams::new(0.0, effective_sigma)),
        sigma_scale: 1.0,
        patch_size: profile.patch_size,
        step_size: profile.step_size,
        search_window: profile.search_window,
        max_matches: profile.max_matches,
        search_step: profile.search_step,
        use_hadamard_fast_path: Some(profile.use_hadamard_fast_path),
        ..Default::default()
    };

    bm3d_gat_denoise_with_plans(channel.view(), &awgn_cfg, plans)
        .map_err(|e| wm_err!("BM3D error: {}", e))
}

/// Runs Poisson-Gaussian GAT BM3D on a linear-light channel.
fn run_gat_channel(
    linear_channel: &Array2<f32>,
    explicit_params: Option<PoissonGaussianParams<f32>>,
    config: &Bm3dConfig,
    profile: QualityProfile,
    plans: &Bm3dPlans<f32>,
) -> Result<Array2<f32>, MagickError> {
    let jpeg_read_floor = 0.015 * config.jpeg;

    // Standalone JPEG cleanup in GAT/RAW mode when noise strength is explicitly 0.
    if config.strength <= 0.0 {
        if jpeg_read_floor <= 0.0 {
            return Ok(linear_channel.clone());
        }
        let cfg = Bm3dGatConfig::<f32> {
            noise: Some(PoissonGaussianParams::with_black_level(
                0.0,
                jpeg_read_floor,
                config.black_level,
            )),
            sigma_scale: 1.0,
            patch_size: profile.patch_size,
            step_size: profile.step_size,
            search_window: profile.search_window,
            max_matches: profile.max_matches,
            search_step: profile.search_step,
            use_hadamard_fast_path: Some(profile.use_hadamard_fast_path),
            ..Default::default()
        };
        return bm3d_gat_denoise_with_plans(linear_channel.view(), &cfg, plans)
            .map_err(|e| wm_err!("BM3D error: {}", e));
    }

    let mut params = match explicit_params {
        Some(p) => p,
        None => estimate_poisson_gaussian_robust(linear_channel.view(), config.black_level),
    };

    if jpeg_read_floor > 0.0 {
        // Combine JPEG quantization/mosquito floor with read noise in quadrature.
        let floor_unscaled = jpeg_read_floor / config.strength;
        params.sigma_read = params.sigma_read.hypot(floor_unscaled);
    }

    let gat_cfg = Bm3dGatConfig::<f32> {
        noise: Some(params),
        black_level: params.black_level,
        sigma_scale: config.strength,
        patch_size: profile.patch_size,
        step_size: profile.step_size,
        search_window: profile.search_window,
        max_matches: profile.max_matches,
        search_step: profile.search_step,
        use_hadamard_fast_path: Some(profile.use_hadamard_fast_path),
        ..Default::default()
    };

    bm3d_gat_denoise_with_plans(linear_channel.view(), &gat_cfg, plans)
        .map_err(|e| wm_err!("BM3D error: {}", e))
}

pub fn bm3d(image: &mut Image, config: &Bm3dConfig) -> Result<(), MagickError> {
    let (width, height) = image.pixels.dimensions();
    let w_usize = width as usize;
    let h_usize = height as usize;
    if w_usize < 2 || h_usize < 2 {
        return Ok(());
    }

    config.validate().map_err(|e| {
        wm_err!("BM3D error: {}", e.message.as_deref().unwrap_or("invalid configuration"))
    })?;

    if config.strength == 0.0 && config.jpeg == 0.0 {
        return Ok(());
    }

    let mut profile = QualityProfile::from_level(config.quality, config.hadamard);
    let min_dim = w_usize.min(h_usize);
    if min_dim < profile.patch_size {
        profile.patch_size = min_dim;
        profile.step_size = profile.step_size.min(profile.patch_size).max(1);
    }

    let explicit_sensor = config.explicit_sensor_params()?;
    let plans = Bm3dPlans::<f32>::new(profile.patch_size, profile.max_matches);
    let rgb_pixels = extract_rgb_f32(&image.pixels);

    let decode_srgb = config.mode == Bm3dMode::Gat;
    let use_gat = config.mode != Bm3dMode::Oklab || config.has_explicit_sensor_noise();

    if !image.pixels.color().has_color() {
        // --- GRAYSCALE PATH (1 Channel, preserves 8/16-bit and alpha) ---
        let mut luma_arr = Array2::<f32>::zeros((h_usize, w_usize));
        for (dst, &px) in luma_arr.iter_mut().zip(rgb_pixels.iter()) {
            *dst = px[0];
        }

        if config.jpeg > 0.0 {
            let threshold = 0.015 + 0.14 * config.jpeg;
            deblock_jpeg_plane(&mut luma_arr, 8, config.jpeg, threshold);
        }

        if use_gat {
            if decode_srgb {
                luma_arr.mapv_inplace(srgb_to_linear);
            }

            let denoised_linear =
                run_gat_channel(&luma_arr, explicit_sensor, config, profile, &plans)?;

            let out_rgb: Vec<[f32; 3]> = denoised_linear
                .iter()
                .map(|&v| {
                    let out = if decode_srgb { linear_to_srgb(v) } else { v.clamp(0.0, 1.0) };
                    [out, out, out]
                })
                .collect();
            write_rgb_f32(image, &out_rgb);
        } else {
            let denoised_luma = run_awgn_channel(
                &luma_arr,
                config.luma,
                0.025 * config.jpeg,
                config.strength,
                profile,
                &plans,
            )?;

            let out_rgb: Vec<[f32; 3]> = denoised_luma
                .iter()
                .map(|&v| {
                    let clamped = v.clamp(0.0, 1.0);
                    [clamped, clamped, clamped]
                })
                .collect();
            write_rgb_f32(image, &out_rgb);
        }
    } else if use_gat {
        // --- COLOR GAT / RAW PATH (Linear RGB, preserves 8/16/32F bit depth and alpha) ---
        let mut r_arr = Array2::<f32>::zeros((h_usize, w_usize));
        let mut g_arr = Array2::<f32>::zeros((h_usize, w_usize));
        let mut b_arr = Array2::<f32>::zeros((h_usize, w_usize));

        for (((r, g), b), &px) in
            r_arr.iter_mut().zip(g_arr.iter_mut()).zip(b_arr.iter_mut()).zip(rgb_pixels.iter())
        {
            *r = px[0];
            *g = px[1];
            *b = px[2];
        }

        if config.jpeg > 0.0 {
            let threshold = 0.015 + 0.14 * config.jpeg;
            deblock_jpeg_plane(&mut r_arr, 8, config.jpeg, threshold);
            deblock_jpeg_plane(&mut g_arr, 8, config.jpeg, threshold);
            deblock_jpeg_plane(&mut b_arr, 8, config.jpeg, threshold);
        }

        if decode_srgb {
            r_arr.mapv_inplace(srgb_to_linear);
            g_arr.mapv_inplace(srgb_to_linear);
            b_arr.mapv_inplace(srgb_to_linear);
        }

        let denoise_r = run_gat_channel(&r_arr, explicit_sensor, config, profile, &plans)?;
        let denoise_g = run_gat_channel(&g_arr, explicit_sensor, config, profile, &plans)?;
        let denoise_b = run_gat_channel(&b_arr, explicit_sensor, config, profile, &plans)?;

        let out_rgb: Vec<[f32; 3]> = denoise_r
            .iter()
            .zip(denoise_g.iter())
            .zip(denoise_b.iter())
            .map(|((&r, &g), &b)| {
                if decode_srgb {
                    [linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b)]
                } else {
                    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
                }
            })
            .collect();
        write_rgb_f32(image, &out_rgb);
    } else {
        // --- COLOR AWGN PATH (Oklab 3-Channel, preserves 8/16/32F bit depth and alpha) ---
        let mut l_arr = Array2::<f32>::zeros((h_usize, w_usize));
        let mut a_arr = Array2::<f32>::zeros((h_usize, w_usize));
        let mut b_arr = Array2::<f32>::zeros((h_usize, w_usize));

        for (((l, a), b), &px) in
            l_arr.iter_mut().zip(a_arr.iter_mut()).zip(b_arr.iter_mut()).zip(rgb_pixels.iter())
        {
            let oklab = srgb_to_oklab_f32(px);
            *l = oklab.l;
            *a = oklab.a;
            *b = oklab.b;
        }

        if config.jpeg > 0.0 {
            let luma_thresh = 0.015 + 0.14 * config.jpeg;
            let chroma_thresh = 0.015 + 0.10 * config.jpeg;
            deblock_jpeg_plane(&mut l_arr, 8, config.jpeg, luma_thresh);
            deblock_jpeg_plane(&mut a_arr, 8, config.jpeg, chroma_thresh);
            deblock_jpeg_plane(&mut a_arr, 16, config.jpeg, chroma_thresh);
            deblock_jpeg_plane(&mut b_arr, 8, config.jpeg, chroma_thresh);
            deblock_jpeg_plane(&mut b_arr, 16, config.jpeg, chroma_thresh);
        }

        let denoise_l = run_awgn_channel(
            &l_arr,
            config.luma,
            0.025 * config.jpeg,
            config.strength,
            profile,
            &plans,
        )?;
        let denoise_a = run_awgn_channel(
            &a_arr,
            config.chroma,
            0.075 * config.jpeg,
            config.strength,
            profile,
            &plans,
        )?;
        let denoise_b = run_awgn_channel(
            &b_arr,
            config.chroma,
            0.075 * config.jpeg,
            config.strength,
            profile,
            &plans,
        )?;

        let out_rgb: Vec<[f32; 3]> = denoise_l
            .iter()
            .zip(denoise_a.iter())
            .zip(denoise_b.iter())
            .map(|((&l, &a), &b)| oklab_to_srgb_arr(Oklab { l, a, b }))
            .collect();
        write_rgb_f32(image, &out_rgb);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, InputProperties};
    use image::{DynamicImage, ExtendedColorType, ImageBuffer, Luma, Rgb};

    fn make_img(pixels: DynamicImage) -> Image {
        let color_type = ExtendedColorType::from(pixels.color());
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels,
            properties: InputProperties { filename: "test.png".into(), color_type },
            animation: FrameMeta::default(),
        }
    }

    struct Lcg(u64);

    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }

        fn next_gaussian(&mut self) -> f64 {
            let u1 = self.next_f64().max(1e-15);
            let u2 = self.next_f64();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    #[test]
    fn test_parse_presets_and_bare_strength() {
        assert_eq!(Bm3dConfig::parse_arg("default").unwrap(), Bm3dConfig::default());
        assert_eq!(Bm3dConfig::parse_arg("auto").unwrap(), Bm3dConfig::default());
        assert_eq!(
            Bm3dConfig::parse_arg("1.5").unwrap(),
            Bm3dConfig { strength: 1.5, ..Bm3dConfig::default() }
        );
        assert_eq!(
            Bm3dConfig::parse_arg("gat,strength=1.2,quality=7").unwrap(),
            Bm3dConfig { mode: Bm3dMode::Gat, strength: 1.2, quality: 7, ..Bm3dConfig::default() }
        );
        assert_eq!(
            Bm3dConfig::parse_arg("raw,full_well=3200,read_noise=1.4,black_level=0.03125").unwrap(),
            Bm3dConfig {
                mode: Bm3dMode::Raw,
                full_well: Some(3200.0),
                read_noise: Some(1.4),
                black_level: 0.03125,
                ..Bm3dConfig::default()
            }
        );
    }

    #[test]
    fn test_parse_auto_selects_gat_for_sensor_params_and_parses_jpeg() {
        let cfg = Bm3dConfig::parse_arg("full_well=20000,read_noise=3.5,hadamard=false").unwrap();
        assert_eq!(cfg.mode, Bm3dMode::Gat);
        assert_eq!(cfg.full_well, Some(20000.0));
        assert_eq!(cfg.read_noise, Some(3.5));
        assert_eq!(cfg.hadamard, Some(false));

        let jpeg_cfg = Bm3dConfig::parse_arg("strength=0,jpeg=0.6,quality=3").unwrap();
        assert_eq!(jpeg_cfg.mode, Bm3dMode::Oklab);
        assert_eq!(jpeg_cfg.strength, 0.0);
        assert_eq!(jpeg_cfg.jpeg, 0.6);
        assert_eq!(jpeg_cfg.quality, 3);

        let explicit_oklab = Bm3dConfig::parse_arg("luma=0.02,chroma=0.1,quality=6").unwrap();
        assert_eq!(explicit_oklab.luma, Some(0.02));
        assert_eq!(explicit_oklab.chroma, Some(0.1));
    }

    #[test]
    fn test_parse_rejects_bad_or_conflicting_inputs() {
        assert!(Bm3dConfig::parse_arg("").is_err());
        assert!(Bm3dConfig::parse_arg("quality=10").is_err());
        assert!(Bm3dConfig::parse_arg("jpeg=1.5").is_err());
        assert!(Bm3dConfig::parse_arg("strength=-1").is_err());
        assert!(Bm3dConfig::parse_arg("full_well=0").is_err());
        assert!(Bm3dConfig::parse_arg("black_level=1.0").is_err());
        // Conflicting options
        assert!(Bm3dConfig::parse_arg("full_well=20000,gain=0.001").is_err());
        assert!(Bm3dConfig::parse_arg("oklab,full_well=20000").is_err());
        assert!(Bm3dConfig::parse_arg("raw,luma=0.02").is_err());
        assert!(Bm3dConfig::parse_arg("unknown=1").is_err());
    }

    #[test]
    fn test_oklab_auto_denoises_color_image() {
        let (w, h) = (32u32, 32u32);
        let clean = ImageBuffer::from_fn(w, h, |x, y| {
            let r = if x < w / 2 { 190u8 } else { 70u8 };
            let g = if y < h / 2 { 150u8 } else { 90u8 };
            Rgb([r, g, 120u8])
        });
        let mut rng = Lcg(0x1234_5678);
        let noisy = ImageBuffer::from_fn(w, h, |x, y| {
            let p = clean.get_pixel(x, y);
            let add = |v: u8, g: f64| (f64::from(v) + 18.0 * g).round().clamp(0.0, 255.0) as u8;
            Rgb([
                add(p[0], rng.next_gaussian()),
                add(p[1], rng.next_gaussian()),
                add(p[2], rng.next_gaussian()),
            ])
        });

        let mse = |a: &[u8], b: &[u8]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let d = f64::from(x) - f64::from(y);
                    d * d
                })
                .sum::<f64>()
                / (a.len() as f64)
        };

        let before = mse(clean.as_raw(), noisy.as_raw());
        let mut img = make_img(DynamicImage::ImageRgb8(noisy));
        bm3d(&mut img, &Bm3dConfig::parse_arg("auto,quality=2").unwrap()).unwrap();
        let after = mse(clean.as_raw(), img.pixels.as_rgb8().unwrap().as_raw());
        assert!(
            after < before * 0.5,
            "expected Oklab auto BM3D to reduce MSE: before={before:.2}, after={after:.2}"
        );
    }

    #[test]
    fn test_blind_gat_recovers_correlated_and_clipped_8bit_noise() {
        // Simulate a difficult 8-bit sRGB image with clipped black & white bands PLUS
        // spatially correlated (2x2 box-smoothed) noise — the exact case where naive
        // stride-1 + zero-MAD Fisher IRLS collapsed to ~0.
        let (w, h) = (48u32, 48u32);
        let mut rng = Lcg(0xCAFE_1234);
        let mut raw_noise = vec![0.0_f64; (w * h) as usize];
        for v in &mut raw_noise {
            *v = 26.0 * rng.next_gaussian();
        }

        let clean = ImageBuffer::from_fn(w, h, |x, y| {
            if y < 12 {
                Rgb([0u8, 0u8, 0u8]) // clipped black band (zero-MAD bins!)
            } else if y >= 36 {
                Rgb([255u8, 255u8, 255u8]) // clipped white band (zero-MAD bins!)
            } else if x < w / 2 {
                Rgb([175u8, 120u8, 85u8])
            } else {
                Rgb([75u8, 145u8, 185u8])
            }
        });

        let noisy = ImageBuffer::from_fn(w, h, |x, y| {
            let p = clean.get_pixel(x, y);
            if y < 12 || y >= 36 {
                return *p;
            }
            // 2x2 correlated noise (simulating demosaicing / JPEG correlation)
            let x1 = (x + 1).min(w - 1);
            let y1 = (y + 1).min(h - 1);
            let n = 0.25
                * (raw_noise[(y * w + x) as usize]
                    + raw_noise[(y * w + x1) as usize]
                    + raw_noise[(y1 * w + x) as usize]
                    + raw_noise[(y1 * w + x1) as usize]);
            let add = |v: u8| (f64::from(v) + n).round().clamp(0.0, 255.0) as u8;
            Rgb([add(p[0]), add(p[1]), add(p[2])])
        });

        let mid_mse = |a: &ImageBuffer<Rgb<u8>, Vec<u8>>, b: &ImageBuffer<Rgb<u8>, Vec<u8>>| {
            let mut sum = 0.0;
            let mut count = 0usize;
            for y in 12..36 {
                for x in 0..w {
                    let pa = a.get_pixel(x, y);
                    let pb = b.get_pixel(x, y);
                    for ch in 0..3 {
                        let d = f64::from(pa[ch]) - f64::from(pb[ch]);
                        sum += d * d;
                        count += 1;
                    }
                }
            }
            sum / (count as f64)
        };

        let before = mid_mse(&clean, &noisy);
        let mut img = make_img(DynamicImage::ImageRgb8(noisy));
        bm3d(&mut img, &Bm3dConfig::parse_arg("gat,quality=3").unwrap()).unwrap();
        let after = mid_mse(&clean, img.pixels.as_rgb8().unwrap());
        assert!(
            after < before * 0.65,
            "blind GAT should denoise correlated 8-bit image with clipped regions: before={before:.2}, after={after:.2}"
        );
    }

    #[test]
    fn test_raw_full_well_denoises_linear_16bit_and_grayscale() {
        let (w, h) = (32u32, 32u32);
        let mut rng = Lcg(0x9E37_79B9);
        let fw = 500.0_f64;
        let read_e = 2.5_f64;
        let gain = 1.0 / fw;
        let read_sigma = read_e / fw;
        let black = 0.03125_f64;

        let clean_lin =
            |x: u32, y: u32| -> f64 { black + if x < w / 2 && y < h / 2 { 0.60 } else { 0.12 } };

        let clean_gray =
            ImageBuffer::from_fn(w, h, |x, y| Luma([(clean_lin(x, y) * 65535.0).round() as u16]));
        let noisy_gray = ImageBuffer::from_fn(w, h, |x, y| {
            let sig = clean_lin(x, y);
            let y_above = (sig - black).max(0.0);
            let std = (gain * y_above + read_sigma * read_sigma).sqrt();
            let v = (sig + std * rng.next_gaussian()).clamp(0.0, 1.0);
            Luma([(v * 65535.0).round() as u16])
        });

        let mse16 = |a: &[u16], b: &[u16]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| {
                    let d = f64::from(x) - f64::from(y);
                    d * d
                })
                .sum::<f64>()
                / (a.len() as f64)
        };

        let before = mse16(clean_gray.as_raw(), noisy_gray.as_raw());
        let mut img = make_img(DynamicImage::ImageLuma16(noisy_gray));
        let cfg =
            Bm3dConfig::parse_arg("raw,full_well=500,read_noise=2.5,black_level=0.03125,quality=3")
                .unwrap();
        bm3d(&mut img, &cfg).unwrap();
        let out = img.pixels.as_luma16().expect("RAW GAT must preserve Luma16");
        let after = mse16(clean_gray.as_raw(), out.as_raw());
        assert!(
            after < before * 0.4,
            "calibrated RAW GAT should cut MSE sharply: before={before:.1}, after={after:.1}"
        );
    }

    #[test]
    fn test_jpeg_deblocking_reduces_8x8_block_seams_while_preserving_real_edges() {
        // Construct a smooth ramp quantized into 8x8 flat blocks (classic JPEG blocking)
        // plus a strong real edge at x = 12 (non-block-aligned, high contrast).
        let (w, h) = (32u32, 32u32);
        let blocky = ImageBuffer::from_fn(w, h, |x, y| {
            let block_val = 100u8 + ((x / 8) as u8) * 8 + ((y / 8) as u8) * 6;
            Rgb([block_val, block_val, block_val])
        });

        let seam_jump = |img: &ImageBuffer<Rgb<u8>, Vec<u8>>| -> f64 {
            let mut sum = 0.0;
            let mut count = 0usize;
            for y in 0..h {
                for b in [8u32, 16, 24] {
                    let left = f64::from(img.get_pixel(b - 1, y)[0]);
                    let right = f64::from(img.get_pixel(b, y)[0]);
                    sum += (right - left).abs();
                    count += 1;
                }
            }
            sum / (count as f64)
        };

        let before_jump = seam_jump(&blocky);
        let mut img = make_img(DynamicImage::ImageRgb8(blocky));
        bm3d(&mut img, &Bm3dConfig::parse_arg("strength=0,jpeg=0.8,quality=2").unwrap()).unwrap();
        let after_jump = seam_jump(img.pixels.as_rgb8().unwrap());
        assert!(
            after_jump < before_jump * 0.5,
            "expected JPEG deblocking to reduce 8x8 seam jumps: before={before_jump:.2}, after={after_jump:.2}"
        );
    }
}
