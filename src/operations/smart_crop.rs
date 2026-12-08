//! Smart / saliency-aware cropping (`-smart-crop`), supporting photo attention/saliency,
//! local entropy, edge energy, and Wolf-Jolion adaptive foreground-ink scoring.

use image::{DynamicImage, GrayImage, RgbImage, math::Rect};

use crate::{
    arg_parse_err::ArgParseErr,
    arg_parsers::Filter,
    error::MagickError,
    image::Image,
    operations::{
        resize::resize_to_exact,
        wolf_jolion::{WolfJolionConfig, compute_wolf_jolion_stats},
    },
};

/// Saliency scoring mode used by `-smart-crop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SmartCropMode {
    /// Combined photo saliency: Sobel edges, OKLab chroma, and warm skin-tone affinity.
    #[default]
    Attention,
    /// Local luminance standard deviation + detail energy (information density).
    Entropy,
    /// Pure Sobel gradient magnitude energy.
    Edge,
    /// Wolf-Jolion adaptive foreground-ink and normalized local contrast energy.
    WolfJolion,
}

impl SmartCropMode {
    pub fn parse(s: &str) -> Result<Self, ArgParseErr> {
        match s.trim().to_ascii_lowercase().as_str() {
            "attention" | "saliency" | "auto" => Ok(Self::Attention),
            "entropy" | "variance" => Ok(Self::Entropy),
            "edge" | "edges" | "gradient" | "sobel" => Ok(Self::Edge),
            "wolf-jolion" | "wolf_jolion" | "wolf" | "document" => Ok(Self::WolfJolion),
            other => Err(ArgParseErr::with_msg(format!(
                "unsupported smart-crop mode `{other}` (expected: attention, saliency, entropy, edge, wolf-jolion)"
            ))),
        }
    }
}

/// How `-smart-crop` handles target dimensions relative to the input image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SmartCropFit {
    /// Directly crop a `min(W, img_w) x min(H, img_h)` window without resizing.
    #[default]
    Crop,
    /// Crop the highest-scoring window matching `W:H` aspect ratio, then resize to exact `WxH`.
    Cover,
}

/// Target size or aspect ratio for `-smart-crop`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SmartCropTarget {
    Pixels { width: u32, height: u32 },
    Percent { width_pct: f64, height_pct: f64 },
    Aspect { num: f64, den: f64 },
}

/// Configuration for `-smart-crop`.
#[derive(Debug, Clone, PartialEq)]
pub struct SmartCropConfig {
    pub target: SmartCropTarget,
    pub mode: SmartCropMode,
    pub fit: SmartCropFit,
    /// Local window size for `wolf-jolion` and `entropy` modes.
    pub window_size: u32,
    /// Wolf-Jolion sensitivity factor `k`.
    pub k: f32,
    /// Center-preference tie-break strength in `[0.0, 1.0]`.
    pub center_bias: f64,
    /// Resampling filter used when `fit == SmartCropFit::Cover`.
    pub filter: Option<Filter>,
}

impl SmartCropConfig {
    /// Parses `-smart-crop <WxH[^]|W%xH%|W:H>[,mode=...][,fit=crop|cover][,window=...][,k=...][,bias=...]`.
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg(
                "smart-crop requires dimensions or aspect ratio (e.g. `300x200`, `300x200^,mode=attention`, `16:9,mode=wolf-jolion`)",
            ));
        }

        let mut parts = trimmed.split(',').map(str::trim).filter(|p| !p.is_empty());
        let first = parts.next().ok_or_else(|| {
            ArgParseErr::with_msg("smart-crop requires target dimensions or aspect ratio")
        })?;

        let (target, mut fit) = parse_target(first)?;
        let mut mode = SmartCropMode::Attention;
        let mut window_size = 15u32;
        let mut k = 0.5f32;
        let mut center_bias = 0.15f64;

        for token in parts {
            if let Some((key, val)) = token.split_once('=') {
                let key = key.trim().to_ascii_lowercase();
                let val = val.trim();
                match key.as_str() {
                    "mode" | "method" | "metric" => {
                        mode = SmartCropMode::parse(val)?;
                    }
                    "fit" => {
                        fit = match val.to_ascii_lowercase().as_str() {
                            "crop" | "exact" => SmartCropFit::Crop,
                            "cover" | "fill" | "thumb" | "thumbnail" => SmartCropFit::Cover,
                            other => {
                                return Err(ArgParseErr::with_msg(format!(
                                    "unsupported smart-crop fit `{other}` (expected: crop, cover)"
                                )));
                            }
                        };
                    }
                    "window" | "window_size" | "win" => {
                        let w = val.parse::<u32>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid smart-crop window `{val}`"))
                        })?;
                        if w == 0 {
                            return Err(ArgParseErr::with_msg(
                                "smart-crop window must be greater than 0",
                            ));
                        }
                        window_size = w;
                    }
                    "k" => {
                        let parsed = val.parse::<f32>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid smart-crop k `{val}`"))
                        })?;
                        if !parsed.is_finite() {
                            return Err(ArgParseErr::with_msg("smart-crop k must be finite"));
                        }
                        k = parsed;
                    }
                    "bias" | "center" | "center_bias" => {
                        let b = val.parse::<f64>().map_err(|_| {
                            ArgParseErr::with_msg(format!("invalid smart-crop bias `{val}`"))
                        })?;
                        if !b.is_finite() || !(0.0..=1.0).contains(&b) {
                            return Err(ArgParseErr::with_msg(
                                "smart-crop bias must be between 0.0 and 1.0",
                            ));
                        }
                        center_bias = b;
                    }
                    other => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unknown smart-crop option `{other}` (expected: mode, fit, window, k, bias)"
                        )));
                    }
                }
            } else if let Ok(parsed_mode) = SmartCropMode::parse(token) {
                mode = parsed_mode;
            } else {
                match token.to_ascii_lowercase().as_str() {
                    "cover" | "fill" => fit = SmartCropFit::Cover,
                    "crop" => fit = SmartCropFit::Crop,
                    other => {
                        return Err(ArgParseErr::with_msg(format!(
                            "unrecognized smart-crop option `{other}`"
                        )));
                    }
                }
            }
        }

        Ok(Self { target, mode, fit, window_size, k, center_bias, filter: None })
    }
}

fn parse_target(spec: &str) -> Result<(SmartCropTarget, SmartCropFit), ArgParseErr> {
    let (spec, fit) = if let Some(stripped) = spec.strip_suffix('^') {
        (stripped.trim(), SmartCropFit::Cover)
    } else {
        (spec.trim(), SmartCropFit::Crop)
    };

    if let Some((num_s, den_s)) = spec.split_once(':') {
        let num = num_s
            .trim()
            .parse::<f64>()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid aspect ratio width `{num_s}`")))?;
        let den = den_s
            .trim()
            .parse::<f64>()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid aspect ratio height `{den_s}`")))?;
        if !num.is_finite() || !den.is_finite() || num <= 0.0 || den <= 0.0 {
            return Err(ArgParseErr::with_msg("aspect ratio values must be positive"));
        }
        return Ok((SmartCropTarget::Aspect { num, den }, SmartCropFit::Crop));
    }

    let (w_s, h_s) = spec.split_once('x').or_else(|| spec.split_once('X')).ok_or_else(|| {
        ArgParseErr::with_msg(format!(
            "invalid smart-crop target `{spec}` (expected `WxH`, `WxH^`, `W%xH%`, or `W:H`)"
        ))
    })?;

    if w_s.contains('%') || h_s.contains('%') {
        let w = w_s
            .trim()
            .trim_end_matches('%')
            .parse::<f64>()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid percentage width `{w_s}`")))?;
        let h = h_s
            .trim()
            .trim_end_matches('%')
            .parse::<f64>()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid percentage height `{h_s}`")))?;
        if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 || w > 100.0 || h > 100.0 {
            return Err(ArgParseErr::with_msg(
                "percentage smart-crop dimensions must be within (0, 100]",
            ));
        }
        return Ok((SmartCropTarget::Percent { width_pct: w, height_pct: h }, SmartCropFit::Crop));
    }

    let width = w_s
        .trim()
        .parse::<u32>()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid smart-crop width `{w_s}`")))?;
    let height = h_s
        .trim()
        .parse::<u32>()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid smart-crop height `{h_s}`")))?;
    if width == 0 || height == 0 {
        return Err(ArgParseErr::with_msg("smart-crop dimensions must be positive"));
    }

    Ok((SmartCropTarget::Pixels { width, height }, fit))
}

/// Computes the crop rectangle dimensions on `(img_w, img_h)` and optional final resize size.
fn resolve_crop_and_output_dims(
    img_w: u32,
    img_h: u32,
    config: &SmartCropConfig,
) -> ((u32, u32), Option<(u32, u32)>) {
    match config.target {
        SmartCropTarget::Pixels { width, height } => match config.fit {
            SmartCropFit::Crop => ((width.min(img_w).max(1), height.min(img_h).max(1)), None),
            SmartCropFit::Cover => {
                let (cw, ch) =
                    largest_inscribed_aspect(img_w, img_h, f64::from(width), f64::from(height));
                ((cw, ch), Some((width, height)))
            }
        },
        SmartCropTarget::Percent { width_pct, height_pct } => {
            let cw = ((f64::from(img_w) * width_pct / 100.0).round() as u32).clamp(1, img_w);
            let ch = ((f64::from(img_h) * height_pct / 100.0).round() as u32).clamp(1, img_h);
            ((cw, ch), None)
        }
        SmartCropTarget::Aspect { num, den } => {
            let (cw, ch) = largest_inscribed_aspect(img_w, img_h, num, den);
            ((cw, ch), None)
        }
    }
}

fn largest_inscribed_aspect(img_w: u32, img_h: u32, num: f64, den: f64) -> (u32, u32) {
    let target_aspect = num / den;
    let src_aspect = f64::from(img_w) / f64::from(img_h);
    if src_aspect > target_aspect {
        let cw = ((f64::from(img_h) * target_aspect).round() as u32).clamp(1, img_w);
        (cw, img_h)
    } else {
        let ch = ((f64::from(img_w) / target_aspect).round() as u32).clamp(1, img_h);
        (img_w, ch)
    }
}

/// Applies `-smart-crop` to `image`.
pub fn smart_crop(image: &mut Image, config: &SmartCropConfig) -> Result<(), MagickError> {
    let img_w = image.pixels.width();
    let img_h = image.pixels.height();
    if img_w == 0 || img_h == 0 {
        return Ok(());
    }

    let ((crop_w, crop_h), resize_target) = resolve_crop_and_output_dims(img_w, img_h, config);

    let (crop_x, crop_y) = if crop_w >= img_w && crop_h >= img_h {
        (0, 0)
    } else {
        find_best_crop_origin(&image.pixels, crop_w, crop_h, config)?
    };

    if crop_w < img_w || crop_h < img_h {
        image.pixels =
            image.pixels.crop(Rect { x: crop_x, y: crop_y, width: crop_w, height: crop_h });
    }

    if let Some((out_w, out_h)) = resize_target
        && (image.pixels.width() != out_w || image.pixels.height() != out_h)
    {
        resize_to_exact(&mut image.pixels, out_w, out_h, config.filter)?;
    }

    Ok(())
}

/// Finds the optimal top-left `(x, y)` crop coordinates on `src` using a downscaled analysis grid
/// and an `O(W * H)` summed-area table for exact global window evaluation.
fn find_best_crop_origin(
    src: &DynamicImage,
    crop_w: u32,
    crop_h: u32,
    config: &SmartCropConfig,
) -> Result<(u32, u32), MagickError> {
    const MAX_ANALYSIS_DIM: u32 = 384;

    let img_w = src.width();
    let img_h = src.height();
    let max_dim = img_w.max(img_h);

    let (work_w, work_h, scale) = if max_dim > MAX_ANALYSIS_DIM {
        let scale = f64::from(MAX_ANALYSIS_DIM) / f64::from(max_dim);
        let ww = ((f64::from(img_w) * scale).round() as u32).max(1);
        let wh = ((f64::from(img_h) * scale).round() as u32).max(1);
        (ww, wh, scale)
    } else {
        (img_w, img_h, 1.0)
    };

    let mut work_rgb = DynamicImage::ImageRgb8(src.to_rgb8());
    if work_w != img_w || work_h != img_h {
        resize_to_exact(&mut work_rgb, work_w, work_h, Some(Filter::Triangle))?;
    }
    let rgb = work_rgb.to_rgb8();

    let scaled_window = ((f64::from(config.window_size) * scale).round() as u32).max(3);
    let energy = compute_energy_map(&rgb, config.mode, scaled_window, config.k);

    // Build summed-area table (SAT) of energy map
    let sat_w = (work_w as usize) + 1;
    let sat_h = (work_h as usize) + 1;
    let mut sat = vec![0.0f64; sat_w * sat_h];

    for y in 0..(work_h as usize) {
        let mut row_sum = 0.0f64;
        for x in 0..(work_w as usize) {
            row_sum += energy[y * (work_w as usize) + x];
            sat[(y + 1) * sat_w + (x + 1)] = sat[y * sat_w + (x + 1)] + row_sum;
        }
    }

    let win_w = ((f64::from(crop_w) * f64::from(work_w) / f64::from(img_w)).round() as u32)
        .clamp(1, work_w);
    let win_h = ((f64::from(crop_h) * f64::from(work_h) / f64::from(img_h)).round() as u32)
        .clamp(1, work_h);

    let max_x = work_w - win_w;
    let max_y = work_h - win_h;

    let half_w = f64::from(work_w) * 0.5;
    let half_h = f64::from(work_h) * 0.5;
    let inv_half_w = if half_w > 0.0 { 1.0 / half_w } else { 0.0 };
    let inv_half_h = if half_h > 0.0 { 1.0 / half_h } else { 0.0 };

    let mut best_x = max_x / 2;
    let mut best_y = max_y / 2;
    let mut best_score = f64::NEG_INFINITY;

    let ww = win_w as usize;
    let wh = win_h as usize;

    for y in 0..=max_y {
        let y0 = y as usize;
        let y1 = y0 + wh;
        let cy = f64::from(y) + f64::from(win_h) * 0.5;
        let dy = (cy - half_h) * inv_half_h;
        let dy2 = dy * dy;

        for x in 0..=max_x {
            let x0 = x as usize;
            let x1 = x0 + ww;
            let sum = sat[y1 * sat_w + x1] - sat[y0 * sat_w + x1] - sat[y1 * sat_w + x0]
                + sat[y0 * sat_w + x0];

            let cx = f64::from(x) + f64::from(win_w) * 0.5;
            let dx = (cx - half_w) * inv_half_w;
            let dist_sq = ((dx * dx + dy2) * 0.5).clamp(0.0, 1.0);

            // Gentle center tie-breaker that preserves strong off-center subjects
            let score = sum * (1.0 - config.center_bias * 0.25 * dist_sq) + 1e-9 * (1.0 - dist_sq);

            if score > best_score {
                best_score = score;
                best_x = x;
                best_y = y;
            }
        }
    }

    let full_max_x = img_w - crop_w;
    let full_max_y = img_h - crop_h;

    let crop_x = if max_x == 0 {
        0
    } else {
        ((f64::from(best_x) / f64::from(max_x)) * f64::from(full_max_x)).round() as u32
    }
    .min(full_max_x);

    let crop_y = if max_y == 0 {
        0
    } else {
        ((f64::from(best_y) / f64::from(max_y)) * f64::from(full_max_y)).round() as u32
    }
    .min(full_max_y);

    Ok((crop_x, crop_y))
}

fn compute_energy_map(rgb: &RgbImage, mode: SmartCropMode, window_size: u32, k: f32) -> Vec<f64> {
    match mode {
        SmartCropMode::Attention => compute_attention_energy(rgb),
        SmartCropMode::Edge => compute_sobel_energy(&rgb_to_luma(rgb)),
        SmartCropMode::Entropy => compute_entropy_energy(&rgb_to_luma(rgb), window_size),
        SmartCropMode::WolfJolion => compute_wolf_jolion_energy(&rgb_to_luma(rgb), window_size, k),
    }
}

fn rgb_to_luma(rgb: &RgbImage) -> GrayImage {
    let (w, h) = rgb.dimensions();
    let mut gray = GrayImage::new(w, h);
    let (chunks, _) = rgb.as_raw().as_chunks::<3>();
    for (dst, src) in gray.as_mut().iter_mut().zip(chunks) {
        let y =
            0.2126 * f64::from(src[0]) + 0.7152 * f64::from(src[1]) + 0.0722 * f64::from(src[2]);
        *dst = y.round().clamp(0.0, 255.0) as u8;
    }
    gray
}

/// Sobel gradient magnitude normalized into `[0.0, 1.0]`.
fn compute_sobel_energy(gray: &GrayImage) -> Vec<f64> {
    let (w, h) = gray.dimensions();
    let w_usize = w as usize;
    let h_usize = h as usize;
    let raw = gray.as_raw();
    let mut energy = vec![0.0f64; w_usize * h_usize];

    if w_usize < 3 || h_usize < 3 {
        return energy;
    }

    let sample = |x: usize, y: usize| -> f64 { f64::from(raw[y * w_usize + x]) };

    // Maximum possible Sobel gradient magnitude on 8-bit luma is sqrt((4*255)^2 + (4*255)^2) ≈ 1442.5
    let inv_max = 1.0 / (4.0 * 255.0 * std::f64::consts::SQRT_2);

    for y in 1..(h_usize - 1) {
        for x in 1..(w_usize - 1) {
            let tl = sample(x - 1, y - 1);
            let tc = sample(x, y - 1);
            let tr = sample(x + 1, y - 1);
            let ml = sample(x - 1, y);
            let mr = sample(x + 1, y);
            let bl = sample(x - 1, y + 1);
            let bc = sample(x, y + 1);
            let br = sample(x + 1, y + 1);

            let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            energy[y * w_usize + x] = (gx * gx + gy * gy).sqrt() * inv_max;
        }
    }

    energy
}

/// Photo saliency combining Sobel edge magnitude, OKLab perceptual chroma, and YCbCr skin affinity.
fn compute_attention_energy(rgb: &RgbImage) -> Vec<f64> {
    let gray = rgb_to_luma(rgb);
    let edges = compute_sobel_energy(&gray);
    let (w, h) = rgb.dimensions();
    let total = (w as usize) * (h as usize);
    let raw = rgb.as_raw();
    let mut energy = vec![0.0f64; total];

    for i in 0..total {
        let r = raw[i * 3];
        let g = raw[i * 3 + 1];
        let b = raw[i * 3 + 2];

        // Perceptual chroma in OKLab (max sRGB chroma is ~0.33)
        let lab = oklab::srgb_to_oklab(oklab::Rgb::new(r, g, b));
        let chroma = ((f64::from(lab.a) * f64::from(lab.a) + f64::from(lab.b) * f64::from(lab.b))
            .sqrt()
            / 0.33)
            .clamp(0.0, 1.0);

        // Smooth YCbCr skin-tone likelihood
        let rf = f64::from(r);
        let gf = f64::from(g);
        let bf = f64::from(b);
        let y_luma = 0.299 * rf + 0.587 * gf + 0.114 * bf;
        let cb = 128.0 - 0.168_736 * rf - 0.331_264 * gf + 0.5 * bf;
        let cr = 128.0 + 0.5 * rf - 0.418_688 * gf - 0.081_312 * bf;

        let skin = if y_luma > 40.0 && y_luma < 245.0 {
            let dcb = (cb - 102.0) / 22.0;
            let dcr = (cr - 153.0) / 18.0;
            (-0.5 * (dcb * dcb + dcr * dcr)).exp()
        } else {
            0.0
        };

        energy[i] = 0.55 * edges[i] + 0.30 * chroma + 0.15 * skin;
    }

    energy
}

/// Local information density combining integral-image local standard deviation and Sobel detail.
fn compute_entropy_energy(gray: &GrayImage, window_size: u32) -> Vec<f64> {
    let (width, height) = gray.dimensions();
    let total = (width as usize) * (height as usize);
    if total == 0 {
        return Vec::new();
    }

    let w_int = (width + 1) as usize;
    let mut int_sum = vec![0u64; w_int * (height + 1) as usize];
    let mut int_sq_sum = vec![0u64; w_int * (height + 1) as usize];
    let idx = |x: u32, y: u32| -> usize { (y as usize) * w_int + (x as usize) };

    for y in 0..height {
        for x in 0..width {
            let v = u64::from(gray.get_pixel(x, y)[0]);
            let sq = v * v;
            int_sum[idx(x + 1, y + 1)] =
                v + int_sum[idx(x + 1, y)] + int_sum[idx(x, y + 1)] - int_sum[idx(x, y)];
            int_sq_sum[idx(x + 1, y + 1)] =
                sq + int_sq_sum[idx(x + 1, y)] + int_sq_sum[idx(x, y + 1)] - int_sq_sum[idx(x, y)];
        }
    }

    let edges = compute_sobel_energy(gray);
    let half_w = window_size / 2;
    let mut energy = vec![0.0f64; total];

    for y in 0..height {
        for x in 0..width {
            let x1 = x.saturating_sub(half_w);
            let x2 = (x + half_w).min(width - 1);
            let y1 = y.saturating_sub(half_w);
            let y2 = (y + half_w).min(height - 1);
            let area = f64::from((x2 - x1 + 1) * (y2 - y1 + 1));

            let sum = int_sum[idx(x2 + 1, y2 + 1)] + int_sum[idx(x1, y1)]
                - int_sum[idx(x2 + 1, y1)]
                - int_sum[idx(x1, y2 + 1)];
            let sq_sum = int_sq_sum[idx(x2 + 1, y2 + 1)] + int_sq_sum[idx(x1, y1)]
                - int_sq_sum[idx(x2 + 1, y1)]
                - int_sq_sum[idx(x1, y2 + 1)];

            let mean = sum as f64 / area;
            let var = ((sq_sum as f64) - mean * mean * area) / area;
            let std_norm = if var > 0.0 { (var.sqrt() / 128.0).min(1.0) } else { 0.0 };

            let p = (y as usize) * (width as usize) + (x as usize);
            energy[p] = 0.65 * std_norm + 0.35 * edges[p];
        }
    }

    energy
}

/// Wolf-Jolion adaptive foreground-ink & normalized local-contrast energy map.
///
/// Excels on documents, receipts, handwriting, diagrams, and uneven illumination where
/// Wolf-Jolion's adaptive threshold `T(x, y)` isolates true ink/foreground from shading gradients.
fn compute_wolf_jolion_energy(gray: &GrayImage, window_size: u32, k: f32) -> Vec<f64> {
    let config = WolfJolionConfig { window_size, k };
    let stats = compute_wolf_jolion_stats(gray, &config);
    let total = (stats.width as usize) * (stats.height as usize);
    let raw = gray.as_raw();
    let mut energy = vec![0.0f64; total];

    for i in 0..total {
        let val = f64::from(raw[i]);
        let threshold = stats.thresholds[i];
        let norm_std = stats.normalized_std_dev[i];

        if val < threshold {
            // Foreground ink pixel detected by Wolf-Jolion
            let ink_depth = ((threshold - val) / 255.0).clamp(0.0, 1.0);
            energy[i] = 1.0 + ink_depth + 0.5 * norm_std;
        } else {
            // Background pixel: keep only weak local-contrast residual
            energy[i] = 0.05 * norm_std;
        }
    }

    energy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, Image, InputProperties};
    use image::{GenericImageView, Rgb, RgbImage};
    use std::ffi::OsString;

    fn test_image(pixels: DynamicImage) -> Image {
        let color_type = pixels.color().into();
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels,
            properties: InputProperties { filename: OsString::from("test.png"), color_type },
            animation: FrameMeta::default(),
        }
    }

    #[test]
    fn parses_smart_crop_variants() {
        let cfg = SmartCropConfig::parse_arg("300x200").unwrap();
        assert_eq!(cfg.target, SmartCropTarget::Pixels { width: 300, height: 200 });
        assert_eq!(cfg.mode, SmartCropMode::Attention);
        assert_eq!(cfg.fit, SmartCropFit::Crop);

        let cfg_cover =
            SmartCropConfig::parse_arg("200x200^,mode=wolf-jolion,window=21,k=0.4,bias=0.0")
                .unwrap();
        assert_eq!(cfg_cover.target, SmartCropTarget::Pixels { width: 200, height: 200 });
        assert_eq!(cfg_cover.mode, SmartCropMode::WolfJolion);
        assert_eq!(cfg_cover.fit, SmartCropFit::Cover);
        assert_eq!(cfg_cover.window_size, 21);
        assert!((cfg_cover.k - 0.4).abs() < 1e-6);
        assert!((cfg_cover.center_bias - 0.0).abs() < 1e-6);

        let cfg_aspect = SmartCropConfig::parse_arg("16:9,entropy").unwrap();
        assert_eq!(cfg_aspect.target, SmartCropTarget::Aspect { num: 16.0, den: 9.0 });
        assert_eq!(cfg_aspect.mode, SmartCropMode::Entropy);
    }

    #[test]
    fn smart_crop_attention_locates_off_center_subject() {
        // 120x60 flat gray canvas with a bright colorful textured square on the far right (x=90..115)
        let mut buf = RgbImage::from_pixel(120, 60, Rgb([128, 128, 128]));
        for y in 15..45 {
            for x in 90..115 {
                let c = if (x + y) % 2 == 0 { Rgb([255, 40, 20]) } else { Rgb([20, 220, 255]) };
                buf.put_pixel(x, y, c);
            }
        }

        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = SmartCropConfig::parse_arg("40x60,mode=attention").unwrap();
        smart_crop(&mut img, &cfg).unwrap();

        assert_eq!(img.pixels.dimensions(), (40, 60));
        // The cropped region should contain the colorful subject (high RGB variance, not uniform 128)
        let rgb = img.pixels.to_rgb8();
        let colorful_pixels =
            rgb.as_raw().chunks_exact(3).filter(|p| p[0].abs_diff(p[2]) > 100).count();
        assert!(
            colorful_pixels >= 400,
            "expected colorful subject inside crop, got {colorful_pixels}"
        );
    }

    #[test]
    fn smart_crop_wolf_jolion_locates_text_under_uneven_illumination() {
        // 160x80 document with left-to-right shadow gradient (240 -> 150) and dark text-like bars on the left (x=10..50)
        let mut buf = RgbImage::new(160, 80);
        for y in 0..80 {
            for x in 0..160 {
                let bg = (240.0 - (f64::from(x) / 160.0) * 90.0).round() as u8;
                buf.put_pixel(x, y, Rgb([bg, bg, bg]));
            }
        }
        // Draw dark "text lines" on the far left (x=12..48, y=20..60)
        for row in [24u32, 34, 44, 54] {
            for dy in 0..3 {
                for x in 12..48 {
                    if (x / 4) % 2 == 0 {
                        buf.put_pixel(x, row + dy, Rgb([25, 25, 25]));
                    }
                }
            }
        }

        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = SmartCropConfig::parse_arg("60x80,mode=wolf-jolion,window=15,k=0.5").unwrap();
        smart_crop(&mut img, &cfg).unwrap();

        assert_eq!(img.pixels.dimensions(), (60, 80));
        let dark_ink_pixels = img.pixels.to_luma8().as_raw().iter().filter(|&&v| v < 60).count();
        assert!(
            dark_ink_pixels >= 100,
            "expected Wolf-Jolion smart-crop to capture dark text block, got {dark_ink_pixels}"
        );
    }

    #[test]
    fn smart_crop_cover_resizes_to_exact_target() {
        let buf = RgbImage::from_pixel(120, 60, Rgb([200, 100, 50]));
        let mut img = test_image(DynamicImage::ImageRgb8(buf));
        let cfg = SmartCropConfig::parse_arg("50x50^,mode=edge").unwrap();
        smart_crop(&mut img, &cfg).unwrap();
        assert_eq!(img.pixels.dimensions(), (50, 50));
    }
}
