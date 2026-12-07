//! Server-side resource security limits (`-limit <type> <value>`).
//!
//! Protects server-side image processing pipelines against decompression bombs, oversized
//! dimensions, excessive memory allocation, runaway frame counts, and long execution times.

use std::time::{Duration, Instant};

use crate::{arg_parse_err::ArgParseErr, error::MagickError, image::Image, wm_err};

/// Configured security limits for a single execution plan.
///
/// All fields default to `None` (unlimited) so local CLI workflows remain unconstrained unless
/// explicitly configured via `-limit` or `WM_LIMIT_*` environment variables.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResourceLimits {
    /// Maximum memory allocation per decoded/allocated image buffer, in bytes.
    pub max_memory: Option<u64>,
    /// Maximum width of any image, in pixels.
    pub max_width: Option<u32>,
    /// Maximum height of any image, in pixels.
    pub max_height: Option<u32>,
    /// Maximum pixel area (`width * height`) of any single image.
    pub max_area: Option<u64>,
    /// Maximum input file or stdin byte size.
    pub max_file_size: Option<u64>,
    /// Maximum number of frames/pages decoded or held on the image stack.
    pub max_frames: Option<usize>,
    /// Maximum wall-clock execution duration.
    pub max_time: Option<Duration>,
    /// Maximum Rayon worker threads.
    pub max_threads: Option<usize>,
}

impl ResourceLimits {
    /// Loads optional baseline limits from `WM_LIMIT_*` environment variables (if set).
    /// Explicit CLI `-limit` flags override these values.
    pub fn from_env() -> Result<Self, MagickError> {
        let mut limits = Self::default();
        let vars = [
            ("WM_LIMIT_MEMORY", "memory"),
            ("WM_LIMIT_WIDTH", "width"),
            ("WM_LIMIT_HEIGHT", "height"),
            ("WM_LIMIT_AREA", "area"),
            ("WM_LIMIT_FILE_SIZE", "file-size"),
            ("WM_LIMIT_FRAMES", "frames"),
            ("WM_LIMIT_TIME", "time"),
            ("WM_LIMIT_THREADS", "thread"),
        ];
        for (env_name, limit_kind) in vars {
            if let Ok(val) = std::env::var(env_name)
                && !val.trim().is_empty()
            {
                limits.apply(limit_kind, &val).map_err(|e| {
                    wm_err!(
                        "invalid environment variable {env_name}=`{val}`: {}",
                        e.message.unwrap_or_default()
                    )
                })?;
            }
        }
        Ok(limits)
    }

    /// Applies a single `-limit <kind> <value>` setting.
    pub fn apply(&mut self, kind: &str, value: &str) -> Result<(), ArgParseErr> {
        let key = kind.trim().to_ascii_lowercase();
        let val = value.trim();
        if val.is_empty() {
            return Err(ArgParseErr::with_msg(format!("limit `{kind}` requires a value")));
        }

        let is_unlimited =
            val.eq_ignore_ascii_case("unlimited") || val.eq_ignore_ascii_case("none");

        match key.as_str() {
            "memory" | "map" | "max-alloc" => {
                self.max_memory = if is_unlimited { None } else { Some(parse_byte_size(val)?) };
            }
            "width" => {
                self.max_width =
                    if is_unlimited { None } else { Some(parse_u32_count(val, "width")?) };
            }
            "height" => {
                self.max_height =
                    if is_unlimited { None } else { Some(parse_u32_count(val, "height")?) };
            }
            "area" | "pixels" => {
                self.max_area = if is_unlimited { None } else { Some(parse_pixel_area(val)?) };
            }
            "file-size" | "filesize" | "file" | "input-bytes" => {
                self.max_file_size = if is_unlimited { None } else { Some(parse_byte_size(val)?) };
            }
            "frames" | "pages" | "list-length" => {
                self.max_frames =
                    if is_unlimited { None } else { Some(parse_usize_positive(val, "frames")?) };
            }
            "time" | "timeout" => {
                self.max_time = if is_unlimited { None } else { Some(parse_duration(val)?) };
            }
            "thread" | "threads" => {
                self.max_threads =
                    if is_unlimited { None } else { Some(parse_usize_positive(val, "thread")?) };
            }
            _ => {
                return Err(ArgParseErr::with_msg(format!(
                    "unsupported limit type `{kind}` (expected: memory, width, height, area, file-size, frames, time, thread)"
                )));
            }
        }
        Ok(())
    }

    /// Converts dimension and memory caps into an `image::Limits` configuration for decoders.
    pub fn to_image_limits(&self) -> image::Limits {
        let mut limits = image::Limits::no_limits();
        limits.max_image_width = self.max_width;
        limits.max_image_height = self.max_height;
        limits.max_alloc = self.max_memory;
        limits
    }

    /// Validates an input file/stream size against `max_file_size`.
    pub fn check_file_size(&self, bytes: u64) -> Result<(), MagickError> {
        if let Some(max) = self.max_file_size
            && bytes > max
        {
            return Err(wm_err!(
                "resource limit exceeded: input size {bytes} bytes exceeds file-size limit of {max} bytes"
            ));
        }
        Ok(())
    }

    /// Validates image dimensions `(width, height)` and estimated buffer footprint against
    /// `max_width`, `max_height`, `max_area`, and `max_memory`.
    pub fn check_dimensions(
        &self,
        width: u32,
        height: u32,
        bytes_per_pixel: u64,
    ) -> Result<(), MagickError> {
        if let Some(mw) = self.max_width
            && width > mw
        {
            return Err(wm_err!(
                "resource limit exceeded: image width {width} exceeds width limit of {mw}"
            ));
        }
        if let Some(mh) = self.max_height
            && height > mh
        {
            return Err(wm_err!(
                "resource limit exceeded: image height {height} exceeds height limit of {mh}"
            ));
        }
        let area = u64::from(width).saturating_mul(u64::from(height));
        if let Some(ma) = self.max_area
            && area > ma
        {
            return Err(wm_err!(
                "resource limit exceeded: image area {area} pixels ({width}x{height}) exceeds area limit of {ma} pixels"
            ));
        }
        if let Some(mm) = self.max_memory {
            let est_bytes = area.saturating_mul(bytes_per_pixel.max(1));
            if est_bytes > mm {
                return Err(wm_err!(
                    "resource limit exceeded: estimated buffer size {est_bytes} bytes ({width}x{height}) exceeds memory limit of {mm} bytes"
                ));
            }
        }
        Ok(())
    }

    /// Validates frame/page/stack length against `max_frames`.
    pub fn check_frame_count(&self, count: usize) -> Result<(), MagickError> {
        if let Some(max) = self.max_frames
            && count > max
        {
            return Err(wm_err!(
                "resource limit exceeded: {count} frame(s) exceeds frames limit of {max}"
            ));
        }
        Ok(())
    }

    /// Validates elapsed wall-clock time against `max_time`.
    pub fn check_deadline(&self, start: Instant) -> Result<(), MagickError> {
        if let Some(limit) = self.max_time {
            let elapsed = start.elapsed();
            if elapsed > limit {
                return Err(wm_err!(
                    "resource limit exceeded: execution time {:.3}s exceeded time limit of {:.3}s",
                    elapsed.as_secs_f64(),
                    limit.as_secs_f64()
                ));
            }
        }
        Ok(())
    }

    /// Checks total image count and per-image dimensions/memory across active stack and sub-stacks.
    pub fn check_stacks(
        &self,
        sequence: &[Image],
        stack_frames: &[Vec<Image>],
    ) -> Result<(), MagickError> {
        let total_images = sequence.len() + stack_frames.iter().map(Vec::len).sum::<usize>();
        self.check_frame_count(total_images)?;

        let mut total_bytes = 0u64;
        for img in sequence.iter().chain(stack_frames.iter().flat_map(|s| s.iter())) {
            let bpp = u64::from(img.pixels.color().bytes_per_pixel());
            self.check_dimensions(img.pixels.width(), img.pixels.height(), bpp)?;
            total_bytes = total_bytes.saturating_add(
                u64::from(img.pixels.width())
                    .saturating_mul(u64::from(img.pixels.height()))
                    .saturating_mul(bpp),
            );
        }
        if let Some(mm) = self.max_memory
            && total_bytes > mm
        {
            return Err(wm_err!(
                "resource limit exceeded: combined stack memory {total_bytes} bytes exceeds memory limit of {mm} bytes"
            ));
        }
        Ok(())
    }
}

fn split_number_and_suffix(s: &str) -> (&str, &str) {
    let idx = s.bytes().position(|b| !(b.is_ascii_digit() || b == b'.')).unwrap_or(s.len());
    (&s[..idx], s[idx..].trim())
}

fn parse_byte_size(s: &str) -> Result<u64, ArgParseErr> {
    let (num_str, suffix) = split_number_and_suffix(s.trim());
    let num: f64 =
        num_str.parse().map_err(|_| ArgParseErr::with_msg(format!("invalid byte size `{s}`")))?;
    if !num.is_finite() || num < 0.0 {
        return Err(ArgParseErr::with_msg("byte size must be non-negative"));
    }
    let mult: f64 = match suffix.to_ascii_lowercase().as_str() {
        "" | "b" => 1.0,
        "k" | "kb" => 1_000.0,
        "ki" | "kib" => 1024.0,
        "m" | "mb" => 1_000_000.0,
        "mi" | "mib" => 1024.0 * 1024.0,
        "g" | "gb" => 1_000_000_000.0,
        "gi" | "gib" => 1024.0 * 1024.0 * 1024.0,
        "t" | "tb" => 1_000_000_000_000.0,
        "ti" | "tib" => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        other => {
            return Err(ArgParseErr::with_msg(format!(
                "unrecognized byte size suffix `{other}` (expected B, KB, KiB, MB, MiB, GB, GiB)"
            )));
        }
    };
    let total = (num * mult).round();
    if !total.is_finite() || total > u64::MAX as f64 {
        return Err(ArgParseErr::with_msg("byte size overflows u64"));
    }
    Ok(total as u64)
}

fn parse_pixel_area(s: &str) -> Result<u64, ArgParseErr> {
    let (num_str, suffix) = split_number_and_suffix(s.trim());
    let num: f64 =
        num_str.parse().map_err(|_| ArgParseErr::with_msg(format!("invalid pixel area `{s}`")))?;
    if !num.is_finite() || num <= 0.0 {
        return Err(ArgParseErr::with_msg("pixel area must be positive"));
    }
    let mult: f64 = match suffix.to_ascii_lowercase().as_str() {
        "" | "p" | "px" => 1.0,
        "k" | "kp" | "kb" => 1_000.0,
        "ki" | "kib" => 1024.0,
        "m" | "mp" | "mb" => 1_000_000.0,
        "mi" | "mib" => 1024.0 * 1024.0,
        "g" | "gp" | "gb" => 1_000_000_000.0,
        "gi" | "gib" => 1024.0 * 1024.0 * 1024.0,
        other => {
            return Err(ArgParseErr::with_msg(format!(
                "unrecognized area suffix `{other}` (expected KP, MP, GP, K, M, G)"
            )));
        }
    };
    let total = (num * mult).round();
    if !total.is_finite() || total > u64::MAX as f64 {
        return Err(ArgParseErr::with_msg("pixel area overflows u64"));
    }
    Ok(total as u64)
}

fn parse_u32_count(s: &str, label: &str) -> Result<u32, ArgParseErr> {
    let (num_str, suffix) = split_number_and_suffix(s.trim());
    let num: f64 = num_str
        .parse()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid {label} limit `{s}`")))?;
    if !num.is_finite() || num < 1.0 {
        return Err(ArgParseErr::with_msg(format!("{label} limit must be >= 1")));
    }
    let mult: f64 = match suffix.to_ascii_lowercase().as_str() {
        "" | "px" => 1.0,
        "k" | "kp" => 1_000.0,
        "ki" => 1024.0,
        "m" | "mp" => 1_000_000.0,
        other => {
            return Err(ArgParseErr::with_msg(format!(
                "unrecognized suffix `{other}` for {label}"
            )));
        }
    };
    let total = (num * mult).round();
    if total > f64::from(u32::MAX) {
        return Err(ArgParseErr::with_msg(format!("{label} limit overflows u32")));
    }
    Ok(total as u32)
}

fn parse_usize_positive(s: &str, label: &str) -> Result<usize, ArgParseErr> {
    let v: usize = s
        .trim()
        .parse()
        .map_err(|_| ArgParseErr::with_msg(format!("invalid {label} limit `{s}`")))?;
    if v == 0 {
        return Err(ArgParseErr::with_msg(format!("{label} limit must be >= 1")));
    }
    Ok(v)
}

fn parse_duration(s: &str) -> Result<Duration, ArgParseErr> {
    let (num_str, suffix) = split_number_and_suffix(s.trim());
    let num: f64 =
        num_str.parse().map_err(|_| ArgParseErr::with_msg(format!("invalid time limit `{s}`")))?;
    if !num.is_finite() || num <= 0.0 {
        return Err(ArgParseErr::with_msg("time limit must be positive"));
    }
    let secs = match suffix.to_ascii_lowercase().as_str() {
        "" | "s" | "sec" | "secs" => num,
        "ms" => num / 1000.0,
        "m" | "min" | "mins" => num * 60.0,
        "h" | "hr" | "hrs" => num * 3600.0,
        other => {
            return Err(ArgParseErr::with_msg(format!(
                "unrecognized time suffix `{other}` (expected ms, s, m, or h)"
            )));
        }
    };
    Ok(Duration::from_secs_f64(secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_limit_types_and_units() {
        let mut lim = ResourceLimits::default();
        lim.apply("memory", "256MiB").unwrap();
        lim.apply("width", "4096").unwrap();
        lim.apply("height", "4K").unwrap();
        lim.apply("area", "16MP").unwrap();
        lim.apply("file-size", "10MB").unwrap();
        lim.apply("frames", "50").unwrap();
        lim.apply("time", "500ms").unwrap();
        lim.apply("thread", "2").unwrap();

        assert_eq!(lim.max_memory, Some(256 * 1024 * 1024));
        assert_eq!(lim.max_width, Some(4096));
        assert_eq!(lim.max_height, Some(4000));
        assert_eq!(lim.max_area, Some(16_000_000));
        assert_eq!(lim.max_file_size, Some(10_000_000));
        assert_eq!(lim.max_frames, Some(50));
        assert_eq!(lim.max_time, Some(Duration::from_millis(500)));
        assert_eq!(lim.max_threads, Some(2));

        // Unlimited clears a limit.
        lim.apply("width", "unlimited").unwrap();
        assert_eq!(lim.max_width, None);
    }

    #[test]
    fn enforces_dimensions_area_memory_and_file_size() {
        let mut lim = ResourceLimits::default();
        lim.apply("width", "100").unwrap();
        lim.apply("area", "5000").unwrap();
        lim.apply("memory", "10KiB").unwrap();
        lim.apply("file-size", "1KiB").unwrap();

        assert!(lim.check_dimensions(50, 50, 4).is_ok()); // 2500 px, 10000 B <= 10240 B
        assert!(lim.check_dimensions(101, 10, 4).is_err()); // width > 100
        assert!(lim.check_dimensions(80, 80, 1).is_err()); // area 6400 > 5000
        assert!(lim.check_dimensions(60, 60, 4).is_err()); // 14400 B > 10240 B
        assert!(lim.check_file_size(2048).is_err());
    }
}
