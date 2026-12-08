use crate::{
    arg_parse_err::ArgParseErr,
    error::MagickError,
    image::Image,
    operations::pixel_format::{
        extract_rgb_f32, oklab_to_srgb_arr, srgb_to_oklab_f32, write_rgb_f32,
    },
    wm_err,
};
use bm3d_core::{Bm3dConfig as CoreConfig, RingRemovalMode, bm3d_ring_artifact_removal};
use image::GenericImageView;
use ndarray::Array2;
use oklab::Oklab;

#[derive(Debug, Clone, PartialEq)]
pub struct Bm3dConfig {
    pub sigma_l: f32,
    pub sigma_a: f32,
    pub sigma_b: f32,
    pub patch_size: usize,
    pub step_size: usize,
    pub search_window: usize,
    pub max_matches: usize,
    pub anscombe: bool,
}

impl Default for Bm3dConfig {
    fn default() -> Self {
        Self {
            sigma_l: 0.015,
            sigma_a: 0.15,
            sigma_b: 0.15,
            patch_size: 8,
            step_size: 3,
            search_window: 48,
            max_matches: 32,
            anscombe: false,
        }
    }
}

impl Bm3dConfig {
    /// Format: "sigma_l,sigma_a,sigma_b,patch_size,step_size,search_window,max_matches[,anscombe]"
    /// Example: "0.05,0.15,0.15,8,3,24,16,true" or "default"
    pub fn parse_arg(s: &str) -> Result<Self, ArgParseErr> {
        let s = s.trim();
        if s.eq_ignore_ascii_case("default") {
            return Ok(Self::default());
        }

        let parts: Vec<&str> = s.split(',').collect();
        // Allow either 7 or 8 arguments (making anscombe optional for backward compatibility)
        if parts.len() != 7 && parts.len() != 8 {
            return Err(ArgParseErr::with_msg(
                "bm3d requires 'default' or 7-8 comma-separated values: \
                 sigma_l,sigma_a,sigma_b,patch_size,step_size,search_window,max_matches[,anscombe]",
            ));
        }

        let anscombe = if parts.len() == 8 {
            match parts[7].trim().to_lowercase().as_str() {
                "true" | "1" | "y" | "yes" => true,
                "false" | "0" | "n" | "no" => false,
                _ => {
                    return Err(ArgParseErr::with_msg(
                        "invalid anscombe flag: expected true/false, 1/0, or yes/no",
                    ));
                }
            }
        } else {
            false
        };

        Ok(Self {
            sigma_l: parts[0]
                .trim()
                .parse()
                .map_err(|_| ArgParseErr::with_msg("invalid sigma_l"))?,
            sigma_a: parts[1]
                .trim()
                .parse()
                .map_err(|_| ArgParseErr::with_msg("invalid sigma_a"))?,
            sigma_b: parts[2]
                .trim()
                .parse()
                .map_err(|_| ArgParseErr::with_msg("invalid sigma_b"))?,
            patch_size: parts[3]
                .trim()
                .parse()
                .map_err(|_| ArgParseErr::with_msg("invalid patch_size"))?,
            step_size: parts[4]
                .trim()
                .parse()
                .map_err(|_| ArgParseErr::with_msg("invalid step_size"))?,
            search_window: parts[5]
                .trim()
                .parse()
                .map_err(|_| ArgParseErr::with_msg("invalid search_window"))?,
            max_matches: parts[6]
                .trim()
                .parse()
                .map_err(|_| ArgParseErr::with_msg("invalid max_matches"))?,
            anscombe,
        })
    }
}

fn run_bm3d_channel(
    channel: &Array2<f32>,
    sigma: f32,
    config: &Bm3dConfig,
    apply_anscombe: bool,
) -> Result<Array2<f32>, MagickError> {
    let core_config = CoreConfig {
        sigma_random: sigma,
        patch_size: config.patch_size,
        step_size: config.step_size,
        search_window: config.search_window,
        max_matches: config.max_matches,
        anscombe: apply_anscombe,
        ..Default::default()
    };

    bm3d_ring_artifact_removal(channel.view(), RingRemovalMode::Generic, &core_config)
        .map_err(|e| wm_err!("BM3D error: {}", e))
}

pub fn bm3d(image: &mut Image, config: &Bm3dConfig) -> Result<(), MagickError> {
    let (width, height) = image.pixels.dimensions();
    let w_usize = width as usize;
    let h_usize = height as usize;
    if w_usize == 0 || h_usize == 0 {
        return Ok(());
    }

    let rgb_pixels = extract_rgb_f32(&image.pixels);

    // Check if the image is grayscale or color
    if !image.pixels.color().has_color() {
        // --- GRAYSCALE PATH (1 Channel, preserves 8/16-bit and alpha) ---
        let mut luma_arr = Array2::<f32>::zeros((h_usize, w_usize));
        for y in 0..h_usize {
            for x in 0..w_usize {
                luma_arr[[y, x]] = rgb_pixels[y * w_usize + x][0];
            }
        }

        // Grayscale is safe for Anscombe
        let denoised_luma = run_bm3d_channel(&luma_arr, config.sigma_l, config, config.anscombe)?;

        let out_rgb: Vec<[f32; 3]> = (0..h_usize * w_usize)
            .map(|i| {
                let y = i / w_usize;
                let x = i % w_usize;
                let v = denoised_luma[[y, x]].clamp(0.0, 1.0);
                [v, v, v]
            })
            .collect();
        write_rgb_f32(image, &out_rgb);
    } else {
        // --- COLOR PATH (Oklab 3-Channel, preserves 8/16/32F bit depth and alpha) ---
        let mut l_arr = Array2::<f32>::zeros((h_usize, w_usize));
        let mut a_arr = Array2::<f32>::zeros((h_usize, w_usize));
        let mut b_arr = Array2::<f32>::zeros((h_usize, w_usize));

        for y in 0..h_usize {
            for x in 0..w_usize {
                let oklab = srgb_to_oklab_f32(rgb_pixels[y * w_usize + x]);
                l_arr[[y, x]] = oklab.l;
                a_arr[[y, x]] = oklab.a;
                b_arr[[y, x]] = oklab.b;
            }
        }

        // Anscombe only for the Lightness channel.
        let denoise_l = run_bm3d_channel(&l_arr, config.sigma_l, config, config.anscombe)?;
        let denoise_a = run_bm3d_channel(&a_arr, config.sigma_a, config, false)?;
        let denoise_b = run_bm3d_channel(&b_arr, config.sigma_b, config, false)?;

        let out_rgb: Vec<[f32; 3]> = (0..h_usize * w_usize)
            .map(|i| {
                let y = i / w_usize;
                let x = i % w_usize;
                oklab_to_srgb_arr(Oklab {
                    l: denoise_l[[y, x]],
                    a: denoise_a[[y, x]],
                    b: denoise_b[[y, x]],
                })
            })
            .collect();
        write_rgb_f32(image, &out_rgb);
    }

    Ok(())
}
