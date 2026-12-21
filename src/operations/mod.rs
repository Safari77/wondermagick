mod auto_orient;
mod blur;
mod combine;
mod crop;
mod flip;
pub(crate) mod pixel_format;
pub use flip::Axis;
mod grayscale;
mod identify;
mod monochrome;
pub use monochrome::MonochromeConfig;
mod morphology;
mod sauvola;
pub use morphology::MorphologyConfig;
pub use sauvola::SauvolaConfig;
mod wolf_jolion;
pub use wolf_jolion::WolfJolionConfig;
mod phansalkar;
pub use phansalkar::PhansalkarConfig;
mod connected_components;
pub use connected_components::ConnectedComponentsConfig;
mod negate;
mod prune;
pub use prune::PruneConfig;
mod despeckle;
mod dcci;
pub use dcci::DcciConfig;
mod resize;
#[cfg(feature = "svg")]
pub(crate) use resize::compute_dimensions_for_size;
mod skeleton;
mod unsharpen;
pub use despeckle::DespeckleConfig;
pub use unsharpen::{HighPassConfig, SmartSharpenConfig};
mod normalize_background;
pub use normalize_background::NormalizeBackgroundConfig;
mod bm3d;
pub use bm3d::Bm3dConfig;
mod bm3d_deb;
pub use bm3d_deb::Bm3dDebConfig;
mod contrast;
mod quantize;
pub use quantize::QuantizeConfig;
mod text;
pub use text::TextConfig;
mod countcolors;
mod fx;
pub use fx::FxConfig;
pub mod canvas;
pub use canvas::{CanvasConfig, canvas};
mod tonemap;
pub use tonemap::TonemapConfig;
mod tone;
pub use tone::{
    BrightnessContrastConfig, ClaheConfig, GammaConfig, LevelConfig, ModulateConfig,
    SigmoidalContrastConfig,
};
mod profile;
pub use profile::{ProfileConfig, ProfileIntent, StripProfileConfig};
mod rotate;
pub use rotate::{DeskewConfig, RotateConfig};
mod composite;
pub use composite::{ComposeMethod, CompositeConfig, DissolveConfig, WatermarkConfig};
mod frame;
pub use frame::{BorderConfig, ExtentConfig, ShaveConfig, SpliceConfig, TrimConfig};
mod alpha;
pub use alpha::{AlphaConfig, AlphaMethod, OpaqueConfig, TransparentConfig};
mod animation;
pub use animation::{LayersMethod, parse_delay_ms, parse_loop_count};
mod stitch;
pub use stitch::{AppendConfig, AppendDirection, MontageConfig};
mod stack;
pub use stack::StackOperation;
mod smart_crop;
pub use smart_crop::SmartCropConfig;
mod mask;
pub use mask::{MaskShapeConfig, RoundCornersConfig};
mod lut;
pub use lut::LutConfig;
mod perspective;
pub use perspective::PerspectiveConfig;
mod dewarp;
pub use dewarp::DewarpConfig;
mod develop;
pub use develop::{
    ClarityConfig, ColorGradeConfig, CurvesConfig, DehazeConfig, TextureConfig, ToneConfig,
    VibranceConfig, WhiteBalanceConfig,
};
mod hsl;
pub use hsl::{BwMixConfig, HslConfig};
mod lens;
pub use lens::{LensDistortConfig, VignetteConfig};
mod film;
pub use film::{GrainConfig, HalationConfig, OrtonConfig};
mod photo_stack;
pub use photo_stack::{ExposureFuseConfig, FocusStackConfig, MedianStackConfig};

use crate::{
    arg_parsers::{
        BlurGeometry, CropGeometry, Filter, GrayscaleMethod, IdentifyFormat, LoadCropGeometry,
        ResizeGeometry, UnsharpenGeometry,
    },
    error::MagickError,
    image::Image,
    plan,
};

#[derive(Debug, Clone, PartialEq)]
pub enum Operation {
    Resize(ResizeGeometry, Option<Filter>),
    Thumbnail(ResizeGeometry, Option<Filter>),
    Scale(ResizeGeometry),
    Sample(ResizeGeometry),
    Dcci(DcciConfig),
    CropOnLoad(LoadCropGeometry),
    Crop(CropGeometry),
    Despeckle(DespeckleConfig),
    Identify(Option<IdentifyFormat>),
    Negate,
    NormalizeBackground(NormalizeBackgroundConfig),
    AutoOrient,
    Blur(BlurGeometry),
    GaussianBlur(BlurGeometry),
    Grayscale(GrayscaleMethod),
    Flip(Axis),
    Monochrome(MonochromeConfig),
    Unsharpen(UnsharpenGeometry),
    Sauvola(SauvolaConfig),
    WolfJolion(WolfJolionConfig),
    Phansalkar(PhansalkarConfig),
    ConnectedComponents(ConnectedComponentsConfig),
    Morphology(MorphologyConfig),
    Skeleton,
    Prune(PruneConfig),
    Bm3d(Bm3dConfig),
    Bm3dDeb(Bm3dDebConfig),
    Otsu,
    Kapur,
    EqualizeHistogram,
    Quantize(QuantizeConfig),
    Text(TextConfig),
    CountColors,
    Fx(FxConfig),
    Canvas(CanvasConfig),
    SetCicp(crate::cicp::CicpOverride),
    ClearCicp,
    Tonemap(TonemapConfig),
    BrightnessContrast(BrightnessContrastConfig),
    Gamma(GammaConfig),
    Level(LevelConfig),
    AutoLevel,
    AutoGamma,
    SigmoidalContrast(SigmoidalContrastConfig),
    Modulate(ModulateConfig),
    Clahe(ClaheConfig),
    Profile(ProfileConfig),
    StripProfile(StripProfileConfig),
    Rotate(RotateConfig),
    Transpose,
    Transverse,
    Deskew(DeskewConfig),
    Extent(ExtentConfig),
    Border(BorderConfig),
    Shave(ShaveConfig),
    Splice(SpliceConfig),
    Trim(TrimConfig),
    Alpha(AlphaConfig),
    Transparent(TransparentConfig),
    Opaque(OpaqueConfig),
    SetDelay(u32),
    SmartCrop(SmartCropConfig),
    RoundCorners(RoundCornersConfig),
    MaskShape(MaskShapeConfig),
    Lut(LutConfig),
    Perspective(PerspectiveConfig),
    Dewarp(DewarpConfig),
    Tone(ToneConfig),
    Vibrance(VibranceConfig),
    Clarity(ClarityConfig),
    Texture(TextureConfig),
    Dehaze(DehazeConfig),
    WhiteBalance(WhiteBalanceConfig),
    ColorGrade(ColorGradeConfig),
    Curves(CurvesConfig),
    Hsl(HslConfig),
    BwMix(BwMixConfig),
    SmartSharpen(SmartSharpenConfig),
    HighPass(HighPassConfig),
    LensDistort(LensDistortConfig),
    Vignette(VignetteConfig),
    Grain(GrainConfig),
    Halation(HalationConfig),
    Orton(OrtonConfig),
}

impl Operation {
    pub fn execute(&self, image: &mut Image) -> Result<(), MagickError> {
        match self {
            Operation::Resize(geom, filter) => resize::resize(image, geom, *filter),
            Operation::Thumbnail(geom, filter) => resize::thumbnail(image, geom, *filter),
            Operation::Scale(geom) => resize::scale(image, geom),
            Operation::Sample(geom) => resize::sample(image, geom),
            Operation::Dcci(config) => dcci::dcci(image, config),
            Operation::CropOnLoad(geom) => crop::crop_on_load(image, geom),
            Operation::Crop(geom) => crop::crop(image, geom),
            Operation::Despeckle(config) => despeckle::despeckle(image, config),
            Operation::Identify(format) => identify::identify(image, format.clone()),
            Operation::Negate => negate::negate(image),
            Operation::NormalizeBackground(config) => {
                normalize_background::normalize_background(image, config)
            }
            Operation::AutoOrient => auto_orient::auto_orient(image),
            Operation::Blur(geom) => blur::blur(image, geom),
            Operation::GaussianBlur(geom) => blur::gaussian_blur(image, geom),
            Operation::Grayscale(method) => grayscale::grayscale(image, method),
            Operation::Flip(axis) => flip::flip(image, axis),
            Operation::Monochrome(config) => monochrome::monochrome(image, config),
            Operation::Unsharpen(geom) => unsharpen::unsharpen(image, geom),
            Operation::Sauvola(config) => sauvola::sauvola(image, config),
            Operation::WolfJolion(config) => wolf_jolion::wolf_jolion(image, config),
            Operation::Phansalkar(config) => phansalkar::phansalkar(image, config),
            Operation::ConnectedComponents(config) => {
                connected_components::connected_components(image, config)
            }
            Operation::Morphology(config) => morphology::morphology(image, config),
            Operation::Skeleton => skeleton::skeleton(image),
            Operation::Prune(config) => prune::prune(image, config),
            Operation::Bm3d(config) => bm3d::bm3d(image, config),
            Operation::Bm3dDeb(config) => bm3d_deb::bm3d_deb(image, config),
            Operation::Otsu => contrast::otsu(image),
            Operation::Kapur => contrast::kapur(image),
            Operation::EqualizeHistogram => contrast::equalize_histogram(image),
            Operation::Quantize(config) => quantize::quantize(image, config),
            Operation::CountColors => countcolors::countcolors(image),
            Operation::Text(config) => text::render_text(image, config),
            Operation::Fx(config) => fx::fx(image, config),
            Operation::Canvas(config) => crate::operations::canvas(image, config),
            Operation::SetCicp(ov) => {
                image.cicp = ov.apply_to_image(image.cicp);
                Ok(())
            }
            Operation::ClearCicp => {
                image.cicp = None;
                Ok(())
            }
            Operation::Tonemap(config) => tonemap::tonemap(image, config),
            Operation::BrightnessContrast(config) => tone::brightness_contrast(image, config),
            Operation::Gamma(config) => tone::gamma(image, config),
            Operation::Level(config) => tone::level(image, config),
            Operation::AutoLevel => tone::auto_level(image),
            Operation::AutoGamma => tone::auto_gamma(image),
            Operation::SigmoidalContrast(config) => tone::sigmoidal_contrast(image, config),
            Operation::Modulate(config) => tone::modulate(image, config),
            Operation::Clahe(config) => tone::clahe(image, config),
            Operation::Profile(config) => profile::apply_profile(image, config),
            Operation::StripProfile(config) => profile::strip_profile(image, config),
            Operation::Rotate(config) => rotate::rotate(image, config),
            Operation::Transpose => rotate::transpose(image),
            Operation::Transverse => rotate::transverse(image),
            Operation::Deskew(config) => rotate::deskew(image, config),
            Operation::Extent(config) => frame::extent(image, config),
            Operation::Border(config) => frame::border(image, config),
            Operation::Shave(config) => frame::shave(image, config),
            Operation::Splice(config) => frame::splice(image, config),
            Operation::Trim(config) => frame::trim(image, config),
            Operation::Alpha(config) => alpha::alpha(image, config),
            Operation::Transparent(config) => alpha::transparent(image, config),
            Operation::Opaque(config) => alpha::opaque(image, config),
            Operation::SetDelay(ms) => {
                image.animation.delay_ms = *ms;
                Ok(())
            }
            Operation::SmartCrop(config) => smart_crop::smart_crop(image, config),
            Operation::RoundCorners(config) => mask::round_corners(image, config),
            Operation::MaskShape(config) => mask::mask_shape(image, config),
            Operation::Lut(config) => lut::apply_lut(image, config),
            Operation::Perspective(config) => perspective::perspective(image, config),
            Operation::Dewarp(config) => dewarp::dewarp(image, config),
            Operation::Tone(config) => develop::apply_tone(image, config),
            Operation::Vibrance(config) => develop::apply_vibrance(image, config),
            Operation::Clarity(config) => develop::apply_clarity(image, config),
            Operation::Texture(config) => develop::apply_texture(image, config),
            Operation::Dehaze(config) => develop::apply_dehaze(image, config),
            Operation::WhiteBalance(config) => develop::apply_white_balance(image, config),
            Operation::ColorGrade(config) => develop::apply_color_grade(image, config),
            Operation::Curves(config) => develop::apply_curves(image, config),
            Operation::Hsl(config) => hsl::apply_hsl(image, config),
            Operation::BwMix(config) => hsl::apply_bw_mix(image, config),
            Operation::SmartSharpen(config) => unsharpen::smart_sharpen(image, config),
            Operation::HighPass(config) => unsharpen::high_pass(image, config),
            Operation::LensDistort(config) => lens::lens_distort(image, config),
            Operation::Vignette(config) => lens::vignette(image, config),
            Operation::Grain(config) => film::apply_grain(image, config),
            Operation::Halation(config) => film::apply_halation(image, config),
            Operation::Orton(config) => film::apply_orton(image, config),
        }
    }

    /// Modifiers are flags such as -quality that affect operations.
    /// For global operations we need to alter them after the operation's creation,
    /// to apply up-to-date modifiers.
    pub fn apply_modifiers(&mut self, mods: &plan::Modifiers) {
        use Operation::*;
        match self {
            Resize(resize_geometry, _) => *self = Resize(*resize_geometry, mods.filter),
            Thumbnail(resize_geometry, _) => *self = Thumbnail(*resize_geometry, mods.filter),
            Scale(_) => (),
            Sample(_) => (),
            Dcci(_) => (),
            CropOnLoad(_) => (),
            Crop(_) => (),
            Despeckle(_) => (),
            Identify(_) => *self = Identify(mods.identify_format.clone()),
            Negate => (),
            NormalizeBackground(_) => (),
            AutoOrient => (),
            Blur(_) => (),
            GaussianBlur(_) => (),
            Grayscale(_) => (),
            Flip(_) => (),
            Monochrome(_) => (),
            Unsharpen(_) => (),
            Sauvola(_) => (),
            WolfJolion(_) => (),
            Phansalkar(_) => (),
            ConnectedComponents(_) => (),
            Morphology(_) => (),
            Skeleton => (),
            Prune(_) => (),
            Bm3d(_) => (),
            Bm3dDeb(_) => (),
            Otsu => (),
            Kapur => (),
            EqualizeHistogram => (),
            Quantize(_) => (),
            Text(_) => (),
            CountColors => (),
            Fx(_) => (),
            Canvas(_) => (),
            SetCicp(_) | ClearCicp => (),
            Tonemap(_) => (),
            BrightnessContrast(_) => (),
            Gamma(_) => (),
            Level(_) => (),
            AutoLevel => (),
            AutoGamma => (),
            SigmoidalContrast(_) => (),
            Modulate(_) => (),
            Clahe(_) => (),
            Profile(cfg) => {
                cfg.intent = mods.intent;
            }
            StripProfile(_) => (),
            Rotate(cfg) => {
                cfg.background = mods.background.unwrap_or_default();
            }
            Transpose => (),
            Transverse => (),
            Deskew(cfg) => {
                cfg.background = mods.background;
            }
            Extent(cfg) => {
                cfg.gravity = mods.gravity;
                cfg.background = mods.background.unwrap_or_default();
            }
            Border(cfg) => {
                cfg.color = mods.border_color_or_default();
            }
            Shave(_) => (),
            Splice(cfg) => {
                cfg.gravity = mods.gravity;
                cfg.background = mods.background.unwrap_or_default();
            }
            Trim(cfg) => {
                cfg.fuzz = mods.fuzz;
            }
            Alpha(cfg) => {
                cfg.background = mods.background.unwrap_or_default();
            }
            Transparent(cfg) => {
                cfg.fuzz = mods.fuzz;
            }
            Opaque(cfg) => {
                cfg.fill = mods.fill_color_or_default();
                cfg.fuzz = mods.fuzz;
            }
            SetDelay(_) => (),
            SmartCrop(cfg) => {
                cfg.filter = mods.filter;
            }
            RoundCorners(_) => (),
            MaskShape(_) => (),
            Lut(_) => (),
            Perspective(cfg) => {
                cfg.background = mods.background.unwrap_or(crate::arg_parsers::Color::WHITE);
            }
            Dewarp(cfg) => {
                cfg.background = mods.background.unwrap_or(crate::arg_parsers::Color::WHITE);
            }
            LensDistort(cfg) => {
                cfg.background = mods.background.unwrap_or(crate::arg_parsers::Color::BLACK);
            }
            Tone(_) | Vibrance(_) | Clarity(_) | Texture(_) | Dehaze(_) | WhiteBalance(_)
            | ColorGrade(_) | Curves(_) | Hsl(_) | BwMix(_) | SmartSharpen(_) | HighPass(_)
            | Vignette(_) | Grain(_) | Halation(_) | Orton(_) => (),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum RewriteOperation {
    Combine {
        color: image::ColorType,
        /// Rewrite the color model to true color (`sRGB`) when the channel count is exceeded?
        fallback_for_channel_count: bool,
    },
    Composite(CompositeConfig),
    Flatten {
        background: crate::arg_parsers::Color,
        method: ComposeMethod,
    },
    Watermark(WatermarkConfig),
    Coalesce,
    Deconstruct,
    Layers {
        method: LayersMethod,
        background: crate::arg_parsers::Color,
        compose: ComposeMethod,
    },
    Append(AppendConfig),
    Montage(MontageConfig),
    TileCrop(CropGeometry),
    ExposureFuse(ExposureFuseConfig),
    MedianStack(MedianStackConfig),
    FocusStack(FocusStackConfig),
}

impl RewriteOperation {
    pub(crate) fn execute(&self, sequence: &mut Vec<Image>) -> Result<(), MagickError> {
        match self {
            &RewriteOperation::Combine { color, fallback_for_channel_count } => {
                let image =
                    combine::combine(sequence.split_off(0), color, fallback_for_channel_count)?;
                sequence.push(image);
                Ok(())
            }
            RewriteOperation::Composite(config) => composite::composite(sequence, config),
            &RewriteOperation::Flatten { background, method } => {
                composite::flatten(sequence, background, method)
            }
            RewriteOperation::Watermark(config) => composite::watermark(sequence, config),
            RewriteOperation::Coalesce => animation::coalesce(sequence),
            RewriteOperation::Deconstruct => animation::deconstruct(sequence),
            &RewriteOperation::Layers { method, background, compose } => {
                animation::layers(sequence, method, background, compose)
            }
            RewriteOperation::Append(config) => stitch::append(sequence, config),
            RewriteOperation::Montage(config) => stitch::montage(sequence, config),
            RewriteOperation::TileCrop(geom) => stitch::tile_crop(sequence, geom),
            RewriteOperation::ExposureFuse(config) => photo_stack::exposure_fuse(sequence, config),
            RewriteOperation::MedianStack(config) => photo_stack::median_stack(sequence, config),
            RewriteOperation::FocusStack(config) => photo_stack::focus_stack(sequence, config),
        }
    }
}
