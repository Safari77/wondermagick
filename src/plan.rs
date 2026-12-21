use std::{
    collections::BTreeMap,
    ffi::{OsStr, OsString},
    path::PathBuf,
    time::Instant,
};

use crate::arg_parsers::{
    BitDepth, BlurGeometry, ChannelFormat, Color, ColorModel, Colorspace, CropGeometry, Density,
    DensityUnits, FileFormat, FrameSelection, FuzzDistance, Geometry, Gravity, GrayscaleMethod,
    IdentifyFormat, InputFileArg, InterlaceMode, Location, RawDecodeConfig, RawPreviewMode,
    ResizeGeometry, ResourceLimits, SamplingFactor, UnsharpenGeometry, parse_define,
    parse_numeric_arg,
};
use crate::args::{Arg, ArgParseCtx, ArgSign, SignedArg};
use crate::decode::{DecodeOptions, decode_all};
use crate::image::Image;
use crate::utils::filename::insert_suffix_before_extension_in_path;
use crate::{arg_parse_err::ArgParseErr, arg_parsers::Filter};
use crate::{encode, wm_err};
use crate::{
    error::MagickError,
    operations::Axis,
    operations::{
        AlphaConfig, AlphaMethod, AppendConfig, AppendDirection, Bm3dConfig, Bm3dDebConfig,
        BorderConfig, BrightnessContrastConfig, BwMixConfig, CanvasConfig, ClaheConfig,
        ClarityConfig, ColorGradeConfig, ComposeMethod, CompositeConfig, ConnectedComponentsConfig,
        CurvesConfig, DcciConfig, DehazeConfig, DeskewConfig, DespeckleConfig, DewarpConfig, DissolveConfig,
        ExposureFuseConfig, ExtentConfig, FocusStackConfig, FxConfig, GammaConfig, GrainConfig,
        HalationConfig, HighPassConfig, HslConfig, LayersMethod, LensDistortConfig, LevelConfig,
        LutConfig, MaskShapeConfig, MedianStackConfig, ModulateConfig, MonochromeConfig,
        MontageConfig, MorphologyConfig, NormalizeBackgroundConfig, OpaqueConfig, Operation,
        OrtonConfig, PerspectiveConfig, PhansalkarConfig, ProfileConfig, ProfileIntent,
        PruneConfig, QuantizeConfig, RewriteOperation, RotateConfig, RoundCornersConfig,
        SauvolaConfig, ShaveConfig, SigmoidalContrastConfig, SmartCropConfig, SmartSharpenConfig,
        SpliceConfig, StackOperation, StripProfileConfig, TextConfig, TextureConfig, ToneConfig,
        TonemapConfig, TransparentConfig, TrimConfig, VibranceConfig, VignetteConfig,
        WatermarkConfig, WhiteBalanceConfig, WolfJolionConfig, parse_delay_ms, parse_loop_count,
    },
    wm_try,
};

/// Plan of operations for the whole run over multiple files
#[derive(Debug, Default)]
pub struct ExecutionPlan {
    /// Operations to be applied to ALL input files.
    ///
    /// We keep this list to construct a [`ExecutionStep::InputFile`].
    global_ops: Vec<Operation>,
    /// List of steps to execute on the image sequence itself once we start.
    execution: Vec<ExecutionStep>,
    /// Where to write the output image(s).
    output_file: Location,
    output_format: Option<FileFormat>,
    /// Current state of modifiers that apply to some operations. Modifiers are used by and applied
    /// to all later operations, when we add the operations to the `execution` list.
    modifiers: Modifiers,
    /// Current nesting depth of `( ... )` parenthesis sub-stacks during parsing.
    paren_depth: usize,
    /// Server-side resource security limits (`-limit` / `WM_LIMIT_*`).
    limits: ResourceLimits,
}

/// Magick script occurs in a sequential order, manipulating a list of images.
///
/// We differentiate between different kinds of steps depending on their effect on the list to
/// simplify the model of possible result states. For instance, the simplest kind of operations
/// execute on each image individually and have no effect otherwise, these are implemented as
/// [`ExecutionStep::Map`]. Other operations take the whole list of images and produce one (not yet
/// implemented). Yet others may manipulate the list as a whole (not yet implemented). In input
/// files there are additional 'global' execution steps which apply to all input files, but we
/// store those in the [`FilePlan`] for the image when it the input execution step is created (see
/// [`ExecutionStep::InputFile`] for this particular subtlety).
#[derive(Debug)]
enum ExecutionStep {
    /// Apply an operation to all images in the current list of images (in imagemagick lingo, image
    /// stack). <https://imagemagick.org/script/command-line-processing.php#stack>
    ///
    /// Note that some options should be considered for each image individually such as
    /// percentage-qualified sizes in `-resize`.
    Map(Operation),
    /// Apply an operation that takes the whole current sequence, and produces new image(s).
    ///
    /// These operation may change the number of images in the sequence arbitrarily. They can not
    /// be easily parallelized over individual images. We hand over the whole sequence in a vector
    /// and expect it to be modified accordingly.
    Rewrite(RewriteOperation),
    /// Add a new image to the back of the sequence.
    ///
    ///
    /// A minor subtlety, in image magick the command `+write` can 'restore' an image to its
    /// 'original state'. This undoes all operations applied to the image so far but *not* the
    /// global operations that become part of the definition of this image. The image is restore to
    /// its state that resulted from this operation. Some formats, including sequences, have inline
    /// selection operations that modify the original definition as well. This is not yet
    /// implemented but will be important. For comparison, inspect:
    ///
    /// ```bash
    /// magick rose: -extract 20x20 +write 'null:' out.png # out is a 70x46 file
    /// magick -extract 20x20 rose: +write 'null:' out.png # out is a 20x20 file
    /// ```
    InputFile(FilePlan),
    Canvas(CanvasConfig, Vec<Operation>),
    Write(Location, Option<FileFormat>, Modifiers),
    PushStack,
    PopStack,
    StackOp(StackOperation),
}

impl ExecutionPlan {
    pub fn apply_arg(
        &mut self,
        signed_arg: SignedArg,
        value: Option<&OsStr>,
        ctx: &ArgParseCtx,
    ) -> Result<(), MagickError> {
        let arg_string: &'static str = signed_arg.arg.into();
        if signed_arg.needs_value() != value.is_some() {
            return Err(wm_err!("argument requires a value: {arg_string}"));
        };

        self.apply_arg_inner(signed_arg, value, ctx).map_err(|arg_err| {
            wm_err!("{}", arg_err.display_with_arg(arg_string, value.unwrap_or_default()))
        })?;

        Ok(())
    }

    /// Currently this can only fail due to argument parsing.
    /// Split into its own function due to lack of try{} blocks on stable Rust.
    fn apply_arg_inner(
        &mut self,
        signed_arg: SignedArg,
        value: Option<&OsStr>,
        ctx: &ArgParseCtx,
    ) -> Result<(), ArgParseErr> {
        match signed_arg.arg {
            Arg::AutoOrient => self.add_operation(Operation::AutoOrient),
            Arg::Cicp => {
                if matches!(signed_arg.sign, ArgSign::Plus) {
                    self.add_operation(Operation::ClearCicp);
                } else {
                    let val_str = value
                        .unwrap()
                        .to_str()
                        .ok_or_else(|| ArgParseErr::with_msg("cicp: value is not valid UTF-8"))?;
                    let ov = crate::cicp::CicpOverride::parse_arg(val_str)?;
                    self.add_operation(Operation::SetCicp(ov));
                }
            }
            Arg::Colorspace => {
                let color = Colorspace::try_from(value.unwrap())?;
                self.modifiers.colorspace = Some(color);
            }
            Arg::Combine => {
                // Note: By experiment, and contrary to the documentation (ImageMagick 7.1.2-8),
                // the current `-channel` is ignored. The channel order is defined by the color
                // model alone.
                // Note: For `-combine` the current `-type` is used by default to choose a channel
                // model. If however more images are in the input than there are channels then _first_
                // the color model is adjusted to RGBA and then any still leftover channels are added
                // as meta channels. Meta channels are not yet supported by wondermagick so they will
                // be lost.
                // Note: The documentation lists a plus-style option that takes an additional
                // colorspace argument available only in `magick` script (not the old convert). The
                // handling of extra channels in this option is rather puzzling. Sometimes the alpha
                // channel is skipped, supplying five images to `+combine sRGB` makes red vertical
                // stripes appear in the ouptut (?). It may be memory corruption, at least the intent
                // is extremely unclear and not documented sufficiently. So we should not implement
                // that for now.
                if matches!(signed_arg.sign, ArgSign::Plus) {
                    // FIXME: We use the whole parser here despite only taking the model. The
                    // documentation does not say what happens to the transfer functions and all
                    // the other parts, i.e. interaction if a color profile is declared otherwise.
                    //
                    // There's a difference in chromaticity between these two:
                    //
                    // -colorspace rgb +combine lab
                    // -colorspace lab -combine
                    let model = Colorspace::try_from(value.unwrap())?.color;

                    self.add_rewrite(RewriteOperation::Combine {
                        color: self.color_type_for_model(model),
                        fallback_for_channel_count: false,
                    })?;
                } else {
                    let model = self.modifiers.colorspace.map_or(ColorModel::Rgb, |sp| sp.color);

                    self.add_rewrite(RewriteOperation::Combine {
                        color: self.color_type_for_model(model),
                        fallback_for_channel_count: true,
                    })?;
                }
            }
            Arg::Crop => {
                let geom = CropGeometry::try_from(value.unwrap())?;
                if geom.slice_into_many && !self.execution.is_empty() {
                    self.add_rewrite(RewriteOperation::TileCrop(geom))?;
                } else {
                    self.add_operation(Operation::Crop(geom));
                }
            }
            Arg::Despeckle => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8"))?;
                self.add_operation(Operation::Despeckle(DespeckleConfig::parse_arg(val_str)?));
            }
            Arg::Identify => {
                self.add_operation(Operation::Identify(self.modifiers.identify_format.clone()));
            }
            Arg::Blur => {
                self.add_operation(Operation::Blur(BlurGeometry::try_from(value.unwrap())?))
            }
            Arg::GaussianBlur => {
                self.add_operation(Operation::GaussianBlur(BlurGeometry::try_from(value.unwrap())?))
            }
            Arg::Grayscale => {
                self.add_operation(Operation::Grayscale(GrayscaleMethod::try_from(value.unwrap())?))
            }
            Arg::Monochrome => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("monochrome: value is not valid UTF-8"))?;
                let config = MonochromeConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Monochrome(config));
            }
            Arg::Morphology => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("morphology: value is not valid UTF-8"))?;
                let config = MorphologyConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Morphology(config));
            }
            Arg::NormalizeBackground => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("normalize: value is not valid UTF-8"))?;
                let config = NormalizeBackgroundConfig::parse_arg(val_str)?;
                self.add_operation(Operation::NormalizeBackground(config));
            }
            Arg::Prune => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("prune: value is not valid UTF-8"))?;
                let config = PruneConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Prune(config));
            }
            Arg::Sauvola => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("sauvola: value is not valid UTF-8"))?;
                let config = SauvolaConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Sauvola(config));
            }
            Arg::WolfJolion => {
                let val_str = value.unwrap().to_str().ok_or_else(|| {
                    ArgParseErr::with_msg("wolf-jolion: value is not valid UTF-8")
                })?;
                let config = WolfJolionConfig::parse_arg(val_str)?;
                self.add_operation(Operation::WolfJolion(config));
            }
            Arg::Phansalkar => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("phansalkar: value is not valid UTF-8"))?;
                let config = PhansalkarConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Phansalkar(config));
            }
            Arg::ConnectedComponents => {
                let val_str = value.unwrap().to_str().ok_or_else(|| {
                    ArgParseErr::with_msg("connected-components: value is not valid UTF-8")
                })?;
                let config = ConnectedComponentsConfig::parse_arg(val_str)?;
                self.add_operation(Operation::ConnectedComponents(config));
            }
            Arg::Bm3d => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("bm3d: value is not valid UTF-8"))?;
                let config = Bm3dConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Bm3d(config));
            }
            Arg::Bm3dDeb => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("bm3d_deb: value is not valid UTF-8"))?;
                let config = Bm3dDebConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Bm3dDeb(config));
            }
            Arg::Quantize => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("quantize: value is not valid UTF-8"))?;
                let config = QuantizeConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Quantize(config));
            }
            Arg::CountColors => {
                self.add_operation(Operation::CountColors);
            }
            Arg::Text => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("text: value is not valid UTF-8"))?;
                let config = TextConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Text(config));
            }
            Arg::Fx => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("fx: value is not valid UTF-8"))?;
                let config = FxConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Fx(config));
            }
            Arg::Canvas => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("canvas: value is not valid UTF-8"))?;
                let config = CanvasConfig::parse_arg(val_str)?;

                if config.size.is_some() {
                    self.add_canvas(config); // Generates a new image sequence item
                } else {
                    self.add_operation(Operation::Canvas(config)); // Overlays onto existing images
                }
            }
            Arg::Tonemap => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("tonemap: value is not valid UTF-8"))?;
                let config = TonemapConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Tonemap(config));
                self.modifiers.strip.set_all(true);
            }
            Arg::BrightnessContrast => {
                let val_str = value.unwrap().to_str().ok_or_else(|| {
                    ArgParseErr::with_msg("brightness-contrast: value is not valid UTF-8")
                })?;
                let config = BrightnessContrastConfig::parse_arg(val_str)?;
                self.add_operation(Operation::BrightnessContrast(config));
            }
            Arg::Gamma => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("gamma: value is not valid UTF-8"))?;
                let inverse = matches!(signed_arg.sign, ArgSign::Plus);
                let config = GammaConfig::parse_arg(val_str, inverse)?;
                self.add_operation(Operation::Gamma(config));
            }
            Arg::Level => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("level: value is not valid UTF-8"))?;
                let inverse = matches!(signed_arg.sign, ArgSign::Plus);
                let config = LevelConfig::parse_arg(val_str, inverse)?;
                self.add_operation(Operation::Level(config));
            }
            Arg::AutoLevel => self.add_operation(Operation::AutoLevel),
            Arg::AutoGamma => self.add_operation(Operation::AutoGamma),
            Arg::SigmoidalContrast => {
                let val_str = value.unwrap().to_str().ok_or_else(|| {
                    ArgParseErr::with_msg("sigmoidal-contrast: value is not valid UTF-8")
                })?;
                let increase = matches!(signed_arg.sign, ArgSign::Minus);
                let config = SigmoidalContrastConfig::parse_arg(val_str, increase)?;
                self.add_operation(Operation::SigmoidalContrast(config));
            }
            Arg::Modulate => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("modulate: value is not valid UTF-8"))?;
                let config = ModulateConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Modulate(config));
            }
            Arg::Clahe => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("clahe: value is not valid UTF-8"))?;
                let config = ClaheConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Clahe(config));
            }
            Arg::Profile => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("profile: value is not valid UTF-8"))?;
                if matches!(signed_arg.sign, ArgSign::Plus) {
                    let config = StripProfileConfig::parse_arg(val_str)?;
                    self.add_operation(Operation::StripProfile(config));
                } else {
                    let config = ProfileConfig::parse_arg(val_str, self.modifiers.intent)?;
                    self.add_operation(Operation::Profile(config));
                }
            }
            Arg::Intent => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("intent: value is not valid UTF-8"))?;
                self.modifiers.intent = ProfileIntent::parse_arg(val_str)?;
            }
            Arg::Background => {
                self.modifiers.background = Some(Color::try_from(value.unwrap())?);
            }
            Arg::Gravity => {
                self.modifiers.gravity = Gravity::try_from(value.unwrap())?;
            }
            Arg::Geometry => {
                if matches!(signed_arg.sign, ArgSign::Plus) {
                    self.modifiers.geometry = None;
                } else {
                    self.modifiers.geometry = Some(Geometry::try_from(value.unwrap())?);
                }
            }
            Arg::Compose => {
                self.modifiers.compose = ComposeMethod::try_from(value.unwrap())?;
            }
            Arg::Dissolve => {
                if matches!(signed_arg.sign, ArgSign::Plus) {
                    self.modifiers.dissolve = None;
                } else {
                    let val_str = value.unwrap().to_str().ok_or_else(|| {
                        ArgParseErr::with_msg("dissolve: value is not valid UTF-8")
                    })?;
                    self.modifiers.dissolve = Some(DissolveConfig::parse_arg(val_str)?);
                }
            }
            Arg::Composite => {
                let config = CompositeConfig {
                    method: self.modifiers.compose,
                    gravity: self.modifiers.gravity,
                    geometry: self.modifiers.geometry,
                    dissolve: self.modifiers.dissolve,
                };
                self.add_rewrite(RewriteOperation::Composite(config))?;
            }
            Arg::Flatten => {
                self.add_rewrite(RewriteOperation::Flatten {
                    background: self.modifiers.background.unwrap_or_default(),
                    method: self.modifiers.compose,
                })?;
            }
            Arg::Watermark => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("watermark: value is not valid UTF-8"))?;
                let config = WatermarkConfig::parse_arg(
                    val_str,
                    self.modifiers.compose,
                    self.modifiers.gravity,
                    self.modifiers.geometry,
                )?;
                self.add_rewrite(RewriteOperation::Watermark(config))?;
            }
            Arg::Rotate => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("rotate: value is not valid UTF-8"))?;
                let config = RotateConfig::parse_arg(
                    val_str,
                    self.modifiers.background.unwrap_or_default(),
                )?;
                self.add_operation(Operation::Rotate(config));
            }
            Arg::Transpose => self.add_operation(Operation::Transpose),
            Arg::Transverse => self.add_operation(Operation::Transverse),
            Arg::Deskew => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("deskew: value is not valid UTF-8"))?;
                let config = DeskewConfig::parse_arg(val_str, self.modifiers.background)?;
                self.add_operation(Operation::Deskew(config));
            }
            Arg::Bordercolor => {
                self.modifiers.border_color = Some(Color::try_from(value.unwrap())?);
            }
            Arg::Fill => {
                self.modifiers.fill = Some(Color::try_from(value.unwrap())?);
            }
            Arg::Fuzz => {
                self.modifiers.fuzz = FuzzDistance::try_from(value.unwrap())?;
            }
            Arg::Extent => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("extent: value is not valid UTF-8"))?;
                let config = ExtentConfig::parse_arg(
                    val_str,
                    self.modifiers.gravity,
                    self.modifiers.background.unwrap_or_default(),
                )?;
                self.add_operation(Operation::Extent(config));
            }
            Arg::Border => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("border: value is not valid UTF-8"))?;
                let config =
                    BorderConfig::parse_arg(val_str, self.modifiers.border_color_or_default())?;
                self.add_operation(Operation::Border(config));
            }
            Arg::Shave => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("shave: value is not valid UTF-8"))?;
                let config = ShaveConfig::parse_arg(val_str)?;
                self.add_operation(Operation::Shave(config));
            }
            Arg::Splice => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("splice: value is not valid UTF-8"))?;
                let config = SpliceConfig::parse_arg(
                    val_str,
                    self.modifiers.gravity,
                    self.modifiers.background.unwrap_or_default(),
                )?;
                self.add_operation(Operation::Splice(config));
            }
            Arg::Trim => {
                self.add_operation(Operation::Trim(TrimConfig { fuzz: self.modifiers.fuzz }));
            }
            Arg::Alpha => {
                let method = AlphaMethod::try_from(value.unwrap())?;
                let config = AlphaConfig {
                    method,
                    background: self.modifiers.background.unwrap_or_default(),
                };
                self.add_operation(Operation::Alpha(config));
            }
            Arg::Transparent => {
                let target = Color::try_from(value.unwrap())?;
                let config = TransparentConfig {
                    target,
                    fuzz: self.modifiers.fuzz,
                    invert: matches!(signed_arg.sign, ArgSign::Plus),
                };
                self.add_operation(Operation::Transparent(config));
            }
            Arg::Opaque => {
                let target = Color::try_from(value.unwrap())?;
                let config = OpaqueConfig {
                    target,
                    fill: self.modifiers.fill_color_or_default(),
                    fuzz: self.modifiers.fuzz,
                    invert: matches!(signed_arg.sign, ArgSign::Plus),
                };
                self.add_operation(Operation::Opaque(config));
            }
            Arg::Delay => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("delay: value is not valid UTF-8"))?;
                let ms = parse_delay_ms(val_str)?;
                self.modifiers.delay_ms = Some(ms);
                if !self.execution.is_empty() {
                    self.execution.push(ExecutionStep::Map(Operation::SetDelay(ms)));
                }
            }
            Arg::Loop => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("loop: value is not valid UTF-8"))?;
                self.modifiers.loop_count = Some(parse_loop_count(val_str)?);
            }
            Arg::Adjoin => {
                self.modifiers.adjoin = Some(matches!(signed_arg.sign, ArgSign::Minus));
            }
            Arg::Coalesce => {
                self.add_rewrite(RewriteOperation::Coalesce)?;
            }
            Arg::Deconstruct => {
                self.add_rewrite(RewriteOperation::Deconstruct)?;
            }
            Arg::Layers => {
                let method = LayersMethod::try_from(value.unwrap())?;
                self.add_rewrite(RewriteOperation::Layers {
                    method,
                    background: self.modifiers.background.unwrap_or_default(),
                    compose: self.modifiers.compose,
                })?;
            }
            Arg::Depth => {
                self.modifiers.depth = Some(BitDepth::try_from(value.unwrap())?);
            }
            Arg::Interlace => {
                self.modifiers.interlace = InterlaceMode::try_from(value.unwrap())?;
            }
            Arg::SamplingFactor => {
                self.modifiers.sampling_factor = Some(SamplingFactor::try_from(value.unwrap())?);
            }
            Arg::Density => {
                self.modifiers.density = Some(Density::try_from(value.unwrap())?);
            }
            Arg::Units => {
                self.modifiers.units = DensityUnits::try_from(value.unwrap())?;
            }
            Arg::Define => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("define: value is not valid UTF-8"))?;
                if matches!(signed_arg.sign, ArgSign::Plus) {
                    let key = val_str.trim().to_ascii_lowercase();
                    if key == "*" {
                        self.modifiers.defines.clear();
                    } else {
                        self.modifiers.defines.remove(&key);
                    }
                } else {
                    let (k, v) = parse_define(val_str)?;
                    if let Some(raw_key) = k.strip_prefix("raw:") {
                        let mut probe = RawDecodeConfig::default();
                        probe.apply_kv(raw_key, &v)?;
                    }
                    self.modifiers.defines.insert(k, v);
                }
            }
            Arg::List => {
                return Err(ArgParseErr::with_msg(
                    "-list must be invoked as the first argument (e.g. `wm-convert -list format`)",
                ));
            }
            Arg::Append => {
                let direction = if matches!(signed_arg.sign, ArgSign::Plus) {
                    AppendDirection::Horizontal
                } else {
                    AppendDirection::Vertical
                };
                self.add_rewrite(RewriteOperation::Append(AppendConfig {
                    direction,
                    spacing: 0,
                    gravity: self.modifiers.gravity,
                    background: self.modifiers.background.unwrap_or_default(),
                }))?;
            }
            Arg::Smush => {
                let direction = if matches!(signed_arg.sign, ArgSign::Plus) {
                    AppendDirection::Horizontal
                } else {
                    AppendDirection::Vertical
                };
                let spacing: i32 = parse_numeric_arg(value.unwrap())?;
                self.add_rewrite(RewriteOperation::Append(AppendConfig {
                    direction,
                    spacing,
                    gravity: self.modifiers.gravity,
                    background: self.modifiers.background.unwrap_or_default(),
                }))?;
            }
            Arg::Montage => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("montage: value is not valid UTF-8"))?;
                let config = MontageConfig::parse_arg(
                    val_str,
                    self.modifiers.gravity,
                    self.modifiers.background.unwrap_or_default(),
                )?;
                self.add_rewrite(RewriteOperation::Montage(config))?;
            }
            Arg::Clone => {
                let val_str =
                    match value {
                        Some(v) => Some(v.to_str().ok_or_else(|| {
                            ArgParseErr::with_msg("clone: value is not valid UTF-8")
                        })?),
                        None => None,
                    };
                let op = StackOperation::parse_clone(val_str)?;
                self.add_stack_op(op)?;
            }
            Arg::Delete => {
                let val_str = match value {
                    Some(v) => Some(v.to_str().ok_or_else(|| {
                        ArgParseErr::with_msg("delete: value is not valid UTF-8")
                    })?),
                    None => None,
                };
                let op = StackOperation::parse_delete(val_str)?;
                self.add_stack_op(op)?;
            }
            Arg::Swap => {
                let val_str =
                    match value {
                        Some(v) => Some(v.to_str().ok_or_else(|| {
                            ArgParseErr::with_msg("swap: value is not valid UTF-8")
                        })?),
                        None => None,
                    };
                let op = StackOperation::parse_swap(val_str)?;
                self.add_stack_op(op)?;
            }
            Arg::Reverse => {
                self.add_stack_op(StackOperation::Reverse)?;
            }
            Arg::Duplicate => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("duplicate: value is not valid UTF-8"))?;
                let op = StackOperation::parse_duplicate(val_str)?;
                self.add_stack_op(op)?;
            }
            Arg::Insert => {
                let val_str = match value {
                    Some(v) => Some(v.to_str().ok_or_else(|| {
                        ArgParseErr::with_msg("insert: value is not valid UTF-8")
                    })?),
                    None => None,
                };
                let op = StackOperation::parse_insert(val_str)?;
                self.add_stack_op(op)?;
            }
            Arg::Limit => {
                let val_str = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("limit: value is not valid UTF-8"))?;
                let (kind, val) = val_str.split_once('=').ok_or_else(|| {
                    ArgParseErr::with_msg("limit expects `<type> <value>` or `<type>=<value>`")
                })?;
                self.limits.apply(kind, val)?;
            }
            Arg::Negate => self.add_operation(Operation::Negate),
            Arg::Quality => self.modifiers.quality = Some(parse_numeric_arg(value.unwrap())?),
            Arg::Resize => self.add_operation(Operation::Resize(
                ResizeGeometry::try_from(value.unwrap())?,
                self.modifiers.filter,
            )),
            Arg::Sample => {
                self.add_operation(Operation::Sample(ResizeGeometry::try_from(value.unwrap())?))
            }
            Arg::Scale => {
                self.add_operation(Operation::Scale(ResizeGeometry::try_from(value.unwrap())?))
            }
            Arg::Dcci => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("dcci: value is not valid UTF-8"))?;
                let config = DcciConfig::parse_arg(s)?;
                self.add_operation(Operation::Dcci(config));
            }
            Arg::Skeleton => self.add_operation(Operation::Skeleton),
            Arg::Strip => {
                self.modifiers.strip.set_all(true);
            }
            Arg::Otsu => self.add_operation(Operation::Otsu),
            Arg::Kapur => self.add_operation(Operation::Kapur),
            Arg::EqualizeHistogram => self.add_operation(Operation::EqualizeHistogram),
            Arg::Thumbnail => {
                self.add_operation(Operation::Thumbnail(
                    ResizeGeometry::try_from(value.unwrap())?,
                    self.modifiers.filter,
                ));
                // -thumbnail also strips all metadata except the ICC profile
                // Some docs state that it strips ICC profile also, but
                // https://usage.imagemagick.org/thumbnails/ says v6.5.4-7 onwards preserves them.
                self.modifiers.strip.set_all(true);
                self.modifiers.strip.icc = false;
                self.modifiers.strip.cicp = false;
            }
            Arg::Format => {
                self.modifiers.identify_format = Some(IdentifyFormat::try_from(value.unwrap())?)
            }
            Arg::Filter => self.modifiers.filter = Some(Filter::try_from(value.unwrap())?),
            Arg::Flip => self.add_operation(Operation::Flip(Axis::Vertical)),
            Arg::Flop => self.add_operation(Operation::Flip(Axis::Horizontal)),
            Arg::Unsharp => self
                .add_operation(Operation::Unsharpen(UnsharpenGeometry::try_from(value.unwrap())?)),
            Arg::Write => {
                self.add_output(value.unwrap(), ctx)?;
            }
            Arg::SmartCrop => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for smart-crop"))?;
                let mut config = SmartCropConfig::parse_arg(s)?;
                config.filter = self.modifiers.filter;
                self.add_operation(Operation::SmartCrop(config));
            }
            Arg::RoundCorners => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for round-corners"))?;
                let config = RoundCornersConfig::parse_arg(s)?;
                self.add_operation(Operation::RoundCorners(config));
            }
            Arg::MaskShape => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for mask-shape"))?;
                let config = MaskShapeConfig::parse_arg(s)?;
                self.add_operation(Operation::MaskShape(config));
            }
            Arg::Lut => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for lut"))?;
                let config = LutConfig::parse_arg(s)?;
                self.add_operation(Operation::Lut(config));
            }
            Arg::Perspective => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for perspective"))?;
                let mut config = PerspectiveConfig::parse_arg(s)?;
                config.background = self.modifiers.background.unwrap_or(Color::WHITE);
                self.add_operation(Operation::Perspective(config));
            }
            Arg::Dewarp => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for dewarp"))?;
                let mut config = DewarpConfig::parse_arg(s)?;
                config.background = self.modifiers.background.unwrap_or(Color::WHITE);
                self.add_operation(Operation::Dewarp(config));
            }
            Arg::Tone => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for tone"))?;
                let config = ToneConfig::parse_arg(s)?;
                self.add_operation(Operation::Tone(config));
            }
            Arg::Vibrance => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for vibrance"))?;
                let config = VibranceConfig::parse_arg(s)?;
                self.add_operation(Operation::Vibrance(config));
            }
            Arg::Clarity => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for clarity"))?;
                let config = ClarityConfig::parse_arg(s)?;
                self.add_operation(Operation::Clarity(config));
            }
            Arg::Texture => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for texture"))?;
                let config = TextureConfig::parse_arg(s)?;
                self.add_operation(Operation::Texture(config));
            }
            Arg::Dehaze => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for dehaze"))?;
                let config = DehazeConfig::parse_arg(s)?;
                self.add_operation(Operation::Dehaze(config));
            }
            Arg::WhiteBalance => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for white-balance"))?;
                let config = WhiteBalanceConfig::parse_arg(s)?;
                self.add_operation(Operation::WhiteBalance(config));
            }
            Arg::ColorGrade => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for color-grade"))?;
                let config = ColorGradeConfig::parse_arg(s)?;
                self.add_operation(Operation::ColorGrade(config));
            }
            Arg::Curves => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for curves"))?;
                let config = CurvesConfig::parse_arg(s)?;
                self.add_operation(Operation::Curves(config));
            }
            Arg::Hsl => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for hsl"))?;
                let config = HslConfig::parse_arg(s)?;
                self.add_operation(Operation::Hsl(config));
            }
            Arg::BwMix => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for bw-mix"))?;
                let config = BwMixConfig::parse_arg(s)?;
                self.add_operation(Operation::BwMix(config));
            }
            Arg::SmartSharpen => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for smart-sharpen"))?;
                let config = SmartSharpenConfig::parse_arg(s)?;
                self.add_operation(Operation::SmartSharpen(config));
            }
            Arg::HighPass => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for high-pass"))?;
                let config = HighPassConfig::parse_arg(s)?;
                self.add_operation(Operation::HighPass(config));
            }
            Arg::LensDistort => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for lens-distort"))?;
                let bg = self.modifiers.background.unwrap_or(Color::BLACK);
                let config = LensDistortConfig::parse_arg(s, bg)?;
                self.add_operation(Operation::LensDistort(config));
            }
            Arg::Vignette => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for vignette"))?;
                let config = VignetteConfig::parse_arg(s)?;
                self.add_operation(Operation::Vignette(config));
            }
            Arg::Grain => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for grain"))?;
                let config = GrainConfig::parse_arg(s)?;
                self.add_operation(Operation::Grain(config));
            }
            Arg::Halation => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for halation"))?;
                let config = HalationConfig::parse_arg(s)?;
                self.add_operation(Operation::Halation(config));
            }
            Arg::Orton => {
                let s = value
                    .unwrap()
                    .to_str()
                    .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for orton"))?;
                let config = OrtonConfig::parse_arg(s)?;
                self.add_operation(Operation::Orton(config));
            }
            Arg::ExposureFuse => {
                let config = if matches!(signed_arg.sign, ArgSign::Plus) {
                    let s = value
                        .unwrap()
                        .to_str()
                        .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for exposure-fuse"))?;
                    ExposureFuseConfig::parse_arg(s)?
                } else {
                    ExposureFuseConfig::default()
                };
                self.add_rewrite(RewriteOperation::ExposureFuse(config))?;
            }
            Arg::MedianStack => {
                let config = if matches!(signed_arg.sign, ArgSign::Plus) {
                    let s = value
                        .unwrap()
                        .to_str()
                        .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for median-stack"))?;
                    MedianStackConfig::parse_arg(s)?
                } else {
                    MedianStackConfig::default()
                };
                self.add_rewrite(RewriteOperation::MedianStack(config))?;
            }
            Arg::FocusStack => {
                let config = if matches!(signed_arg.sign, ArgSign::Plus) {
                    let s = value
                        .unwrap()
                        .to_str()
                        .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for focus-stack"))?;
                    FocusStackConfig::parse_arg(s)?
                } else {
                    FocusStackConfig::default()
                };
                self.add_rewrite(RewriteOperation::FocusStack(config))?;
            }
            Arg::Raw => {
                if matches!(signed_arg.sign, ArgSign::Plus) {
                    self.modifiers.raw = RawDecodeConfig::default();
                } else {
                    let s = value
                        .unwrap()
                        .to_str()
                        .ok_or_else(|| ArgParseErr::with_msg("invalid UTF-8 for raw"))?;
                    let mut next = self.modifiers.raw.clone();
                    next.apply_spec(s)?;
                    next.validate()?;
                    self.modifiers.raw = next;
                }
            }
            Arg::RawPreview => {
                self.modifiers.raw.preview = if matches!(signed_arg.sign, ArgSign::Plus) {
                    RawPreviewMode::Off
                } else {
                    RawPreviewMode::Largest
                };
            }
        };

        Ok(())
    }

    fn add_operation(&mut self, op: Operation) {
        // Operations such as -resize apply to all the files already listed (they map over the
        // current image sequence), but not subsequent ones,
        //
        // UNLESS they are specified before any of the files,
        // in which case they apply to all subsequent operations.
        //
        // FIXME: most operations are not allowed as global operations and they terminate the
        // global phase just like an input file. If used in global position they will then likely
        // error out due to the lack of input files.
        if self.execution.is_empty() {
            self.global_ops.push(op);
        } else {
            self.execution.push(ExecutionStep::Map(op));
        }
    }

    pub fn add_canvas(&mut self, config: CanvasConfig) {
        // Grab operations defined before this canvas was added
        let mut ops = self.global_ops.clone();

        // Apply current modifiers (like -quality, -filter) to the operations
        for op in &mut ops {
            op.apply_modifiers(&self.modifiers);
        }
        if let Some(ms) = self.modifiers.delay_ms {
            ops.push(Operation::SetDelay(ms));
        }

        self.execution.push(ExecutionStep::Canvas(config, ops));
    }

    pub fn set_limits(&mut self, limits: ResourceLimits) {
        self.limits = limits;
    }

    pub fn apply_limit(&mut self, kind: &str, value: &str) -> Result<(), MagickError> {
        self.limits
            .apply(kind, value)
            .map_err(|e| wm_err!("{}", e.display_with_arg("limit", OsStr::new(kind))))
    }

    pub fn push_stack(&mut self) {
        self.paren_depth += 1;
        self.execution.push(ExecutionStep::PushStack);
    }

    pub fn pop_stack(&mut self) -> Result<(), MagickError> {
        if self.paren_depth == 0 {
            return Err(wm_err!("unbalanced closing parenthesis `)`"));
        }
        self.paren_depth -= 1;
        self.execution.push(ExecutionStep::PopStack);
        Ok(())
    }

    pub fn verify_balanced_stacks(&self) -> Result<(), MagickError> {
        if self.paren_depth != 0 {
            return Err(wm_err!("unclosed opening parenthesis `(`"));
        }
        Ok(())
    }

    fn add_stack_op(&mut self, op: StackOperation) -> Result<(), ArgParseErr> {
        if self.execution.is_empty() {
            Err(ArgParseErr::with_msg(format_args!("no input file for stack operation {op:?}")))
        } else {
            self.execution.push(ExecutionStep::StackOp(op));
            Ok(())
        }
    }

    fn add_rewrite(&mut self, op: RewriteOperation) -> Result<(), ArgParseErr> {
        if self.execution.is_empty() {
            Err(ArgParseErr::with_msg(format_args!("no input file for operation {op:?}")))
        } else {
            self.execution.push(ExecutionStep::Rewrite(op));
            Ok(())
        }
    }

    fn add_output(&mut self, loc: &OsStr, ctx: &ArgParseCtx) -> Result<(), ArgParseErr> {
        if self.execution.is_empty() {
            return Err(ArgParseErr::with_msg("no images for write -write"));
        }

        let (loc, format) = ctx.parse_output_file(loc);
        self.execution.push(ExecutionStep::Write(loc, format, self.modifiers.clone()));
        Ok(())
    }

    pub fn add_input_file(&mut self, file: InputFileArg) {
        let mut raw_cfg = self.modifiers.raw.clone();
        for (k, v) in &self.modifiers.defines {
            if let Some(raw_key) = k.strip_prefix("raw:") {
                let _ = raw_cfg.apply_kv(raw_key, v);
            }
        }

        let mut file_plan = FilePlan {
            location: file.location,
            format: file.format,
            frame_select: None,
            delay_ms: self.modifiers.delay_ms,
            decode_options: DecodeOptions {
                density: self.modifiers.density,
                units: self.modifiers.units,
                background: self.modifiers.background,
                resize: None,
                intent: self.modifiers.intent,
                raw: raw_cfg,
            },
            ops: self.global_ops.clone(),
        };

        // Operations are affected by Modifiers such as -format or -quality.
        // Their behavior is somewhat nontrivial.
        //
        // In imagemagick the modifier (usually) only applies if it comes BEFORE the operation it affects.
        // So `convert in.png -filter box -resize 100 out.png` uses box filter
        // but `convert in.png -resize 100 -filter box out.png` uses default filter.
        //
        // However! In `convert -resize 100 -filter box in.png out.png` the filter DOES apply.
        // This is because `-resize 100` comes before ALL filenames and is applied to all files,
        // and it reads the state of the modifiers at the point when the file is added.
        // This loop replicates this special behavior for global ops.
        for op in &mut file_plan.ops {
            op.apply_modifiers(&self.modifiers);
        }

        if let Some(file_mod) = file.read_mod {
            use crate::arg_parsers::ReadModifier::*;
            let op = match file_mod {
                Resize(geom) => Some(Operation::Resize(geom, None)),
                Crop(geom) => Some(Operation::CropOnLoad(geom)),
                FrameSelect(sel) => {
                    file_plan.frame_select = Some(sel);
                    None
                }
            };
            if let Some(op) = op {
                file_plan.ops.insert(0, op);
            }
        }

        self.execution.push(ExecutionStep::InputFile(file_plan));
    }

    pub fn set_output_file(&mut self, file: &OsStr, ctx: &ArgParseCtx) {
        let (output_file, output_format) = ctx.parse_output_file(file);
        self.output_file = output_file;
        self.output_format = output_format;
    }

    pub fn execute(&self) -> Result<(), MagickError> {
        // Operations before the first file become global. If no file was added we never switched
        // to execution on a sequence, so this is empty.
        if self.execution.is_empty() {
            return Err(wm_err!("no images defined")); // mimics imagemagick
        }

        if let Some(num_threads) = self.limits.max_threads {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
                .map_err(|e| wm_err!("failed to create bounded thread pool: {e}"))?;
            pool.install(|| self.execute_inner())
        } else {
            self.execute_inner()
        }
    }

    fn execute_inner(&self) -> Result<(), MagickError> {
        crate::init::init();
        let start = Instant::now();

        let mut sequence: Vec<Image> = vec![];
        let mut stack_frames: Vec<Vec<Image>> = vec![];

        let output = ExecutionStep::Write(
            self.output_file.clone(),
            self.output_format,
            self.modifiers.clone(),
        );

        let mut step_idx = 0;
        while step_idx <= self.execution.len() {
            let step = self.execution.get(step_idx).unwrap_or(&output);
            step_idx += 1;
            self.limits.check_deadline(start)?;
            match step {
                ExecutionStep::Map(op) => {
                    for image in &mut sequence {
                        self.limits.check_deadline(start)?;
                        op.execute(image)?;
                    }
                    self.limits.check_stacks(&sequence, &stack_frames)?;
                }
                ExecutionStep::InputFile(file_plan) => {
                    enum ResizeSource {
                        None,
                        FilePlanFirstOp,
                        NextStepMap,
                    }

                    let mut decode_options = file_plan.decode_options.clone();
                    let resize_source =
                        if let Some(Operation::Resize(geom, _)) = file_plan.ops.first() {
                            decode_options.resize = Some(*geom);
                            ResizeSource::FilePlanFirstOp
                        } else if file_plan.ops.is_empty()
                            && sequence.is_empty()
                            && let Some(ExecutionStep::Map(Operation::Resize(geom, _))) =
                                self.execution.get(step_idx)
                        {
                            decode_options.resize = Some(*geom);
                            ResizeSource::NextStepMap
                        } else {
                            ResizeSource::None
                        };

                    let decoded = wm_try!(decode_all(
                        &file_plan.location,
                        file_plan.format,
                        file_plan.frame_select.as_ref(),
                        decode_options,
                        &self.limits,
                        start,
                    ));
                    let mut images = decoded.frames;
                    let ops_start = match (decoded.resize_applied, resize_source) {
                        (true, ResizeSource::FilePlanFirstOp) => 1,
                        (true, ResizeSource::NextStepMap) => {
                            step_idx += 1;
                            0
                        }
                        _ => 0,
                    };

                    for image in &mut images {
                        self.limits.check_deadline(start)?;
                        if let Some(ms) = file_plan.delay_ms {
                            image.animation.delay_ms = ms;
                        }
                        for operation in &file_plan.ops[ops_start..] {
                            self.limits.check_deadline(start)?;
                            operation.execute(image)?;
                        }
                    }

                    sequence.extend(images);
                    self.limits.check_stacks(&sequence, &stack_frames)?;
                }
                ExecutionStep::Canvas(config, ops) => {
                    // Validate canvas dimensions BEFORE allocating the pixel buffer.
                    if let Some((cw, ch)) = config.size {
                        self.limits.check_dimensions(cw, ch, 8)?;
                    }
                    self.limits.check_frame_count(
                        sequence.len() + stack_frames.iter().map(Vec::len).sum::<usize>() + 1,
                    )?;

                    // 1. Generate a blank Image container
                    // The dummy 1x1 buffer will be immediately overwritten by `canvas()`
                    let mut image = Image {
                        format: None,
                        exif: None,
                        xmp: None,
                        icc: None,
                        cicp: None,
                        pixels: image::DynamicImage::ImageRgba8(image::RgbaImage::new(1, 1)),
                        properties: crate::image::InputProperties {
                            filename: OsString::from("canvas"),
                            color_type: image::ExtendedColorType::Rgba8,
                        },
                        animation: Default::default(),
                    };

                    // Execute the canvas operation to allocate and fill the buffer
                    crate::operations::canvas(&mut image, config)?;

                    // 2. Apply any global operations that preceded the -canvas argument
                    for operation in ops {
                        self.limits.check_deadline(start)?;
                        operation.execute(&mut image)?;
                    }

                    // 3. Append to the image stack
                    sequence.push(image);
                    self.limits.check_stacks(&sequence, &stack_frames)?;
                }

                ExecutionStep::Rewrite(op) => {
                    op.execute(&mut sequence)?;
                    self.limits.check_stacks(&sequence, &stack_frames)?;
                }
                ExecutionStep::PushStack => {
                    let parent = std::mem::take(&mut sequence);
                    stack_frames.push(parent);
                }
                ExecutionStep::PopStack => {
                    let mut parent = stack_frames
                        .pop()
                        .ok_or_else(|| wm_err!("unbalanced closing parenthesis `)`"))?;
                    parent.append(&mut sequence);
                    sequence = parent;
                    self.limits.check_stacks(&sequence, &stack_frames)?;
                }
                ExecutionStep::StackOp(op) => {
                    let parent = stack_frames.last().map(Vec::as_slice);
                    op.execute(&mut sequence, parent)?;
                    self.limits.check_stacks(&sequence, &stack_frames)?;
                }
                ExecutionStep::Write(location, format, modifiers) => {
                    if sequence.len() > 1
                        && modifiers.adjoin.unwrap_or(true)
                        && encode::supports_multi_frame_output(&sequence[0], location, *format)
                    {
                        encode::encode_sequence(&mut sequence, location, *format, modifiers)?;
                    } else {
                        let output_locations = Self::output_locations(location, &sequence);
                        for (image, specific_location) in sequence.iter_mut().zip(output_locations)
                        {
                            self.limits.check_deadline(start)?;
                            encode::encode(image, &specific_location, *format, modifiers)?;
                        }
                    }
                }
            }
        }

        self.limits.check_deadline(start)?;
        Ok(())
    }

    /// There are actually two ways of encoding a sequence. If the format natively supports
    /// sequences (GIF, TIFF, etc) then the images are encoded as frames in that format. Otherwise
    /// the output location is treated as a pattern for multiple files (e.g. output-%d.png).
    ///
    /// FIXME: handle animated/sequence output
    fn output_locations(output: &Location, images: &[Image]) -> Vec<Location> {
        if images.len() > 1
            && let Location::Path(output_file) = output
        {
            let mut locations = Vec::new();
            for i in 1..=images.len() {
                let suffix = OsString::from(format!("-{i}")); // indexing for output images starts at 1
                let name = insert_suffix_before_extension_in_path(output_file.as_os_str(), &suffix);
                locations.push(Location::Path(PathBuf::from(name)))
            }
            return locations;
        }

        vec![output.clone(); images.len()]
    }

    fn color_type_for_model(&self, model: ColorModel) -> image::ColorType {
        let format = match self.modifiers.depth {
            Some(BitDepth::U16) => ChannelFormat::U16,
            _ => ChannelFormat::U8,
        };
        model.with_channel_format(format)
    }
}

/// Plan of operations for a single input file
#[derive(Debug, Default)]
pub struct FilePlan {
    pub location: Location,
    pub format: Option<FileFormat>,
    pub frame_select: Option<FrameSelection>,
    pub delay_ms: Option<u32>,
    pub decode_options: DecodeOptions,
    pub ops: Vec<Operation>,
}

#[derive(Debug, Default, Clone)]
pub struct Modifiers {
    pub quality: Option<f64>,
    pub strip: Strip,
    pub identify_format: Option<IdentifyFormat>,
    pub filter: Option<Filter>,
    pub colorspace: Option<Colorspace>,
    pub intent: ProfileIntent,
    pub background: Option<Color>,
    pub border_color: Option<Color>,
    pub fill: Option<Color>,
    pub fuzz: FuzzDistance,
    pub gravity: Gravity,
    pub geometry: Option<Geometry>,
    pub compose: ComposeMethod,
    pub dissolve: Option<DissolveConfig>,
    pub delay_ms: Option<u32>,
    pub loop_count: Option<u16>,
    pub adjoin: Option<bool>,
    pub depth: Option<BitDepth>,
    pub interlace: InterlaceMode,
    pub sampling_factor: Option<SamplingFactor>,
    pub density: Option<Density>,
    pub units: DensityUnits,
    pub defines: BTreeMap<String, String>,
    pub raw: RawDecodeConfig,
}

impl Modifiers {
    pub fn border_color_or_default(&self) -> Color {
        self.border_color.unwrap_or(Color::from_rgba8(0xdf, 0xdf, 0xdf, 0xff))
    }

    pub fn fill_color_or_default(&self) -> Color {
        self.fill.unwrap_or(Color::BLACK)
    }

    pub fn define_str(&self, key: &str) -> Option<&str> {
        self.defines.get(key).map(String::as_str)
    }

    pub fn define_bool(&self, key: &str) -> Result<Option<bool>, MagickError> {
        let Some(val) = self.define_str(key) else {
            return Ok(None);
        };
        match val.to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(Some(true)),
            "false" | "0" | "no" | "off" => Ok(Some(false)),
            other => Err(wm_err!("invalid boolean for -define {key}: `{other}`")),
        }
    }

    pub fn define_u8(&self, key: &str) -> Result<Option<u8>, MagickError> {
        let Some(val) = self.define_str(key) else {
            return Ok(None);
        };
        val.parse::<u8>()
            .map(Some)
            .map_err(|_| wm_err!("invalid integer for -define {key}: `{val}`"))
    }

    pub fn define_usize(&self, key: &str) -> Result<Option<usize>, MagickError> {
        let Some(val) = self.define_str(key) else {
            return Ok(None);
        };
        val.parse::<usize>()
            .map(Some)
            .map_err(|_| wm_err!("invalid integer for -define {key}: `{val}`"))
    }

    pub fn define_f32(&self, key: &str) -> Result<Option<f32>, MagickError> {
        let Some(val) = self.define_str(key) else {
            return Ok(None);
        };
        let parsed =
            val.parse::<f32>().map_err(|_| wm_err!("invalid float for -define {key}: `{val}`"))?;
        if !parsed.is_finite() {
            return Err(wm_err!("-define {key} must be finite"));
        }
        Ok(Some(parsed))
    }
}

#[derive(Debug, Default, Copy, Clone)] // bools default to false
pub struct Strip {
    pub exif: bool,
    pub xmp: bool,
    pub icc: bool,
    pub cicp: bool,
    // TODO: IPTC, etc: https://imagemagick.org/script/command-line-options.php#profile
}

impl Strip {
    pub fn set_all(&mut self, new_val: bool) {
        // enumerate the fields exhaustively so that the compiler complains if we miss any
        *self = Self { exif: new_val, xmp: new_val, icc: new_val, cicp: new_val };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use image::ImageFormat;
    use std::path::PathBuf;

    #[test]
    fn test_output_locations() {
        let input = crate::image::InputProperties {
            filename: OsString::from("input.png"),
            color_type: image::ExtendedColorType::L16,
        };

        let two_sequence = [
            Image {
                format: None,
                exif: None,
                xmp: None,
                icc: None,
                cicp: None,
                pixels: image::DynamicImage::new_rgb8(1, 1),
                properties: input.clone(),
                animation: Default::default(),
            },
            Image {
                format: Some(ImageFormat::Jpeg),
                exif: None,
                xmp: None,
                icc: None,
                cicp: None,
                pixels: image::DynamicImage::new_rgb8(1, 1),
                properties: input.clone(),
                animation: Default::default(),
            },
        ];

        let outputs = ExecutionPlan::output_locations(
            &Location::Path(PathBuf::from("out.gif")),
            &two_sequence,
        );

        assert_eq!(
            outputs,
            vec![
                Location::Path(PathBuf::from("out-1.gif")),
                Location::Path(PathBuf::from("out-2.gif")),
            ],
        );

        let outputs = ExecutionPlan::output_locations(
            &Location::Path(PathBuf::from("no-extension")),
            &two_sequence,
        );

        assert_eq!(
            outputs,
            vec![
                Location::Path(PathBuf::from("no-extension-1")),
                Location::Path(PathBuf::from("no-extension-2")),
            ],
        );

        let outputs = ExecutionPlan::output_locations(&Location::Stdio, &two_sequence);

        assert_eq!(outputs, vec![Location::Stdio, Location::Stdio]);
    }
}
