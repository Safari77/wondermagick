//! Imagemagick argument parsing.
//!
//! We cannot use an argument parsing library because imagemagick arguments are unconventional:
//! they are prefixed by -, not --. So we need to hand-roll our own parser.

use std::{
    ffi::{OsStr, OsString},
    path::Path,
};

use crate::{
    arg_parsers::{FileFormat, InputFileArg, Location, ResourceLimits},
    error::MagickError,
    operations::CanvasConfig,
    plan::ExecutionPlan,
    wm_err,
};

use strum::{EnumString, IntoStaticStr, VariantArray};

pub enum ArgSign {
    Plus,
    Minus,
}

impl TryFrom<char> for ArgSign {
    type Error = MagickError;

    fn try_from(value: char) -> Result<Self, MagickError> {
        match value {
            '-' => Ok(ArgSign::Minus),
            '+' => Ok(ArgSign::Plus),
            _ => Err(wm_err!("invalid argument sign `{}'", value)),
        }
    }
}

/// Some arguments have different behavior depending on whether they are prefixed with `-` or `+`.
pub struct SignedArg {
    pub sign: ArgSign,
    pub arg: Arg,
}

impl SignedArg {
    pub fn needs_value(&self) -> bool {
        self.arg.needs_value(&self.sign)
    }
}

#[derive(EnumString, IntoStaticStr, VariantArray, Debug, Clone, Copy, PartialEq, Eq)]
#[strum(serialize_all = "kebab-case")]
pub enum Arg {
    AutoOrient,
    Bm3d,
    Bm3dDeb,
    Cicp,
    Colorspace,
    Combine,
    Crop,
    // TODO: -format can actually change meaning, as `-format type`
    // and as `-format expression`. We currently only implement `-format expression`.
    Despeckle,
    Format,
    Filter,
    Flip,
    Flop,
    Blur,
    GaussianBlur,
    Grayscale,
    Identify,
    Monochrome,
    Negate,
    Quality,
    Resize,
    Sample,
    Scale,
    Dcci,
    Strip,
    Thumbnail,
    Unsharp,
    Write,
    Sauvola,
    WolfJolion,
    Phansalkar,
    ConnectedComponents,
    Morphology,
    Skeleton,
    Prune,
    NormalizeBackground,
    Otsu,
    Kapur,
    EqualizeHistogram,
    Quantize,
    Text,
    CountColors,
    Fx,
    Canvas,
    Tonemap,
    BrightnessContrast,
    Gamma,
    Level,
    AutoLevel,
    AutoGamma,
    SigmoidalContrast,
    Modulate,
    Clahe,
    Profile,
    Intent,
    Background,
    Gravity,
    Geometry,
    Compose,
    Dissolve,
    Composite,
    Flatten,
    Watermark,
    Rotate,
    Transpose,
    Transverse,
    Deskew,
    Bordercolor,
    Fill,
    Fuzz,
    Extent,
    Border,
    Shave,
    Splice,
    Trim,
    Alpha,
    Transparent,
    Opaque,
    Delay,
    Loop,
    Adjoin,
    Coalesce,
    Deconstruct,
    Layers,
    Depth,
    Interlace,
    SamplingFactor,
    Density,
    Units,
    Define,
    List,
    Append,
    Smush,
    Montage,
    Clone,
    Delete,
    Swap,
    Reverse,
    Duplicate,
    Insert,
    Limit,
    SmartCrop,
    RoundCorners,
    MaskShape,
    Lut,
    Perspective,
    Dewarp,
    Tone,
    Vibrance,
    Clarity,
    Texture,
    Dehaze,
    WhiteBalance,
    ColorGrade,
    Curves,
    Hsl,
    BwMix,
    SmartSharpen,
    HighPass,
    LensDistort,
    Vignette,
    Grain,
    Halation,
    Orton,
    ExposureFuse,
    MedianStack,
    FocusStack,
    Raw,
    RawPreview,
}

impl Arg {
    pub fn needs_value(&self, sign: &ArgSign) -> bool {
        match self {
            Arg::AutoOrient => false,
            Arg::Bm3d => true,
            Arg::Bm3dDeb => true,
            Arg::Cicp => matches!(sign, ArgSign::Minus),
            Arg::Colorspace => true,
            Arg::Combine => matches!(sign, ArgSign::Plus),
            Arg::Crop => true,
            Arg::Despeckle => true,
            Arg::Format => true,
            Arg::Filter => true,
            Arg::Flip => false,
            Arg::Flop => false,
            Arg::Blur => true,
            Arg::GaussianBlur => true,
            Arg::Grayscale => true,
            Arg::Identify => false,
            Arg::Monochrome => true,
            Arg::Negate => false,
            Arg::NormalizeBackground => true,
            Arg::Prune => true,
            Arg::Quality => true,
            Arg::Resize => true,
            Arg::Sample => true,
            Arg::Scale => true,
            Arg::Dcci => true,
            Arg::Skeleton => false,
            Arg::Strip => false,
            Arg::Thumbnail => true,
            Arg::Unsharp => true,
            Arg::Write => true,
            Arg::Sauvola => true,
            Arg::WolfJolion => true,
            Arg::Phansalkar => true,
            Arg::ConnectedComponents => true,
            Arg::Morphology => true,
            Arg::Otsu => false,
            Arg::Kapur => false,
            Arg::EqualizeHistogram => false,
            Arg::Quantize => true,
            Arg::CountColors => false,
            Arg::Text => true,
            Arg::Fx => true,
            Arg::Canvas => true,
            Arg::Tonemap => true,
            Arg::BrightnessContrast => true,
            Arg::Gamma => true,
            Arg::Level => true,
            Arg::AutoLevel => false,
            Arg::AutoGamma => false,
            Arg::SigmoidalContrast => true,
            Arg::Modulate => true,
            Arg::Clahe => true,
            Arg::Profile => true,
            Arg::Intent => true,
            Arg::Background => true,
            Arg::Gravity => true,
            Arg::Geometry => matches!(sign, ArgSign::Minus),
            Arg::Compose => true,
            Arg::Dissolve => matches!(sign, ArgSign::Minus),
            Arg::Composite => false,
            Arg::Flatten => false,
            Arg::Watermark => true,
            Arg::Rotate => true,
            Arg::Transpose => false,
            Arg::Transverse => false,
            Arg::Deskew => true,
            Arg::Bordercolor => true,
            Arg::Fill => true,
            Arg::Fuzz => true,
            Arg::Extent => true,
            Arg::Border => true,
            Arg::Shave => true,
            Arg::Splice => true,
            Arg::Trim => false,
            Arg::Alpha => true,
            Arg::Transparent => true,
            Arg::Opaque => true,
            Arg::Delay => true,
            Arg::Loop => true,
            Arg::Adjoin => false,
            Arg::Coalesce => false,
            Arg::Deconstruct => false,
            Arg::Layers => true,
            Arg::Depth => true,
            Arg::Interlace => true,
            Arg::SamplingFactor => true,
            Arg::Density => true,
            Arg::Units => true,
            Arg::Define => true,
            Arg::List => true,
            Arg::Append => false,
            Arg::Smush => true,
            Arg::Montage => true,
            Arg::Clone => matches!(sign, ArgSign::Minus),
            Arg::Delete => matches!(sign, ArgSign::Minus),
            Arg::Swap => matches!(sign, ArgSign::Minus),
            Arg::Reverse => false,
            Arg::Duplicate => true,
            Arg::Insert => matches!(sign, ArgSign::Minus),
            Arg::Limit => true,
            Arg::SmartCrop => true,
            Arg::RoundCorners => true,
            Arg::MaskShape => true,
            Arg::Lut => true,
            Arg::Perspective => true,
            Arg::Dewarp => true,
            Arg::Tone => true,
            Arg::Vibrance => true,
            Arg::Clarity => true,
            Arg::Texture => true,
            Arg::Dehaze => true,
            Arg::WhiteBalance => true,
            Arg::ColorGrade => true,
            Arg::Curves => true,
            Arg::Hsl => true,
            Arg::BwMix => true,
            Arg::SmartSharpen => true,
            Arg::HighPass => true,
            Arg::LensDistort => true,
            Arg::Vignette => true,
            Arg::Grain => true,
            Arg::Halation => true,
            Arg::Orton => true,
            Arg::ExposureFuse => matches!(sign, ArgSign::Plus),
            Arg::MedianStack => matches!(sign, ArgSign::Plus),
            Arg::FocusStack => matches!(sign, ArgSign::Plus),
            Arg::Raw => matches!(sign, ArgSign::Minus),
            Arg::RawPreview => false,
        }
    }

    pub fn help_text(&self) -> &'static str {
        match self {
            Arg::AutoOrient => "automagically orient (rotate) image",
            Arg::Bm3d => {
                "apply BM3D denoising ('default'|'auto' | <strength> | [oklab|gat|raw][,strength=1.0][,jpeg=0..1][,quality=0..9][,hadamard=true|false][,sigma|luma|chroma=<f>][,full_well=<e->|gain=<a01>][,read_noise=<e-|s01>][,black_level=<0..1>]; sensor examples: IMX455 ISO1600 'raw,full_well=3200,read_noise=1.4,black_level=0.03125', IMX571 ISO800 'raw,full_well=6400,read_noise=1.5', Canon R5 ISO3200 'raw,full_well=2000,read_noise=1.8,black_level=0.125', norm gain 'raw,gain=0.00031,read_noise=0.00044,black_level=0.03125')"
            }
            Arg::Bm3dDeb => {
                "apply BM3D deblurring in Oklab lightness (use 'default' or sigma,patch_size,step_size,search_window,max_matches,psf[,reg_ri[,reg_rwi[,deringing]]], for example 0,8,3,48,32,gauss:1.2)"
            }
            Arg::Cicp => {
                "override image cICP color metadata (-cicp primaries=9,transfer=16,matrix=0,full_range=true | 9,16,0,1 | srgb|bt2020-pq|bt2020-hlg|display-p3|display-p3-pq|display-p3-hlg | auto; +cicp clears cICP)"
            }
            Arg::Colorspace => "specify the colorspace of created images",
            Arg::Combine => "create an image channel by channel from separate greyscale inputs",
            Arg::Crop => "cut out a rectangular region of the image",
            Arg::Despeckle => "despeckle image",
            Arg::Format => "output formatted image characteristics",
            Arg::Filter => "use this filter when resizing an image",
            Arg::Fx => {
                "apply custom RGB rules (format: op,r,g,b,repl_r,repl_g,repl_b | ops: le, ge | e.g. 'le,5,5,5,0,0,0')"
            }
            Arg::Flip => "flip image vertically",
            Arg::Flop => "flop image horizontally",
            Arg::Blur => "reduce image noise and reduce detail levels",
            Arg::GaussianBlur => "reduce image noise and reduce detail levels",
            Arg::Grayscale => "convert image to grayscale",
            Arg::Identify => "identify the format and characteristics of the image",
            Arg::Monochrome => {
                "transform image to black and white (use 'default' or noise,shadow,highlight,brightness,contrast,gamma)"
            }
            Arg::Negate => "replace every pixel with its complementary color",
            Arg::NormalizeBackground => {
                "flatten uneven lighting and shadows (use 'default' or blur radius like '50')"
            }
            Arg::Quality => "JPEG/MIFF/PNG compression level", // I'm so sorry
            Arg::Resize => "resize the image",
            Arg::Sample => "scale image with pixel sampling",
            Arg::Scale => "scale the image",
            Arg::Dcci => {
                "upscale image 2x with Directional Cubic Convolution Interpolation ('default', 'threshold[,exponent]', or threshold=1.0..[,exponent=0..20]; uses shared-L1 RGB coupling and premultiplied alpha)"
            }
            Arg::Strip => "strip image of all profiles and comments",
            Arg::Thumbnail => "create a thumbnail of the image",
            Arg::Unsharp => "sharpen the image",
            Arg::Write => "write current image sequence to an output file",
            Arg::Sauvola => {
                "apply Sauvola local adaptive thresholding (use 'default' or window_size,k,r)"
            }
            Arg::WolfJolion => {
                "apply Wolf-Jolion local adaptive thresholding (use 'default' or window_size,k)"
            }
            Arg::Phansalkar => {
                "apply Phansalkar local adaptive thresholding (use 'default' or window_size,k,r,p,q)"
            }
            Arg::ConnectedComponents => {
                "label connected components and remove small blobs (use 'default' or area_threshold)"
            }
            Arg::Morphology => {
                "apply mathematical morphology (format: method,shape,size | Methods: erode, dilate, open, close, tophat, bottomhat | Shapes: square, cross, circle, ellipse, rectangle | Size: odd int or WxH | e.g., 'close,cross,3' or 'bottomhat,ellipse,3x7')"
            }
            Arg::Skeleton => {
                "reduce binary shapes to a 1-pixel wide skeleton (Zhang-Suen thinning)"
            }
            Arg::Prune => {
                "remove short branches from a skeletonized image (use 'default' [3] or number of iterations)"
            }
            Arg::Otsu => "otsu threshold",
            Arg::Kapur => "kapur threshold",
            Arg::EqualizeHistogram => "equalize histogram",
            Arg::Quantize => {
                "reduce colors (format: colors,dither_level,bias | e.g., '16,1.0,0.0', '32,0.2,0.2:1.5:0.5', or 'default' — bias -2.0 uses MacQueen kmeans, -1.0 uses Oklab median-cut, 0.0 uses RGB K-means, >=0.0 uses Oklab K-means++ with pure Perceptual Euclidean distance in Oklab with chroma multiplier (it also supports optional light_boost:lc_priority parameters)"
            }
            Arg::CountColors => "count the number of unique colors in the image",
            Arg::Text => {
                "render rotated multi-line text (format: 'effect,text,font,size,color,rotation,justify,x,y' | Effects: none, blur:<sigma>, gradualblur:<sigma>, shadow:dx:dy:sigma:<#color>, outline:<thickness>:<#color>, explode:strength, meltdown:strength:direction (-1=omnidirectional, 0-360=direction) | meltdown and explode can be added as displacement effect or used with plain text only, e.g. 'outline:3:#000000FF,Hello,Arial,5%,#FFFFFF,45.0,center,center,80%', 'outline:10:a0101080+explode:90,AAEEIIOO,Iosevka,10%,#EEEEEEF0,5,center,center,70%' | QR: 'none,{QR:H:0:#00000000:https://x.com},Arial,15%,#000000,0,center,center,center')"
            }
            Arg::Canvas => {
                "create a canvas of given size filled with a solid color or gradient (format: [size:WxH,]solid|linear|radial,mesh,coons,voronoi,fbm,flow,lowpoly,flame — for linear,radial,coons also cubic-bezier CSS easing is supported: ease:x1:y1:x2:y2)"
            }
            Arg::Tonemap => {
                "tonemap HDR image to SDR (auto-detects cICP from PNG/AVIF/JPEG; override via cicp=9,16,0,1 or primaries=9,transfer=16,matrix=0,full_range=true, nits=1000, tonemapping=itu2408)"
            }
            Arg::BrightnessContrast => {
                "improve brightness / contrast of the image (format: brightness[xcontrast][%], range -100..100)"
            }
            Arg::Gamma => {
                "level of gamma correction (-gamma g or r,g,b applies x^(1/g); +gamma applies x^g)"
            }
            Arg::Level => {
                "adjust the level of image contrast (format: black[,white[,gamma]][%]; +level compresses range)"
            }
            Arg::AutoLevel => {
                "automagically adjust color levels of image to span full dynamic range"
            }
            Arg::AutoGamma => "automagically adjust gamma level of image so mean maps to mid-gray",
            Arg::SigmoidalContrast => {
                "increase (-sigmoidal-contrast) or decrease (+sigmoidal-contrast) contrast using a sigmoidal curve (contrast[xmidpoint[%]])"
            }
            Arg::Modulate => {
                "vary the brightness, saturation, and hue (format: brightness[,saturation[,hue[,hsl|oklch]]], 100=unchanged)"
            }
            Arg::Clahe => {
                "contrast limited adaptive histogram equalization (use 'default' or WxH[%][+bins[+clip_limit]])"
            }
            Arg::Profile => {
                "add/convert ICC color profile (-profile srgb|display-p3|adobe-rgb|bt2020|prophoto|gray|<file.icc>; +profile *|icc|exif|xmp|!icc,* removes profiles)"
            }
            Arg::Intent => {
                "type of rendering intent for ICC conversion (perceptual, relative, saturation, absolute)"
            }
            Arg::Background => {
                "background color (named color like white/black/none/transparent, #RRGGBB[AA], or rgb()/rgba())"
            }
            Arg::Gravity => {
                "placement anchor (NorthWest, North, NorthEast, West, Center, East, SouthWest, South, SouthEast)"
            }
            Arg::Geometry => {
                "preferred size and/or offset for compositing ([WxH][+X+Y]; +geometry resets)"
            }
            Arg::Compose => {
                "set image composite operator (over, multiply, screen, overlay, linear-light, vivid-light, pin-light, linear-burn, linear-dodge, hue, saturation, color, luminosity, oklch-hue, oklch-saturation, oklch-color, oklch-luminosity, dst-in, dissolve, copy-opacity, ...)"
            }
            Arg::Dissolve => {
                "set opacity percentage for -composite (format: src_pct[x dst_pct][%]; +dissolve resets)"
            }
            Arg::Composite => {
                "composite top source image (and optional 3rd mask image) onto destination image"
            }
            Arg::Flatten => {
                "flatten sequence of images onto a canvas filled with -background color"
            }
            Arg::Watermark => {
                "apply top image as a watermark onto base image ('default' or opacity[%][,scale=pct][,angle=deg][,spacing=px][,tile])"
            }
            Arg::Rotate => {
                "apply clockwise rotation in degrees (format: degrees[<|>], fills corners with -background)"
            }
            Arg::Transpose => "flip image vertically and rotate 90 degrees clockwise",
            Arg::Transverse => "flop image horizontally and rotate 90 degrees clockwise",
            Arg::Deskew => {
                "straighten a skewed scanned document ('default' or threshold[%][,max_angle])"
            }
            Arg::Bordercolor => {
                "border color for -border (default #dfdfdf; named color, #RRGGBB[AA], or rgb()/rgba())"
            }
            Arg::Fill => {
                "fill color for -opaque replacement (default black; named color, #RRGGBB[AA], or rgb()/rgba())"
            }
            Arg::Fuzz => {
                "colors within this distance are considered equal for -trim, -transparent, -opaque (e.g. 5% or 0.05)"
            }
            Arg::Extent => {
                "set image canvas size using -gravity and -background (format: W[xH][+X+Y][%])"
            }
            Arg::Border => "surround image with a border of -bordercolor (format: W[xH][%])",
            Arg::Shave => "shave pixels from the image edges (format: W[xH][%])",
            Arg::Splice => {
                "splice a -background colored band into the image at -gravity (format: WxH[+X+Y])"
            }
            Arg::Trim => "automatically trim image edges matching corner color within -fuzz",
            Arg::Alpha => {
                "control alpha channel (on, off, opaque, transparent, set, remove, background, extract, copy, shape, negate, premultiply, unpremultiply)"
            }
            Arg::Transparent => {
                "make pixels matching color (-transparent) or not matching (+transparent) transparent within -fuzz"
            }
            Arg::Opaque => {
                "replace pixels matching color (-opaque) or not matching (+opaque) with -fill within -fuzz"
            }
            Arg::Delay => {
                "display the next image after pausing (ticks[x ticks_per_sec], default 1/100s, or <N>ms)"
            }
            Arg::Loop => "add Netscape/WebP/APNG loop extension to animation (0 = infinite)",
            Arg::Adjoin => {
                "join images into a single multi-image file (-adjoin, default) or write separate files (+adjoin)"
            }
            Arg::Coalesce => "merge a sequence of animation frames onto a uniform full canvas",
            Arg::Deconstruct => {
                "break down an image sequence into transparent frame deltas for smaller animation output"
            }
            Arg::Layers => {
                "optimize or compare image layers (coalesce, optimize, optimize-transparency, flatten, merge, remove-dups)"
            }
            Arg::Depth => "output channel bit depth (8, 16, or 32)",
            Arg::Interlace => {
                "type of image interlacing scheme (None, Line, Plane, Partition, JPEG, PNG, GIF)"
            }
            Arg::SamplingFactor => {
                "JPEG chroma subsampling factor (4:4:4, 4:2:2, 4:2:0, 1x1, 2x1, 2x2)"
            }
            Arg::Density => "horizontal and vertical resolution density (e.g. 300 or 300x300)",
            Arg::Units => {
                "units of image resolution (Undefined, PixelsPerInch, PixelsPerCentimeter)"
            }
            Arg::Define => {
                "define format-specific encoder option (e.g. webp:lossless=true, webp:method=6, avif:speed=6, jpeg:optimize-coding=true, png:compression-level=9, gif:speed=1; +define key removes)"
            }
            Arg::List => {
                "print a list of supported option arguments (format, filter, compose, gravity, intent, alpha)"
            }
            Arg::Append => "append image sequence vertically (-append) or horizontally (+append)",
            Arg::Smush => {
                "append image sequence with pixel spacing/overlap (-smush vertical, +smush horizontal)"
            }
            Arg::Montage => {
                "arrange image sequence into a contact-sheet grid ('default' or tile=CxR,spacing=px,cell=WxH)"
            }
            Arg::Clone => {
                "clone images from stack (or parent stack inside parentheses; +clone copies last image)"
            }
            Arg::Delete => "delete images at index/range from stack (+delete deletes last image)",
            Arg::Swap => {
                "swap two images in the stack (e.g. -swap 0,1; +swap swaps last two images)"
            }
            Arg::Reverse => "reverse the order of images in the current sequence",
            Arg::Duplicate => {
                "duplicate images in the stack (format: count[,indexes], e.g. 2 or 1,0--1)"
            }
            Arg::Insert => {
                "insert last image into stack at target index (+insert inserts at index 0)"
            }
            Arg::Limit => {
                "set resource security limit (-limit <memory|width|height|area|file-size|frames|time|thread> <value>, or <type>=<value>)"
            }
            Arg::SmartCrop => {
                "saliency-aware crop (WxH[^]|W%xH%|W:H[,mode=attention|entropy|edge|wolf-jolion][,fit=crop|cover][,window=15][,k=0.5][,bias=0.15])"
            }
            Arg::RoundCorners => {
                "apply anti-aliased rounded corners mask (radius|tl,tr,br,bl[%][,squircle|smooth=0..1][,inset=px|%][,feather=sigma][,invert])"
            }
            Arg::MaskShape => {
                "apply anti-aliased vector shape alpha mask (circle|ellipse|squircle[:n]|rounded:<r>|diamond|triangle|hexagon|octagon|polygon:<n>|star[:n]|heart[,rotate=deg][,inset=px|%][,feather=sigma][,invert])"
            }
            Arg::Lut => {
                "apply an Adobe .cube 1D or 3D color LUT (path.cube[,strength=0..1|0..100%][,interp=tetrahedral|trilinear])"
            }
            Arg::Perspective => {
                "perspective dewarp / projective homography (auto[,margin=px] | 8 quad coords TL,TR,BR,BL | 16 src->dst coords[,size=WxH][,interp=bicubic|bilinear|nearest])"
            }
            Arg::Dewarp => {
                "non-planar document reconstruction (auto|contour|fold|book|mesh[,fit=paper|exact][,bg=paper|uniform|uniform-bg][,size=WxH][,aspect=a4|letter|W:H][,interp=...][,grid=32][,margin=px][,de-shadow][,debug=overlay])"
            }
            Arg::Tone => {
                "Parametric tone controls (exposure=-5..5,highlights=-100..100,shadows=-100..100,whites=-100..100,blacks=-100..100[,radius=px])"
            }
            Arg::Vibrance => {
                "smart skin-tone-protecting Oklch saturation (-100..100 or amount=-100..100[,skin_protect=0..1])"
            }
            Arg::Clarity => {
                "edge-aware midtone local contrast (-100..100 or amount=-100..100[,radius=px])"
            }
            Arg::Texture => {
                "edge-aware fine detail pop or smoothing (-100..100 or amount=-100..100[,radius=px])"
            }
            Arg::Dehaze => {
                "Dark Channel Prior atmospheric haze removal or mist (-100..100 or amount=-100..100[,radius=px])"
            }
            Arg::WhiteBalance => {
                "Bradford chromatic adaptation white balance (auto | temp=-100..100[,tint=-100..100] | kelvin=2000..12000[,tint=...] | point=X:Y[,radius=px][,strength=0..1|0..100%])"
            }
            Arg::ColorGrade => {
                "3-way split toning / color grading (shadows=H:S[:L],midtones=H:S[:L],highlights=H:S[:L][,balance=-100..100][,blending=0..100])"
            }
            Arg::Curves => {
                "monotone cubic spline tone curves (s-curve|strong-contrast|matte|faded or semicolon-separated rgb|r|g|b|luma:x:y ... e.g. 'rgb:0:15 64:52 192:210 255:245; b:0:20 255:235')"
            }
            Arg::Hsl => {
                "8-band HSL Color Mixer (red|orange|yellow|green|aqua|blue|purple|magenta as band=H:S:L or band.<h|s|l>=V, e.g. 'blue.l=-25,blue.s=20,green.h=-15')"
            }
            Arg::BwMix => {
                "hue-targeted black-and-white color mix (default|red|orange|yellow|green|blue|cyan|infrared|portrait|landscape|high-contrast or band=-200..200 overrides, e.g. 'landscape,blue=-70')"
            }
            Arg::SmartSharpen => {
                "edge-masked Oklab-L luminance sharpening (default or [amount=0..5|0..500%][,radius=0.1..50][,mask=0..100][,threshold=0..1|0..100%][,preview=mask])"
            }
            Arg::HighPass => {
                "neutral-gray High-Pass detail filter for blend-mode sharpening (default or [radius=0.1..200][,gain=0..5|0..500%][,luma|rgb])"
            }
            Arg::LensDistort => {
                "Brown-Conrady radial barrel/pincushion distortion (k1[,k2] or k1=-1..1,k2=-1..1[,cx=0..1][,cy=0..1][,scale=0.25..4][,auto-crop|crop=fill|trim|none][,interp=bicubic|bilinear|nearest])"
            }
            Arg::Vignette => {
                "post-crop vignette with highlight priority (default or [amount=-100..100][,midpoint=0..100][,roundness=-100..100][,feather=0..100][,highlights=0..100][,style=highlight|color|paint])"
            }
            Arg::Grain => {
                "luminance-weighted organic film grain (default or [amount=0..100][,size=0..100][,roughness=0..100][,monochrome|color][,seed=u32])"
            }
            Arg::Halation => {
                "linear-light highlight-thresholded red/orange film scatter or bloom (default or [amount=0..100][,radius=0.5..200][,threshold=0..1|0..100%][,color=<color>])"
            }
            Arg::Orton => {
                "soft-focus dreamy Orton glow in linear light (default or [amount=0..100][,radius=0.5..200][,brightness=-50..50][,contrast=0..100][,saturation=-100..100])"
            }
            Arg::ExposureFuse => {
                "Mertens Laplacian-pyramid exposure fusion across stacked brackets (-exposure-fuse or +exposure-fuse contrast=1,saturation=1,exposure=1,sigma=0.2,levels=auto)"
            }
            Arg::MedianStack => {
                "temporal median/statistical stack across frames to vanish moving subjects and crush noise (-median-stack or +median-stack median|mean|trimmed|sigma-clip|min|max[,trim=0.2][,sigma=2])"
            }
            Arg::FocusStack => {
                "merge focus brackets via local Laplacian/gradient focus maps and pyramid blending (-focus-stack or +focus-stack radius=3,smoothness=1.5,power=4,hard=false,levels=auto)"
            }
            Arg::Raw => {
                "configure camera RAW decoding via flashraw (default 16-bit rgb16; e.g. 'preview|output=rgb16|rgba8|linear-rgb|linear-rgb16|linear-rgb-f16|raw-u16|raw-f32|normalized,demosaic=auto|ahd|edge-aware|bilinear|half-size|ppg|rcd,highlights=auto|clip|neutral|blend|reconstruct,tone=auto|standard|linear,wb=as-shot|auto|daylight,exposure=EV,color-space=srgb|display-p3|adobe-rgb|prophoto|rec2020,lens=on|camera|off,...'; run '-list raw' for all options; +raw resets)"
            }
            Arg::RawPreview => {
                "use embedded JPEG/RGB preview when decoding camera RAW files (+raw-preview restores full RAW sensor decoding)"
            }
        }
    }
}

/// Handed to operations that consume an argument to parse it in-context.
#[derive(Debug)]
pub struct ArgParseCtx {
    /// Function to check if a path refers to an actual file, or may be a pattern.
    ///
    /// We punt the actual IO work to be configured on the plan so that the plan may be used in
    /// contexts where we should not be dependent on the real filesystem.
    exists: ExistsFn,
}

impl ArgParseCtx {
    /// An argument parsing context that will access the host file system directly.
    pub fn with_file_system() -> Self {
        Self {
            exists: ExistsFn {
                debug: "real_fs",
                call: Box::new(|path: &'_ Path| -> bool {
                    matches!(std::fs::exists(path), Ok(true))
                }),
            },
        }
    }

    pub(crate) fn parse_output_file(&self, input: &OsStr) -> (Location, Option<FileFormat>) {
        Self::parse_output_file_inner(input, &*self.exists.call)
    }

    fn parse_output_file_inner(
        input: &OsStr,
        exists: &dyn Fn(&Path) -> bool,
    ) -> (Location, Option<FileFormat>) {
        let mut output_file = Location::from_arg(input);
        let mut output_format = None;
        // "-" is parsed as (Stdio, None) no matter what.
        // "png:-" is parsed as:
        //   - (Path("png:-"), None) if a file or dir named "png:-" exists.
        //   - (Stdio, Some("png")) otherwise.
        if let Location::Path(path) = &output_file
            && !exists(path)
            && let Some((path, format)) = crate::arg_parsers::parse_path_and_format(input)
        {
            output_file = Location::from_arg(&path);
            output_format = Some(format);
        }
        (output_file, output_format)
    }
}

pub fn parse_args(mut args: Vec<OsString>) -> Result<ExecutionPlan, MagickError> {
    // TODO: whole lotta stuff: https://imagemagick.org/script/command-line-processing.php

    // maybe_print_help should take care of it, but this won't hurt
    if args.len() <= 1 {
        return Err(wm_err!("No command-line arguments provided"));
    }

    // imagemagick seems to first determine the output filename, and complains if it's not right.
    // Contrary to the documentation about -flags being treated as filenames by default,
    // the observed behavior on my system is that they're only ever parsed as flags.
    let output_filename = args.pop().unwrap();
    // imagemagick rejects output filenames that look like arguments
    if optionlike(&output_filename) {
        return Err(wm_err!("missing output filename `{}'", output_filename.to_string_lossy()));
    }

    let ctx = ArgParseCtx::with_file_system();
    let mut plan = ExecutionPlan::default();
    plan.set_limits(ResourceLimits::from_env()?);
    plan.set_output_file(&output_filename, &ctx);

    let mut iter = args.into_iter().skip(1); // skip argv[0], path to our binary
    while let Some(raw_arg) = iter.next() {
        if raw_arg.as_os_str() == OsStr::new("(") {
            plan.push_stack();
            continue;
        }
        if raw_arg.as_os_str() == OsStr::new(")") {
            plan.pop_stack()?;
            continue;
        }
        if optionlike(&raw_arg) {
            // A file named "-foobar.jpg" will be parsed as an option.
            // Sadly imagemagick does not support the -- convention to separate options and filenames,
            // and there is nothing we can do about it without introducing incompatibility in argument parsing.
            let (sign, string_arg) = sign_and_arg_name(raw_arg)?;
            let arg = Arg::try_from(string_arg.as_str())
                .map_err(|_| wm_err!("unrecognized option `{}'", string_arg))?;
            if arg == Arg::Limit {
                let first =
                    iter.next().ok_or_else(|| wm_err!("argument requires a value: limit"))?;
                let first_str =
                    first.to_str().ok_or_else(|| wm_err!("invalid UTF-8 for option `limit'"))?;
                if let Some((kind, val)) = first_str.split_once('=') {
                    plan.apply_limit(kind, val)?;
                } else {
                    let second = iter.next().ok_or_else(|| {
                        wm_err!("option `limit' requires two arguments: <type> <value>")
                    })?;
                    let second_str = second
                        .to_str()
                        .ok_or_else(|| wm_err!("invalid UTF-8 for option `limit'"))?;
                    plan.apply_limit(first_str, second_str)?;
                }
                continue;
            }
            let value = if arg.needs_value(&sign) { iter.next() } else { None };
            plan.apply_arg(SignedArg { sign, arg }, value.as_deref(), &ctx)?;
        } else {
            // Check if the "filename" is actually a generator pseudo-file
            let arg_str = raw_arg.to_string_lossy();
            // Strip the prefix to get the spec (e.g. "size:100x100,solid,#ff0000")
            if let Some(spec_str) =
                arg_str.strip_prefix("xc:").or_else(|| arg_str.strip_prefix("canvas:"))
            {
                let config = CanvasConfig::parse_arg(spec_str).map_err(|e| {
                    wm_err!("{}", e.display_with_arg("canvas", OsStr::new(spec_str)))
                })?;
                plan.add_canvas(config);
            } else {
                plan.add_input_file(InputFileArg::parse(&raw_arg)?);
            }
        }
    }
    plan.verify_balanced_stacks()?;
    Ok(plan)
}

/// Checks if the string starts with a `-` or a `+`, followed by an ASCII letter
fn optionlike(arg: &OsStr) -> bool {
    matches!(arg.as_encoded_bytes(), [b'-' | b'+', b'a'..=b'z' | b'A'..=b'Z', ..],)
}

/// Splits the string into a sign (- or +) and argument name
fn sign_and_arg_name(raw_arg: OsString) -> Result<(ArgSign, String), MagickError> {
    let mut string = raw_arg
        .into_string()
        .map_err(|s| wm_err!("unrecognized option `{}'", s.to_string_lossy()))?;
    let sign = string.remove(0);
    Ok((ArgSign::try_from(sign)?, string))
}

struct ExistsFn {
    debug: &'static str,
    call: Box<dyn Fn(&Path) -> bool>,
}

impl core::fmt::Debug for ExistsFn {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ExistsFn").field("debug_name", &self.debug).finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use image::ImageFormat;
    use std::path::PathBuf;

    #[test]
    fn test_parse_output_file() {
        assert_eq!(
            ArgParseCtx::parse_output_file_inner(OsStr::new("-"), &|_| false),
            (Location::Stdio, None),
        );
        assert_eq!(
            ArgParseCtx::parse_output_file_inner(OsStr::new("-"), &|_| true),
            (Location::Stdio, None),
        );
        assert_eq!(
            ArgParseCtx::parse_output_file_inner(OsStr::new("png:-"), &|_| false),
            (Location::Stdio, Some(FileFormat::Format(ImageFormat::Png))),
        );
        assert_eq!(
            ArgParseCtx::parse_output_file_inner(OsStr::new("png:-"), &|_| true),
            (Location::Path(PathBuf::from("png:-")), None),
        );
    }
}
