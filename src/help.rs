use std::ffi::OsStr;

use current_platform::CURRENT_PLATFORM;
use strum::VariantArray;

use crate::args::Arg;

pub fn maybe_print_help_and_exit(bin_name: &str) {
    let mut args = std::env::args_os().skip(1);
    match args.next() {
        None => print_help_and_exit(bin_name),
        Some(arg) => {
            if arg.as_os_str() == OsStr::new("--help") || arg.as_os_str() == OsStr::new("-help") {
                print_help_and_exit(bin_name);
            }
            if arg.as_os_str() == OsStr::new("-list") {
                let topic = args.next().map(|s| s.to_string_lossy().into_owned());
                print_list_and_exit(topic.as_deref());
            }
        }
    }
}

fn print_list_and_exit(topic: Option<&str>) -> ! {
    match topic.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("format" | "formats") => {
            println!("   Format  Mode  Description");
            println!("----------------------------------------------------------");
            #[cfg(feature = "avif")]
            println!("     AVIF  rw-   AV1 Image File Format");
            #[cfg(feature = "png")]
            println!("     APNG  rw+   Animated Portable Network Graphics");
            #[cfg(feature = "bmp")]
            println!("      BMP  rw-   Microsoft Windows Bitmap");
            #[cfg(feature = "exr")]
            println!("      EXR  rw-   High Dynamic-Range (OpenEXR)");
            #[cfg(feature = "ff")]
            println!("       FF  rw-   Farbfeld");
            #[cfg(feature = "gif")]
            println!("      GIF  rw+   CompuServe Graphics Interchange Format");
            #[cfg(feature = "hdr")]
            println!("      HDR  rw-   Radiance RGBE");
            #[cfg(feature = "ico")]
            println!("      ICO  rw-   Microsoft Icon");
            #[cfg(feature = "jpeg")]
            println!("     JPEG  rw-   Joint Photographic Experts Group JFIF");
            #[cfg(feature = "jpeg2000")]
            println!("      JP2  r--   JPEG-2000 Code Stream / JP2");
            println!("      PDF  -w+   Portable Document Format (multi-page raster export)");
            #[cfg(feature = "png")]
            println!("      PNG  rw-   Portable Network Graphics");
            #[cfg(feature = "pnm")]
            println!("      PNM  rw-   Portable Anymap (PBM/PGM/PPM/PAM)");
            #[cfg(feature = "qoi")]
            println!("      QOI  rw-   Quite OK Image");
            #[cfg(feature = "raw")]
            println!(
                "      RAW  r--   Camera RAW (DNG/CR2/CR3/NEF/ARW/RAF/RW2/ORF/PEF/... via flashraw)"
            );
            #[cfg(feature = "svg")]
            println!("      SVG  r--   Scalable Vector Graphics (SVG / SVGZ)");
            #[cfg(feature = "tga")]
            println!("      TGA  rw-   Truevision Targa");
            #[cfg(feature = "tiff")]
            println!("     TIFF  rw+   Tagged Image File Format (multi-page)");
            #[cfg(feature = "webp")]
            println!("     WEBP  rw+   Weppy Image Format (still & animated)");
        }
        Some("filter" | "filters") => {
            for f in [
                "Bartlett",
                "Blackman",
                "Bohman",
                "Box",
                "Catrom",
                "Cosine",
                "Cubic",
                "Gaussian",
                "Hamming",
                "Hann",
                "Hermite",
                "Jinc",
                "Kaiser",
                "Lagrange",
                "Lanczos",
                "Lanczos2",
                "Lanczos2Sharp",
                "LanczosRadius",
                "LanczosSharp",
                "Mitchell",
                "Parzen",
                "Point",
                "Quadratic",
                "Robidoux",
                "RobidouxSharp",
                "Sinc",
                "SincFast",
                "Spline",
                "Triangle",
                "Welch",
            ] {
                println!("{f}");
            }
        }
        Some("compose") => {
            for c in [
                "Over",
                "Src",
                "Dst",
                "SrcIn",
                "SrcOut",
                "SrcAtop",
                "DstOver",
                "DstIn",
                "DstOut",
                "DstAtop",
                "Xor",
                "Clear",
                "Multiply",
                "Screen",
                "Overlay",
                "Darken",
                "Lighten",
                "ColorDodge",
                "ColorBurn",
                "HardLight",
                "SoftLight",
                "Difference",
                "Exclusion",
                "Plus",
                "Minus",
                "Divide",
                "LinearDodge",
                "LinearBurn",
                "LinearLight",
                "VividLight",
                "PinLight",
                "Hue",
                "Saturation",
                "Color",
                "Luminosity",
                "OklchHue",
                "OklchSaturation",
                "OklchColor",
                "OklchLuminosity",
                "Dissolve",
                "CopyOpacity",
            ] {
                println!("{c}");
            }
        }
        Some("gravity") => {
            for g in [
                "NorthWest",
                "North",
                "NorthEast",
                "West",
                "Center",
                "East",
                "SouthWest",
                "South",
                "SouthEast",
            ] {
                println!("{g}");
            }
        }
        Some("intent") => {
            for i in ["Perceptual", "Relative", "Saturation", "Absolute"] {
                println!("{i}");
            }
        }
        Some("alpha") => {
            for a in [
                "On",
                "Off",
                "Opaque",
                "Transparent",
                "Set",
                "Remove",
                "Background",
                "Extract",
                "Copy",
                "Shape",
                "Negate",
                "Premultiply",
                "Unpremultiply",
            ] {
                println!("{a}");
            }
        }
        Some("resource" | "limit" | "limits") => {
            println!(
                "Resource limits (default: unlimited unless WM_LIMIT_* env or -limit is set):"
            );
            println!("  memory     (WM_LIMIT_MEMORY)    max buffer/stack bytes, e.g. 256MiB");
            println!("  width      (WM_LIMIT_WIDTH)     max image width in pixels, e.g. 8192");
            println!("  height     (WM_LIMIT_HEIGHT)    max image height in pixels, e.g. 8192");
            println!("  area       (WM_LIMIT_AREA)      max pixels per image, e.g. 32MP");
            println!("  file-size  (WM_LIMIT_FILE_SIZE) max input file/stdin bytes, e.g. 25MiB");
            println!("  frames     (WM_LIMIT_FRAMES)    max frames/pages/stack items, e.g. 100");
            println!("  time       (WM_LIMIT_TIME)      max wall-clock duration, e.g. 10s");
            println!("  thread     (WM_LIMIT_THREADS)   max Rayon worker threads, e.g. 4");
        }
        Some("smart-crop" | "smartcrop") => {
            for m in ["attention", "saliency", "entropy", "edge", "wolf-jolion"] {
                println!("{m}");
            }
        }
        Some("mask" | "mask-shape" | "shape") => {
            for s in [
                "circle",
                "ellipse",
                "squircle",
                "rounded:<radius>",
                "diamond",
                "triangle",
                "pentagon",
                "hexagon",
                "octagon",
                "polygon:<sides>",
                "star:<points>",
                "heart",
            ] {
                println!("{s}");
            }
        }
        Some("lut") => {
            println!("Adobe .cube 1D/3D LUT interpolation modes:");
            println!("  tetrahedral (default)");
            println!("  trilinear");
        }
        Some("pdf") => {
            println!("PDF export -define options:");
            println!("  pdf:page-size    fit (default), a3, a4, a5, letter, legal");
            println!("  pdf:orientation  auto (default), portrait, landscape");
            println!("  pdf:margin       page margin in PDF points (default: 0)");
            println!("  pdf:compression  auto (default), jpeg, rle, raw");
            println!("  pdf:title        PDF document title");
            println!("  pdf:author       PDF document author");
        }
        Some("dewarp") => {
            println!("Non-planar -dewarp modes:");
            println!("  auto     smart cascade (contour/fold/mesh with book textline fallback)");
            println!("  contour  curved paper silhouette + arc-length Coons patch");
            println!("  fold     sharp fold/crease detection + piecewise arc-length panels");
            println!(
                "  book     Wolf-Jolion text-line baseline tracing + 3D cubic/arc-length flatten"
            );
            println!(
                "  mesh     unified boundary + interior text-line regularized mesh (crumpled)"
            );
            println!(
                "Options: fit=paper|exact (default paper), bg=paper|uniform (or uniform-bg for colored book covers), size=WxH, aspect=auto|a4|letter|legal|W:H, interp=bicubic|bilinear|nearest, grid=4..128, margin=px, de-shadow, debug=overlay"
            );
        }
        Some("develop") => {
            println!("Photo Develop Core operators:");
            println!(
                "  -tone           exposure=-5..5, highlights=-100..100, shadows=-100..100, whites=-100..100, blacks=-100..100[, radius=px]"
            );
            println!("  -vibrance       amount=-100..100[, skin_protect=0..1]");
            println!("  -clarity        amount=-100..100[, radius=px]");
            println!("  -texture        amount=-100..100[, radius=px]");
            println!("  -dehaze         amount=-100..100[, radius=px]");
            println!(
                "  -white-balance  auto | temp=-100..100[, tint=-100..100] | kelvin=2000..12000 | point=X:Y[, radius=px][, strength=0..1]"
            );
            println!(
                "  -color-grade    shadows=H:S[:L], midtones=H:S[:L], highlights=H:S[:L][, balance=-100..100][, blending=0..100]"
            );
            println!(
                "  -curves         s-curve|strong-contrast|matte|faded or rgb|r|g|b|luma:x:y ..."
            );
            println!("  -hsl            8-band Hue/Saturation/Luminance mixer");
            println!("  -bw-mix         8-band hue-targeted black-and-white color mix");
            println!(
                "  -smart-sharpen  amount=0..5|0..500%, radius=0.1..50, mask=0..100[, threshold=0..1][, preview=mask]"
            );
            println!("  -high-pass      radius=0.1..200[, gain=0..5][, luma|rgb]");
            println!(
                "  -lens-distort   k1=-1..1[, k2=-1..1][, cx=0..1][, cy=0..1][, scale=0.25..4][, auto-crop|crop=fill|trim|none][, interp=bicubic|bilinear|nearest]"
            );
            println!(
                "  -vignette       amount=-100..100[, midpoint=0..100][, roundness=-100..100][, feather=0..100][, highlights=0..100][, style=highlight|color|paint]"
            );
            println!(
                "  -grain          amount=0..100[, size=0..100][, roughness=0..100][, monochrome|color][, seed=u32]"
            );
            println!(
                "  -halation       amount=0..100[, radius=0.5..200][, threshold=0..1|0..100%][, color=<color>]"
            );
            println!(
                "  -orton          amount=0..100[, radius=0.5..200][, brightness=-50..50][, contrast=0..100][, saturation=-100..100]"
            );
            println!(
                "  -exposure-fuse  Mertens Laplacian-pyramid exposure fusion (+exposure-fuse contrast=1,saturation=1,exposure=1,sigma=0.2,levels=auto)"
            );
            println!(
                "  -median-stack   temporal median/statistics stack (+median-stack median|mean|trimmed|sigma-clip|min|max[,trim=0.2][,sigma=2])"
            );
            println!(
                "  -focus-stack    Laplacian/gradient focus stacking (+focus-stack radius=3,smoothness=1.5,power=4,hard=false,levels=auto)"
            );
        }
        Some("hsl") => {
            println!("8-band HSL Color Mixer bands:");
            for b in ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"] {
                println!("  {b}");
            }
            println!("Syntax: band=H:S:L or band.<h|s|l>=V (range -100..=100)");
        }
        Some("bw-mix" | "bwmix") => {
            println!("B&W Color Mix presets:");
            for p in [
                "default",
                "red",
                "orange",
                "yellow",
                "green",
                "blue",
                "cyan",
                "infrared",
                "portrait",
                "landscape",
                "high-contrast",
            ] {
                println!("  {p}");
            }
            println!(
                "Overrides: band=-200..=200 (red, orange, yellow, green, aqua, blue, purple, magenta)"
            );
        }
        Some("curves") => {
            println!("Tone curve presets: s-curve, strong-contrast, matte, faded, linear");
            println!("Channels: rgb (master), r, g, b, luma");
            println!("Example: -curves 'rgb:0:15 64:52 192:210 255:245; b:0:20 255:235'");
        }
        Some("raw" | "flashraw") => {
            println!(
                "Camera RAW decode options (`-raw <k=v,...>`, `-raw-preview`, `-define raw:<k>=<v>`):"
            );
            println!(
                "  preview                   off (default), on|largest|full, smallest|thumbnail, or index"
            );
            println!(
                "  output                    rgb16 (default, 16-bit display sRGB), rgba8, linear-rgb,"
            );
            println!(
                "                            linear-rgb16, linear-rgb-f16, raw-u16, raw-f32, normalized, gpu-*"
            );
            println!(
                "  backend                   auto (default), cpu|scalar, simd|cpu-simd, gpu|webgpu"
            );
            println!("  allow-software-gpu        false (default) | true");
            println!("  threads                   auto (default) | N");
            println!("  region                    WxH+X+Y (sensor-buffer coordinates) | none");
            println!(
                "  tile                      <index> (independently decodable tile/strip) | none"
            );
            println!("  crop                      true (default) | false");
            println!(
                "  demosaic                  auto (default), ahd, edge-aware, bilinear, half-size, ppg, rcd"
            );
            println!(
                "  highlights                auto (default), clip, neutral, blend, reconstruct"
            );
            println!("  tone                      auto (default), standard, linear");
            println!("  white-balance (wb)        as-shot (default), auto, daylight");
            println!("  wb-multipliers (wb-mul)   R:G:B positive floats (e.g. 2.1:1.0:1.5) | none");
            println!("  noise-reduction (nr)      auto (default), off, low, medium, high");
            println!("  luma-nr / chroma-nr       0.0..=1.0 (default: 0.0)");
            println!("  chromatic-aberration (ca) false (default) | true");
            println!("  apply-opcodes (opcodes)   true (default) | false");
            println!("  lens-correction (lens)    off (default), camera, on");
            println!("  lens-distortion           true|false; lens-distortion-strength=0..=2");
            println!("  lens-ca                   true|false; lens-ca-strength=0..=2");
            println!("  lens-vignetting           true|false; lens-vignetting-strength=0..=2");
            println!("  lens-crop                 preserve (default), auto, expand");
            println!("  lens-resampling           bicubic (default), bilinear, lanczos3");
            println!("  lens-experimental         false (default) | true");
            println!(
                "  apply-gain-table-map      false (default) | true (linear-rgb / linear-rgb-f16)"
            );
            println!("  corruption-policy         recover (default), strict");
            println!("  exposure (ev)             -32.0..=32.0 EV (default: 0.0)");
            println!("  black-point / white-point linear units (default: 0.0 / 1.0)");
            println!("  preview-fallback          false (default) | true");
            println!(
                "  color-space               srgb (default), display-p3, adobe-rgb, prophoto, rec2020"
            );
            println!("  output-profile            <path.icc> | none");
            println!("  output-intent             perceptual, relative, saturation, absolute");
            println!("  black-point-compensation  false (default) | true (alias: bpc)");
            println!("  camera-profile (dcp)      embedded | <path.dcp> | none");
            println!("  max-samples / max-dimension / max-output-pixels / max-memory");
            println!(
                "  stats                     false (default) | true (print decode timings to stderr)"
            );
        }
        _ => {
            println!(
                "Available -list categories: format, filter, compose, gravity, intent, alpha, resource, smart-crop, mask-shape, lut, pdf, dewarp, develop, hsl, bw-mix, curves, raw"
            );
        }
    }
    std::process::exit(0);
}

fn print_help_and_exit(bin_name: &str) -> ! {
    print_help(bin_name);
    std::process::exit(0);
}

fn print_help(bin_name: &str) {
    println!("Version: {}", version_string());
    println!("Copyright: (C) 2024-2025 WonderMagick contributors");
    println!("License: {}", env!("CARGO_PKG_LICENSE"));
    // TODO: "Features:"
    // TODO: "Delegates (built-in):"
    println!("Usage: {bin_name} [options ...] file [options ...] file");
    println!();
    println!("Image Operators:");
    for arg in Arg::VARIANTS {
        let name: &'static str = arg.into();
        println!("  -{name:19} {}", arg.help_text());
    }
}

fn version_string() -> String {
    let cpu = CURRENT_PLATFORM.split('-').next().unwrap_or("unknown");
    let major = env!("CARGO_PKG_VERSION_MAJOR");
    let minor = env!("CARGO_PKG_VERSION_MINOR");
    let patch = env!("CARGO_PKG_VERSION_PATCH");
    let repo = env!("CARGO_PKG_REPOSITORY");

    format!("WonderMagick 6.{major}.{minor}-{patch} Q16 {cpu} 2050-01-01 {repo}")
}
