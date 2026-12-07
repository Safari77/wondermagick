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
        _ => {
            println!(
                "Available -list categories: format, filter, compose, gravity, intent, alpha, resource, smart-crop, mask-shape, lut, pdf, dewarp"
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
