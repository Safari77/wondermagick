use std::{
    ffi::OsStr,
    io::{BufWriter, Seek, Write},
    path::Path,
};

use image::ImageFormat;

use crate::{
    arg_parsers::{FileFormat, Location},
    encoders::{
        self,
        common::{apply_bit_depth, optimize_pixel_format},
    },
    error::MagickError,
    image::Image,
    plan::Modifiers,
    wm_err, wm_try,
};

fn is_pdf_output(location: &Location, explicit: Option<FileFormat>) -> bool {
    matches!(explicit, Some(FileFormat::Pdf))
        || (explicit.is_none()
            && matches!(location, Location::Path(p) if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("pdf"))))
}

/// Returns `true` when the resolved output format can store multiple frames/pages in a single file
/// (GIF, WebP, TIFF, APNG, or PDF).
pub fn supports_multi_frame_output(
    first_image: &Image,
    location: &Location,
    explicit: Option<FileFormat>,
) -> bool {
    if is_pdf_output(location, explicit) {
        return true;
    }
    match explicit {
        Some(FileFormat::IgnoreFile)
        | Some(FileFormat::Jpeg2000)
        | Some(FileFormat::Svg)
        | Some(FileFormat::Raw) => false,
        Some(FileFormat::Apng) | Some(FileFormat::Pdf) => true,
        Some(FileFormat::Format(fmt)) => {
            matches!(fmt, ImageFormat::Gif | ImageFormat::WebP | ImageFormat::Tiff)
        }
        None => {
            if let Location::Path(path) = location
                && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("apng"))
            {
                return true;
            }
            match choose_encoding_format(first_image, location, None) {
                Ok(fmt) => matches!(fmt, ImageFormat::Gif | ImageFormat::WebP | ImageFormat::Tiff),
                Err(_) => false,
            }
        }
    }
}

/// Encodes a sequence of 2+ images into a single multi-frame/multi-page file (animated GIF,
/// APNG, animated WebP, or multi-page TIFF).
pub fn encode_sequence(
    images: &mut [Image],
    location: &Location,
    format: Option<FileFormat>,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    if images.is_empty() {
        return Err(wm_err!("no images to encode"));
    }
    if matches!(format, Some(FileFormat::IgnoreFile)) {
        return Ok(());
    }
    if is_pdf_output(location, format) {
        let (file, temp_path) = open_output_tempfile(location)?;
        let mut writer = BufWriter::new(file);
        encoders::pdf::encode_sequence(images, &mut writer, modifiers)?;
        return finalize_output_tempfile(writer, temp_path, location);
    }
    if images.len() == 1 {
        return encode(&mut images[0], location, format, modifiers);
    }

    let is_apng = matches!(format, Some(FileFormat::Apng))
        || (format.is_none()
            && matches!(location, Location::Path(p) if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("apng"))));

    let resolved = if is_apng {
        ImageFormat::Png
    } else {
        let explicit = match format {
            Some(FileFormat::Format(fmt)) => Some(fmt),
            _ => None,
        };
        choose_encoding_format(&images[0], location, explicit)?
    };

    // Strip metadata consistently across all frames when requested, restoring afterwards.
    struct SavedMetadata {
        exif: Option<Vec<u8>>,
        xmp: Option<Vec<u8>>,
        icc: Option<Vec<u8>>,
        cicp: Option<crate::cicp::Cicp>,
    }
    let mut saved: Vec<SavedMetadata> = Vec::with_capacity(images.len());
    for img in images.iter_mut() {
        let exif = if modifiers.strip.exif { std::mem::take(&mut img.exif) } else { None };
        let xmp = if modifiers.strip.xmp { std::mem::take(&mut img.xmp) } else { None };
        let icc = if modifiers.strip.icc { std::mem::take(&mut img.icc) } else { None };
        let cicp = if modifiers.strip.cicp { std::mem::take(&mut img.cicp) } else { None };
        saved.push(SavedMetadata { exif, xmp, icc, cicp });
    }

    let result = encode_sequence_inner(images, location, resolved, is_apng, modifiers);

    for (img, meta) in images.iter_mut().zip(saved) {
        if meta.exif.is_some() {
            img.exif = meta.exif;
        }
        if meta.xmp.is_some() {
            img.xmp = meta.xmp;
        }
        if meta.icc.is_some() {
            img.icc = meta.icc;
        }
        if meta.cicp.is_some() {
            img.cicp = meta.cicp;
        }
    }

    result
}

fn encode_sequence_inner(
    images: &[Image],
    location: &Location,
    format: ImageFormat,
    is_apng: bool,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    let (file, temp_path) = open_output_tempfile(location)?;
    let mut writer = BufWriter::new(file);

    match (format, is_apng) {
        #[cfg(feature = "gif")]
        (ImageFormat::Gif, _) => encoders::gif::encode_sequence(images, &mut writer, modifiers)?,
        #[cfg(feature = "png")]
        (ImageFormat::Png, true) => encoders::png::encode_apng(images, &mut writer, modifiers)?,
        #[cfg(feature = "webp")]
        (ImageFormat::WebP, _) => encoders::webp::encode_sequence(images, &mut writer, modifiers)?,
        #[cfg(feature = "tiff")]
        (ImageFormat::Tiff, _) => encoders::tiff::encode_sequence(images, &mut writer, modifiers)?,
        _ => {
            return Err(wm_err!(
                "format {:?} does not support multi-frame output in a single file",
                format
            ));
        }
    }

    finalize_output_tempfile(writer, temp_path, location)
}

pub fn encode(
    image: &mut Image,
    location: &Location,
    format: Option<FileFormat>,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    if is_pdf_output(location, format) {
        let (file, temp_path) = open_output_tempfile(location)?;
        let mut writer = BufWriter::new(file);
        encoders::pdf::encode(image, &mut writer, modifiers)?;
        return finalize_output_tempfile(writer, temp_path, location);
    }

    let format = match format {
        // no-op, return immediately
        Some(FileFormat::IgnoreFile) => return Ok(()),
        Some(FileFormat::Apng) => Some(ImageFormat::Png),
        Some(FileFormat::Pdf) => unreachable!("handled above"),
        Some(FileFormat::Jpeg2000) => {
            return Err(wm_err!("JPEG 2000 encoding is not supported (decoding only)"));
        }
        Some(FileFormat::Svg) => {
            return Err(wm_err!("SVG encoding is not supported (decoding only)"));
        }
        Some(FileFormat::Raw) => {
            return Err(wm_err!("RAW encoding is not supported (decoding only)"));
        }
        Some(FileFormat::Format(fmt)) => Some(fmt),
        None => None,
    };

    // This is a wrapper function that clears metadata if options like -strip are specified.
    //
    // Correctly stripping metadata when requested is a major privacy concern:
    // unstripped images may reveal the user's geographic location when phone cameras embed GPS coordinates.
    //
    // Therefore we do it here once and for all, without trusting any individual format handlers.
    let mut exif = None;
    let mut xmp = None;
    let mut icc = None;
    let mut cicp = None;
    if modifiers.strip.exif {
        exif = std::mem::take(&mut image.exif);
    }
    if modifiers.strip.xmp {
        xmp = std::mem::take(&mut image.xmp);
    }
    if modifiers.strip.icc {
        icc = std::mem::take(&mut image.icc);
    }
    if modifiers.strip.cicp {
        cicp = std::mem::take(&mut image.cicp);
    }

    // run the actual encoding function
    let result = encode_inner(image, location, format, modifiers);

    // restore the metadata to the image so that it could be used by subsequent operations like -auto-orient
    if exif.is_some() {
        image.exif = exif;
    }
    if xmp.is_some() {
        image.xmp = xmp;
    }
    if icc.is_some() {
        image.icc = icc;
    }
    if cicp.is_some() {
        image.cicp = cicp;
    }

    result
}

fn open_output_tempfile(
    location: &Location,
) -> Result<(std::fs::File, Option<tempfile::TempPath>), MagickError> {
    match location {
        // Safely write to a temporary file first, then atomically move it to the destination.
        Location::Path(path) => {
            let parent = match path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p,
                _ => Path::new("."),
            };
            let named_temp = tempfile::Builder::new()
                .tempfile_in(parent)
                .map_err(|error| wm_err!("unable to open image '{}': {error}", path.display()))?;
            let (file, temp_path) = named_temp.into_parts();
            Ok((file, Some(temp_path)))
        }
        // Some of the encoders require Seek, which Stdout doesn't implement.
        // We write to a temporary file and then print out the content at the end.
        Location::Stdio => Ok((wm_try!(tempfile::tempfile()), None)),
    }
}

fn finalize_output_tempfile(
    writer: BufWriter<std::fs::File>,
    temp_path: Option<tempfile::TempPath>,
    location: &Location,
) -> Result<(), MagickError> {
    match location {
        Location::Path(path) => {
            // Flush the buffers to write everything to disk.
            let file = wm_try!(writer.into_inner());
            wm_try!(file.sync_all());
            drop(file);

            if let Some(tp) = temp_path {
                tp.persist(path).map_err(|error| {
                    wm_err!("unable to persist image to '{}': {error}", path.display())
                })?;
            }
        }
        Location::Stdio => {
            // Copy from the temporary file to stdout while handling errors
            let mut file = wm_try!(writer.into_inner());
            wm_try!(file.seek(std::io::SeekFrom::Start(0)));
            let mut stdout = std::io::stdout().lock();
            wm_try!(std::io::copy(&mut file, &mut stdout));
            wm_try!(stdout.flush());
        }
    }
    Ok(())
}

fn encode_inner(
    image: &Image,
    location: &Location,
    format: Option<ImageFormat>,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    let format = choose_encoding_format(image, location, format)?;
    let (file, temp_path) = open_output_tempfile(location)?;

    // Wrap in BufWriter for performance
    let mut writer = BufWriter::new(file);

    match format {
        // TODO: dedicated encoders for all other formats that have quality settings
        #[cfg(feature = "png")]
        ImageFormat::Png => encoders::png::encode(image, &mut writer, modifiers)?,
        #[cfg(feature = "jpeg")]
        ImageFormat::Jpeg => encoders::jpeg::encode(image, &mut writer, modifiers)?,
        #[cfg(feature = "webp")]
        ImageFormat::WebP => encoders::webp::encode(image, &mut writer, modifiers)?,
        #[cfg(feature = "avif")]
        ImageFormat::Avif => encoders::avif::encode(image, &mut writer, modifiers)?,
        #[cfg(feature = "gif")]
        ImageFormat::Gif => encoders::gif::encode(image, &mut writer, modifiers)?,
        #[cfg(feature = "tiff")]
        ImageFormat::Tiff => encoders::tiff::encode(image, &mut writer, modifiers)?,
        // TODO: set the metadata generically on all the abstract formats.
        // Requires https://github.com/image-rs/image/pull/2554 or equivalent.
        _ => {
            let effective_depth = match format {
                ImageFormat::Bmp | ImageFormat::Qoi | ImageFormat::Ico | ImageFormat::Tga => {
                    Some(crate::arg_parsers::BitDepth::U8)
                }
                _ => modifiers.depth,
            };
            let depth_adjusted = apply_bit_depth(&image.pixels, effective_depth);
            wm_try!(optimize_pixel_format(&depth_adjusted).write_to(&mut writer, format))
        }
    }

    finalize_output_tempfile(writer, temp_path, location)
}

fn choose_encoding_format(
    image: &Image,
    location: &Location,
    explicitly_specified: Option<ImageFormat>,
) -> Result<ImageFormat, MagickError> {
    if let Some(format) = explicitly_specified {
        return Ok(format);
    }
    // if format was not explicitly specified, guess based on the output path
    if let Location::Path(path) = location {
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("apng")) {
            return Ok(ImageFormat::Png);
        }
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("svg") || e.eq_ignore_ascii_case("svgz"))
        {
            return Err(wm_err!("SVG encoding is not supported (decoding only)"));
        }
        if let Ok(format) = ImageFormat::from_path(path) {
            return Ok(format);
        }
    }
    // if that fails, use the input format (like ImageMagick)
    if let Some(format) = image.format {
        return Ok(format);
    }
    // otherwise error
    let extension = match location {
        // fallback to empty string matches imagemagick
        Location::Path(path) => Path::new(path).extension().unwrap_or(OsStr::new("")),
        Location::Stdio => OsStr::new(""),
    };
    Err(wm_err!(
        "no encode delegate for this image format `{}'",
        extension.to_ascii_uppercase().display()
    ))
}

#[cfg(all(test, feature = "jpeg"))]
mod tests {
    use super::*;

    use crate::image::InputProperties;
    use image::{DynamicImage, ExtendedColorType};

    fn image_with_metadata() -> Image {
        Image {
            format: Some(ImageFormat::Jpeg),
            exif: Some(vec![1, 2, 3]),
            xmp: Some(
                br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF></rdf:RDF></x:xmpmeta>"#.to_vec(),
            ),
            icc: Some(vec![4, 5, 6]),
            cicp: None,
            pixels: DynamicImage::new_luma8(2, 2),
            properties: InputProperties {
                filename: "input.jpg".into(),
                color_type: ExtendedColorType::L8,
            },
            animation: Default::default(),
        }
    }

    fn encode_and_decode(image: &mut Image, modifiers: &Modifiers) -> Image {
        let tmp_dir = tempfile::tempdir().unwrap();
        let location = Location::Path(tmp_dir.path().join("output.jpg"));

        encode(image, &location, Some(FileFormat::Format(ImageFormat::Jpeg)), modifiers).unwrap();

        crate::decode::decode(&location, Some(FileFormat::Format(ImageFormat::Jpeg))).unwrap()
    }

    #[test]
    fn strip_removes_all_metadata_from_output_and_restores_input() {
        let mut image = image_with_metadata();
        let original_exif = image.exif.clone();
        let original_xmp = image.xmp.clone();
        let original_icc = image.icc.clone();

        let decoded = encode_and_decode(&mut image, &Modifiers::default());
        assert_eq!(decoded.exif, original_exif);
        assert_eq!(decoded.xmp, original_xmp);
        assert_eq!(decoded.icc, original_icc);

        let mut modifiers = Modifiers::default();
        modifiers.strip.set_all(true);
        let stripped = encode_and_decode(&mut image, &modifiers);

        assert_eq!(stripped.exif, None);
        assert_eq!(stripped.xmp, None);
        assert_eq!(stripped.icc, None);

        assert_eq!(image.exif, original_exif);
        assert_eq!(image.xmp, original_xmp);
        assert_eq!(image.icc, original_icc);
    }

    fn make_color_frame(w: u32, h: u32, rgba: [u8; 4], delay_ms: u32) -> Image {
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(w, h, image::Rgba(rgba))),
            properties: InputProperties {
                filename: "frame.png".into(),
                color_type: ExtendedColorType::Rgba8,
            },
            animation: crate::image::FrameMeta { delay_ms, loop_count: Some(0) },
        }
    }

    #[test]
    fn roundtrip_animated_gif_apng_webp_and_multipage_tiff() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let mods = Modifiers { delay_ms: Some(120), loop_count: Some(2), ..Modifiers::default() };

        let make_frames = || {
            vec![
                make_color_frame(8, 8, [255, 0, 0, 255], 120),
                make_color_frame(8, 8, [0, 255, 0, 255], 180),
                make_color_frame(8, 8, [0, 0, 255, 255], 240),
            ]
        };

        // 1. Animated GIF
        #[cfg(feature = "gif")]
        {
            let loc = Location::Path(tmp_dir.path().join("anim.gif"));
            let mut frames = make_frames();
            encode_sequence(&mut frames, &loc, Some(FileFormat::Format(ImageFormat::Gif)), &mods)
                .unwrap();
            let decoded = crate::decode::decode_all(
                &loc,
                None,
                None,
                crate::decode::DecodeOptions::default(),
                &crate::arg_parsers::ResourceLimits::default(),
                std::time::Instant::now(),
            )
            .unwrap()
            .frames;
            assert_eq!(decoded.len(), 3, "GIF should decode 3 frames");
            assert_eq!(decoded[0].pixels.to_rgba8().get_pixel(0, 0).0[0], 255);
            assert_eq!(decoded[1].pixels.to_rgba8().get_pixel(0, 0).0[1], 255);
            assert_eq!(decoded[2].pixels.to_rgba8().get_pixel(0, 0).0[2], 255);
        }

        // 2. Animated PNG (APNG)
        #[cfg(feature = "png")]
        {
            let loc = Location::Path(tmp_dir.path().join("anim.apng"));
            let mut frames = make_frames();
            encode_sequence(&mut frames, &loc, Some(FileFormat::Apng), &mods).unwrap();
            let decoded = crate::decode::decode_all(
                &loc,
                None,
                None,
                crate::decode::DecodeOptions::default(),
                &crate::arg_parsers::ResourceLimits::default(),
                std::time::Instant::now(),
            )
            .unwrap()
            .frames;
            assert_eq!(decoded.len(), 3, "APNG should decode 3 frames");
            assert_eq!(decoded[0].pixels.to_rgba8().get_pixel(0, 0).0, [255, 0, 0, 255]);
            assert_eq!(decoded[1].pixels.to_rgba8().get_pixel(0, 0).0, [0, 255, 0, 255]);
            assert_eq!(decoded[2].pixels.to_rgba8().get_pixel(0, 0).0, [0, 0, 255, 255]);
            assert_eq!(decoded[0].animation.delay_ms, 120);
            assert_eq!(decoded[1].animation.delay_ms, 180);
            assert_eq!(decoded[2].animation.delay_ms, 240);
        }

        // 3. Animated WebP
        #[cfg(feature = "webp")]
        {
            let loc = Location::Path(tmp_dir.path().join("anim.webp"));
            let mut frames = make_frames();
            let mut lossless_mods = mods.clone();
            lossless_mods.quality = Some(100.0);
            encode_sequence(
                &mut frames,
                &loc,
                Some(FileFormat::Format(ImageFormat::WebP)),
                &lossless_mods,
            )
            .unwrap();
            let decoded = crate::decode::decode_all(
                &loc,
                None,
                None,
                crate::decode::DecodeOptions::default(),
                &crate::arg_parsers::ResourceLimits::default(),
                std::time::Instant::now(),
            )
            .unwrap()
            .frames;
            assert_eq!(decoded.len(), 3, "Animated WebP should decode 3 frames");
            assert_eq!(decoded[0].pixels.to_rgba8().get_pixel(0, 0).0, [255, 0, 0, 255]);
            assert_eq!(decoded[1].pixels.to_rgba8().get_pixel(0, 0).0, [0, 255, 0, 255]);
            assert_eq!(decoded[2].pixels.to_rgba8().get_pixel(0, 0).0, [0, 0, 255, 255]);
        }

        // 4. Multi-page TIFF (including differing page sizes)
        #[cfg(feature = "tiff")]
        {
            let loc = Location::Path(tmp_dir.path().join("pages.tiff"));
            let mut pages = vec![
                make_color_frame(8, 8, [255, 0, 0, 255], 100),
                make_color_frame(12, 6, [0, 255, 0, 255], 100),
                make_color_frame(4, 10, [0, 0, 255, 255], 100),
            ];
            encode_sequence(&mut pages, &loc, Some(FileFormat::Format(ImageFormat::Tiff)), &mods)
                .unwrap();
            let decoded = crate::decode::decode_all(
                &loc,
                None,
                None,
                crate::decode::DecodeOptions::default(),
                &crate::arg_parsers::ResourceLimits::default(),
                std::time::Instant::now(),
            )
            .unwrap()
            .frames;
            assert_eq!(decoded.len(), 3, "Multi-page TIFF should decode 3 pages");
            assert_eq!((decoded[0].pixels.width(), decoded[0].pixels.height()), (8, 8));
            assert_eq!((decoded[1].pixels.width(), decoded[1].pixels.height()), (12, 6));
            assert_eq!((decoded[2].pixels.width(), decoded[2].pixels.height()), (4, 10));
            assert_eq!(decoded[0].pixels.to_rgba8().get_pixel(0, 0).0, [255, 0, 0, 255]);
            assert_eq!(decoded[1].pixels.to_rgba8().get_pixel(0, 0).0, [0, 255, 0, 255]);
            assert_eq!(decoded[2].pixels.to_rgba8().get_pixel(0, 0).0, [0, 0, 255, 255]);
        }
    }
}
