use std::fs;
use std::process::Command;

// The individual tests may be expected in parallel but we are not prepared for ensuring they do
// not accidentally attempt to write the same files (and then test the files with contradictory
// expectations, finding the content the other test has written).
static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn test_convert_png_to_jpg_succeeds() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let output_path = format!("{}/resized.jpg", tmp_dir);
    let _ = fs::remove_file(&output_path);

    let result = Command::new(binary)
        .args(&["./tests/sample.png", &output_path])
        .output()
        .expect("convert did not exit successfully");

    assert!(result.status.success());
    assert!(std::path::Path::new(&output_path).exists());
}

#[test]
fn test_resize_identify_succeeds() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let output_path = format!("{}/resized.png", tmp_dir);
    let _ = fs::remove_file(&output_path);

    let convert = Command::new(binary)
        .args(&["./tests/sample.png", "-resize", "5x5", &output_path])
        .output()
        .expect("convert did not exit successfully");

    assert!(convert.status.success());
    assert!(std::path::Path::new(&output_path).exists());

    let identify = Command::new(binary)
        .args(&[&output_path, "-identify", &output_path])
        .output()
        .expect("convert did not exit successfully");

    assert!(identify.status.success());
    assert!(String::from_utf8(identify.stdout).unwrap().contains("5x5"));
}

#[test]
fn test_identify_reports_current_color_type() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let identify = Command::new(binary)
        .args(["./tests/sample.png", "-monochrome", "default", "-identify", "null:"])
        .output()
        .expect("convert did not exit successfully");

    assert!(identify.status.success());
    assert!(String::from_utf8(identify.stdout).unwrap().contains("Gray"));
}

#[test]
fn combine_succeeds() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let output_path = format!("{}/stacked.png", tmp_dir);
    let _ = fs::remove_file(&output_path);

    let convert = Command::new(binary)
        .args(&[
            "./tests/sample.png",
            // Make sure this can not be compressed to grayscale in the output write.
            "-negate",
            "./tests/sample.png",
            "./tests/sample.png",
            "-combine",
            &output_path,
        ])
        .output()
        .expect("convert did not exit successfully");

    assert!(convert.status.success());
    assert!(std::path::Path::new(&output_path).exists());

    let identify = Command::new(binary)
        .args(&[&output_path, "-identify", &output_path])
        .output()
        .expect("convert did not exit successfully");

    assert!(identify.status.success());

    assert!(String::from_utf8(identify.stdout).unwrap().contains("sRGB"));
}

#[test]
fn test_write_as_intermediate() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");

    let output_path = format!("{}/resized.jpg", tmp_dir);
    let copy_path = format!("{}/copy.png", tmp_dir);
    let _ = fs::remove_file(&output_path);
    let _ = fs::remove_file(&copy_path);

    let write = Command::new(binary)
        .args(&["./tests/sample.png", "-write", &copy_path, "-resize", "50%x50%", &output_path])
        .output()
        .expect("convert did not exit successfully");

    assert!(write.status.success());
    assert!(std::path::Path::new(&output_path).exists());
    assert!(std::path::Path::new(&copy_path).exists());

    let copy_img = image::open(&copy_path).unwrap();
    let output_img = image::open(&output_path).unwrap();

    use image::GenericImageView as _;
    assert_ne!(
        copy_img.dimensions(),
        output_img.dimensions(),
        "Intermediate write should have twice the dimensions of the final output",
    );
}

#[test]
fn test_write_uses_current_modifiers() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");

    let default_path = format!("{}/default_quality.jpg", tmp_dir);
    let written_path = format!("{}/write_before_quality.jpg", tmp_dir);
    let final_path = format!("{}/final_quality.jpg", tmp_dir);
    let _ = fs::remove_file(&default_path);
    let _ = fs::remove_file(&written_path);
    let _ = fs::remove_file(&final_path);

    let default = Command::new(binary)
        .args(["./tests/sample.png", &default_path])
        .output()
        .expect("convert did not exit successfully");
    assert!(default.status.success());

    let write = Command::new(binary)
        .args(["./tests/sample.png", "-write", &written_path, "-quality", "100", &final_path])
        .output()
        .expect("convert did not exit successfully");
    assert!(write.status.success());

    let default_bytes = fs::read(default_path).unwrap();
    let written_bytes = fs::read(written_path).unwrap();
    let final_bytes = fs::read(final_path).unwrap();

    assert_eq!(
        written_bytes, default_bytes,
        "-write should encode with modifiers active at the -write argument"
    );
    assert_ne!(
        final_bytes, default_bytes,
        "final output should still use the later -quality modifier"
    );
}

#[test]
fn combine_upgrades_to_rgba() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let output_path = format!("{}/stacked.png", tmp_dir);
    let _ = fs::remove_file(&output_path);

    let convert = Command::new(binary)
        .args(&[
            "./tests/sample.png",
            // Make sure this can not be compressed to grayscale in the output write.
            "-negate",
            "./tests/sample.png",
            "./tests/sample.png",
            "./tests/sample.png",
            "-combine",
            &output_path,
        ])
        .output()
        .expect("convert did not exit successfully");

    assert!(convert.status.success());
    assert!(std::path::Path::new(&output_path).exists());

    let identify = Command::new(binary)
        .args(&[&output_path, "-identify", &output_path])
        .output()
        .expect("convert did not exit successfully");

    assert!(identify.status.success());

    assert!(String::from_utf8(identify.stdout).unwrap().contains("sRGB"));
}

#[test]
fn combine_as_gray() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let output_path = format!("{}/stacked.png", tmp_dir);
    let _ = fs::remove_file(&output_path);

    let convert = Command::new(binary)
        .args(&["./tests/sample.png", "-colorspace", "gray", "-combine", &output_path])
        .output()
        .expect("convert did not exit successfully");

    assert!(convert.status.success());
    assert!(std::path::Path::new(&output_path).exists());

    let identify = Command::new(binary)
        .args(&[&output_path, "-identify", &output_path])
        .output()
        .expect("convert did not exit successfully");

    assert!(identify.status.success());

    assert!(String::from_utf8(identify.stdout).unwrap().contains("Gray"));
}

#[test]
fn combine_as_gray_upgrades() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let output_path = format!("{}/stacked.png", tmp_dir);
    let _ = fs::remove_file(&output_path);

    let convert = Command::new(binary)
        .args(&[
            "./tests/sample.png",
            "-colorspace",
            "gray",
            "-negate",
            "./tests/sample.png",
            "./tests/sample.png",
            "-combine",
            &output_path,
        ])
        .output()
        .expect("convert did not exit successfully");

    assert!(convert.status.success());
    assert!(std::path::Path::new(&output_path).exists());

    let identify = Command::new(binary)
        .args(&[&output_path, "-identify", &output_path])
        .output()
        .expect("convert did not exit successfully");

    assert!(identify.status.success());

    // Even though we requested colorspace, by exceeding the channel count we forced combined to
    // upgrade us to an sRGB color model. Had we four we'd also get an alpha channel.
    assert!(String::from_utf8(identify.stdout).unwrap().contains("sRGB"));
}

#[test]
fn combine_plus_works() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let output_path = format!("{}/stacked.png", tmp_dir);
    let _ = fs::remove_file(&output_path);

    let convert = Command::new(binary)
        .args(&[
            "./tests/sample.png",
            "-negate",
            "./tests/sample.png",
            "./tests/sample.png",
            "+combine",
            "srgb",
            &output_path,
        ])
        .output()
        .expect("convert did not exit successfully");

    assert!(convert.status.success());
    assert!(std::path::Path::new(&output_path).exists());

    let identify = Command::new(binary)
        .args(&[&output_path, "-identify", &output_path])
        .output()
        .expect("convert did not exit successfully");

    assert!(identify.status.success());

    // Even though we requested colorspace, by exceeding the channel count we forced combined to
    // upgrade us to an sRGB color model. Had we four we'd also get an alpha channel.
    assert!(String::from_utf8(identify.stdout).unwrap().contains("sRGB"));
}

// Note: this diverges from imagemagick. The documentation says that `+combine <colorspace>`
// precisely controls the output channel list but it does not detail how additional input images
// are actually merged into the output image when doing so. And the observable changes are just
// confusing and vaguely looks like corruption. See `Args::Combine` in `src/plan.rs`.
#[test]
fn combine_plus_is_precise() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let output_path = format!("{}/stacked.png", tmp_dir);
    let _ = fs::remove_file(&output_path);

    let convert = Command::new(binary)
        .args(&["./tests/sample.png", "./tests/sample.png", "+combine", "gray", &output_path])
        .output()
        .expect("convert did not exit successfully");

    assert!(!convert.status.success());
}

#[test]
fn test_tone_and_color_controls_pipeline() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let output_path = format!("{}/tone_out.png", tmp_dir);
    let _ = fs::remove_file(&output_path);

    let convert = Command::new(binary)
        .args([
            "./tests/sample.png",
            "-brightness-contrast",
            "5x10%",
            "-gamma",
            "1.2",
            "+gamma",
            "1.1",
            "-level",
            "2%,98%,1.05",
            "+level",
            "1%,99%",
            "-auto-level",
            "-auto-gamma",
            "-sigmoidal-contrast",
            "3x50%",
            "+sigmoidal-contrast",
            "2x50%",
            "-modulate",
            "105,110,102",
            "-modulate",
            "100,105,100,oklch",
            "-clahe",
            "default",
            &output_path,
        ])
        .output()
        .expect("convert did not execute");

    assert!(convert.status.success(), "stderr: {}", String::from_utf8_lossy(&convert.stderr));
    assert!(std::path::Path::new(&output_path).exists());
}

#[test]
fn test_icc_profile_conversion_and_strip() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let p3_path = format!("{}/p3_tagged.png", tmp_dir);
    let srgb_path = format!("{}/srgb_converted.png", tmp_dir);
    let stripped_path = format!("{}/srgb_stripped.png", tmp_dir);
    for p in [&p3_path, &srgb_path, &stripped_path] {
        let _ = fs::remove_file(p);
    }

    // Step 1: assign Display P3 profile and save
    let tag_p3 = Command::new(binary)
        .args(["./tests/sample.png", "-profile", "display-p3", &p3_path])
        .output()
        .expect("assign profile failed to execute");
    assert!(tag_p3.status.success(), "stderr: {}", String::from_utf8_lossy(&tag_p3.stderr));

    // Step 2: convert Display P3 -> sRGB using relative colorimetric intent
    let convert_srgb = Command::new(binary)
        .args([&p3_path, "-intent", "relative", "-profile", "srgb", &srgb_path])
        .output()
        .expect("convert profile failed to execute");
    assert!(
        convert_srgb.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&convert_srgb.stderr)
    );

    // Step 3: convert to sRGB and strip ICC profile via +profile
    let strip_icc = Command::new(binary)
        .args([&p3_path, "-profile", "srgb", "+profile", "icc", &stripped_path])
        .output()
        .expect("strip profile failed to execute");
    assert!(strip_icc.status.success(), "stderr: {}", String::from_utf8_lossy(&strip_icc.stderr));

    // Verify all outputs are valid readable PNGs and that the stripped file has no ICC chunk.
    assert!(fs::metadata(&p3_path).unwrap().len() > 0);
    assert!(fs::metadata(&srgb_path).unwrap().len() > 0);
    assert!(fs::metadata(&stripped_path).unwrap().len() > 0);
    let stripped_bytes = fs::read(&stripped_path).unwrap();
    assert!(
        !stripped_bytes.windows(4).any(|w| w == b"iCCP"),
        "expected +profile icc to remove PNG iCCP chunk"
    );
    let srgb_bytes = fs::read(&srgb_path).unwrap();
    assert!(
        srgb_bytes.windows(4).any(|w| w == b"iCCP"),
        "expected -profile srgb to embed PNG iCCP chunk"
    );
}

#[test]
fn test_composite_blend_flatten_and_watermark_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let comp_path = format!("{}/composite_out.png", tmp_dir);
    let flat_path = format!("{}/flatten_out.png", tmp_dir);
    let wm_path = format!("{}/watermark_out.png", tmp_dir);
    for p in [&comp_path, &flat_path, &wm_path] {
        let _ = fs::remove_file(p);
    }

    // Composite a generated canvas overlay onto sample.png using multiply + gravity + geometry + dissolve
    let comp = Command::new(binary)
        .args([
            "./tests/sample.png",
            "canvas:size:20x20,solid,#ff0000",
            "-gravity",
            "southeast",
            "-geometry",
            "16x16+4+4",
            "-compose",
            "multiply",
            "-dissolve",
            "50%",
            "-composite",
            &comp_path,
        ])
        .output()
        .expect("composite command failed to execute");
    assert!(comp.status.success(), "stderr: {}", String::from_utf8_lossy(&comp.stderr));
    assert!(std::path::Path::new(&comp_path).exists());

    // Flatten two canvases over a white background
    let flat = Command::new(binary)
        .args([
            "canvas:size:32x32,solid,#0000ff80",
            "canvas:size:16x16,solid,#00ff00ff",
            "-background",
            "white",
            "-flatten",
            &flat_path,
        ])
        .output()
        .expect("flatten command failed to execute");
    assert!(flat.status.success(), "stderr: {}", String::from_utf8_lossy(&flat.stderr));
    assert!(std::path::Path::new(&flat_path).exists());

    // Tiled angled watermark
    let wm = Command::new(binary)
        .args([
            "canvas:size:96x96,solid,#222222",
            "canvas:size:24x12,solid,#ffffff",
            "-watermark",
            "35%,scale=25%,angle=-25,tile,spacing=16",
            &wm_path,
        ])
        .output()
        .expect("watermark command failed to execute");
    assert!(wm.status.success(), "stderr: {}", String::from_utf8_lossy(&wm.stderr));
    assert!(std::path::Path::new(&wm_path).exists());
}

#[test]
fn test_rotate_transpose_transverse_and_deskew_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let rot_path = format!("{}/rotated_out.png", tmp_dir);
    let deskew_path = format!("{}/deskewed_out.png", tmp_dir);
    for p in [&rot_path, &deskew_path] {
        let _ = fs::remove_file(p);
    }

    let rot = Command::new(binary)
        .args([
            "./tests/sample.png",
            "-background",
            "transparent",
            "-rotate",
            "30",
            "-transpose",
            "-transverse",
            &rot_path,
        ])
        .output()
        .expect("rotate command failed to execute");
    assert!(rot.status.success(), "stderr: {}", String::from_utf8_lossy(&rot.stderr));
    assert!(std::path::Path::new(&rot_path).exists());

    let deskew = Command::new(binary)
        .args([
            "./tests/sample.png",
            "-background",
            "white",
            "-rotate",
            "5",
            "-deskew",
            "40%",
            &deskew_path,
        ])
        .output()
        .expect("deskew command failed to execute");
    assert!(deskew.status.success(), "stderr: {}", String::from_utf8_lossy(&deskew.stderr));
    assert!(std::path::Path::new(&deskew_path).exists());
}

#[test]
fn test_framing_padding_shave_splice_and_trim_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let padded_path = format!("{}/framed_padded.png", tmp_dir);
    let trimmed_path = format!("{}/framed_trimmed.png", tmp_dir);
    for p in [&padded_path, &trimmed_path] {
        let _ = fs::remove_file(p);
    }

    // Canonical e-commerce thumbnail framing + border + splice + shave
    let pad = Command::new(binary)
        .args([
            "canvas:size:20x10,solid,#336699",
            "-gravity",
            "center",
            "-background",
            "white",
            "-extent",
            "40x30",
            "-bordercolor",
            "white",
            "-border",
            "5x5",
            "-gravity",
            "south",
            "-splice",
            "0x10",
            "-shave",
            "2x2",
            "-identify",
            &padded_path,
        ])
        .output()
        .expect("framing command failed to execute");
    assert!(pad.status.success(), "stderr: {}", String::from_utf8_lossy(&pad.stderr));
    // 40x30 + 5x5 border (50x40) + 0x10 splice (50x50) - 2x2 shave (46x46)
    let id_out = String::from_utf8_lossy(&pad.stdout);
    assert!(id_out.contains("46x46"), "expected 46x46 after framing ops, got: {id_out}");

    // Auto-trim back down to the original 20x10 blue rectangle
    let trim = Command::new(binary)
        .args([&padded_path, "-fuzz", "2%", "-trim", "-identify", &trimmed_path])
        .output()
        .expect("trim command failed to execute");
    assert!(trim.status.success(), "stderr: {}", String::from_utf8_lossy(&trim.stderr));
    let trim_out = String::from_utf8_lossy(&trim.stdout);
    assert!(trim_out.contains("20x10"), "expected 20x10 after -trim, got: {trim_out}");
}

#[test]
fn test_alpha_transparent_and_opaque_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let mask_path = format!("{}/alpha_mask.png", tmp_dir);
    let jpg_path = format!("{}/alpha_removed.jpg", tmp_dir);
    let opaque_path = format!("{}/opaque_replaced.png", tmp_dir);
    for p in [&mask_path, &jpg_path, &opaque_path] {
        let _ = fs::remove_file(p);
    }

    // Make white border transparent, extract alpha mask
    let mask = Command::new(binary)
        .args([
            "canvas:size:16x16,solid,#ff0000",
            "-bordercolor",
            "white",
            "-border",
            "4",
            "-fuzz",
            "5%",
            "-transparent",
            "white",
            "-alpha",
            "extract",
            "-identify",
            &mask_path,
        ])
        .output()
        .expect("alpha extract failed to execute");
    assert!(mask.status.success(), "stderr: {}", String::from_utf8_lossy(&mask.stderr));
    let mask_out = String::from_utf8_lossy(&mask.stdout);
    assert!(
        mask_out.contains("Gray"),
        "expected grayscale mask from -alpha extract, got: {mask_out}"
    );

    // Remove alpha onto white background and export JPEG
    let rm = Command::new(binary)
        .args([
            "canvas:size:16x16,solid,#ff000080",
            "-background",
            "white",
            "-alpha",
            "remove",
            &jpg_path,
        ])
        .output()
        .expect("alpha remove failed to execute");
    assert!(rm.status.success(), "stderr: {}", String::from_utf8_lossy(&rm.stderr));
    assert!(std::path::Path::new(&jpg_path).exists());

    // Fuzzy color replacement with -fill + -opaque
    let op = Command::new(binary)
        .args([
            "canvas:size:16x16,solid,#fefefe",
            "-fuzz",
            "5%",
            "-fill",
            "blue",
            "-opaque",
            "white",
            &opaque_path,
        ])
        .output()
        .expect("opaque replacement failed to execute");
    assert!(op.status.success(), "stderr: {}", String::from_utf8_lossy(&op.stderr));
    assert!(std::path::Path::new(&opaque_path).exists());
}

#[test]
fn test_animated_multipage_and_frame_selection_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let gif_path = format!("{}/anim_out.gif", tmp_dir);
    let apng_path = format!("{}/anim_out.apng", tmp_dir);
    let webp_path = format!("{}/anim_out.webp", tmp_dir);
    let tiff_path = format!("{}/multipage_out.tiff", tmp_dir);
    let frame1_path = format!("{}/extracted_frame1.png", tmp_dir);
    let split_base = format!("{}/split_out.gif", tmp_dir);
    let split1 = format!("{}/split_out-1.gif", tmp_dir);
    let split2 = format!("{}/split_out-2.gif", tmp_dir);
    for p in [&gif_path, &apng_path, &webp_path, &tiff_path, &frame1_path, &split1, &split2] {
        let _ = fs::remove_file(p);
    }

    // Create 3-frame animated GIF with -delay and -loop
    let mk_gif = Command::new(binary)
        .args([
            "-delay",
            "15",
            "-loop",
            "0",
            "canvas:size:16x16,solid,#ff0000",
            "canvas:size:16x16,solid,#00ff00",
            "canvas:size:16x16,solid,#0000ff",
            "-coalesce",
            &gif_path,
        ])
        .output()
        .expect("gif build failed");
    assert!(mk_gif.status.success(), "stderr: {}", String::from_utf8_lossy(&mk_gif.stderr));

    // Convert animated GIF -> APNG and Animated WebP with -layers optimize
    let to_apng = Command::new(binary)
        .args([&gif_path, "-layers", "coalesce", &apng_path])
        .output()
        .expect("apng conversion failed");
    assert!(to_apng.status.success(), "stderr: {}", String::from_utf8_lossy(&to_apng.stderr));

    let to_webp = Command::new(binary)
        .args([&gif_path, "-quality", "100", &webp_path])
        .output()
        .expect("webp conversion failed");
    assert!(to_webp.status.success(), "stderr: {}", String::from_utf8_lossy(&to_webp.stderr));

    // Build 3-page TIFF with differing page sizes and select page [1] and [-1]
    let mk_tiff = Command::new(binary)
        .args([
            "canvas:size:16x16,solid,#ff0000",
            "canvas:size:24x12,solid,#00ff00",
            "canvas:size:10x20,solid,#0000ff",
            &tiff_path,
        ])
        .output()
        .expect("tiff build failed");
    assert!(mk_tiff.status.success(), "stderr: {}", String::from_utf8_lossy(&mk_tiff.stderr));

    let sel_page = Command::new(binary)
        .args([&format!("{tiff_path}[1]"), "-identify", &frame1_path])
        .output()
        .expect("tiff page select failed");
    assert!(sel_page.status.success(), "stderr: {}", String::from_utf8_lossy(&sel_page.stderr));
    let id_out = String::from_utf8_lossy(&sel_page.stdout);
    assert!(id_out.contains("24x12"), "expected page 1 dimensions 24x12, got: {id_out}");

    // Test +adjoin splits a frame range [0-1] into numbered GIF files
    let split = Command::new(binary)
        .args([&format!("{gif_path}[0-1]"), "+adjoin", &split_base])
        .output()
        .expect("+adjoin split failed");
    assert!(split.status.success(), "stderr: {}", String::from_utf8_lossy(&split.stderr));
    assert!(std::path::Path::new(&split1).exists());
    assert!(std::path::Path::new(&split2).exists());
}

#[test]
fn test_encoder_controls_and_list_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let prog_jpg = format!("{}/progressive_444.jpg", tmp_dir);
    let png16 = format!("{}/depth16_phys.png", tmp_dir);
    let webp_out = format!("{}/tuned.webp", tmp_dir);
    let avif_out = format!("{}/tuned.avif", tmp_dir);
    let gif_out = format!("{}/tuned.gif", tmp_dir);
    for p in [&prog_jpg, &png16, &webp_out, &avif_out, &gif_out] {
        let _ = fs::remove_file(p);
    }

    // 1. Progressive JPEG + 4:4:4 sampling + Huffman optimize + 300 DPI
    let jpg = Command::new(binary)
        .args([
            "./tests/sample.png",
            "-interlace",
            "Plane",
            "-sampling-factor",
            "4:4:4",
            "-density",
            "300",
            "-units",
            "PixelsPerInch",
            "-define",
            "jpeg:optimize-coding=true",
            "-quality",
            "85",
            &prog_jpg,
        ])
        .output()
        .expect("progressive jpeg failed");
    assert!(jpg.status.success(), "stderr: {}", String::from_utf8_lossy(&jpg.stderr));
    let jpg_bytes = fs::read(&prog_jpg).unwrap();
    // SOF2 marker (0xFF 0xC2) proves progressive JPEG encoding.
    assert!(
        jpg_bytes.windows(2).any(|w| w == [0xFF, 0xC2]),
        "expected progressive JPEG SOF2 marker (0xFF 0xC2)"
    );

    // 2. Explicit 16-bit PNG + pHYs density chunk + compression defines
    let png = Command::new(binary)
        .args([
            "./tests/sample.png",
            "-depth",
            "16",
            "-density",
            "300x300",
            "-units",
            "PixelsPerInch",
            "-define",
            "png:compression-level=9",
            "-define",
            "png:compression-filter=paeth",
            &png16,
        ])
        .output()
        .expect("16-bit png failed");
    assert!(png.status.success(), "stderr: {}", String::from_utf8_lossy(&png.stderr));
    let png_bytes = fs::read(&png16).unwrap();
    // PNG IHDR bit depth is at byte offset 24 (8 sig + 4 len + 4 "IHDR" + 4 w + 4 h).
    assert_eq!(png_bytes[24], 16, "expected 16-bit PNG IHDR bit depth");
    assert!(png_bytes.windows(4).any(|w| w == b"pHYs"), "expected PNG pHYs density chunk");

    // 3. WebP tuned with -define knobs (lossless, method, sharp-yuv, preset)
    let webp = Command::new(binary)
        .args([
            "./tests/sample.png",
            "-define",
            "webp:lossless=true",
            "-define",
            "webp:method=4",
            "-define",
            "webp:preset=picture",
            "-define",
            "webp:exact=true",
            &webp_out,
        ])
        .output()
        .expect("tuned webp failed");
    assert!(webp.status.success(), "stderr: {}", String::from_utf8_lossy(&webp.stderr));
    assert!(fs::metadata(&webp_out).unwrap().len() > 0);

    // 4. AVIF tuned with -define avif:speed + avif:colorspace + avif:threads
    let avif = Command::new(binary)
        .args([
            "canvas:size:16x16,solid,#3388cc",
            "-quality",
            "70",
            "-define",
            "avif:speed=10",
            "-define",
            "avif:colorspace=srgb",
            "-define",
            "avif:threads=2",
            &avif_out,
        ])
        .output()
        .expect("tuned avif failed");
    assert!(avif.status.success(), "stderr: {}", String::from_utf8_lossy(&avif.stderr));
    assert!(fs::metadata(&avif_out).unwrap().len() > 0);

    // 5. GIF tuned with -define gif:speed
    let gif = Command::new(binary)
        .args(["./tests/sample.png", "-define", "gif:speed=5", &gif_out])
        .output()
        .expect("tuned gif failed");
    assert!(gif.status.success(), "stderr: {}", String::from_utf8_lossy(&gif.stderr));
    assert!(fs::metadata(&gif_out).unwrap().len() > 0);

    // 6. -list format reports JP2, APNG, AVIF, WEBP, etc.
    let list = Command::new(binary).args(["-list", "format"]).output().expect("-list failed");
    assert!(list.status.success());
    let list_out = String::from_utf8_lossy(&list.stdout);
    assert!(list_out.contains("JP2") && list_out.contains("APNG") && list_out.contains("WEBP"));
}

#[test]
fn test_stitching_tiling_and_parenthesis_stack_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let tmp_dir = env!("CARGO_TARGET_TMPDIR");
    let side_by_side = format!("{}/side_by_side.png", tmp_dir);
    let montaged = format!("{}/tile_montage.png", tmp_dir);
    let swapped = format!("{}/swapped_append.png", tmp_dir);
    for p in [&side_by_side, &montaged, &swapped] {
        let _ = fs::remove_file(p);
    }

    // 1. Parenthesis sub-stack: clone parent, negate inside parens, +smush 4 horizontally
    let sbs = Command::new(binary)
        .args([
            "canvas:size:20x10,solid,#ff0000",
            "(",
            "+clone",
            "-negate",
            ")",
            "-background",
            "white",
            "+smush",
            "4",
            "-identify",
            &side_by_side,
        ])
        .output()
        .expect("side-by-side smush failed");
    assert!(sbs.status.success(), "stderr: {}", String::from_utf8_lossy(&sbs.stderr));
    let sbs_out = String::from_utf8_lossy(&sbs.stdout);
    assert!(sbs_out.contains("44x10"), "expected 44x10 from 20 + 4 + 20, got: {sbs_out}");

    // 2. Tile-splitting -crop 16x16 on a 32x32 image -> 4 tiles -> -reverse -> -montage tile=2x2,spacing=4 -> 44x44
    let mtg = Command::new(binary)
        .args([
            "canvas:size:32x32,linear,45,#ff0000,#0000ff",
            "-crop",
            "16x16",
            "-reverse",
            "-background",
            "black",
            "-montage",
            "tile=2x2,spacing=4",
            "-identify",
            &montaged,
        ])
        .output()
        .expect("tile-crop + montage failed");
    assert!(mtg.status.success(), "stderr: {}", String::from_utf8_lossy(&mtg.stderr));
    let mtg_out = String::from_utf8_lossy(&mtg.stdout);
    assert!(mtg_out.contains("44x44"), "expected 44x44 montage (2*16 + 3*4), got: {mtg_out}");

    // 3. Stack controls: -duplicate, +swap, -delete, +insert, -append
    let stk = Command::new(binary)
        .args([
            "canvas:size:10x5,solid,#ff0000",
            "canvas:size:10x7,solid,#00ff00",
            "-duplicate",
            "1,0",
            "+swap",
            "-delete",
            "0",
            "+insert",
            "-append",
            "-identify",
            &swapped,
        ])
        .output()
        .expect("stack ops failed");
    assert!(stk.status.success(), "stderr: {}", String::from_utf8_lossy(&stk.stderr));
    let stk_out = String::from_utf8_lossy(&stk.stdout);
    // Remaining images have heights 5 and 7 -> vertical -append = 10x12
    assert!(stk_out.contains("10x12"), "expected 10x12 after stack ops + -append, got: {stk_out}");

    // 4. Unbalanced parenthesis returns a clean error
    let bad = Command::new(binary)
        .args(["canvas:size:8x8,solid,#000000", "(", "+clone", "null:"])
        .output()
        .expect("unbalanced paren test failed to execute");
    assert!(!bad.status.success());
}

#[test]
fn test_server_side_security_limits_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");

    // 1. Width limit rejects oversized canvas BEFORE allocation
    let w_fail = Command::new(binary)
        .args(["-limit", "width", "32", "canvas:size:100000x100000,solid,#000000", "null:"])
        .output()
        .expect("width limit test failed to execute");
    assert!(!w_fail.status.success());
    assert!(
        String::from_utf8_lossy(&w_fail.stderr).contains("resource limit exceeded"),
        "stderr: {}",
        String::from_utf8_lossy(&w_fail.stderr)
    );

    // 2. Area limit rejects image exceeding pixel budget
    let area_fail = Command::new(binary)
        .args(["-limit", "area=50", "canvas:size:10x10,solid,#ffffff", "null:"])
        .output()
        .expect("area limit test failed to execute");
    assert!(!area_fail.status.success());

    // 3. File-size limit rejects input file larger than cap
    let fs_fail = Command::new(binary)
        .args(["-limit", "file-size", "10B", "./tests/sample.png", "null:"])
        .output()
        .expect("file-size limit test failed to execute");
    assert!(!fs_fail.status.success());

    // 4. Frames limit rejects runaway duplication
    let fr_fail = Command::new(binary)
        .args(["-limit", "frames", "2", "canvas:size:4x4,solid,#fff", "-duplicate", "3", "null:"])
        .output()
        .expect("frames limit test failed to execute");
    assert!(!fr_fail.status.success());

    // 5. Bounded thread pool & within-limit execution succeeds
    let ok = Command::new(binary)
        .args([
            "-limit",
            "thread",
            "2",
            "-limit",
            "memory",
            "32MiB",
            "-limit",
            "time",
            "10s",
            "./tests/sample.png",
            "-resize",
            "16x16",
            "null:",
        ])
        .output()
        .expect("bounded execution failed");
    assert!(ok.status.success(), "stderr: {}", String::from_utf8_lossy(&ok.stderr));

    // 6. WM_LIMIT_WIDTH env var enforced, and overridden by -limit width unlimited
    let env_fail = Command::new(binary)
        .env("WM_LIMIT_WIDTH", "4")
        .args(["canvas:size:16x16,solid,#fff", "null:"])
        .output()
        .expect("env limit test failed");
    assert!(!env_fail.status.success());

    let env_override = Command::new(binary)
        .env("WM_LIMIT_WIDTH", "4")
        .args(["-limit", "width", "unlimited", "canvas:size:16x16,solid,#fff", "null:"])
        .output()
        .expect("env override test failed");
    assert!(
        env_override.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&env_override.stderr)
    );

    // 7. -list resource reports limit types
    let list = Command::new(binary).args(["-list", "resource"]).output().expect("-list failed");
    assert!(list.status.success());
    let out = String::from_utf8_lossy(&list.stdout);
    assert!(out.contains("memory") && out.contains("file-size") && out.contains("frames"));
}

#[test]
fn test_smart_crop_and_vector_masks_cli() {
    let _guard = LOCK.lock().unwrap();
    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");

    // Create a synthetic 120x60 document-like PNG: gradient background + dark ink block on far left
    let doc_path = dir.path().join("doc.png");
    let mut doc = image::RgbImage::new(120, 60);
    for y in 0..60 {
        for x in 0..120 {
            let bg = (235.0 - (f64::from(x) / 120.0) * 70.0).round() as u8;
            doc.put_pixel(x, y, image::Rgb([bg, bg, bg]));
        }
    }
    for row in [16u32, 26, 36, 46] {
        for dy in 0..3 {
            for x in 8..38 {
                if (x / 3) % 2 == 0 {
                    doc.put_pixel(x, row + dy, image::Rgb([20, 20, 20]));
                }
            }
        }
    }
    doc.save(&doc_path).expect("save doc.png");

    // 1. -smart-crop with wolf-jolion mode captures the off-center text block
    let wj_out = dir.path().join("smart_wj.png");
    let status = Command::new(binary)
        .args([
            doc_path.to_str().unwrap(),
            "-smart-crop",
            "48x60,mode=wolf-jolion,window=15,k=0.5",
            wj_out.to_str().unwrap(),
        ])
        .output()
        .expect("smart-crop wolf-jolion failed");
    assert!(status.status.success(), "stderr: {}", String::from_utf8_lossy(&status.stderr));
    let wj_img = image::open(&wj_out).expect("open smart_wj.png").to_luma8();
    assert_eq!(wj_img.dimensions(), (48, 60));
    let dark_px = wj_img.as_raw().iter().filter(|&&v| v < 60).count();
    assert!(dark_px >= 80, "expected Wolf-Jolion smart crop to retain text ink, got {dark_px}");

    // 2. Classic avatar pipeline: -smart-crop 48x48^,mode=attention + -mask-shape circle
    let avatar_out = dir.path().join("avatar.png");
    let status = Command::new(binary)
        .args([
            "./tests/sample.png",
            "-smart-crop",
            "48x48^,mode=attention",
            "-mask-shape",
            "circle",
            avatar_out.to_str().unwrap(),
        ])
        .output()
        .expect("avatar pipeline failed");
    assert!(status.status.success(), "stderr: {}", String::from_utf8_lossy(&status.stderr));
    let avatar = image::open(&avatar_out).expect("open avatar.png").to_rgba8();
    assert_eq!(avatar.dimensions(), (48, 48));
    assert_eq!(avatar.get_pixel(0, 0)[3], 0, "circle mask corner should be transparent");
    assert_eq!(avatar.get_pixel(24, 24)[3], 255, "circle mask center should be opaque");

    // 3. -round-corners with per-corner radii + squircle smoothing
    let card_out = dir.path().join("card.png");
    let status = Command::new(binary)
        .args([
            "canvas:size:64x48,solid,#2266cc",
            "-round-corners",
            "16,16,0,0,squircle",
            card_out.to_str().unwrap(),
        ])
        .output()
        .expect("round-corners failed");
    assert!(status.status.success(), "stderr: {}", String::from_utf8_lossy(&status.stderr));
    let card = image::open(&card_out).expect("open card.png").to_rgba8();
    assert_eq!(card.dimensions(), (64, 48));
    assert_eq!(card.get_pixel(0, 0)[3], 0, "top-left corner should be rounded/transparent");
    assert_eq!(card.get_pixel(63, 0)[3], 0, "top-right corner should be rounded/transparent");
    assert_eq!(card.get_pixel(0, 47)[3], 255, "bottom-left corner (r=0) should stay opaque");
    assert_eq!(card.get_pixel(63, 47)[3], 255, "bottom-right corner (r=0) should stay opaque");

    // 4. -list smart-crop and -list mask-shape
    let list_sc = Command::new(binary).args(["-list", "smart-crop"]).output().unwrap();
    assert!(list_sc.status.success());
    let sc_out = String::from_utf8_lossy(&list_sc.stdout);
    assert!(sc_out.contains("attention") && sc_out.contains("wolf-jolion"));

    let list_ms = Command::new(binary).args(["-list", "mask-shape"]).output().unwrap();
    assert!(list_ms.status.success());
    let ms_out = String::from_utf8_lossy(&list_ms.stdout);
    assert!(ms_out.contains("circle") && ms_out.contains("squircle") && ms_out.contains("heart"));
}

#[test]
fn test_cube_lut_1d_and_3d_cli() {
    let _guard = LOCK.lock().unwrap();
    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. 3D .cube LUT swapping R and B channels
    let cube_3d_path = dir.path().join("swap_rb.cube");
    std::fs::write(
        &cube_3d_path,
        "\
# Swap red and blue
TITLE \"SwapRB\"
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0
LUT_3D_SIZE 2
0.0 0.0 0.0
0.0 0.0 1.0
0.0 1.0 0.0
0.0 1.0 1.0
1.0 0.0 0.0
1.0 0.0 1.0
1.0 1.0 0.0
1.0 1.0 1.0
",
    )
    .expect("write swap_rb.cube");

    let out_3d = dir.path().join("swapped.png");
    let res = Command::new(binary)
        .args([
            "canvas:size:8x8,solid,#ff4010",
            "-lut",
            cube_3d_path.to_str().unwrap(),
            out_3d.to_str().unwrap(),
        ])
        .output()
        .expect("3D LUT CLI failed");
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    let img = image::open(&out_3d).expect("open swapped.png").to_rgb8();
    let px = img.get_pixel(0, 0);
    assert_eq!(px.0, [0x10, 0x40, 0xff], "R and B should be swapped by 3D LUT");

    // 2. Partial strength + trilinear interpolation
    let out_mix = dir.path().join("mixed.png");
    let lut_arg = format!("{},strength=50%,interp=trilinear", cube_3d_path.to_str().unwrap());
    let res_mix = Command::new(binary)
        .args(["canvas:size:8x8,solid,#ff0000", "-lut", &lut_arg, out_mix.to_str().unwrap()])
        .output()
        .expect("3D LUT mix CLI failed");
    assert!(res_mix.status.success(), "stderr: {}", String::from_utf8_lossy(&res_mix.stderr));
    let mixed = image::open(&out_mix).expect("open mixed.png").to_rgb8();
    let mpx = mixed.get_pixel(0, 0);
    assert!(mpx[0].abs_diff(128) <= 1 && mpx[1] == 0 && mpx[2].abs_diff(128) <= 1);

    // 3. 1D .cube LUT (invert)
    let cube_1d_path = dir.path().join("invert_1d.cube");
    std::fs::write(&cube_1d_path, "LUT_1D_SIZE 2\n1.0 1.0 1.0\n0.0 0.0 0.0\n")
        .expect("write invert_1d.cube");
    let out_1d = dir.path().join("inv1d.png");
    let res_1d = Command::new(binary)
        .args([
            "canvas:size:4x4,solid,#204080",
            "-lut",
            cube_1d_path.to_str().unwrap(),
            out_1d.to_str().unwrap(),
        ])
        .output()
        .expect("1D LUT CLI failed");
    assert!(res_1d.status.success(), "stderr: {}", String::from_utf8_lossy(&res_1d.stderr));
    let inv = image::open(&out_1d).expect("open inv1d.png").to_rgb8();
    assert_eq!(inv.get_pixel(0, 0).0, [255 - 0x20, 255 - 0x40, 255 - 0x80]);

    // 4. -list lut
    let list_lut = Command::new(binary).args(["-list", "lut"]).output().unwrap();
    assert!(list_lut.status.success());
    let lut_out = String::from_utf8_lossy(&list_lut.stdout);
    assert!(lut_out.contains("tetrahedral") && lut_out.contains("trilinear"));
}

#[test]
fn test_document_pipeline_perspective_and_multipage_pdf_cli() {
    let _guard = LOCK.lock().unwrap();
    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");

    // Create a synthetic portrait photographed page: bright trapezoid with dark text lines on dark desk
    let page_path = dir.path().join("scan_page.png");
    let mut scan = image::RgbImage::from_pixel(120, 150, image::Rgb([20, 20, 20]));
    for y in 20..130 {
        let t = f64::from(y - 20) / 110.0;
        let x_l = (28.0 - 8.0 * t).round() as u32;
        let x_r = (92.0 + 8.0 * t).round() as u32;
        for x in x_l..=x_r {
            scan.put_pixel(x, y, image::Rgb([242, 242, 242]));
        }
    }
    for row in [35u32, 55, 75, 95, 115] {
        for x in 40..80 {
            scan.put_pixel(x, row, image::Rgb([15, 15, 15]));
            scan.put_pixel(x, row + 1, image::Rgb([15, 15, 15]));
        }
    }
    scan.save(&page_path).expect("save scan_page.png");

    // 1. Explicit 4-corner quad rectification
    let rect_out = dir.path().join("rectified.png");
    let res = Command::new(binary)
        .args([
            page_path.to_str().unwrap(),
            "-perspective",
            "28,20,92,20,100,130,20,130,size=64x100",
            rect_out.to_str().unwrap(),
        ])
        .output()
        .expect("perspective quad CLI failed");
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    let rect_img = image::open(&rect_out).expect("open rectified.png");
    assert_eq!(rect_img.width(), 64);
    assert_eq!(rect_img.height(), 100);

    // 2. Full end-to-end 2-page scanned document pipeline -> multi-page A4 PDF with 1-bit RLE
    let pdf_out = dir.path().join("document.pdf");
    let res_pdf = Command::new(binary)
        .args([
            page_path.to_str().unwrap(),
            page_path.to_str().unwrap(),
            "-perspective",
            "auto",
            "-wolf-jolion",
            "default",
            "-density",
            "300",
            "-define",
            "pdf:page-size=a4",
            "-define",
            "pdf:margin=18",
            "-define",
            "pdf:title=Scanned Contract",
            pdf_out.to_str().unwrap(),
        ])
        .output()
        .expect("multi-page PDF CLI failed");
    assert!(res_pdf.status.success(), "stderr: {}", String::from_utf8_lossy(&res_pdf.stderr));

    let pdf_bytes = std::fs::read(&pdf_out).expect("read document.pdf");
    let pdf_text = String::from_utf8_lossy(&pdf_bytes);
    assert!(pdf_bytes.starts_with(b"%PDF-1.4\n"));
    assert!(pdf_text.contains("/Count 2"));
    assert!(pdf_text.contains("/Title (Scanned Contract)"));
    assert!(pdf_text.contains("/MediaBox [0 0 595.280 841.890]"));
    assert!(pdf_text.contains("/BitsPerComponent 1 /Filter /RunLengthDecode"));
    assert!(pdf_text.trim_end().ends_with("%%EOF"));

    // 3. Single-page color PDF using explicit pdf: prefix and JPEG compression
    let color_pdf = dir.path().join("photo.bin");
    let color_target = format!("pdf:{}", color_pdf.to_str().unwrap());
    let res_color = Command::new(binary)
        .args([
            "./tests/sample.png",
            "-quality",
            "80",
            "-define",
            "pdf:compression=jpeg",
            &color_target,
        ])
        .output()
        .expect("color PDF CLI failed");
    assert!(res_color.status.success(), "stderr: {}", String::from_utf8_lossy(&res_color.stderr));
    let color_bytes = std::fs::read(&color_pdf).expect("read color pdf");
    let color_text = String::from_utf8_lossy(&color_bytes);
    assert!(color_bytes.starts_with(b"%PDF-1.4\n"));
    assert!(color_text.contains("/Count 1"));
    assert!(color_text.contains("/Filter /DCTDecode"));

    // 4. -list format includes PDF and -list pdf reports options
    let list_fmt = Command::new(binary).args(["-list", "format"]).output().unwrap();
    assert!(list_fmt.status.success());
    assert!(String::from_utf8_lossy(&list_fmt.stdout).contains("PDF"));

    let list_pdf = Command::new(binary).args(["-list", "pdf"]).output().unwrap();
    assert!(list_pdf.status.success());
    let pdf_help = String::from_utf8_lossy(&list_pdf.stdout);
    assert!(pdf_help.contains("pdf:page-size") && pdf_help.contains("pdf:compression"));
}

#[test]
fn test_nonplanar_dewarp_modes_and_debug_overlay_cli() {
    let _guard = LOCK.lock().unwrap();
    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. V-folded sheet with a dark crease shadow in the middle on a colored desk
    let folded_path = dir.path().join("folded.png");
    let mut folded = image::RgbImage::from_pixel(180, 140, image::Rgb([40, 55, 70]));
    for x in 20..=160 {
        let dist = ((x as f64) - 90.0).abs() / 70.0;
        let v_shift = 20.0 * (1.0 - dist);
        let y_top = (20.0 + v_shift).round() as u32;
        let y_bot = (100.0 + v_shift).round() as u32;
        let shade = (242.0 - 95.0 * (-((x as f64 - 90.0) / 14.0).powi(2)).exp()).round() as u8;
        for y in y_top..=y_bot {
            folded.put_pixel(x, y, image::Rgb([shade, shade, shade]));
        }
    }
    folded.save(&folded_path).expect("save folded.png");

    // Auto mode detects fold + de-shadow flattens the crease shadow + fills output cleanly
    let flat_out = dir.path().join("unfolded.png");
    let res = Command::new(binary)
        .args([
            folded_path.to_str().unwrap(),
            "-dewarp",
            "auto,de-shadow",
            flat_out.to_str().unwrap(),
        ])
        .output()
        .expect("dewarp auto,de-shadow failed");
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    let flat = image::open(&flat_out).expect("open unfolded.png").to_rgb8();
    assert!(flat.width() >= 134 && flat.height() >= 72);
    let mid = flat.get_pixel(flat.width() / 2, flat.height() / 2).0;
    assert!(mid[0] > 200, "de-shadow should brighten fold shadow, got {:?}", mid);

    // 2. Debug overlay preserves source dimensions and renders colored geometry lines
    let dbg_out = dir.path().join("debug_overlay.png");
    let res_dbg = Command::new(binary)
        .args([
            folded_path.to_str().unwrap(),
            "-dewarp",
            "fold,debug=overlay",
            dbg_out.to_str().unwrap(),
        ])
        .output()
        .expect("dewarp debug overlay failed");
    assert!(res_dbg.status.success(), "stderr: {}", String::from_utf8_lossy(&res_dbg.stderr));
    let dbg = image::open(&dbg_out).expect("open debug_overlay.png");
    assert_eq!((dbg.width(), dbg.height()), (180, 140));

    // 3. Tightly cropped open book page with curved text lines (no desk border) -> auto falls back to book mode
    let book_path = dir.path().join("book.png");
    let mut book = image::RgbImage::from_pixel(200, 140, image::Rgb([245, 245, 245]));
    for &base_y in &[30.0f64, 60.0, 90.0, 115.0] {
        for x_word in (18..182).step_by(12) {
            let u = x_word as f64 / 200.0;
            let bow = 14.0 * (std::f64::consts::PI * u).sin();
            let cy = (base_y + bow).round() as u32;
            for dy in 0..4 {
                for dx in 0..7 {
                    book.put_pixel(
                        (x_word + dx).min(199),
                        (cy + dy).min(139),
                        image::Rgb([15, 15, 15]),
                    );
                }
            }
        }
    }
    book.save(&book_path).expect("save book.png");

    let book_out = dir.path().join("book_flat.png");
    let res_book = Command::new(binary)
        .args([book_path.to_str().unwrap(), "-dewarp", "auto", book_out.to_str().unwrap()])
        .output()
        .expect("dewarp book auto fallback failed");
    assert!(res_book.status.success(), "stderr: {}", String::from_utf8_lossy(&res_book.stderr));
    let book_flat = image::open(&book_out).expect("open book_flat.png");
    assert!(book_flat.width() >= 200 && book_flat.height() == 140);

    // 4. Mesh mode with explicit aspect=a4 chained into PDF export
    let pdf_out = dir.path().join("dewarped_a4.pdf");
    let res_mesh = Command::new(binary)
        .args([
            folded_path.to_str().unwrap(),
            "-dewarp",
            "mesh,aspect=a4,de-shadow",
            "-define",
            "pdf:page-size=a4",
            pdf_out.to_str().unwrap(),
        ])
        .output()
        .expect("dewarp mesh -> pdf failed");
    assert!(res_mesh.status.success(), "stderr: {}", String::from_utf8_lossy(&res_mesh.stderr));
    let pdf_bytes = std::fs::read(&pdf_out).expect("read dewarped_a4.pdf");
    assert!(pdf_bytes.starts_with(b"%PDF-1.4\n"));

    // 5. -list dewarp reports all modes
    let list = Command::new(binary).args(["-list", "dewarp"]).output().unwrap();
    assert!(list.status.success());
    let out = String::from_utf8_lossy(&list.stdout);
    assert!(
        out.contains("contour")
            && out.contains("fold")
            && out.contains("book")
            && out.contains("mesh")
            && out.contains("fit=paper|exact")
            && out.contains("uniform-bg")
    );
}

#[cfg(feature = "svg")]
#[test]
fn test_svg_and_svgz_reading_cli() {
    use std::io::Write;
    use std::process::Stdio;

    let _guard = LOCK.lock().unwrap();
    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");

    let svg = concat!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="16">"##,
        r##"<rect x="0" y="0" width="12" height="16" fill="#ff0000"/>"##,
        r##"<circle cx="18" cy="8" r="4" fill="#0000ff"/>"##,
        r##"</svg>"##,
    );
    let svg_path = dir.path().join("graphic.svg");
    std::fs::write(&svg_path, svg).expect("write graphic.svg");

    // 1. Basic .svg -> .png preserves dimensions, colors, and transparent background
    let png_out = dir.path().join("graphic.png");
    let res = Command::new(binary)
        .args([svg_path.to_str().unwrap(), png_out.to_str().unwrap()])
        .output()
        .expect("svg -> png failed");
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    let decoded = image::open(&png_out).expect("open graphic.png").to_rgba8();
    assert_eq!((decoded.width(), decoded.height()), (24, 16));
    assert_eq!(decoded.get_pixel(4, 8).0, [255, 0, 0, 255]);
    assert_eq!(decoded.get_pixel(18, 8).0, [0, 0, 255, 255]);
    assert_eq!(decoded.get_pixel(23, 0).0, [0, 0, 0, 0]);

    // 2. -density 192 and -background white before input file rasterize at 2x with white bg
    let scaled_out = dir.path().join("graphic_2x.png");
    let res_scaled = Command::new(binary)
        .args([
            "-density",
            "192",
            "-background",
            "white",
            svg_path.to_str().unwrap(),
            scaled_out.to_str().unwrap(),
        ])
        .output()
        .expect("scaled svg -> png failed");
    assert!(res_scaled.status.success(), "stderr: {}", String::from_utf8_lossy(&res_scaled.stderr));
    let scaled = image::open(&scaled_out).expect("open graphic_2x.png").to_rgba8();
    assert_eq!((scaled.width(), scaled.height()), (48, 32));
    assert_eq!(scaled.get_pixel(47, 0).0, [255, 255, 255, 255]);

    // 3. Explicit svg: prefix on extensionless file and stdin pipe
    let raw_path = dir.path().join("vector_noext");
    std::fs::write(&raw_path, svg).expect("write vector_noext");
    let prefix_out = dir.path().join("prefix.png");
    let res_prefix = Command::new(binary)
        .args([&format!("svg:{}", raw_path.display()), prefix_out.to_str().unwrap()])
        .output()
        .expect("svg: prefix failed");
    assert!(res_prefix.status.success(), "stderr: {}", String::from_utf8_lossy(&res_prefix.stderr));
    let prefix_img = image::open(&prefix_out).expect("open prefix.png");
    assert_eq!((prefix_img.width(), prefix_img.height()), (24, 16));

    let stdin_out = dir.path().join("from_stdin.png");
    let mut child = Command::new(binary)
        .args(["-", stdin_out.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn wm-convert stdin");
    child.stdin.take().unwrap().write_all(svg.as_bytes()).expect("write stdin svg");
    let stdin_res = child.wait_with_output().expect("wait stdin");
    assert!(stdin_res.status.success(), "stderr: {}", String::from_utf8_lossy(&stdin_res.stderr));
    let stdin_img = image::open(&stdin_out).expect("open from_stdin.png");
    assert_eq!((stdin_img.width(), stdin_img.height()), (24, 16));

    // 4. Resource limit (-limit width) rejects SVG scaled beyond cap
    let blocked_out = dir.path().join("blocked.png");
    let res_limit = Command::new(binary)
        .args([
            "-limit",
            "width",
            "32",
            "-density",
            "192",
            svg_path.to_str().unwrap(),
            blocked_out.to_str().unwrap(),
        ])
        .output()
        .expect("limit check run failed");
    assert!(!res_limit.status.success(), "expected width limit error");
    assert!(String::from_utf8_lossy(&res_limit.stderr).contains("width limit"));

    // 5. SVG output encoding is cleanly rejected
    let svg_out = dir.path().join("out.svg");
    let res_enc = Command::new(binary)
        .args(["./tests/sample.png", svg_out.to_str().unwrap()])
        .output()
        .expect("svg encode rejection run failed");
    assert!(!res_enc.status.success());
    assert!(String::from_utf8_lossy(&res_enc.stderr).contains("SVG encoding is not supported"));

    // 6. -list format reports SVG
    let list_fmt = Command::new(binary).args(["-list", "format"]).output().unwrap();
    assert!(list_fmt.status.success());
    assert!(String::from_utf8_lossy(&list_fmt.stdout).contains("SVG"));

    // 7. Output sizing via standard wondermagick syntax: -resize (after/before) and [WxH] read mod
    let circle_svg = concat!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8">"##,
        r##"<circle cx="4" cy="4" r="3" fill="#ff0000"/>"##,
        r##"</svg>"##,
    );
    let circle_path = dir.path().join("circle.svg");
    std::fs::write(&circle_path, circle_svg).expect("write circle.svg");

    // 7a. `icon.svg -resize 256x256 out.png` renders crisp native vector at 256x256
    let resize_after_out = dir.path().join("circle_256.png");
    let res_after = Command::new(binary)
        .args([
            "-background",
            "white",
            circle_path.to_str().unwrap(),
            "-resize",
            "256x256",
            resize_after_out.to_str().unwrap(),
        ])
        .output()
        .expect("svg -resize failed");
    assert!(res_after.status.success(), "stderr: {}", String::from_utf8_lossy(&res_after.stderr));
    let crisp = image::open(&resize_after_out).expect("open circle_256.png").to_rgba8();
    assert_eq!((crisp.width(), crisp.height()), (256, 256));
    let transition_px = (128..256)
        .filter(|&x| {
            let g = crisp.get_pixel(x, 128).0[1];
            g > 5 && g < 250
        })
        .count();
    assert!(
        transition_px <= 3,
        "expected vector-native sharp edge from `-resize`, got {transition_px} transition pixels"
    );

    // 7b. `icon.svg -resize 200% out.png` must NOT double-scale (exact 48x32, not 96x64)
    let pct_out = dir.path().join("graphic_200pct.png");
    let res_pct = Command::new(binary)
        .args([svg_path.to_str().unwrap(), "-resize", "200%", pct_out.to_str().unwrap()])
        .output()
        .expect("svg -resize 200% failed");
    assert!(res_pct.status.success(), "stderr: {}", String::from_utf8_lossy(&res_pct.stderr));
    let pct_img = image::open(&pct_out).expect("open graphic_200pct.png");
    assert_eq!((pct_img.width(), pct_img.height()), (48, 32));

    // 7c. Global `-resize 120x120! icon.svg out.png`
    let global_out = dir.path().join("graphic_global.png");
    let res_global = Command::new(binary)
        .args(["-resize", "120x120!", svg_path.to_str().unwrap(), global_out.to_str().unwrap()])
        .output()
        .expect("global -resize svg failed");
    assert!(res_global.status.success(), "stderr: {}", String::from_utf8_lossy(&res_global.stderr));
    let global_img = image::open(&global_out).expect("open graphic_global.png");
    assert_eq!((global_img.width(), global_img.height()), (120, 120));

    // 7d. Read modifier `graphic.svg[120x]`
    let mod_out = dir.path().join("graphic_mod.png");
    let res_mod = Command::new(binary)
        .args([&format!("{}[120x]", svg_path.display()), mod_out.to_str().unwrap()])
        .output()
        .expect("svg[120x] failed");
    assert!(res_mod.status.success(), "stderr: {}", String::from_utf8_lossy(&res_mod.stderr));
    let mod_img = image::open(&mod_out).expect("open graphic_mod.png");
    assert_eq!((mod_img.width(), mod_img.height()), (120, 80));

    // 7e. Large native SVG downsized via `-resize 64x64` succeeds under `-limit width 100`
    let huge_svg_path = dir.path().join("huge.svg");
    std::fs::write(
        &huge_svg_path,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="5000" height="5000"><rect width="5000" height="5000" fill="#00ff00"/></svg>"##,
    )
    .expect("write huge.svg");
    let small_out = dir.path().join("huge_to_64.png");
    let res_down = Command::new(binary)
        .args([
            "-limit",
            "width",
            "100",
            huge_svg_path.to_str().unwrap(),
            "-resize",
            "64x64",
            small_out.to_str().unwrap(),
        ])
        .output()
        .expect("downscaled huge svg failed");
    assert!(res_down.status.success(), "stderr: {}", String::from_utf8_lossy(&res_down.stderr));
    let small_img = image::open(&small_out).expect("open huge_to_64.png");
    assert_eq!((small_img.width(), small_img.height()), (64, 64));
}

#[test]
fn test_16bit_operations_and_encoders_cli() {
    let _guard = LOCK.lock().unwrap();
    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");

    // Create a true 16-bit RGB PNG with non-8-bit values (not multiples of 257)
    let src16_path = dir.path().join("src16.png");
    let mut buf16 = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::new(32, 32);
    for (x, y, px) in buf16.enumerate_pixels_mut() {
        *px = image::Rgb([
            (x * 1800 + 137) as u16,
            (y * 1900 + 211) as u16,
            (((x + y) * 900) + 509) as u16,
        ]);
    }
    image::DynamicImage::ImageRgb16(buf16).save(&src16_path).expect("save src16.png");

    // 1. 16-bit -> blur + unsharp + grayscale -> stays 16-bit PNG
    let out_gray16 = dir.path().join("out_gray16.png");
    let res = Command::new(binary)
        .args([
            src16_path.to_str().unwrap(),
            "-blur",
            "0x1.0",
            "-unsharp",
            "0x1.0+1+0",
            "-grayscale",
            "OklabLuminance",
            out_gray16.to_str().unwrap(),
        ])
        .output()
        .expect("16-bit blur/unsharp/grayscale failed");
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    let gray16 = image::open(&out_gray16).expect("open out_gray16.png");
    assert!(
        gray16.as_luma16().is_some(),
        "expected 16-bit Luma16 output, got {:?}",
        gray16.color()
    );

    // 2. 16-bit -> JPEG / BMP / TIFF / WebP / AVIF encoding must all succeed without unsupported-color errors
    for ext in ["jpg", "bmp", "tiff", "webp", "avif"] {
        let out_path = dir.path().join(format!("encoded.{ext}"));
        let res = Command::new(binary)
            .args([src16_path.to_str().unwrap(), out_path.to_str().unwrap()])
            .output()
            .expect("encode 16-bit failed");
        assert!(
            res.status.success(),
            "16-bit -> {ext} failed: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let decoded = image::open(&out_path).expect("decode output");
        assert_eq!((decoded.width(), decoded.height()), (32, 32));
        if ext == "tiff" {
            assert!(decoded.as_rgb16().is_some(), "TIFF should preserve 16-bit depth");
        }
    }

    // 3. 16-bit multi-frame APNG preserves 16-bit depth
    let apng_out = dir.path().join("anim16.apng");
    let res = Command::new(binary)
        .args([
            src16_path.to_str().unwrap(),
            src16_path.to_str().unwrap(),
            "-delay",
            "10",
            apng_out.to_str().unwrap(),
        ])
        .output()
        .expect("16-bit APNG failed");
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    let apng_first = image::open(&apng_out).expect("open anim16.apng");
    assert!(
        apng_first.as_rgba16().is_some() || apng_first.as_rgb16().is_some(),
        "16-bit APNG should preserve 16-bit depth, got {:?}",
        apng_first.color()
    );
}

#[test]
fn test_photo_develop_core_and_hsl_mixer_cli() {
    let _guard = LOCK.lock().unwrap();
    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");

    // 16-bit test photo with distinct sky blue (top), foliage green (mid-left), warm skin/orange (mid-right),
    // and hazy dark shadow (bottom)
    let photo_path = dir.path().join("photo16.png");
    let mut buf = image::ImageBuffer::<image::Rgb<u16>, Vec<u16>>::new(48, 48);
    for (x, y, px) in buf.enumerate_pixels_mut() {
        let rgb = if y < 16 {
            // Sky blue with slight gradient
            [12000 + (x * 40) as u16, 26000 + (y * 100) as u16, 56000]
        } else if y < 32 && x < 24 {
            // Green foliage
            [14000, 44000 + (x * 120) as u16, 16000]
        } else if y < 32 {
            // Warm red/orange subject
            [56000, 26000 + (y * 80) as u16, 14000]
        } else {
            // Dark shadow region with fine texture
            let d = if (x + y) % 2 == 0 { 1200 } else { 0 };
            [9000 + d, 9500 + d, 10500 + d]
        };
        *px = image::Rgb(rgb);
    }
    image::DynamicImage::ImageRgb16(buf).save(&photo_path).expect("save photo16.png");

    // 1. Full Photo Develop Core + HSL Color Mixer chain on 16-bit PNG
    let developed_path = dir.path().join("developed16.png");
    let res = Command::new(binary)
        .args([
            photo_path.to_str().unwrap(),
            "-white-balance",
            "temp=15,tint=5",
            "-tone",
            "exposure=0.25,highlights=-30,shadows=40,whites=10,blacks=-5",
            "-vibrance",
            "30",
            "-clarity",
            "25",
            "-texture",
            "20",
            "-dehaze",
            "25",
            "-color-grade",
            "shadows=215:25,highlights=40:20,balance=5,blending=55",
            "-curves",
            "s-curve",
            "-hsl",
            "blue.l=-35,blue.s=25,green.h=-15,orange=5:10:10",
            developed_path.to_str().unwrap(),
        ])
        .output()
        .expect("Photo Develop Core CLI failed");
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    let developed = image::open(&developed_path).expect("open developed16.png");
    assert!(
        developed.as_rgb16().is_some(),
        "Photo Develop pipeline must preserve 16-bit depth, got {:?}",
        developed.color()
    );

    // 2. B&W Color Mix (`-bw-mix red`) darkens blue sky relative to warm red/orange subject, preserving 16-bit
    let bw_path = dir.path().join("bw_red16.png");
    let res_bw = Command::new(binary)
        .args([photo_path.to_str().unwrap(), "-bw-mix", "red", bw_path.to_str().unwrap()])
        .output()
        .expect("bw-mix CLI failed");
    assert!(res_bw.status.success(), "stderr: {}", String::from_utf8_lossy(&res_bw.stderr));
    let bw = image::open(&bw_path).expect("open bw_red16.png");
    let bw16 = bw.as_luma16().expect("bw-mix on 16-bit input must output 16-bit Luma16");
    let sky_luma = bw16.get_pixel(24, 8)[0];
    let warm_luma = bw16.get_pixel(36, 24)[0];
    assert!(
        warm_luma > sky_luma + 10000,
        "red filter B&W mix should make warm subject ({warm_luma}) much brighter than blue sky ({sky_luma})"
    );

    // 3. -list develop, hsl, bw-mix, curves
    for topic in ["develop", "hsl", "bw-mix", "curves"] {
        let out = Command::new(binary).args(["-list", topic]).output().unwrap();
        assert!(out.status.success(), "-list {topic} failed");
        assert!(!out.stdout.is_empty(), "-list {topic} should print help");
    }
}

#[test]
fn test_smart_sharpen_and_high_pass_composite_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");
    let src_path = dir.path().join("edge16.png");

    // 48x24 16-bit image with a flat left region and sharp step edge at x=24.
    let buf = image::ImageBuffer::from_fn(48, 24, |x, _| {
        if x < 24 {
            image::Rgb([16000u16, 18000, 22000])
        } else {
            image::Rgb([48000u16, 42000, 36000])
        }
    });
    image::DynamicImage::ImageRgb16(buf).save(&src_path).expect("save edge16.png");

    // 1. Edge-masked Oklab-L sharpening preserves 16-bit depth and boosts contrast at the edge.
    let sharpened_path = dir.path().join("smart_sharpened.png");
    let res = Command::new(binary)
        .args([
            src_path.to_str().unwrap(),
            "-smart-sharpen",
            "amount=1.4,radius=1.5,mask=50",
            sharpened_path.to_str().unwrap(),
        ])
        .output()
        .expect("smart-sharpen CLI failed");
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    let out_ss = image::open(&sharpened_path).expect("open smart_sharpened.png");
    let rgb16 = out_ss.as_rgb16().expect("smart-sharpen must preserve 16-bit RGB");
    assert!(rgb16.get_pixel(24, 12)[0] > 48000, "bright side of edge should be sharpened");
    assert!(rgb16.get_pixel(2, 12)[0].abs_diff(16000) <= 5, "flat region should remain protected");

    // 2. High-Pass filter paired with -compose linear-light and -dissolve on cloned stack layer.
    let hp_comp_path = dir.path().join("high_pass_composite.png");
    let res_hp = Command::new(binary)
        .args([
            src_path.to_str().unwrap(),
            "(",
            "+clone",
            "-high-pass",
            "2.5,luma",
            ")",
            "-compose",
            "linear-light",
            "-dissolve",
            "60%",
            "-composite",
            hp_comp_path.to_str().unwrap(),
        ])
        .output()
        .expect("high-pass composite CLI failed");
    assert!(res_hp.status.success(), "stderr: {}", String::from_utf8_lossy(&res_hp.stderr));
    let out_hp = image::open(&hp_comp_path).expect("open high_pass_composite.png");
    let hp_rgb16 = out_hp
        .as_rgb16()
        .expect("high-pass composite on opaque 16-bit input must preserve 16-bit RGB depth");
    assert!(hp_rgb16.get_pixel(24, 12)[0] > 48000, "high-pass linear-light should boost edge");
    assert!(
        hp_rgb16.get_pixel(2, 12)[0].abs_diff(16000) <= 10,
        "neutral gray high-pass should leave flat region unchanged"
    );
}

#[test]
fn test_lens_distort_barrel_pincushion_and_auto_crop_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");
    let src_path = dir.path().join("solid16.png");

    let buf = image::ImageBuffer::from_pixel(48, 36, image::Rgb([10000u16, 52000, 14000]));
    image::DynamicImage::ImageRgb16(buf).save(&src_path).expect("save solid16.png");

    // 1. Barrel warp with -background white and no auto-crop produces white corners.
    let raw_out = dir.path().join("barrel_raw.png");
    let res_raw = Command::new(binary)
        .args([
            src_path.to_str().unwrap(),
            "-background",
            "white",
            "-lens-distort",
            "k1=0.3,k2=0.05",
            raw_out.to_str().unwrap(),
        ])
        .output()
        .expect("lens-distort raw CLI failed");
    assert!(res_raw.status.success(), "stderr: {}", String::from_utf8_lossy(&res_raw.stderr));
    let img_raw = image::open(&raw_out).expect("open barrel_raw.png");
    let rgb16_raw = img_raw.as_rgb16().expect("lens-distort must preserve 16-bit depth");
    assert_eq!(rgb16_raw.dimensions(), (48, 36));
    assert_eq!(rgb16_raw.get_pixel(0, 0).0, [65535, 65535, 65535], "corner filled with white bg");

    // 2. Auto-crop fill keeps 48x36 and eliminates all white corners.
    let fill_out = dir.path().join("barrel_fill.png");
    let res_fill = Command::new(binary)
        .args([
            src_path.to_str().unwrap(),
            "-background",
            "white",
            "-lens-distort",
            "0.3,0.05,auto-crop",
            fill_out.to_str().unwrap(),
        ])
        .output()
        .expect("lens-distort fill CLI failed");
    assert!(res_fill.status.success(), "stderr: {}", String::from_utf8_lossy(&res_fill.stderr));
    let img_fill = image::open(&fill_out).expect("open barrel_fill.png");
    let rgb16_fill = img_fill.as_rgb16().expect("auto-crop fill must preserve 16-bit depth");
    assert_eq!(rgb16_fill.dimensions(), (48, 36));
    assert_eq!(rgb16_fill.get_pixel(0, 0).0, [10000, 52000, 14000]);

    // 3. Auto-crop trim crops strictly to valid bounds without upscaling.
    let trim_out = dir.path().join("barrel_trim.png");
    let res_trim = Command::new(binary)
        .args([
            src_path.to_str().unwrap(),
            "-background",
            "white",
            "-lens-distort",
            "k1=0.3,k2=0.05,crop=trim",
            trim_out.to_str().unwrap(),
        ])
        .output()
        .expect("lens-distort trim CLI failed");
    assert!(res_trim.status.success(), "stderr: {}", String::from_utf8_lossy(&res_trim.stderr));
    let img_trim = image::open(&trim_out).expect("open barrel_trim.png");
    let rgb16_trim = img_trim.as_rgb16().expect("auto-crop trim must preserve 16-bit depth");
    assert!(rgb16_trim.width() < 48 && rgb16_trim.height() < 36);
    assert_eq!(rgb16_trim.get_pixel(0, 0).0, [10000, 52000, 14000]);
}

#[test]
fn test_post_crop_vignette_highlight_priority_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");
    let src_path = dir.path().join("sky_ground16.png");

    // Top half bright sky, bottom half midtone ground in 16-bit RGB.
    let buf = image::ImageBuffer::from_fn(48, 48, |_, y| {
        if y < 24 {
            image::Rgb([61000u16, 62500, 64500])
        } else {
            image::Rgb([28000u16, 28000, 28000])
        }
    });
    image::DynamicImage::ImageRgb16(buf).save(&src_path).expect("save sky_ground16.png");

    let out_path = dir.path().join("vignetted16.png");
    let res = Command::new(binary)
        .args([
            src_path.to_str().unwrap(),
            "-vignette",
            "amount=-70,midpoint=45,roundness=0,feather=50,highlights=95",
            out_path.to_str().unwrap(),
        ])
        .output()
        .expect("vignette CLI failed");
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));

    let img = image::open(&out_path).expect("open vignetted16.png");
    let rgb16 = img.as_rgb16().expect("vignette must preserve 16-bit RGB depth");
    // Center sky & ground remain untouched.
    assert_eq!(rgb16.get_pixel(24, 22).0[2], 64500);
    assert_eq!(rgb16.get_pixel(24, 26).0[0], 28000);
    // Top-left bright sky corner stays luminous while bottom-left midtone corner darkens strongly.
    assert!(
        rgb16.get_pixel(0, 0).0[2] > 50000,
        "highlight priority must protect bright sky corner, got {}",
        rgb16.get_pixel(0, 0).0[2]
    );
    assert!(
        rgb16.get_pixel(0, 47).0[0] < 16000,
        "midtone corner should darken strongly, got {}",
        rgb16.get_pixel(0, 47).0[0]
    );
}

#[test]
fn test_film_grain_halation_and_orton_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");
    let src_path = dir.path().join("scene16.png");

    // 48x32 16-bit scene: dark surroundings with a bright lamp on left and midtone patch on right.
    let buf = image::ImageBuffer::from_fn(48, 32, |x, y| {
        if (10..16).contains(&x) && (12..20).contains(&y) {
            image::Rgb([65535u16, 65535, 65535])
        } else if x >= 32 {
            image::Rgb([32000u16, 32000, 32000])
        } else {
            image::Rgb([2500u16, 2500, 2500])
        }
    });
    image::DynamicImage::ImageRgb16(buf).save(&src_path).expect("save scene16.png");

    let out_path = dir.path().join("film_look16.png");
    let res = Command::new(binary)
        .args([
            src_path.to_str().unwrap(),
            "-halation",
            "amount=75,radius=5,threshold=75%",
            "-orton",
            "amount=35,radius=6,contrast=40",
            "-grain",
            "amount=35,size=30,roughness=55,monochrome,seed=11",
            out_path.to_str().unwrap(),
        ])
        .output()
        .expect("film CLI pipeline failed");
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));

    let img = image::open(&out_path).expect("open film_look16.png");
    let rgb16 = img.as_rgb16().expect("film pipeline must preserve 16-bit RGB depth");
    // Pixel right beside the bright lamp picks up warm red/orange halation glow (R > G > B).
    let halo = rgb16.get_pixel(17, 16).0;
    assert!(
        halo[0] > 8000 && halo[0] > halo[1] && halo[1] > halo[2],
        "expected warm red/orange halation next to bright lamp, got {halo:?}"
    );
    // Midtone patch on the right carries organic film grain variance.
    let mut spread = 0u64;
    for y in 4..28 {
        for x in 34..46 {
            spread += u64::from(rgb16.get_pixel(x, y).0[0].abs_diff(32000));
        }
    }
    assert!(spread > 50_000, "expected noticeable midtone film grain variance, got {spread}");
}

#[test]
fn test_photographic_multi_image_stacking_cli() {
    let _guard = LOCK.lock().unwrap();

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().expect("tempdir");

    // 1. Exposure fusion (-exposure-fuse) on 16-bit dark + bright brackets.
    let exp_dark = dir.path().join("exp_dark.png");
    let exp_bright = dir.path().join("exp_bright.png");
    let exp_out = dir.path().join("exp_fused.png");
    let dark_buf = image::ImageBuffer::from_fn(48, 24, |x, _| {
        if x < 24 {
            image::Rgb([33000u16, 34000, 36000])
        } else {
            image::Rgb([1500u16, 1500, 1500])
        }
    });
    let bright_buf = image::ImageBuffer::from_fn(48, 24, |x, _| {
        if x < 24 {
            image::Rgb([65200u16, 65200, 65200])
        } else {
            image::Rgb([32000u16, 31000, 29000])
        }
    });
    image::DynamicImage::ImageRgb16(dark_buf).save(&exp_dark).unwrap();
    image::DynamicImage::ImageRgb16(bright_buf).save(&exp_bright).unwrap();

    let res_ef = Command::new(binary)
        .args([
            exp_dark.to_str().unwrap(),
            exp_bright.to_str().unwrap(),
            "-exposure-fuse",
            exp_out.to_str().unwrap(),
        ])
        .output()
        .expect("exposure-fuse CLI failed");
    assert!(res_ef.status.success(), "stderr: {}", String::from_utf8_lossy(&res_ef.stderr));
    let fused = image::open(&exp_out).expect("open exp_fused.png");
    let fused16 = fused.as_rgb16().expect("exposure-fuse must preserve 16-bit RGB depth");
    assert!(
        (20000..=48000).contains(&fused16.get_pixel(6, 12)[0]),
        "left window should stay well-exposed, got {}",
        fused16.get_pixel(6, 12)[0]
    );
    assert!(
        (20000..=45000).contains(&fused16.get_pixel(42, 12)[0]),
        "right interior should stay well-exposed, got {}",
        fused16.get_pixel(42, 12)[0]
    );

    // 2. Median stack (-median-stack) vanishes a moving red tourist across 3 tripod frames.
    let mut tripod_paths = Vec::new();
    for f in 0..3u32 {
        let p = dir.path().join(format!("tripod_{f}.png"));
        let tx = 4 + f * 10;
        let buf = image::ImageBuffer::from_fn(36, 18, |x, y| {
            if (tx..(tx + 4)).contains(&x) && (4..14).contains(&y) {
                image::Rgb([240u8, 20, 20])
            } else {
                image::Rgb([90u8, 100, 110])
            }
        });
        image::DynamicImage::ImageRgb8(buf).save(&p).unwrap();
        tripod_paths.push(p);
    }
    let med_out = dir.path().join("median_clean.png");
    let res_med = Command::new(binary)
        .args([
            tripod_paths[0].to_str().unwrap(),
            tripod_paths[1].to_str().unwrap(),
            tripod_paths[2].to_str().unwrap(),
            "-median-stack",
            med_out.to_str().unwrap(),
        ])
        .output()
        .expect("median-stack CLI failed");
    assert!(res_med.status.success(), "stderr: {}", String::from_utf8_lossy(&res_med.stderr));
    let med_img = image::open(&med_out).unwrap().to_rgb8();
    assert_eq!(med_img.get_pixel(6, 9).0, [90, 100, 110], "tourist vanished");
    assert_eq!(med_img.get_pixel(16, 9).0, [90, 100, 110], "tourist vanished");

    // 3. Focus stack (+focus-stack) combines crisp left and crisp right focus brackets.
    let near_path = dir.path().join("focus_near.png");
    let far_path = dir.path().join("focus_far.png");
    let focus_out = dir.path().join("focus_merged.png");
    let near_buf = image::ImageBuffer::from_fn(48, 24, |x, y| {
        if x < 24 {
            let v = if ((x / 2) + (y / 2)).is_multiple_of(2) { 230u8 } else { 30 };
            image::Rgb([v, v, v])
        } else {
            image::Rgb([130u8, 130, 130])
        }
    });
    let far_buf = image::ImageBuffer::from_fn(48, 24, |x, y| {
        if x >= 24 {
            let v = if ((x / 2) + (y / 2)).is_multiple_of(2) { 230u8 } else { 30 };
            image::Rgb([v, v, v])
        } else {
            image::Rgb([130u8, 130, 130])
        }
    });
    image::DynamicImage::ImageRgb8(near_buf).save(&near_path).unwrap();
    image::DynamicImage::ImageRgb8(far_buf).save(&far_path).unwrap();

    let res_fs = Command::new(binary)
        .args([
            near_path.to_str().unwrap(),
            far_path.to_str().unwrap(),
            "+focus-stack",
            "radius=2.5,smoothness=1.0",
            focus_out.to_str().unwrap(),
        ])
        .output()
        .expect("focus-stack CLI failed");
    assert!(res_fs.status.success(), "stderr: {}", String::from_utf8_lossy(&res_fs.stderr));
    let focus_img = image::open(&focus_out).unwrap().to_rgb8();
    let left_spread: u32 =
        (4..18).map(|x| u32::from(focus_img.get_pixel(x, 12)[0].abs_diff(130))).sum();
    let right_spread: u32 =
        (30..44).map(|x| u32::from(focus_img.get_pixel(x, 12)[0].abs_diff(130))).sum();
    assert!(
        left_spread > 800 && right_spread > 800,
        "both halves must stay sharp: {left_spread}, {right_spread}"
    );
}

#[test]
fn cicp_auto_detect_override_and_tonemap_cli() {
    let _guard = LOCK.lock().unwrap();
    let dir = tempfile::tempdir().expect("tempdir");
    let binary = env!("CARGO_BIN_EXE_wm-convert");

    // 1. Tag a 16-bit PNG with `-cicp "primaries=9 transfer=16 matrix=0 full_range=true"`
    //    and verify the output PNG carries the cICP chunk [9, 16, 0, 1].
    let raw_png = dir.path().join("raw16.png");
    let tagged_png = dir.path().join("tagged_pq.png");
    let raw_buf = image::ImageBuffer::from_pixel(8, 8, image::Rgb([42_000u16, 26_000, 14_000]));
    image::DynamicImage::ImageRgb16(raw_buf).save(&raw_png).unwrap();

    let res_tag = Command::new(binary)
        .args([
            raw_png.to_str().unwrap(),
            "-cicp",
            "primaries=9 transfer=16 matrix=0 full_range=true",
            tagged_png.to_str().unwrap(),
        ])
        .output()
        .expect("cicp tag CLI failed");
    assert!(res_tag.status.success(), "stderr: {}", String::from_utf8_lossy(&res_tag.stderr));

    let tagged_bytes = std::fs::read(&tagged_png).unwrap();
    assert_eq!(
        wondermagick::cicp::detect_png_cicp(&tagged_bytes, None),
        Some(wondermagick::cicp::Cicp::BT2020_PQ)
    );

    // 2. Partial `-cicp transfer=18` overrides only transfer on the auto-detected PQ PNG -> HLG.
    let hlg_png = dir.path().join("tagged_hlg.png");
    let res_partial = Command::new(binary)
        .args([tagged_png.to_str().unwrap(), "-cicp", "transfer=18", hlg_png.to_str().unwrap()])
        .output()
        .expect("cicp partial override CLI failed");
    assert!(
        res_partial.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&res_partial.stderr)
    );
    let hlg_bytes = std::fs::read(&hlg_png).unwrap();
    assert_eq!(
        wondermagick::cicp::detect_png_cicp(&hlg_bytes, None),
        Some(wondermagick::cicp::Cicp::BT2020_HLG)
    );

    // 3. `+cicp` clears cICP metadata from the output PNG.
    let cleared_png = dir.path().join("cleared.png");
    let res_clear = Command::new(binary)
        .args([tagged_png.to_str().unwrap(), "+cicp", cleared_png.to_str().unwrap()])
        .output()
        .expect("+cicp CLI failed");
    assert!(res_clear.status.success(), "stderr: {}", String::from_utf8_lossy(&res_clear.stderr));
    let cleared_bytes = std::fs::read(&cleared_png).unwrap();
    assert_eq!(wondermagick::cicp::detect_png_cicp(&cleared_bytes, None), None);

    // 4. `-tonemap default` auto-detects PQ vs HLG from the PNG cICP chunks, while
    //    `-tonemap "primaries=9 transfer=16 matrix=0 full_range=true"` overrides HLG back to PQ.
    let tm_pq_out = dir.path().join("tm_pq.png");
    let tm_hlg_out = dir.path().join("tm_hlg.png");
    let tm_override_out = dir.path().join("tm_override.png");

    for (src, arg, dst) in [
        (&tagged_png, "default", &tm_pq_out),
        (&hlg_png, "default", &tm_hlg_out),
        (&hlg_png, "primaries=9 transfer=16 matrix=0 full_range=true", &tm_override_out),
    ] {
        let res = Command::new(binary)
            .args([src.to_str().unwrap(), "-tonemap", arg, dst.to_str().unwrap()])
            .output()
            .expect("tonemap CLI failed");
        assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    }

    let px_pq = image::open(&tm_pq_out).unwrap().to_rgb16();
    let px_hlg = image::open(&tm_hlg_out).unwrap().to_rgb16();
    let px_override = image::open(&tm_override_out).unwrap().to_rgb16();
    assert_ne!(
        px_pq.as_raw(),
        px_hlg.as_raw(),
        "auto-detected PQ vs HLG must produce distinct output"
    );
    assert_eq!(
        px_pq.as_raw(),
        px_override.as_raw(),
        "overriding HLG to PQ must match auto-detected PQ output"
    );

    // 5. JPEG round-trip: `-cicp` writes ICC with cicp tag into JPEG, and reading it back
    //    auto-detects `primaries=9 transfer=16 matrix=0 full_range=true`.
    let hdr_jpg = dir.path().join("hdr_pq.jpg");
    let res_jpg = Command::new(binary)
        .args([tagged_png.to_str().unwrap(), hdr_jpg.to_str().unwrap()])
        .output()
        .expect("PNG -> JPEG with cICP failed");
    assert!(res_jpg.status.success(), "stderr: {}", String::from_utf8_lossy(&res_jpg.stderr));
    let jpg_bytes = std::fs::read(&hdr_jpg).unwrap();
    assert_eq!(
        wondermagick::cicp::detect_jpeg_cicp(&jpg_bytes, None),
        Some(wondermagick::cicp::Cicp::BT2020_PQ)
    );
}

#[cfg(feature = "raw")]
#[test]
fn cli_raw_decoding_16bit_default_preview_flag_and_options() {
    use image::codecs::jpeg::JpegEncoder;

    fn build_cli_test_dng() -> Vec<u8> {
        let make_jpg = |w: u32, h: u32, rgb: [u8; 3]| -> Vec<u8> {
            let img = image::RgbImage::from_pixel(w, h, image::Rgb(rgb));
            let mut out = Vec::new();
            img.write_with_encoder(JpegEncoder::new_with_quality(&mut out, 95)).unwrap();
            out
        };
        let full_jpg = make_jpg(24, 16, [220, 30, 30]);
        let thumb_jpg = make_jpg(8, 6, [30, 30, 220]);

        let (sensor_w, sensor_h) = (16u32, 12u32);
        let mut raw_strip = Vec::with_capacity((sensor_w * sensor_h * 2) as usize);
        for y in 0..sensor_h {
            for x in 0..sensor_w {
                let v = (3000 + ((x * 317 + y * 211) % 8000)) as u16;
                raw_strip.extend_from_slice(&v.to_le_bytes());
            }
        }

        struct Entry {
            tag: u16,
            ty: u16,
            count: u32,
            data: Vec<u8>,
        }
        fn push(e: &mut Vec<Entry>, tag: u16, ty: u16, count: u32, data: Vec<u8>) {
            e.push(Entry { tag, ty, count, data });
        }
        fn write_ifd(buf: &mut Vec<u8>, mut entries: Vec<Entry>) -> u32 {
            while !buf.len().is_multiple_of(4) {
                buf.push(0);
            }
            entries.sort_by_key(|e| e.tag);
            let off = buf.len() as u32;
            let table_end = buf.len() + 2 + entries.len() * 12 + 4;
            let mut extra = Vec::new();
            buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for e in entries {
                buf.extend_from_slice(&e.tag.to_le_bytes());
                buf.extend_from_slice(&e.ty.to_le_bytes());
                buf.extend_from_slice(&e.count.to_le_bytes());
                if e.data.len() <= 4 {
                    let mut inline = [0u8; 4];
                    inline[..e.data.len()].copy_from_slice(&e.data);
                    buf.extend_from_slice(&inline);
                } else {
                    while !(table_end + extra.len()).is_multiple_of(4) {
                        extra.push(0);
                    }
                    buf.extend_from_slice(&((table_end + extra.len()) as u32).to_le_bytes());
                    extra.extend_from_slice(&e.data);
                }
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&extra);
            off
        }

        let mut buf = b"II\x2a\x00\x00\x00\x00\x00".to_vec();
        let append = |buf: &mut Vec<u8>, data: &[u8]| -> (u32, u32) {
            while !buf.len().is_multiple_of(4) {
                buf.push(0);
            }
            let off = buf.len() as u32;
            buf.extend_from_slice(data);
            (off, data.len() as u32)
        };
        let (fj_off, fj_len) = append(&mut buf, &full_jpg);
        let (tj_off, tj_len) = append(&mut buf, &thumb_jpg);
        let (raw_off, raw_len) = append(&mut buf, &raw_strip);

        let mut raw_ifd = Vec::new();
        push(&mut raw_ifd, 254, 4, 1, 0u32.to_le_bytes().to_vec());
        push(&mut raw_ifd, 256, 4, 1, sensor_w.to_le_bytes().to_vec());
        push(&mut raw_ifd, 257, 4, 1, sensor_h.to_le_bytes().to_vec());
        push(&mut raw_ifd, 258, 3, 1, 16u16.to_le_bytes().to_vec());
        push(&mut raw_ifd, 259, 3, 1, 1u16.to_le_bytes().to_vec());
        push(&mut raw_ifd, 262, 3, 1, 32803u16.to_le_bytes().to_vec());
        push(&mut raw_ifd, 273, 4, 1, raw_off.to_le_bytes().to_vec());
        push(&mut raw_ifd, 277, 3, 1, 1u16.to_le_bytes().to_vec());
        push(&mut raw_ifd, 278, 4, 1, sensor_h.to_le_bytes().to_vec());
        push(&mut raw_ifd, 279, 4, 1, raw_len.to_le_bytes().to_vec());
        push(&mut raw_ifd, 33421, 3, 2, [2u16, 2].iter().flat_map(|v| v.to_le_bytes()).collect());
        push(&mut raw_ifd, 33422, 1, 4, vec![0, 1, 1, 2]);
        push(&mut raw_ifd, 50714, 4, 1, 0u32.to_le_bytes().to_vec());
        push(&mut raw_ifd, 50717, 4, 1, 16383u32.to_le_bytes().to_vec());
        let raw_ifd_off = write_ifd(&mut buf, raw_ifd);

        let mut thumb_ifd = Vec::new();
        push(&mut thumb_ifd, 254, 4, 1, 1u32.to_le_bytes().to_vec());
        push(&mut thumb_ifd, 256, 4, 1, 8u32.to_le_bytes().to_vec());
        push(&mut thumb_ifd, 257, 4, 1, 6u32.to_le_bytes().to_vec());
        push(&mut thumb_ifd, 259, 3, 1, 7u16.to_le_bytes().to_vec());
        push(&mut thumb_ifd, 262, 3, 1, 6u16.to_le_bytes().to_vec());
        push(&mut thumb_ifd, 273, 4, 1, tj_off.to_le_bytes().to_vec());
        push(&mut thumb_ifd, 279, 4, 1, tj_len.to_le_bytes().to_vec());
        let thumb_ifd_off = write_ifd(&mut buf, thumb_ifd);

        let mut ifd0 = Vec::new();
        push(&mut ifd0, 254, 4, 1, 1u32.to_le_bytes().to_vec());
        push(&mut ifd0, 256, 4, 1, 24u32.to_le_bytes().to_vec());
        push(&mut ifd0, 257, 4, 1, 16u32.to_le_bytes().to_vec());
        push(&mut ifd0, 259, 3, 1, 7u16.to_le_bytes().to_vec());
        push(&mut ifd0, 262, 3, 1, 6u16.to_le_bytes().to_vec());
        push(&mut ifd0, 271, 2, 8, b"TestCam\0".to_vec());
        push(&mut ifd0, 272, 2, 9, b"SynthDNG\0".to_vec());
        push(&mut ifd0, 273, 4, 1, fj_off.to_le_bytes().to_vec());
        push(&mut ifd0, 274, 3, 1, 6u16.to_le_bytes().to_vec()); // Rotate90
        push(&mut ifd0, 279, 4, 1, fj_len.to_le_bytes().to_vec());
        let sub_ifds: Vec<u8> =
            [raw_ifd_off, thumb_ifd_off].iter().flat_map(|v| v.to_le_bytes()).collect();
        push(&mut ifd0, 330, 4, 2, sub_ifds);
        push(&mut ifd0, 50706, 1, 4, vec![1, 4, 0, 0]);
        let cm1: Vec<u8> = [10000i32, 0, 0, 0, 10000, 0, 0, 0, 10000]
            .iter()
            .flat_map(|&n| [n.to_le_bytes(), 10000i32.to_le_bytes()].concat())
            .collect();
        push(&mut ifd0, 50721, 10, 9, cm1);
        let neutral: Vec<u8> = [1u32; 6].iter().flat_map(|v| v.to_le_bytes()).collect();
        push(&mut ifd0, 50728, 5, 3, neutral);
        push(&mut ifd0, 50778, 3, 1, 21u16.to_le_bytes().to_vec());
        let ifd0_off = write_ifd(&mut buf, ifd0);
        buf[4..8].copy_from_slice(&ifd0_off.to_le_bytes());
        buf
    }

    let binary = env!("CARGO_BIN_EXE_wm-convert");
    let dir = tempfile::tempdir().unwrap();
    let dng_path = dir.path().join("shot.dng");
    std::fs::write(&dng_path, build_cli_test_dng()).unwrap();

    // 1. Default 16-bit decode to PNG: preserves 16-bit RGB, applies Rotate90 (12x16),
    //    writes flashraw's ICC profile, and does NOT inject a PNG cICP chunk.
    let out_default = dir.path().join("default_16bit.png");
    let res = Command::new(binary)
        .args([dng_path.to_str().unwrap(), out_default.to_str().unwrap()])
        .output()
        .expect("default RAW decode CLI failed");
    assert!(res.status.success(), "stderr: {}", String::from_utf8_lossy(&res.stderr));
    let decoded = image::open(&out_default).unwrap();
    assert_eq!((decoded.width(), decoded.height()), (12, 16));
    assert_eq!(decoded.color(), image::ColorType::Rgb16);
    let png_bytes = std::fs::read(&out_default).unwrap();
    assert!(png_bytes.windows(4).any(|w| w == b"iCCP"), "expected flashraw ICC profile in PNG");
    assert!(
        !png_bytes.windows(4).any(|w| w == b"cICP"),
        "wondermagick must not emit cICP chunk for flashraw-decoded RAW"
    );

    // 2. `-raw-preview` flag extracts oriented embedded full JPEG preview (16x24, red).
    let out_preview = dir.path().join("preview.png");
    let res_prev = Command::new(binary)
        .args(["-raw-preview", dng_path.to_str().unwrap(), out_preview.to_str().unwrap()])
        .output()
        .expect("-raw-preview CLI failed");
    assert!(res_prev.status.success(), "stderr: {}", String::from_utf8_lossy(&res_prev.stderr));
    let prev_img = image::open(&out_preview).unwrap().to_rgb8();
    assert_eq!((prev_img.width(), prev_img.height()), (16, 24));
    let px = prev_img.get_pixel(8, 12).0;
    assert!(px[0] > 180 && px[2] < 80, "expected red embedded preview, got {px:?}");

    // 3. `-define raw:preview=thumbnail` extracts oriented embedded thumbnail (6x8, blue).
    let out_thumb = dir.path().join("thumb.png");
    let res_thumb = Command::new(binary)
        .args([
            "-define",
            "raw:preview=thumbnail",
            dng_path.to_str().unwrap(),
            out_thumb.to_str().unwrap(),
        ])
        .output()
        .expect("-define raw:preview=thumbnail CLI failed");
    assert!(res_thumb.status.success(), "stderr: {}", String::from_utf8_lossy(&res_thumb.stderr));
    let thumb_img = image::open(&out_thumb).unwrap().to_rgb8();
    assert_eq!((thumb_img.width(), thumb_img.height()), (6, 8));
    let tpx = thumb_img.get_pixel(3, 4).0;
    assert!(tpx[2] > 180 && tpx[0] < 80, "expected blue embedded thumbnail, got {tpx:?}");

    // 4. `-raw` options (demosaic=half-size, color-space=display-p3, exposure=1.0, stats=true).
    let out_opts = dir.path().join("opts.png");
    let res_opts = Command::new(binary)
        .args([
            "-raw",
            "demosaic=half-size,color-space=display-p3,exposure=1.0,stats=true",
            dng_path.to_str().unwrap(),
            out_opts.to_str().unwrap(),
        ])
        .output()
        .expect("-raw options CLI failed");
    assert!(res_opts.status.success(), "stderr: {}", String::from_utf8_lossy(&res_opts.stderr));
    let stderr = String::from_utf8_lossy(&res_opts.stderr);
    assert!(stderr.contains("flashraw:"), "expected stats on stderr, got: {stderr}");
    let opts_img = image::open(&out_opts).unwrap();
    assert_eq!((opts_img.width(), opts_img.height()), (6, 8));

    // 5. `-list raw` documents RAW options cleanly.
    let res_list =
        Command::new(binary).args(["-list", "raw"]).output().expect("-list raw CLI failed");
    assert!(res_list.status.success());
    let stdout = String::from_utf8_lossy(&res_list.stdout);
    assert!(stdout.contains("rgb16") && stdout.contains("preview") && stdout.contains("demosaic"));
}
