use crate::{error::MagickError, image::Image};
use image::DynamicImage;
use rayon::prelude::*;
use std::collections::HashSet;

/// Count the number of unique colors (RGB, ignoring alpha) in the image
/// and print the result to stdout.
/// Uses rayon parallel fold/reduce with HashSets for maximum throughput.
pub fn countcolors(image: &mut Image) -> Result<(), MagickError> {
    let unique_count = match &image.pixels {
        // 16-bit grayscale path: exact u16 values via direct 65536-entry bitset
        DynamicImage::ImageLuma16(buf) => {
            let mut seen = vec![false; 65536];
            for &v in buf.as_raw() {
                seen[usize::from(v)] = true;
            }
            seen.into_iter().filter(|&b| b).count()
        }
        DynamicImage::ImageLumaA16(buf) => {
            let mut seen = vec![false; 65536];
            for px in buf.as_raw().as_chunks::<2>().0 {
                seen[usize::from(px[0])] = true;
            }
            seen.into_iter().filter(|&b| b).count()
        }
        // 16-bit color path: pack into u64 to prevent truncating data
        DynamicImage::ImageRgb16(_) | DynamicImage::ImageRgba16(_) => {
            let rgba = image.pixels.to_rgba16();
            let raw = rgba.as_raw();

            raw.par_chunks_exact(4)
                .fold(HashSet::<u64>::new, |mut set, px| {
                    let packed = (px[0] as u64) | ((px[1] as u64) << 16) | ((px[2] as u64) << 32);
                    set.insert(packed);
                    set
                })
                .reduce(HashSet::<u64>::new, |mut a, b| {
                    if a.len() >= b.len() {
                        a.extend(b);
                        a
                    } else {
                        let mut b = b;
                        b.extend(a);
                        b
                    }
                })
                .len()
        }
        // 32-bit float color path: pack bit patterns
        DynamicImage::ImageRgb32F(buf) => buf
            .as_raw()
            .par_chunks_exact(3)
            .fold(HashSet::<[u32; 3]>::new, |mut set, px| {
                set.insert([px[0].to_bits(), px[1].to_bits(), px[2].to_bits()]);
                set
            })
            .reduce(HashSet::<[u32; 3]>::new, |mut a, b| {
                if a.len() >= b.len() {
                    a.extend(b);
                    a
                } else {
                    let mut b = b;
                    b.extend(a);
                    b
                }
            })
            .len(),
        DynamicImage::ImageRgba32F(buf) => buf
            .as_raw()
            .par_chunks_exact(4)
            .fold(HashSet::<[u32; 3]>::new, |mut set, px| {
                set.insert([px[0].to_bits(), px[1].to_bits(), px[2].to_bits()]);
                set
            })
            .reduce(HashSet::<[u32; 3]>::new, |mut a, b| {
                if a.len() >= b.len() {
                    a.extend(b);
                    a
                } else {
                    let mut b = b;
                    b.extend(a);
                    b
                }
            })
            .len(),
        // 8-bit path: pack into u32 for maximum hash/memory efficiency
        _ => {
            let rgba = image.pixels.to_rgba8();
            let raw = rgba.as_raw();

            raw.par_chunks_exact(4)
                .fold(HashSet::<u32>::new, |mut set, px| {
                    let packed = (px[0] as u32) | ((px[1] as u32) << 8) | ((px[2] as u32) << 16);
                    set.insert(packed);
                    set
                })
                .reduce(HashSet::<u32>::new, |mut a, b| {
                    if a.len() >= b.len() {
                        a.extend(b);
                        a
                    } else {
                        let mut b = b;
                        b.extend(a);
                        b
                    }
                })
                .len()
        }
    };

    println!("{}", unique_count);
    Ok(())
}
