use std::io::{Cursor, Seek, Write};

use image::codecs::tiff::TiffEncoder;

use crate::encoders::common::{apply_bit_depth, write_metadata};
use crate::{error::MagickError, image::Image, plan::Modifiers, wm_err, wm_try};

pub fn encode<W: Write + Seek>(
    image: &Image,
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    let mut encoder = TiffEncoder::new(writer);
    write_metadata(&mut encoder, image);
    let pixels = apply_bit_depth(&image.pixels, modifiers.depth);
    wm_try!(pixels.write_with_encoder(encoder));
    Ok(())
}

fn tiff_type_size(field_type: u16) -> Option<usize> {
    match field_type {
        1 | 2 | 6 | 7 => Some(1), // BYTE, ASCII, SBYTE, UNDEFINED
        3 | 8 => Some(2),         // SHORT, SSHORT
        4 | 9 | 11 => Some(4),    // LONG, SLONG, FLOAT
        5 | 10 | 12 => Some(8),   // RATIONAL, SRATIONAL, DOUBLE
        _ => None,
    }
}

fn read_u16_end(buf: &[u8], off: usize, le: bool) -> Result<u16, MagickError> {
    let b: [u8; 2] = buf
        .get(off..off + 2)
        .ok_or_else(|| wm_err!("truncated TIFF while merging pages"))?
        .try_into()
        .unwrap();
    Ok(if le { u16::from_le_bytes(b) } else { u16::from_be_bytes(b) })
}

fn read_u32_end(buf: &[u8], off: usize, le: bool) -> Result<u32, MagickError> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or_else(|| wm_err!("truncated TIFF while merging pages"))?
        .try_into()
        .unwrap();
    Ok(if le { u32::from_le_bytes(b) } else { u32::from_be_bytes(b) })
}

fn write_u32_end(buf: &mut [u8], off: usize, val: u32, le: bool) {
    let b = if le { val.to_le_bytes() } else { val.to_be_bytes() };
    buf[off..off + 4].copy_from_slice(&b);
}

/// Relocates all byte offsets inside a single-page classic TIFF buffer by `delta`, returning
/// `(relocated_ifd_offset, offset_of_next_ifd_pointer_in_final_file)`.
fn relocate_single_page_tiff(
    page: &mut [u8],
    le: bool,
    delta: u32,
) -> Result<(u32, usize), MagickError> {
    let orig_ifd = read_u32_end(page, 4, le)? as usize;
    let count = usize::from(read_u16_end(page, orig_ifd, le)?);
    let entries_start = orig_ifd + 2;

    for i in 0..count {
        let entry_off = entries_start + i * 12;
        let tag = read_u16_end(page, entry_off, le)?;
        let ftype = read_u16_end(page, entry_off + 2, le)?;
        let fcount = read_u32_end(page, entry_off + 4, le)? as usize;
        let type_sz = tiff_type_size(ftype).unwrap_or(1);
        let total_bytes = type_sz.saturating_mul(fcount);

        // Tags whose values themselves are file offsets (StripOffsets=273, TileOffsets=324,
        // SubIFDs=330, ExifIFD=34665, GPSIFD=34853).
        let is_offset_tag = matches!(tag, 273 | 324 | 330 | 34665 | 34853);

        if total_bytes > 4 {
            let old_ptr = read_u32_end(page, entry_off + 8, le)?;
            let new_ptr = old_ptr
                .checked_add(delta)
                .ok_or_else(|| wm_err!("multi-page TIFF exceeds 4 GiB"))?;
            write_u32_end(page, entry_off + 8, new_ptr, le);

            if is_offset_tag && ftype == 4 {
                // Relocate each u32 offset in the pointed-to array.
                let arr_off = old_ptr as usize;
                for j in 0..fcount {
                    let elem_off = arr_off + j * 4;
                    let old_v = read_u32_end(page, elem_off, le)?;
                    let new_v = old_v
                        .checked_add(delta)
                        .ok_or_else(|| wm_err!("multi-page TIFF exceeds 4 GiB"))?;
                    write_u32_end(page, elem_off, new_v, le);
                }
            }
        } else if is_offset_tag {
            if ftype == 4 && fcount == 1 {
                let old_v = read_u32_end(page, entry_off + 8, le)?;
                let new_v = old_v
                    .checked_add(delta)
                    .ok_or_else(|| wm_err!("multi-page TIFF exceeds 4 GiB"))?;
                write_u32_end(page, entry_off + 8, new_v, le);
            } else if ftype == 3 && fcount == 1 {
                // Upgrade inline SHORT offset to LONG so relocated offsets beyond 64 KiB stay valid.
                let old_v = u32::from(read_u16_end(page, entry_off + 8, le)?);
                let new_v = old_v
                    .checked_add(delta)
                    .ok_or_else(|| wm_err!("multi-page TIFF exceeds 4 GiB"))?;
                let long_type = if le { 4u16.to_le_bytes() } else { 4u16.to_be_bytes() };
                page[entry_off + 2..entry_off + 4].copy_from_slice(&long_type);
                write_u32_end(page, entry_off + 8, new_v, le);
            }
        }
    }

    let next_ifd_ptr_in_page = entries_start + count * 12;
    let relocated_ifd = (orig_ifd as u32)
        .checked_add(delta)
        .ok_or_else(|| wm_err!("multi-page TIFF exceeds 4 GiB"))?;
    let next_ifd_ptr_in_final = next_ifd_ptr_in_page
        .checked_add(delta as usize)
        .ok_or_else(|| wm_err!("multi-page TIFF exceeds 4 GiB"))?;
    Ok((relocated_ifd, next_ifd_ptr_in_final))
}

/// Encodes a sequence of images as a multi-page TIFF by chaining each page's IFD.
pub fn encode_sequence<W: Write + Seek>(
    images: &[Image],
    writer: &mut W,
    modifiers: &Modifiers,
) -> Result<(), MagickError> {
    if images.is_empty() {
        return Err(wm_err!("no pages to encode as TIFF"));
    }
    if images.len() == 1 {
        return encode(&images[0], writer, modifiers);
    }

    // Encode page 0 directly as the base TIFF buffer.
    let mut merged = Vec::new();
    {
        let mut cursor = Cursor::new(&mut merged);
        encode(&images[0], &mut cursor, modifiers)?;
    }

    if merged.len() < 8 {
        return Err(wm_err!("invalid TIFF output for page 0"));
    }
    let le = match &merged[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Err(wm_err!("unrecognized TIFF byte order")),
    };
    let page0_ifd = read_u32_end(&merged, 4, le)? as usize;
    let page0_count = usize::from(read_u16_end(&merged, page0_ifd, le)?);
    let mut prev_next_ifd_ptr = page0_ifd + 2 + page0_count * 12;

    for page_img in &images[1..] {
        let mut page_buf = Vec::new();
        {
            let mut cursor = Cursor::new(&mut page_buf);
            encode(page_img, &mut cursor, modifiers)?;
        }
        if page_buf.len() < 8 || page_buf[0..2] != merged[0..2] {
            return Err(wm_err!("TIFF page byte-order mismatch while merging pages"));
        }

        // Pad `merged` to 4-byte alignment before appending the page payload (bytes [8..]).
        while merged.len() % 4 != 0 {
            merged.push(0);
        }
        let delta = u32::try_from(merged.len() - 8)
            .map_err(|_| wm_err!("multi-page TIFF exceeds 4 GiB"))?;

        let (relocated_ifd, next_ptr_final) = relocate_single_page_tiff(&mut page_buf, le, delta)?;
        write_u32_end(&mut merged, prev_next_ifd_ptr, relocated_ifd, le);
        merged.extend_from_slice(&page_buf[8..]);
        prev_next_ifd_ptr = next_ptr_final;
    }

    wm_try!(writer.write_all(&merged));
    Ok(())
}
