//! ImageMagick image-stack manipulation operators:
//! `-clone`/`+clone`, `-delete`/`+delete`, `-swap`/`+swap`, `-reverse`,
//! `-duplicate`, and `-insert`/`+insert`.

use crate::{
    arg_parse_err::ArgParseErr, arg_parsers::FrameSelection, error::MagickError, image::Image,
    wm_err,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StackOperation {
    /// Clone selected indices from the parent stack (inside parentheses) or current stack.
    Clone(FrameSelection),
    /// Delete selected indices from the current stack.
    Delete(FrameSelection),
    /// Swap two indices in the current stack (default: `-2, -1` for `+swap`).
    Swap(i64, i64),
    /// Reverse order of all images in the current stack.
    Reverse,
    /// Duplicate selected images (default: last image `-1`) `count` additional times.
    Duplicate { count: usize, selection: FrameSelection },
    /// Move the last image in the stack to target index (default: `0` for `+insert`).
    Insert(i64),
}

impl StackOperation {
    pub fn parse_clone(s: Option<&str>) -> Result<Self, ArgParseErr> {
        let sel_str = s.unwrap_or("-1");
        let sel =
            FrameSelection::parse(sel_str).map_err(|e| ArgParseErr::with_msg(e.to_string()))?;
        Ok(Self::Clone(sel))
    }

    pub fn parse_delete(s: Option<&str>) -> Result<Self, ArgParseErr> {
        let sel_str = s.unwrap_or("-1");
        let sel =
            FrameSelection::parse(sel_str).map_err(|e| ArgParseErr::with_msg(e.to_string()))?;
        Ok(Self::Delete(sel))
    }

    pub fn parse_swap(s: Option<&str>) -> Result<Self, ArgParseErr> {
        let Some(raw) = s else {
            return Ok(Self::Swap(-2, -1));
        };
        let (a_str, b_str) = raw.trim().split_once(',').ok_or_else(|| {
            ArgParseErr::with_msg("swap expects two comma-separated indices (e.g. 0,1 or 0,-1)")
        })?;
        let a: i64 = a_str
            .trim()
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid swap index `{a_str}`")))?;
        let b: i64 = b_str
            .trim()
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid swap index `{b_str}`")))?;
        Ok(Self::Swap(a, b))
    }

    /// Parses ImageMagick `-duplicate count[,indexes]` (e.g. `2` or `3,0--1`).
    pub fn parse_duplicate(s: &str) -> Result<Self, ArgParseErr> {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(ArgParseErr::with_msg("duplicate requires count[,indexes]"));
        }
        let (count_str, sel_str) = match trimmed.split_once(',') {
            Some((c, rest)) => (c.trim(), rest.trim()),
            None => (trimmed, "-1"),
        };
        let count: usize = count_str
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid duplicate count `{count_str}`")))?;
        let selection =
            FrameSelection::parse(sel_str).map_err(|e| ArgParseErr::with_msg(e.to_string()))?;
        Ok(Self::Duplicate { count, selection })
    }

    pub fn parse_insert(s: Option<&str>) -> Result<Self, ArgParseErr> {
        let Some(raw) = s else {
            return Ok(Self::Insert(0));
        };
        let idx: i64 = raw
            .trim()
            .parse()
            .map_err(|_| ArgParseErr::with_msg(format!("invalid insert index `{raw}`")))?;
        Ok(Self::Insert(idx))
    }

    /// Executes this stack operation against the active `sequence` (and optional `parent_stack`
    /// when inside `( ... )` parentheses).
    pub fn execute(
        &self,
        sequence: &mut Vec<Image>,
        parent_stack: Option<&[Image]>,
    ) -> Result<(), MagickError> {
        match self {
            Self::Clone(sel) => {
                // Inside parentheses `( ... )`, ImageMagick `-clone` / `+clone` copies from the
                // immediately enclosing parent sequence.
                let source = match parent_stack {
                    Some(parent) => parent,
                    None => sequence.as_slice(),
                };
                let indices = sel.resolve(source.len())?;
                let mut clones = Vec::with_capacity(indices.len());
                for idx in indices {
                    clones.push(source[idx].clone());
                }
                sequence.extend(clones);
            }
            Self::Delete(sel) => {
                let indices = sel.resolve(sequence.len())?;
                let mut to_remove = vec![false; sequence.len()];
                for idx in indices {
                    to_remove[idx] = true;
                }
                let mut i = 0usize;
                sequence.retain(|_| {
                    let keep = !to_remove[i];
                    i += 1;
                    keep
                });
            }
            &Self::Swap(raw_a, raw_b) => {
                let a = resolve_single_index(raw_a, sequence.len(), "swap")?;
                let b = resolve_single_index(raw_b, sequence.len(), "swap")?;
                sequence.swap(a, b);
            }
            Self::Reverse => {
                sequence.reverse();
            }
            Self::Duplicate { count, selection } => {
                if *count == 0 {
                    return Ok(());
                }
                let indices = selection.resolve(sequence.len())?;
                let originals: Vec<Image> =
                    indices.into_iter().map(|i| sequence[i].clone()).collect();
                for _ in 0..*count {
                    sequence.extend(originals.iter().cloned());
                }
            }
            &Self::Insert(raw_idx) => {
                if sequence.is_empty() {
                    return Err(wm_err!("-insert requires at least 1 image on the stack"));
                }
                let last = sequence.pop().unwrap();
                let n = sequence.len();
                let pos = if raw_idx < 0 {
                    ((n as i64 + 1) + raw_idx).clamp(0, n as i64) as usize
                } else {
                    (raw_idx as usize).min(n)
                };
                sequence.insert(pos, last);
            }
        }
        Ok(())
    }
}

fn resolve_single_index(raw: i64, len: usize, op: &str) -> Result<usize, MagickError> {
    if len == 0 {
        return Err(wm_err!("-{op} requires images on the stack"));
    }
    let idx = if raw < 0 { len as i64 + raw } else { raw };
    if idx < 0 || idx >= len as i64 {
        return Err(wm_err!("-{op} index {raw} out of bounds (stack has {len} image(s))"));
    }
    Ok(idx as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{FrameMeta, InputProperties};
    use image::{DynamicImage, ExtendedColorType};

    fn make_tagged(w: u32) -> Image {
        Image {
            format: None,
            exif: None,
            xmp: None,
            icc: None,
            cicp: None,
            pixels: DynamicImage::new_rgb8(w, 1),
            properties: InputProperties {
                filename: format!("{w}.png").into(),
                color_type: ExtendedColorType::Rgb8,
            },
            animation: FrameMeta::default(),
        }
    }

    fn widths(seq: &[Image]) -> Vec<u32> {
        seq.iter().map(|i| i.pixels.width()).collect()
    }

    #[test]
    fn stack_ops_clone_delete_swap_reverse_duplicate_insert() {
        let mut seq = vec![make_tagged(1), make_tagged(2), make_tagged(3)];

        // +clone duplicates last
        StackOperation::parse_clone(None).unwrap().execute(&mut seq, None).unwrap();
        assert_eq!(widths(&seq), vec![1, 2, 3, 3]);

        // -delete -1 removes last
        StackOperation::parse_delete(None).unwrap().execute(&mut seq, None).unwrap();
        assert_eq!(widths(&seq), vec![1, 2, 3]);

        // +swap swaps last two
        StackOperation::parse_swap(None).unwrap().execute(&mut seq, None).unwrap();
        assert_eq!(widths(&seq), vec![1, 3, 2]);

        // -reverse reverses entire sequence
        StackOperation::Reverse.execute(&mut seq, None).unwrap();
        assert_eq!(widths(&seq), vec![2, 3, 1]);

        // +insert moves last image to front (index 0)
        StackOperation::parse_insert(None).unwrap().execute(&mut seq, None).unwrap();
        assert_eq!(widths(&seq), vec![1, 2, 3]);

        // -duplicate 2,0 duplicates index 0 twice
        StackOperation::parse_duplicate("2,0").unwrap().execute(&mut seq, None).unwrap();
        assert_eq!(widths(&seq), vec![1, 2, 3, 1, 1]);

        // Inside parentheses: +clone copies from parent stack
        let mut sub = Vec::new();
        StackOperation::parse_clone(Some("1-2")).unwrap().execute(&mut sub, Some(&seq)).unwrap();
        assert_eq!(widths(&sub), vec![2, 3]);
    }
}
