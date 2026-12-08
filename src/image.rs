use image::{DynamicImage, ExtendedColorType, ImageFormat};
use std::ffi::OsString;

use crate::cicp::Cicp;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameMeta {
    /// Delay before advancing to the next frame, in milliseconds (default 100ms = 10 centiseconds).
    pub delay_ms: u32,
    /// Optional loop count (`Some(0)` = infinite loop, `Some(n)` = loop `n` times, `None` = default).
    pub loop_count: Option<u16>,
}

impl Default for FrameMeta {
    fn default() -> Self {
        Self { delay_ms: 100, loop_count: None }
    }
}

#[derive(Debug, Clone)]
pub struct InputProperties {
    pub filename: OsString,
    pub color_type: ExtendedColorType,
}

#[derive(Debug, Clone)]
pub struct Image {
    // TODO: ImageFormat only lists the built-in formats, which is why it's an Option.
    // We need the extended format enum with a string for plug-in formats here, but it's not public (yet).
    pub format: Option<ImageFormat>,
    pub exif: Option<Vec<u8>>,
    pub xmp: Option<Vec<u8>>,
    pub icc: Option<Vec<u8>>,
    pub cicp: Option<Cicp>,
    pub pixels: DynamicImage,
    pub properties: InputProperties,
    pub animation: FrameMeta,
}

impl Image {
    /// Refreshes the reportable color type after an operation changes the image color model.
    ///
    /// Decoding may preserve an extended input color type that is not representable in
    /// `DynamicImage`, and `identify` should report that original type until wondermagick changes
    /// the colorspace itself. Color-changing operations such as grayscale, monochrome, and combine
    /// should call this after replacing `pixels`.
    pub fn set_color_type_from_pixels(&mut self) {
        self.properties.color_type = self.pixels.color().into();
    }
}
