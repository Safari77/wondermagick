//! Parsers for specific command-line argument formats,
//! e.g. <https://www.imagemagick.org/Magick++/Geometry.html>

mod color;
pub use color::*;
mod colorspace;
pub use colorspace::*;
mod crop;
pub use crop::*;
mod encoder_options;
pub use encoder_options::*;
mod resize;
pub use resize::*;
mod geometry;
pub use geometry::*;
mod geometry_ext;
use geometry_ext::*;
mod gravity;
pub use gravity::*;
mod filename;
pub use filename::*;
mod fuzz;
pub use fuzz::*;
mod numbers;
pub use numbers::*;
mod identify_format;
pub use identify_format::{IdentifyFormat, Token, Var};
mod limits;
pub use limits::*;
mod raw;
pub use raw::*;
mod filter;
pub use filter::*;
mod blur_geometry;
pub use blur_geometry::*;
mod grayscale_method;
pub use grayscale_method::*;
mod unsharpen_geometry;
pub use unsharpen_geometry::*;
