//! Initialization that needs to be done on startup

/// Performs any global state initialization that needs to be done before performing image operations
pub fn init() {
    #[cfg(any(
        feature = "otb",
        feature = "pcx",
        feature = "sgi",
        feature = "wbmp",
        feature = "xbm",
        feature = "xpm"
    ))]
    image_extras::register();
}
