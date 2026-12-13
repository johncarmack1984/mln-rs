/// Whether the map draws frames as it changes or one still image, which a
/// source and a layout load and lay out tiles for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, mln_wire::Wire)]
#[repr(u32)]
pub enum MapMode {
    /// continually updating map
    #[default]
    Continuous,
    /// a once-off still image of an arbitrary viewport
    Static,
    /// a once-off still image of a single tile
    Tile,
}

impl MapMode {
    /// Checks a still request before it is submitted to a map of this mode.
    pub fn check_still_image(self) -> Result<(), mln_style::error::Error> {
        match self {
            Self::Static | Self::Tile => Ok(()),
            Self::Continuous => Err(mln_style::error::Error::invalid_state("the map is not in static or tile mode")),
        }
    }

    /// Checks a repaint request before it is submitted to a map of this mode.
    pub fn check_repaint(self) -> Result<(), mln_style::error::Error> {
        match self {
            Self::Continuous => Ok(()),
            Self::Static | Self::Tile => Err(mln_style::error::Error::invalid_state("map is not in continuous mode")),
        }
    }
}
