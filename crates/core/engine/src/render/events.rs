//! What a renderer reports to the map it renders: frames, resource errors,
//! missing images, glyph and tile activity. The renderer pushes the events
//! into the map's [`RendererEvents`] queue, and the map handles them when it
//! drains the queue.

use std::sync::Arc;

pub use mln_gfx::rendering_stats::RenderingStats;
use mln_style::error::Error;
use mln_style::time::Instant;

use crate::camera::Elevation;
use crate::exec::event_queue::EventQueue;
use crate::render::update_parameters::{StillImageId, UpdateId};
pub use crate::text::font_stack::FontStack;
pub use crate::text::glyph::GlyphRange;
use crate::tile::DataTileID;
pub use crate::tile_store::TileOperation;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum RenderMode {
    Partial,
    Full,
}

/// When the map next changes without a new command.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Repaint {
    /// Nothing changes until a command or an arriving resource asks for a
    /// frame.
    #[default]
    Idle,
    /// Transitions or animations still run: the next frame follows at once.
    Now,
    /// The map changes next on its own at this instant: a layer's deadline,
    /// a drape's settle or pool cleanup, or a symbol placement.
    At(Instant),
}

impl Repaint {
    /// The request of a plugin's evaluation: [`Now`](Self::Now) when it needs
    /// a repaint, else [`At`](Self::At) its deadline if it has one.
    #[must_use]
    pub fn from_plugin(needs_repaint: bool, at: Option<Instant>) -> Repaint {
        if needs_repaint { Repaint::Now } else { at.map_or(Repaint::Idle, Repaint::At) }
    }

    /// The request that is due first: [`Now`](Self::Now) over any instant,
    /// the earlier of two instants, and [`Idle`](Self::Idle) for neither.
    #[must_use]
    pub fn merge(self, other: Repaint) -> Repaint {
        match (self, other) {
            (Repaint::Now, _) | (_, Repaint::Now) => Repaint::Now,
            (Repaint::At(a), Repaint::At(b)) => Repaint::At(a.min(b)),
            (Repaint::At(at), Repaint::Idle) | (Repaint::Idle, Repaint::At(at)) => Repaint::At(at),
            (Repaint::Idle, Repaint::Idle) => Repaint::Idle,
        }
    }
}

/// An event of a renderer.
#[derive(Clone, Debug)]
pub enum RendererEvent {
    /// The renderer needs a new frame, as when a tile arrived.
    Invalidate,
    /// A resource failed to load or parse.
    ResourceError(Error),
    /// The session failed while this still image was waiting for a frame.
    StillImageFailed {
        request: StillImageId,
        error: Error,
    },
    /// The renderer is about to draw its first frame.
    RenderMapStarted,
    /// The renderer is about to draw a frame.
    RenderFrameStarted,
    /// The renderer drew a frame.
    RenderFrameFinished {
        /// `Full` when everything the frame shows has loaded and its camera
        /// stood as it would on the terrain's current ground
        /// ([`UpdateParameters::elevation`]), though some of it may have
        /// failed to draw (`error`).
        ///
        /// [`UpdateParameters::elevation`]: crate::UpdateParameters::elevation
        mode: RenderMode,
        /// What the map does next without a command: [`Repaint::Now`] while
        /// transitions still run, [`Repaint::At`] when it changes next on its
        /// own: a layer's deadline, a drape's settle or pool cleanup, or
        /// placement.
        repaint: Repaint,
        placement_changed: bool,
        /// The still image request of the update that the frame drew, or
        /// `None` when the update requested none. Only a frame of the
        /// request's own updates completes it, not one of an earlier update
        /// that a renderer on another thread drew late.
        still_image: Option<StillImageId>,
        /// The [`update_id`] of the update that the frame drew.
        ///
        /// [`update_id`]: crate::UpdateParameters::update_id
        update_id: UpdateId,
        /// The context's counters after the frame.
        stats: Arc<RenderingStats>,
        /// Why the frame failed on the GPU, if it did
        /// ([`DrawnFrame::error`](crate::DrawnFrame::error)): its image
        /// lacks what failed.
        error: Option<Error>,
    },
    /// The ground of the terrain changed: the tiles that draw it, or the DEM
    /// data they read; or it comes again for an update that carried a
    /// ground that differs from it at the view's center. `None` once terrain
    /// stops drawing, and for an update that carries a ground while terrain
    /// doesn't draw. It comes before the frame of its update finishes. The
    /// map's camera stands on it, and the map answers it with an update that
    /// carries it ([`UpdateParameters::elevation`]), which a still image
    /// waits for.
    ///
    /// [`UpdateParameters::elevation`]: crate::UpdateParameters::elevation
    TerrainElevation(Option<Arc<dyn Elevation>>),
    /// The renderer drew its first frame with everything loaded.
    RenderMapFinished,
    /// A layer uses an image that the style lacks. The renderer lays out
    /// without it until an update adds it.
    StyleImageMissing(String),
    /// These images were requested before, and no layer uses them anymore.
    UnusedStyleImages(Vec<String>),
    GlyphsRequested {
        font_stack: FontStack,
        range: GlyphRange,
    },
    GlyphsLoaded {
        font_stack: FontStack,
        range: GlyphRange,
    },
    /// A glyph range of a font stack failed to load or parse.
    GlyphsError {
        font_stack: FontStack,
        range: GlyphRange,
        error: Error,
    },
    /// A tile of the source `source_id` went through `op`: a request, a
    /// response, the start or end of its parse, an error or a cancel. `error`
    /// is populated when `op` is [`TileOperation::Error`].
    TileAction {
        op: TileOperation,
        id: DataTileID,
        source_id: String,
        error: Option<Error>,
    },
}

/// The queue a renderer pushes its events to.
pub type RendererEvents = EventQueue<RendererEvent>;

// A renderer on another thread than its map sends it the events.
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<RendererEvent>();
};

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn merge_takes_now_over_the_earlier_instant_over_idle() {
        let early = Instant::now();
        let late = early + Duration::from_secs(1);

        assert_eq!(Repaint::Idle.merge(Repaint::Idle), Repaint::Idle);
        assert_eq!(Repaint::Idle.merge(Repaint::At(late)), Repaint::At(late));
        assert_eq!(Repaint::At(late).merge(Repaint::Idle), Repaint::At(late));
        assert_eq!(Repaint::At(late).merge(Repaint::At(early)), Repaint::At(early));
        assert_eq!(Repaint::At(early).merge(Repaint::At(late)), Repaint::At(early));
        assert_eq!(Repaint::At(early).merge(Repaint::Now), Repaint::Now);
        assert_eq!(Repaint::Now.merge(Repaint::At(early)), Repaint::Now);
        assert_eq!(Repaint::Now.merge(Repaint::Idle), Repaint::Now);
    }
}
