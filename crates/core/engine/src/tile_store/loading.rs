//! What the engine keeps of a tile's loading, beside its origin's state of
//! it. Each load takes a value of the source's counter, and its replies
//! arrive in the store's inbox naming it; the store hands one to the tile
//! only while that load is the tile's latest.

use std::any::Any;

use crate::storage::chrono::Timestamp;
use crate::storage::resource::RequestOrder;
use crate::tile_store::tile::{TileLoadOrder, TileNecessity};

/// What a tile's origin says of the times of its data: when it was
/// modified, when it expires, and until when it may be shown at all, which
/// the cache keeps to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TileTimes {
    /// When the data was last modified, if known.
    pub modified: Option<Timestamp>,
    /// When the data stops being fresh; `None` if it never does, or isn't
    /// known.
    pub expires: Option<Timestamp>,
    /// When the data may no longer be shown until its origin loads it
    /// again; `None` if it always may. A tile in the cache whose time has
    /// come goes as the view needs it again, rather than show its data,
    /// and a new tile loads in its place.
    pub usable_until: Option<Timestamp>,
}

impl TileTimes {
    /// Whether the data may still be shown at `now`.
    pub(crate) fn is_usable(&self, now: Timestamp) -> bool {
        self.usable_until.is_none_or(|until| until > now)
    }
}

/// Where a tile's latest load stands, independent of what the tile shows and
/// what its worker pipeline is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoadStatus {
    /// Waiting for first answer, an explicit refresh (`reload`), or a retry.
    Loading,
    /// Origin delivered data/empty/missing or kept existing data.
    Ready,
    /// Last load or worker job failed. `retrying` = `fail_retrying` (cache evicts non-renderable).
    Failed { retrying: bool },
}

/// Which tiles may stand in for a non-renderable tile during cover planning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum StandIn {
    /// Normal tile: children or any ancestor may stand in while non-renderable.
    #[default]
    Normal,
    /// Source confirmed no tile here: no children/prefetched stand-ins; only ancestors
    /// down to `lowest_zoom` (or any ancestor if `None`) may stand in.
    Missing { lowest_zoom: Option<u8> },
}

impl StandIn {
    /// Parent zooms eligible to serve the read, nearest first.
    pub(crate) fn parent_zooms(self, zoom: u8, source_min: u8, max_overscale: Option<u8>) -> impl Iterator<Item = u8> {
        let lowest = match self {
            Self::Missing { lowest_zoom: Some(z) } => z.max(source_min),
            _ => source_min,
        };
        let start = max_overscale.map_or(lowest, |max| lowest.max(zoom.saturating_sub(max)));
        (start..zoom).rev()
    }
}

/// A tile's loading: what the cover asks of it, its latest load, and its
/// origin's state of it.
pub(crate) struct Load {
    /// How much the cover last needed the tile; `None` until assigned.
    pub(crate) necessity: Option<TileNecessity>,
    /// When the tile's requests start among those waiting, shared with
    /// them.
    pub(crate) order: RequestOrder,
    /// The load whose replies apply.
    pub(crate) current: Option<u64>,
    /// Where the tile's latest load stands.
    pub(crate) status: LoadStatus,
    /// Which tiles may stand in while this tile is non-renderable.
    pub(crate) stand_in: StandIn,
    /// The tile has done what it can while optional.
    pub(crate) tried_optional: bool,
    /// The `TileOrigin::source_version` this tile has caught up to.
    pub(crate) source_version: u64,
    pub(crate) times: TileTimes,
    /// The origin's state of the tile: `None` until the origin starts the
    /// tile, and while one of its hooks has it.
    pub(crate) state: Option<Box<dyn Any>>,
}

impl Load {
    /// A new tile's loading, whose requests wait behind every other tile's
    /// until a cover retains it.
    pub(crate) fn new() -> Self {
        let order = RequestOrder::default();
        order.set(TileLoadOrder::UNWANTED.value());
        Load {
            necessity: None,
            order,
            current: None,
            status: LoadStatus::Loading,
            stand_in: StandIn::Normal,
            tried_optional: false,
            source_version: 0,
            times: TileTimes::default(),
            state: None,
        }
    }

    /// How much the cover currently needs the tile (`Optional` before first assignment).
    pub(crate) fn necessity(&self) -> TileNecessity {
        self.necessity.unwrap_or(TileNecessity::Optional)
    }

    /// Whether the tile's latest load has answered (ready or failed), rather
    /// than still waiting for an answer.
    pub(crate) fn is_settled(&self) -> bool {
        !matches!(self.status, LoadStatus::Loading)
    }

    /// Whether the origin's last word on the tile was `fail_retrying`: the
    /// cache evicts such a non-renderable tile rather than wait out a retry.
    pub(crate) fn is_failed_retrying(&self) -> bool {
        matches!(self.status, LoadStatus::Failed { retrying: true })
    }

    /// Whether the replies of load `load` apply.
    pub(crate) fn awaits(&self, load: u64) -> bool {
        self.current == Some(load)
    }

    /// Sets when the tile's network request starts among those waiting,
    /// including one that waits now.
    pub(crate) fn set_order(&self, order: TileLoadOrder) {
        self.order.set(order.value());
    }
}
