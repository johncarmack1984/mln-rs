//! How a tile's data becomes its contents: a geometry tile lays it out, a
//! raster or raster-dem tile decodes its image. Each has at most one job in
//! flight, for one generation of its inputs; `TileMut` drives them.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mln_style::collections::VecSet;
use mln_style::tileset::RasterEncoding;

use crate::image::image_store::ImageWait;
use crate::layer::tile_layout::{Dependencies, LayoutParams};
use crate::source::TileKind;
use crate::storage::Data;
use crate::text::glyph_store::GlyphWait;
use crate::tile::TileData;
use crate::tile_store::contents::Answer;
use crate::tile_store::layer_resources::LayerResourceWait;
use crate::worker::job::{DataKey, JobId, JobResult, SourceKey, SourceStyle};
use crate::worker::tile_workers::Lane;

/// One resolved auxiliary tile input for a target tile's layout job.
#[derive(Clone)]
pub(crate) struct ResolvedAuxTile {
    pub(crate) source: SourceKey,
    pub(crate) data: Option<LoadedGeometry>,
    pub(crate) known_empty: bool,
}

/// Snapshot of one auxiliary source's data state when a layout last ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AuxSnapshot {
    pub(crate) source: SourceKey,
    pub(crate) data_key: Option<DataKey>,
    pub(crate) known_empty: bool,
}

pub(crate) enum Pipeline {
    Layout(Box<Layout>),
    Decode(Decode),
}

pub(crate) struct Layout {
    /// A resume shares its first try's generation.
    pub(crate) generation: u64,
    /// The last load's geometry data, kept for relayouts and lost lanes.
    /// `None` before data arrives, or when the tile is empty, missing, or reset.
    pub(crate) data: Option<LoadedGeometry>,
    pub(crate) style: Option<Arc<SourceStyle>>,
    /// `first_load` is set as each job starts.
    pub(crate) params: LayoutParams,
    /// External auxiliary tile snapshots used by the latest layout attempt.
    pub(crate) last_aux: Vec<AuxSnapshot>,
    pub(crate) work: LayoutWork,
}

#[derive(Clone)]
pub(crate) struct LoadedGeometry {
    pub(crate) key: DataKey,
    pub(crate) data: TileData,
}

pub(crate) enum LayoutWork {
    /// No work needed for the current generation.
    Idle,
    /// Needs a first-try layout once `data.is_some() && style.is_some()`.
    Queued,
    /// Current generation job in flight.
    Running(Running),
    /// Stale job in flight; when its reply drops, transitions to `Queued` if
    /// `requeue` else `Idle`.
    Superseded { job: InFlight, requeue: bool },
    /// A first try answered `NeedsDeps`; resolving dependencies on the render thread.
    Waiting(Waiting),
    /// Dependencies resolved; resume waiting for a lane.
    Ready(Resume),
}

pub(crate) struct InFlight {
    pub(crate) id: JobId,
    pub(crate) lane: Lane,
    pub(crate) superseded: Arc<AtomicBool>,
}

pub(crate) struct Running {
    pub(crate) job: InFlight,
    /// `Some` for a resume, whose `answer` resolves it.
    pub(crate) known: Option<Dependencies>,
    pub(crate) answer: Answer,
    /// The images that existed as the job started.
    pub(crate) images: Arc<VecSet<String>>,
    /// Auxiliary data keys sent with this job (forgotten on `NeedsData`).
    pub(crate) aux_keys: Vec<DataKey>,
}

#[derive(Default)]
pub(crate) struct DependencyWait {
    pub(crate) glyphs: GlyphWait,
    pub(crate) images: ImageWait,
    pub(crate) layer_resources: LayerResourceWait,
    /// The stores' revisions at the last try: only new ones can change it.
    pub(crate) revisions: Option<(u64, u64, u64)>,
}

/// A first try that answered `NeedsDeps`.
pub(crate) struct Waiting {
    pub(crate) needs: Dependencies,
    pub(crate) wait: DependencyWait,
    pub(crate) images: Arc<VecSet<String>>,
}

pub(crate) struct Resume {
    pub(crate) known: Dependencies,
    pub(crate) answer: Answer,
    pub(crate) images: Arc<VecSet<String>>,
}

pub(crate) struct Decode {
    pub(crate) generation: u64,
    /// The DEM's encoding; `None` for a raster image.
    pub(crate) dem: Option<RasterEncoding>,
    pub(crate) work: DecodeWork,
}

/// A decode holds an image only while it is queued or in flight.
pub(crate) enum DecodeWork {
    Idle,
    Queued(Data),
    Running { job: InFlight, image: Data },
    Superseded { job: InFlight, next: Option<Data> },
}

/// Whether `result`, of a job that got the images `then`, branched on one
/// that came or went by `now`.
pub(crate) fn outdated_by(result: &JobResult, then: &VecSet<String>, now: &VecSet<String>) -> bool {
    let deps = match result {
        JobResult::Laid(output) => &output.deps,
        JobResult::NeedsDeps(needs) => needs,
        JobResult::NeedsData
        | JobResult::Raster(_)
        | JobResult::Dem(_)
        | JobResult::Failed(_)
        | JobResult::Sprite(_)
        | JobResult::Resource(_) => return false,
    };
    deps.unavailable_images.iter().any(|id| now.contains(id))
        || deps.images.keys().any(|id| then.contains(id) && !now.contains(id))
}

impl Pipeline {
    /// The pipeline of a tile of a source of `kind`, whose elevations, for
    /// a raster-dem source, are of `encoding`.
    pub(crate) fn new(kind: TileKind, encoding: RasterEncoding, generation: u64, params: LayoutParams) -> Self {
        let decode = |dem| Pipeline::Decode(Decode { generation, dem, work: DecodeWork::Idle });
        match kind {
            TileKind::Geometry => Pipeline::Layout(Box::new(Layout {
                generation,
                data: None,
                style: None,
                params,
                last_aux: Vec::new(),
                work: LayoutWork::Idle,
            })),
            TileKind::Raster => decode(None),
            TileKind::Dem => decode(Some(encoding)),
        }
    }

    pub(crate) fn layout(&self) -> Option<&Layout> {
        match self {
            Pipeline::Layout(layout) => Some(layout),
            Pipeline::Decode(_) => None,
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        match self {
            Pipeline::Layout(layout) => layout.generation,
            Pipeline::Decode(decode) => decode.generation,
        }
    }

    /// Whether work for the current generation is queued, in flight, waiting
    /// on dependencies, or ready to resume.
    pub(crate) fn is_active(&self) -> bool {
        match self {
            Pipeline::Layout(layout) => match &layout.work {
                LayoutWork::Idle => false,
                LayoutWork::Superseded { requeue, .. } => *requeue,
                LayoutWork::Queued | LayoutWork::Running(_) | LayoutWork::Waiting(_) | LayoutWork::Ready(_) => true,
            },
            Pipeline::Decode(decode) => match &decode.work {
                DecodeWork::Idle => false,
                DecodeWork::Superseded { next, .. } => next.is_some(),
                DecodeWork::Queued(_) | DecodeWork::Running { .. } => true,
            },
        }
    }

    /// Whether there is a job to submit, or dependencies to resolve.
    pub(crate) fn has_work(&self) -> bool {
        match self {
            Pipeline::Layout(layout) => match &layout.work {
                LayoutWork::Waiting(_) | LayoutWork::Ready(_) => true,
                LayoutWork::Queued => layout.data.is_some() && layout.style.is_some(),
                LayoutWork::Idle | LayoutWork::Running(_) | LayoutWork::Superseded { .. } => false,
            },
            Pipeline::Decode(decode) => matches!(decode.work, DecodeWork::Queued(_)),
        }
    }

    /// The job currently in flight on a worker, whether current or superseded.
    pub(crate) fn in_flight(&self) -> Option<&InFlight> {
        match self {
            Pipeline::Layout(layout) => match &layout.work {
                LayoutWork::Running(running) => Some(&running.job),
                LayoutWork::Superseded { job, .. } => Some(job),
                LayoutWork::Idle | LayoutWork::Queued | LayoutWork::Waiting(_) | LayoutWork::Ready(_) => None,
            },
            Pipeline::Decode(decode) => match &decode.work {
                DecodeWork::Running { job, .. } | DecodeWork::Superseded { job, .. } => Some(job),
                DecodeWork::Idle | DecodeWork::Queued(_) => None,
            },
        }
    }
}

impl Layout {
    /// Advances to `generation` and queues a new first-try layout, superseding
    /// any job in flight.
    pub(crate) fn queue(&mut self, generation: u64) {
        self.generation = generation;
        self.work = match std::mem::replace(&mut self.work, LayoutWork::Queued) {
            LayoutWork::Running(running) => {
                running.job.superseded.store(true, Ordering::Relaxed);
                LayoutWork::Superseded { job: running.job, requeue: true }
            }
            LayoutWork::Superseded { job, .. } => LayoutWork::Superseded { job, requeue: true },
            LayoutWork::Idle | LayoutWork::Queued | LayoutWork::Waiting(_) | LayoutWork::Ready(_) => LayoutWork::Queued,
        };
    }

    /// Advances to `generation` and drops queued/waiting work, marking any job
    /// in flight superseded without requeuing.
    pub(crate) fn clear_work(&mut self, generation: u64) {
        self.generation = generation;
        self.work = match std::mem::replace(&mut self.work, LayoutWork::Idle) {
            LayoutWork::Running(running) => {
                running.job.superseded.store(true, Ordering::Relaxed);
                LayoutWork::Superseded { job: running.job, requeue: false }
            }
            LayoutWork::Superseded { job, .. } => LayoutWork::Superseded { job, requeue: false },
            LayoutWork::Idle | LayoutWork::Queued | LayoutWork::Waiting(_) | LayoutWork::Ready(_) => LayoutWork::Idle,
        };
    }

    /// The dependencies the work names, apart from what the tile shows.
    pub(crate) fn dependencies(&self) -> Option<&Dependencies> {
        match &self.work {
            LayoutWork::Running(Running { known: Some(known), .. })
            | LayoutWork::Ready(Resume { known, .. })
            | LayoutWork::Waiting(Waiting { needs: known, .. }) => Some(known),
            LayoutWork::Running(_) | LayoutWork::Idle | LayoutWork::Queued | LayoutWork::Superseded { .. } => None,
        }
    }
}

impl Decode {
    /// Advances to `generation` and queues `image`, superseding any decode in
    /// flight.
    pub(crate) fn queue(&mut self, generation: u64, image: Data) {
        self.generation = generation;
        self.work = match std::mem::replace(&mut self.work, DecodeWork::Idle) {
            DecodeWork::Running { job, .. } | DecodeWork::Superseded { job, .. } => {
                job.superseded.store(true, Ordering::Relaxed);
                DecodeWork::Superseded { job, next: Some(image) }
            }
            DecodeWork::Idle | DecodeWork::Queued(_) => DecodeWork::Queued(image),
        };
    }

    /// Advances to `generation` and clears queued work, marking any decode in
    /// flight superseded with nothing to decode next.
    pub(crate) fn clear_work(&mut self, generation: u64) {
        self.generation = generation;
        self.work = match std::mem::replace(&mut self.work, DecodeWork::Idle) {
            DecodeWork::Running { job, .. } | DecodeWork::Superseded { job, .. } => {
                job.superseded.store(true, Ordering::Relaxed);
                DecodeWork::Superseded { job, next: None }
            }
            DecodeWork::Idle | DecodeWork::Queued(_) => DecodeWork::Idle,
        };
    }
}
