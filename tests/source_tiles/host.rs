//! A host of one map: a [`StillMap`] of `SIZE` whose context's resource
//! provider is the test's [`Network`], and the map's tile events.

use std::sync::Arc;
use std::time::Duration;

use mln_rs::mln_engine::camera::CameraOptions;
use mln_rs::mln_engine::map::{MapEvent, MapMode};
use mln_rs::mln_engine::source::TileOperation;
use mln_rs::mln_engine::storage::{Resource, Response};
use mln_rs::mln_engine::tile::OverscaledTileID;
use mln_rs::mln_style::geo::LatLng;
use mln_rs::mln_style::size::Size;
use mln_rs::{ContextOptions, MapOptions, ResourceRequest, SourceQueryOptions};
use parking_lot::Mutex;

pub(crate) use crate::support::mvt::point_tile;
use crate::support::{StillMap, StillOptions, pixel};

const SIZE: Size = Size { width: 64, height: 64 };

/// A request the provider saw.
struct Seen {
    resource: Resource,
    /// The request, until the test answers it.
    request: Option<ResourceRequest>,
}

/// What a [`Network`] answers each request with at once; `None` holds it
/// for the test.
type Answer = Box<dyn Fn(&Resource) -> Option<Response> + Send>;

/// The map's network: a resource provider that records every request, and
/// answers it as [`Network::answer_with`] says or holds it until the test
/// answers it.
pub(crate) struct Network {
    seen: Mutex<(Vec<Seen>, Option<Answer>)>,
    /// Ends the host's wait for a request.
    wake: Arc<dyn Fn() + Send + Sync>,
}

impl Network {
    fn new(wake: Arc<dyn Fn() + Send + Sync>) -> Self {
        Self { seen: Mutex::new((Vec::new(), None)), wake }
    }

    fn serve(&self, request: ResourceRequest) {
        let mut seen = self.seen.lock();
        let response = seen.1.as_ref().and_then(|answer| answer(request.resource()));
        let resource = request.resource().clone();
        let request = match response {
            Some(response) => {
                request.respond(response).unwrap();
                None
            }
            None => Some(request),
        };
        seen.0.push(Seen { resource, request });
        drop(seen);
        (self.wake)();
    }

    /// Answers each request from now on with what `answer` gives it, or
    /// holds it when that's `None`.
    pub(crate) fn answer_with(&self, answer: impl Fn(&Resource) -> Option<Response> + Send + 'static) {
        self.seen.lock().1 = Some(Box::new(answer));
    }

    /// Holds each request from now on until the test answers it.
    #[cfg(feature = "sqlite-cache")]
    pub(crate) fn hold(&self) {
        self.seen.lock().1 = None;
    }

    /// The requests for `url` so far, oldest first, each with whether the
    /// map cancelled it while it waited for an answer.
    pub(crate) fn requests(&self, url: &str) -> Vec<(Resource, bool)> {
        let seen = self.seen.lock();
        let of_url = seen.0.iter().filter(|seen| seen.resource.url == url);
        of_url
            .map(|seen| (seen.resource.clone(), seen.request.as_ref().is_some_and(ResourceRequest::is_cancelled)))
            .collect()
    }

    fn count_for(&self, url: &str) -> usize {
        self.seen.lock().0.iter().filter(|seen| seen.resource.url == url).count()
    }

    fn take_held(&self, url: &str) -> Option<(Resource, ResourceRequest)> {
        let mut seen = self.seen.lock();
        let entry = seen.0.iter_mut().find(|seen| seen.resource.url == url && seen.request.is_some())?;
        Some((entry.resource.clone(), entry.request.take()?))
    }
}

/// A host's map and its network.
pub(crate) struct Host {
    still: StillMap,
    pub(crate) network: Arc<Network>,
    /// How many of the events `actions` has read.
    read: usize,
}

impl std::ops::Deref for Host {
    type Target = StillMap;

    fn deref(&self) -> &StillMap {
        &self.still
    }
}

impl std::ops::DerefMut for Host {
    fn deref_mut(&mut self) -> &mut StillMap {
        &mut self.still
    }
}

impl Host {
    /// A map in `mode` over a context of the built-ins, whose style is
    /// `style`.
    pub(crate) fn new(mode: MapMode, style: &str) -> Host {
        let map = MapOptions { fade_duration: Some(Duration::ZERO), ..StillOptions::default().map };
        let options = StillOptions { size: SIZE, mode, map, ..StillOptions::default() };
        let mut still = StillMap::on(mln_rs::context(&ContextOptions::default()).unwrap(), options);
        let network = Arc::new(Network::new(still.waker()));
        let provider = Arc::clone(&network);
        still.context.set_resource_provider(move |request| provider.serve(request));
        still.load_json(style);
        Host { still, network, read: 0 }
    }

    /// Waits until the map has requested `url` `count` times.
    pub(crate) fn wait_for(&mut self, url: &str, count: usize) {
        let network = Arc::clone(&self.network);
        self.pump_until(|_| network.count_for(url) >= count);
    }

    /// Answers the oldest held request for `url` with `response`, once the
    /// map has made one. Returns what it asked for.
    pub(crate) fn answer(&mut self, url: &str, response: Response) -> Resource {
        let network = Arc::clone(&self.network);
        let mut held = None;
        self.pump_until(|_| {
            held = network.take_held(url);
            held.is_some()
        });
        let (resource, request) = held.unwrap();
        request.respond(response).unwrap();
        resource
    }

    /// Moves the map's center to `longitude` on the equator, at `zoom`.
    pub(crate) fn move_to(&mut self, longitude: f64, zoom: f64) {
        self.jump(CameraOptions { center: LatLng::new(0.0, longitude).ok(), zoom: Some(zoom), ..Default::default() });
    }

    /// What tile `id`'s loads went through, as the map reported since the
    /// last call.
    pub(crate) fn actions(&mut self, id: OverscaledTileID) -> Vec<TileOperation> {
        self.pump();
        let target = Some(id.data_id());
        let actions = self.events[self.read..]
            .iter()
            .filter_map(|event| match event {
                MapEvent::TileAction { op, id: tile, .. } if Some(*tile) == target => Some(*op),
                _ => None,
            })
            .collect();
        self.read = self.events.len();
        actions
    }

    /// Waits until the map's style has the data of its source `id`.
    pub(crate) fn wait_for_data(&mut self, id: &str) {
        self.pump_until(|still| {
            still.map.style().source(id).is_some_and(|source| source.data().description().is_some())
        });
    }

    /// The RGBA pixel at `x`, `y` of the last frame.
    pub(crate) fn pixel(&mut self, x: u32, y: u32) -> [u8; 4] {
        pixel(&self.image(), x, y)
    }

    /// How many features of `source`, or of its source layer `layer`, the
    /// map loaded.
    pub(crate) fn features(&mut self, source: &str, layer: Option<&str>) -> usize {
        let options = SourceQueryOptions::new(layer.map(|layer| vec![layer.to_owned()]), None);
        self.query_source(source, &options).len()
    }
}
