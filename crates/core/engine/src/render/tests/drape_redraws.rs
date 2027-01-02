//! A map over terrain draws a drape again only when what it shows changed:
//! its layers or their values, the tiles or image they draw, their feature
//! state, the style's images, the zoom and the globe's scale, or the bearing
//! for a layer that draws by it, but not for a hillshade lit from the
//! viewport, which the surface shades. A byte cap halves the drapes of the
//! tiles farthest from the center first.

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use mln_style::bitmap::PremultipliedImage;
use mln_style::feature::FeatureState;
use mln_style::geo::LatLng;
use mln_style::size::Size;
use mln_style::sources::GeoJSONOptions;
use mln_style::tile_id::CanonicalTileID;
use mln_style::time::Instant;
use mln_style::{Edit, MapProjection, Style};
use parking_lot::Mutex;

use super::{TestRenderer, still, style_with_registry, update_parameters};
use crate::camera::transform::Transform;
use crate::camera::{CameraOptions, ConstrainMode, Elevation};
use crate::map::{MapMode, TerrainOptions};
use crate::render::events::{RenderMode, RendererEvent, Repaint};
use crate::render::update_parameters::{StillImageId, UpdateParameters};
use crate::storage::stub_file_source::{ResponseType, StubFileSource};
use crate::storage::{FileSource, Response};
use crate::tile::OverscaledTileID;
use crate::tile_store::tile::TileOperation;

const SIDE: u32 = 256;

/// A white map with a raster layer, a fill whose color follows the feature
/// state "hover", and a line, over a terrain of flat ground.
const STYLE: &str = r#"{
    "version": 8,
    "transition": {"duration": 0},
    "terrain": {"source": "dem"},
    "sources": {
        "dem": {"type": "raster-dem", "tiles": ["dem/{z}/{x}/{y}.png"], "tileSize": 256, "maxzoom": 10},
        "raster": {"type": "raster", "tiles": ["raster/{z}/{x}/{y}.png"], "tileSize": 256},
        "shapes": {
            "type": "geojson",
            "data": {
                "type": "Feature",
                "id": 1,
                "properties": {},
                "geometry": {"type": "Polygon", "coordinates": [[[-80, 50], [-70, 50], [-70, 60], [-80, 60], [-80, 50]]]}
            }
        }
    },
    "layers": [
        {"id": "background", "type": "background", "paint": {"background-color": "white"}},
        {"id": "raster", "type": "raster", "source": "raster", "paint": {"raster-opacity": 0.5}},
        {
            "id": "fill",
            "type": "fill",
            "source": "shapes",
            "paint": {"fill-color": ["case", ["boolean", ["feature-state", "hover"], false], "red", "blue"]}
        },
        {"id": "line", "type": "line", "source": "shapes", "paint": {"line-width": 4}}
    ]
}"#;

/// A PNG of 256 pixels a side, every pixel `pixel`.
fn png(pixel: [u8; 4]) -> Response {
    let mut image = PremultipliedImage::new(Size::new(256, 256));
    for texel in image.data.as_chunks_mut::<4>().0 {
        *texel = pixel;
    }
    Response::ok(Arc::new(crate::image::encode_png(&image)))
}

/// Answers every tile request at once, sea level for the DEM, grey for the
/// raster source, but the raster tile `held`, which waits until released.
struct Tiles {
    held: Arc<Mutex<Option<CanonicalTileID>>>,
    source: Arc<StubFileSource>,
}

impl Tiles {
    fn holding(held: Option<CanonicalTileID>) -> Self {
        let held = Arc::new(Mutex::new(held));
        let held_ref = Arc::clone(&held);
        let source = StubFileSource::new(ResponseType::Synchronous);
        source.set_global_response(move |resource| {
            let data = resource.tile_data.as_ref().expect("only tiles are requested");
            let tile = CanonicalTileID::new(data.z, data.x, data.y);
            let dem = data.url_template.starts_with("dem/");
            if !dem && *held_ref.lock() == Some(tile) { None } else { Some(Self::response(dem)) }
        });
        Self { held, source: Arc::new(source) }
    }

    fn response(dem: bool) -> Response {
        // (1 · 65536 + 134 · 256 + 160) · 0.1 − 10000 = 0 m.
        png(if dem { [1, 134, 160, 255] } else { [128, 128, 128, 255] })
    }

    fn file_source(&self) -> Arc<dyn FileSource> {
        Arc::<StubFileSource>::clone(&self.source)
    }

    /// Answers the held tile.
    fn release(&self) {
        *self.held.lock() = None;
        self.source.respond_held(|resource| {
            let data = resource.tile_data.as_ref().expect("only tiles are requested");
            Some(Self::response(data.url_template.starts_with("dem/")))
        });
    }
}

impl Default for Tiles {
    fn default() -> Self {
        Self::holding(None)
    }
}

/// The tiles that the renderer requested and that weren't answered yet, and
/// those being parsed, as its events tell.
#[derive(Default)]
struct TileWork {
    unanswered: BTreeSet<(String, OverscaledTileID)>,
    parsing: BTreeSet<(String, OverscaledTileID)>,
}

impl TileWork {
    fn record(&mut self, op: TileOperation, tile: (String, OverscaledTileID)) {
        match op {
            TileOperation::RequestedFromCache | TileOperation::RequestedFromNetwork => {
                self.unanswered.insert(tile);
            }
            TileOperation::LoadFromCache | TileOperation::LoadFromNetwork => {
                self.unanswered.remove(&tile);
            }
            TileOperation::StartParse => {
                self.parsing.insert(tile);
            }
            TileOperation::EndParse => {
                self.parsing.remove(&tile);
            }
            TileOperation::Error | TileOperation::Cancelled => {
                self.unanswered.remove(&tile);
                self.parsing.remove(&tile);
            }
        }
    }

    /// Whether the renderer waits for no tile but `held` unanswered ones.
    fn idle(&self, held: usize) -> bool {
        self.unanswered.len() == held && self.parsing.is_empty()
    }
}

/// A continuous map of [`STYLE`], at zoom 2 over 10° E, 10° S,
/// seen from above over four terrain tiles, drawn frame by frame.
struct DrapedMap {
    renderer: TestRenderer,
    tiles: Tiles,
    style: Arc<Style>,
    transform: Transform,
    /// The ground the renderer last told of, which the updates carry, as a
    /// map's do.
    elevation: Option<Arc<dyn Elevation>>,
    /// The terrain options the updates carry.
    terrain: TerrainOptions,
    /// Whether the updates report the camera as moving.
    camera_moving: bool,
    /// The still image request that the updates carry, if any.
    still_image: Option<StillImageId>,
    /// The held frame clock carried in updates, if any.
    time_point: Option<Instant>,
    /// The screen pixel ratio carried in updates.
    pixel_ratio: f32,
    /// The feature states carried in updates.
    feature_states: crate::source::source_state::FeatureStatesBySource,
    work: TileWork,
    /// The pool of the renderer's background work, which runs between its
    /// frames.
    pool: crate::exec::pool::Pool,
    /// Set as a task arrives for the pool.
    queued: Arc<std::sync::atomic::AtomicBool>,
}

impl DrapedMap {
    fn new(tiles: Tiles) -> Self {
        Self::with_style(tiles, crate::tests::registry(), STYLE)
    }

    fn with_style(tiles: Tiles, registry: Arc<crate::Registry>, json: &str) -> Self {
        let pool = crate::exec::pool::Pool::local();
        let queued = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let arrived = Arc::clone(&queued);
        pool.set_waker(Some(Arc::new(move || arrived.store(true, std::sync::atomic::Ordering::SeqCst))));
        let mut transform = Transform::new(ConstrainMode::HeightOnly);
        transform.resize(Size::new(SIDE, SIDE)).unwrap();
        transform.jump_to(&CameraOptions {
            center: Some(LatLng::new(-10.0, 10.0).unwrap()),
            zoom: Some(2.0),
            ..Default::default()
        });
        DrapedMap {
            style: Arc::new(style_with_registry(&registry, json)),
            renderer: TestRenderer::with_registry(Size::new(SIDE, SIDE), registry, &pool),
            tiles,
            transform,
            elevation: None,
            terrain: TerrainOptions::default(),
            camera_moving: false,
            still_image: None,
            time_point: None,
            pixel_ratio: 1.0,
            feature_states: crate::source::source_state::FeatureStatesBySource::new(),
            work: TileWork::default(),
            pool,
            queued,
        }
    }

    /// Draws a frame, and returns whether everything it shows had loaded,
    /// whether it requested an immediate repaint, any scheduled repaint time,
    /// and the tiles and stacks of the drapes it drew.
    fn frame_info(&mut self) -> (bool, bool, Option<Instant>, BTreeSet<(OverscaledTileID, usize)>) {
        let file_source = self.tiles.file_source();
        let parameters = UpdateParameters {
            file_source: Some(file_source),
            terrain: self.terrain,
            elevation: self.elevation.clone(),
            camera_moving: self.camera_moving,
            still_image: self.still_image,
            time_point: self.time_point,
            pixel_ratio: self.pixel_ratio,
            feature_states: Arc::new(self.feature_states.clone()),
            ..update_parameters(Arc::clone(&self.style), self.transform.view().clone(), MapMode::Continuous)
        };
        let mut full = false;
        let mut repaint = false;
        let mut repaint_at = None;
        for event in self.renderer.frame(&Arc::new(parameters)) {
            match event {
                RendererEvent::RenderFrameFinished { mode, repaint: requested, error, .. } => {
                    assert!(error.is_none(), "the frame failed: {error:?}");
                    full = mode == RenderMode::Full;
                    repaint = requested == Repaint::Now;
                    repaint_at = match requested {
                        Repaint::At(at) => Some(at),
                        Repaint::Idle | Repaint::Now => None,
                    };
                }
                RendererEvent::TerrainElevation(elevation) => self.elevation = elevation,
                RendererEvent::TileAction { op, id, source_id, .. } => {
                    self.work.record(op, (source_id, id.unwrap_to(0)));
                }
                _ => {}
            }
        }
        let renderer = &mut self.renderer.renderer;
        let drawn = renderer.terrain().drapes().drawn();
        assert_eq!(drawn.len(), renderer.rendering_stats().terrain.drapes_drawn);
        (full, repaint, repaint_at, drawn.into_iter().collect())
    }

    /// Draws a frame, and returns whether everything it shows had loaded,
    /// whether it requested another repaint, and the tiles and stacks of the
    /// drapes it drew.
    fn frame_status(&mut self) -> (bool, bool, BTreeSet<(OverscaledTileID, usize)>) {
        let (full, repaint, _, drawn) = self.frame_info();
        (full, repaint, drawn)
    }

    /// Draws a frame, and returns whether everything it shows had loaded and
    /// the tiles and stacks of the drapes it drew.
    fn frame(&mut self) -> (bool, BTreeSet<(OverscaledTileID, usize)>) {
        let (full, _, drawn) = self.frame_status();
        (full, drawn)
    }

    /// Draws frames, and runs the background work they start between them,
    /// until the renderer waits for nothing but the held tile, and then one
    /// more. Returns the tiles and stacks of the drapes they drew.
    fn settle(&mut self) -> BTreeSet<(OverscaledTileID, usize)> {
        let mut drawn = BTreeSet::new();
        loop {
            drawn.extend(self.frame().1);
            let worked = self.queued.swap(false, std::sync::atomic::Ordering::SeqCst);
            self.pool.run_all();
            if !worked && self.work.idle(self.tiles.source.held().len()) {
                drawn.extend(self.frame().1);
                return drawn;
            }
        }
    }

    /// The tiles and stacks of the drapes that have a texture.
    fn textured(&mut self) -> BTreeSet<(OverscaledTileID, usize)> {
        self.renderer.renderer.terrain().drapes().textured().into_iter().collect()
    }

    /// The sides of the drapes, by tile, in the cover's order.
    fn sides(&mut self) -> Vec<(OverscaledTileID, u32)> {
        self.renderer.renderer.terrain().drapes().sizes()
    }

    /// The actual rendered texture sides of the drapes, by tile and stack, in
    /// the cover's order.
    fn texture_sides(&mut self) -> Vec<(OverscaledTileID, usize, u32)> {
        self.renderer.renderer.terrain().drapes().texture_sides()
    }

    fn edit(&mut self, edit: Edit) {
        let mut style = (*self.style).clone();
        style.apply(edit).unwrap();
        self.style = Arc::new(style);
    }

    /// Adds the first layer of `json`, a style's, with its sources, before
    /// the layer `before` or on top.
    fn add_layer(&mut self, json: &str, before: Option<&str>) {
        let parsed = Style::from_json(crate::tests::registry().style(), json).expect("the style");
        for source in parsed.sources().iter() {
            self.edit(Edit::AddSource(crate::tests::ready(source.clone())));
        }
        let layer = parsed.layer_list().iter().next().expect("the layer").clone();
        self.edit(Edit::AddLayer { layer, before: before.map(str::to_owned) });
    }
}

/// The map, settled, and the tiles and stacks of its drapes, one stack over
/// four tiles.
fn settled(tiles: Tiles) -> (DrapedMap, BTreeSet<(OverscaledTileID, usize)>) {
    let mut map = DrapedMap::new(tiles);
    map.settle();
    let drapes = map.textured();
    assert_eq!(4, drapes.len(), "drapes: {drapes:?}");
    (map, drapes)
}

/// The terrain tile at zoom 2 north-west of the view's center, which holds
/// the shapes.
fn north_west() -> OverscaledTileID {
    OverscaledTileID::new(2, 0, CanonicalTileID::new(2, 1, 1))
}

#[test]
fn a_map_at_rest_draws_no_drape_again() {
    let (mut map, drapes) = settled(Tiles::default());
    let (full, drawn) = map.frame();
    assert!(full);
    assert!(drawn.is_empty(), "drapes drawn again: {drawn:?}");
    assert_eq!(drapes, map.textured());
}

/// A change of the zoom changes what a drape shows, line widths and the
/// layers' values, so every drape draws again, once.
#[test]
fn a_zoom_change_draws_every_drape_again() {
    let (mut map, drapes) = settled(Tiles::default());
    map.transform.jump_to(&CameraOptions { zoom: Some(2.1), ..Default::default() });
    let (_, drawn) = map.frame();
    assert_eq!(drapes, map.textured(), "the same drapes cover the view");
    assert_eq!(drapes, drawn);
    assert!(map.frame().1.is_empty(), "the drapes are drawn again once only");
}

/// A pan that keeps the view over the same terrain tiles keeps their
/// drapes.
#[test]
fn a_pan_keeps_the_drapes() {
    let (mut map, drapes) = settled(Tiles::default());
    map.transform.jump_to(&CameraOptions { center: Some(LatLng::new(-9.0, 11.0).unwrap()), ..Default::default() });
    let drawn = map.settle();
    assert_eq!(drapes, map.textured(), "the same drapes cover the view");
    assert!(drawn.is_empty(), "drapes drawn again: {drawn:?}");
}

#[test]
fn tilting_the_camera_reuses_drapes_whose_resolution_is_unchanged() {
    let mut map = DrapedMap::new(Tiles::default());
    map.transform.set_limits(crate::camera::CameraLimits::fixed()).unwrap();
    map.transform.jump_to(&CameraOptions { zoom: Some(2.1), ..Default::default() });
    map.settle();
    let sides = map.sides();
    map.transform.jump_to(&CameraOptions { pitch: Some(2.0), ..Default::default() });
    let drawn = map.settle();
    assert_eq!(sides, map.sides());
    assert!(drawn.is_empty(), "drapes drawn again: {drawn:?}");
}

/// On the globe, a drape's lines take their width from the globe's pixel
/// scale, so a change of it at the same zoom, as through the projection's
/// transition, draws the drapes again, once.
#[test]
fn a_change_of_the_globes_scale_draws_every_drape_again() {
    let globe = |transition| {
        crate::camera::ViewProjection::between(
            MapProjection::mercator(),
            MapProjection::vertical_perspective(),
            transition,
        )
        .unwrap()
    };
    let mut map = DrapedMap::new(Tiles::default());
    map.transform.set_projection(globe(1.0));
    map.settle();
    let drapes = map.textured();
    map.transform.set_projection(globe(0.5));
    let (_, drawn) = map.frame();
    assert_eq!(drapes, map.textured(), "the same drapes cover the view");
    assert_eq!(drapes, drawn);
    assert!(map.frame().1.is_empty(), "the drapes are drawn again once only");
}

/// A circle at one point, in the north-west drape's tile.
const CIRCLE: &str = r#"{
    "version": 8,
    "sources": {
        "point": {"type": "geojson", "data": {"type": "Point", "coordinates": [-75, 55]}}
    },
    "layers": [{"id": "circle", "type": "circle", "source": "point"}]
}"#;

/// Another layer of [`CIRCLE`]'s source.
const SECOND_CIRCLE: &str = r#"{
    "version": 8,
    "sources": {},
    "layers": [{"id": "circle2", "type": "circle", "source": "point"}]
}"#;

/// A change of a layer in the second of two stacks draws only that stack's
/// drapes again.
#[test]
fn a_paint_change_in_a_stack_draws_only_its_drapes_again() {
    let (mut map, drapes) = settled(Tiles::default());
    map.add_layer(CIRCLE, Some("raster"));
    map.settle();
    let both: BTreeSet<_> = drapes.iter().flat_map(|&(tile, _)| [(tile, 0), (tile, 1)]).collect();
    assert_eq!(both, map.textured(), "two stacks that both draw in every tile");
    assert!(map.frame().1.is_empty());
    map.edit(Edit::SetLayerProperty {
        layer: "raster".to_owned(),
        name: "raster-opacity".to_owned(),
        value: mln_wire::json!(0.7),
    });
    let second: BTreeSet<_> = drapes.iter().map(|&(tile, _)| (tile, 1)).collect();
    assert_eq!(second, map.frame().1);
    assert!(map.frame().1.is_empty(), "the drapes are drawn again once only");
}

/// New data for a source draws again the drapes whose tiles show something
/// else.
#[test]
fn new_data_draws_the_drapes_whose_tiles_changed_again() {
    let (mut map, _) = settled(Tiles::default());
    let geojson: mln_style::feature::geojson::GeoJson = r#"{
        "type": "Feature",
        "id": 1,
        "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [[[-60, 50], [-50, 50], [-50, 60], [-60, 60], [-60, 50]]]}
    }"#
    .parse()
    .unwrap();
    let data = crate::tests::types::geojson::TestGeoJson::new(geojson, &GeoJSONOptions::default_options());
    map.edit(crate::tests::types::geojson::set_data("shapes", Some(data)));
    // The source indexes its new data in the background before its tiles
    // lay out again.
    let mut drawn = map.settle();
    drawn.extend(map.settle());
    assert_eq!(BTreeSet::from([(north_west(), 0)]), drawn, "only the north-west tile shows the polygon");
}

/// The drapes' keys don't tell what the style's images draw.
#[test]
fn a_new_image_draws_every_drape_again() {
    let (mut map, drapes) = settled(Tiles::default());
    let image = PremultipliedImage::from_vec(Size::new(2, 2), [255, 0, 0, 255].repeat(4));
    let image = mln_style::image::StyleImage::new(
        "red".to_owned(),
        image,
        1.0,
        false,
        Vec::new(),
        Vec::new(),
        None,
        None,
        None,
    )
    .expect("an image");
    map.edit(Edit::AddImage(Arc::new(image)));
    assert_eq!(drapes, map.frame().1);
    assert!(map.frame().1.is_empty());
}

#[test]
fn a_new_source_tile_draws_the_drapes_it_overlaps_again() {
    let held = CanonicalTileID::new(3, 3, 3);
    let (mut map, drapes) = settled(Tiles::holding(Some(held)));
    assert!(!map.tiles.source.held().is_empty(), "the held tile was requested");
    map.tiles.release();
    let drawn = map.settle();
    let overlapping: BTreeSet<_> = drapes.into_iter().filter(|(drape, _)| held.is_child_of(&drape.canonical)).collect();
    assert_eq!(1, overlapping.len());
    assert_eq!(overlapping, drawn);
}

#[test]
fn a_feature_state_change_draws_its_drapes_again() {
    let (mut map, _) = settled(Tiles::default());
    let mut hover = FeatureState::new();
    hover.insert("hover".into(), mln_style::feature::Value::Bool(true));
    let features = [(String::from("1"), hover)].into_iter().collect();
    let layers = [(String::new(), features)].into_iter().collect();
    map.feature_states.insert("shapes".into(), crate::source::source_state::SourceFeatureStates::new(layers));
    assert_eq!(BTreeSet::from([(north_west(), 0)]), map.frame().1);
    assert!(map.frame().1.is_empty());
}

/// A line translated in the viewport, which draws by the bearing, in the
/// north-west tile.
const VIEWPORT_SHIFTED_LINE: &str = r#"{
    "version": 8,
    "sources": {
        "shifted": {"type": "geojson", "data": {"type": "LineString", "coordinates": [[-80, 50], [-70, 60]]}}
    },
    "layers": [{
        "id": "shifted",
        "type": "line",
        "source": "shifted",
        "paint": {"line-width": 8, "line-translate": [20, 0], "line-translate-anchor": "viewport"}
    }]
}"#;

/// A hillshade of the DEM's tiles, lit from the viewport, as hillshades are
/// by default.
const VIEWPORT_LIT_HILLSHADE: &str = r#"{
    "version": 8,
    "sources": {
        "hills": {"type": "raster-dem", "tiles": ["dem/{z}/{x}/{y}.png"], "tileSize": 256, "maxzoom": 10}
    },
    "layers": [{"id": "hillshade", "type": "hillshade", "source": "hills"}]
}"#;

/// A fill that multiplies what is under it, in the north-west tile.
const MULTIPLIED_FILL: &str = r#"{
    "version": 8,
    "sources": {
        "multiplied": {
            "type": "geojson",
            "data": {"type": "Polygon", "coordinates": [[[-80, 50], [-70, 50], [-70, 60], [-80, 50]]]}
        }
    },
    "layers": [{"id": "multiplied", "type": "fill", "source": "multiplied", "paint": {"fill-layer-blend": "multiply"}}]
}"#;

/// A turn of the map draws again the drapes of a stack with a layer that
/// draws by the bearing, and only them, whatever the bearing: none for the
/// layers that draw the same at every bearing; the stack over a circle
/// with a line translated in the viewport, while the stack under it keeps
/// its drapes; none for a hillshade lit from the viewport, which has a
/// stack to itself whose drapes hold its slopes for the surface to shade
/// with the frame's bearing; and every drape of the one stack of a layer
/// that blends over such a hillshade, over its colors.
#[test]
fn a_rotation_draws_again_only_the_stacks_that_draw_by_the_bearing() {
    type Drapes = BTreeSet<(OverscaledTileID, usize)>;
    type Layers = [(&'static str, Option<&'static str>)];
    type Expected<'a> = dyn Fn(&Drapes) -> (Drapes, Drapes) + 'a;
    let in_stack = |drapes: &Drapes, stack| drapes.iter().map(|&(tile, _)| (tile, stack)).collect::<Drapes>();
    let cases: [(&Layers, &Expected<'_>); 4] = [
        (&[], &|drapes| (drapes.clone(), Drapes::new())),
        (&[(CIRCLE, None), (VIEWPORT_SHIFTED_LINE, None)], &|drapes| {
            let shifted = Drapes::from([(north_west(), 1)]);
            (&shifted | drapes, shifted)
        }),
        (&[(VIEWPORT_LIT_HILLSHADE, Some("fill"))], &|drapes| {
            let stacks = &(&in_stack(drapes, 0) | &in_stack(drapes, 1)) | &Drapes::from([(north_west(), 2)]);
            (stacks, Drapes::new())
        }),
        (&[(VIEWPORT_LIT_HILLSHADE, Some("fill")), (MULTIPLIED_FILL, None)], &|drapes| {
            (drapes.clone(), drapes.clone())
        }),
    ];
    for (layers, expected) in cases {
        let (mut map, drapes) = settled(Tiles::default());
        map.transform.set_limits(crate::camera::CameraLimits::fixed()).unwrap();
        for &(layer, before) in layers {
            map.add_layer(layer, before);
        }
        map.settle();
        let (textured, turned) = expected(&drapes);
        assert_eq!(textured, map.textured(), "{layers:?}");
        for bearing in [1.0, 2.0] {
            map.transform.jump_to(&CameraOptions { bearing: Some(bearing), ..Default::default() });
            assert_eq!(turned, map.frame().1, "the drapes drawn at bearing {bearing}: {layers:?}");
        }
        assert!(map.frame().1.is_empty(), "a drape drawn again at the same bearing: {layers:?}");
    }
}

/// The center at `longitude`, at 10° S.
fn center(longitude: f64) -> CameraOptions {
    CameraOptions { center: Some(LatLng::new(-10.0, longitude).unwrap()), ..Default::default() }
}

/// Once the map's center crosses the antimeridian, the terrain tiles over
/// the same ground are in another world copy, and the map has the drapes
/// that a map that started there has.
#[test]
fn a_pan_across_the_antimeridian_drapes_as_a_new_map_does() {
    let mut map = DrapedMap::new(Tiles::default());
    map.transform.jump_to(&center(179.0));
    map.settle();
    let before = map.textured();
    map.transform.jump_to(&center(-179.0));
    map.settle();
    // The tiles over the ground in view before, a world copy west.
    let shifted = before.iter().map(|&(tile, stack)| (OverscaledTileID { wrap: tile.wrap - 1, ..tile }, stack));
    assert!(
        shifted.clone().any(|drape| map.textured().contains(&drape)),
        "the view crossed into another world copy: {before:?}, then {:?}",
        map.textured()
    );

    let mut fresh = DrapedMap::new(Tiles::default());
    fresh.transform.jump_to(&center(-179.0));
    fresh.settle();
    assert_eq!(fresh.textured(), map.textured(), "the drapes of a map that started there");
    assert_eq!(fresh.sides(), map.sides());
}

/// The rendering stats count the drapes, their bytes and what each frame
/// drew of them.
#[test]
fn the_rendering_stats_count_the_drapes() {
    let (mut map, drapes) = settled(Tiles::default());
    map.edit(Edit::SetLayerProperty {
        layer: "line".to_owned(),
        name: "line-color".to_owned(),
        value: mln_wire::json!("green"),
    });
    map.frame();
    let terrain = map.renderer.renderer.rendering_stats().terrain;
    // The DEM's tiles of 256 pixels make terrain tiles of 512, and drapes
    // of 1024 texels a side, with their mips, which draw with a depth and
    // stencil of that side, and no layer composite.
    assert_eq!(drapes.len(), terrain.drapes);
    assert_eq!(drapes.len() as u64 * DRAPE_BYTES + DEPTH_STENCIL_BYTES, terrain.mem_drapes as u64);
    assert_eq!(drapes.len(), terrain.drapes_drawn, "the line's stack");

    map.frame();
    let at_rest = map.renderer.renderer.rendering_stats().terrain;
    assert_eq!(0, at_rest.drapes_drawn);
    assert_eq!(terrain.mem_drapes, at_rest.mem_drapes);
}

/// A drape of 1024 texels a side, with its mips, and a depth and stencil of
/// that side.
const DRAPE_BYTES: u64 = 4 * 1024 * 1024 * 4 / 3;
const DEPTH_STENCIL_BYTES: u64 = 4 * 1024 * 1024;

/// A memory limit under what the drapes would hold halves the drapes of the
/// tiles farthest from the view's center, last in the cover, which draw
/// again once, smaller; every tile keeps its drape. Raised again, it lets
/// them draw again at their whole side.
#[test]
fn a_memory_limit_halves_the_drapes_of_the_farthest_tiles_first() {
    let (mut map, drapes) = settled(Tiles::default());
    let whole: Vec<_> = map.sides().into_iter().map(|(tile, _)| (tile, 1024)).collect();
    assert_eq!(whole, map.sides());

    map.terrain.drape_memory_limit = Some(4 * DRAPE_BYTES + DEPTH_STENCIL_BYTES - 1);
    let (_, drawn) = map.frame();
    let sides = map.sides();
    let (last, _) = *sides.last().unwrap();
    assert_eq!([&whole[..3], &[(last, 512)]].concat(), sides, "the farthest tile's drape halved");
    assert_eq!(BTreeSet::from([(last, 0)]), drawn, "the halved drape draws again");
    let terrain = map.renderer.renderer.rendering_stats().terrain;
    assert_eq!(drapes.len(), terrain.drapes, "every tile keeps its drape");
    assert!((terrain.mem_drapes as u64) < 4 * DRAPE_BYTES + DEPTH_STENCIL_BYTES, "{terrain:?}");
    assert!(map.frame().1.is_empty(), "the drapes are drawn again once only");

    map.terrain.drape_memory_limit = None;
    assert_eq!(BTreeSet::from([(last, 0)]), map.frame().1);
    assert_eq!(whole, map.sides());
}

/// A zoom change draws again only the stacks whose layers depend on zoom:
/// a stack with plain background and constant raster, a viewport-lit hillshade
/// stack, and a fill colored only by feature-state keep their drapes across
/// zoom changes; a line stack (or a stack with a zoom-interpolated paint
/// property) draws again.
#[test]
fn a_zoom_change_draws_again_only_the_stacks_that_draw_by_zoom() {
    let (mut map, drapes) = settled(Tiles::default());
    map.add_layer(VIEWPORT_LIT_HILLSHADE, Some("fill"));
    map.add_layer(CIRCLE, Some("line"));
    map.settle();
    let in_stack = |stack| drapes.iter().map(|&(tile, _)| (tile, stack)).collect::<BTreeSet<_>>();
    // Stack 0: background + raster (constant opacity).
    // Stack 1: viewport-lit hillshade.
    // Stack 2: fill (feature-state expression, zoom-constant; only in north-west).
    // Stack 3: line (only in north-west).
    let expected_textured = &(&in_stack(0) | &in_stack(1)) | &BTreeSet::from([(north_west(), 2), (north_west(), 3)]);
    assert_eq!(expected_textured, map.textured());
    assert!(map.frame().1.is_empty());

    map.transform.jump_to(&CameraOptions { zoom: Some(2.1), ..Default::default() });
    assert_eq!(BTreeSet::from([(north_west(), 3)]), map.frame().1, "only the line stack redraws");
    assert!(map.frame().1.is_empty());

    // An unrelated global-state edit keeps every drape.
    map.edit(Edit::SetGlobalState { name: "unused".to_owned(), value: mln_style::feature::Value::Bool(true) });
    assert!(map.frame().1.is_empty(), "unrelated global state keeps drapes");

    // A zoom-dependent paint expression on raster makes stack 0 redraw on zoom,
    // while the hillshade and feature-state fill stacks still keep their drapes.
    map.edit(Edit::SetLayerProperty {
        layer: "raster".to_owned(),
        name: "raster-opacity".to_owned(),
        value: mln_wire::json!(["interpolate", ["linear"], ["zoom"], 0, 0.2, 10, 0.8]),
    });
    assert_eq!(in_stack(0), map.frame().1);
    map.transform.jump_to(&CameraOptions { zoom: Some(2.2), ..Default::default() });
    let expected = &in_stack(0) | &BTreeSet::from([(north_west(), 3)]);
    assert_eq!(
        expected,
        map.frame().1,
        "zoom-interpolated raster and line stacks redraw, hillshade and fill keep drapes"
    );
    assert!(map.frame().1.is_empty());
}

/// Continuous zooming defers zoom-only drape redraws while zoom stays within
/// the step threshold, requests a repaint, redraws once zoom drifts past the
/// threshold, and refines to the exact zoom once zooming stops. Style edits
/// and still-image requests during active zoom redraw immediately.
#[test]
fn continuous_zoom_defers_drape_redraws_until_step_or_settle() {
    let (mut map, drapes) = settled(Tiles::default());

    // First zoom step from rest (camera_moving == false) redraws immediately.
    map.transform.jump_to(&CameraOptions { zoom: Some(2.05), ..Default::default() });
    let (_, repaint, drawn) = map.frame_status();
    assert_eq!(drapes, drawn);
    assert!(!repaint);

    // Consecutive zoom frames within 0.5 zoom of 2.05 defer and request repaint.
    for zoom in [2.15, 2.35] {
        map.transform.jump_to(&CameraOptions { zoom: Some(zoom), ..Default::default() });
        let (_, repaint, drawn) = map.frame_status();
        assert!(drawn.is_empty(), "deferred at zoom {zoom}");
        assert!(repaint, "repaint requested while deferred at zoom {zoom}");
    }

    // Crossing the 0.5 zoom step staggers redraws at 2 drapes/frame (nearest first).
    map.transform.jump_to(&CameraOptions { zoom: Some(2.60), ..Default::default() });
    let (_, repaint, first_batch) = map.frame_status();
    assert_eq!(2, first_batch.len(), "staggered to 2 drapes on step frame: {first_batch:?}");
    assert!(repaint, "immediate repaint requested for remaining 2 drapes");

    // Next frame at zoom 2.60 drains the remaining 2 drapes.
    let (_, repaint, second_batch) = map.frame_status();
    assert_eq!(2, second_batch.len());
    assert_eq!(drapes, &first_batch | &second_batch, "all 4 drapes updated across 2 frames");
    assert!(!repaint);

    // Consecutive zoom steps defer, then refine progressively (2/frame) when zoom settles.
    map.transform.jump_to(&CameraOptions { zoom: Some(2.65), ..Default::default() });
    assert_eq!(drapes, map.frame_status().2, "first jump after rest redraws immediately");
    map.transform.jump_to(&CameraOptions { zoom: Some(2.70), ..Default::default() });
    let (_, repaint, drawn) = map.frame_status();
    assert!(drawn.is_empty());
    assert!(repaint);

    // Zoom stops changing: follow-up frames refine 2 drapes/frame to exact zoom 2.70.
    let (_, repaint, r1) = map.frame_status();
    assert_eq!(2, r1.len(), "first refine batch draws 2 drapes");
    assert!(repaint);
    let (_, repaint, r2) = map.frame_status();
    assert_eq!(2, r2.len(), "second refine batch draws remaining 2 drapes");
    assert_eq!(drapes, &r1 | &r2);
    assert!(!repaint);
    let (_, repaint, drawn) = map.frame_status();
    assert!(drawn.is_empty());
    assert!(!repaint);

    // Style edits and still-image requests during active zoom redraw immediately.
    map.camera_moving = true;
    map.transform.jump_to(&CameraOptions { zoom: Some(2.65), ..Default::default() });
    let (_, repaint, drawn) = map.frame_status();
    assert!(drawn.is_empty(), "camera_moving defers from the first zoom frame");
    assert!(repaint);

    map.transform.jump_to(&CameraOptions { zoom: Some(2.60), ..Default::default() });
    map.edit(Edit::SetLayerProperty {
        layer: "line".to_owned(),
        name: "line-color".to_owned(),
        value: mln_wire::json!("green"),
    });
    let (_, repaint, drawn) = map.frame_status();
    assert_eq!(drapes, drawn, "style edit redraws immediately even while zooming");
    assert!(!repaint);

    map.transform.jump_to(&CameraOptions { zoom: Some(2.55), ..Default::default() });
    let (_, repaint, drawn) = map.frame_status();
    assert!(drawn.is_empty());
    assert!(repaint);

    map.still_image = Some(still(1));
    map.transform.jump_to(&CameraOptions { zoom: Some(2.50), ..Default::default() });
    let (_, repaint, drawn) = map.frame_status();
    assert_eq!(drapes, drawn, "still image request redraws immediately even while zooming");
    assert!(!repaint);
    map.still_image = None;

    // A held gesture whose zoom stops changing refines (2/frame) instead of looping.
    map.transform.jump_to(&CameraOptions { zoom: Some(2.45), ..Default::default() });
    let (_, repaint, drawn) = map.frame_status();
    assert!(drawn.is_empty());
    assert!(repaint);

    let (_, repaint, g1) = map.frame_status();
    assert_eq!(2, g1.len());
    assert!(repaint);
    let (_, repaint, g2) = map.frame_status();
    assert_eq!(drapes, &g1 | &g2, "held gesture refines once zoom pauses");
    assert!(!repaint);
}

/// A zoom step on `hillshade-illumination-anchor` that switches a standalone
/// hillshade between viewport lighting (slopes) and map lighting (shaded
/// colors) redraws immediately even while actively zooming.
#[test]
fn a_hillshade_lighting_mode_switch_redraws_while_zooming() {
    let (mut map, drapes) = settled(Tiles::default());
    // Isolate hillshade in its own stack (stack 1) regardless of whether it is
    // viewport-lit or map-lit, by bracketing it with non-draped circle layers.
    map.add_layer(CIRCLE, Some("fill"));
    map.add_layer(VIEWPORT_LIT_HILLSHADE, Some("fill"));
    map.add_layer(SECOND_CIRCLE, Some("fill"));
    map.edit(Edit::SetLayerProperty {
        layer: "hillshade".to_owned(),
        name: "hillshade-illumination-anchor".to_owned(),
        value: mln_wire::json!(["step", ["zoom"], "viewport", 2.15, "map"]),
    });
    map.settle();
    let hillshade: BTreeSet<_> = drapes.iter().map(|&(tile, _)| (tile, 1)).collect();
    assert!(map.frame().1.is_empty());

    // Crossing the step while actively zooming (within ZOOM_DRAPE_STEP)
    // switches stack 1 from lit (slopes) to unlit (colors) and must redraw.
    map.camera_moving = true;
    map.transform.jump_to(&CameraOptions { zoom: Some(2.20), ..Default::default() });
    let (_, _, drawn) = map.frame_status();
    assert_eq!(hillshade, drawn, "standalone hillshade stack must redraw when lighting mode flips");
}

/// Under a memory limit that leaves every drape the same side, a hillshade
/// that switches between slopes and colors draws into a texture of the
/// format of what it then holds, not into the one it had, or one that a
/// drape of the other kind let go of.
#[test]
fn a_hillshade_lighting_mode_switch_draws_at_an_unchanged_side() {
    let (mut map, drapes) = settled(Tiles::default());
    map.add_layer(CIRCLE, Some("fill"));
    map.add_layer(VIEWPORT_LIT_HILLSHADE, Some("fill"));
    map.add_layer(SECOND_CIRCLE, Some("fill"));
    map.terrain.drape_memory_limit = Some(DRAPE_BYTES);
    // Moving, the map keeps the textures its drapes let go of.
    map.camera_moving = true;
    map.settle();
    let sides = map.texture_sides();
    let hillshade: BTreeSet<_> = drapes.iter().map(|&(tile, _)| (tile, 1)).collect();
    assert!(sides.iter().all(|&(.., side)| side == sides[0].2), "one side: {sides:?}");
    for anchor in ["map", "viewport", "map"] {
        map.edit(Edit::SetLayerProperty {
            layer: "hillshade".to_owned(),
            name: "hillshade-illumination-anchor".to_owned(),
            value: mln_wire::json!(anchor),
        });
        assert_eq!(hillshade, map.settle(), "the drapes drawn for a light anchored to the {anchor}");
        assert_eq!(sides, map.texture_sides());
    }
}

/// A paint transition that finishes on the same frame as a zoom move redraws
/// immediately so the drape does not stay stuck on a mid-transition sample.
#[test]
fn a_finishing_paint_transition_redraws_even_while_zooming() {
    let (mut map, drapes) = settled(Tiles::default());
    let start = crate::tests::start_time();
    map.time_point = Some(start);
    map.edit(Edit::SetTransition(mln_style::PropertyTransition {
        duration: Some(Duration::from_millis(100)),
        ..Default::default()
    }));
    map.frame();

    // Start a 100ms paint transition on line-opacity at `start`.
    map.edit(Edit::SetLayerProperty {
        layer: "line".to_owned(),
        name: "line-opacity".to_owned(),
        value: mln_wire::json!(0.2),
    });
    let (_, repaint, drawn) = map.frame_status();
    assert_eq!(drapes, drawn);
    assert!(repaint);

    // Mid-transition while zooming: redraws (transition active).
    map.camera_moving = true;
    map.time_point = Some(start + Duration::from_millis(50));
    map.transform.jump_to(&CameraOptions { zoom: Some(2.05), ..Default::default() });
    let (_, repaint, drawn) = map.frame_status();
    assert_eq!(drapes, drawn, "active transition redraws while zooming");
    assert!(repaint);

    // On the completion frame, `has_transition()` becomes false; moving zoom
    // on that frame must still draw the final transitioned value.
    map.time_point = Some(start + Duration::from_millis(100));
    map.transform.jump_to(&CameraOptions { zoom: Some(2.10), ..Default::default() });
    let (_, repaint, drawn) = map.frame_status();
    assert_eq!(drapes, drawn, "transition completion frame redraws even while zooming");
    assert!(!repaint);

    // Once the completed frame is drawn, subsequent zoom frames defer again
    // and schedule a settle repaint via `repaint_at`.
    let deferred_at = start + Duration::from_millis(150);
    map.time_point = Some(deferred_at);
    map.transform.jump_to(&CameraOptions { zoom: Some(2.15), ..Default::default() });
    let (_, repaint, repaint_at, drawn) = map.frame_info();
    assert!(drawn.is_empty(), "post-transition zoom frame defers");
    assert!(!repaint, "zoom-only deferral waits for settle timer rather than immediate repaint");
    assert_eq!(repaint_at, Some(deferred_at + Duration::from_millis(100)));
}

/// With a frame clock, zoom-only deferral schedules a settle repaint via
/// `repaint_at` so brief gaps between camera updates do not flush deferred
/// drapes mid-motion, while ending motion or reaching the settle deadline
/// refines drapes progressively (2/frame) and goes idle.
#[test]
fn zoom_deferral_debounces_settle_with_repaint_at() {
    let (mut map, drapes) = settled(Tiles::default());
    let start = crate::tests::start_time();
    map.time_point = Some(start);
    map.frame();

    // Zoom moves while camera_moving: defers and schedules settle at +100ms.
    map.camera_moving = true;
    map.time_point = Some(start + Duration::from_millis(16));
    map.transform.jump_to(&CameraOptions { zoom: Some(2.05), ..Default::default() });
    let (_, repaint, repaint_at, drawn) = map.frame_info();
    assert!(drawn.is_empty());
    assert!(!repaint);
    assert_eq!(repaint_at, Some(start + Duration::from_millis(116)));

    // An inter-event frame 16ms later with unchanged zoom stays deferred.
    map.time_point = Some(start + Duration::from_millis(32));
    let (_, repaint, repaint_at, drawn) = map.frame_info();
    assert!(drawn.is_empty(), "inter-event frame must not prematurely flush deferred drapes");
    assert!(!repaint);
    assert_eq!(repaint_at, Some(start + Duration::from_millis(116)));

    // Once the 100ms settle deadline passes (even with camera_moving still true),
    // drapes refine progressively (2/frame) with immediate repaint until exact.
    map.time_point = Some(start + Duration::from_millis(116));
    let (_, repaint, repaint_at, r1) = map.frame_info();
    assert_eq!(2, r1.len());
    assert!(repaint);
    assert!(repaint_at.is_none());

    map.time_point = Some(start + Duration::from_millis(132));
    let (_, repaint, repaint_at, r2) = map.frame_info();
    assert_eq!(drapes, &r1 | &r2);
    assert!(!repaint);
    assert!(repaint_at.is_none());

    // Ending camera_moving on the same frame that zoom reaches its final value
    // starts refining immediately without waiting for the 100ms settle timer.
    map.camera_moving = true;
    map.time_point = Some(start + Duration::from_millis(200));
    map.transform.jump_to(&CameraOptions { zoom: Some(2.10), ..Default::default() });
    assert!(map.frame_info().3.is_empty());

    map.camera_moving = false;
    map.time_point = Some(start + Duration::from_millis(216));
    map.transform.jump_to(&CameraOptions { zoom: Some(2.12), ..Default::default() });
    let (_, repaint, repaint_at, e1) = map.frame_info();
    assert_eq!(2, e1.len(), "ending camera motion on final zoom frame begins refine immediately");
    assert!(repaint);
    assert!(repaint_at.is_none());
    map.time_point = Some(start + Duration::from_millis(232));
    let (_, repaint, repaint_at, e2) = map.frame_info();
    assert_eq!(drapes, &e1 | &e2);
    assert!(!repaint);
    assert!(repaint_at.is_none());
}

/// When zooming across a terrain tile boundary, brand-new child tiles render
/// progressively (2/frame) while the remaining children sample their retired
/// parent's drape texture at the child's UV sub-rect; once all children finish
/// rendering, the retired parent is dropped.
#[test]
fn new_child_drapes_sample_retired_ancestor_while_rendering_progressively() {
    let mut map = DrapedMap::new(Tiles::default());
    // Center on (0, 0), the seam of 4 tiles at every zoom level z >= 1.
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(0.0, 0.0).unwrap()),
        zoom: Some(2.0),
        ..Default::default()
    });
    map.settle();
    assert_eq!(4, map.textured().len());

    // Zoom into z=3.5 so 4 brand-new z=3 child tiles replace the 4 settled z=2 tiles.
    map.transform.jump_to(&CameraOptions { zoom: Some(3.5), ..Default::default() });
    let (_, repaint, drawn1) = map.frame_status();
    let drapes = map.renderer.renderer.terrain().drapes();
    let stand_ins = drapes.stand_ins();
    assert_eq!(2, drawn1.len(), "caps brand-new child drapes to 2 on the split frame: {drawn1:?}");
    assert_eq!(2, stand_ins.len(), "remaining 2 child drapes sample their retired z=2 parents: {stand_ins:?}");
    assert_eq!(2, drapes.retired_count(), "only the 2 referenced retired parents are held");
    assert!(repaint, "immediate repaint requested to finish remaining child drapes");
    for (tile, _, coords) in &stand_ins {
        assert_eq!(tile.canonical.z, 3);
        assert_eq!(coords[0], 0.5, "z=3 child samples a 0.5x0.5 sub-rect of its z=2 parent");
        assert!(coords[1] == 0.0 || coords[1] == 0.5, "offset_x={}", coords[1]);
        assert!(coords[2] == 0.0 || coords[2] == 0.5, "offset_y={}", coords[2]);
    }

    // Next frame renders the remaining 2 child drapes and drops all retired parents.
    let (_, repaint, drawn2) = map.frame_status();
    assert_eq!(2, drawn2.len());
    assert!(!repaint);
    let drapes = map.renderer.renderer.terrain().drapes();
    assert!(drapes.stand_ins().is_empty(), "no stand-ins remain after draining");
    assert_eq!(0, drapes.retired_count(), "retired parents are dropped once all children render");

    // Under a memory cap sized for 4 drapes, 2 new children + 2 retired parents
    // coexist within the cap on frame 1 (keeping the 2-drape budget), and frame 2
    // finishes the remaining 2 children without exceeding the cap.
    let limit = 4 * DRAPE_BYTES + DEPTH_STENCIL_BYTES;
    map.terrain.drape_memory_limit = Some(limit);
    map.transform.jump_to(&CameraOptions { zoom: Some(4.5), ..Default::default() });
    let (_, repaint, capped1) = map.frame_status();
    let terrain1 = map.renderer.renderer.rendering_stats().terrain;
    assert_eq!(2, capped1.len(), "keeps 2-drape budget when coexisting children + parents fit cap");
    assert!(repaint);
    assert!((terrain1.mem_drapes as u64) <= limit, "frame 1 within cap: {terrain1:?}");
    assert_eq!(2, map.renderer.renderer.terrain().drapes().retired_count());

    let (_, repaint, capped2) = map.frame_status();
    let terrain2 = map.renderer.renderer.rendering_stats().terrain;
    assert_eq!(2, capped2.len(), "finishes remaining 2 children on frame 2");
    assert!(!repaint);
    assert!((terrain2.mem_drapes as u64) <= limit, "frame 2 within cap: {terrain2:?}");
    assert_eq!(0, map.renderer.renderer.terrain().drapes().retired_count());
}

#[test]
fn a_repaint_requested_during_prepare_preserves_coverage_and_refines_on_time() {
    use mln_style::layer::dynamic::{DynamicLayerDesc, DynamicStyleLayerType};
    use mln_style::layer::{LayerTypeInfo, SourceKind};

    use crate::draw::Draws;
    use crate::layer::OnTerrain;
    use crate::layer::dynamic::{
        DynamicFrameTile, DynamicLayerConfig, DynamicLayerHandler, DynamicLayerInstance, DynamicLayerType,
        DynamicPrepareCx,
    };

    #[derive(Clone, Copy)]
    struct Overlay {
        split: Instant,
    }

    impl DynamicLayerHandler for Overlay {
        fn create_instance(&self, _: &crate::layer::LayerValues) -> Box<dyn DynamicLayerInstance> {
            Box::new(*self)
        }
    }

    impl DynamicLayerInstance for Overlay {
        fn prepare(&mut self, cx: &mut DynamicPrepareCx<'_, '_>, _: &[DynamicFrameTile<'_>], _: &mut Draws) {
            if cx.frame.time_point() == Some(self.split) {
                cx.request_repaint_after(DELAY);
            }
        }
    }

    const DELAY: Duration = Duration::from_secs(2);
    let start = crate::tests::start_time();
    let split = start + Duration::from_millis(16);
    let overlay = DynamicStyleLayerType::new(DynamicLayerDesc {
        info: LayerTypeInfo::borrowed("test:overlay", SourceKind::None, true),
        properties: vec![],
        reports_content_elevation: false,
    })
    .unwrap();
    let mut config = DynamicLayerConfig::new(overlay);
    config.terrain = OnTerrain::Drapes;
    let mut builder = crate::tests::registry_builder();
    builder.add_dynamic_layer_type(DynamicLayerType::new(config, Arc::new(Overlay { split }))).unwrap();
    let style = r#"{
        "version": 8,
        "terrain": {"source": "dem"},
        "sources": {"dem": {"type": "raster-dem", "tiles": ["dem/{z}/{x}/{y}.png"], "tileSize": 256}},
        "layers": [{"id": "background", "type": "background"}, {"id": "overlay", "type": "test:overlay"}]
    }"#;
    let mut map = DrapedMap::with_style(Tiles::default(), builder.build(), style);
    map.time_point = Some(start);
    map.transform.jump_to(&CameraOptions { center: Some(LatLng::new(0.0, 0.0).unwrap()), ..Default::default() });
    map.settle();

    // Four children replace the four parents. The overlay asks for a later
    // frame while the first children draw.
    map.time_point = Some(split);
    map.transform.jump_to(&CameraOptions { zoom: Some(3.5), ..Default::default() });
    let (_, repaint, _, drawn) = map.frame_info();
    let drapes = map.renderer.renderer.terrain().drapes();
    let tiles = drapes.sizes();
    assert_eq!(tiles.len(), 4);
    assert_eq!(drawn.len(), 2);
    for (tile, _) in &tiles {
        assert!(drapes.texture(0, tile).is_some(), "missing coverage for {tile:?}");
    }
    assert!(repaint, "the waiting children need the next frame");

    map.time_point = Some(split + Duration::from_millis(16));
    let (_, _, deadline, _) = map.frame_info();
    assert_eq!(map.textured().len(), 4);
    assert_eq!(deadline, Some(split + DELAY));

    // Even during a small zoom, every tile must show the overlay's new
    // evaluation when the deadline arrives.
    map.time_point = deadline;
    map.camera_moving = true;
    map.transform.jump_to(&CameraOptions { zoom: Some(3.55), ..Default::default() });
    assert_eq!(map.frame_info().3.len(), 4);
}

#[test]
fn a_dynamic_drape_layer_redraws_on_deadline_with_stationary_camera() {
    use mln_style::layer::dynamic::{DynamicLayerDesc, DynamicStyleLayerType};
    use mln_style::layer::{LayerTypeInfo, SourceKind};

    use crate::draw::Draws;
    use crate::layer::OnTerrain;
    use crate::layer::dynamic::{
        DynamicFrameTile, DynamicLayerConfig, DynamicLayerHandler, DynamicLayerInstance, DynamicLayerType,
        DynamicPrepareCx,
    };

    #[derive(Clone, Copy)]
    struct ClockOverlay {
        trigger: Instant,
    }

    impl DynamicLayerHandler for ClockOverlay {
        fn create_instance(&self, _: &crate::layer::LayerValues) -> Box<dyn DynamicLayerInstance> {
            Box::new(*self)
        }
    }

    impl DynamicLayerInstance for ClockOverlay {
        fn prepare(&mut self, cx: &mut DynamicPrepareCx<'_, '_>, _: &[DynamicFrameTile<'_>], _: &mut Draws) {
            if cx.frame.time_point() == Some(self.trigger) {
                cx.request_repaint_after(DELAY);
            }
        }
    }

    const DELAY: Duration = Duration::from_secs(2);
    let start = crate::tests::start_time();
    let overlay = DynamicStyleLayerType::new(DynamicLayerDesc {
        info: LayerTypeInfo::borrowed("test:clock-overlay", SourceKind::None, true),
        properties: vec![],
        reports_content_elevation: false,
    })
    .unwrap();
    let mut config = DynamicLayerConfig::new(overlay);
    config.terrain = OnTerrain::Drapes;
    let mut builder = crate::tests::registry_builder();
    builder.add_dynamic_layer_type(DynamicLayerType::new(config, Arc::new(ClockOverlay { trigger: start }))).unwrap();
    let style = r#"{
        "version": 8,
        "terrain": {"source": "dem"},
        "sources": {"dem": {"type": "raster-dem", "tiles": ["dem/{z}/{x}/{y}.png"], "tileSize": 256}},
        "layers": [{"id": "background", "type": "background"}, {"id": "overlay", "type": "test:clock-overlay"}]
    }"#;
    let mut map = DrapedMap::with_style(Tiles::default(), builder.build(), style);
    map.time_point = Some(start);
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(0.0, 0.0).unwrap()),
        zoom: Some(3.0),
        ..Default::default()
    });
    map.settle();
    assert_eq!(map.textured().len(), 4);

    // Without moving the camera or changing style/paint properties, advancing
    // to the scheduled repaint deadline must redraw all four drapes.
    map.time_point = Some(start + DELAY);
    assert_eq!(map.frame_info().3.len(), 4);
}

/// Brand-new terrain drapes that have no retired ancestor stand-in (such as
/// parent tiles entering while zooming out rapidly, or new tiles entering on a
/// fast pan) must draw immediately even when `camera_moving` is true so tiles
/// never flash blank.
#[test]
fn brand_new_drapes_without_stand_in_render_immediately_during_motion() {
    let mut map = DrapedMap::new(Tiles::default());
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(0.0, 0.0).unwrap()),
        zoom: Some(3.0),
        ..Default::default()
    });
    map.settle();
    assert_eq!(4, map.textured().len());

    // Fling zoom out across a tile-zoom boundary (z=3 -> z=2): the retired
    // tiles are children of the new parent tiles, so no ancestor stand-in
    // exists. All 4 parent drapes must draw on this frame with no blank tiles.
    map.camera_moving = true;
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(0.0, 0.0).unwrap()),
        zoom: Some(2.0),
        ..Default::default()
    });
    let (_, repaint_zoom_out, drawn_zoom_out) = map.frame_status();
    assert_eq!(4, drawn_zoom_out.len(), "all parent drapes draw immediately on zoom out: {drawn_zoom_out:?}");
    assert_eq!(4, map.textured().len(), "no parent tile left blank");
    assert!(!repaint_zoom_out);
    assert_eq!(Repaint::Idle, map.renderer.renderer.terrain().drapes().repaint());

    // Fast pan at the same zoom onto unrelated tiles during active motion
    // (no retired ancestor): likewise all 4 draw immediately without flashing blank.
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(0.0, 180.0).unwrap()),
        zoom: Some(2.0),
        ..Default::default()
    });
    let (_, _, drawn_pan) = map.frame_status();
    assert_eq!(4, drawn_pan.len(), "all brand-new drapes draw immediately on pan: {drawn_pan:?}");
    assert_eq!(4, map.textured().len(), "no panned tile left blank");
    assert_eq!(Repaint::Idle, map.renderer.renderer.terrain().drapes().repaint());
}

/// A standalone viewport-lit hillshade stack renders into a tile-size drape
/// (half the side, 4× fewer texels than plain vector drapes).
#[test]
fn surface_lit_hillshade_drapes_use_tile_resolution() {
    let (mut map, _) = settled(Tiles::default());
    map.add_layer(VIEWPORT_LIT_HILLSHADE, Some("fill"));
    map.settle();
    let stats = map.renderer.renderer.rendering_stats().terrain;
    // Stack 0 (background + raster): 4 plain 1024 drapes.
    // Stack 1 (viewport-lit hillshade): 4 lit 512 drapes.
    // Stack 2 (fill + line in north-west): 1 plain 1024 drape.
    // Plus depth/stencil attachments for sides 1024 and 512.
    let plain_bytes = 5 * DRAPE_BYTES;
    let lit_bytes = 4 * (512 * 512 * 4 * 4 / 3);
    let ds_bytes = DEPTH_STENCIL_BYTES + 512 * 512 * 4;
    assert_eq!(stats.mem_drapes as u64, plain_bytes + lit_bytes + ds_bytes);
}

/// Off-screen cached drapes are counted in `mem_drapes`, reused with zero
/// redraws when tiles re-enter the viewport, and released once the idle
/// cleanup deadline passes; pooled textures recycled from invalidated or
/// evicted drapes follow the shorter settle deadline.
#[test]
fn pooled_drape_textures_are_counted_and_released_when_idle() {
    let mut map = DrapedMap::new(Tiles::default());
    let start = crate::tests::start_time();
    map.time_point = Some(start);
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(0.0, 90.0).unwrap()),
        zoom: Some(3.0),
        ..Default::default()
    });
    map.settle();
    assert_eq!(0, map.renderer.renderer.terrain().drapes().pooled_count());
    assert_eq!(0, map.renderer.renderer.terrain().drapes().cached_count());

    // Pan onto the interior of one of those 4 tiles while `camera_moving` stays
    // true: 3 tiles leave the viewport into the off-screen LRU cache, remain
    // counted in `mem_drapes`, and schedule the idle cache cleanup deadline.
    map.camera_moving = true;
    let pause_at = start + Duration::from_secs(1);
    map.time_point = Some(pause_at);
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(21.0, 67.5).unwrap()),
        zoom: Some(3.0),
        ..Default::default()
    });
    let (_, _, _, drawn_after_drop) = map.frame_info();
    assert!(drawn_after_drop.is_empty());
    let cached_now = map.renderer.renderer.terrain().drapes().cached_count();
    assert_eq!(3, cached_now, "dropped tile drapes enter the off-screen LRU cache");
    let expected_cache_deadline = pause_at + Duration::from_secs(5);
    assert_eq!(
        Repaint::At(expected_cache_deadline),
        map.renderer.renderer.terrain().drapes().repaint(),
        "cached drapes schedule idle cleanup rather than immediate repaint"
    );
    let stats_cached = map.renderer.renderer.rendering_stats().terrain;
    assert_eq!(1, stats_cached.drapes);
    assert_eq!(
        (stats_cached.drapes + cached_now) as u64 * DRAPE_BYTES + DEPTH_STENCIL_BYTES,
        stats_cached.mem_drapes as u64,
        "mem_drapes includes cached off-screen GPU textures"
    );

    // Moving back over all 4 tiles before the deadline restores the 3 cached
    // drapes with zero redraws.
    map.time_point = Some(pause_at + Duration::from_millis(16));
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(0.0, 90.0).unwrap()),
        zoom: Some(3.0),
        ..Default::default()
    });
    let (_, _, _, drawn_reuse) = map.frame_info();
    assert!(drawn_reuse.is_empty(), "re-entering cached tiles redraws nothing: {drawn_reuse:?}");
    assert_eq!(0, map.renderer.renderer.terrain().drapes().cached_count());

    // Dropping 3 tiles again schedules the cache idle deadline: once any
    // immediate repaints settle, `RenderFrameFinished` reports the deadline
    // and advancing to it releases the cached textures.
    let second_pause = pause_at + Duration::from_millis(32);
    map.time_point = Some(second_pause);
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(21.0, 67.5).unwrap()),
        zoom: Some(3.0),
        ..Default::default()
    });
    map.frame_info();
    let second_deadline = second_pause + Duration::from_secs(5);
    assert_eq!(Repaint::At(second_deadline), map.renderer.renderer.terrain().drapes().repaint());
    assert_eq!(3, map.renderer.renderer.terrain().drapes().cached_count());

    let mut now = second_pause;
    let repaint_at_settled = loop {
        now += Duration::from_millis(16);
        assert!(now < second_deadline, "immediate repaints did not settle before cleanup deadline");
        map.time_point = Some(now);
        let (_, repaint_now, repaint_at, _) = map.frame_info();
        if !repaint_now {
            break repaint_at;
        }
    };
    assert_eq!(Some(second_deadline), repaint_at_settled);
    assert_eq!(3, map.renderer.renderer.terrain().drapes().cached_count());

    map.time_point = Some(second_deadline);
    let (_, repaint_done, repaint_at_done, _) = map.frame_info();
    assert!(!repaint_done);
    assert_eq!(Repaint::Idle, map.renderer.renderer.terrain().drapes().repaint());
    assert_eq!(None, repaint_at_done);
    assert_eq!(0, map.renderer.renderer.terrain().drapes().cached_count(), "cache cleared at deadline");
    assert_eq!(0, map.renderer.renderer.terrain().drapes().pooled_count());
}

/// Off-screen cached drapes evict before active drapes shrink under a memory
/// limit, keeping `mem_drapes` within `drape_memory_limit`.
#[test]
fn off_screen_drape_cache_respects_byte_cap() {
    let mut map = DrapedMap::new(Tiles::default());
    let start = crate::tests::start_time();
    map.time_point = Some(start);
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(0.0, 90.0).unwrap()),
        zoom: Some(3.0),
        ..Default::default()
    });
    map.settle();

    // Limit fits 2 full-res drapes + depth/stencil: when 3 of the 4 tiles leave
    // the viewport, at most 1 off-screen tile may stay cached and total memory
    // stays within the cap while the 1 active tile keeps full 1024 resolution.
    let limit = 2 * DRAPE_BYTES + DEPTH_STENCIL_BYTES;
    map.terrain.drape_memory_limit = Some(limit);
    map.camera_moving = true;
    map.time_point = Some(start + Duration::from_secs(1));
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(21.0, 67.5).unwrap()),
        zoom: Some(3.0),
        ..Default::default()
    });
    map.frame_info();
    let stats = map.renderer.renderer.rendering_stats().terrain;
    assert_eq!(1, stats.drapes);
    assert!(map.renderer.renderer.terrain().drapes().cached_count() <= 1);
    assert!((stats.mem_drapes as u64) <= limit, "mem_drapes exceeded cap: {stats:?} > {limit}");
    assert!(map.sides().iter().all(|&(_, side)| side == 1024), "active tile stays full resolution");
}

/// On a 2× display, active camera motion defers 1024 -> 2048 `HiDPI` drape
/// upgrades so perspective/zoom oscillation does not thrash 2048² renders
/// mid-motion, then refines every drape's actual texture to 2048 once motion
/// settles.
#[test]
fn mid_motion_hidpi_drape_resize_defers_until_settled() {
    let mut map = DrapedMap::new(Tiles::default());
    let start = crate::tests::start_time();
    map.time_point = Some(start);
    map.pixel_ratio = 2.0;
    map.renderer.renderer.set_pixel_ratio(2.0);
    map.settle();
    assert_eq!(4, map.texture_sides().len());
    assert!(map.texture_sides().iter().all(|&(_, _, side)| side == 1024));

    // Crossing the 1280 px threshold during active motion keeps the existing
    // 1024 textures with zero redraws and schedules a settle refinement.
    let mem_1024 = map.renderer.renderer.rendering_stats().terrain.mem_drapes;
    map.camera_moving = true;
    let move_at = start + Duration::from_millis(16);
    map.time_point = Some(move_at);
    map.transform.jump_to(&CameraOptions { zoom: Some(2.40), ..Default::default() });
    let (_, _, _, drawn_moving) = map.frame_info();
    assert!(drawn_moving.is_empty(), "mid-motion HiDPI upgrade should defer: {drawn_moving:?}");
    assert!(
        map.texture_sides().iter().all(|&(_, _, side)| side == 1024),
        "actual textures must remain 1024 during active motion: {:?}",
        map.texture_sides()
    );
    assert_eq!(mem_1024, map.renderer.renderer.rendering_stats().terrain.mem_drapes);
    assert_ne!(Repaint::Idle, map.renderer.renderer.terrain().drapes().repaint());

    // Once motion stops and the settle delay passes, pump frames until drapes
    // reach `Repaint::Idle` and verify every rendered texture refined to 2048.
    map.camera_moving = false;
    let mut now = move_at + Duration::from_millis(150);
    let mut refined = BTreeSet::new();
    for _ in 0..8 {
        map.time_point = Some(now);
        let (_, repaint_now, _, drawn) = map.frame_info();
        refined.extend(drawn);
        if !repaint_now && map.renderer.renderer.terrain().drapes().repaint() == Repaint::Idle {
            break;
        }
        now += Duration::from_millis(16);
    }
    assert_eq!(Repaint::Idle, map.renderer.renderer.terrain().drapes().repaint());
    assert_eq!(4, refined.len(), "all 4 drapes should refine to 2048: {refined:?}");
    assert!(map.renderer.renderer.rendering_stats().terrain.mem_drapes > mem_1024);
    assert_eq!(4, map.texture_sides().len());
    assert!(
        map.texture_sides().iter().all(|&(_, _, side)| side == 2048),
        "all rendered textures should be 2048 after settling: {:?}",
        map.texture_sides()
    );
}

/// Changing the screen's pixel ratio only redraws drapes whose target side
/// changes: a change within the same power-of-two bucket keeps the existing
/// drapes without redrawing (each drape derives its own pixel ratio from its
/// texel density), while crossing the high-DPI threshold grows them to 2048.
#[test]
fn changing_screen_pixel_ratio_only_redraws_drapes_when_side_changes() {
    let (mut map, drapes) = settled(Tiles::default());
    assert!(map.sides().iter().all(|&(_, side)| side == 1024));

    // At zoom 2.0 a 512 px tile spans 1024 physical px at 2× DPR (<= 1280),
    // keeping 1024 drapes with no redraw.
    map.pixel_ratio = 2.0;
    map.renderer.renderer.set_pixel_ratio(2.0);
    assert!(map.frame().1.is_empty());
    assert!(map.sides().iter().all(|&(_, side)| side == 1024));

    // At 3× DPR the span is 1536 physical px (> 1280), stepping drapes up to
    // 2048 and redrawing them once.
    map.pixel_ratio = 3.0;
    map.renderer.renderer.set_pixel_ratio(3.0);
    assert_eq!(drapes, map.frame().1);
    assert!(map.sides().iter().all(|&(_, side)| side == 2048));

    // Further pixel ratio increases stay capped at 2048 and do not redraw.
    map.pixel_ratio = 3.5;
    map.renderer.renderer.set_pixel_ratio(3.5);
    assert!(map.frame().1.is_empty());
    assert!(map.sides().iter().all(|&(_, side)| side == 2048));
}

/// On a 2× display, drapes step from 1024 to 2048 once a tile's physical span
/// exceeds 1280 px, hold 2048 across the hysteresis band, shrink back to 1024
/// below 1126 px, and size near vs far pitched tiles independently.
#[test]
fn hidpi_drape_sizes_track_per_tile_screen_span_and_hysteresis() {
    let (mut map, _) = settled(Tiles::default());
    map.pixel_ratio = 2.0;
    map.renderer.renderer.set_pixel_ratio(2.0);
    map.frame();
    assert!(map.sides().iter().all(|&(_, side)| side == 1024), "1024 px span at z=2.0");

    // At z=2.40 a z2 tile spans 512 * 2^0.4 * 2 ≈ 1351 px (> 1280) -> 2048.
    map.transform.jump_to(&CameraOptions { zoom: Some(2.40), ..Default::default() });
    map.frame();
    assert!(map.sides().iter().all(|&(_, side)| side == 2048), "grows to 2048 at z=2.40");

    // At z=2.20 span ≈ 1193 px (inside hysteresis band 1126..=1280) -> stays 2048.
    map.transform.jump_to(&CameraOptions { zoom: Some(2.20), ..Default::default() });
    map.frame();
    assert!(map.sides().iter().all(|&(_, side)| side == 2048), "holds 2048 in hysteresis band");

    // At z=2.05 span ≈ 1060 px (<= 1126) -> shrinks back to 1024.
    map.transform.jump_to(&CameraOptions { zoom: Some(2.05), ..Default::default() });
    map.frame();
    assert!(map.sides().iter().all(|&(_, side)| side == 1024), "shrinks back to 1024 below 1126 px");

    // Pitched 2× view sizes near foreground tiles at 2048 and distant horizon tiles at 1024.
    map.transform.jump_to(&CameraOptions { zoom: Some(8.4), pitch: Some(75.0), ..Default::default() });
    map.settle();
    let sides: Vec<u32> = map.sides().into_iter().map(|(_, side)| side).collect();
    assert!(sides.contains(&2048), "expected 2048 for near pitched tiles: {sides:?}");
    assert!(sides.contains(&1024), "expected 1024 for distant pitched tiles: {sides:?}");
}

/// `reduce_memory_use` immediately frees off-screen cached drapes and clears
/// idle cleanup timers while keeping active drapes and active retired stand-ins
/// intact.
#[test]
fn reduce_memory_use_drops_offscreen_drape_cache_and_keeps_active_and_stand_ins() {
    let mut map = DrapedMap::new(Tiles::default());
    let start = crate::tests::start_time();
    map.time_point = Some(start);
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(0.0, 90.0).unwrap()),
        zoom: Some(3.0),
        ..Default::default()
    });
    map.settle();

    // Pan onto 1 of the 4 tiles so 3 tiles move into the off-screen LRU cache.
    map.camera_moving = true;
    map.time_point = Some(start + Duration::from_secs(1));
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(21.0, 67.5).unwrap()),
        zoom: Some(3.0),
        ..Default::default()
    });
    map.frame_info();
    assert_eq!(3, map.renderer.renderer.terrain().drapes().cached_count());
    let stats_before = map.renderer.renderer.rendering_stats();
    assert_eq!(4 * DRAPE_BYTES + DEPTH_STENCIL_BYTES, stats_before.terrain.mem_drapes as u64);

    // `reduce_memory_use` releases the 3 cached off-screen drapes immediately
    // without disturbing the active drape or leaving a pending cleanup timer.
    map.renderer.renderer.reduce_memory_use(&mut map.renderer.gpu);
    assert_eq!(0, map.renderer.renderer.terrain().drapes().cached_count());
    assert_eq!(0, map.renderer.renderer.terrain().drapes().pooled_count());
    assert_eq!(Repaint::Idle, map.renderer.renderer.terrain().drapes().repaint());
    let stats_after = map.renderer.renderer.rendering_stats();
    assert_eq!(1, stats_after.terrain.drapes);
    assert_eq!(DRAPE_BYTES + DEPTH_STENCIL_BYTES, stats_after.terrain.mem_drapes as u64);
    assert!(
        stats_before.mem_textures.saturating_sub(stats_after.mem_textures) as u64 >= 3 * DRAPE_BYTES,
        "GPU texture memory should drop by at least the 3 freed off-screen drapes: {} -> {}",
        stats_before.mem_textures,
        stats_after.mem_textures
    );

    // Drawing the same view again reuses the active drape with zero redraws.
    map.camera_moving = false;
    map.time_point = Some(start + Duration::from_secs(2));
    let (_, _, _, drawn_after) = map.frame_info();
    assert!(drawn_after.is_empty(), "active drape must stay intact: {drawn_after:?}");

    // During progressive child rendering, `reduce_memory_use` drops unreferenced
    // off-screen cached parents while keeping active retired stand-ins intact.
    map.transform.jump_to(&CameraOptions {
        center: Some(LatLng::new(0.0, 0.0).unwrap()),
        zoom: Some(2.0),
        ..Default::default()
    });
    map.settle();
    map.transform.jump_to(&CameraOptions { zoom: Some(3.5), ..Default::default() });
    map.frame_status();
    assert_eq!(2, map.renderer.renderer.terrain().drapes().retired_count());
    assert!(map.renderer.renderer.terrain().drapes().cached_count() >= 2);
    assert_eq!(Repaint::Now, map.renderer.renderer.terrain().drapes().repaint());

    map.renderer.renderer.reduce_memory_use(&mut map.renderer.gpu);
    assert_eq!(0, map.renderer.renderer.terrain().drapes().cached_count());
    assert_eq!(0, map.renderer.renderer.terrain().drapes().pooled_count());
    assert_eq!(2, map.renderer.renderer.terrain().drapes().retired_count());
    assert_eq!(2, map.renderer.renderer.terrain().drapes().stand_ins().len());
    assert_eq!(Repaint::Now, map.renderer.renderer.terrain().drapes().repaint());

    let (_, repaint, drawn_finish) = map.frame_status();
    assert_eq!(2, drawn_finish.len());
    assert!(!repaint);
    assert_eq!(0, map.renderer.renderer.terrain().drapes().retired_count());
}
