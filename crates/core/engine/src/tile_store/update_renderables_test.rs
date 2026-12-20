use super::*;

/// How far a stored tile got.
#[derive(Clone, Copy, Debug)]
enum State {
    /// Nothing to show, and no source tried yet.
    Pending,
    /// Nothing to show; the cache was tried.
    Tried,
    /// Nothing to show; loaded, so the network has nothing for it either.
    Loaded,
    /// Loaded, and the source doesn't have it: only a parent (from `Some(z)`
    /// up, or any parent if `None`) stands in for it.
    Missing(Option<u8>),
    /// Ready to render.
    Ready,
}

impl State {
    fn status(self) -> TileStatus {
        match self {
            State::Pending => {
                TileStatus { renderable: false, tried_optional: false, loaded: false, stand_in: StandIn::Normal }
            }
            State::Tried => {
                TileStatus { renderable: false, tried_optional: true, loaded: false, stand_in: StandIn::Normal }
            }
            State::Loaded => {
                TileStatus { renderable: false, tried_optional: true, loaded: true, stand_in: StandIn::Normal }
            }
            State::Missing(lowest_zoom) => TileStatus {
                renderable: false,
                tried_optional: true,
                loaded: true,
                stand_in: StandIn::Missing { lowest_zoom },
            },
            State::Ready => {
                TileStatus { renderable: true, tried_optional: true, loaded: true, stand_in: StandIn::Normal }
            }
        }
    }
}

/// Tiny in-memory cover backed by `HashMap<DataTileID, TileStatus>`.
#[derive(Default)]
struct Tiles {
    tiles: HashMap<DataTileID, TileStatus>,
    created: Vec<DataTileID>,
}

impl Tiles {
    fn from_states(stored: impl IntoIterator<Item = (DataTileID, State)>) -> Self {
        Tiles { tiles: stored.into_iter().map(|(id, state)| (id, state.status())).collect(), created: Vec::new() }
    }
}

impl CoverStorage for Tiles {
    fn status(&mut self, id: &DataTileID) -> Option<TileStatus> {
        self.tiles.get(id).copied()
    }

    fn ensure(&mut self, id: &DataTileID, _necessity: TileNecessity, _order: TileLoadOrder) -> Option<TileStatus> {
        if let Some(&status) = self.tiles.get(id) {
            return Some(status);
        }
        let status = State::Pending.status();
        self.tiles.insert(*id, status);
        self.created.push(*id);
        Some(status)
    }

    fn for_each_renderable(&mut self, max_zoom: u8, f: &mut dyn FnMut(DataTileID)) {
        for (&id, status) in &self.tiles {
            if status.renderable && id.canonical.z <= max_zoom {
                f(id);
            }
        }
    }
}

/// Canonical tile `z/x/y`.
fn d(z: u8, x: u32, y: u32) -> DataTileID {
    DataTileID::from_zxy(z, x, y)
}

/// Ideal tile `z/x/y` at wrap 0.
fn t(z: u8, x: u32, y: u32) -> OverscaledTileID {
    OverscaledTileID::from_zxy(z, x, y)
}

/// Tile `z/x/y`, overscaled to `overscaled_z`, at wrap 0.
fn o(overscaled_z: u8, (z, x, y): (u8, u32, u32)) -> OverscaledTileID {
    OverscaledTileID::with_zxy(overscaled_z, 0, z, x, y)
}

/// Tile `z/x/y` of the world copy `wrap`.
fn w(wrap: i16, (z, x, y): (u8, u32, u32)) -> OverscaledTileID {
    OverscaledTileID::with_zxy(z, wrap, z, x, y)
}

fn sorted<T: Ord>(mut list: Vec<T>) -> Vec<T> {
    list.sort();
    list
}

fn rendered_ids(plan: &CoverPlan) -> Vec<OverscaledTileID> {
    for (&unwrapped, &key) in &plan.rendered {
        assert_eq!(unwrapped.canonical, key.canonical, "a tile renders its canonical position");
    }
    sorted(plan.rendered.iter().map(|(&unwrapped, &key)| key.unwrap_to(unwrapped.wrap)).collect())
}

fn retained_by_necessity(plan: &CoverPlan, necessity: TileNecessity) -> Vec<DataTileID> {
    sorted(plan.retained.iter().filter(|(_, entry)| entry.necessity == necessity).map(|&(id, _)| id).collect())
}

struct Case {
    what: &'static str,
    zoom_range: (u8, u8),
    max_parent_overscale_factor: Option<u8>,
    ideal: Vec<OverscaledTileID>,
    stored: Vec<(OverscaledTileID, State)>,
    rendered: Vec<OverscaledTileID>,
    required: Vec<OverscaledTileID>,
    optional: Vec<OverscaledTileID>,
    created: Vec<OverscaledTileID>,
}

impl Default for Case {
    fn default() -> Self {
        Case {
            what: "",
            zoom_range: (0, 16),
            max_parent_overscale_factor: None,
            ideal: Vec::new(),
            stored: Vec::new(),
            rendered: Vec::new(),
            required: Vec::new(),
            optional: Vec::new(),
            created: Vec::new(),
        }
    }
}

/// Each ideal tile renders itself once it's ready. Until then, it's
/// required, and what's ready of its children, or else of its nearest
/// parent, renders in its place, retained as optional; a missing parent is
/// created once the tile below it tried the cache, and is required once
/// that tile loaded without data. Only a parent stands in for a tile its
/// source doesn't have, from the zoom level its source allows.
#[test]
fn renderables_stand_in_for_the_ideal_tiles_that_arent_ready() {
    use State::*;
    let cases = [
        Case {
            what: "a ready ideal tile",
            ideal: vec![t(1, 1, 1)],
            stored: vec![(t(1, 1, 1), Ready)],
            rendered: vec![t(1, 1, 1)],
            required: vec![t(1, 1, 1)],
            ..Case::default()
        },
        Case {
            what: "a missing ideal tile, without parents",
            ideal: vec![t(1, 0, 1)],
            required: vec![t(1, 0, 1)],
            created: vec![t(1, 0, 1)],
            ..Case::default()
        },
        Case {
            what: "an ideal tile that tried the cache",
            ideal: vec![t(1, 0, 1)],
            stored: vec![(t(1, 0, 1), Tried)],
            required: vec![t(1, 0, 1)],
            optional: vec![t(0, 0, 0)],
            created: vec![t(0, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a parent that isn't ready",
            ideal: vec![t(2, 0, 0)],
            stored: vec![(t(1, 0, 0), Pending), (t(2, 0, 0), Pending)],
            required: vec![t(2, 0, 0)],
            optional: vec![t(1, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a ready parent",
            ideal: vec![t(1, 0, 1), t(1, 1, 0)],
            stored: vec![(t(0, 0, 0), Ready), (t(1, 0, 1), Pending)],
            rendered: vec![t(0, 0, 0)],
            required: vec![t(1, 0, 1), t(1, 1, 0)],
            optional: vec![t(0, 0, 0)],
            created: vec![t(1, 1, 0)],
            ..Case::default()
        },
        Case {
            what: "a ready parent beside a ready ideal tile",
            ideal: vec![t(1, 0, 0), t(1, 0, 1)],
            stored: vec![(t(0, 0, 0), Ready), (t(1, 0, 1), Ready)],
            rendered: vec![t(0, 0, 0), t(1, 0, 1)],
            required: vec![t(1, 0, 0), t(1, 0, 1)],
            optional: vec![t(0, 0, 0)],
            created: vec![t(1, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a ready tile that isn't a parent",
            ideal: vec![t(2, 0, 0)],
            stored: vec![(t(1, 1, 0), Ready), (t(2, 0, 0), Tried)],
            required: vec![t(2, 0, 0)],
            optional: vec![t(1, 0, 0)],
            created: vec![t(1, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "the ready parent of the next ideal tile",
            ideal: vec![t(2, 0, 0), t(2, 2, 0)],
            stored: vec![(t(1, 1, 0), Ready), (t(1, 0, 0), Pending), (t(2, 0, 0), Tried)],
            rendered: vec![t(1, 1, 0)],
            required: vec![t(2, 0, 0), t(2, 2, 0)],
            optional: vec![t(1, 0, 0), t(1, 1, 0)],
            created: vec![t(2, 2, 0)],
            ..Case::default()
        },
        Case {
            what: "a parent below the zoom range",
            zoom_range: (2, 16),
            ideal: vec![t(2, 0, 0)],
            stored: vec![(t(1, 0, 0), Ready), (t(2, 0, 0), Tried)],
            required: vec![t(2, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "some ready children, and no parent",
            ideal: vec![t(0, 0, 0)],
            stored: vec![(t(1, 0, 0), Ready), (t(1, 1, 0), Ready)],
            rendered: vec![t(1, 0, 0), t(1, 1, 0)],
            required: vec![t(0, 0, 0)],
            optional: vec![t(1, 0, 0), t(1, 1, 0)],
            created: vec![t(0, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "ready grandchildren, and no child or parent",
            ideal: vec![t(0, 0, 0)],
            stored: vec![(t(0, 0, 0), Pending), (t(2, 0, 0), Ready), (t(2, 1, 0), Ready)],
            rendered: vec![t(2, 0, 0), t(2, 1, 0)],
            required: vec![t(0, 0, 0)],
            optional: vec![t(2, 0, 0), t(2, 1, 0)],
            ..Case::default()
        },
        Case {
            what: "some ready children and a ready parent",
            ideal: vec![t(1, 0, 0)],
            stored: vec![(t(0, 0, 0), Ready), (t(2, 0, 0), Ready), (t(2, 0, 1), Ready), (t(2, 1, 0), Ready)],
            rendered: vec![t(0, 0, 0), t(2, 0, 0), t(2, 0, 1), t(2, 1, 0)],
            required: vec![t(1, 0, 0)],
            optional: vec![t(0, 0, 0), t(2, 0, 0), t(2, 0, 1), t(2, 1, 0)],
            created: vec![t(1, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "every child ready, and a ready parent",
            ideal: vec![t(1, 0, 0)],
            stored: vec![
                (t(0, 0, 0), Ready),
                (t(1, 0, 0), Pending),
                (t(2, 0, 0), Ready),
                (t(2, 0, 1), Ready),
                (t(2, 1, 0), Ready),
                (t(2, 1, 1), Ready),
            ],
            rendered: vec![t(2, 0, 0), t(2, 0, 1), t(2, 1, 0), t(2, 1, 1)],
            required: vec![t(1, 0, 0)],
            optional: vec![t(2, 0, 0), t(2, 0, 1), t(2, 1, 0), t(2, 1, 1)],
            ..Case::default()
        },
        Case {
            what: "a parent that two ideal tiles share",
            ideal: vec![t(8, 0, 0), t(8, 1, 0)],
            stored: vec![(t(4, 0, 0), Ready)],
            rendered: vec![t(4, 0, 0)],
            required: vec![t(8, 0, 0), t(8, 1, 0)],
            optional: vec![t(4, 0, 0)],
            created: vec![t(8, 0, 0), t(8, 1, 0)],
            ..Case::default()
        },
        Case {
            what: "a parent shared across world copies",
            ideal: vec![w(-1, (1, 1, 0)), t(1, 0, 0), t(1, 1, 0), w(1, (1, 0, 0))],
            stored: vec![(t(0, 0, 0), Ready)],
            rendered: vec![w(-1, (0, 0, 0)), t(0, 0, 0), w(1, (0, 0, 0))],
            required: vec![t(1, 0, 0), t(1, 1, 0)],
            optional: vec![t(0, 0, 0)],
            created: vec![t(1, 0, 0), t(1, 1, 0)],
            ..Case::default()
        },
        Case {
            what: "a parent that tried the cache, and its missing parent",
            ideal: vec![t(6, 0, 0)],
            stored: vec![(t(6, 0, 0), Tried), (t(5, 0, 0), Tried)],
            required: vec![t(6, 0, 0)],
            optional: vec![t(5, 0, 0), t(4, 0, 0)],
            created: vec![t(4, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "parents that tried the cache, up to a ready one",
            ideal: vec![t(6, 0, 0)],
            stored: vec![(t(6, 0, 0), Tried), (t(5, 0, 0), Tried), (t(4, 0, 0), Tried), (t(3, 0, 0), Ready)],
            rendered: vec![t(3, 0, 0)],
            required: vec![t(6, 0, 0)],
            optional: vec![t(5, 0, 0), t(4, 0, 0), t(3, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a parent's ascent stops at the maximum overscale factor",
            max_parent_overscale_factor: Some(3),
            ideal: vec![t(4, 0, 0)],
            stored: vec![(t(0, 0, 0), Ready)],
            required: vec![t(4, 0, 0)],
            created: vec![t(4, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a parent at the maximum overscale factor",
            max_parent_overscale_factor: Some(4),
            ideal: vec![t(4, 0, 0)],
            stored: vec![(t(0, 0, 0), Ready)],
            rendered: vec![t(0, 0, 0)],
            required: vec![t(4, 0, 0)],
            optional: vec![t(0, 0, 0)],
            created: vec![t(4, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a missing tile's parents stop at its lowest stand-in",
            ideal: vec![t(6, 0, 0)],
            stored: vec![
                (t(6, 0, 0), Missing(Some(4))),
                (t(5, 0, 0), Loaded),
                (t(4, 0, 0), Loaded),
                (t(3, 0, 0), Ready),
            ],
            required: vec![t(6, 0, 0), t(5, 0, 0), t(4, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a missing tile's parent rather than its children",
            ideal: vec![t(6, 0, 0)],
            stored: vec![
                (t(6, 0, 0), Missing(Some(4))),
                (t(7, 0, 0), Ready),
                (t(7, 1, 0), Ready),
                (t(7, 0, 1), Ready),
                (t(7, 1, 1), Ready),
                (t(5, 0, 0), Ready),
            ],
            rendered: vec![t(5, 0, 0)],
            required: vec![t(6, 0, 0), t(5, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "an unbounded missing tile suppresses children and prefetched descendants",
            ideal: vec![t(6, 0, 0)],
            stored: vec![
                (t(6, 0, 0), Missing(None)),
                (t(7, 0, 0), Ready),
                (t(8, 0, 0), Ready),
                (t(5, 0, 0), Loaded),
                (t(4, 0, 0), Ready),
            ],
            rendered: vec![t(4, 0, 0)],
            required: vec![t(6, 0, 0), t(5, 0, 0), t(4, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "no children of a missing tile without a parent in reach",
            ideal: vec![t(6, 0, 0)],
            stored: vec![(t(6, 0, 0), Missing(Some(6))), (t(7, 0, 0), Ready)],
            required: vec![t(6, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a missing tile's parent at its lowest stand-in",
            ideal: vec![t(6, 0, 0)],
            stored: vec![
                (t(6, 0, 0), Missing(Some(3))),
                (t(5, 0, 0), Loaded),
                (t(4, 0, 0), Loaded),
                (t(3, 0, 0), Ready),
            ],
            rendered: vec![t(3, 0, 0)],
            required: vec![t(6, 0, 0), t(5, 0, 0), t(4, 0, 0), t(3, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a parent past another missing tile's lowest stand-in",
            ideal: vec![t(6, 0, 0), t(5, 1, 0)],
            stored: vec![
                (t(6, 0, 0), Missing(Some(4))),
                (t(5, 0, 0), Loaded),
                (t(4, 0, 0), Loaded),
                (t(5, 1, 0), Missing(Some(2))),
                (t(3, 0, 0), Ready),
            ],
            rendered: vec![t(3, 0, 0)],
            required: vec![t(6, 0, 0), t(5, 0, 0), t(4, 0, 0), t(5, 1, 0), t(3, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "an ideal tile that loaded without data",
            zoom_range: (0, 6),
            ideal: vec![t(6, 0, 0)],
            stored: vec![(t(6, 0, 0), Loaded)],
            required: vec![t(6, 0, 0), t(5, 0, 0)],
            created: vec![t(5, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a pending ideal tile whose existing parent tried cache probes its grandparent",
            zoom_range: (0, 6),
            ideal: vec![t(6, 0, 0)],
            stored: vec![(t(5, 0, 0), Tried)],
            required: vec![t(6, 0, 0)],
            optional: vec![t(5, 0, 0), t(4, 0, 0)],
            created: vec![t(6, 0, 0), t(4, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "overscaled tiles that loaded without data",
            zoom_range: (0, 2),
            ideal: vec![o(4, (2, 0, 0))],
            stored: vec![
                (o(4, (2, 0, 0)), Loaded),
                (o(3, (2, 0, 0)), Loaded),
                (t(2, 0, 0), Loaded),
                (t(1, 0, 0), Ready),
            ],
            rendered: vec![t(1, 0, 0)],
            required: vec![o(4, (2, 0, 0)), o(3, (2, 0, 0)), t(2, 0, 0), t(1, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a deeper tile past the maximum zoom",
            zoom_range: (0, 2),
            ideal: vec![t(2, 0, 0)],
            stored: vec![(t(3, 0, 0), Ready), (t(2, 0, 0), Tried)],
            required: vec![t(2, 0, 0)],
            optional: vec![t(1, 0, 0)],
            created: vec![t(1, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "the tile an overscaled ideal tile is cut from",
            zoom_range: (0, 2),
            ideal: vec![o(3, (2, 0, 0))],
            stored: vec![(t(2, 0, 0), Ready)],
            rendered: vec![t(2, 0, 0)],
            required: vec![o(3, (2, 0, 0))],
            optional: vec![t(2, 0, 0)],
            created: vec![o(3, (2, 0, 0))],
            ..Case::default()
        },
        Case {
            what: "a ready overscaled ideal tile",
            zoom_range: (0, 2),
            ideal: vec![o(3, (2, 0, 0))],
            stored: vec![(t(2, 0, 0), Ready), (o(3, (2, 0, 0)), Ready)],
            rendered: vec![o(3, (2, 0, 0))],
            required: vec![o(3, (2, 0, 0))],
            ..Case::default()
        },
        Case {
            what: "a tile and the same tile overscaled",
            zoom_range: (0, 2),
            ideal: vec![t(2, 0, 0)],
            stored: vec![(t(2, 0, 0), Ready), (o(3, (2, 0, 0)), Ready)],
            rendered: vec![t(2, 0, 0)],
            required: vec![t(2, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "the overscaled tile of a missing one at the maximum zoom",
            zoom_range: (0, 2),
            ideal: vec![t(2, 0, 0)],
            stored: vec![(o(3, (2, 0, 0)), Ready)],
            rendered: vec![o(3, (2, 0, 0))],
            required: vec![t(2, 0, 0)],
            optional: vec![o(3, (2, 0, 0))],
            created: vec![t(2, 0, 0)],
            ..Case::default()
        },
        Case {
            what: "a parent of an overscaled ideal tile that tried the cache",
            zoom_range: (0, 2),
            ideal: vec![o(3, (2, 0, 0))],
            stored: vec![(o(3, (2, 0, 0)), Tried), (t(1, 0, 0), Ready)],
            rendered: vec![t(1, 0, 0)],
            required: vec![o(3, (2, 0, 0))],
            optional: vec![t(2, 0, 0), t(1, 0, 0)],
            created: vec![t(2, 0, 0)],
            ..Case::default()
        },
    ];

    let mut plan = CoverPlan::default();
    for case in cases {
        let mut tiles = Tiles::from_states(case.stored.into_iter().map(|(id, state)| (id.data_id(), state)));
        let request = CoverRequest {
            ideal: &case.ideal,
            coarse: &[],
            terrain_reads: &[],
            aux_reads: &[],
            zoom_range: Range::new(case.zoom_range.0, case.zoom_range.1),
            max_parent_overscale_factor: case.max_parent_overscale_factor,
            tile_range: None,
        };
        plan_cover(&mut tiles, &request, &mut plan);
        let what = case.what;
        let data_ids = |ids: Vec<OverscaledTileID>| sorted(ids.into_iter().map(OverscaledTileID::data_id).collect());
        assert_eq!(sorted(case.rendered), rendered_ids(&plan), "{what}: rendered");
        assert_eq!(data_ids(case.required), retained_by_necessity(&plan, TileNecessity::Required), "{what}: required");
        assert_eq!(data_ids(case.optional), retained_by_necessity(&plan, TileNecessity::Optional), "{what}: optional");
        assert_eq!(data_ids(case.created), sorted(tiles.created), "{what}: created");
    }
}

#[test]
fn uncovered_ideal_tiles_emit_occluders_regardless_of_order() {
    use State::*;

    let mut plan = CoverPlan::default();

    // Missing z6 tile capped at z4 shares z3 ancestor with a missing z5 tile
    // capped at z2. Whether z6 or z5 runs first, z6 is occluded and z3 renders.
    for ideal in [vec![t(6, 0, 0), t(5, 1, 0)], vec![t(5, 1, 0), t(6, 0, 0)]] {
        let mut tiles = Tiles::from_states([
            (d(6, 0, 0), Missing(Some(4))),
            (d(5, 0, 0), Loaded),
            (d(4, 0, 0), Loaded),
            (d(5, 1, 0), Missing(Some(2))),
            (d(3, 0, 0), Ready),
        ]);
        let request = CoverRequest {
            ideal: &ideal,
            coarse: &[],
            terrain_reads: &[],
            aux_reads: &[],
            zoom_range: Range::new(0, 16),
            max_parent_overscale_factor: None,
            tile_range: None,
        };
        plan_cover(&mut tiles, &request, &mut plan);
        assert_eq!(vec![t(3, 0, 0)], rendered_ids(&plan), "ideal = {ideal:?}");
        assert_eq!(vec![t(6, 0, 0).to_unwrapped()], plan.occluders, "ideal = {ideal:?}");
    }

    // When the cached ancestor hit IS within the second tile's reach (z4 >= 4),
    // the second tile is covered—not occluded—and doesn't fall back to
    // prefetched children.
    let mut tiles = Tiles::from_states([
        (d(5, 1, 0), Missing(Some(2))),
        (d(6, 0, 0), Pending),
        (d(5, 0, 0), Loaded),
        (d(4, 0, 0), Ready),
        (d(8, 0, 0), Ready),
    ]);
    let request = CoverRequest {
        ideal: &[t(5, 1, 0), t(6, 0, 0)],
        coarse: &[],
        terrain_reads: &[],
        aux_reads: &[],
        zoom_range: Range::new(0, 16),
        max_parent_overscale_factor: Some(2),
        tile_range: None,
    };
    plan_cover(&mut tiles, &request, &mut plan);
    assert_eq!(vec![t(4, 0, 0)], rendered_ids(&plan));
    assert_eq!(Vec::<UnwrappedTileID>::new(), plan.occluders);

    // Non-sparse max_parent_overscale_factor cap: z6 capped at z5 is occluded
    // while z5 capped at z4 renders z4.
    let mut tiles =
        Tiles::from_states([(d(6, 0, 0), Pending), (d(5, 0, 0), Pending), (d(5, 1, 0), Pending), (d(4, 0, 0), Ready)]);
    let request = CoverRequest {
        ideal: &[t(5, 1, 0), t(6, 0, 0)],
        coarse: &[],
        terrain_reads: &[],
        aux_reads: &[],
        zoom_range: Range::new(0, 16),
        max_parent_overscale_factor: Some(1),
        tile_range: None,
    };
    plan_cover(&mut tiles, &request, &mut plan);
    assert_eq!(vec![t(4, 0, 0)], rendered_ids(&plan));
    assert_eq!(vec![t(6, 0, 0).to_unwrapped()], plan.occluders);
}

#[test]
fn terrain_reads_need_one_tile_even_when_all_four_children_are_ready() {
    let read = d(2, 0, 0);
    let parent = d(1, 0, 0);
    let mut tiles = Tiles::from_states([
        (read, State::Pending),
        (parent, State::Ready),
        (d(3, 0, 0), State::Ready),
        (d(3, 0, 1), State::Ready),
        (d(3, 1, 0), State::Ready),
        (d(3, 1, 1), State::Ready),
    ]);
    let request = CoverRequest {
        ideal: &[],
        coarse: &[],
        terrain_reads: &[read],
        aux_reads: &[],
        zoom_range: Range::new(0, 16),
        max_parent_overscale_factor: None,
        tile_range: None,
    };
    let mut plan = CoverPlan::default();
    plan_cover(&mut tiles, &request, &mut plan);
    assert_eq!(plan.terrain.get(&read), Some(&parent));
    assert!(plan.is_retained(&parent));
}

#[test]
fn monotonic_merge_upgrades_necessity_and_preserves_higher_priority() {
    use State::*;

    let mut plan = CoverPlan::default();

    // `coarse` is load-only at coarse priority; `aux_reads` retains its
    // ready child `d(3, 0, 0)` as Optional at coarse priority and its ready
    // ancestor `d(1, 0, 0)` as Optional via shared ascent cache; `ideal` then
    // upgrades `d(3, 0, 0)` to Required while preserving coarse priority and
    // still renders `d(1, 0, 0)` via the cached ascent hit.
    let mut tiles = Tiles::from_states([
        (d(0, 0, 0), Pending),
        (d(1, 0, 0), Ready),
        (d(2, 0, 0), Pending),
        (d(3, 0, 0), Ready),
        (d(3, 1, 0), Pending),
    ]);
    let request = CoverRequest {
        ideal: &[t(3, 0, 0), t(3, 1, 0)],
        coarse: &[d(0, 0, 0)],
        terrain_reads: &[],
        aux_reads: &[d(2, 0, 0)],
        zoom_range: Range::new(0, 16),
        max_parent_overscale_factor: None,
        tile_range: None,
    };
    plan_cover(&mut tiles, &request, &mut plan);

    // `coarse` `d(0, 0, 0)` is Required at coarse(0) and does not render.
    assert_eq!(
        plan.get_retained(&d(0, 0, 0)),
        Some(&RetainedTile { necessity: TileNecessity::Required, order: TileLoadOrder::coarse(0) })
    );

    // `d(3, 0, 0)` was touched Optional by `aux_reads` and upgraded to
    // Required by `ideal`, keeping its coarse priority.
    let child = plan.get_retained(&d(3, 0, 0)).expect("child retained");
    assert_eq!(child.necessity, TileNecessity::Required);
    assert!(child.order < TileLoadOrder::ideal(0));

    // `d(1, 0, 0)` was discovered by `aux_reads` (non-rendering) and still
    // rendered when `ideal` tile `t(3, 1, 0)` ascended to it.
    assert_eq!(vec![t(1, 0, 0), t(3, 0, 0)], rendered_ids(&plan));
    assert_eq!(plan.occluders, Vec::new());
}

#[test]
fn two_world_copies_render_shared_descendant_fallback_under_each_wrap() {
    use State::*;

    let mut plan = CoverPlan::default();
    let mut tiles = Tiles::from_states([(d(2, 0, 0), Pending), (d(4, 0, 0), Ready)]);
    let request = CoverRequest {
        ideal: &[w(0, (2, 0, 0)), w(1, (2, 0, 0))],
        coarse: &[],
        terrain_reads: &[],
        aux_reads: &[],
        zoom_range: Range::new(0, 16),
        max_parent_overscale_factor: None,
        tile_range: None,
    };
    plan_cover(&mut tiles, &request, &mut plan);

    assert_eq!(vec![w(0, (4, 0, 0)), w(1, (4, 0, 0))], rendered_ids(&plan));
    assert_eq!(vec![d(4, 0, 0)], retained_by_necessity(&plan, TileNecessity::Optional));
}
