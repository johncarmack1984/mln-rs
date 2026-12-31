//! Tiles deeper than their tileset's last zoom, cut from its tiles there.
//!
//! The tiles cut from one tile share its data as an [`Ancestor`], which
//! decodes each layer they read once into flat contiguous pools, and keeps
//! where each feature lies, so that a cut tile clips only the features that
//! reach it ([`CutData`]).

use std::borrow::Cow;
use std::ops::Range;
use std::sync::Arc;

use mln_style::constants::EXTENT;
use mln_style::feature::{
    GeometryCollection, GeometryCoordinates, GeometryRef, GeometryTileFeature, Heights, Identifier, PropertyMap, Value,
    ValueRef, classify_rings,
};
use mln_style::geometry::{FeatureType, Point};
use mln_style::hash::HashMap;
use mln_style::tile_id::CanonicalTileID;
use mln_style::types::HeightMode;
use mln_wire::{Reader, Wire, Writer, shared};
use parking_lot::Mutex;
#[cfg(feature = "mvt")]
use smallvec::SmallVec;

use crate::tile::TileError;
#[cfg(feature = "mvt")]
use crate::tile::mvt;
use crate::tile::tile_data::{FeatureGroups, TileData, TileLayer};

/// How far a cut tile's geometry reaches past its edges, in its units, for
/// a source layer of `extent` units across: 128 of these, and no less than 16
/// pixels of a 512-pixel tile, so that the ends that clipping
/// makes of lines stay off screen.
fn buffer(extent: u32) -> i64 {
    let extent = i64::from(extent.max(1));
    let units = ((extent + 16) / 32).max(128);
    units * i64::from(EXTENT) / extent
}

/// How many tiles across a polygon has to be for a tile that holds a part of
/// it not to hold the whole of it too
/// ([`GeometryTileFeature::whole_polygons`]). The whole of a smaller polygon
/// that reaches into a tile's buffer, which is at most a tile wide, fits the
/// tile's coordinates.
pub const WHOLE_POLYGON_TILES: u8 = 2;

/// Exclusive-end slice range for entry `index` in a flat pool.
fn end_range(ends: &[u32], index: usize) -> Range<usize> {
    let start = index.checked_sub(1).and_then(|prev| ends.get(prev).copied()).unwrap_or(0) as usize;
    let end = ends.get(index).copied().unwrap_or(start as u32) as usize;
    start..end
}

fn push_u32(ends: &mut Vec<u32>, len: usize) -> Result<(), TileError> {
    let end =
        u32::try_from(len).map_err(|_| TileError::Geometry("geometry pool exceeds u32 index limit".to_owned()))?;
    ends.push(end);
    Ok(())
}

/// Flat contiguous geometry storage for a layer's features.
///
/// Rings across all features share one `points` buffer indexed by exclusive end
/// offsets (`ring_ends` and `feature_ring_ends`), keeping empty layers
/// allocation-free. When a layer carries heights, `heights` holds one `f32` per
/// entry in `points` under the same offsets.
#[derive(Default)]
struct GeometryPool {
    points: Vec<Point<i16>>,
    ring_ends: Vec<u32>,
    feature_ring_ends: Vec<u32>,
    heights: Option<(HeightMode, Vec<f32>)>,
}

impl GeometryPool {
    fn with_feature_capacity(features: usize) -> Self {
        Self {
            points: Vec::new(),
            ring_ends: Vec::with_capacity(features),
            feature_ring_ends: Vec::with_capacity(features),
            heights: None,
        }
    }

    fn feature_rings(&self, feature: usize) -> impl ExactSizeIterator<Item = &[Point<i16>]> + '_ {
        end_range(&self.feature_ring_ends, feature)
            .map(|r| self.points.get(end_range(&self.ring_ends, r)).unwrap_or(&[]))
    }

    fn feature_point_range(&self, feature: usize) -> Range<usize> {
        let rings = end_range(&self.feature_ring_ends, feature);
        if rings.is_empty() {
            return 0..0;
        }
        let start = rings.start.checked_sub(1).and_then(|prev| self.ring_ends.get(prev).copied()).unwrap_or(0) as usize;
        let end = rings.end.checked_sub(1).and_then(|last| self.ring_ends.get(last).copied()).unwrap_or(start as u32)
            as usize;
        start..end
    }

    fn feature_points(&self, feature: usize) -> &[Point<i16>] {
        self.points.get(self.feature_point_range(feature)).unwrap_or(&[])
    }

    fn first_ring_ends(&self, feature: usize) -> Option<[(i16, i16); 2]> {
        let rings = end_range(&self.feature_ring_ends, feature);
        if rings.is_empty() {
            return None;
        }
        let line = self.points.get(end_range(&self.ring_ends, rings.start))?;
        let (first, last) = (line.first()?, line.last()?);
        Some([(first.x, first.y), (last.x, last.y)])
    }

    fn feature_heights(&self, feature: usize) -> Option<(HeightMode, &[f32])> {
        let (mode, meters) = self.heights.as_ref()?;
        Some((*mode, meters.get(self.feature_point_range(feature)).unwrap_or(&[])))
    }

    fn feature_geometry_ref(&self, feature: usize) -> GeometryRef<'_> {
        let rings = end_range(&self.feature_ring_ends, feature);
        if rings.is_empty() {
            return GeometryRef::EMPTY;
        }
        let points_start = rings.start.checked_sub(1).and_then(|prev| self.ring_ends.get(prev).copied()).unwrap_or(0);
        let ring_ends = self.ring_ends.get(rings).unwrap_or(&[]);
        GeometryRef::from_flat(&self.points, ring_ends, points_start, self.feature_heights(feature))
    }

    fn to_geometry_collection(&self, feature: usize) -> GeometryCollection {
        let rings: Vec<GeometryCoordinates> = self.feature_rings(feature).map(<[Point<i16>]>::to_vec).collect();
        let mut collection = GeometryCollection::from(rings);
        if let Some((mode, meters)) = self.feature_heights(feature) {
            let _ = collection.set_heights(Arc::new(Heights { mode, meters: meters.to_vec() }));
        }
        collection
    }

    fn ensure_heights(&mut self, mode: HeightMode) -> Result<&mut Vec<f32>, TileError> {
        let existing_points = self.points.len();
        let (pool_mode, meters) = self.heights.get_or_insert_with(|| (mode, vec![0.0; existing_points]));
        if *pool_mode != mode {
            return Err(TileError::Geometry("inconsistent feature heights in tile layer".to_owned()));
        }
        Ok(meters)
    }

    fn push_collection(&mut self, geometry: &GeometryCollection) -> Result<(), TileError> {
        if let Some(heights) = geometry.heights() {
            self.ensure_heights(heights.mode)?.extend_from_slice(&heights.meters);
        }
        for ring in geometry.iter() {
            self.points.extend_from_slice(ring);
            push_u32(&mut self.ring_ends, self.points.len())?;
        }
        if let Some((_, meters)) = &mut self.heights {
            meters.resize(self.points.len(), 0.0);
        }
        push_u32(&mut self.feature_ring_ends, self.ring_ends.len())
    }

    fn shrink_to_fit(&mut self) {
        self.points.shrink_to_fit();
        self.ring_ends.shrink_to_fit();
        self.feature_ring_ends.shrink_to_fit();
        if let Some((_, meters)) = &mut self.heights {
            meters.shrink_to_fit();
        }
    }
}

/// One buffer of flat clipped floating-point rings.
#[derive(Default)]
struct ClipPlane<const N: usize> {
    points: Vec<[f64; N]>,
    ring_ends: Vec<u32>,
}

impl<const N: usize> ClipPlane<N> {
    fn clear(&mut self) {
        self.points.clear();
        self.ring_ends.clear();
    }

    fn ring(&self, index: usize) -> &[[f64; N]] {
        self.points.get(end_range(&self.ring_ends, index)).unwrap_or(&[])
    }
}

/// Reused ping-pong scratch buffers for clipping features without per-ring
/// allocations.
struct ClipScratch<const N: usize>([ClipPlane<N>; 2]);

impl<const N: usize> Default for ClipScratch<N> {
    fn default() -> Self {
        Self([ClipPlane::default(), ClipPlane::default()])
    }
}

impl<const N: usize> ClipScratch<N> {
    /// Projects `rings` into `self.0[0]`, clips on x then y to `start..=end`,
    /// and passes each surviving ring to `emit`.
    fn clip_rings<'a>(
        &mut self,
        rings: impl Iterator<Item = &'a [Point<i16>]>,
        kind: FeatureType,
        start: f64,
        end: f64,
        mut project: impl FnMut(&Point<i16>) -> [f64; N],
        mut emit: impl FnMut(&[[f64; N]]) -> Result<(), TileError>,
    ) -> Result<(), TileError> {
        let [a, b] = &mut self.0;
        a.clear();
        for ring in rings {
            for p in ring {
                a.points.push(project(p));
            }
            push_u32(&mut a.ring_ends, a.points.len())?;
        }
        clip_on_axis_into(a, b, kind, start, end, 0)?;
        clip_on_axis_into(b, a, kind, start, end, 1)?;
        for r in 0..a.ring_ends.len() {
            emit(a.ring(r))?;
        }
        Ok(())
    }
}

/// Where a tile lies in the tile of a shallower zoom it's cut from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    /// How many zooms deeper the tile is.
    pub(crate) dz: u8,
    /// The tile's column and row among the `2^dz` by `2^dz` tiles that the
    /// source tile holds.
    pub(crate) x: u32,
    pub(crate) y: u32,
}

impl Cut {
    /// Where `tile` lies in its ancestor at zoom `z`; `None` unless `tile`
    /// is deeper.
    #[must_use]
    pub fn of(tile: &CanonicalTileID, z: u8) -> Option<Cut> {
        let dz = tile.z.checked_sub(z).filter(|&dz| dz > 0)?;
        let mask = (1u64 << dz) - 1;
        Some(Cut { dz, x: (u64::from(tile.x) & mask) as u32, y: (u64::from(tile.y) & mask) as u32 })
    }

    /// The part of the source tile, in its units and widened to whole ones,
    /// that the cut tile and `buffer` around it cover.
    fn reach(&self, buffer: i64) -> Bounds {
        let size = 1i64 << self.dz;
        let edge = |at: u32, end: i64| (i64::from(at) + end) * i64::from(EXTENT);
        let min = [(edge(self.x, 0) - buffer).div_euclid(size), (edge(self.y, 0) - buffer).div_euclid(size)];
        let ceil = |at: i64| (at + size - 1).div_euclid(size);
        let max = [ceil(edge(self.x, 1) + buffer), ceil(edge(self.y, 1) + buffer)];
        Bounds { min, max }
    }

    /// The rings of `polygon` of the source tile, which `bounds` bound, in
    /// the cut tile's units, where they reach past its buffer; `None` for a
    /// polygon [`WHOLE_POLYGON_TILES`] tiles across or more, and for one
    /// past the cut tile's coordinates.
    fn whole(&self, polygon: &GeometryCollection, bounds: FeatureBounds) -> Option<Vec<GeometryCoordinates>> {
        let scale = 1i64 << self.dz;
        let extent = i64::from(EXTENT);
        let limit = i64::from(WHOLE_POLYGON_TILES) * extent;
        if (0..2).any(|axis| (i64::from(bounds.max[axis]) - i64::from(bounds.min[axis])) * scale >= limit) {
            return None;
        }
        let in_tile = |at: i16, tile: u32| i16::try_from(i64::from(at) * scale - i64::from(tile) * extent).ok();
        let ring = |ring: &GeometryCoordinates| {
            ring.iter().map(|p| Some(Point::new(in_tile(p.x, self.x)?, in_tile(p.y, self.y)?))).collect()
        };
        polygon.iter().map(ring).collect()
    }

    /// Clips `rings` (with optional `heights`) into `dst`, reusing
    /// `scratch2` / `scratch3`. Returns `true` if any geometry was emitted
    /// and finalized as a new feature in `dst`.
    #[expect(clippy::too_many_arguments, reason = "keeps reused scratch and precomputed cut parameters in registers")]
    fn clip_rings_into_pool<'a>(
        &self,
        rings: impl Iterator<Item = &'a [Point<i16>]>,
        heights: Option<(HeightMode, &[f32])>,
        kind: FeatureType,
        inside: bool,
        buf: i64,
        dst: &mut GeometryPool,
        scratch2: &mut ClipScratch<2>,
        scratch3: &mut Option<ClipScratch<3>>,
    ) -> Result<bool, TileError> {
        if kind == FeatureType::Unknown {
            return Ok(false);
        }
        let scale = (1u64 << self.dz) as f64;
        let offset = [f64::from(self.x) * f64::from(EXTENT), f64::from(self.y) * f64::from(EXTENT)];
        let (start, end) = (-buf as f64, (i64::from(EXTENT) + buf) as f64);
        let project = |p: &Point<i16>| [f64::from(p.x) * scale - offset[0], f64::from(p.y) * scale - offset[1]];
        let round = |x: f64, y: f64| Point::new(x.round() as i16, y.round() as i16);
        let saved_rings = dst.ring_ends.len();
        if let Some((mode, _)) = heights {
            dst.ensure_heights(mode)?;
        }

        if kind == FeatureType::Point {
            let mut z_iter = heights.map(|(_, z)| z.iter().copied());
            for ring in rings {
                for p in ring {
                    let [x, y] = project(p);
                    let z = z_iter.as_mut().map(|it| it.next().unwrap_or_default());
                    if (start..=end).contains(&x) && (start..=end).contains(&y) {
                        dst.points.push(round(x, y));
                        if let (Some(z), Some((_, meters))) = (z, &mut dst.heights) {
                            meters.push(z);
                        }
                        push_u32(&mut dst.ring_ends, dst.points.len())?;
                    }
                }
            }
        } else if inside {
            let polygon = kind == FeatureType::Polygon;
            let mut z_iter = heights.map(|(_, z)| z.iter().copied());
            for ring in rings {
                if ring.is_empty() {
                    continue;
                }
                let ring_start = dst.points.len();
                for p in ring {
                    let [x, y] = project(p);
                    dst.points.push(round(x, y));
                    if let (Some(it), Some((_, meters))) = (z_iter.as_mut(), &mut dst.heights) {
                        meters.push(it.next().unwrap_or_default());
                    }
                }
                if polygon
                    && (ring.first() != ring.last()
                        || dst.heights.as_ref().is_some_and(|(_, m)| m.get(ring_start) != m.last()))
                {
                    if let Some(&first_pt) = dst.points.get(ring_start) {
                        dst.points.push(first_pt);
                    }
                    if let Some((_, meters)) = &mut dst.heights
                        && let Some(&first_z) = meters.get(ring_start)
                    {
                        meters.push(first_z);
                    }
                }
                push_u32(&mut dst.ring_ends, dst.points.len())?;
            }
        } else if let Some((_, z_slice)) = heights {
            let mut z_iter = z_slice.iter().copied();
            scratch3.get_or_insert_with(ClipScratch::default).clip_rings(
                rings,
                kind,
                start,
                end,
                |p| {
                    let [x, y] = project(p);
                    [x, y, f64::from(z_iter.next().unwrap_or_default())]
                },
                |ring| {
                    for &[x, y, z] in ring {
                        dst.points.push(round(x, y));
                        if let Some((_, meters)) = &mut dst.heights {
                            meters.push(z as f32);
                        }
                    }
                    push_u32(&mut dst.ring_ends, dst.points.len())
                },
            )?;
        } else {
            scratch2.clip_rings(rings, kind, start, end, project, |ring| {
                for &[x, y] in ring {
                    dst.points.push(round(x, y));
                }
                push_u32(&mut dst.ring_ends, dst.points.len())
            })?;
        }

        if dst.ring_ends.len() > saved_rings {
            push_u32(&mut dst.feature_ring_ends, dst.ring_ends.len())?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// `geometry` of the source tile, as a feature of `kind` of a layer of
    /// `extent` units across, in the cut tile's units, clipped to the cut
    /// tile and its buffer. Empty if nothing is left.
    fn geometry(
        &self,
        kind: FeatureType,
        geometry: &GeometryCollection,
        extent: u32,
        scratch2: &mut ClipScratch<2>,
    ) -> Result<GeometryCollection, TileError> {
        let mut pool = GeometryPool::default();
        let heights = geometry.heights().map(|h| (h.mode, h.meters.as_slice()));
        let mut scratch3 = None;
        if self.clip_rings_into_pool(
            geometry.iter().map(Vec::as_slice),
            heights,
            kind,
            false,
            buffer(extent),
            &mut pool,
            scratch2,
            &mut scratch3,
        )? {
            Ok(pool.to_geometry_collection(0))
        } else {
            Ok(GeometryCollection::new())
        }
    }
}

/// Clips the rings in `src` to `start..=end` on `axis` (0 for `x`) into `dst`.
fn clip_on_axis_into<const N: usize>(
    src: &ClipPlane<N>,
    dst: &mut ClipPlane<N>,
    kind: FeatureType,
    start: f64,
    end: f64,
    axis: usize,
) -> Result<(), TileError> {
    dst.clear();
    match kind {
        FeatureType::Point => {
            for r in 0..src.ring_ends.len() {
                for &p in src.ring(r) {
                    if (start..=end).contains(&p[axis]) {
                        dst.points.push(p);
                        push_u32(&mut dst.ring_ends, dst.points.len())?;
                    }
                }
            }
        }
        FeatureType::LineString | FeatureType::Polygon => {
            let polygon = kind == FeatureType::Polygon;
            for r in 0..src.ring_ends.len() {
                clip_line_into(src.ring(r), start, end, axis, polygon, dst)?;
            }
        }
        FeatureType::Unknown => {}
    }
    Ok(())
}

/// Clips a closed ring to the box, keeping the edges where it crosses
/// the box. The returned ring is closed, or empty.
#[must_use]
pub fn clip_ring(ring: &[[f64; 2]], [left, top, right, bottom]: [f64; 4]) -> Vec<[f64; 2]> {
    let mut x = ClipPlane::<2>::default();
    if clip_line_into(ring, left, right, 0, true, &mut x).is_err() || x.points.is_empty() {
        return Vec::new();
    }
    let mut y = ClipPlane::<2>::default();
    if clip_line_into(&x.points, top, bottom, 1, true, &mut y).is_err() {
        return Vec::new();
    }
    y.points
}

/// Appends the clipped parts of `line` within `start..=end` on `axis` into
/// `out`; for a `polygon`'s ring, emits the single closed ring that runs
/// along the bounds where it left them.
fn clip_line_into<const N: usize>(
    line: &[[f64; N]],
    start: f64,
    end: f64,
    axis: usize,
    polygon: bool,
    out: &mut ClipPlane<N>,
) -> Result<(), TileError> {
    let Some(&last) = line.last() else { return Ok(()) };
    let mut ring_start = out.points.len();
    for pair in line.windows(2) {
        let (p1, p2) = (pair[0], pair[1]);
        let (a, b) = (p1[axis], p2[axis]);
        let mut exited = false;
        if a < start {
            if b >= start {
                out.points.push(intersection(p1, p2, start, axis));
            }
        } else if a > end {
            if b <= end {
                out.points.push(intersection(p1, p2, end, axis));
            }
        } else {
            out.points.push(p1);
        }
        if b < start && a >= start {
            out.points.push(intersection(p1, p2, start, axis));
            exited = true;
        }
        if b > end && a <= end {
            out.points.push(intersection(p1, p2, end, axis));
            exited = true;
        }
        if !polygon && exited {
            push_u32(&mut out.ring_ends, out.points.len())?;
            ring_start = out.points.len();
        }
    }
    if (start..=end).contains(&last[axis]) {
        out.points.push(last);
    }
    if polygon
        && out.points.len() > ring_start
        && let (Some(&first), Some(&closing)) = (out.points.get(ring_start), out.points.last())
        && first != closing
    {
        out.points.push(first);
    }
    if out.points.len() > ring_start {
        push_u32(&mut out.ring_ends, out.points.len())?;
    }
    Ok(())
}

/// The parts of `line` within `start..=end` on `axis`; for a `polygon`'s
/// ring, the one ring that runs along the bounds where it left them.
#[cfg(has_cache_database)]
pub(crate) fn clip_line<const N: usize>(
    line: &[[f64; N]],
    start: f64,
    end: f64,
    axis: usize,
    polygon: bool,
) -> Vec<Vec<[f64; N]>> {
    let mut plane = ClipPlane::<N>::default();
    if clip_line_into(line, start, end, axis, polygon, &mut plane).is_err() {
        return Vec::new();
    }
    (0..plane.ring_ends.len()).map(|r| plane.ring(r).to_vec()).collect()
}

/// The point of `p1`–`p2` whose `axis` coordinate is `at`.
fn intersection<const N: usize>(p1: [f64; N], p2: [f64; N], at: f64, axis: usize) -> [f64; N] {
    let t = (at - p1[axis]) / (p2[axis] - p1[axis]);
    std::array::from_fn(|i| if i == axis { at } else { p1[i] + (p2[i] - p1[i]) * t })
}

/// A box in a tile's units, its edges included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bounds {
    min: [i64; 2],
    max: [i64; 2],
}

/// Compact `i16` bounding box for a feature in ancestor tile units.
/// [`FeatureBounds::EMPTY`] represents a feature with no points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FeatureBounds {
    min: [i16; 2],
    max: [i16; 2],
}

impl FeatureBounds {
    const EMPTY: Self = Self { min: [i16::MAX; 2], max: [i16::MIN; 2] };

    fn of(mut points: impl Iterator<Item = Point<i16>>) -> Self {
        let Some(first) = points.next() else { return Self::EMPTY };
        let (mut min, mut max) = ([first.x, first.y], [first.x, first.y]);
        for p in points {
            min = [min[0].min(p.x), min[1].min(p.y)];
            max = [max[0].max(p.x), max[1].max(p.y)];
        }
        Self { min, max }
    }

    fn is_empty(self) -> bool {
        self.min[0] > self.max[0]
    }

    fn overlaps(self, reach: &Bounds) -> bool {
        !self.is_empty()
            && (0..2).all(|a| i64::from(self.min[a]) <= reach.max[a] && reach.min[a] <= i64::from(self.max[a]))
    }

    /// Whether every point inside `self` projects into `[start, end]` on both
    /// axes for `cut`.
    fn inside_clip(self, cut: Cut, start: i64, end: i64) -> bool {
        if self.is_empty() {
            return false;
        }
        let Some(scale) = 1i64.checked_shl(u32::from(cut.dz)) else {
            return false;
        };
        let offsets = [i64::from(cut.x) * i64::from(EXTENT), i64::from(cut.y) * i64::from(EXTENT)];
        (0..2).all(|a| {
            let project = |v: i16| i64::from(v).checked_mul(scale)?.checked_sub(offsets[a]);
            project(self.min[a]).is_some_and(|lo| lo >= start) && project(self.max[a]).is_some_and(|hi| hi <= end)
        })
    }
}

/// A tile's data at its tileset's last zoom, which the deeper tiles cut from
/// it share, and each of its layers that they have read, decoded once for
/// all of them and kept while any of them is.
pub struct Ancestor {
    data: TileData,
    /// By layer name; `None` for a layer the data lacks.
    layers: Mutex<HashMap<String, Option<Arc<AncestorLayer>>>>,
}

/// Properties for all features in an [`AncestorLayer`].
enum AncestorProperties {
    #[cfg(feature = "mvt")]
    Mvt(mvt::MvtTagPool),
    Maps(Vec<PropertyMap>),
}

impl AncestorProperties {
    fn value_ref(&self, feature: usize, key: &str) -> Option<ValueRef<'_>> {
        let value = match self {
            #[cfg(feature = "mvt")]
            Self::Mvt(pool) => pool.get(feature, key)?,
            Self::Maps(maps) => maps.get(feature)?.get(key)?,
        };
        (!matches!(value, Value::Null)).then(|| ValueRef::from(value))
    }

    fn all(&self, feature: usize) -> Cow<'_, PropertyMap> {
        match self {
            Self::Maps(maps) => maps.get(feature).map_or_else(|| Cow::Owned(PropertyMap::new()), Cow::Borrowed),
            #[cfg(feature = "mvt")]
            Self::Mvt(pool) => Cow::Owned(pool.properties(feature)),
        }
    }
}

/// An ancestor's layer, decoded once into flat pools for all the tiles cut
/// from it.
struct AncestorLayer {
    name: String,
    /// The units across the tile of the layer as encoded.
    extent: u32,
    kinds: Vec<FeatureType>,
    ids: Vec<Identifier>,
    bounds: Vec<FeatureBounds>,
    properties: AncestorProperties,
    geometries: GeometryPool,
}

/// A feature of an ancestor's layer, borrowed from it.
#[derive(Clone, Copy)]
pub struct AncestorFeature<'a> {
    layer: &'a AncestorLayer,
    index: usize,
}

impl AncestorFeature<'_> {
    /// The first and last points of this feature's first ring in ancestor
    /// units, without materializing a [`GeometryCollection`].
    #[must_use]
    pub fn first_ring_ends(&self) -> Option<[(i16, i16); 2]> {
        self.layer.geometries.first_ring_ends(self.index)
    }
}

impl Ancestor {
    #[must_use]
    pub fn new(data: TileData) -> Self {
        Ancestor { data, layers: Mutex::default() }
    }

    #[must_use]
    pub fn data(&self) -> &TileData {
        &self.data
    }

    /// Layer `name`, decoded; `None` if the data has none.
    fn layer(&self, name: &str) -> Result<Option<Arc<AncestorLayer>>, TileError> {
        if let Some(layer) = self.layers.lock().get(name) {
            return Ok(layer.clone());
        }
        // Decoded unlocked: a cut tile reading another layer needn't wait.
        let layer = match self.data.layer(name)? {
            Some(layer) => Some(Arc::new(AncestorLayer::decode(&layer)?)),
            None => None,
        };
        Ok(self.layers.lock().entry(name.to_owned()).or_insert(layer).clone())
    }
}

impl AncestorLayer {
    fn decode(layer: &TileLayer<'_>) -> Result<AncestorLayer, TileError> {
        let len = layer.len();
        let mut kinds = Vec::with_capacity(len);
        let mut ids = Vec::with_capacity(len);
        let mut bounds = Vec::with_capacity(len);
        let mut geometries = GeometryPool::with_feature_capacity(len);
        #[cfg(feature = "mvt")]
        let properties = if let TileLayer::Mvt(mvt_layer, promote_id) = layer {
            let mut tags = mvt::MvtTagPool::new(mvt_layer);
            for index in 0..len {
                let feature = mvt_layer.feature(index)?;
                tags.push(&feature)?;
                let id = match promote_id {
                    Some(prop) => Identifier::promoted(tags.get(index, prop).filter(|v| !matches!(v, Value::Null))),
                    None => feature.id(),
                };
                feature.decode_geometry_into(&mut geometries.points, &mut geometries.ring_ends)?;
                push_u32(&mut geometries.feature_ring_ends, geometries.ring_ends.len())?;
                bounds.push(FeatureBounds::of(geometries.feature_points(index).iter().copied()));
                kinds.push(feature.feature_type());
                ids.push(id);
            }
            tags.shrink_to_fit();
            AncestorProperties::Mvt(tags)
        } else {
            let mut maps = Vec::with_capacity(len);
            for index in 0..len {
                let feature = layer.feature(index)?;
                let geometry = feature.geometry()?;
                geometries.push_collection(&geometry)?;
                bounds.push(FeatureBounds::of(geometries.feature_points(index).iter().copied()));
                kinds.push(feature.feature_type());
                ids.push(feature.id());
                maps.push(feature.properties().into_owned());
            }
            AncestorProperties::Maps(maps)
        };
        #[cfg(not(feature = "mvt"))]
        let properties = {
            let mut maps = Vec::with_capacity(len);
            for index in 0..len {
                let feature = layer.feature(index)?;
                let geometry = feature.geometry()?;
                geometries.push_collection(&geometry)?;
                bounds.push(FeatureBounds::of(geometries.feature_points(index).iter().copied()));
                kinds.push(feature.feature_type());
                ids.push(feature.id());
                maps.push(feature.properties().into_owned());
            }
            AncestorProperties::Maps(maps)
        };
        geometries.shrink_to_fit();
        Ok(AncestorLayer {
            name: layer.name().to_owned(),
            extent: layer.extent(),
            kinds,
            ids,
            bounds,
            properties,
            geometries,
        })
    }
}

/// The `shared::Kind` of ancestors, which cross to a worker once for all the
/// tiles cut from them.
pub(crate) struct SharedAncestor;

impl shared::Kind for SharedAncestor {
    type Value = Ancestor;

    fn write(ancestor: &Ancestor, w: &mut Writer<'_>) {
        ancestor.data.write(w);
    }

    fn read(r: &mut Reader<'_>) -> Option<Arc<Ancestor>> {
        TileData::read(r).map(|data| Arc::new(Ancestor::new(data)))
    }
}

impl GeometryTileFeature for AncestorFeature<'_> {
    fn feature_type(&self) -> FeatureType {
        self.layer.kinds.get(self.index).copied().unwrap_or(FeatureType::Unknown)
    }

    fn value_ref(&self, key: &str) -> Option<ValueRef<'_>> {
        self.layer.properties.value_ref(self.index, key)
    }

    fn properties(&self) -> Cow<'_, PropertyMap> {
        self.layer.properties.all(self.index)
    }

    fn id(&self) -> Identifier {
        self.layer.ids.get(self.index).cloned().unwrap_or(Identifier::Null)
    }

    /// The feature's whole geometry, in its ancestor's units.
    fn geometries(&self) -> Result<Cow<'_, GeometryCollection>, mln_style::error::Error> {
        Ok(Cow::Owned(self.layer.geometries.to_geometry_collection(self.index)))
    }
}

/// A tile's data cut from its ancestor's, and each layer's cut once read.
pub struct CutData {
    ancestor: Arc<Ancestor>,
    cut: Cut,
    /// By layer name; `None` for a layer the ancestor lacks.
    layers: Mutex<HashMap<String, Option<Arc<CutLayer>>>>,
}

/// The features of an ancestor's layer that reach a cut tile, stored in flat
/// pools. They keep what they are read for, so that reading them needn't
/// decode the ancestor's layer again.
pub struct CutLayer {
    ancestor: Arc<AncestorLayer>,
    cut: Cut,
    /// Ancestor feature index for each cut feature, in ascending order.
    ancestor_indices: Vec<u32>,
    /// Clipped geometries in the cut tile's units.
    geometries: GeometryPool,
}

impl CutLayer {
    pub(crate) fn name(&self) -> &str {
        &self.ancestor.name
    }

    pub(crate) fn len(&self) -> usize {
        self.ancestor_indices.len()
    }

    pub(crate) fn feature(&self, index: usize) -> Option<CutFeature<'_>> {
        (index < self.ancestor_indices.len()).then_some(CutFeature { layer: self, index })
    }

    pub(crate) fn height_mode(&self) -> Option<HeightMode> {
        (!self.ancestor_indices.is_empty()).then(|| self.geometries.heights.as_ref().map(|(mode, _)| *mode)).flatten()
    }

    /// Groups cut features by geometry type and MVT dictionary value index for
    /// each key in `keys`, reusing the ancestor's flat MVT tag pool when present.
    #[cfg(not(feature = "mvt"))]
    #[expect(clippy::unused_self, reason = "matches CutLayer::group_features when mvt is enabled")]
    pub(crate) fn group_features(&self, _keys: &[String]) -> Option<FeatureGroups> {
        None
    }

    /// Groups cut features by geometry type and MVT dictionary value index for
    /// each key in `keys`, reusing the ancestor's flat [`mvt::MvtTagPool`].
    #[cfg(feature = "mvt")]
    pub(crate) fn group_features(&self, keys: &[String]) -> Option<FeatureGroups> {
        const ABSENT: u32 = u32::MAX;
        let AncestorProperties::Mvt(pool) = &self.ancestor.properties else {
            return None;
        };
        let count = self.ancestor_indices.len();
        if count < 4 {
            return None;
        }
        let limit = (count / 2).min(count / 4 + 8);
        let slots: SmallVec<[Option<u16>; 64]> =
            pool.keys().iter().map(|pk| u16::try_from(keys.iter().position(|k| k == pk)?).ok()).collect();
        let mut index: HashMap<SmallVec<[u32; 8]>, u32> = HashMap::default();
        let mut codes: SmallVec<[u32; 8]> = SmallVec::from_elem(ABSENT, keys.len() + 1);
        let mut of_feature = Vec::with_capacity(count);
        let mut first = Vec::new();
        for (i, &ancestor_idx) in self.ancestor_indices.iter().enumerate() {
            let ancestor_idx = ancestor_idx as usize;
            codes.fill(ABSENT);
            codes[keys.len()] = self.ancestor.kinds.get(ancestor_idx).copied().map_or(0, |k| k as u32);
            for &[key, value] in pool.feature_tags(ancestor_idx) {
                if let Some(Some(slot)) = slots.get(key as usize) {
                    codes[usize::from(*slot)] = value;
                }
            }
            let group = if let Some(&group) = index.get(codes.as_slice()) {
                group
            } else {
                if first.len() == limit {
                    return None;
                }
                let group = first.len() as u32;
                index.insert(codes.clone(), group);
                first.push(i);
                group
            };
            of_feature.push(group);
        }
        Some(FeatureGroups::from_assignments(&of_feature, first))
    }

    /// The layer as its ancestor holds it, for layouts that read features
    /// whole.
    #[must_use]
    pub fn uncut(&self) -> Uncut<'_> {
        Uncut { layer: self }
    }

    /// The geometry of feature `feature_index`, one of the layer's polygon
    /// features, in the cut tile's units, with each polygon whole that reaches
    /// the tile's buffer and is under [`WHOLE_POLYGON_TILES`] tiles across; a
    /// larger one is clipped to the buffer, as the feature's own geometry is.
    /// `None` for a feature of another type.
    pub(crate) fn whole_polygons(&self, feature_index: usize) -> Option<GeometryCollection> {
        let ancestor_index = *self.ancestor_indices.get(feature_index)? as usize;
        if self.ancestor.kinds.get(ancestor_index).copied() != Some(FeatureType::Polygon) {
            return None;
        }
        let whole = self.ancestor.geometries.to_geometry_collection(ancestor_index);
        let extent = self.ancestor.extent;
        let reach = self.cut.reach(buffer(extent));
        let mut rings = Vec::new();
        let mut scratch = ClipScratch::<2>::default();
        for polygon in classify_rings(&whole) {
            let bounds = FeatureBounds::of(polygon.iter().flatten().copied());
            if !bounds.overlaps(&reach) {
                continue;
            }
            match self.cut.whole(&polygon, bounds) {
                Some(whole) => rings.extend(whole),
                None => rings.extend(
                    self.cut.geometry(FeatureType::Polygon, &polygon, extent, &mut scratch).ok()?.iter().cloned(),
                ),
            }
        }
        Some(GeometryCollection::from(rings))
    }
}

/// A cut layer's view of its ancestor's layer: each feature's whole
/// geometry, in the ancestor's units, and the features near the cut tile
/// that don't reach it. A layout that lays a label out along a whole line
/// reads it here, so that where the tile was cut doesn't show.
#[derive(Clone, Copy)]
pub struct Uncut<'a> {
    layer: &'a CutLayer,
}

impl<'a> Uncut<'a> {
    /// The cut tile's units in one of the ancestor's: `2^dz`.
    #[must_use]
    pub fn scale(self) -> f64 {
        (1u64 << self.layer.cut.dz) as f64
    }

    /// `point`, in the ancestor's units, in the cut tile's.
    #[must_use]
    pub fn to_cut(self, point: [f64; 2]) -> [f64; 2] {
        let Cut { x, y, .. } = self.layer.cut;
        let scale = self.scale();
        let extent = f64::from(EXTENT);
        [point[0] * scale - f64::from(x) * extent, point[1] * scale - f64::from(y) * extent]
    }

    /// The whole geometry of the cut layer's feature `index`, in the
    /// ancestor's units; `None` past the end.
    #[must_use]
    pub fn geometry(self, index: usize) -> Option<GeometryCollection> {
        let ancestor_index = *self.layer.ancestor_indices.get(index)? as usize;
        Some(self.layer.ancestor.geometries.to_geometry_collection(ancestor_index))
    }

    /// The first and last points of the cut layer's feature `index`'s first
    /// ring in the ancestor's units, without materializing a
    /// [`GeometryCollection`].
    #[must_use]
    pub fn first_ring_ends(self, index: usize) -> Option<[(i16, i16); 2]> {
        let ancestor_index = *self.layer.ancestor_indices.get(index)? as usize;
        self.layer.ancestor.geometries.first_ring_ends(ancestor_index)
    }

    /// The ancestor's features that aren't in the cut layer but come within
    /// `distance` of the cut tile, in its units, in the ancestor's order.
    pub fn nearby(self, distance: i64) -> impl Iterator<Item = AncestorFeature<'a>> + 'a {
        let reach = self.layer.cut.reach(distance);
        let cut = &self.layer.ancestor_indices;
        let ancestor = &self.layer.ancestor;
        ancestor.bounds.iter().enumerate().filter_map(move |(index, &bounds)| {
            let near = bounds.overlaps(&reach);
            let idx = u32::try_from(index).ok()?;
            // The cut layer's features are in the ancestor's order.
            (near && cut.binary_search(&idx).is_err()).then_some(AncestorFeature { layer: ancestor, index })
        })
    }
}

/// A feature of a [`CutLayer`], with its geometry in the cut tile.
#[derive(Clone, Copy)]
pub struct CutFeature<'a> {
    layer: &'a CutLayer,
    index: usize,
}

impl CutFeature<'_> {
    fn ancestor_index(&self) -> usize {
        self.layer.ancestor_indices.get(self.index).copied().unwrap_or(0) as usize
    }

    pub(crate) fn geometry(&self) -> GeometryCollection {
        self.layer.geometries.to_geometry_collection(self.index)
    }

    /// Borrows this feature's rings and optional heights straight from the cut
    /// layer's flat geometry pool without copying.
    pub(crate) fn geometry_ref(&self) -> GeometryRef<'_> {
        self.layer.geometries.feature_geometry_ref(self.index)
    }

    pub(crate) fn whole_polygons(&self) -> Option<GeometryCollection> {
        self.layer.whole_polygons(self.index)
    }
}

impl GeometryTileFeature for CutFeature<'_> {
    fn feature_type(&self) -> FeatureType {
        self.layer.ancestor.kinds.get(self.ancestor_index()).copied().unwrap_or(FeatureType::Unknown)
    }

    fn value_ref(&self, key: &str) -> Option<ValueRef<'_>> {
        self.layer.ancestor.properties.value_ref(self.ancestor_index(), key)
    }

    fn properties(&self) -> Cow<'_, PropertyMap> {
        self.layer.ancestor.properties.all(self.ancestor_index())
    }

    fn id(&self) -> Identifier {
        self.layer.ancestor.ids.get(self.ancestor_index()).cloned().unwrap_or(Identifier::Null)
    }

    fn geometries(&self) -> Result<Cow<'_, GeometryCollection>, mln_style::error::Error> {
        Ok(Cow::Owned(self.geometry()))
    }
}

impl CutData {
    #[must_use]
    pub fn new(ancestor: Arc<Ancestor>, cut: Cut) -> Self {
        CutData { ancestor, cut, layers: Mutex::default() }
    }

    #[must_use]
    pub(crate) fn ancestor(&self) -> &Arc<Ancestor> {
        &self.ancestor
    }

    #[must_use]
    pub(crate) fn cut(&self) -> Cut {
        self.cut
    }

    pub(crate) fn layer(&self, name: &str) -> Result<Option<Arc<CutLayer>>, TileError> {
        if let Some(layer) = self.layers.lock().get(name) {
            return Ok(layer.clone());
        }
        let layer = self.ancestor.layer(name)?.map(|layer| self.cut_layer(&layer).map(Arc::new)).transpose()?;
        Ok(self.layers.lock().entry(name.to_owned()).or_insert(layer).clone())
    }

    /// The features of the ancestor's `layer` that reach the cut tile.
    fn cut_layer(&self, layer: &Arc<AncestorLayer>) -> Result<CutLayer, TileError> {
        let buf = buffer(layer.extent);
        let reach = self.cut.reach(buf);
        let (start_i64, end_i64) = (-buf, i64::from(EXTENT) + buf);
        let mut ancestor_indices = Vec::new();
        let mut geometries = GeometryPool::default();
        let mut scratch2 = ClipScratch::<2>::default();
        let mut scratch3: Option<ClipScratch<3>> = None;

        for (ancestor_index, &bounds) in layer.bounds.iter().enumerate() {
            if !bounds.overlaps(&reach) {
                continue;
            }
            let kind = layer.kinds.get(ancestor_index).copied().unwrap_or(FeatureType::Unknown);
            if self.cut.clip_rings_into_pool(
                layer.geometries.feature_rings(ancestor_index),
                layer.geometries.feature_heights(ancestor_index),
                kind,
                bounds.inside_clip(self.cut, start_i64, end_i64),
                buf,
                &mut geometries,
                &mut scratch2,
                &mut scratch3,
            )? {
                push_u32(&mut ancestor_indices, ancestor_index)?;
            }
        }
        ancestor_indices.shrink_to_fit();
        geometries.shrink_to_fit();
        Ok(CutLayer { ancestor: Arc::clone(layer), cut: self.cut, ancestor_indices, geometries })
    }

    pub(crate) fn has_layer(&self, name: &str) -> Result<bool, TileError> {
        self.ancestor.data.has_layer(name)
    }

    pub(crate) fn write(&self, w: &mut Writer<'_>) {
        shared::write::<SharedAncestor>(&self.ancestor, w);
        w.push(self.cut.dz);
        self.cut.x.write(w);
        self.cut.y.write(w);
    }

    pub(crate) fn read(r: &mut Reader<'_>) -> Option<Self> {
        let ancestor = shared::read::<SharedAncestor>(r)?;
        let cut = Cut { dz: r.byte()?, x: u32::read(r)?, y: u32::read(r)? };
        // What `Cut::of` gives: a tile at most 32 zooms deeper, inside its
        // ancestor.
        let side = 1u64.checked_shl(u32::from(cut.dz)).filter(|_| (1..=32).contains(&cut.dz))?;
        (u64::from(cut.x) < side && u64::from(cut.y) < side).then(|| CutData::new(ancestor, cut))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(kind: FeatureType, rings: &[&[(i32, i32)]]) -> Vec<Vec<(i32, i32)>> {
        let mut scratch = ClipScratch::<2>::default();
        let [a, b] = &mut scratch.0;
        for ring in rings {
            for &(x, y) in *ring {
                a.points.push([f64::from(x), f64::from(y)]);
            }
            push_u32(&mut a.ring_ends, a.points.len()).unwrap();
        }
        clip_on_axis_into(a, b, kind, 0.0, 10.0, 0).unwrap();
        clip_on_axis_into(b, a, kind, 0.0, 10.0, 1).unwrap();
        (0..a.ring_ends.len()).map(|r| a.ring(r).iter().map(|p| (p[0] as i32, p[1] as i32)).collect()).collect()
    }

    #[test]
    fn a_tile_finds_its_place_in_an_ancestor() {
        assert_eq!(Cut::of(&CanonicalTileID::new(16, 4 * 10 + 3, 4 * 20 + 1), 14), Some(Cut { dz: 2, x: 3, y: 1 }));
        assert_eq!(Cut::of(&CanonicalTileID::new(14, 10, 20), 14), None);
    }

    #[test]
    fn the_buffer_is_128_units_of_the_layer_or_a_32nd_of_the_tile() {
        let extent = i64::from(EXTENT);
        assert_eq!(buffer(4096), extent / 32);
        assert_eq!(buffer(8192), extent / 32);
        assert_eq!(buffer(1024), extent / 8);
    }

    #[test]
    fn a_cut_reaches_its_buffer_in_the_ancestor() {
        let quarter = i64::from(EXTENT) / 4;
        let reach = Cut { dz: 2, x: 1, y: 0 }.reach(256);
        assert_eq!(reach, Bounds { min: [quarter - 64, -64], max: [2 * quarter + 64, quarter + 64] });
    }

    #[test]
    fn a_line_through_the_tile_keeps_its_middle() {
        assert_eq!(clip(FeatureType::LineString, &[&[(-5, 5), (15, 5)]]), vec![vec![(0, 5), (10, 5)]]);
    }

    #[test]
    fn a_line_leaving_and_coming_back_splits() {
        let parts = clip(FeatureType::LineString, &[&[(2, 2), (2, 20), (8, 20), (8, 2)]]);
        assert_eq!(parts, vec![vec![(2, 2), (2, 10)], vec![(8, 10), (8, 2)]]);
    }

    #[test]
    fn a_ring_around_the_tile_becomes_its_bounds() {
        let ring = clip(FeatureType::Polygon, &[&[(-5, -5), (15, -5), (15, 15), (-5, 15), (-5, -5)]]);
        assert_eq!(ring, vec![vec![(10, 0), (10, 10), (0, 10), (0, 0), (10, 0)]]);
    }

    #[test]
    fn each_point_inside_is_a_geometry_of_its_own() {
        let points = clip(FeatureType::Point, &[&[(1, 1), (20, 1), (9, 9)]]);
        assert_eq!(points, vec![vec![(1, 1)], vec![(9, 9)]]);
    }

    #[test]
    fn a_cut_scales_and_moves_its_part_of_the_ancestor() {
        let half = (EXTENT / 2) as i16;
        let cut = Cut { dz: 1, x: 1, y: 1 };
        let line =
            GeometryCollection::from(vec![vec![Point::new(half + 10, half + 20), Point::new(half + 30, half + 20)]]);
        let mut scratch = ClipScratch::<2>::default();
        let geometry = cut.geometry(FeatureType::LineString, &line, 4096, &mut scratch).unwrap();
        assert_eq!(geometry[0], vec![Point::new(20, 40), Point::new(60, 40)]);
        let elsewhere = GeometryCollection::from(vec![vec![Point::new(10, 10), Point::new(30, 10)]]);
        assert!(cut.geometry(FeatureType::LineString, &elsewhere, 4096, &mut scratch).unwrap().is_empty());
    }

    #[test]
    fn cutting_a_line_interpolates_heights_at_the_buffer() {
        use mln_style::types::HeightMode;

        let mut line = GeometryCollection::from(vec![vec![Point::new(4000, 100), Point::new(4448, 100)]]);
        line.set_heights(Arc::new(Heights { mode: HeightMode::Ground, meters: vec![-5.0, 15.0] })).unwrap();
        let cut = Cut { dz: 1, x: 0, y: 0 };
        let part = cut.geometry(FeatureType::LineString, &line, 4096, &mut ClipScratch::default()).unwrap();
        assert_eq!(part[0], [Point::new(8000, 200), Point::new(8448, 200)]);
        assert_eq!(part.heights().unwrap(), &Heights { mode: HeightMode::Ground, meters: vec![-5.0, 5.0] });
    }

    #[test]
    fn the_tiles_cut_from_an_ancestor_share_its_decoded_layer() {
        let (half, quarter) = ((EXTENT / 2) as i16, (EXTENT / 4) as i16);
        let road = mln_style::feature::Feature {
            geometry: Some(geo_types::Geometry::LineString(geo_types::LineString::from(vec![
                (half - 100, quarter),
                (half + 100, quarter),
            ]))),
            properties: Arc::new(PropertyMap::new()),
            id: Identifier::Uint(1),
        };
        let ancestor = Arc::new(Ancestor::new(TileData::Features(Arc::new(vec![road]))));
        let decoded = ancestor.layer("roads").unwrap().unwrap();
        let [west, east] = [0, 1].map(|x| CutData::new(Arc::clone(&ancestor), Cut { dz: 1, x, y: 0 }));
        let [west, east] = [west, east].map(|cut| cut.layer("roads").unwrap().unwrap());

        assert!(Arc::ptr_eq(&decoded, &ancestor.layer("roads").unwrap().unwrap()), "decoded once");
        assert!(Arc::ptr_eq(&west.ancestor, &east.ancestor));
        assert_eq!(
            west.feature(0).unwrap().geometry()[0],
            vec![Point::new(EXTENT as i16 - 200, half), Point::new(EXTENT as i16 + 200, half)]
        );
    }

    #[test]
    fn a_cut_layer_holds_its_features_whole_and_finds_those_near_it() {
        let half = (EXTENT / 2) as i16;
        let road = |id: u64, x: i16| mln_style::feature::Feature {
            geometry: Some(geo_types::Geometry::LineString(geo_types::LineString::from(vec![
                (x, 100),
                (x + 100, 100),
            ]))),
            properties: Arc::new(PropertyMap::new()),
            id: Identifier::Uint(id),
        };
        // In the cut tile; past its buffer but within 500 units; further.
        let roads = vec![road(0, 100), road(1, half + 300), road(2, half + 1000)];
        let ancestor = Arc::new(Ancestor::new(TileData::Features(Arc::new(roads))));
        let layer = CutData::new(ancestor, Cut { dz: 1, x: 0, y: 0 }).layer("roads").unwrap().unwrap();
        let uncut = layer.uncut();

        assert_eq!(uncut.geometry(0).unwrap()[0], vec![Point::new(100, 100), Point::new(200, 100)]);
        assert_eq!(uncut.first_ring_ends(0), Some([(100, 100), (200, 100)]));
        let near: Vec<_> = uncut.nearby(1000).map(|f| f.id()).collect();
        assert_eq!(near, [Identifier::Uint(1)]);
        assert_eq!(uncut.to_cut([f64::from(half), 10.0]), [f64::from(EXTENT), 20.0]);
    }

    #[test]
    fn a_cut_layer_holds_whole_the_polygons_under_two_tiles_across() {
        let square = |x: i16, y: i16, width: i16, depth: i16| {
            geo_types::Polygon::new(
                vec![(x, y), (x + width, y), (x + width, y + depth), (x, y + depth), (x, y)].into(),
                Vec::new(),
            )
        };
        let (half, extent) = ((EXTENT / 2) as i16, EXTENT as i16);
        // Tiles half as wide as the ancestor: a square across the edge
        // between the two at the top, a band as wide as both, and a square
        // in the tile below them.
        let across = square(half - 200, 1000, 700, 700);
        let polygons = vec![across, square(0, 3000, extent, 500), square(7000, 7000, 500, 500)];
        let buildings = mln_style::feature::Feature {
            geometry: Some(geo_types::MultiPolygon(polygons).into()),
            properties: Arc::new(PropertyMap::new()),
            id: Identifier::Null,
        };
        let river = mln_style::feature::Feature {
            geometry: Some(geo_types::LineString::from(vec![(half - 200, 100), (half + 500, 100)]).into()),
            ..buildings.clone()
        };
        let ancestor = Arc::new(Ancestor::new(TileData::Features(Arc::new(vec![buildings, river]))));
        let layer = |x| CutData::new(Arc::clone(&ancestor), Cut { dz: 1, x, y: 0 }).layer("any").unwrap().unwrap();
        let ring = |x: i16| {
            vec![(x, 2000), (x + 1400, 2000), (x + 1400, 3400), (x, 3400), (x, 2000)]
                .into_iter()
                .map(|(x, y)| Point::new(x, y))
                .collect::<GeometryCoordinates>()
        };

        let (west, east) = (layer(0), layer(1));
        assert_eq!(west.len(), 2);
        let west_buildings = west.feature(0).unwrap();
        let west_river = west.feature(1).unwrap();
        let whole = west_buildings.whole_polygons().unwrap();
        // The square, all of it, where the tile's own part ends at its
        // buffer; the band, cut there; and nothing of the square below.
        assert_eq!(whole.len(), 2);
        assert_eq!(whole[0], ring(extent - 400));
        assert_ne!(whole[0], west_buildings.geometry()[0]);
        assert_eq!(whole[1], west_buildings.geometry()[1]);
        // The same square in the tile beside it.
        assert_eq!(east.feature(0).unwrap().whole_polygons().unwrap()[0], ring(-400));
        assert_eq!(west_river.whole_polygons(), None);
    }

    #[test]
    fn a_cut_mvt_layer_groups_features_by_geometry_type_and_tags() {
        use crate::tile::MvtTile;
        use crate::tile::vector_tile_test::MVT;

        let data = TileData::Mvt(MvtTile::new(Arc::new(MVT.clone())));
        let cut = Cut::of(&CanonicalTileID::new(1, 0, 0), 0).unwrap();
        let cut_data = TileData::Cut(Arc::new(CutData::new(Arc::new(Ancestor::new(data)), cut)));
        let layer = cut_data.layer("admin").unwrap().unwrap();
        let keys = vec!["admin_level".to_owned(), "disputed".to_owned()];
        let groups = layer.group_features(&keys).expect("admin cut layer groups");
        assert_eq!(groups.len, layer.len());
        assert!(groups.first.len() < layer.len());
        for (g, &first) in groups.first.iter().enumerate() {
            let first_feature = layer.feature(first).unwrap();
            let first_kind = first_feature.feature_type();
            let first_vals: Vec<_> = keys.iter().map(|k| first_feature.value(k)).collect();
            let range = groups.offsets[g] as usize..groups.offsets[g + 1] as usize;
            for &member in &groups.members[range] {
                let feature = layer.feature(member as usize).unwrap();
                assert_eq!(feature.feature_type(), first_kind);
                let vals: Vec<_> = keys.iter().map(|k| feature.value(k)).collect();
                assert_eq!(vals, first_vals);
            }
        }
    }

    #[test]
    fn cut_feature_geometry_ref_matches_owned_geometry() {
        use crate::tile::MvtTile;
        use crate::tile::vector_tile_test::MVT;

        let data = TileData::Mvt(MvtTile::new(Arc::new(MVT.clone())));
        let cut = Cut::of(&CanonicalTileID::new(1, 0, 0), 0).unwrap();
        let cut_data = CutData::new(Arc::new(Ancestor::new(data)), cut);
        let layer = cut_data.layer("admin").unwrap().unwrap();
        assert!(layer.len() > 0);
        for i in 0..layer.len() {
            let feature = layer.feature(i).unwrap();
            assert_eq!(feature.geometry_ref().to_owned_collection(), feature.geometry());
        }
    }
}
