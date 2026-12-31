use std::borrow::Cow;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use mln_wire::{Reader, Wire, Writer};

use crate::error::Error;
use crate::feature::{Identifier, PropertyMap, Value, ValueRef};
use crate::geometry::{FeatureType, Point};
use crate::range::Range;
use crate::types::HeightMode;

/// Normalized vector tile coordinates. Each geometry coordinate represents a
/// point in a bidimensional space, varying from -V...0...+V, where V is the
/// maximum extent applicable.
pub type GeometryCoordinate = Point<i16>;

pub type GeometryCoordinates = Vec<GeometryCoordinate>;

/// Distances along a clipped line before simplification and rounding.
#[derive(Clone, Copy, Debug, PartialEq, Wire)]
pub struct LineDistances {
    /// Distances from the start of the whole line, in tile units.
    pub start: f64,
    pub end: f64,
    /// Change in distance up to the start of this piece per unit of
    /// lateral offset, from the turns in the preceding pieces.
    pub offset: f64,
}

/// Z coordinates in meters, in the order of the points across all rings,
/// including repeated points at the ends of closed rings.
#[derive(Clone, Debug, PartialEq, Wire)]
pub struct Heights {
    pub mode: HeightMode,
    pub meters: Vec<f32>,
}

impl Heights {
    /// Includes the positions' Z coordinates in the range in meters.
    pub fn extend_range(&self, range: &mut Range<f32>) {
        for &z in &self.meters {
            range.min = range.min.min(z);
            range.max = range.max.max(z);
        }
    }
}

/// A feature's lines or rings in tile coordinates. Equality compares their
/// positions, including heights, and ignores any tessellation. Mutable access
/// to the rings drops the heights, whose indices would no longer be valid.
#[derive(Clone, Debug, Default)]
pub struct GeometryCollection {
    rings: Vec<GeometryCoordinates>,
    heights: Option<Arc<Heights>>,
    /// The pre-tessellated triangles of an MLT polygon feature.
    triangles: Option<Arc<[u32]>>,
}

impl GeometryCollection {
    #[must_use]
    pub const fn new() -> Self {
        Self { rings: Vec::new(), heights: None, triangles: None }
    }

    /// The geometry's heights, if its positions carry Z.
    #[must_use]
    pub fn heights(&self) -> Option<&Heights> {
        self.heights.as_deref()
    }

    /// Attaches the heights, failing unless there is one per point.
    pub fn set_heights(&mut self, heights: Arc<Heights>) -> Result<(), Error> {
        if heights.meters.len() != self.rings.iter().map(Vec::len).sum::<usize>() {
            return Err(Error::invalid_argument("expected one height per geometry point"));
        }
        self.heights = Some(heights);
        Ok(())
    }

    /// The triangles of a pre-tessellated polygon: three indices per
    /// triangle into the vertices of the rings, numbered from 0 across the
    /// rings in order. Empty unless the tile carried triangles. Nothing
    /// checks that the indices are in range.
    #[must_use]
    pub fn triangles(&self) -> &[u32] {
        self.triangles.as_deref().unwrap_or(&[])
    }

    /// Sets the [triangles](Self::triangles).
    pub fn set_triangles(&mut self, triangles: Arc<[u32]>) {
        self.triangles = Some(triangles);
    }
}

impl PartialEq for GeometryCollection {
    fn eq(&self, other: &Self) -> bool {
        self.rings == other.rings && self.heights == other.heights
    }
}

impl From<Vec<GeometryCoordinates>> for GeometryCollection {
    fn from(rings: Vec<GeometryCoordinates>) -> Self {
        Self { rings, ..Self::new() }
    }
}

impl Deref for GeometryCollection {
    type Target = Vec<GeometryCoordinates>;
    fn deref(&self) -> &Self::Target {
        &self.rings
    }
}

impl DerefMut for GeometryCollection {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.heights = None;
        &mut self.rings
    }
}

impl Wire for GeometryCollection {
    fn write(&self, w: &mut Writer<'_>) {
        self.rings.write(w);
        self.heights.write(w);
        mln_wire::write_seq(w, self.triangles());
    }

    fn read(r: &mut Reader<'_>) -> Option<Self> {
        let mut geometry = Self::from(Vec::read(r)?);
        if let Some(heights) = Option::read(r)?
            && geometry.set_heights(heights).is_err()
        {
            return r.fail("invalid geometry heights");
        }
        let triangles = Vec::<u32>::read(r)?;
        if !triangles.is_empty() {
            geometry.set_triangles(triangles.into());
        }
        Some(geometry)
    }
}

/// A borrowed view of a feature's tile-coordinate lines or rings and optional Z
/// heights, whether stored as a [`GeometryCollection`] or in a flat coordinate
/// pool.
#[derive(Clone, Copy, Debug)]
pub struct GeometryRef<'a> {
    rings: RingsRef<'a>,
    heights: Option<(HeightMode, &'a [f32])>,
}

#[derive(Clone, Copy, Debug)]
enum RingsRef<'a> {
    Slices(&'a [GeometryCoordinates]),
    Flat { points: &'a [GeometryCoordinate], ring_ends: &'a [u32], points_start: u32 },
}

impl<'a> GeometryRef<'a> {
    /// An empty geometry with no rings or heights.
    pub const EMPTY: Self = Self { rings: RingsRef::Slices(&[]), heights: None };

    /// Borrows `rings` with optional per-point Z `heights`.
    #[must_use]
    pub const fn from_slices(rings: &'a [GeometryCoordinates], heights: Option<(HeightMode, &'a [f32])>) -> Self {
        Self { rings: RingsRef::Slices(rings), heights }
    }

    /// Borrows rings stored contiguously in `points`, with each ring ending at
    /// the corresponding exclusive offset in `ring_ends` and the first ring
    /// starting at `points_start`.
    #[must_use]
    pub const fn from_flat(
        points: &'a [GeometryCoordinate],
        ring_ends: &'a [u32],
        points_start: u32,
        heights: Option<(HeightMode, &'a [f32])>,
    ) -> Self {
        Self { rings: RingsRef::Flat { points, ring_ends, points_start }, heights }
    }

    /// Number of rings or lines in this geometry.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self.rings {
            RingsRef::Slices(rings) => rings.len(),
            RingsRef::Flat { ring_ends, .. } => ring_ends.len(),
        }
    }

    /// Whether this geometry has no rings or lines.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The ring at `index`, or `None` if out of range.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&'a [GeometryCoordinate]> {
        match self.rings {
            RingsRef::Slices(rings) => rings.get(index).map(Vec::as_slice),
            RingsRef::Flat { points, ring_ends, points_start } => {
                let end = *ring_ends.get(index)? as usize;
                let start =
                    index.checked_sub(1).and_then(|prev| ring_ends.get(prev).copied()).unwrap_or(points_start) as usize;
                Some(points.get(start..end).unwrap_or(&[]))
            }
        }
    }

    /// The first ring, if any.
    #[must_use]
    pub fn first(&self) -> Option<&'a [GeometryCoordinate]> {
        self.get(0)
    }

    /// Iterates over each ring's point slice without allocating.
    #[must_use]
    pub fn iter(&self) -> GeometryRings<'a> {
        match self.rings {
            RingsRef::Slices(rings) => GeometryRings::Slices(rings.iter()),
            RingsRef::Flat { points, ring_ends, points_start } => {
                GeometryRings::Flat { points, ring_ends: ring_ends.iter(), prev: points_start as usize }
            }
        }
    }

    /// The geometry's heights, if its positions carry Z.
    #[must_use]
    pub const fn heights(&self) -> Option<(HeightMode, &'a [f32])> {
        self.heights
    }

    /// Copies the borrowed rings and heights into an owned [`GeometryCollection`].
    #[must_use]
    pub fn to_owned_collection(self) -> GeometryCollection {
        let rings: Vec<GeometryCoordinates> = self.iter().map(<[GeometryCoordinate]>::to_vec).collect();
        let mut collection = GeometryCollection::from(rings);
        if let Some((mode, meters)) = self.heights {
            let _ = collection.set_heights(Arc::new(Heights { mode, meters: meters.to_vec() }));
        }
        collection
    }
}

/// Iterator over the rings of a [`GeometryRef`].
#[derive(Clone, Debug)]
pub enum GeometryRings<'a> {
    Slices(std::slice::Iter<'a, GeometryCoordinates>),
    Flat { points: &'a [GeometryCoordinate], ring_ends: std::slice::Iter<'a, u32>, prev: usize },
}

impl<'a> Iterator for GeometryRings<'a> {
    type Item = &'a [GeometryCoordinate];

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Slices(iter) => iter.next().map(Vec::as_slice),
            Self::Flat { points, ring_ends, prev } => {
                let end = *ring_ends.next()? as usize;
                let start = *prev;
                *prev = end;
                Some(points.get(start..end).unwrap_or(&[]))
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Slices(iter) => iter.size_hint(),
            Self::Flat { ring_ends, .. } => ring_ends.size_hint(),
        }
    }
}

impl ExactSizeIterator for GeometryRings<'_> {}
impl std::iter::FusedIterator for GeometryRings<'_> {}

impl<'a> IntoIterator for GeometryRef<'a> {
    type Item = &'a [GeometryCoordinate];
    type IntoIter = GeometryRings<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &GeometryRef<'a> {
    type Item = &'a [GeometryCoordinate];
    type IntoIter = GeometryRings<'a>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> From<&'a GeometryCollection> for GeometryRef<'a> {
    fn from(geometry: &'a GeometryCollection) -> Self {
        Self::from_slices(geometry.as_slice(), geometry.heights().map(|h| (h.mode, h.meters.as_slice())))
    }
}

impl<'a> From<&'a Cow<'_, GeometryCollection>> for GeometryRef<'a> {
    fn from(geometry: &'a Cow<'_, GeometryCollection>) -> Self {
        Self::from(geometry.as_ref())
    }
}

impl<'a> From<&'a [GeometryCoordinates]> for GeometryRef<'a> {
    fn from(rings: &'a [GeometryCoordinates]) -> Self {
        Self::from_slices(rings, None)
    }
}

impl<'a> From<&'a Vec<GeometryCoordinates>> for GeometryRef<'a> {
    fn from(rings: &'a Vec<GeometryCoordinates>) -> Self {
        Self::from_slices(rings.as_slice(), None)
    }
}

static EMPTY_PROPERTIES: PropertyMap = PropertyMap::new();
static EMPTY_GEOMETRIES: GeometryCollection = GeometryCollection::new();

/// A feature as expressions and buckets read it: a view of a tile's
/// feature (`mln_engine::tile::Feature`), or a feature made for evaluating an
/// expression. Reading a value never fails: a reader whose data can be
/// malformed checks it when it makes the view.
pub trait GeometryTileFeature {
    fn feature_type(&self) -> FeatureType;

    /// The value of the property `key`, borrowed from the feature; `None`
    /// for none or a null value.
    fn value_ref(&self, key: &str) -> Option<ValueRef<'_>>;

    /// [`value_ref`](Self::value_ref), owned.
    fn value(&self, key: &str) -> Option<Value> {
        self.value_ref(key).map(Value::from)
    }

    /// The feature's properties; empty by default. A view that decodes its
    /// properties on demand returns them owned.
    fn properties(&self) -> Cow<'_, PropertyMap> {
        Cow::Borrowed(&EMPTY_PROPERTIES)
    }

    /// The feature's id; [`Identifier::Null`] by default.
    fn id(&self) -> Identifier {
        Identifier::Null
    }

    /// The feature's geometries; empty by default. A view that decodes its
    /// geometry on demand returns it owned, and fails for a geometry it
    /// can't decode.
    fn geometries(&self) -> Result<Cow<'_, GeometryCollection>, Error> {
        Ok(Cow::Borrowed(&EMPTY_GEOMETRIES))
    }

    /// The distances in tile units from the start of the source line
    /// to the ends of this piece, before simplifying and rounding it.
    /// Absent for whole lines and sources without distance information.
    fn line_distances(&self) -> Option<LineDistances> {
        None
    }

    /// A polygon feature's geometries with each polygon whole, in the
    /// tile's units and past the tile's buffer, where the tile was cut
    /// through it from a larger area: what a layout lays out over a whole
    /// polygon, such as a roof, then comes out the same in each tile that
    /// holds a part of it. A polygon too large for a tile's coordinates is
    /// the tile's part of it, as in [`geometries`](Self::geometries).
    /// `None` by default: for a feature of another type, and for a tile
    /// that holds its features as its source gave them.
    fn whole_polygons(&self) -> Option<Cow<'_, GeometryCollection>> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Feature;

    impl GeometryTileFeature for Feature {
        fn feature_type(&self) -> FeatureType {
            FeatureType::Point
        }
        fn value_ref(&self, _key: &str) -> Option<ValueRef<'_>> {
            None
        }
    }

    #[test]
    fn a_feature_has_no_properties_id_or_geometry_by_default() {
        assert!(Feature.properties().is_empty());
        assert_eq!(Feature.id(), Identifier::Null);
        assert!(Feature.geometries().unwrap().is_empty());
    }

    #[test]
    fn heights_correspond_to_the_points_across_rings() {
        let mut geometry =
            GeometryCollection::from(vec![vec![Point::new(1, 2), Point::new(1, 2)], vec![Point::new(3, 4)]]);
        let flat = geometry.clone();
        let heights = |meters| Arc::new(Heights { mode: HeightMode::Absolute, meters });
        assert!(geometry.set_heights(heights(vec![0.0, 1.0])).is_err());
        geometry.set_heights(heights(vec![-1.0, 1.0, 2.0])).unwrap();
        assert_ne!(geometry, flat);
        let copy = geometry.clone();
        geometry[0].reverse();
        assert_eq!(geometry, flat);
        assert_eq!(copy.heights().unwrap().meters, [-1.0, 1.0, 2.0]);
    }

    /// Clones keep the triangles, and equality ignores them.
    #[test]
    fn clones_keep_the_triangles_that_equality_ignores() {
        let mut c = GeometryCollection::from(vec![vec![Point::new(0, 0), Point::new(1, 0), Point::new(0, 1)]]);
        assert_eq!(c.triangles(), <&[u32]>::default());
        c.set_triangles(Arc::from([0, 1, 2]));
        assert_eq!(c.clone().triangles(), &[0, 1, 2]);
        assert_eq!(c, GeometryCollection::from(c.to_vec()));
    }

    #[test]
    fn flat_geometry_ref_matches_owned_collection_and_bounds_checks() {
        let points = [Point::new(9, 9), Point::new(1, 2), Point::new(3, 4), Point::new(5, 6)];
        let ring_ends = [3u32, 4u32];
        let heights = [10.0f32, 20.0, 30.0];
        let flat = GeometryRef::from_flat(&points, &ring_ends, 1, Some((HeightMode::Absolute, &heights)));
        assert_eq!(flat.len(), 2);
        assert!(!flat.is_empty());
        assert_eq!(flat.get(0), Some(&points[1..3]));
        assert_eq!(flat.get(1), Some(&points[3..4]));
        assert_eq!(flat.get(2), None);
        assert_eq!(flat.heights(), Some((HeightMode::Absolute, &heights[..])));
        let collected: Vec<&[Point<i16>]> = flat.iter().collect();
        assert_eq!(collected, vec![&points[1..3], &points[3..4]]);

        let owned = flat.to_owned_collection();
        assert_eq!(GeometryRef::from(&owned).iter().collect::<Vec<_>>(), collected);
        assert_eq!(owned.heights().map(|h| (h.mode, h.meters.as_slice())), flat.heights());

        // Malformed offsets never panic.
        let malformed = GeometryRef::from_flat(&points, &[99, 2], 5, None);
        assert_eq!(malformed.get(0), Some(&[][..]));
        assert_eq!(malformed.iter().collect::<Vec<_>>(), vec![&[][..], &[][..]]);
    }
}
