//! The built-in layers' index buffers, drawn in segments: a segment's
//! 16-bit indices address at most [`MAX_SEGMENT_VERTICES`] vertices from
//! its first.

use mln_engine::draw::DrawRange;
use mln_engine::layer::Wire;
#[cfg(any(feature = "layer-circle", feature = "layer-heatmap", test))]
use mln_style::geometry::Point;

/// A range of a mesh's vertices and indexes that one draw call draws,
/// within the 16-bit indexes of one segment, and its instances.
#[derive(Clone, Debug, PartialEq, Wire)]
pub(crate) struct SegmentBase {
    pub(crate) vertex_offset: usize,
    pub(crate) index_offset: usize,
    pub(crate) vertex_length: usize,
    pub(crate) index_length: usize,
    pub(crate) base_instance: usize,
    pub(crate) instance_count: usize,
    pub(crate) sort_key: f32,
}

impl SegmentBase {
    /// An empty segment from the vertex at `vertex_offset` and the index at
    /// `index_offset`.
    #[must_use]
    pub(crate) fn new(vertex_offset: usize, index_offset: usize) -> Self {
        Self::with_lengths(vertex_offset, index_offset, 0, 0)
    }

    /// The segment of `vertex_length` vertices and `index_length` indexes from
    /// those offsets.
    #[must_use]
    pub(crate) fn with_lengths(
        vertex_offset: usize,
        index_offset: usize,
        vertex_length: usize,
        index_length: usize,
    ) -> Self {
        SegmentBase {
            vertex_offset,
            index_offset,
            vertex_length,
            index_length,
            base_instance: 0,
            instance_count: 1,
            sort_key: 0.0,
        }
    }

    /// The draw call that draws the segment.
    #[must_use]
    pub(crate) fn range(&self) -> DrawRange {
        DrawRange {
            first_index: self.index_offset as u32,
            index_count: self.index_length as u32,
            base_vertex: self.vertex_offset as i32,
            first_instance: self.base_instance as u32,
            instance_count: self.instance_count as u32,
        }
    }
}

/// The most vertices a segment holds, since they are addressed by 16-bit
/// indices.
pub(crate) const MAX_SEGMENT_VERTICES: usize = u16::MAX as usize;

/// `coordinate` doubled, for a vertex that keeps a flag in its low bit,
/// from the nearest tile coordinate that this holds, -16384 to 16383.
#[cfg(any(feature = "layer-circle", feature = "layer-heatmap", feature = "layer-line", test))]
pub(crate) fn doubled(coordinate: i16) -> i16 {
    coordinate.clamp(i16::MIN / 2, i16::MAX / 2) * 2
}

/// Adds the quads that circles and heatmap points are drawn as, one for
/// each of `points`, into `vertices` and `segments` of `sort_key` for the
/// shared quad indexes ([`mln_engine::draw::Resources::quad_indexes`]).
/// `vertex` makes each corner from the point doubled, with the corner's
/// right and bottom sides in the low bits, ordered `[TL, TR, BL, BR]` to
/// match `RenderStaticData::quad_indices()` (`[0, 2, 1, 1, 2, 3]`).
#[cfg(any(feature = "layer-circle", feature = "layer-heatmap", test))]
pub(crate) fn add_point_quads<V: Copy>(
    vertices: &mut Vec<V>,
    segments: &mut Vec<SegmentBase>,
    sort_key: f32,
    points: impl IntoIterator<Item = Point<i16>>,
    vertex: impl Fn([i16; 2]) -> V,
) {
    // Matches `RenderStaticData::quads_indices()`, which holds `u16::MAX / 4` quads.
    const MAX_QUAD_SEGMENT_VERTICES: usize = (MAX_SEGMENT_VERTICES / 4) * 4;
    for p in points {
        let (x, y) = (doubled(p.x), doubled(p.y));
        let first = vertices.len();
        vertices.extend([[x, y], [x | 1, y], [x, y | 1], [x | 1, y | 1]].map(&vertex));
        let segment = match segments.last_mut() {
            Some(last)
                if last.vertex_offset + last.vertex_length == first
                    && last.vertex_length + 4 <= MAX_QUAD_SEGMENT_VERTICES
                    && last.sort_key.total_cmp(&sort_key).is_eq() =>
            {
                last
            }
            _ => segments.push_mut(SegmentBase { sort_key, ..SegmentBase::new(first, 0) }),
        };
        segment.vertex_length += 4;
        segment.index_length += 6;
    }
}

/// A vertex buffer that [`Indexed`] indexes, and copies vertices of when it
/// spreads a mesh over segments.
#[cfg(any(
    feature = "layer-color-relief",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-hillshade",
    feature = "layer-line",
    feature = "layer-raster",
    feature = "layer-symbol",
    test
))]
pub(crate) trait VertexBuffer {
    fn len(&self) -> usize;

    /// Appends a copy of the vertex at `source`.
    fn push_copy(&mut self, source: usize);
}

#[cfg(any(
    feature = "layer-color-relief",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-hillshade",
    feature = "layer-line",
    feature = "layer-raster",
    feature = "layer-symbol",
    test
))]
impl<V: Copy> VertexBuffer for Vec<V> {
    fn len(&self) -> usize {
        Vec::len(self)
    }

    fn push_copy(&mut self, source: usize) {
        self.push(self[source]);
    }
}

/// The indexes of one kind of primitive, such as triangles or lines, over a
/// vertex buffer, and the segments that draw them.
///
/// Where a vertex buffer has per-vertex buffers beside it, a mesh larger
/// than a segment, whose split copies vertices, must extend them after, or
/// be indexed through a [`VertexBuffer`] that copies them too.
#[cfg(any(
    feature = "layer-color-relief",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-hillshade",
    feature = "layer-line",
    feature = "layer-raster",
    feature = "layer-symbol",
    test
))]
pub(crate) struct Indexed<'a> {
    pub(crate) indexes: &'a mut Vec<u16>,
    pub(crate) segments: &'a mut Vec<SegmentBase>,
}

#[cfg(any(
    feature = "layer-color-relief",
    feature = "layer-fill",
    feature = "layer-fill-extrusion",
    feature = "layer-hillshade",
    feature = "layer-line",
    feature = "layer-raster",
    feature = "layer-symbol",
    test
))]
impl Indexed<'_> {
    /// Indexes `primitives`, each `N` indices into a mesh whose vertices are
    /// `vertices[first..]`, which follow every vertex the segments draw, and
    /// returns where the mesh's first vertex is in its segment: 0 for a mesh
    /// spread over several, whose first segment starts at it, and for a mesh
    /// without primitives, which no segment draws.
    ///
    /// A mesh that fits in a segment goes in the last one when that ends at
    /// `first` and has room, or else in a new one. A larger mesh is spread
    /// over several: the first draws the mesh's leading vertices in place,
    /// and each later one draws copies, appended to `vertices`, of the
    /// vertices its primitives use. A mesh without primitives adds no
    /// segment.
    #[cfg(any(
        feature = "layer-color-relief",
        feature = "layer-fill",
        feature = "layer-fill-extrusion",
        feature = "layer-hillshade",
        feature = "layer-line",
        feature = "layer-raster",
        test
    ))]
    pub(crate) fn add<B: VertexBuffer + ?Sized, const N: usize>(
        &mut self,
        vertices: &mut B,
        first: usize,
        primitives: impl IntoIterator<Item = [u32; N]>,
    ) -> usize {
        self.add_keyed(vertices, first, 0.0, primitives)
    }

    /// [`Indexed::add`] into segments of one sort key, which a draw orders
    /// by: a mesh continues the last segment only if it has `sort_key`.
    pub(crate) fn add_keyed<B: VertexBuffer + ?Sized, const N: usize>(
        &mut self,
        vertices: &mut B,
        first: usize,
        sort_key: f32,
        primitives: impl IntoIterator<Item = [u32; N]>,
    ) -> usize {
        let mut primitives = primitives.into_iter().peekable();
        if primitives.peek().is_none() {
            return 0;
        }
        let count = vertices.len() - first;
        if count > MAX_SEGMENT_VERTICES {
            let primitives: Vec<[u32; N]> = primitives.collect();
            for source in self.add_split(first, count, sort_key, &primitives) {
                vertices.push_copy(source);
            }
            return 0;
        }

        let index_offset = self.indexes.len();
        self.indexes.reserve(N * primitives.size_hint().0);
        let segment = match self.segments.last_mut() {
            Some(last)
                if last.vertex_offset + last.vertex_length == first
                    && last.vertex_length + count <= MAX_SEGMENT_VERTICES
                    && last.sort_key.total_cmp(&sort_key).is_eq() =>
            {
                last
            }
            _ => self.segments.push_mut(SegmentBase { sort_key, ..SegmentBase::new(first, index_offset) }),
        };
        let base = segment.vertex_length;
        for primitive in primitives {
            self.indexes.extend_from_slice(&primitive.map(|i| (base as u32 + i) as u16));
        }
        segment.vertex_length += count;
        segment.index_length += self.indexes.len() - index_offset;
        base
    }

    /// Spreads `primitives` of the `count` vertices from `first`, which end
    /// the vertex buffer, over segments, and returns the vertices that the
    /// segments after the first draw copies of, to append in order.
    fn add_split<const N: usize>(
        &mut self,
        first: usize,
        count: usize,
        sort_key: f32,
        primitives: &[[u32; N]],
    ) -> Vec<usize> {
        let end = first + count;
        let mut copies = Vec::new();
        // Where each mesh vertex was last put in the vertex buffer, and the
        // segment being filled; it draws the vertices in that range.
        let mut placed: Vec<usize> = (first..end).collect();
        let mut segment =
            SegmentBase { sort_key, ..SegmentBase::with_lengths(first, self.indexes.len(), MAX_SEGMENT_VERTICES, 0) };
        let drawn = |segment: &SegmentBase, at: usize| {
            (segment.vertex_offset..segment.vertex_offset + segment.vertex_length).contains(&at)
        };
        for primitive in primitives {
            let missing = primitive.iter().filter(|&&i| !drawn(&segment, placed[i as usize])).count();
            if segment.vertex_length + missing > MAX_SEGMENT_VERTICES {
                let next = SegmentBase { sort_key, ..SegmentBase::new(end + copies.len(), self.indexes.len()) };
                let full = std::mem::replace(&mut segment, next);
                // The first may have drawn nothing in place.
                if full.index_length > 0 {
                    self.segments.push(full);
                }
            }
            for &i in primitive {
                let i = i as usize;
                if !drawn(&segment, placed[i]) {
                    copies.push(first + i);
                    placed[i] = end + copies.len() - 1;
                    segment.vertex_length += 1;
                }
                self.indexes.push((placed[i] - segment.vertex_offset) as u16);
            }
            segment.index_length += N;
        }
        self.segments.push(segment);
        copies
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A coordinate a doubled `i16` can't hold, such as the edge of a
    /// GeoJSON source's largest buffer at 16384, doubles from the nearest
    /// one it can, on its own side of the tile.
    #[test]
    fn a_coordinate_doubles_from_the_nearest_one_an_i16_holds() {
        assert_eq!(doubled(0), 0);
        assert_eq!(doubled(100), 200);
        assert_eq!(doubled(-100), -200);
        assert_eq!(doubled(16_383), 32_766);
        assert_eq!(doubled(16_384), 32_766);
        assert_eq!(doubled(i16::MAX), 32_766);
        assert_eq!(doubled(-16_384), i16::MIN);
        assert_eq!(doubled(i16::MIN), i16::MIN);
    }

    /// The primitives a draw of every segment fetches, as vertex values.
    fn drawn<const N: usize>(vertices: &[u32], indexes: &[u16], segments: &[SegmentBase]) -> Vec<[u32; N]> {
        segments
            .iter()
            .flat_map(|segment| {
                assert!(segment.vertex_length <= MAX_SEGMENT_VERTICES);
                assert!(segment.index_length > 0);
                assert!(segment.vertex_offset + segment.vertex_length <= vertices.len());
                indexes[segment.index_offset..segment.index_offset + segment.index_length]
                    .as_chunks::<N>()
                    .0
                    .iter()
                    .map(|primitive| {
                        primitive.map(|i| {
                            assert!(usize::from(i) < segment.vertex_length);
                            vertices[segment.vertex_offset + usize::from(i)]
                        })
                    })
            })
            .collect()
    }

    /// Adds a mesh of `count` vertices, numbered on from `vertices.len()`,
    /// and returns the primitives it should draw.
    fn add_mesh<const N: usize>(
        vertices: &mut Vec<u32>,
        indexed: &mut Indexed<'_>,
        count: u32,
        primitives: &[[u32; N]],
    ) -> Vec<[u32; N]> {
        let first = vertices.len();
        vertices.extend(first as u32..first as u32 + count);
        indexed.add(vertices, first, primitives.iter().copied());
        primitives.iter().map(|p| p.map(|i| first as u32 + i)).collect()
    }

    /// A strip of triangles over `count` vertices.
    fn strip(count: u32) -> Vec<[u32; 3]> {
        (2..count).map(|i| [i - 2, i - 1, i]).collect()
    }

    #[test]
    fn meshes_share_a_segment_while_they_fit() {
        let (mut vertices, mut indexes, mut segments) = (Vec::new(), Vec::new(), Vec::new());
        let mut indexed = Indexed { indexes: &mut indexes, segments: &mut segments };
        let mut expected = add_mesh(&mut vertices, &mut indexed, 40_000, &strip(40_000));
        expected.extend(add_mesh(&mut vertices, &mut indexed, 20_000, &strip(20_000)));
        expected.extend(add_mesh(&mut vertices, &mut indexed, 10_000, &strip(10_000)));
        assert_eq!(segments.len(), 2);
        assert_eq!(drawn::<3>(&vertices, &indexes, &segments), expected);
    }

    #[test]
    fn a_mesh_continues_a_segment_only_where_it_ends() {
        let (mut vertices, mut indexes, mut segments) = (Vec::new(), Vec::new(), Vec::new());
        let mut indexed = Indexed { indexes: &mut indexes, segments: &mut segments };
        let mut expected = add_mesh(&mut vertices, &mut indexed, 3, &[[0, 1, 2]]);
        // Vertices that the segments don't draw, such as another index
        // buffer's.
        vertices.extend([100, 101]);
        expected.extend(add_mesh(&mut vertices, &mut indexed, 3, &[[0, 1, 2]]));
        assert_eq!(segments.len(), 2);
        assert_eq!(drawn::<3>(&vertices, &indexes, &segments), expected);
    }

    #[test]
    fn a_mesh_continues_a_segment_only_of_its_sort_key() {
        let (mut vertices, mut indexes, mut segments) = (Vec::new(), Vec::new(), Vec::new());
        let mut indexed = Indexed { indexes: &mut indexes, segments: &mut segments };
        let mut offsets = Vec::new();
        for sort_key in [1.0, 1.0, 2.0] {
            let first = vertices.len();
            vertices.extend([0u32; 3]);
            offsets.push(indexed.add_keyed(&mut vertices, first, sort_key, [[0, 1, 2]]));
        }
        assert_eq!(offsets, [0, 3, 0]);
        let keys: Vec<(f32, usize)> = segments.iter().map(|s| (s.sort_key, s.vertex_length)).collect();
        assert_eq!(keys, [(1.0, 6), (2.0, 3)]);
    }

    #[test]
    fn a_mesh_without_primitives_adds_no_segment() {
        let (mut vertices, mut indexes, mut segments) = (Vec::new(), Vec::new(), Vec::new());
        let mut indexed = Indexed { indexes: &mut indexes, segments: &mut segments };
        add_mesh::<2>(&mut vertices, &mut indexed, 3, &[]);
        assert_eq!(segments, []);
    }

    #[test]
    fn a_mesh_larger_than_a_segment_is_spread_over_several() {
        for count in [70_000, 200_000] {
            let (mut vertices, mut indexes, mut segments) = (Vec::new(), Vec::new(), Vec::new());
            let mut indexed = Indexed { indexes: &mut indexes, segments: &mut segments };
            let mut expected = add_mesh(&mut vertices, &mut indexed, 3, &[[0, 1, 2]]);
            // A strip, and triangles that reach back to its start.
            let mut primitives = strip(count);
            primitives.extend((1..count).step_by(9_999).map(|i| [0, i - 1, i]));
            expected.extend(add_mesh(&mut vertices, &mut indexed, count, &primitives));
            expected.extend(add_mesh(&mut vertices, &mut indexed, 3, &[[0, 1, 2]]));
            assert_eq!(drawn::<3>(&vertices, &indexes, &segments), expected);
            // The first of the large mesh's segments draws its vertices in
            // place.
            assert_eq!((segments[1].vertex_offset, segments[1].vertex_length), (3, MAX_SEGMENT_VERTICES));
        }
    }

    #[test]
    fn a_large_mesh_whose_first_primitive_reaches_past_a_segment_starts_with_copies() {
        let (mut vertices, mut indexes, mut segments) = (Vec::new(), Vec::new(), Vec::new());
        let mut indexed = Indexed { indexes: &mut indexes, segments: &mut segments };
        let expected = add_mesh(&mut vertices, &mut indexed, 70_000, &[[0, 69_998, 69_999], [0, 1, 2]]);
        assert_eq!(drawn::<3>(&vertices, &indexes, &segments), expected);
    }

    #[test]
    fn lines_of_a_large_mesh_copy_the_vertices_they_use() {
        let (mut vertices, mut indexes, mut segments) = (Vec::new(), Vec::new(), Vec::new());
        let mut indexed = Indexed { indexes: &mut indexes, segments: &mut segments };
        let ring: Vec<[u32; 2]> = (0..100_000).map(|i| [i, (i + 1) % 100_000]).collect();
        let expected = add_mesh(&mut vertices, &mut indexed, 100_000, &ring);
        assert_eq!(drawn::<2>(&vertices, &indexes, &segments), expected);
    }

    #[test]
    fn point_quads_match_shared_quad_indexes_and_split_by_limit_and_sort_key() {
        let mut vertices = Vec::new();
        let mut segments = Vec::new();
        let max_quads = MAX_SEGMENT_VERTICES / 4;
        add_point_quads(&mut vertices, &mut segments, 1.0, (0..max_quads + 2).map(|_| Point::new(10, 20)), |a1| a1);
        add_point_quads(&mut vertices, &mut segments, 2.0, [Point::new(30, 40)], |a1| a1);

        // Corner order is [TL, TR, BL, BR] so shared quad indices [0, 2, 1, 1, 2, 3]
        // cover the full quad without overlap.
        assert_eq!(&vertices[0..4], &[[20, 40], [21, 40], [20, 41], [21, 41]]);
        assert_eq!(segments.len(), 3);
        assert_eq!(
            (segments[0].vertex_offset, segments[0].vertex_length, segments[0].index_offset, segments[0].index_length),
            (0, max_quads * 4, 0, max_quads * 6)
        );
        assert_eq!(
            (segments[1].vertex_offset, segments[1].vertex_length, segments[1].index_offset, segments[1].index_length),
            (max_quads * 4, 8, 0, 12)
        );
        assert_eq!(
            (
                segments[2].vertex_offset,
                segments[2].vertex_length,
                segments[2].index_offset,
                segments[2].index_length,
                segments[2].sort_key
            ),
            (max_quads * 4 + 8, 4, 0, 6, 2.0)
        );
    }
}
