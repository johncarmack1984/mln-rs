//! The `org.maplibre.mlnrs.plugin.location-puck` layer plugin implementation.

use glam::Vec2 as GlamVec2;
use mln_plugin::{
    Alignment, AttributeFormat, Color, ColorMode, CullFaceMode, DrawMode, DrawOptions, DrawRange, DrawTileId, Draws,
    Error, EvaluateCx, EvaluatedLayer, Evaluation, FrameQueryCx, Host, IndexBuffer, LatLng, LayerDesc, LayerInput,
    LayerInstance, LayerPlugin, Mesh, MeshDesc, PrepareCx, Program, ProjectionVariant, PropertyDefault, PropertyDesc,
    RenderPasses, Resources, Result, TerrainMode, Texture, TextureSlot, TileOrder, TileTransform, VertexAttribute,
    VertexBinding, VertexBuffer,
};

use crate::anchor::{anchors, to_screen};
use crate::parts::{Ground, ImageInputs, MeshSlot, Orientation, has_visible_parts, parts};
use crate::program::create_program;
use crate::sprite::{ImageSlot, SpriteCache};

/// The style layer type name for [`LocationPuckPlugin`].
pub const LAYER_TYPE: &str = "org.maplibre.mlnrs.plugin.location-puck";

pub(crate) const SLOT_POSITION: u32 = 0;
pub(crate) const SLOT_BEARING: u32 = 1;
pub(crate) const SLOT_BEARING_VISIBLE: u32 = 2;
pub(crate) const SLOT_BEARING_RADIUS: u32 = 3;
pub(crate) const SLOT_BEARING_COLOR: u32 = 4;
pub(crate) const SLOT_BEARING_IMAGE: u32 = 5;
pub(crate) const SLOT_BEARING_IMAGE_SIZE: u32 = 6;
pub(crate) const SLOT_BEARING_ACCURACY: u32 = 7;
pub(crate) const SLOT_BEARING_ACCURACY_RADIUS: u32 = 8;
pub(crate) const SLOT_BEARING_ACCURACY_COLOR: u32 = 9;
pub(crate) const SLOT_ACCURACY_RADIUS: u32 = 10;
pub(crate) const SLOT_ACCURACY_COLOR: u32 = 11;
pub(crate) const SLOT_ACCURACY_BORDER_WIDTH: u32 = 12;
pub(crate) const SLOT_ACCURACY_BORDER_COLOR: u32 = 13;
pub(crate) const SLOT_RADIUS: u32 = 14;
pub(crate) const SLOT_COLOR: u32 = 15;
pub(crate) const SLOT_BORDER_WIDTH: u32 = 16;
pub(crate) const SLOT_BORDER_COLOR: u32 = 17;
pub(crate) const SLOT_IMAGE: u32 = 18;
pub(crate) const SLOT_IMAGE_SIZE: u32 = 19;
pub(crate) const SLOT_IMAGE_PITCH_ALIGNMENT: u32 = 20;
pub(crate) const SLOT_SHADOW_RADIUS: u32 = 21;
pub(crate) const SLOT_SHADOW_COLOR: u32 = 22;
pub(crate) const SLOT_PERSPECTIVE_COMPENSATION: u32 = 23;
pub(crate) const SLOT_TILT_DISPLACEMENT: u32 = 24;

const fn blue(alpha: f32) -> Color {
    Color::rgba(43.0 / 255.0, 138.0 / 255.0, 240.0 / 255.0, alpha)
}

const PUCK_PROPERTIES: &[PropertyDesc<'static>] = &[
    PropertyDesc::paint("puck-position", PropertyDefault::LatLng(LatLng::new(0.0, 0.0))),
    PropertyDesc::paint("puck-bearing", PropertyDefault::RotationDegrees(0.0)),
    PropertyDesc::paint("puck-bearing-visible", PropertyDefault::Bool(false)),
    PropertyDesc::paint("puck-bearing-radius", PropertyDefault::Float(18.0)),
    PropertyDesc::paint("puck-bearing-color", PropertyDefault::Color(Color::WHITE)),
    PropertyDesc::paint("puck-bearing-image", PropertyDefault::String("")).with_transitions(false),
    PropertyDesc::paint("puck-bearing-image-size", PropertyDefault::Float(1.0)),
    PropertyDesc::paint("puck-bearing-accuracy", PropertyDefault::Float(0.0)),
    PropertyDesc::paint("puck-bearing-accuracy-radius", PropertyDefault::Float(64.0)),
    PropertyDesc::paint("puck-bearing-accuracy-color", PropertyDefault::Color(blue(0.3))),
    PropertyDesc::paint("puck-accuracy-radius", PropertyDefault::Float(0.0)),
    PropertyDesc::paint("puck-accuracy-color", PropertyDefault::Color(blue(0.15))),
    PropertyDesc::paint("puck-accuracy-border-width", PropertyDefault::Float(0.0)),
    PropertyDesc::paint("puck-accuracy-border-color", PropertyDefault::Color(blue(0.4))),
    PropertyDesc::paint("puck-radius", PropertyDefault::Float(8.0)),
    PropertyDesc::paint("puck-color", PropertyDefault::Color(blue(1.0))),
    PropertyDesc::paint("puck-border-width", PropertyDefault::Float(2.0)),
    PropertyDesc::paint("puck-border-color", PropertyDefault::Color(Color::WHITE)),
    PropertyDesc::paint("puck-image", PropertyDefault::String("")).with_transitions(false),
    PropertyDesc::paint("puck-image-size", PropertyDefault::Float(1.0)),
    PropertyDesc::paint(
        "puck-image-pitch-alignment",
        PropertyDefault::Enum { variants: &["viewport", "map"], default_index: 0 },
    ),
    PropertyDesc::paint("puck-shadow-radius", PropertyDefault::Float(0.0)),
    PropertyDesc::paint("puck-shadow-color", PropertyDefault::Color(Color::rgba(0.0, 0.0, 0.0, 0.25))),
    PropertyDesc::paint("puck-perspective-compensation", PropertyDefault::Float(0.85)),
    PropertyDesc::paint("puck-tilt-displacement", PropertyDefault::Float(0.0)),
];

#[derive(Clone, Debug)]
struct Shared {
    program: Program,
    sprite_slot: TextureSlot,
    ground_depth_slot: TextureSlot,
}

/// Layer plugin for `org.maplibre.mlnrs.plugin.location-puck`.
///
/// Register it on an in-process registry with
/// `RegistryBuilder::add_layer_plugin(LocationPuckPlugin::new())` or over the
/// C Plugin ABI with
/// `mln_plugin_c::RegistryBuilder::register_layer(LocationPuckPlugin::new())`.
#[derive(Debug, Default)]
pub struct LocationPuckPlugin {
    shared: Option<Shared>,
}

impl LocationPuckPlugin {
    /// Creates an uninitialized `org.maplibre.mlnrs.plugin.location-puck` plugin ready to
    /// register.
    #[must_use]
    pub const fn new() -> Self {
        Self { shared: None }
    }
}

/// Half the cell count along each axis of the subdivided globe grid. An even
/// total cell count (`2 * GLOBE_GRID_HALF`) places `(0, 0)` on an exact surface
/// vertex shared by every part. Matches `PUCK_GRID_HALF` in the shaders.
const GLOBE_GRID_HALF: i16 = 8;

const fn is_globe_variant(variant: ProjectionVariant) -> bool {
    matches!(variant, ProjectionVariant::Globe | ProjectionVariant::GlobeStanding)
}

fn grid_geometry(globe: bool) -> (Vec<[i16; 2]>, Vec<u16>) {
    if !globe {
        return (vec![[-1, -1], [1, -1], [-1, 1], [1, 1]], vec![0, 1, 2, 1, 2, 3]);
    }
    let cells = usize::from(GLOBE_GRID_HALF.unsigned_abs()) * 2;
    let stride = cells + 1;
    let mut vertices = Vec::with_capacity(stride * stride);
    for iy in -GLOBE_GRID_HALF..=GLOBE_GRID_HALF {
        for ix in -GLOBE_GRID_HALF..=GLOBE_GRID_HALF {
            vertices.push([ix, iy]);
        }
    }
    let mut indexes = Vec::with_capacity(cells * cells * 6);
    for row in 0..cells {
        for col in 0..cells {
            let tl = (row * stride + col) as u16;
            let tr = tl + 1;
            let bl = ((row + 1) * stride + col) as u16;
            let br = bl + 1;
            indexes.extend_from_slice(&[tl, tr, bl, tr, bl, br]);
        }
    }
    (vertices, indexes)
}

#[derive(Default)]
struct QuadMeshes {
    variant: Option<ProjectionVariant>,
    vertices: Option<VertexBuffer>,
    indexes: Option<IndexBuffer>,
    vertex_count: usize,
    index_count: u32,
    meshes: [Option<Mesh>; 3],
}

impl QuadMeshes {
    fn prepare_variant(&mut self, variant: ProjectionVariant) {
        if self.variant != Some(variant) {
            if self.variant.is_some_and(|prev| is_globe_variant(prev) != is_globe_variant(variant)) {
                self.vertices = None;
                self.indexes = None;
            }
            self.variant = Some(variant);
            self.meshes = [None, None, None];
        }
    }

    fn ensure_slot(
        &mut self,
        res: &mut Resources<'_>,
        shared: &Shared,
        variant: ProjectionVariant,
        slot: MeshSlot,
        sprite: &Texture,
        ground_depth: Option<&Texture>,
    ) -> Result<()> {
        let index = slot as usize;
        if self.meshes[index].is_none() {
            if self.vertices.is_none() || self.indexes.is_none() {
                let (verts, idxs) = grid_geometry(is_globe_variant(variant));
                self.vertex_count = verts.len();
                self.index_count = u32::try_from(idxs.len())
                    .map_err(|_| Error::invalid_state("location-puck index count overflow"))?;
                self.vertices = Some(res.create_vertices(
                    bytemuck::cast_slice(&verts),
                    verts.len(),
                    size_of::<[i16; 2]>() as u32,
                )?);
                self.indexes = Some(res.create_indexes(&idxs)?);
            }
            let (Some(vertices), Some(indexes)) = (&self.vertices, &self.indexes) else {
                return Err(Error::invalid_state("location-puck quad buffers were not initialized"));
            };
            let attrs = [VertexAttribute::new("pos", AttributeFormat::Short2, 0)];
            let bindings = [VertexBinding {
                buffer: vertices,
                stride: size_of::<[i16; 2]>() as u32,
                first_vertex: 0,
                attributes: &attrs,
            }];
            let mesh = res.create_mesh(&MeshDesc {
                program: &shared.program,
                projection_variant: variant,
                extra_defines: &[],
                paint_attributes: None,
                color_mode: ColorMode::AlphaBlended,
                cull_face_mode: CullFaceMode::DISABLED,
                draw_mode: DrawMode::Triangles,
                vertex_bindings: &bindings,
                vertex_count: self.vertex_count,
                instance_bindings: &[],
                indexes,
                ranges: &[DrawRange::indexes(self.index_count)],
                textures: &[],
            })?;
            self.meshes[index] = Some(mesh);
        }
        if let Some(mesh) = &self.meshes[index] {
            mesh.set_texture(res, shared.sprite_slot, Some(sprite))?;
            mesh.set_texture(res, shared.ground_depth_slot, ground_depth)?;
        }
        Ok(())
    }

    fn drop_slot(&mut self, slot: MeshSlot) {
        self.meshes[slot as usize] = None;
    }

    fn drop_image_slots(&mut self) {
        self.drop_slot(MeshSlot::BearingImage);
        self.drop_slot(MeshSlot::PuckImage);
    }

    fn get(&self, slot: MeshSlot) -> Option<&Mesh> {
        self.meshes[slot as usize].as_ref()
    }
}

/// Per-layer render-thread instance for [`LocationPuckPlugin`].
pub struct LocationPuckInstance {
    shared: Shared,
    quads: QuadMeshes,
    sprites: SpriteCache,
}

impl LayerPlugin for LocationPuckPlugin {
    type Instance = LocationPuckInstance;

    fn desc(&self) -> LayerDesc<'_> {
        LayerDesc {
            name: LAYER_TYPE,
            input: LayerInput::Frame,
            tile_order: TileOrder::ById,
            terrain_mode: TerrainMode::StandsHidingBehindGround,
            is_volume: false,
            properties: PUCK_PROPERTIES,
            reports_content_elevation: false,
            reads_style_images: true,
            participates_in_placement: false,
        }
    }

    fn init(&mut self, host: &Host<'_>) -> Result<()> {
        let program = create_program(host)?;
        let sprite_slot = program.texture_slot("sprite_tex")?;
        let ground_depth_slot = program.texture_slot("ground_depth")?;
        self.shared = Some(Shared { program, sprite_slot, ground_depth_slot });
        Ok(())
    }

    fn create_instance(&self, _evaluated: EvaluatedLayer<'_>) -> Result<Self::Instance> {
        let shared = self
            .shared
            .clone()
            .ok_or_else(|| Error::invalid_state("LocationPuckPlugin::init must run before create_instance"))?;
        Ok(LocationPuckInstance { shared, quads: QuadMeshes::default(), sprites: SpriteCache::default() })
    }
}

impl LayerInstance for LocationPuckInstance {
    type TileResources = ();

    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        if has_visible_parts(cx.evaluated()) {
            Evaluation::passes(RenderPasses::TRANSLUCENT)
        } else {
            self.sprites.clear_images();
            self.quads.drop_image_slots();
            Evaluation::passes(RenderPasses::NONE)
        }
    }

    fn prepare(&mut self, cx: &mut PrepareCx<'_, Self::TileResources>, draws: &mut Draws<'_>) {
        let evaluated = cx.evaluated();
        let puck_name = evaluated.paint_str(SLOT_IMAGE).unwrap_or("");
        let bearing_visible = evaluated.paint_bool(SLOT_BEARING_VISIBLE).unwrap_or(false);
        let bearing_name = if bearing_visible { evaluated.paint_str(SLOT_BEARING_IMAGE).unwrap_or("") } else { "" };

        let puck_image = self.sprites.resolve(cx, ImageSlot::Puck, puck_name);
        let bearing_image = self.sprites.resolve(cx, ImageSlot::Bearing, bearing_name);
        let images = ImageInputs {
            puck: puck_image.as_ref().map(|img| img.meta),
            bearing: bearing_image.as_ref().map(|img| img.meta),
        };
        let part_list = parts(evaluated, images);
        let uses_bearing_image = part_list.iter().any(|p| p.mesh == MeshSlot::BearingImage);
        let uses_puck_image = part_list.iter().any(|p| p.mesh == MeshSlot::PuckImage);
        if !uses_bearing_image {
            self.quads.drop_slot(MeshSlot::BearingImage);
        }
        if !uses_puck_image {
            self.quads.drop_slot(MeshSlot::PuckImage);
        }
        if part_list.is_empty() {
            return;
        }

        let frame = cx.frame();
        let frame_info = frame.info();
        let view = frame.view();
        let variant = cx.projection_variant();
        let ground_depth = frame.ground_depth_texture();

        let needs_procedural = part_list.iter().any(|p| p.mesh == MeshSlot::Procedural);
        let fallback = if needs_procedural {
            let Ok(tex) = self.sprites.fallback(cx) else {
                return;
            };
            Some(tex)
        } else {
            None
        };

        self.quads.prepare_variant(variant);
        {
            let mut res = cx.resources();
            if let Some(tex) = fallback.as_ref() {
                let _ = self.quads.ensure_slot(
                    &mut res,
                    &self.shared,
                    variant,
                    MeshSlot::Procedural,
                    tex,
                    ground_depth.as_ref(),
                );
            }
            if uses_bearing_image && let Some(img) = bearing_image.as_ref() {
                let _ = self.quads.ensure_slot(
                    &mut res,
                    &self.shared,
                    variant,
                    MeshSlot::BearingImage,
                    &img.texture,
                    ground_depth.as_ref(),
                );
            }
            if uses_puck_image && let Some(img) = puck_image.as_ref() {
                let _ = self.quads.ensure_slot(
                    &mut res,
                    &self.shared,
                    variant,
                    MeshSlot::PuckImage,
                    &img.texture,
                    ground_depth.as_ref(),
                );
            }
        }

        let position = evaluated.paint_lat_lng(SLOT_POSITION).unwrap_or_default();
        let height = |tile: DrawTileId, [x, y]: [f64; 2]| {
            if frame_info.has_ground { f64::from(frame.ground_height(tile, x as f32, y as f32)) } else { 0.0 }
        };
        let mut main = draws.main();
        for anchor in anchors(view, position, height) {
            let Ok(projection) = frame.tile_projection(
                anchor.tile,
                TileTransform { translate_anchor: Alignment::Map, ..TileTransform::default() },
            ) else {
                continue;
            };
            let at = Ground::new(evaluated, view, &anchor);
            for (order, part) in part_list.iter().enumerate() {
                let Some(quad) = self.quads.get(part.mesh) else {
                    continue;
                };
                let draw_ubo = at.draw(part, frame_info.pixel_ratio, frame_info.pixels_to_gl_units);
                let opts = DrawOptions { order: order as i64, ..DrawOptions::default() };
                let _ = main.push_at(quad, anchor.tile, &projection, opts, &[bytemuck::bytes_of(&draw_ubo)]);
            }
        }
    }

    fn hit_frame(&self, cx: &mut FrameQueryCx<'_>) {
        let evaluated = cx.evaluated();
        let view = cx.view();
        let position = evaluated.paint_lat_lng(SLOT_POSITION).unwrap_or_default();
        let geometry: Vec<GlamVec2> = cx.geometry().iter().map(|p| GlamVec2::new(p.x as f32, p.y as f32)).collect();
        let has_ground = cx.has_ground();
        let height = |tile: DrawTileId, [x, y]: [f64; 2]| {
            if has_ground { f64::from(cx.ground_height(tile, x as f32, y as f32)) } else { 0.0 }
        };
        let images = ImageInputs {
            puck: self.sprites.cached_meta(ImageSlot::Puck, evaluated.paint_str(SLOT_IMAGE).unwrap_or("")),
            bearing: self
                .sprites
                .cached_meta(ImageSlot::Bearing, evaluated.paint_str(SLOT_BEARING_IMAGE).unwrap_or("")),
        };
        let part_list = parts(evaluated, images);
        let hit = anchors(view, position, height).iter().any(|anchor| {
            let ground = Ground::new(evaluated, view, anchor);
            let shows = || {
                !has_ground || cx.ground_visibility(anchor.tile, anchor.point[0], anchor.point[1], anchor.height) >= 0.5
            };
            let meets = part_list.iter().filter(|p| p.hit).any(|part| {
                if part.orientation == Orientation::Billboard {
                    let Some(c) = to_screen(view, anchor.tile, ground.center(part.place), anchor.height) else {
                        return false;
                    };
                    let [hw, hh] = ground.billboard_half_px(part);
                    let screen_outline = [
                        GlamVec2::new((c.x - hw) as f32, (c.y - hh) as f32),
                        GlamVec2::new((c.x + hw) as f32, (c.y - hh) as f32),
                        GlamVec2::new((c.x + hw) as f32, (c.y + hh) as f32),
                        GlamVec2::new((c.x - hw) as f32, (c.y + hh) as f32),
                    ];
                    return polygons_intersect(&geometry, &screen_outline);
                }
                let outline = if view.info().is_globe { subdivide_ring(&part.outline(), 4) } else { part.outline() };
                let screen = |unit_pt: [f64; 2]| {
                    let tile_pt = ground.part_point(part, anchor.tile.tile_id(), unit_pt);
                    let s = to_screen(view, anchor.tile, tile_pt, anchor.height)?;
                    Some(GlamVec2::new(s.x as f32, s.y as f32))
                };
                polygons_intersect(&geometry, &visible_outline(&outline, screen))
            });
            meets && shows()
        });
        if hit {
            let _ = cx.push_point_feature(position);
        }
    }
}

fn subdivide_ring(ring: &[[f64; 2]], steps: usize) -> Vec<[f64; 2]> {
    let mut out = Vec::with_capacity(ring.len() * steps);
    for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
        for i in 0..steps {
            let t = i as f64 / steps as f64;
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    out
}

fn bisect_horizon(
    from: [f64; 2],
    from_screen: GlamVec2,
    to: [f64; 2],
    screen: &impl Fn([f64; 2]) -> Option<GlamVec2>,
) -> GlamVec2 {
    let (mut last, mut shown, mut hidden) = (from_screen, 0.0, 1.0);
    for _ in 0..16 {
        let mid = f64::midpoint(shown, hidden);
        match screen([from[0] + (to[0] - from[0]) * mid, from[1] + (to[1] - from[1]) * mid]) {
            Some(point) => (last, shown) = (point, mid),
            None => hidden = mid,
        }
    }
    last
}

fn visible_outline(ring: &[[f64; 2]], screen: impl Fn([f64; 2]) -> Option<GlamVec2>) -> Vec<GlamVec2> {
    if ring.is_empty() {
        return Vec::new();
    }
    let shown: Vec<Option<GlamVec2>> = ring.iter().map(|&p| screen(p)).collect();
    let sum = ring.iter().fold([0.0, 0.0], |[sx, sy], &[x, y]| [sx + x, sy + y]);
    let centroid = [sum[0] / ring.len() as f64, sum[1] / ring.len() as f64];
    let seed = screen(centroid).map(|po| (centroid, po)).or_else(|| {
        let (vis_sum, count) = ring
            .iter()
            .zip(&shown)
            .filter(|(_, s)| s.is_some())
            .fold(([0.0, 0.0], 0usize), |([sx, sy], n), (&[x, y], _)| ([sx + x, sy + y], n + 1));
        (count > 0).then(|| {
            let mid = [vis_sum[0] / count as f64, vis_sum[1] / count as f64];
            screen(mid).map(|po| (mid, po))
        })?
    });

    let mut outline = Vec::with_capacity(ring.len());
    for i in 0..ring.len() {
        let j = (i + 1) % ring.len();
        let (a, b) = (ring[i], ring[j]);
        if let Some(pa) = shown[i] {
            outline.push(pa);
        } else if let Some((origin, po)) = seed {
            outline.push(bisect_horizon(origin, po, a, &screen));
        }
        match (shown[i], shown[j]) {
            (Some(pa), None) => outline.push(bisect_horizon(a, pa, b, &screen)),
            (None, Some(pb)) => outline.push(bisect_horizon(b, pb, a, &screen)),
            _ => {}
        }
    }
    outline
}

fn polygons_intersect(a: &[GlamVec2], b: &[GlamVec2]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    a.iter().any(|&p| ring_contains(b, p)) || b.iter().any(|&p| ring_contains(a, p)) || rings_cross(a, b)
}

fn ring_contains(ring: &[GlamVec2], p: GlamVec2) -> bool {
    let mut inside = false;
    let mut j = ring.len().saturating_sub(1);
    for (i, &pi) in ring.iter().enumerate() {
        let pj = ring[j];
        if ((pi.y > p.y) != (pj.y > p.y)) && (p.x < (pj.x - pi.x) * (p.y - pi.y) / (pj.y - pi.y) + pi.x) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn rings_cross(a: &[GlamVec2], b: &[GlamVec2]) -> bool {
    for i in 0..a.len() {
        let (a0, a1) = (a[i], a[(i + 1) % a.len()]);
        for j in 0..b.len() {
            let (b0, b1) = (b[j], b[(j + 1) % b.len()]);
            if segments_intersect(a0, a1, b0, b1) {
                return true;
            }
        }
    }
    false
}

fn segments_intersect(a0: GlamVec2, a1: GlamVec2, b0: GlamVec2, b1: GlamVec2) -> bool {
    let r = a1 - a0;
    let s = b1 - b0;
    let denom = r.perp_dot(s);
    if denom == 0.0 {
        return false;
    }
    let qp = b0 - a0;
    let t = qp.perp_dot(s) / denom;
    let u = qp.perp_dot(r) / denom;
    (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u)
}
