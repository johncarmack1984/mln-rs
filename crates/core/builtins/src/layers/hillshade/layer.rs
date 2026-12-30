// Each DEM tile is first drawn into a target of its own by the prepare
// shader (slopes from the DEM), then the tile's draw, with the quads of the
// tile's mask, shades that texture. The tile's value keeps the target, with
// the id of the tile's contents and the generation of the DEM's border it
// was made at, which the tile's next value takes while they are the same.
// The slopes depend on nothing but the DEM, its tile's zoom and the width of
// the world the map draws in, so the layer draws into each target until it
// holds them (`Target::holds`): once, unless the frame that drew them failed,
// and again in a new target when the world's width changes.

use std::sync::Arc;

use glam::dcamera::rh::proj::opengl::orthographic;
use glam::{DMat4, DVec3};
use mln_engine::draw::projection::{TileMatrix, TileTransform, tile_projection_ubo};
use mln_engine::draw::{
    Draw, Draws, LayerFrame, Mesh, MeshDesc, Resources, Target, Texture, Textures, Uniforms, VertexBinding,
};
use mln_engine::layer::{
    DemContents, DemTiles, EvaluateCx, EvaluatedLayer, Evaluation, FrameTile, ImageId, Layer, LayerValues, OnTerrain,
    PrepareCx, RasterImage, RasterLayoutVertex, ShadersCx, SurfaceShading, TileCx, TileData, UpdateCx,
};
use mln_engine::tile::UnwrappedTileID;
use mln_engine::tile::dem::DemUnpack;
use mln_gfx::gpu::{ShaderKey, TextureFormat};
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::bindings::TextureSlot;
use mln_gfx::shaders::block::{Block, UniformBlock};
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::{Define, Program};
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{TextureFilterType, TextureWrapType};
use mln_gfx::{ColorMode, CullFaceMode, DrawMode, Rgba, Size};
use mln_style::bitmap::PremultipliedImage;
use mln_style::color::Color;
use mln_style::constants::EXTENT;
use mln_style::crs::WorldMapping;
use mln_style::hash::HashMap;
use mln_style::layers::Hillshade;
use mln_style::layers::hillshade_layer_properties::HillshadePaintProperties;
use mln_style::math::deg2radf;
use mln_style::property::stage::PossiblyEvaluated;
use mln_style::tile_id::CanonicalTileID;
use mln_style::types::{HillshadeIlluminationAnchorType, HillshadeMethodType, ResamplingType};

use crate::layers::hillshade::ground_frames::{
    HILLSHADE_SQUARE_AXES, HillshadeGroundFrame, HillshadeGroundFrames, hillshade_ground_frames,
};
use crate::layers::hillshade::programs;
use crate::layers::hillshade::ubo::{
    HillshadeEvaluatedPropsUBO, HillshadePrepareDrawableUBO, HillshadePrepareTilePropsUBO, HillshadeTilePropsUBO,
    MAX_ILLUMINATION_SOURCES, standard_slope_curve,
};
use crate::layers::quads::{MaskedTileGeometry, TileGeometry};
use crate::layers::{draped_lighting_mix, layer_lighting_mix};

/// The slots of the programs' textures that the draws bind.
const IMAGE_SLOT: TextureSlot = programs::HILLSHADE.texture_slot("image");
const HILLSHADE_STANDARD_DEFINE: Define = programs::TERRAIN_HILLSHADE.define(programs::HILLSHADE_STANDARD);
const TERRAIN_SHADOWS_DEFINE: Define = programs::TERRAIN_HILLSHADE.define("SHADOWS");
const TERRAIN_LIGHTING_DEFINE: Define = programs::TERRAIN_HILLSHADE.define("LIGHTING");

/// What the layer keeps of a tile: the draw that shades its DEM's slopes,
/// and the target they are prepared in.
pub(crate) struct HillshadeTile {
    mesh: Mesh,
    dem: DemTarget,
    /// The world the tile's value is made for.
    world: WorldMapping,
    /// The ground's frame at the tile's corners ([`hillshade_ground_frames`]).
    ground_frames: HillshadeGroundFrames,
}

/// What the layer keeps of a tile's DEM: the target its slopes are
/// prepared in, and the draw that prepares them while the target does not yet
/// hold them.
struct DemTarget {
    /// The id of the tile's contents.
    id: ImageId,
    slopes: PreparedSlopes,
    blocks: (HillshadePrepareDrawableUBO, HillshadePrepareTilePropsUBO),
    /// The generation of the DEM's border the target was made at.
    generation: u64,
    /// The [`log2_world_width`] its slopes are prepared for.
    log2_world_width: f32,
}

/// The slope render target and the DEM prepare resources held only while the
/// target still needs to be prepared.
struct PreparedSlopes {
    target: Target,
    prepare: Option<DemPrepare>,
}

/// The DEM texture and prepare mesh held only while the slope target still
/// needs to be prepared.
struct DemPrepare {
    _dem: Texture,
    mesh: Mesh,
}

impl DemPrepare {
    fn new(res: &mut Resources<'_>, dem_image: Arc<PremultipliedImage>, shader: ShaderKey, quad: TileGeometry) -> Self {
        // Nearest, as the Sobel kernel samples exact texel values.
        let sampler = SamplerState {
            filter: TextureFilterType::Nearest,
            wrap_u: TextureWrapType::Clamp,
            wrap_v: TextureWrapType::Clamp,
            ..Default::default()
        };
        let dem = res.raster_texture(RasterImage::Pixels(dem_image), sampler, false);
        let mesh = hillshade_mesh(res, shader, ColorMode::unblended(), quad, &dem);
        Self { _dem: dem, mesh }
    }
}

impl PreparedSlopes {
    fn new(
        res: &mut Resources<'_>,
        size: Size,
        dem_image: Arc<PremultipliedImage>,
        shader: ShaderKey,
        quad: TileGeometry,
    ) -> Self {
        // The draw into the target covers every texel, unblended. Slopes only
        // occupy the R and G channels; sampling Rg8Unorm returns `(r, g, 0, 1)`
        // so `pixel.a == 1.0` for terrain drapes with half the texture memory.
        let target = res.target_with_format(size, TextureFormat::Rg8Unorm, Rgba::TRANSPARENT);
        let prepare = Some(DemPrepare::new(res, dem_image, shader, quad));
        Self { target, prepare }
    }

    /// Releases the DEM texture and prepare mesh once `target` holds its
    /// prepared slopes, or ensures they exist when the target needs preparing.
    fn sync(
        &mut self,
        res: &mut Resources<'_>,
        dem_image: &Arc<PremultipliedImage>,
        geometry: &mut MaskedTileGeometry,
    ) -> Option<(&Target, &Mesh)> {
        if self.target.holds(res) {
            self.prepare = None;
            return None;
        }
        let prepare = self.prepare.get_or_insert_with(|| {
            let shader = res.shader_key(&programs::HILLSHADE_PREPARE, Uniforms::default(), ProjectionVariant::Mercator);
            let quad = geometry.quad(res);
            DemPrepare::new(res, Arc::clone(dem_image), shader, quad)
        });
        Some((&self.target, &prepare.mesh))
    }
}

#[derive(Default)]
struct HillshadeSurfaceShading {
    props: HillshadeEvaluatedPropsUBO,
    /// Per-tile viewport ground frames cached for `frames_world` across frames
    /// until tiles leave the terrain cover or the world mapping changes.
    ground_frames: HashMap<CanonicalTileID, HillshadeGroundFrame>,
    frames_world: WorldMapping,
}

impl SurfaceShading for HillshadeSurfaceShading {
    fn program(&self) -> &'static Program {
        &programs::TERRAIN_HILLSHADE
    }

    fn shader_define(&self) -> Option<Define> {
        (self.props.method == method_to_int(HillshadeMethodType::Standard)).then_some(HILLSHADE_STANDARD_DEFINE)
    }

    fn uniform_block(&self) -> Option<(&'static Block, &[u8])> {
        Some((HillshadeEvaluatedPropsUBO::BLOCK, bytemuck::bytes_of(&self.props)))
    }

    fn set_tiles(&mut self, tiles: &[CanonicalTileID], world: &WorldMapping) {
        if *world != self.frames_world {
            self.ground_frames.clear();
            self.frames_world = world.clone();
        }
        self.ground_frames.retain(|id, _| tiles.contains(id));
        for &tile in tiles {
            self.ground_frames.entry(tile).or_insert_with(|| hillshade_ground_frames(&tile, world).viewport);
        }
    }

    fn write_tile_block(&self, tile: &CanonicalTileID, out: &mut Vec<u8>) {
        self.write_tile_block_with_neighbors(tile, None, None, out);
    }

    fn composites_neighbors(&self) -> bool {
        true
    }

    fn set_composite_neighbors(&mut self, has_below: bool, has_above: bool) {
        self.props.has_below = i32::from(has_below);
        self.props.has_above = i32::from(has_above);
    }

    fn write_tile_block_with_neighbors(
        &self,
        tile: &CanonicalTileID,
        neighbor_below: Option<[f32; 4]>,
        neighbor_above: Option<[f32; 4]>,
        out: &mut Vec<u8>,
    ) {
        let ground_frame = self.ground_frames.get(tile).copied().unwrap_or(HILLSHADE_SQUARE_AXES);
        let ubo = HillshadeTilePropsUBO::with_neighbors(ground_frame, neighbor_below, neighbor_above);
        out.extend_from_slice(bytemuck::bytes_of(&ubo));
    }
}

pub(crate) struct RenderHillshadeLayer {
    /// The world the map draws in, which the DEMs' slopes are prepared for.
    world: WorldMapping,
    geometry: MaskedTileGeometry,

    /// The illumination of the evaluation the draws last drew with, before
    /// a viewport anchor turns it by the map's bearing.
    illumination: Option<(Arc<EvaluatedLayer<Hillshade>>, HillshadeEvaluatedPropsUBO)>,
    surface: HillshadeSurfaceShading,
}

/// Structure to hold processed illumination properties
struct IlluminationProperties {
    direction_radians: Vec<f32>,
    altitude_radians: Vec<f32>,
    shadow_colors: Vec<Color>,
    highlight_colors: Vec<Color>,
}

/// Pad shorter arrays by repeating the last element.
fn pad_array<T: Clone + Default>(arr: &mut Vec<T>, max_length: usize) {
    let last = arr.last().cloned().unwrap_or_default();
    let length = max_length.max(arr.len()).max(1);
    arr.resize(length, last);
}

/// Convert style properties to illumination properties
fn illumination_properties(evaluated: &HillshadePaintProperties<PossiblyEvaluated>) -> IlluminationProperties {
    // Get the values from evaluated properties (these are now vectors)
    let mut directions: Vec<f32> = evaluated.hillshade_illumination_direction.uniform().to_vec();
    let mut altitudes: Vec<f32> = evaluated.hillshade_illumination_altitude.uniform().to_vec();
    let mut highlights: Vec<Color> = evaluated.hillshade_highlight_color.uniform().to_vec();
    let mut shadows: Vec<Color> = evaluated.hillshade_shadow_color.uniform().to_vec();

    // Find the maximum length to ensure all arrays are the same size
    let mut max_length = directions.len().max(altitudes.len()).max(highlights.len()).max(shadows.len());

    // Ensure we don't exceed the maximum supported
    max_length = max_length.min(MAX_ILLUMINATION_SOURCES);

    pad_array(&mut directions, max_length);
    pad_array(&mut altitudes, max_length);
    pad_array(&mut highlights, max_length);
    pad_array(&mut shadows, max_length);

    // Convert degrees to radians
    IlluminationProperties {
        direction_radians: directions.iter().map(|&deg| deg2radf(deg)).collect(),
        altitude_radians: altitudes.iter().map(|&deg| deg2radf(deg)).collect(),
        shadow_colors: shadows,
        highlight_colors: highlights,
    }
}

/// Pack a light's altitude and azimuth (both in radians) into the shader's
/// precomputed light direction `[sin(az) * cos(alt), -cos(az) * cos(alt), sin(alt), az]`.
fn light_dir(altitude: f32, azimuth: f32) -> [f32; 4] {
    let (sin_alt, cos_alt) = altitude.sin_cos();
    let (sin_az, cos_az) = azimuth.sin_cos();
    [sin_az * cos_alt, -cos_az * cos_alt, sin_alt, azimuth]
}

/// Rotate precomputed light directions and the primary azimuth vector by
/// `-bearing` (in radians) for viewport-anchored illumination.
fn rotate_light_dirs(dirs: &mut [[f32; 4]], azimuth_dir: &mut [f32; 2], bearing: f32) {
    if bearing == 0.0 {
        return;
    }
    let (sin_b, cos_b) = bearing.sin_cos();
    for dir in dirs {
        let (x, y) = (dir[0], dir[1]);
        dir[0] = x * cos_b + y * sin_b;
        dir[1] = y * cos_b - x * sin_b;
        dir[3] -= bearing;
    }
    let [ax, ay] = *azimuth_dir;
    azimuth_dir[0] = ax * cos_b + ay * sin_b;
    azimuth_dir[1] = ay * cos_b - ax * sin_b;
}

/// Pack illumination and layer-wide shading properties into the UBO format.
fn pack_evaluated_props(
    illumination: &IlluminationProperties,
    evaluated: &HillshadePaintProperties<PossiblyEvaluated>,
) -> HillshadeEvaluatedPropsUBO {
    let exaggeration = *evaluated.hillshade_exaggeration.uniform();
    let (curve_rate, curve_scale) = standard_slope_curve(exaggeration);
    let (sin_az0, cos_az0) = illumination.direction_radians.first().copied().unwrap_or(0.0).sin_cos();
    let mut ubo = HillshadeEvaluatedPropsUBO {
        accent: evaluated.hillshade_accent_color.uniform().to_premultiplied(),
        exaggeration,
        method: method_to_int(*evaluated.hillshade_method.uniform()),
        num_lights: illumination.direction_radians.len() as i32,
        curve_rate,
        curve_scale,
        azimuth_dir: [-sin_az0, cos_az0],
        standard_intensity: (exaggeration * 2.0).clamp(0.0, 1.0),
        ..HillshadeEvaluatedPropsUBO::default()
    };

    // Pack precomputed light directions (up to 4)
    for (dir, (&altitude, &azimuth)) in
        ubo.light_dirs.iter_mut().zip(illumination.altitude_radians.iter().zip(&illumination.direction_radians))
    {
        *dir = light_dir(altitude, azimuth);
    }

    // Pack shadow and highlight colors (up to 4)
    for (shadow, color) in ubo.shadows.iter_mut().zip(&illumination.shadow_colors) {
        *shadow = color.to_premultiplied();
    }
    for (highlight, color) in ubo.highlights.iter_mut().zip(&illumination.highlight_colors) {
        *highlight = color.to_premultiplied();
    }

    ubo
}

/// Convert `HillshadeMethodType` enum to int for shader
fn method_to_int(method: HillshadeMethodType) -> i32 {
    method as i32
}

/// The log2 of the width in meters of `world` at zoom 0, from which the
/// prepare shader gets the meters a DEM pixel spans: [`WorldMapping::world_extent_meters`].
fn log2_world_width(world: &WorldMapping) -> f32 {
    world.world_extent_meters().log2() as f32
}

/// The mesh of a hillshade (or prepare) draw with `shader` in `color_mode`
/// over `geometry`, binding `texture` as its image.
fn hillshade_mesh(
    res: &mut Resources<'_>,
    shader: ShaderKey,
    color_mode: ColorMode,
    geometry: TileGeometry,
    texture: &Texture,
) -> Mesh {
    let mut textures = Textures::default();
    textures[IMAGE_SLOT] = Some(texture.clone());
    res.mesh(MeshDesc {
        shader,
        color_mode,
        cull_face_mode: CullFaceMode::disabled(),
        mode: DrawMode::Triangles(),
        vertices: vec![VertexBinding::of::<RasterLayoutVertex>(&geometry.vertices)],
        vertex_count: geometry.vertex_count,
        instances: None,
        indexes: geometry.indexes,
        ranges: geometry.ranges,
        textures,
    })
}

/// The target of the slopes of `dem`, the DEM of the tile `tile_id`, in a
/// world `2^log2_world_width` meters wide: `previous` if made of the same DEM
/// at its border's generation for that width, or a new one drawn over the whole
/// tile's quad of `geometry`.
fn dem_target(
    previous: Option<DemTarget>,
    res: &mut Resources<'_>,
    dem: &DemContents,
    tile_id: &UnwrappedTileID,
    log2_world_width: f32,
    geometry: &mut MaskedTileGeometry,
) -> DemTarget {
    if let Some(previous) = previous
        && previous.id == dem.id()
        && previous.generation == dem.generation()
        && previous.log2_world_width == log2_world_width
    {
        return previous;
    }
    let shader = res.shader_key(&programs::HILLSHADE_PREPARE, Uniforms::default(), ProjectionVariant::Mercator);
    let quad = geometry.quad(res);
    DemTarget::new(res, dem, tile_id, log2_world_width, shader, quad)
}

/// Whether the light of the layer's values `evaluated` is anchored to the
/// viewport, so that it turns with the map's bearing.
fn lit_by_bearing(evaluated: &EvaluatedLayer<Hillshade>) -> bool {
    *evaluated.paint.hillshade_illumination_anchor.uniform() == HillshadeIlluminationAnchorType::Viewport
}

impl Layer for RenderHillshadeLayer {
    type Style = Hillshade;
    type Input = DemTiles;
    type Tile = HillshadeTile;
    const TERRAIN: OnTerrain = OnTerrain::Drapes;
    const RETAIN_DRAWS: bool = true;
    // A tile's draw holds its mask's geometry and samples its DEM's render
    // target, whose sampler each frame sets: nothing of the style's values.
    const RESTYLE_KEEPS_TILES: bool = true;

    fn new(_values: &LayerValues<Hillshade>) -> Self {
        RenderHillshadeLayer {
            world: WorldMapping::default(),
            geometry: MaskedTileGeometry::new(),
            illumination: None,
            surface: HillshadeSurfaceShading::default(),
        }
    }

    /// Lit from the viewport, the surface shades its slopes with its lights
    /// at the frame's bearing, so that its drapes don't turn with the map.
    fn surface_shading(
        &mut self,
        values: &LayerValues<Hillshade>,
        frame: &LayerFrame<'_>,
    ) -> Option<&mut dyn SurfaceShading> {
        let evaluated = &values.evaluated;
        if !lit_by_bearing(evaluated) {
            self.surface.ground_frames.clear();
            return None;
        }
        self.surface.props = Self::illumination(&mut self.illumination, evaluated, frame);
        Some(&mut self.surface)
    }

    /// The layer draws a drape by the map's bearing where its light is
    /// anchored to the viewport.
    fn evaluate(&mut self, cx: EvaluateCx<'_, Self>) -> Evaluation {
        let evaluated = &*cx.evaluated;
        let evaluation = if *evaluated.paint.hillshade_exaggeration.uniform() > 0.0 {
            Evaluation::TRANSLUCENT
        } else {
            Evaluation::NONE
        };
        Evaluation {
            drapes_by_bearing: lit_by_bearing(evaluated),
            drapes_by_zoom: false,
            lighting_mix: draped_lighting_mix(*evaluated.paint.hillshade_lighting_mix.uniform()),
            ..evaluation
        }
    }

    /// The shader that prepares a tile's DEM and the one that shades it.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_, Self>) {
        let prepare = cx.res.shader_key(&programs::HILLSHADE_PREPARE, Uniforms::default(), ProjectionVariant::Mercator);
        cx.add(prepare);
        let shade = cx.res.shader_key(&programs::HILLSHADE, Uniforms::default(), cx.projection);
        cx.add(shade);
        if cx.has_terrain() && lit_by_bearing(&cx.values.evaluated) {
            let terrain_variant = if cx.is_globe() { ProjectionVariant::Globe } else { ProjectionVariant::Mercator };
            let mut key = cx.res.shader_key(&programs::TERRAIN_HILLSHADE, Uniforms::default(), terrain_variant);
            if *cx.values.evaluated.paint.hillshade_method.uniform() == HillshadeMethodType::Standard {
                key = key.with_define(HILLSHADE_STANDARD_DEFINE);
            }
            if cx.shadows() {
                key = key.with_define(TERRAIN_SHADOWS_DEFINE);
            }
            if draped_lighting_mix(*cx.values.evaluated.paint.hillshade_lighting_mix.uniform())
                .map_or(cx.ground_lighting(), |mix| mix > 0.0)
            {
                key = key.with_define(TERRAIN_LIGHTING_DEFINE);
            }
            cx.add(key);
        }
    }

    /// The draw that shades the slopes of a tile's DEM, with the DEM's
    /// target of the tile's previous value where that is of the same DEM,
    /// or a new one; none for a tile without a DEM to draw.
    fn tile(
        &mut self,
        cx: &mut TileCx<'_, '_, Self>,
        tile: FrameTile<'_, RenderHillshadeLayer>,
        dem: TileData<'_, RenderHillshadeLayer>,
        previous: Option<HillshadeTile>,
    ) -> Option<HillshadeTile> {
        if !dem.has_data() {
            return None;
        }
        let RenderHillshadeLayer { world, geometry, .. } = self;
        let res = &mut cx.res;
        let projection = cx.base.projection_variant;
        let hillshade_shader = res.shader_key(&programs::HILLSHADE, Uniforms::default(), projection);
        let tile_id = tile.draw_id();
        let previous = previous.map(|previous| previous.dem);
        let log2_world_width = log2_world_width(world);
        let target = dem_target(previous, res, dem, &tile_id.to_unwrapped(), log2_world_width, geometry);

        let geometry = geometry.of_mask(res, projection, &tile_id.canonical, tile.mask());
        let mesh =
            hillshade_mesh(res, hillshade_shader, ColorMode::alpha_blended(), geometry, target.slopes.target.texture());
        let ground_frames = hillshade_ground_frames(&tile_id.canonical, world);
        Some(HillshadeTile { mesh, dem: target, world: world.clone(), ground_frames })
    }

    /// Pushes the draw that prepares the slopes into each target of the
    /// tiles' values that doesn't hold them, and
    /// pushes the frame's draws of the layer, one of each of its tiles,
    /// which shade the slopes. In a drape that the surface shades
    /// ([`LayerFrame::drape_lit`]), they draw the slopes as they were
    /// prepared, without lights.
    fn prepare(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderHillshadeLayer>],
        out: &mut Draws,
    ) {
        self.geometry.prepare(cx.base.projection_variant);
        // `resampling` filters the prepared texture the tile's draw samples;
        // the prepare pass reads the DEM with Nearest regardless.
        let resampling_filter = match *cx.values.evaluated.paint.resampling.uniform() {
            ResamplingType::Linear => TextureFilterType::Linear,
            ResamplingType::Nearest => TextureFilterType::Nearest,
        };

        // The evaluated layer-wide block, which the first draw computes.
        let mut props = None;
        for tile in render_tiles {
            let tile_id = tile.draw_id();
            let Some(dem) = tile.data().filter(|dem| dem.has_data()) else {
                cx.tiles.drop_value(&tile.id());
                continue;
            };
            let Some(HillshadeTile { mesh: kept, dem: target, ground_frames, .. }) = cx.tiles.get_mut(&tile.id())
            else {
                continue;
            };
            if let Some((slope_target, prepare)) =
                target.slopes.sync(&mut cx.res, dem.dem().shared_image(), &mut self.geometry)
            {
                out.target(slope_target).push(prepare, Draw::DEFAULT, target.blocks);
            }
            let sampler = SamplerState {
                filter: resampling_filter,
                wrap_u: TextureWrapType::Clamp,
                wrap_v: TextureWrapType::Clamp,
                ..Default::default()
            };
            cx.res.set_sampler(target.slopes.target.texture(), sampler);

            let draw = Draw { order: kept.seq(), ..Draw::DEFAULT };
            props.get_or_insert_with(|| {
                let mut evaluated = Self::illumination(&mut self.illumination, &cx.values.evaluated, cx.frame);
                if cx.frame.drape_lit() {
                    evaluated.num_lights = 0;
                }
                evaluated.lighting_mix =
                    layer_lighting_mix(cx.frame, *cx.values.evaluated.paint.hillshade_lighting_mix.uniform());
                evaluated
            });
            let (tile_props, projection) =
                Self::uniforms(&cx.values.evaluated.paint, &tile_id.to_unwrapped(), ground_frames, cx.frame);
            out.main().push_at(kept, tile_id, &projection, draw, tile_props);
        }

        if let Some(props) = &props {
            out.main().block(props);
        }
    }

    /// Keeps a tile's value made for the world the map draws in.
    fn keeps(&self, _cx: &TileCx<'_, '_, Self>, tile: &HillshadeTile) -> bool {
        tile.world == self.world
    }

    /// Keeps the world the map draws in, which the DEMs' slopes are prepared
    /// for.
    fn update(&mut self, cx: UpdateCx<'_, '_, Self>, _tiles: &[FrameTile<'_, RenderHillshadeLayer>]) {
        if *cx.parameters.view.world() != self.world {
            self.world = cx.parameters.view.world().clone();
        }
    }
}

impl DemTarget {
    /// The target of the slopes of `dem`, which the draw of `shader`
    /// prepares from it, drawn over `quad`, the whole tile's, with the
    /// uniforms of `tile_id`, the tile it is made for, in a world
    /// `2^log2_world_width` meters wide.
    fn new(
        res: &mut Resources<'_>,
        dem: &DemContents,
        tile_id: &UnwrappedTileID,
        log2_world_width: f32,
        shader: ShaderKey,
        quad: TileGeometry,
    ) -> DemTarget {
        let (id, generation) = (dem.id(), dem.generation());
        let (prepared_size, stride, encoding, dem_image) = {
            let dem = dem.dem();
            // Prepare slopes over a one-pixel border around the tile's interior
            // (`dim + 2`) using the DEM's two-pixel border (`dim + 4`), so
            // linear sampling interpolates seamlessly across tile edges.
            ((dem.dim as u32).saturating_add(2), dem.stride, dem.encoding, Arc::clone(dem.shared_image()))
        };
        let slopes = PreparedSlopes::new(res, Size::new(prepared_size, prepared_size), dem_image, shader, quad);
        let extent = f64::from(EXTENT);
        let m =
            orthographic(0.0, extent, -extent, 0.0, -1.0, 1.0) * DMat4::from_translation(DVec3::new(0.0, -extent, 0.0));
        let draw_ubo = HillshadePrepareDrawableUBO { matrix: m.as_mat4().to_cols_array() };
        let unpack = DemUnpack::of(encoding);
        let tile_props = HillshadePrepareTilePropsUBO {
            unpack: unpack.weights_and_base(),
            dimension: [stride as f32, stride as f32],
            zoom: f32::from(tile_id.canonical.z),
            unpack_scale: unpack.scale,
            log2_world_width,
            ..HillshadePrepareTilePropsUBO::default()
        };
        let blocks = (draw_ubo, tile_props);
        DemTarget { id, slopes, blocks, generation, log2_world_width }
    }
}

impl RenderHillshadeLayer {
    /// The tile block and the projection of the draw of `tile_id`, whose
    /// ground has `ground_frames` at its corners.
    fn uniforms(
        evaluated: &HillshadePaintProperties<PossiblyEvaluated>,
        tile_id: &UnwrappedTileID,
        ground_frames: &HillshadeGroundFrames,
        frame: &LayerFrame<'_>,
    ) -> (HillshadeTilePropsUBO, ProjectionUBO) {
        let projection = tile_projection_ubo(
            tile_id,
            frame,
            TileTransform {
                matrix: if frame.camera_moving { TileMatrix::Main } else { TileMatrix::PixelAligned },
                ..TileTransform::NONE
            },
        );
        let tile_props = HillshadeTilePropsUBO::new(match *evaluated.hillshade_illumination_anchor.uniform() {
            HillshadeIlluminationAnchorType::Map => ground_frames.map,
            HillshadeIlluminationAnchorType::Viewport => ground_frames.viewport,
        });
        (tile_props, projection)
    }

    /// The illumination and layer-wide shading properties of `layer` at
    /// `frame`'s bearing, which a viewport anchor turns its lights by. The
    /// evaluation's own is kept in `cache`, so that a turning map doesn't
    /// compute it again.
    fn illumination(
        cache: &mut Option<(Arc<EvaluatedLayer<Hillshade>>, HillshadeEvaluatedPropsUBO)>,
        layer: &Arc<EvaluatedLayer<Hillshade>>,
        frame: &LayerFrame<'_>,
    ) -> HillshadeEvaluatedPropsUBO {
        let evaluated = &layer.paint;
        let mut props = match cache {
            Some((cached_layer, props)) if Arc::ptr_eq(cached_layer, layer) => *props,
            _ => {
                let properties = illumination_properties(evaluated);
                let props = pack_evaluated_props(&properties, evaluated);
                *cache = Some((Arc::clone(layer), props));
                props
            }
        };
        if *evaluated.hillshade_illumination_anchor.uniform() == HillshadeIlluminationAnchorType::Viewport {
            let bearing = -frame.view.bearing_rad() as f32;
            let lights = (props.num_lights.max(0) as usize).min(props.light_dirs.len());
            rotate_light_dirs(&mut props.light_dirs[..lights], &mut props.azimuth_dir, bearing);
        }
        props
    }
}

#[cfg(test)]
mod tests {

    use approx::assert_abs_diff_eq;
    use mln_style::crs::Crs;

    use super::*;
    use crate::layers::test_support::with_resources;

    // The slopes are scaled by the width of the map's world: the equator's
    // length on a Mercator map, and `extent_at_zoom0 * meters_per_unit` of
    // another CRS.
    #[test]
    fn the_slopes_are_prepared_for_the_width_of_the_maps_world() {
        // Mercator's world is the equator's length, 40,075,016.69 m.
        let mercator = log2_world_width(&WorldMapping::default());
        assert_abs_diff_eq!(mercator, 25.2562, epsilon = 2e-6);
        // The identity's world is 180 units wide, with meters_per_unit = 1.0 -> log2(180) ≈ 7.491853.
        let identity = WorldMapping::new(Arc::new(Crs::identity()));
        assert_abs_diff_eq!(log2_world_width(&identity), 7.491_853, epsilon = 1e-6);
        // Doubling meters_per_unit adds 1.0 to log2_world_width.
        let mut crs = Crs::identity();
        crs.meters_per_unit = 2.0;
        let scaled = WorldMapping::new(Arc::new(crs));
        assert_abs_diff_eq!(log2_world_width(&scaled), 8.491_853, epsilon = 1e-6);
    }

    #[test]
    fn prepared_slopes_uses_rg8_and_releases_dem_once_held() {
        with_resources(|res| {
            let dem_image = Arc::new(PremultipliedImage::new(mln_style::size::Size::new(8, 8)));
            let mut geometry = MaskedTileGeometry::new();
            let quad = geometry.quad(res);
            let shader = res.shader_key(&programs::HILLSHADE_PREPARE, Uniforms::default(), ProjectionVariant::Mercator);
            let mut slopes = PreparedSlopes::new(res, Size::new(6, 6), Arc::clone(&dem_image), shader, quad);

            assert_eq!(slopes.target.format(res), Some(TextureFormat::Rg8Unorm));
            assert!(slopes.sync(res, &dem_image, &mut geometry).is_some());
            assert!(slopes.prepare.is_some());

            // Once the target holds its prepared slopes, the DEM texture and prepare mesh drop.
            res.set_target_holds(&slopes.target, true);
            assert!(slopes.sync(res, &dem_image, &mut geometry).is_none());
            assert!(slopes.prepare.is_none());

            // If the target loses its contents (eviction / failed submit), prepare resources rebuild.
            res.set_target_holds(&slopes.target, false);
            assert!(slopes.sync(res, &dem_image, &mut geometry).is_some());
            assert!(slopes.prepare.is_some());
        });
    }

    #[test]
    fn rotated_light_dirs_match_direct_trig() {
        let alt = deg2radf(45.0);
        let az = deg2radf(335.0);
        let bearing = deg2radf(37.5);
        let mut dirs = [light_dir(alt, az)];
        let (sin_az, cos_az) = az.sin_cos();
        let mut azimuth_dir = [-sin_az, cos_az];
        rotate_light_dirs(&mut dirs, &mut azimuth_dir, bearing);
        let expected = light_dir(alt, az - bearing);
        for (actual, expected) in dirs[0].into_iter().zip(expected) {
            assert_abs_diff_eq!(actual, expected, epsilon = 1e-6);
        }
        let (sin_rot, cos_rot) = (az - bearing).sin_cos();
        assert_abs_diff_eq!(azimuth_dir[0], -sin_rot, epsilon = 1e-6);
        assert_abs_diff_eq!(azimuth_dir[1], cos_rot, epsilon = 1e-6);
    }

    #[test]
    fn surface_shading_encodes_neighbor_composite_coords_and_flags() {
        let mut shading = HillshadeSurfaceShading::default();
        assert!(shading.composites_neighbors());
        assert_eq!(shading.shader_define(), Some(HILLSHADE_STANDARD_DEFINE));
        shading.props.method = method_to_int(HillshadeMethodType::Basic);
        assert_eq!(shading.shader_define(), None);
        shading.props.method = method_to_int(HillshadeMethodType::Standard);
        let tile = CanonicalTileID::new(4, 2, 3);
        let below_coords = [0.5, 0.25, 0.75, 0.0];
        let above_coords = [0.25, 0.5, 0.125, 0.0];

        shading.set_composite_neighbors(true, true);
        assert_eq!(shading.props.has_below, 1);
        assert_eq!(shading.props.has_above, 1);

        let decode = |below, above| {
            let mut bytes = Vec::new();
            shading.write_tile_block_with_neighbors(&tile, below, above, &mut bytes);
            *bytemuck::from_bytes::<HillshadeTilePropsUBO>(&bytes)
        };

        let none = decode(None, None);
        assert_eq!(none.below_coords, [0.0; 4]);
        assert_eq!(none.above_coords, [0.0; 4]);

        let both = decode(Some(below_coords), Some(above_coords));
        assert_eq!(both.below_coords, below_coords);
        assert_eq!(both.above_coords, above_coords);
    }
}
