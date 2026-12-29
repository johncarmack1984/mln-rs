// A tile's draw, with the quads of the tile's mask, is built again when the
// tile's mask or its DEM's border changes. The tile's value keeps the texture
// of its DEM's heights, which the tile's next value takes while the DEM is the
// same, rewriting only its border where a neighbour backfilled that. The
// heights are decoded on the CPU into half floats, which a GPU filters as
// heights; filtering the DEM's encoded channels instead interpolates bytes,
// which some GPUs round to 8 bits, so the height would jump inside texels where
// a higher byte differs. The tiles are made in the frame's encode, so the
// decode is of whole DEMs only when they're new. The elevation stops
// texture is made anew when the ramp changes, since its size changes with the
// ramp. Where every color of the ramp is opaque and so is the layer, the draws
// draw in the opaque pass.

use std::rc::Rc;

use half::f16;
use half::slice::HalfFloatSliceExt as _;
use mln_engine::draw::projection::{TileTransform, tile_projection_ubo};
use mln_engine::draw::{Draw, Draws, Mesh, MeshDesc, Resources, Texture, Textures, Uniforms, VertexBinding};
use mln_engine::layer::{
    DemContents, DemTiles, EvaluateCx, Evaluation, FrameTile, ImageId, Layer, LayerValues, OnTerrain, PrepareCx,
    RasterLayoutVertex, ShadersCx, TileCx, TileData,
};
use mln_engine::tile::dem::DemUnpack;
use mln_gfx::gpu::TextureFormat;
use mln_gfx::shaders::bindings::TextureSlot;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{TextureFilterType, TextureWrapType};
use mln_gfx::{ColorMode, CullFaceMode, DrawMode};
use mln_style::StyleValue as _;
use mln_style::bitmap::PremultipliedImage;
use mln_style::color::Color;
use mln_style::expression::{EvaluationContext, from_expression_value};
use mln_style::layers::ColorRelief;
use mln_style::property::color_ramp::ColorRampPropertyValue;
use mln_style::size::Size;
use mln_style::types::ResamplingType;

use crate::layers::color_ramp::ColorRampState;
use crate::layers::color_relief::programs;
use crate::layers::color_relief::ubo::{
    ColorReliefEvaluatedPropsUBO, ColorReliefTilePropsUBO, RAMP_MODE_TEXTURE_SEARCH, RAMP_MODE_UBO,
    RAMP_MODE_UNIFORM_TEXTURE, UBO_MAX_STOPS,
};
use crate::layers::quads::{MaskedTileGeometry, TileGeometry};
use crate::layers::{draped_lighting_mix, layer_lighting_mix, opaque_2d};

/// The slots of the programs' textures that the draws bind.
const COLOR_STOPS_SLOT: TextureSlot = programs::COLOR_RELIEF.texture_slot("color_stops");
const ELEVATION_STOPS_SLOT: TextureSlot = programs::COLOR_RELIEF.texture_slot("elevation_stops");
const IMAGE_SLOT: TextureSlot = programs::COLOR_RELIEF.texture_slot("image");

/// What the layer keeps of a tile: the mesh that colors its DEM, with the
/// DEM's properties it was built with and the texture of its heights.
pub(crate) struct ReliefTile {
    mesh: Mesh,
    tile_props: ColorReliefTilePropsUBO,
    dem: DemTexture,
}

/// The texture of the heights of a DEM's current, possibly backfilled,
/// image, with the id of the tile's contents and the generation of the DEM's
/// border it was made at.
struct DemTexture {
    id: ImageId,
    generation: u64,
    texture: Texture,
}

pub(crate) struct RenderColorReliefLayer {
    // Color ramp data
    ramp_mode: u32,
    color_ramp_size: u32,
    ramp_min_elevation: f32,
    ramp_inv_step: f32,
    ramp_opaque: bool,
    color_ramp_changed: bool,
    color_ramp_state: ColorRampState,

    /// Inline stop elevations and premultiplied RGBA colors for mode 0.
    ubo_elevations: [[f32; 4]; 16],
    ubo_colors: [[f32; 4]; UBO_MAX_STOPS],

    /// Elevation values for each stop (RGBA floats, elevation in R), mode 2.
    elevation_stops_data: Vec<f32>,
    /// Premultiplied RGBA colors for each stop, modes 1 and 2.
    color_stops: PremultipliedImage,

    // GPU textures
    elevation_stops_texture: Option<Texture>,
    color_stops_texture: Option<Texture>,

    geometry: MaskedTileGeometry,
}

/// If `elevations` form a strictly ascending uniform grid of at least 2 stops,
/// returns `(min_elevation, inv_step)`.
fn uniform_grid(elevations: &[f32]) -> Option<(f32, f32)> {
    let (&first, &last) = (elevations.first()?, elevations.last()?);
    if elevations.len() < 2 || last <= first {
        return None;
    }
    let step = (last - first) / (elevations.len() - 1) as f32;
    if step <= 0.0 || !step.is_finite() {
        return None;
    }
    let tol = step * 1e-4;
    let uniform = elevations.iter().enumerate().all(|(i, &el)| (el - (first + i as f32 * step)).abs() <= tol);
    uniform.then_some((first, 1.0 / step))
}

impl RenderColorReliefLayer {
    /// Makes the ramps of the layer's `values`.
    fn update_color_ramp(&mut self, values: &LayerValues<ColorRelief>) {
        // Get the color property value, using default if undefined
        let mut color_value = values.transitioning.color_relief_color.value().clone();
        if color_value.is_undefined() {
            color_value = ColorRampPropertyValue::default();
            if color_value.is_undefined() {
                // If even the default is undefined, we can't proceed
                return;
            }
        }

        let mut elevation_stops_vector: Vec<f32> = Vec::new();
        let mut color_stops_vector: Vec<Color> = Vec::new();

        let Some(expr) = color_value.expression() else {
            return;
        };

        if let Some(interpolate) = expr.as_interpolate() {
            let stop_count = interpolate.stop_count();

            elevation_stops_vector.reserve(stop_count);
            color_stops_vector.reserve(stop_count);

            // Extract elevation values from stops
            interpolate.each_stop(|elevation, _output_expr| {
                elevation_stops_vector.push(elevation as f32);
            });

            // Evaluate expression at each elevation to get colors
            for &elevation in &elevation_stops_vector {
                // Create evaluation context with elevation as color ramp
                // parameter
                let context = EvaluationContext::with_color_ramp(None, None, Some(f64::from(elevation)))
                    .with_global_state(self.color_ramp_state.global_state())
                    .with_camera(self.color_ramp_state.camera());

                // Default to transparent black
                let color = match expr.evaluate(&context) {
                    Ok(result) => from_expression_value::<Color>(&result).unwrap_or_default(),
                    Err(_) => Color::default(),
                };

                color_stops_vector.push(color);
            }
        } else {
            // Fallback: Sample the color ramp uniformly
            const NUM_SAMPLES: u32 = 256;
            const MIN_ELEVATION: f32 = -500.0;
            const MAX_ELEVATION: f32 = 9000.0;

            elevation_stops_vector.reserve(NUM_SAMPLES as usize);
            color_stops_vector.reserve(NUM_SAMPLES as usize);

            for i in 0..NUM_SAMPLES {
                let t = i as f32 / (NUM_SAMPLES - 1) as f32;
                let elevation = MIN_ELEVATION + t * (MAX_ELEVATION - MIN_ELEVATION);
                elevation_stops_vector.push(elevation);

                let color = color_value.evaluate_ramp_with_camera(
                    f64::from(elevation),
                    self.color_ramp_state.global_state(),
                    self.color_ramp_state.camera(),
                );
                color_stops_vector.push(color);
            }
        }

        let ramp_size = elevation_stops_vector.len() as u32;
        if ramp_size == 0 {
            return;
        }

        self.color_ramp_size = ramp_size;
        self.ramp_opaque = color_stops_vector.iter().all(|c| c.to_premultiplied()[3] >= 1.0);

        if elevation_stops_vector.len() <= UBO_MAX_STOPS {
            self.ramp_mode = RAMP_MODE_UBO;
            self.ramp_min_elevation = 0.0;
            self.ramp_inv_step = 0.0;
            self.ubo_elevations = [[0.0; 4]; 16];
            self.ubo_colors = [[0.0; 4]; UBO_MAX_STOPS];
            for (i, (&el, color)) in elevation_stops_vector.iter().zip(&color_stops_vector).enumerate() {
                self.ubo_elevations[i / 4][i % 4] = el;
                self.ubo_colors[i] = color.to_premultiplied();
            }
        } else {
            if let Some((min_el, inv_step)) = uniform_grid(&elevation_stops_vector) {
                self.ramp_mode = RAMP_MODE_UNIFORM_TEXTURE;
                self.ramp_min_elevation = min_el;
                self.ramp_inv_step = inv_step;
            } else {
                self.ramp_mode = RAMP_MODE_TEXTURE_SEARCH;
                self.ramp_min_elevation = 0.0;
                self.ramp_inv_step = 0.0;
                self.elevation_stops_data.resize(ramp_size as usize * 4, 0.0);
                for (i, &el) in elevation_stops_vector.iter().enumerate() {
                    self.elevation_stops_data[i * 4] = el;
                    self.elevation_stops_data[i * 4 + 1] = 0.0;
                    self.elevation_stops_data[i * 4 + 2] = 0.0;
                    self.elevation_stops_data[i * 4 + 3] = 1.0;
                }
            }

            let mut color_stops = PremultipliedImage::new(Size::new(ramp_size, 1));
            for (i, color) in color_stops_vector.iter().enumerate() {
                let [r, g, b, a] = color.to_premultiplied();
                color_stops.data[i * 4] = (r * 255.0) as u8;
                color_stops.data[i * 4 + 1] = (g * 255.0) as u8;
                color_stops.data[i * 4 + 2] = (b * 255.0) as u8;
                color_stops.data[i * 4 + 3] = (a * 255.0) as u8;
            }
            self.color_stops = color_stops;
        }

        self.color_ramp_changed = true;
    }

    /// Whether the layer, at `opacity`, covers what is under it: every
    /// color of its ramp, which its draws mix between and clamp to, is
    /// opaque.
    fn draws_opaque(&self, opacity: f32) -> bool {
        opacity >= 1.0 && self.ramp_opaque
    }

    /// Makes the ramps' textures again if the ramps changed since.
    fn update_ramp_textures(&mut self, res: &mut Resources<'_>) {
        if !self.color_ramp_changed {
            return;
        }
        // RGBA32F rather than R32F, which llvmpipe can't sample.
        let nearest = SamplerState {
            filter: TextureFilterType::Nearest,
            wrap_u: TextureWrapType::Clamp,
            wrap_v: TextureWrapType::Clamp,
            ..Default::default()
        };
        if self.ramp_mode == RAMP_MODE_TEXTURE_SEARCH {
            let elevation_stops = res.texture(TextureFormat::Rgba32Float, nearest);
            let data = bytemuck::cast_slice(self.elevation_stops_data.as_slice());
            if let Err(error) = res.write_texture(&elevation_stops, data, mln_gfx::Size::new(self.color_ramp_size, 1)) {
                res.fail(format!("Uploading the elevation stops failed: {error}"));
            }
            self.elevation_stops_texture = Some(elevation_stops);
        } else if self.elevation_stops_texture.is_none() {
            // Modes 0 and 1 don't sample elevation_stops, but the shared shader
            // layout still binds a texture at its slot.
            let placeholder = res.texture(TextureFormat::Rgba32Float, nearest);
            let zero = [0.0f32; 4];
            if let Err(error) = res.write_texture(&placeholder, bytemuck::cast_slice(&zero), mln_gfx::Size::new(1, 1)) {
                res.fail(format!("Uploading the elevation stops placeholder failed: {error}"));
            }
            self.elevation_stops_texture = Some(placeholder);
        }

        let linear = SamplerState {
            filter: TextureFilterType::Linear,
            wrap_u: TextureWrapType::Clamp,
            wrap_v: TextureWrapType::Clamp,
            ..Default::default()
        };
        if self.ramp_mode != RAMP_MODE_UBO {
            let color_stops = Rc::new(self.color_stops.clone());
            match &self.color_stops_texture {
                Some(texture) => {
                    res.set_image(texture, color_stops);
                    res.set_sampler(texture, linear);
                }
                None => self.color_stops_texture = Some(res.image_texture(color_stops, linear)),
            }
        } else if self.color_stops_texture.is_none() {
            let placeholder = Rc::new(PremultipliedImage::new(Size::new(1, 1)));
            self.color_stops_texture = Some(res.image_texture(placeholder, linear));
        }

        self.color_ramp_changed = false;
    }
}

/// The texture of `dem`'s heights: `previous`, if that was made of the same
/// DEM, with its border written again if that changed since, or a new one.
fn dem_texture(previous: Option<DemTexture>, res: &mut Resources<'_>, dem: &DemContents) -> DemTexture {
    let (id, generation) = (dem.id(), dem.generation());
    let (unpack, image) = (DemUnpack::of(dem.dem().encoding), dem.dem().image());
    match previous {
        Some(previous) if previous.id == id => {
            if previous.generation != generation {
                write_border(res, &previous.texture, unpack, image);
            }
            DemTexture { generation, ..previous }
        }
        _ => DemTexture { id, generation, texture: height_texture(res, unpack, image) },
    }
}

/// A texture of the heights of a DEM's `image`, whose texels decode by
/// `unpack`.
fn height_texture(res: &mut Resources<'_>, unpack: DemUnpack, image: &PremultipliedImage) -> Texture {
    let texture = res.texture(TextureFormat::R16Float, SamplerState::default());
    let heights = half_heights(unpack, image.data.as_chunks().0);
    let size = mln_gfx::Size::new(image.size.width, image.size.height);
    if let Err(error) = res.write_texture(&texture, half_bytes(&heights), size) {
        res.fail(format!("Uploading a color relief's heights failed: {error}"));
    }
    texture
}

/// Writes the heights of the border of a DEM's `image`, the texels a
/// neighbour backfills, to `texture`, a [`height_texture`] of the image.
fn write_border(res: &mut Resources<'_>, texture: &Texture, unpack: DemUnpack, image: &PremultipliedImage) {
    for Strip { heights, x, y, size } in border(unpack, image) {
        if let Err(error) = res.write_texture_region(texture, half_bytes(&heights), x, y, size) {
            res.fail(format!("Uploading a color relief's heights failed: {error}"));
        }
    }
}

/// The heights of a region of `size` at `(x, y)` of a DEM, in rows from the
/// top.
struct Strip {
    heights: Vec<f16>,
    x: u32,
    y: u32,
    size: mln_gfx::Size,
}

/// The heights of the border of a DEM's `image`, whose texels decode by
/// `unpack`: its first and last two rows, then the rest of its first and last
/// two columns. Empty for an image too small to have a two-pixel border.
fn border(unpack: DemUnpack, image: &PremultipliedImage) -> Vec<Strip> {
    let (width, height) = (image.size.width, image.size.height);
    let texels = image.data.as_chunks::<4>().0;
    if width < 4 || height < 4 || texels.len() != width as usize * height as usize {
        return Vec::new();
    }
    let rows = |y: u32| Strip {
        heights: half_heights(unpack, &texels[(y * width) as usize..((y + 2) * width) as usize]),
        x: 0,
        y,
        size: mln_gfx::Size::new(width, 2),
    };
    let mut strips = vec![rows(0), rows(height - 2)];
    if height > 4 {
        let columns = |x: u32| {
            let mut column = Vec::with_capacity(2 * (height as usize - 4));
            for y in 2..height - 2 {
                let row = (y * width + x) as usize;
                column.push(texels[row]);
                column.push(texels[row + 1]);
            }
            Strip { heights: half_heights(unpack, &column), x, y: 2, size: mln_gfx::Size::new(2, height - 4) }
        };
        strips.push(columns(0));
        strips.push(columns(width - 2));
    }
    strips
}

/// The heights in meters of `texels`, which decode by `unpack`, as half
/// floats. Heights beyond a half float's range clamp to it.
fn half_heights(unpack: DemUnpack, texels: &[[u8; 4]]) -> Vec<f16> {
    // Converted a chunk at a time, which converts with the CPU's
    // instructions for half floats where it has them.
    const CHUNK: usize = 256;
    let max = f32::from(f16::MAX);
    let mut heights = vec![f16::ZERO; texels.len()];
    let mut chunk = [0.0; CHUNK];
    for (texels, heights) in texels.chunks(CHUNK).zip(heights.chunks_mut(CHUNK)) {
        let chunk = &mut chunk[..texels.len()];
        for (height, &texel) in chunk.iter_mut().zip(texels) {
            *height = unpack.decode(texel).clamp(-max, max);
        }
        heights.convert_from_f32_slice(chunk);
    }
    heights
}

/// The bytes of `heights`, for a texture of them.
fn half_bytes(heights: &[f16]) -> &[u8] {
    bytemuck::cast_slice::<u16, u8>(heights.reinterpret_cast())
}

impl Layer for RenderColorReliefLayer {
    type Style = ColorRelief;
    type Input = DemTiles;
    type Tile = ReliefTile;
    const TERRAIN: OnTerrain = OnTerrain::Drapes;
    const RETAIN_DRAWS: bool = true;

    fn new(values: &LayerValues<ColorRelief>) -> Self {
        let mut layer = RenderColorReliefLayer {
            ramp_mode: RAMP_MODE_UBO,
            color_ramp_size: 0,
            ramp_min_elevation: 0.0,
            ramp_inv_step: 0.0,
            ramp_opaque: false,
            color_ramp_changed: true,
            color_ramp_state: ColorRampState::default(),
            ubo_elevations: [[0.0; 4]; 16],
            ubo_colors: [[0.0; 4]; UBO_MAX_STOPS],
            elevation_stops_data: Vec::new(),
            color_stops: PremultipliedImage::new(Size::new(1, 1)),
            elevation_stops_texture: None,
            color_stops_texture: None,
            geometry: MaskedTileGeometry::new(),
        };

        // Initialize with default color ramp immediately to avoid
        // uninitialized state
        layer.update_color_ramp(values);
        layer
    }

    fn evaluate(&mut self, cx: EvaluateCx<'_, Self>) -> Evaluation {
        // Build the ramp here rather than in transition(), which has no global state.
        let ramp_changed =
            self.color_ramp_state.update(cx.values.transitioning.color_relief_color.value(), cx.parameters);
        if ramp_changed {
            self.update_color_ramp(cx.values);
        }
        let opacity = *cx.evaluated.paint.color_relief_opacity.uniform();
        if opacity <= 0.0 {
            return Evaluation { changed: ramp_changed, ..Evaluation::NONE };
        }
        let evaluation = if self.draws_opaque(opacity) { Evaluation::OPAQUE } else { Evaluation::TRANSLUCENT };
        Evaluation {
            drapes_by_zoom: false,
            lighting_mix: draped_lighting_mix(*cx.evaluated.paint.color_relief_lighting_mix.uniform()),
            changed: ramp_changed,
            ..evaluation
        }
    }

    /// The shader that colors the DEM.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_, Self>) {
        let key = cx.res.shader_key(&programs::COLOR_RELIEF, Uniforms::default(), cx.projection);
        cx.add(key);
    }

    /// The draw that colors a tile's DEM with the ramps, with the DEM's
    /// texture of the tile's previous value where that is of the same DEM;
    /// none for a tile without a DEM to draw, or before the ramps have
    /// textures.
    fn tile(
        &mut self,
        cx: &mut TileCx<'_, '_, Self>,
        tile: FrameTile<'_, RenderColorReliefLayer>,
        dem: TileData<'_, RenderColorReliefLayer>,
        previous: Option<ReliefTile>,
    ) -> Option<ReliefTile> {
        if !dem.has_data() {
            return None;
        }
        let res = &mut cx.res;
        self.update_ramp_textures(res);
        let RenderColorReliefLayer { elevation_stops_texture, color_stops_texture, geometry, .. } = self;

        let color_relief_shader =
            res.shader_key(&programs::COLOR_RELIEF, Uniforms::default(), cx.base.projection_variant);
        let (Some(elevation_stops_texture), Some(color_stops_texture)) =
            (elevation_stops_texture.as_ref(), color_stops_texture.as_ref())
        else {
            return None;
        };

        let tile_id = tile.draw_id();
        let dem_data = dem.dem();
        let tile_props = ColorReliefTilePropsUBO {
            // Use stride (dim + 4) for dimension, as the texture includes a
            // 2-pixel border
            dimension: [dem_data.stride as f32, dem_data.stride as f32],
            pad_tile0: 0.0,
            pad_tile1: 0.0,
        };
        let dem_texture = dem_texture(previous.map(|previous| previous.dem), res, dem);

        let TileGeometry { vertices, vertex_count, indexes, ranges } =
            geometry.of_mask(res, cx.base.projection_variant, &tile_id.canonical, tile.mask());
        let mut draw_textures = Textures::default();
        draw_textures[IMAGE_SLOT] = Some(dem_texture.texture.clone());
        draw_textures[ELEVATION_STOPS_SLOT] = Some(elevation_stops_texture.clone());
        draw_textures[COLOR_STOPS_SLOT] = Some(color_stops_texture.clone());
        let mesh = res.mesh(MeshDesc {
            shader: color_relief_shader,
            color_mode: ColorMode::alpha_blended(),
            cull_face_mode: CullFaceMode::disabled(),
            mode: DrawMode::Triangles(),
            vertices: vec![VertexBinding::of::<RasterLayoutVertex>(&vertices)],
            vertex_count,
            instances: None,
            indexes,
            ranges,
            textures: draw_textures,
        });
        Some(ReliefTile { mesh, tile_props, dem: dem_texture })
    }

    /// Pushes the frame's draws of the layer, one of each of its tiles.
    fn prepare(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderColorReliefLayer>],
        out: &mut Draws,
    ) {
        self.geometry.prepare(cx.base.projection_variant);
        self.update_ramp_textures(&mut cx.res);
        let opacity = *cx.values.evaluated.paint.color_relief_opacity.uniform();
        let (color_mode, draw) = opaque_2d(self.draws_opaque(opacity), 0);
        let RenderColorReliefLayer { elevation_stops_texture, color_stops_texture, .. } = self;

        // Skip rendering if color ramp textures aren't ready
        let (Some(elevation_stops_texture), Some(color_stops_texture)) =
            (elevation_stops_texture.as_ref(), color_stops_texture.as_ref())
        else {
            return;
        };

        let dem_sampler = SamplerState {
            filter: match *cx.values.evaluated.paint.resampling.uniform() {
                ResamplingType::Linear => TextureFilterType::Linear,
                ResamplingType::Nearest => TextureFilterType::Nearest,
            },
            wrap_u: TextureWrapType::Clamp,
            wrap_v: TextureWrapType::Clamp,
            ..Default::default()
        };

        for tile in render_tiles {
            let tile_id = tile.draw_id();
            if !tile.data().is_some_and(DemContents::has_data) {
                cx.tiles.drop_value(&tile.id());
                continue;
            }
            let Some(cached) = cx.tiles.get_mut(&tile.id()) else {
                continue;
            };
            let res = &mut cx.res;
            let dem_texture = &cached.dem.texture;
            res.set_sampler(dem_texture, dem_sampler);
            // The ramps' textures change with the ramps.
            let textures = [
                (IMAGE_SLOT, dem_texture),
                (ELEVATION_STOPS_SLOT, elevation_stops_texture),
                (COLOR_STOPS_SLOT, color_stops_texture),
            ];
            for (slot, texture) in textures {
                cached.mesh.set_texture(res, slot, Some(texture));
            }
            let projection = tile_projection_ubo(&tile_id.to_unwrapped(), cx.frame, TileTransform::NONE);
            cached.mesh.set_color_mode(res, color_mode);
            let draw = Draw { order: cached.mesh.seq(), ..draw };
            out.main().push_at(&cached.mesh, tile_id, &projection, draw, cached.tile_props);
        }

        let props = ColorReliefEvaluatedPropsUBO {
            opacity,
            ramp_mode: self.ramp_mode,
            stop_count: self.color_ramp_size,
            min_elevation: self.ramp_min_elevation,
            inv_step: self.ramp_inv_step,
            lighting_mix: layer_lighting_mix(cx.frame, *cx.values.evaluated.paint.color_relief_lighting_mix.uniform()),
            pad_eval1: 0.0,
            pad_eval2: 0.0,
            elevations: self.ubo_elevations,
            colors: self.ubo_colors,
        };
        out.main().block(&props);
    }
}

#[cfg(test)]
mod tests {
    use mln_style::tileset::RasterEncoding;

    use super::*;

    /// A bordered DEM image 8 texels a side, of distinct heights, whose
    /// two-pixel border texels have `border` for green.
    fn dem_image(border: u8) -> PremultipliedImage {
        let mut image = PremultipliedImage::new(Size::new(8, 8));
        for (i, texel) in image.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (x, y) = (i % 8, i / 8);
            let edge = x < 2 || y < 2 || x >= 6 || y >= 6;
            *texel = [1, if edge { border } else { i as u8 }, (i * 7) as u8, 255];
        }
        image
    }

    #[test]
    fn a_dems_border_holds_every_texel_a_backfill_changes() {
        let unpack = DemUnpack::of(RasterEncoding::Mapbox);
        let backfilled = dem_image(200);
        // The heights before the backfill, with the border's written over
        // them.
        let mut heights = half_heights(unpack, dem_image(10).data.as_chunks().0);
        for Strip { heights: strip, x, y, size } in border(unpack, &backfilled) {
            let texels = (0..size.height).flat_map(|row| (0..size.width).map(move |column| (x + column, y + row)));
            for ((x, y), height) in texels.zip(strip) {
                heights[(y * 8 + x) as usize] = height;
            }
        }
        assert_eq!(heights, half_heights(unpack, backfilled.data.as_chunks().0));
    }

    #[test]
    fn uniform_grid_detects_evenly_spaced_elevations() {
        let fallback: Vec<f32> = (0..256).map(|i| -500.0 + (i as f32 / 255.0) * 9500.0).collect();
        let (min_el, inv_step) = uniform_grid(&fallback).expect("fallback ramp is uniform");
        assert_eq!(min_el, -500.0);
        assert!((inv_step - 255.0 / 9500.0).abs() < 1e-6);

        assert_eq!(uniform_grid(&[0.0, 100.0, 500.0]), None);
        assert_eq!(uniform_grid(&[100.0]), None);
        assert_eq!(uniform_grid(&[100.0, 100.0]), None);
    }
}
