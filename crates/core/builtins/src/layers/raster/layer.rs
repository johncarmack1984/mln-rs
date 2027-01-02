// A tile's draw, with the quads of the tile's mask, stays until the tile's
// mask, or an image source's mesh, changes, and is then built again. The
// tile's value keeps the texture of its image, in the context's store, which
// the tile's next value takes while the image is the same. A raster tile's
// texture has mips whatever the layer's resampling, which only a linear
// sampler reads, so that a change of resampling keeps it. An image source's
// has none: its render tests expect the sharpness of its full-size texels,
// which mips blur. While a tile fades with its parent's image, its value
// also keeps a draw of the same geometry that binds that image as the
// second. A texture keeps whether every texel of its image is opaque, which
// lets a draw of it at full opacity draw in the opaque pass.

use std::time::Duration;

use mln_engine::draw::projection::{TileMatrix, TileTransform, tile_projection_ubo};
use mln_engine::draw::{
    Composite, Draws, Group, LayerFrame, Mesh, MeshDesc, Resources, Texture, Textures, Uniforms, VertexBinding,
};
use mln_engine::layer::{
    EvaluateCx, EvaluatedLayer, Evaluation, FrameTile, ImageId, ImageQuad, Layer, LayerValues, OnTerrain, PrepareCx,
    RasterLayoutVertex, RasterTile, RasterTiles, ShadersCx, TileCx, TileData, TileFade,
};
use mln_engine::tile::{OverscaledTileID, UnwrappedTileID};
use mln_gfx::gpu::ShaderKey;
use mln_gfx::shaders::bindings::TextureSlot;
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::texture2d::SamplerState;
use mln_gfx::types::{TextureFilterType, TextureWrapType};
use mln_gfx::{ColorMode, CullFaceMode, DrawMode};
use mln_style::hash::HashMap;
use mln_style::layers::{Raster, RasterPaint};
use mln_style::types::{RasterResamplingType, ResamplingType};

use crate::layers::quads::{MaskedTileGeometry, TileGeometry};
use crate::layers::raster::programs;
use crate::layers::raster::ubo::{RasterDrawableUBO, RasterEvaluatedPropsUBO};
use crate::layers::{draped_lighting_mix, layer_lighting_mix, opaque_2d, opaque_image};

/// The slots of the programs' textures that the draws bind.
const IMAGE0_SLOT: TextureSlot = programs::RASTER.texture_slot("image0");
const IMAGE1_SLOT: TextureSlot = programs::RASTER.texture_slot("image1");

/// The most samples that the layer's linear sampler takes along a pixel's
/// footprint, as many as most devices allow.
const MAX_ANISOTROPY: u8 = 16;

pub(crate) struct RenderRasterLayer {
    geometry: MaskedTileGeometry,
    /// The textures of the images that the frame's tiles fade with, of
    /// parents that the layer doesn't draw, by image.
    parent_textures: HashMap<ImageId, ImageTexture>,
}

/// The texture of an image, and whether every texel of the image is opaque.
#[derive(Clone)]
struct ImageTexture {
    texture: Texture,
    opaque: bool,
}

/// What the layer keeps of a tile: the draw of its image, and the image's
/// texture, with the image's id and whether the texture has mips.
pub(crate) struct ImageDraw {
    mesh: Mesh,
    image: ImageId,
    texture: ImageTexture,
    mipmapped: bool,
    /// The draw's program and geometry, which the draw that fades with a
    /// parent's image draws too.
    shader: ShaderKey,
    geometry: TileGeometry,
    /// While the tile fades with a parent's image, the draw that blends with
    /// it, with the image's id and whether that image is opaque.
    faded: Option<(ImageId, bool, Mesh)>,
}

impl RenderRasterLayer {
    /// The texture of `data`'s image, with mips if `mipmapped`, and with
    /// `sampler`: `previous`'s, if that is of the same image, or a new one.
    fn texture(
        previous: Option<ImageDraw>,
        sampler: SamplerState,
        mipmapped: bool,
        res: &mut Resources<'_>,
        data: RasterTile<'_>,
    ) -> Option<ImageTexture> {
        // Shared source-owned GPU textures (dynamic image sources and video
        // sources) carry no per-layer upload cost, so always read the current
        // handle in case a resolution change replaced it.
        match data.content()? {
            mln_engine::layer::RasterTileContent::Texture(shared) => {
                Some(ImageTexture { texture: shared.clone(), opaque: false })
            }
            mln_engine::layer::RasterTileContent::Image(image) => match previous {
                Some(previous) if previous.image == data.id() => Some(previous.texture),
                _ => {
                    // Browser `ImageBitmap` tiles keep their pixels off the CPU,
                    // so we can't verify every alpha byte without a readback and
                    // treat them as translucent.
                    let opaque = image.pixels().is_some_and(opaque_image);
                    let texture = res.raster_texture(image, sampler, mipmapped);
                    Some(ImageTexture { texture, opaque })
                }
            },
        }
    }

    /// How the draws of the layer of `values` composite onto the frame: as
    /// one surface, for a `raster-layer-blend` other than `normal`.
    fn composite(values: &EvaluatedLayer) -> Option<Composite> {
        Composite::of(1.0, RasterPaint::new(&values.paint).raster_layer_blend())
    }

    /// Whether the layer of `values` draws opaque images opaque: at full
    /// opacity, straight onto the frame rather than through a layer
    /// composite, which a layer draws only in the translucent pass.
    fn draws_opaque(values: &EvaluatedLayer) -> bool {
        RasterPaint::new(&values.paint).raster_opacity() >= 1.0 && Self::composite(values).is_none()
    }

    /// Whether any color adjustment property of `values` differs from
    /// identity.
    fn color_adjusted(values: &EvaluatedLayer) -> bool {
        let paint = RasterPaint::new(&values.paint);
        paint.raster_hue_rotate() != 0.0
            || paint.raster_saturation() != 0.0
            || paint.raster_contrast() != 0.0
            || paint.raster_brightness_min() != 0.0
            || paint.raster_brightness_max() != 1.0
    }

    /// The sampler of the layer's tile textures for the evaluated
    /// properties of `values`, of textures with mips if `mipmapped`. A
    /// linear one reads their mips, anisotropically, so that a tile seen at a
    /// pitch, or smaller than its texture, doesn't alias. A nearest one reads
    /// their first level only, as a sampler's one filter is its minifying
    /// one too.
    fn sampler_state(values: &LayerValues, mipmapped: bool) -> SamplerState {
        let evaluated = RasterPaint::new(&values.evaluated.paint);
        // Either property asking for Nearest draws Nearest.
        let nearest = evaluated.raster_resampling() == RasterResamplingType::Nearest
            || evaluated.resampling() == ResamplingType::Nearest;
        SamplerState {
            filter: if nearest { TextureFilterType::Nearest } else { TextureFilterType::Linear },
            wrap_u: TextureWrapType::Clamp,
            wrap_v: TextureWrapType::Clamp,
            max_anisotropy: MAX_ANISOTROPY,
            mipmapped: mipmapped && !nearest,
            compare: None,
        }
    }
}

impl RenderRasterLayer {
    /// The block and the projection of a draw of `tile_id`, which fades as
    /// `fade` says.
    fn uniforms(tile_id: &UnwrappedTileID, fade: Fade, frame: &LayerFrame<'_>) -> (RasterDrawableUBO, ProjectionUBO) {
        let projection = tile_projection_ubo(
            tile_id,
            frame,
            TileTransform {
                matrix: if frame.camera_moving { TileMatrix::Main } else { TileMatrix::PixelAligned },
                ..TileTransform::NONE
            },
        );
        let drawable = RasterDrawableUBO {
            tl_parent: fade.tl_parent,
            scale_parent: fade.scale_parent,
            fade_t: fade.fade_t,
            fade_opacity: fade.opacity,
            ..Default::default()
        };
        (drawable, projection)
    }

    /// The texture of `image`, the image of the tile `parent` that a tile
    /// fades with: the layer's own of the tile, if it keeps one of the
    /// image, or one it keeps for the frame's fades.
    fn parent_texture(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        parent: OverscaledTileID,
        image: RasterTile<'_>,
    ) -> Option<ImageTexture> {
        if let Some(kept) = cx.tiles.get_mut(&parent).filter(|kept| kept.image == image.id()) {
            return Some(kept.texture.clone());
        }
        let mipmapped = matches!(image, RasterTile::Tile(_));
        let sampler = Self::sampler_state(cx.values, mipmapped);
        let texture = if let Some(existing) = self.parent_textures.get(&image.id()) {
            existing.clone()
        } else {
            let created = Self::texture(None, sampler, mipmapped, &mut cx.res, image)?;
            self.parent_textures.insert(image.id(), created.clone());
            created
        };
        Some(texture)
    }

    /// Gives the frame's draws of the layer of `values`, in `group`, what
    /// they share: how they composite, and their block, which puts their
    /// vertices on `quad`.
    fn share_frame_draws(values: &LayerValues, frame: &LayerFrame<'_>, group: &mut Group, quad: &ImageQuad) {
        let composite = Self::composite(&values.evaluated);
        let evaluated = RasterPaint::new(&values.evaluated.paint);
        let props = RasterEvaluatedPropsUBO {
            spin_weights: spin_weights(evaluated.raster_hue_rotate()),
            opacity: evaluated.raster_opacity(),
            brightness_low: evaluated.raster_brightness_min(),
            brightness_high: evaluated.raster_brightness_max(),
            saturation_factor: saturation_factor(evaluated.raster_saturation()),
            contrast_factor: contrast_factor(evaluated.raster_contrast()),
            lighting_mix: layer_lighting_mix(frame, evaluated.raster_lighting_mix()),
            pad2: 0.0,
            pad3: 0.0,
            coords_top: quad.coords_top,
            coords_bottom: quad.coords_bottom,
            image_warp: quad.warp,
        };
        group.composite(composite);
        group.block(&props);
    }
}

/// Pushes the frame's draw of the tile `tile_id` with `mesh`, a draw the
/// layer keeps of it, which fades as `fade` says and draws `opaque` or not
/// ([`opaque_2d`]), into `group`.
fn raster_draw(
    res: &mut Resources<'_>,
    mesh: &Mesh,
    opaque: bool,
    tile_id: OverscaledTileID,
    fade: Fade,
    frame: &LayerFrame<'_>,
    group: &mut Group,
) {
    let (color_mode, draw) = opaque_2d(opaque, mesh.seq());
    mesh.set_color_mode(res, color_mode);
    let (drawable, projection) = RenderRasterLayer::uniforms(&tile_id.to_unwrapped(), fade, frame);
    group.push_at(mesh, tile_id, &projection, draw, drawable);
}

/// How a draw of a tile fades: how much of its parent's image it shows,
/// where the tile is in the parent's texture, and its opacity.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fade {
    fade_t: f32,
    tl_parent: [f32; 2],
    scale_parent: f32,
    opacity: f32,
}

impl Fade {
    /// A draw that shows only its tile's image.
    const NONE: Fade = Fade { fade_t: 0.0, tl_parent: [0.0, 0.0], scale_parent: 1.0, opacity: 1.0 };

    /// The fade of `tile` that shows `shown` of it: blended with `parent`'s
    /// image, or as its opacity without a parent.
    fn new(tile: &OverscaledTileID, parent: Option<&OverscaledTileID>, shown: f32) -> Fade {
        let Some(parent) = parent else {
            return Fade { opacity: shown, ..Fade::NONE };
        };
        let (tile, parent) = (&tile.canonical, &parent.canonical);
        let levels = u32::from(tile.z.saturating_sub(parent.z));
        let scale = 0.5f32.powi(levels as i32);
        let corner = |at: u32, parent_at: u32| at.saturating_sub(parent_at << levels) as f32 * scale;
        Fade {
            fade_t: 1.0 - shown,
            tl_parent: [corner(tile.x, parent.x), corner(tile.y, parent.y)],
            scale_parent: scale,
            opacity: 1.0,
        }
    }
}

fn spin_weights(spin: f32) -> [f32; 4] {
    let spin = mln_style::math::deg2radf(spin);
    let s = spin.sin();
    let c = spin.cos();
    let sqrt3 = 3.0f32.sqrt();
    [(2.0 * c + 1.0) / 3.0, (-sqrt3 * s - c + 1.0) / 3.0, (sqrt3 * s - c + 1.0) / 3.0, 0.0]
}

fn saturation_factor(saturation: f32) -> f32 {
    if saturation > 0.0 { 1.0 - 1.0 / (1.001 - saturation) } else { -saturation }
}

fn contrast_factor(contrast: f32) -> f32 {
    if contrast > 0.0 { 1.0 / (1.0 - contrast) } else { 1.0 + contrast }
}

/// The mesh of a raster draw of `geometry` with `shader`, which binds
/// `texture` as its first image and optionally `parent`, the image it fades
/// with, as its second. It blends until a frame's draw of it says otherwise
/// ([`raster_draw`]).
fn new_mesh(
    res: &mut Resources<'_>,
    shader: &ShaderKey,
    geometry: &TileGeometry,
    texture: &Texture,
    parent: Option<&Texture>,
) -> Mesh {
    let mut textures = Textures::default();
    textures[IMAGE0_SLOT] = Some(texture.clone());
    if let Some(parent) = parent {
        textures[IMAGE1_SLOT] = Some(parent.clone());
    }
    let TileGeometry { vertices, vertex_count, indexes, ranges } = geometry.clone();
    res.mesh(MeshDesc {
        shader: shader.clone(),
        color_mode: ColorMode::alpha_blended(),
        cull_face_mode: CullFaceMode::disabled(),
        mode: DrawMode::Triangles(),
        vertices: vec![VertexBinding::of::<RasterLayoutVertex>(&vertices)],
        vertex_count,
        instances: None,
        indexes,
        ranges,
        textures,
    })
}

impl Layer for RenderRasterLayer {
    type Style = Raster;
    type Input = RasterTiles;
    type Tile = ImageDraw;
    const TERRAIN: OnTerrain = OnTerrain::Drapes;
    const RETAIN_DRAWS: bool = true;
    const CHECKS_KEEPS: bool = false;

    fn wants_update(&self, _values: &LayerValues) -> bool {
        false
    }

    fn new(_values: &LayerValues) -> Self {
        RenderRasterLayer { geometry: MaskedTileGeometry::new(), parent_textures: HashMap::default() }
    }

    fn tile_fade(values: &EvaluatedLayer) -> Duration {
        let milliseconds = f64::from(RasterPaint::new(&values.paint).raster_fade_duration().max(0.0));
        Duration::try_from_secs_f64(milliseconds / 1000.0).unwrap_or(Duration::MAX)
    }

    /// The layer may draw in the opaque pass where it draws opaque images
    /// opaque ([`draws_opaque`](Self::draws_opaque)): each draw of an image
    /// with a transparent texel still blends in the translucent pass.
    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        let evaluated = &*cx.evaluated;
        if RasterPaint::new(&evaluated.paint).raster_opacity() <= 0.0 {
            return Evaluation::NONE;
        }
        let evaluation = if Self::draws_opaque(evaluated) { Evaluation::OPAQUE } else { Evaluation::TRANSLUCENT };
        Evaluation {
            drapes_by_zoom: false,
            lighting_mix: draped_lighting_mix(RasterPaint::new(&evaluated.paint).raster_lighting_mix()),
            ..evaluation
        }
    }

    /// The images' shader.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_>) {
        let mut key = cx.res.shader_key(&programs::RASTER, Uniforms::default(), cx.projection);
        if Self::color_adjusted(&cx.values.evaluated) {
            key = key.with_define(programs::RASTER_COLOR_ADJUST);
        }
        if !Self::tile_fade(&cx.values.evaluated).is_zero() {
            cx.add(key.clone().with_define(programs::RASTER_FADE));
        }
        cx.add(key);
        if Self::composite(&cx.values.evaluated).is_some() {
            cx.add_composite();
        }
    }

    /// The draw of a tile's image, with the texture of the tile's previous
    /// value where that is of the same image; none for an image source's
    /// image that has no mesh yet.
    fn tile(
        &mut self,
        cx: &mut TileCx<'_, '_>,
        tile: FrameTile<'_, RenderRasterLayer>,
        data: TileData<'_, RenderRasterLayer>,
        previous: Option<ImageDraw>,
    ) -> Option<ImageDraw> {
        let mipmapped = matches!(data, RasterTile::Tile(_));
        let sampler = Self::sampler_state(cx.values, mipmapped);
        let color_adjusted = Self::color_adjusted(&cx.values.evaluated);
        let res = &mut cx.res;
        let mut raster_shader = res.shader_key(&programs::RASTER, Uniforms::default(), cx.base.projection_variant);
        if color_adjusted {
            raster_shader = raster_shader.with_define(programs::RASTER_COLOR_ADJUST);
        }
        let tile_id = tile.draw_id();
        let draw_geometry = match data {
            // An image source's image draws on its mesh, once it has one.
            RasterTile::Image(image) => {
                let mesh = image.mesh()?;
                TileGeometry {
                    vertices: mesh.vertices.clone(),
                    vertex_count: mesh.vertices.count(),
                    indexes: mesh.indexes.clone(),
                    ranges: vec![mesh.range],
                }
            }
            RasterTile::Tile(_) => {
                self.geometry.of_mask(res, cx.base.projection_variant, &tile_id.canonical, tile.mask())
            }
        };
        let texture = Self::texture(previous, sampler, mipmapped, res, data)?;
        let mesh = new_mesh(res, &raster_shader, &draw_geometry, &texture.texture, None);
        mesh.set_sampler(res, IMAGE0_SLOT, Some(sampler));
        Some(ImageDraw {
            mesh,
            image: data.id(),
            texture,
            mipmapped,
            shader: raster_shader,
            geometry: draw_geometry,
            faded: None,
        })
    }

    /// Pushes the frame's draws of the layer, one of each of its tiles,
    /// which put the tiles' vertices on their source's quad.
    fn prepare(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        render_tiles: &[FrameTile<'_, RenderRasterLayer>],
        out: &mut Draws,
    ) {
        self.geometry.prepare(cx.base.projection_variant);
        let duration = Self::tile_fade(&cx.values.evaluated);
        let draws_opaque = Self::draws_opaque(&cx.values.evaluated);
        let color_adjusted = Self::color_adjusted(&cx.values.evaluated);
        let mut parent_images = Vec::new();
        for tile in render_tiles {
            let fade = tile.fade();
            let parent = fade.and_then(TileFade::parent).and_then(|(id, data)| {
                let texture = self.parent_texture(cx, id, data)?;
                parent_images.push(data.id());
                Some((id, data.id(), texture))
            });
            let Some(kept) = cx.tiles.get_mut(&tile.id()) else {
                continue;
            };
            let sampler = Self::sampler_state(cx.values, kept.mipmapped);
            kept.mesh.set_sampler(&mut cx.res, IMAGE0_SLOT, Some(sampler));
            kept.mesh.set_shader_define(&mut cx.res, programs::RASTER_COLOR_ADJUST, color_adjusted);
            let fade = fade.map_or(Fade::NONE, |fade| {
                Fade::new(&tile.id(), parent.as_ref().map(|(id, ..)| id), fade.shown(duration))
            });
            // The draw covers what is under it where each image it shows is
            // opaque, and it shows them at full opacity.
            let opaque = draws_opaque && kept.texture.opaque && fade.opacity >= 1.0;
            let (mesh, opaque) = match parent {
                Some((_, image, texture)) if fade.fade_t > 0.0 => {
                    if kept.faded.as_ref().is_some_and(|(faded, ..)| *faded != image) {
                        kept.faded = None;
                    }
                    let res = &mut cx.res;
                    let (shader, geometry, own) = (&kept.shader, &kept.geometry, &kept.texture.texture);
                    let (_, parent_opaque, mesh) = kept.faded.get_or_insert_with(|| {
                        let mut faded_shader = shader.clone().with_define(programs::RASTER_FADE);
                        faded_shader.set_define(programs::RASTER_COLOR_ADJUST, color_adjusted);
                        (image, texture.opaque, new_mesh(res, &faded_shader, geometry, own, Some(&texture.texture)))
                    });
                    mesh.set_shader_define(res, programs::RASTER_COLOR_ADJUST, color_adjusted);
                    mesh.set_sampler(res, IMAGE0_SLOT, Some(sampler));
                    mesh.set_sampler(res, IMAGE1_SLOT, Some(sampler));
                    (&*mesh, opaque && *parent_opaque)
                }
                _ => {
                    kept.faded = None;
                    (&kept.mesh, opaque)
                }
            };
            raster_draw(&mut cx.res, mesh, opaque, tile.draw_id(), fade, cx.frame, out.main());
        }
        self.parent_textures.retain(|image, _| parent_images.contains(image));

        let quad = render_tiles.iter().find_map(|tile| tile.data()).map_or(ImageQuad::TILE, RasterTile::quad);
        Self::share_frame_draws(cx.values, cx.frame, out.main(), &quad);
    }
}
