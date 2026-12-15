use std::sync::Arc;

use mln_engine::draw::globe::tile_mesh;
use mln_engine::draw::projection::{TileTransform, tile_projection_ubo};
use mln_engine::draw::{
    Depth, Draw, DrawRange, Draws, LayerFrame, Mesh, MeshDesc, Pass, Passes, PatternLease, Resources, SubLayer,
    Textures, Uniforms,
};
use mln_engine::layer::{
    EvaluateCx, Evaluation, FrameTile, Layer, LayerValues, NoTiles, OnTerrain, PrepareCx, ShadersCx, UpdateCx,
};
use mln_engine::tile::OverscaledTileID;
use mln_engine::tile_store::tile_cover::{TileCoverParameters, tile_cover};
use mln_gfx::gpu::ShaderKey;
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::Program;
use mln_gfx::{ColorMode, CullFaceMode, DepthMaskType, DrawMode};
use mln_style::image::StyleImage;
use mln_style::layers::Background;
use mln_style::range::Range;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;

use crate::layers::background::programs;
use crate::layers::background::ubo::{
    BackgroundDrawableUBO, BackgroundPatternDrawableUBO, BackgroundPatternPropsUBO, BackgroundPropsUBO,
};
use crate::layers::pattern::pattern_pixel_coord;
use crate::layers::quads::{QUAD_RANGE, positions, quad_triangle_indices, tile_vertices};

/// What the layer keeps of a tile: its mesh, and the passes it was built
/// for and whether with a pattern.
pub(crate) struct BackgroundTile {
    mesh: Mesh,
    built_for: (Passes, bool),
}

/// The block of a tile's draw, of the program with or without a pattern.
enum DrawableBlock {
    Plain(BackgroundDrawableUBO),
    Pattern(BackgroundPatternDrawableUBO),
}

/// The active `background-pattern` crossfade pair leased from the shared atlas.
struct BackgroundPatterns {
    from: Arc<StyleImage>,
    to: Arc<StyleImage>,
    lease: PatternLease,
}

pub(crate) struct RenderBackgroundLayer {
    /// The patterns of `background-pattern`, packed onto one shared atlas page.
    patterns: Option<BackgroundPatterns>,
}

impl RenderBackgroundLayer {
    /// The passes a tile's draw draws in with the layer's `values`, and
    /// whether it draws a pattern: whenever `background-pattern` is set,
    /// even to a name that no image has, which draws nothing.
    fn built_for(values: &LayerValues<Background>) -> (Passes, bool) {
        let layer = &*values.evaluated;
        let has_pattern = !values.transitioning.background_pattern.is_undefined();
        (layer.render_passes, has_pattern)
    }

    /// The mesh of the draw of the tile `tile_id`, with `shader` and
    /// `color_mode`, in the projection `variant`.
    fn build_tile(
        res: &mut Resources<'_>,
        tile_id: &OverscaledTileID,
        shader: ShaderKey,
        color_mode: ColorMode,
        variant: ProjectionVariant,
    ) -> Mesh {
        let (vertices, indexes, range) = if variant == ProjectionVariant::Globe {
            // The background is not depth tested, so it needs no tile border.
            let mesh = tile_mesh(&tile_id.canonical, false, SubdivisionGranularitySetting::globe().tile);
            let indexes = mesh.triangles.into_flattened();
            let range = DrawRange::indexes(indexes.len());
            (mesh.vertices, indexes, range)
        } else {
            (tile_vertices(), quad_triangle_indices(), QUAD_RANGE)
        };
        let buffer = res.vertices(&vertices);
        let indexes = res.indexes(&indexes);
        res.mesh(MeshDesc {
            shader,
            color_mode,
            cull_face_mode: CullFaceMode::disabled(),
            mode: DrawMode::Triangles(),
            vertices: vec![positions(&buffer)],
            vertex_count: vertices.len(),
            instances: None,
            indexes,
            ranges: vec![range],
            textures: Textures::default(),
        })
    }

    /// The block of the draw of `tile_id`, and its projection.
    fn uniforms(tile_id: &OverscaledTileID, pattern: bool, frame: &LayerFrame<'_>) -> (DrawableBlock, ProjectionUBO) {
        let tile_id = tile_id.to_unwrapped();
        let projection = tile_projection_ubo(&tile_id, frame, TileTransform::NONE);
        let matrix = projection.fallback_matrix;
        let draw_ubo = if pattern {
            let state = frame.view;
            let int_zoom = state.integer_zoom();
            let (pixel_coord_upper, pixel_coord_lower) = pattern_pixel_coord(&tile_id, int_zoom);
            let pix_to_tile = tile_id.pixels_to_tile_units(1.0, f32::from(int_zoom));
            DrawableBlock::Pattern(BackgroundPatternDrawableUBO {
                matrix,
                pixel_coord_upper,
                pixel_coord_lower,
                tile_units_to_pixels: if pix_to_tile == 0.0 { 0.0 } else { 1.0 / pix_to_tile },
                pad1: 0.0,
                pad2: 0.0,
                pad3: 0.0,
            })
        } else {
            DrawableBlock::Plain(BackgroundDrawableUBO { matrix })
        };
        (draw_ubo, projection)
    }
}

/// The program of a layer with a pattern if `has_pattern`.
fn background_program(has_pattern: bool) -> &'static Program {
    if has_pattern { &programs::BACKGROUND_PATTERN } else { &programs::BACKGROUND }
}

impl Layer for RenderBackgroundLayer {
    type Style = Background;
    type Input = NoTiles;
    const RETAIN_DRAWS: bool = true;
    fn crossfades(values: &LayerValues<Background>) -> bool {
        !values.transitioning.background_pattern.is_undefined()
            || values.transitioning.background_pattern.has_transition()
    }
    type Tile = BackgroundTile;
    const TERRAIN: OnTerrain = OnTerrain::Drapes;
    const PICKS_TILES: bool = true;

    fn new(_values: &LayerValues<Background>) -> Self {
        RenderBackgroundLayer { patterns: None }
    }

    /// Keeps a tile's draw built for the passes and pattern the layer draws
    /// with `values`.
    fn keeps(&self, values: &LayerValues<Background>, tile: &BackgroundTile) -> bool {
        tile.built_for == Self::built_for(values)
    }

    /// The shader of the color, or of the pattern.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_, Self>) {
        let (_, has_pattern) = Self::built_for(cx.values);
        let key = cx.res.shader_key(background_program(has_pattern), Uniforms::default(), cx.projection);
        cx.add(key);
    }

    /// Pushes the frame's draws of the layer, one of each tile it picked:
    /// the tiles that cover the view, or a drape's tile. It builds the mesh
    /// of a tile it keeps none of.
    fn prepare(
        &mut self,
        cx: &mut PrepareCx<'_, '_, Self>,
        _tiles: &[FrameTile<'_, RenderBackgroundLayer>],
        out: &mut Draws,
    ) {
        let RenderBackgroundLayer { patterns } = self;
        let built_for = Self::built_for(cx.values);
        let (draw_passes, has_pattern) = built_for;
        let layer = &*cx.values.evaluated;
        let evaluated = &layer.paint;

        let faded = evaluated.background_pattern.faded();
        let resolved_pattern = if has_pattern {
            let Some(cached) = patterns.as_ref() else {
                // The pattern isn't valid: the layer draws nothing.
                return;
            };
            let (Some(from), Some(to), Some(texture)) = (
                cached.lease.position(faded.from.id()),
                cached.lease.position(faded.to.id()),
                cx.pattern_texture(&cached.lease),
            ) else {
                return;
            };
            Some((from, to, texture, cached.lease.pixel_size()))
        } else {
            None
        };

        let PrepareCx { base, tiles, picked, res, frame, .. } = cx;
        let shader = res.shader_key(background_program(has_pattern), Uniforms::default(), base.projection_variant);
        let pattern_texture = resolved_pattern.as_ref().map(|(_, _, texture, _)| texture);

        let variant = base.projection_variant;
        let color_mode = if draw_passes == Passes::only(Pass::Translucent) {
            ColorMode::alpha_blended()
        } else {
            ColorMode::unblended()
        };
        for &tile_id in *picked {
            let Some(entry) = tiles.entry(&tile_id) else { continue };
            let cached = entry.value.get_or_insert_with(|| BackgroundTile {
                mesh: Self::build_tile(res, &tile_id, shader.clone(), color_mode, variant),
                built_for,
            });
            if pattern_texture.is_some() {
                cached.mesh.set_texture(
                    res,
                    const { programs::BACKGROUND_PATTERN.texture_slot("image") },
                    pattern_texture,
                );
            }
            let draw = Draw {
                order: cached.mesh.seq(),
                opaque: draw_passes.contains(Pass::Opaque),
                depth: Depth::Layer { sub_layer: SubLayer::L0, mask: DepthMaskType::ReadWrite },
                ..Draw::DEFAULT
            };
            let group = out.main();
            match Self::uniforms(&tile_id, has_pattern, frame) {
                (DrawableBlock::Plain(block), projection) => {
                    group.push_at(&cached.mesh, tile_id, &projection, draw, block);
                }
                (DrawableBlock::Pattern(block), projection) => {
                    group.push_at(&cached.mesh, tile_id, &projection, draw, block);
                }
            }
        }

        let opacity = *evaluated.background_opacity.uniform();
        let group = out.main();
        if let Some((from, to, _, texsize)) = resolved_pattern {
            let crossfade = &layer.crossfade;
            let props = BackgroundPatternPropsUBO {
                pattern_tl_a: from.tl().map(f32::from),
                pattern_br_a: from.br().map(f32::from),
                pattern_tl_b: to.tl().map(f32::from),
                pattern_br_b: to.br().map(f32::from),
                pattern_size_a: from.display_size(),
                pattern_size_b: to.display_size(),
                scale_a: crossfade.from_scale,
                scale_b: crossfade.to_scale,
                mix: crossfade.t,
                opacity,
                texsize: [texsize.width as f32, texsize.height as f32],
                pad1: 0.0,
                pad2: 0.0,
            };
            group.block(&props);
        } else {
            let props = BackgroundPropsUBO {
                color: evaluated.background_color.uniform().to_premultiplied(),
                opacity,
                pad1: 0.0,
                pad2: 0.0,
                pad3: 0.0,
            };
            group.block(&props);
        }
    }

    /// Draws nothing where the layer is transparent, and in the opaque pass
    /// too where it is opaque, for the layers below the frame's opaque pass
    /// cutoff. Without a pattern and where it shows, it is one solid color.
    fn evaluate(&mut self, cx: EvaluateCx<'_, Self>) -> Evaluation {
        let evaluated = &cx.evaluated.paint;
        let opacity = *evaluated.background_opacity.uniform();
        let color = *evaluated.background_color.uniform();
        let pattern = !cx.values.transitioning.background_pattern.is_undefined();
        let evaluation = if opacity == 0.0 {
            Evaluation::NONE
        } else if pattern || opacity < 1.0 || color.alpha() < 1.0 {
            Evaluation::TRANSLUCENT
        } else {
            Evaluation::OPAQUE
        };
        let solid = (!pattern && opacity > 0.0).then(|| color * opacity);
        Evaluation { solid, drapes_by_zoom: opacity > 0.0 && pattern, ..evaluation }
    }

    /// Picks the tiles that cover the view, which the layer draws, having no
    /// source, and packs its patterns, again those whose images the style
    /// replaced.
    fn update(&mut self, mut cx: UpdateCx<'_, '_, Self>, _tiles: &[FrameTile<'_, RenderBackgroundLayer>]) {
        let (state, update_parameters) = (cx.parameters.view, cx.parameters.update_parameters);
        let zoom = state.integer_zoom();
        let tiles = tile_cover(
            &TileCoverParameters {
                view: state,
                zoom_tolerance: update_parameters.tile_lod_zoom_tolerance,
                requested_zoom: None,
                round_zoom: false,
                max_content_elevation: 0.0,
                // A background tile fills only itself.
                content_overflows: false,
            },
            zoom,
            Range::new(0u8, zoom),
            None,
        );
        cx.pick_tiles(tiles);

        let evaluated = &cx.values.evaluated.paint;
        let faded = evaluated.background_pattern.faded();
        let next_images = (!faded.to.is_empty()).then(|| {
            let from = cx.parameters.images.image(faded.from.id())?;
            let to = cx.parameters.images.image(faded.to.id())?;
            Some((Arc::clone(from), Arc::clone(to)))
        });
        match next_images.flatten() {
            Some((from, to)) => {
                let unchanged = self
                    .patterns
                    .as_ref()
                    .is_some_and(|cached| Arc::ptr_eq(&cached.from, &from) && Arc::ptr_eq(&cached.to, &to));
                if !unchanged {
                    // Drop the old lease first so its bins can be reused by `pack_patterns`.
                    let had_old = self.patterns.take().is_some();
                    if let Some(lease) = cx.pack_patterns(&[Arc::clone(&from), Arc::clone(&to)]) {
                        self.patterns = Some(BackgroundPatterns { from, to, lease });
                    } else if had_old {
                        cx.mark_draws_dirty();
                    }
                }
            }
            None => {
                if self.patterns.take().is_some() {
                    cx.mark_draws_dirty();
                }
            }
        }
    }
}
