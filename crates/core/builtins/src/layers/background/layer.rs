use std::sync::Arc;

use mln_engine::draw::globe::tile_mesh;
use mln_engine::draw::projection::{TileTransform, tile_projection_ubo};
use mln_engine::draw::{
    Depth, Draw, DrawRange, Draws, IndexBuffer, LayerFrame, Mesh, MeshDesc, Pass, Passes, PatternLease, Resources,
    SubLayer, Textures, Uniforms, VertexBuffer,
};
use mln_engine::layer::{
    EvaluateCx, Evaluation, FrameTile, Layer, LayerValues, NoTiles, OnTerrain, PrepareCx, ShadersCx, TileCx, UpdateCx,
};
use mln_engine::tile::OverscaledTileID;
use mln_engine::tile_store::tile_cover::{TileCoverParameters, tile_cover};
use mln_gfx::gpu::ShaderKey;
use mln_gfx::projection_variant::ProjectionVariant;
use mln_gfx::shaders::layer_ubo::ProjectionUBO;
use mln_gfx::shaders::program::Program;
use mln_gfx::{ColorMode, CullFaceMode, DepthMaskType, DrawMode};
use mln_style::collections::VecMap;
use mln_style::image::StyleImage;
use mln_style::layers::background_layer_properties::paint_slots;
use mln_style::layers::{Background, BackgroundPaint};
use mln_style::range::Range;
use mln_style::subdivision_granularity::SubdivisionGranularitySetting;
use mln_style::tile_id::CanonicalTileID;

use crate::layers::background::programs;
use crate::layers::background::ubo::{BackgroundPatternDrawableUBO, BackgroundPatternPropsUBO, BackgroundPropsUBO};
use crate::layers::pattern::pattern_pixel_coord;
use crate::layers::quads::{QUAD_RANGE, positions, quad_triangle_indices, tile_vertices};
use crate::layers::{draped_lighting_mix, is_undefined, layer_lighting_mix, may_crossfade};

/// What the layer keeps of a tile: its mesh, and the passes it was built
/// for and whether with a pattern.
pub(crate) struct BackgroundTile {
    mesh: Mesh,
    built_for: (Passes, bool),
}

/// The active `background-pattern` crossfade pair leased from the shared atlas.
struct BackgroundPatterns {
    from: Arc<StyleImage>,
    to: Arc<StyleImage>,
    lease: PatternLease,
}

/// Shared GPU buffers for a background tile: either the Mercator quad or a
/// globe grid for a `(granularity, is_north_pole, is_south_pole)` shape.
struct TileBuffers {
    vertices: VertexBuffer,
    vertex_count: usize,
    indexes: IndexBuffer,
    range: DrawRange,
}

/// Cached tile buffers shared across background tiles.
#[derive(Default)]
struct BackgroundGeometry {
    quad: Option<TileBuffers>,
    globe_meshes: VecMap<(u32, bool, bool), TileBuffers>,
}

impl BackgroundGeometry {
    fn get(
        &mut self,
        res: &mut Resources<'_>,
        canonical: &CanonicalTileID,
        variant: ProjectionVariant,
    ) -> &TileBuffers {
        if variant == ProjectionVariant::Globe {
            let granularity = SubdivisionGranularitySetting::globe().tile;
            let south_pole = 1u32.checked_shl(u32::from(canonical.z)).is_some_and(|n| canonical.y == n - 1);
            let key = (granularity.granularity_for_zoom_level(canonical.z), canonical.y == 0, south_pole);
            self.globe_meshes.entry(key).or_insert_with(|| {
                // The background is not depth tested, so it needs no tile border.
                let mesh = tile_mesh(canonical, false, granularity);
                let indexes = mesh.triangles.into_flattened();
                let range = DrawRange::indexes(indexes.len());
                TileBuffers {
                    vertex_count: mesh.vertices.len(),
                    vertices: res.vertices(&mesh.vertices),
                    indexes: res.indexes(&indexes),
                    range,
                }
            })
        } else {
            self.quad.get_or_insert_with(|| {
                let vertices = tile_vertices();
                TileBuffers {
                    vertex_count: vertices.len(),
                    vertices: res.vertices(&vertices),
                    indexes: res.indexes(&quad_triangle_indices()),
                    range: QUAD_RANGE,
                }
            })
        }
    }

    fn prepare(&mut self, projection: ProjectionVariant) {
        if projection == ProjectionVariant::Mercator {
            self.globe_meshes.clear();
        }
    }
}

pub(crate) struct RenderBackgroundLayer {
    /// The patterns of `background-pattern`, packed onto one shared atlas page.
    patterns: Option<BackgroundPatterns>,
    /// Shared Mercator quad and cached globe grid buffers.
    geometry: BackgroundGeometry,
}

impl RenderBackgroundLayer {
    /// The passes a tile's draw draws in with the layer's `values`, and
    /// whether it draws a pattern: whenever `background-pattern` is set,
    /// even to a name that no image has, which draws nothing.
    fn built_for(values: &LayerValues) -> (Passes, bool) {
        let layer = &*values.evaluated;
        let has_pattern = !is_undefined(&values.transitioning, paint_slots::BACKGROUND_PATTERN);
        (layer.render_passes, has_pattern)
    }

    /// The mesh of the draw of the tile `tile_id`, with `shader` and
    /// `color_mode`, in the projection `variant`.
    fn build_tile(
        geometry: &mut BackgroundGeometry,
        res: &mut Resources<'_>,
        tile_id: &OverscaledTileID,
        shader: ShaderKey,
        color_mode: ColorMode,
        variant: ProjectionVariant,
    ) -> Mesh {
        let buffers = geometry.get(res, &tile_id.canonical, variant);
        res.mesh(MeshDesc {
            shader,
            color_mode,
            cull_face_mode: CullFaceMode::disabled(),
            mode: DrawMode::Triangles(),
            vertices: vec![positions(&buffers.vertices)],
            vertex_count: buffers.vertex_count,
            instances: None,
            indexes: buffers.indexes.clone(),
            ranges: vec![buffers.range],
            textures: Textures::default(),
        })
    }

    /// The block of the draw of `tile_id` (for a pattern layer), and its projection.
    fn uniforms(
        tile_id: &OverscaledTileID,
        pattern: bool,
        frame: &LayerFrame<'_>,
    ) -> (Option<BackgroundPatternDrawableUBO>, ProjectionUBO) {
        let tile_id = tile_id.to_unwrapped();
        let projection = tile_projection_ubo(&tile_id, frame, TileTransform::NONE);
        let draw_ubo = pattern.then(|| {
            let state = frame.view;
            let int_zoom = state.integer_zoom();
            let (pixel_coord_upper, pixel_coord_lower) = pattern_pixel_coord(&tile_id, int_zoom);
            let pix_to_tile = tile_id.pixels_to_tile_units(1.0, f32::from(int_zoom));
            BackgroundPatternDrawableUBO {
                pixel_coord_upper,
                pixel_coord_lower,
                tile_units_to_pixels: if pix_to_tile == 0.0 { 0.0 } else { 1.0 / pix_to_tile },
                pad1: 0.0,
                pad2: 0.0,
                pad3: 0.0,
            }
        });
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
    fn crossfades(values: &LayerValues) -> bool {
        may_crossfade(&values.transitioning, paint_slots::BACKGROUND_PATTERN)
    }
    type Tile = BackgroundTile;
    const TERRAIN: OnTerrain = OnTerrain::Drapes;
    const PICKS_TILES: bool = true;

    fn new(_values: &LayerValues) -> Self {
        RenderBackgroundLayer { patterns: None, geometry: BackgroundGeometry::default() }
    }

    /// Keeps a tile's draw built for the passes and pattern the layer draws
    /// in this frame.
    fn keeps(&self, cx: &TileCx<'_, '_>, tile: &BackgroundTile) -> bool {
        tile.built_for == Self::built_for(cx.values)
    }

    /// The shader of the color, or of the pattern.
    fn shaders(&self, cx: &mut ShadersCx<'_, '_>) {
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
        let RenderBackgroundLayer { patterns, geometry } = self;
        geometry.prepare(cx.base.projection_variant);
        let built_for = Self::built_for(cx.values);
        let (draw_passes, has_pattern) = built_for;
        let layer = &*cx.values.evaluated;
        let evaluated = BackgroundPaint::new(&layer.paint);

        let faded = evaluated.background_pattern().faded();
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
            let Some(mut entry) = tiles.entry(&tile_id) else { continue };
            let Some(cached) = entry.get_or_insert_with(|| BackgroundTile {
                mesh: Self::build_tile(geometry, res, &tile_id, shader.clone(), color_mode, variant),
                built_for,
            }) else {
                continue;
            };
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
                (None, projection) => {
                    group.push_at(&cached.mesh, tile_id, &projection, draw, ());
                }
                (Some(block), projection) => {
                    group.push_at(&cached.mesh, tile_id, &projection, draw, block);
                }
            }
        }

        let opacity = evaluated.background_opacity();
        let lighting_mix = layer_lighting_mix(frame, evaluated.background_lighting_mix());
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
                lighting_mix,
                pad2: 0.0,
            };
            group.block(&props);
        } else {
            let props = BackgroundPropsUBO {
                color: evaluated.background_color().to_premultiplied(),
                opacity,
                lighting_mix,
                pad2: 0.0,
                pad3: 0.0,
            };
            group.block(&props);
        }
    }

    /// Draws nothing where the layer is transparent, and in the opaque pass
    /// too where it is opaque, for the layers below the frame's opaque pass
    /// cutoff. Without a pattern and where it shows, it is one solid color.
    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        let evaluated = BackgroundPaint::new(&cx.evaluated.paint);
        let opacity = evaluated.background_opacity();
        let color = evaluated.background_color();
        let pattern = !is_undefined(&cx.values.transitioning, paint_slots::BACKGROUND_PATTERN);
        let evaluation = if opacity == 0.0 {
            Evaluation::NONE
        } else if pattern || opacity < 1.0 || color.alpha() < 1.0 {
            Evaluation::TRANSLUCENT
        } else {
            Evaluation::OPAQUE
        };
        let solid = (!pattern && opacity > 0.0).then_some(color * opacity);
        Evaluation {
            solid,
            drapes_by_zoom: opacity > 0.0 && pattern,
            lighting_mix: draped_lighting_mix(evaluated.background_lighting_mix()),
            ..evaluation
        }
    }

    /// Picks the tiles that cover the view, which the layer draws, having no
    /// source, and packs its patterns, again those whose images the style
    /// replaced.
    fn update(&mut self, mut cx: UpdateCx<'_, '_>, _tiles: &[FrameTile<'_, RenderBackgroundLayer>]) {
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

        let evaluated = BackgroundPaint::new(&cx.values.evaluated.paint);
        let faded = evaluated.background_pattern().faded();
        let next_images = (!faded.to.is_empty()).then(|| {
            let from = cx.style_image(faded.from.id(), mln_engine::image::ImageType::Pattern).cloned();
            let to = cx.style_image(faded.to.id(), mln_engine::image::ImageType::Pattern).cloned();
            from.zip(to)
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

#[cfg(test)]
mod tests {
    use mln_gfx::projection_variant::ProjectionVariant;
    use mln_style::tile_id::CanonicalTileID;

    use super::BackgroundGeometry;
    use crate::layers::test_support::with_resources;

    #[test]
    fn background_reuses_mercator_quad_and_caches_globe_grids_by_shape() {
        with_resources(|res| {
            let mut geometry = BackgroundGeometry::default();
            let a = geometry.get(res, &CanonicalTileID::new(4, 1, 2), ProjectionVariant::Mercator);
            let (a_vb, a_ib) = (a.vertices.clone(), a.indexes.clone());
            let b = geometry.get(res, &CanonicalTileID::new(10, 50, 80), ProjectionVariant::Mercator);
            assert_eq!(a_vb, b.vertices);
            assert_eq!(a_ib, b.indexes);

            // Two interior globe tiles at the same zoom share one grid buffer pair.
            let g1 = geometry.get(res, &CanonicalTileID::new(3, 1, 3), ProjectionVariant::Globe);
            let (g1_vb, g1_ib) = (g1.vertices.clone(), g1.indexes.clone());
            let g2 = geometry.get(res, &CanonicalTileID::new(3, 5, 4), ProjectionVariant::Globe);
            assert_eq!(g1_vb, g2.vertices);
            assert_eq!(g1_ib, g2.indexes);

            // Pole tiles get distinct grids from interior tiles and each other.
            let north = geometry.get(res, &CanonicalTileID::new(3, 0, 0), ProjectionVariant::Globe);
            let north_vb = north.vertices.clone();
            let south = geometry.get(res, &CanonicalTileID::new(3, 0, 7), ProjectionVariant::Globe);
            assert_ne!(g1_vb, north_vb);
            assert_ne!(g1_vb, south.vertices);
            assert_ne!(north_vb, south.vertices);

            // Returning to Mercator drops cached globe grids.
            geometry.prepare(ProjectionVariant::Mercator);
            assert!(geometry.globe_meshes.is_empty());
        });
    }
}
