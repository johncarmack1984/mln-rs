use crate::collections::VecSet;
use crate::expression::Dependency;
use crate::layer::{LayerStyle, SourceKind, StyleLayerType};
use crate::layers::fill_extrusion_layer_properties::{
    FILL_EXTRUSION_LAYOUT_BY_NAME, FILL_EXTRUSION_LAYOUT_PROPERTIES, FILL_EXTRUSION_PAINT_BY_NAME,
    FILL_EXTRUSION_PAINT_PROPERTIES, FillExtrusionPaint, FillExtrusionPaintStyle,
};
use crate::property::{EvaluatedProperties, LayerSchema, PropValue, Scalar};

/// The `fill-extrusion` layer type.
#[derive(Clone, Copy, Debug, Default)]
pub struct FillExtrusion;

pub static SCHEMA: LayerSchema = crate::static_layer_schema!(
    "fill-extrusion",
    SourceKind::Geometry,
    true,
    &FILL_EXTRUSION_PAINT_PROPERTIES,
    &FILL_EXTRUSION_PAINT_BY_NAME,
    &FILL_EXTRUSION_LAYOUT_PROPERTIES,
    &FILL_EXTRUSION_LAYOUT_BY_NAME
)
.with_repaint_rows();

impl FillExtrusion {
    #[must_use]
    pub fn schema() -> &'static LayerSchema {
        &SCHEMA
    }
}

impl StyleLayerType for FillExtrusion {
    fn schema(&self) -> &LayerSchema {
        &SCHEMA
    }

    /// A color by `["elevation"]` is laid out up to each extrusion's height,
    /// so a change of the height lays it out again. Wall/ground ambient
    /// occlusion and patterns change which geometry buffers upload keeps, so
    /// enabling occlusion or toggling a pattern lays tiles out again.
    fn paint_lays_out(&self, a: &LayerStyle, b: &LayerStyle) -> bool {
        if (!occludes_walls(a) && occludes_walls(b))
            || (!occludes_ground(a) && occludes_ground(b))
            || (has_pattern(a) != has_pattern(b))
        {
            return true;
        }
        let pa = FillExtrusionPaintStyle::new(a.paint());
        let pb = FillExtrusionPaintStyle::new(b.paint());
        let by_elevation = |paint: FillExtrusionPaintStyle<'_>| {
            paint.fill_extrusion_color().dependencies().intersects(Dependency::ELEVATION)
        };
        (by_elevation(pa) || by_elevation(pb)) && pa.fill_extrusion_height() != pb.fill_extrusion_height()
    }

    /// The height, which the roofs stand at, or the base where it may exceed
    /// the height (shaders clamp `height >= base`).
    fn content_elevation<'a>(&self, style: &'a LayerStyle) -> Option<&'a PropValue> {
        let paint = FillExtrusionPaintStyle::new(style.paint());
        let height = paint.fill_extrusion_height();
        let base = paint.fill_extrusion_base();
        let use_base = !matches!(height, PropValue::Expression(_))
            && match (height, base) {
                (_, PropValue::Expression(_)) | (PropValue::Undefined, PropValue::Constant(_)) => true,
                (PropValue::Constant(Scalar::Float(h)), PropValue::Constant(Scalar::Float(b))) => b > h,
                _ => false,
            };
        Some(if use_base { base } else { height })
    }

    fn evaluated_content_elevation(&self, paint: &EvaluatedProperties) -> f32 {
        let paint = FillExtrusionPaint::new(paint);
        paint
            .fill_extrusion_height()
            .constant()
            .into_iter()
            .chain(paint.fill_extrusion_base().constant())
            .fold(0.0, f32::max)
    }

    /// The height's global-state refs, when color reads `["elevation"]`.
    fn paint_layout_global_state_refs<'a>(&self, style: &'a LayerStyle) -> Option<&'a VecSet<String>> {
        let paint = FillExtrusionPaintStyle::new(style.paint());
        let by_elevation = paint.fill_extrusion_color().dependencies().intersects(Dependency::ELEVATION);
        by_elevation
            .then(|| paint.fill_extrusion_height().as_expression().and_then(|e| e.global_state_refs()))
            .flatten()
    }

    /// The height's host-dependent functions, when color reads `["elevation"]`.
    fn paint_layout_host_function_refs<'a>(&self, style: &'a LayerStyle) -> Option<&'a VecSet<String>> {
        let paint = FillExtrusionPaintStyle::new(style.paint());
        let by_elevation = paint.fill_extrusion_color().dependencies().intersects(Dependency::ELEVATION);
        by_elevation
            .then(|| paint.fill_extrusion_height().as_expression().and_then(|e| e.host_function_refs()))
            .flatten()
    }
}

/// Whether a fill-extrusion layer may darken its walls near the ground.
#[must_use]
pub fn occludes_walls(style: &LayerStyle) -> bool {
    let paint = FillExtrusionPaintStyle::new(style.paint());
    let intensity = match paint.fill_extrusion_ambient_occlusion_wall_intensity() {
        PropValue::Constant(Scalar::Float(value)) => *value > 0.0,
        PropValue::Expression(_) => true,
        _ => false,
    };
    let radius = match paint.fill_extrusion_ambient_occlusion_wall_radius() {
        PropValue::Constant(Scalar::Float(value)) => *value > 0.0,
        _ => true,
    };
    intensity && radius
}

/// Whether a fill-extrusion layer may darken the ground near its walls.
#[must_use]
pub fn occludes_ground(style: &LayerStyle) -> bool {
    let paint = FillExtrusionPaintStyle::new(style.paint());
    let intensity = match paint.fill_extrusion_ambient_occlusion_ground_intensity() {
        PropValue::Constant(Scalar::Float(value)) => *value > 0.0,
        PropValue::Expression(_) => true,
        _ => false,
    };
    let radius = match paint.fill_extrusion_ambient_occlusion_ground_radius() {
        PropValue::Constant(Scalar::Float(value)) => *value > 0.0,
        _ => true,
    };
    intensity && radius
}

/// Whether a fill-extrusion layer draws with a pattern.
#[must_use]
pub fn has_pattern(style: &LayerStyle) -> bool {
    !FillExtrusionPaintStyle::new(style.paint()).fill_extrusion_pattern().is_undefined()
}
