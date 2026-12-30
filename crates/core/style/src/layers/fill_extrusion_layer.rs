use crate::collections::VecSet;
use crate::expression::Dependency;
use crate::layer::{LayerStyle, LayerTypeInfo, SourceKind, StyleLayerType};
use crate::layers::fill_extrusion_layer_properties::{FillExtrusionLayoutProperties, FillExtrusionPaintProperties};
use crate::property::stage::{Transitionable, Unevaluated};
use crate::property::value::{PropertyValue, StyleValue as _};

/// The `fill-extrusion` layer type.
pub struct FillExtrusion;

impl StyleLayerType for FillExtrusion {
    const REPAINT_ROWS: bool = true;
    const INFO: LayerTypeInfo = LayerTypeInfo::borrowed("fill-extrusion", SourceKind::Geometry, true);

    type LayoutProperties = FillExtrusionLayoutProperties<Unevaluated>;
    type PaintProperties = FillExtrusionPaintProperties<Transitionable>;
    type Extra = ();

    /// A color by `["elevation"]` is laid out up to each extrusion's height,
    /// so a change of the height lays it out again. Wall/ground ambient
    /// occlusion and patterns change which geometry buffers upload keeps, so
    /// enabling occlusion or toggling a pattern lays tiles out again.
    fn paint_lays_out(a: &LayerStyle<Self>, b: &LayerStyle<Self>) -> bool {
        if (!occludes_walls(a) && occludes_walls(b))
            || (!occludes_ground(a) && occludes_ground(b))
            || (has_pattern(a) != has_pattern(b))
        {
            return true;
        }
        let by_elevation = |style: &LayerStyle<Self>| {
            style.paint.fill_extrusion_color.value.dependencies().intersects(Dependency::ELEVATION)
        };
        (by_elevation(a) || by_elevation(b))
            && a.paint.fill_extrusion_height.value != b.paint.fill_extrusion_height.value
    }

    /// The height, which the roofs stand at, or the base where it may exceed
    /// the height (shaders clamp `height >= base`).
    fn content_elevation(style: &LayerStyle<Self>) -> Option<&PropertyValue<f32>> {
        let height = &style.paint.fill_extrusion_height.value;
        let base = &style.paint.fill_extrusion_base.value;
        let use_base = !matches!(height, PropertyValue::Expression(_))
            && match (height, base) {
                (_, PropertyValue::Expression(_)) | (PropertyValue::Undefined, PropertyValue::Constant(_)) => true,
                (PropertyValue::Constant(h), PropertyValue::Constant(b)) => b > h,
                _ => false,
            };
        Some(if use_base { base } else { height })
    }

    fn evaluated_content_elevation(
        paint: &<Self::PaintProperties as crate::layer::PaintSet>::PossiblyEvaluated,
    ) -> f32 {
        paint
            .fill_extrusion_height
            .constant()
            .into_iter()
            .chain(paint.fill_extrusion_base.constant())
            .fold(0.0, f32::max)
    }

    /// The height's, which a color by `["elevation"]` is laid out up to.
    fn paint_layout_global_state_refs(style: &LayerStyle<Self>) -> Option<&VecSet<String>> {
        let by_elevation = style.paint.fill_extrusion_color.value.dependencies().intersects(Dependency::ELEVATION);
        by_elevation.then(|| style.paint.fill_extrusion_height.value.global_state_refs()).flatten()
    }

    /// The height's host-dependent functions, when color reads `["elevation"]`.
    fn paint_layout_host_function_refs(style: &LayerStyle<Self>) -> Option<&VecSet<String>> {
        let by_elevation = style.paint.fill_extrusion_color.value.dependencies().intersects(Dependency::ELEVATION);
        by_elevation.then(|| style.paint.fill_extrusion_height.value.host_function_refs()).flatten()
    }
}

/// Whether a fill-extrusion layer may darken its walls near the ground:
/// whether `fill-extrusion-ambient-occlusion-wall-intensity` may be positive
/// and `fill-extrusion-ambient-occlusion-wall-radius` is not constant `<= 0`.
#[must_use]
pub fn occludes_walls(style: &LayerStyle<FillExtrusion>) -> bool {
    let intensity = match &style.paint.fill_extrusion_ambient_occlusion_wall_intensity.value {
        PropertyValue::Undefined => false,
        PropertyValue::Constant(value) => *value > 0.0,
        PropertyValue::Expression(_) => true,
    };
    let radius = match &style.paint.fill_extrusion_ambient_occlusion_wall_radius.value {
        PropertyValue::Constant(value) => *value > 0.0,
        PropertyValue::Undefined | PropertyValue::Expression(_) => true,
    };
    intensity && radius
}

/// Whether a fill-extrusion layer may darken the ground near its walls:
/// whether `fill-extrusion-ambient-occlusion-ground-intensity` may be positive
/// and `fill-extrusion-ambient-occlusion-ground-radius` is not constant `<= 0`.
#[must_use]
pub fn occludes_ground(style: &LayerStyle<FillExtrusion>) -> bool {
    let intensity = match &style.paint.fill_extrusion_ambient_occlusion_ground_intensity.value {
        PropertyValue::Undefined => false,
        PropertyValue::Constant(value) => *value > 0.0,
        PropertyValue::Expression(_) => true,
    };
    let radius = match &style.paint.fill_extrusion_ambient_occlusion_ground_radius.value {
        PropertyValue::Constant(value) => *value > 0.0,
        PropertyValue::Undefined | PropertyValue::Expression(_) => true,
    };
    intensity && radius
}

/// Whether a fill-extrusion layer draws with a pattern, which uses separate
/// roof and wall meshes instead of the unified plain mesh on non-pulled backends.
#[must_use]
pub fn has_pattern(style: &LayerStyle<FillExtrusion>) -> bool {
    !style.paint.fill_extrusion_pattern.value.is_undefined()
}
