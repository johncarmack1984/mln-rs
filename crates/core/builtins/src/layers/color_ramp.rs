//! Shared color-ramp evaluation and invalidation helpers for layers whose
//! paint properties sample a 1D color ramp (`heatmap`, `line`, `color-relief`).

use std::sync::Arc;

use mln_style::PropertyEvaluationParameters;
use mln_style::bitmap::PremultipliedImage;
use mln_style::collections::VecSet;
use mln_style::expression::{
    CameraContext, Dependency, GlobalStateMap, collect_global_state_refs, collect_host_function_refs,
    global_state_refs_intersect, host_function_refs_intersect,
};
use mln_style::property::{ColorRampRef, TransitioningProperties};
use mln_style::size::Size;

/// The style's ramp of the paint property at `slot`.
pub(crate) fn color_ramp(transitioning: &TransitioningProperties, slot: usize) -> ColorRampRef<'_> {
    transitioning.get(slot).map_or_else(ColorRampRef::default, |property| property.value().as_color_ramp())
}

/// The texels of a color ramp that blends between its colors.
pub(crate) const BLENDED_RAMP_WIDTH: u32 = 256;

/// A row of `width` texels of `color_value`, a `line-gradient` or
/// `heatmap-color` ramp, whose texel `i` holds the color at `i / width`;
/// `None` where the ramp is undefined.
pub(crate) fn color_ramp_image(
    color_value: ColorRampRef<'_>,
    width: u32,
    global_state: Option<&GlobalStateMap>,
    camera: Option<CameraContext>,
) -> Option<PremultipliedImage> {
    if color_value.is_undefined() {
        return None;
    }
    let mut image = PremultipliedImage::new(Size::new(width, 1));
    for (i, texel) in image.data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let color = color_value.evaluate_ramp_with_camera(i as f64 / f64::from(width), global_state, camera);
        *texel = color.to_premultiplied().map(|c| (c * 255.0).floor() as u8);
    }
    Some(image)
}

/// Rows of `width` texels of `color_value`, a `line-gradient` ramp: one row
/// for each part of a line in `rows`, from and to a fraction of the line's
/// length, whose texel `i` holds the color `i / (width - 1)` of the way
/// along that part. Its first and last texels hold the colors at the part's
/// ends, so the tiles on either side of a part's end agree there. `None`
/// where the ramp is undefined.
pub(crate) fn color_ramp_rows(
    color_value: ColorRampRef<'_>,
    width: u32,
    rows: &[(f64, f64)],
    global_state: Option<&GlobalStateMap>,
    camera: Option<CameraContext>,
) -> Option<PremultipliedImage> {
    if color_value.is_undefined() {
        return None;
    }
    let height = u32::try_from(rows.len()).ok()?;
    let mut image = PremultipliedImage::new(Size::new(width, height));
    let row_texels = image.data.as_chunks_mut::<4>().0.chunks_exact_mut(width as usize);
    for (texels, &(start, end)) in row_texels.zip(rows) {
        for (i, texel) in texels.iter_mut().enumerate() {
            let progress = start + (end - start) * i as f64 / f64::from(width - 1);
            let color = color_value.evaluate_ramp_with_camera(progress, global_state, camera);
            *texel = color.to_premultiplied().map(|c| (c * 255.0).floor() as u8);
        }
    }
    Some(image)
}

/// Tracks the global-state and camera snapshots last used to build a layer's
/// color ramp and reports when an evaluation invalidates the cached ramp.
#[derive(Default)]
pub(crate) struct ColorRampState {
    global_state: Option<Arc<GlobalStateMap>>,
    camera: Option<CameraContext>,
}

impl ColorRampState {
    /// Updates the tracked snapshots for `parameters` and returns whether the
    /// cached ramp for `ramp_value` needs to be rebuilt.
    ///
    /// A new or changed layer always needs a new ramp; otherwise only a change
    /// to a global-state key, camera input, or host-dependent function that
    /// `ramp_value` reads invalidates it.
    pub(crate) fn update(&mut self, ramp_value: ColorRampRef<'_>, parameters: &PropertyEvaluationParameters) -> bool {
        let global_state_differs = match (&self.global_state, &parameters.global_state) {
            (None, None) => false,
            (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
            _ => true,
        };
        let deps = ramp_value.dependencies();
        let ramp_affected = parameters.layer_changed
            || (global_state_differs
                && deps.intersects(Dependency::GLOBAL_STATE)
                && ramp_value.expression().is_some_and(|expression| {
                    let mut refs = VecSet::new();
                    collect_global_state_refs(expression, &mut refs);
                    global_state_refs_intersect(Some(&refs), parameters.changed_global_state_keys.as_deref())
                }))
            || (parameters.camera_changed && deps.intersects(Dependency::CAMERA))
            || (parameters.host_changed
                && deps.intersects(Dependency::HOST)
                && ramp_value.expression().is_some_and(|expression| {
                    let mut refs = VecSet::new();
                    collect_host_function_refs(expression, &mut refs);
                    host_function_refs_intersect(Some(&refs), parameters.invalidated_host_functions.as_deref())
                }));
        self.global_state = parameters.global_state.clone();
        self.camera = parameters.camera;
        ramp_affected
    }

    /// The global-state snapshot to evaluate the color ramp against.
    pub(crate) fn global_state(&self) -> Option<&GlobalStateMap> {
        self.global_state.as_deref()
    }

    /// The camera snapshot to evaluate the color ramp against.
    pub(crate) fn camera(&self) -> Option<CameraContext> {
        self.camera
    }
}
