//! [`mln_plugin::FeatureTransform`] implementation for `org.maplibre.mlnrs.plugin.clip`.

use mln_plugin::{
    EmptyAux, Error, FeatureTransform, FeatureTransformBuilder, FeatureTransformCx, FeatureType, PointI16, Result,
    StyleView, TransformAux, TransformPlan,
};

use crate::geometry::{ClipMask, ClipOutcome, bbox_from_i16, bboxes_overlap};
use crate::members::{CLIP_LAYERS_MEMBER, CLIP_MODE_MEMBER, ClipLayers, ClipMode, LAYER_TYPE};

/// Feature transform that clips target layers' features against visible
/// `org.maplibre.mlnrs.plugin.clip` layers in the style.
#[derive(Clone, Copy, Debug, Default)]
pub struct ClipTransform;

impl FeatureTransform for ClipTransform {
    fn name(&self) -> &'static str {
        LAYER_TYPE
    }

    fn plan(&self, style: &StyleView<'_>, plan: &mut TransformPlan<'_>) {
        for i in 0..style.layer_count() {
            if style.layer_type(i) != Some(LAYER_TYPE) || !style.layer_visible(i) {
                continue;
            }
            let Some(clip_layer_id) = style.layer_id(i) else { continue };
            let Some(targets) = style.layer_member::<ClipLayers>(i, CLIP_LAYERS_MEMBER) else { continue };
            let mode = style.layer_member::<ClipMode>(i, CLIP_MODE_MEMBER).copied().unwrap_or(ClipMode::Exclude);
            let empty_aux = match mode {
                ClipMode::Exclude => EmptyAux::PassThrough,
                ClipMode::Include => EmptyAux::Run,
            };
            let config = [mode as u8];
            for target_id in &targets.0 {
                let _ = plan.attach(target_id, TransformAux::Layer(clip_layer_id), &config, empty_aux);
            }
        }
    }

    fn transform(&self, cx: &mut FeatureTransformCx<'_>, out: &mut FeatureTransformBuilder<'_>) -> Result<()> {
        let mode = match cx.config().first().copied() {
            Some(byte) => {
                ClipMode::from_byte(byte).ok_or_else(|| Error::invalid_argument("invalid clip mode config byte"))?
            }
            None => ClipMode::Exclude,
        };

        let aux_count = cx.aux_feature_count();
        let mut aux_rings: Vec<Vec<PointI16>> = Vec::new();
        for i in 0..aux_count {
            let info = cx.load_aux_feature(i)?;
            if info.feature_type != FeatureType::Polygon {
                continue;
            }
            for ring_idx in 0..info.ring_count {
                if let Some(ring) = cx.aux_feature_ring(ring_idx)
                    && ring.len() >= 3
                {
                    aux_rings.push(ring.into_owned());
                }
            }
        }

        let mask = ClipMask::from_rings(&aux_rings);
        let feature_count = cx.feature_count();
        let Some(mask_bbox) = mask.union_bbox() else {
            if mode == ClipMode::Include {
                for idx in 0..feature_count {
                    out.drop_feature(idx)?;
                }
            }
            return Ok(());
        };

        for idx in 0..feature_count {
            let info = cx.load_feature(idx)?;
            if info.feature_type == FeatureType::Unknown || info.ring_count == 0 {
                continue;
            }
            let Some(bounds) = info.bounds else {
                continue;
            };
            if !bboxes_overlap(bbox_from_i16(bounds), mask_bbox) {
                if mode == ClipMode::Include {
                    out.drop_feature(idx)?;
                }
                continue;
            }

            let mut rings: Vec<Vec<PointI16>> = Vec::with_capacity(info.ring_count);
            for ring_idx in 0..info.ring_count {
                if let Some(ring) = cx.feature_ring(ring_idx) {
                    rings.push(ring.into_owned());
                }
            }

            let outcome = match info.feature_type {
                FeatureType::Polygon => mask.clip_polygons(&rings, mode),
                FeatureType::LineString => mask.clip_lines(&rings, mode),
                FeatureType::Point => mask.clip_points(&rings, mode),
                FeatureType::Unknown => ClipOutcome::Unchanged,
            };

            match outcome {
                ClipOutcome::Unchanged => {}
                ClipOutcome::Dropped => out.drop_feature(idx)?,
                ClipOutcome::Replaced(new_rings) => {
                    let slices: Vec<&[PointI16]> = new_rings.iter().map(Vec::as_slice).collect();
                    out.replace_geometry(idx, info.feature_type, &slices)?;
                }
            }
        }
        Ok(())
    }
}
