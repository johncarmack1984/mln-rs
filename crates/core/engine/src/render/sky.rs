use std::sync::Arc;

use mln_style::expression::Dependency;
use mln_style::property::{EvaluatedProperties, TransitioningProperties};
use mln_style::sky::{Sky, SkyPaint};
use mln_style::{PropertyEvaluationParameters, TransitionParameters};

pub(crate) struct RenderSky {
    pub(crate) sky: Arc<Sky>,
    transitioning: TransitioningProperties,
    evaluated: EvaluatedProperties,
}

impl RenderSky {
    #[must_use]
    pub(crate) fn new(sky: Arc<Sky>) -> Self {
        let transitioning = sky.untransitioned();
        RenderSky { sky, transitioning, evaluated: EvaluatedProperties::defaults(Sky::schema()) }
    }

    pub(crate) fn transition(&mut self, parameters: &TransitionParameters) {
        let prior = std::mem::take(&mut self.transitioning);
        self.transitioning = self.sky.transitioned(parameters, prior);
    }

    pub(crate) fn evaluate(&mut self, parameters: &PropertyEvaluationParameters) {
        self.evaluated = self.transitioning.evaluate_with_previous(Sky::schema(), parameters, &self.evaluated);
    }

    pub(crate) fn dependencies(&self) -> Dependency {
        self.transitioning.dependencies()
    }

    pub(crate) fn has_transition(&self) -> bool {
        self.transitioning.has_transition()
    }

    /// The sky as last evaluated, or the spec's defaults before the first
    /// evaluation.
    pub(crate) fn evaluated(&self) -> SkyPaint<'_> {
        SkyPaint::new(&self.evaluated)
    }
}

/// Sky properties evaluated to the spec's defaults, except for `values`,
/// which set constants by slot ([`mln_style::sky::slots`]).
#[cfg(test)]
pub(crate) fn evaluated_sky(
    values: impl IntoIterator<Item = (usize, mln_style::property::EvalProp)>,
) -> EvaluatedProperties {
    let mut sky = EvaluatedProperties::defaults(Sky::schema());
    for (slot, value) in values {
        if let Some(target) = sky.get_mut(slot) {
            *target = value;
        }
    }
    sky
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use approx::assert_ulps_eq;
    use mln_style::property::PropValue;
    use mln_style::property::transition::PropertyTransition;
    use mln_style::sky::slots;

    use super::*;

    fn with_atmosphere_blend(mut sky: Sky, blend: f32) -> Sky {
        if let Some(target) = sky.properties.get_mut(slots::ATMOSPHERE_BLEND) {
            target.value = PropValue::constant(blend);
        }
        sky
    }

    /// A changed sky eases from its last value to the new one over the
    /// transition's duration, which the time of each evaluation measures.
    #[test]
    fn a_changed_sky_transitions_over_the_duration() {
        let sky = with_atmosphere_blend(Sky::new(), 0.4);
        let changed = with_atmosphere_blend(sky.clone(), 0.9);
        let mut render_sky = RenderSky::new(Arc::new(sky));
        render_sky.sky = Arc::new(changed);
        let start = crate::tests::start_time();
        let duration = Duration::from_millis(100);
        render_sky.transition(&TransitionParameters::new(
            Some(start),
            PropertyTransition { duration: Some(duration), ..PropertyTransition::default() },
        ));
        assert!(render_sky.has_transition());

        let blend_at = |render_sky: &mut RenderSky, elapsed| {
            let mut evaluation = PropertyEvaluationParameters::new(0.0);
            evaluation.now = Some(start + elapsed);
            render_sky.evaluate(&evaluation);
            render_sky.evaluated().atmosphere_blend()
        };
        assert_ulps_eq!(0.4, blend_at(&mut render_sky, Duration::ZERO));
        let halfway = blend_at(&mut render_sky, duration / 2);
        assert!(0.4 < halfway && halfway < 0.9, "{halfway}");
        assert_ulps_eq!(0.9, blend_at(&mut render_sky, duration));
        assert!(!render_sky.has_transition());
    }
}
