/// The range of the values a binder of a float property evaluated, ignoring
/// NaN; empty for a binder of any other type.
#[derive(Clone, Debug, Default, mln_wire::Wire)]
pub struct PaintPropertyStatistics {
    min: Option<f32>,
    max: Option<f32>,
}

impl PaintPropertyStatistics {
    /// The smallest value added.
    #[must_use]
    pub fn min(&self) -> Option<f32> {
        self.min
    }

    /// The largest value added.
    #[must_use]
    pub fn max(&self) -> Option<f32> {
        self.max
    }

    /// Extends the range to include `value`.
    pub(crate) fn add(&mut self, value: f32) {
        if value.is_nan() {
            return;
        }
        self.min = Some(match self.min {
            Some(min) if min <= value => min,
            _ => value,
        });
        self.max = Some(match self.max {
            Some(max) if max >= value => max,
            _ => value,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::PaintPropertyStatistics;

    #[test]
    fn tracks_min_and_max_ignoring_nan() {
        let mut stats = PaintPropertyStatistics::default();
        assert_eq!(stats.min(), None);
        assert_eq!(stats.max(), None);

        stats.add(f32::NAN);
        assert_eq!(stats.min(), None);
        assert_eq!(stats.max(), None);

        stats.add(-5.0);
        stats.add(20.0);
        stats.add(-30.0);
        stats.add(f32::NAN);
        assert_eq!(stats.min(), Some(-30.0));
        assert_eq!(stats.max(), Some(20.0));
    }
}
