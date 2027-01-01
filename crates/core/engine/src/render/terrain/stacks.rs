//! The stacks of draped layers: the runs of the frame's layers that drape,
//! each drawn into its own drapes and shown by its own surface draw. A layer
//! that stands on terrain and draws onto the ground under it draws into the
//! drapes of the run it ends.

/// How a frame layer that drapes takes part in its stack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Draped {
    /// It draws its colors over the layers under it, with the stack's lighting mix.
    Plain(f32),
    /// It blends with the layers under it otherwise than by covering them
    /// (a layer blend other than `normal`), so they must be in its drapes.
    Blends(f32),
    /// Its shading comes from the terrain surface pass, so its drapes hold
    /// view-independent data (e.g. slopes) that don't redraw as the map turns.
    Lit(f32),
    /// It stands on terrain and draws onto the ground under it
    /// ([`Evaluation::draws_on_ground`]): over the layers under it, in their
    /// drapes, whose run it ends as any layer that stands does.
    ///
    /// [`Evaluation::draws_on_ground`]: crate::layer::Evaluation::draws_on_ground
    OnGround,
}

#[derive(Clone, Copy)]
struct Stack {
    end: usize,
    lit: bool,
    /// A mixed blend has no single surface mix. Its layers shade before blending.
    surface_mix: Option<f32>,
    /// Contiguous draped run index; stacks sharing `run` have no non-draped
    /// layer drawn between them.
    run: u16,
}

/// A frame's stacks of draped layers: each a run of consecutive frame layers
/// that drape, ended by a frame layer that doesn't, with that layer where it
/// draws onto the ground ([`Draped::OnGround`]). A layer that the surface
/// shades ([`Draped::Lit`]) has a stack to itself unless a layer in the same
/// run blends over it ([`Draped::Blends`]), which needs the layers under it
/// in its drapes, in colors. Consecutive plain layers with different lighting
/// mixes split into separate stacks above any blending layer so the terrain
/// surface pass applies each stack's lighting mix cleanly.
#[derive(Default)]
pub(crate) struct DrapeStacks {
    /// The draped layers' style indexes, stack after stack, each stack in
    /// drawing order.
    layers: Vec<u32>,
    ends: Vec<Stack>,
    runs: u16,
    /// Reusable scratch buffer for grouping each contiguous draped run during
    /// [`rebuild`](Self::rebuild).
    run: Vec<(u32, Draped)>,
}

impl DrapeStacks {
    /// Splits the frame's layers into stacks from `(style index, how it
    /// drapes)` in drawing order, with `None` for a layer that doesn't drape.
    #[cfg(test)]
    pub(crate) fn of(layers: impl IntoIterator<Item = (u32, Option<Draped>)>) -> Self {
        let mut stacks = Self::default();
        stacks.rebuild(layers);
        stacks
    }

    /// Empties the stacks while retaining their scratch capacity for the next
    /// frame.
    pub(crate) fn clear(&mut self) {
        self.layers.clear();
        self.ends.clear();
        self.runs = 0;
        self.run.clear();
    }

    /// Replaces the stacks from `(style index, how it drapes)` in drawing
    /// order, reusing existing buffers across frames.
    pub(crate) fn rebuild(&mut self, layers: impl IntoIterator<Item = (u32, Option<Draped>)>) {
        self.clear();
        for (index, draped) in layers {
            match draped {
                Some(Draped::OnGround) => {
                    self.run.push((index, Draped::OnGround));
                    self.end_run();
                }
                Some(draped) => self.run.push((index, draped)),
                None => self.end_run(),
            }
        }
        self.end_run();
    }

    /// Adds the stacks of `self.run`, a run of draped layers, and empties it.
    fn end_run(&mut self) {
        if self.run.is_empty() {
            return;
        }
        // The layers under the last that blends are in its drapes.
        let blended =
            self.run.iter().rposition(|(_, draped)| matches!(draped, Draped::Blends(_))).map_or(0, |last| last + 1);
        let mut current = None;
        let mut mixed = false;
        let mut run = std::mem::take(&mut self.run);
        for (at, &(index, draped)) in run.iter().enumerate() {
            let mix = match draped {
                Draped::OnGround => {
                    self.layers.push(index);
                    continue;
                }
                Draped::Plain(mix) | Draped::Lit(mix) | Draped::Blends(mix) => mix,
            };
            let differs = current.is_some_and(|previous: f32| previous.to_bits() != mix.to_bits());
            if at < blended {
                mixed |= differs;
            } else {
                let lit = matches!(draped, Draped::Lit(_));
                if mixed || differs || lit {
                    self.end_stack(false, (!mixed).then_some(current.unwrap_or_default()));
                    mixed = false;
                }
                if lit {
                    self.layers.push(index);
                    self.end_stack(true, Some(mix));
                    current = None;
                    continue;
                }
            }
            current = Some(mix);
            self.layers.push(index);
        }
        run.clear();
        self.run = run;
        self.end_stack(false, (!mixed).then_some(current.unwrap_or_default()));
        self.runs = self.runs.saturating_add(1);
    }

    fn end_stack(&mut self, lit: bool, surface_mix: Option<f32>) {
        let end = self.layers.len();
        if self.ends.last().map_or(0, |stack| stack.end) < end {
            self.ends.push(Stack { end, lit, surface_mix, run: self.runs });
        }
    }

    /// Whether `a` and `b` belong to the same contiguous draped run (no
    /// non-draped layer drawn between them).
    pub(crate) fn same_run(&self, a: usize, b: usize) -> bool {
        self.ends[a].run == self.ends[b].run
    }

    pub(crate) fn lights_before_blending(&self, stack: usize) -> bool {
        self.ends[stack].surface_mix.is_none()
    }

    /// How many stacks the frame has.
    pub(crate) fn len(&self) -> usize {
        self.ends.len()
    }

    /// Whether the frame has no stacks.
    pub(crate) fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// The style indexes of the layers of `stack`, in drawing order.
    pub(crate) fn layers(&self, stack: usize) -> &[u32] {
        let start = stack.checked_sub(1).map_or(0, |previous| self.ends[previous].end);
        &self.layers[start..self.ends[stack].end]
    }

    /// The style index of the single layer that applies custom surface shading
    /// to `stack`, or `None` for a stack whose drapes hold its layers' final
    /// colors.
    pub(crate) fn lit_layer(&self, stack: usize) -> Option<usize> {
        self.ends[stack].lit.then(|| self.layers(stack)[0] as usize)
    }

    /// The resolved lighting mix in `[0, 1]` applied to `stack` on the terrain
    /// surface pass.
    pub(crate) fn lighting_mix(&self, stack: usize) -> f32 {
        self.ends[stack].surface_mix.unwrap_or_default()
    }

    /// The style index of each stack's first layer, where its surface draws,
    /// in stack order.
    pub(crate) fn starts(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.len()).map(|stack| self.layers(stack)[0])
    }
}

#[cfg(test)]
mod tests {
    use super::{DrapeStacks, Draped};

    const PLAIN: Option<Draped> = Some(Draped::Plain(0.0));
    const BLENDS: Option<Draped> = Some(Draped::Blends(0.0));
    const LIT: Option<Draped> = Some(Draped::Lit(0.0));
    const STANDS: Option<Draped> = None;
    const ON_GROUND: Option<Draped> = Some(Draped::OnGround);

    /// The stacks of `layers`, each a list of style indexes, and whether the
    /// surface lights each.
    fn stacks_of(layers: &[(u32, Option<Draped>)]) -> (Vec<Vec<u32>>, Vec<bool>) {
        let stacks = DrapeStacks::of(layers.iter().copied());
        assert_eq!(layers.iter().any(|&(_, draped)| draped.is_some()), !stacks.is_empty());
        let split: Vec<Vec<u32>> = (0..stacks.len()).map(|stack| stacks.layers(stack).to_vec()).collect();
        let starts: Vec<u32> = stacks.starts().collect();
        assert_eq!(split.iter().map(|layers| layers[0]).collect::<Vec<_>>(), starts);
        let lit = (0..stacks.len()).map(|stack| stacks.lit_layer(stack).is_some()).collect();
        (split, lit)
    }

    /// Consecutive layers that drape are one stack, which a layer that
    /// stands splits; layers that stand at either end start or end none. The
    /// frame's layers skip those it doesn't draw, which split no stack.
    #[test]
    fn layers_that_stand_split_the_draped_layers_into_stacks() {
        type Case = (&'static [(u32, bool)], &'static [&'static [u32]]);
        let cases: [Case; 8] = [
            (&[(0, true), (1, true), (2, true)], &[&[0, 1, 2]]),
            (&[(0, true), (1, true), (2, false), (3, true)], &[&[0, 1], &[3]]),
            (&[(0, false), (1, true), (2, true)], &[&[1, 2]]),
            (&[(0, true), (1, true), (2, false), (3, false)], &[&[0, 1]]),
            (&[(0, true), (1, false), (2, false), (3, true)], &[&[0], &[3]]),
            (&[(2, true), (5, true)], &[&[2, 5]]),
            (&[(0, false), (1, false)], &[]),
            (&[], &[]),
        ];
        for (layers, expected) in cases {
            let input: Vec<_> = layers.iter().map(|&(index, drapes)| (index, PLAIN.filter(|_| drapes))).collect();
            let (split, lit) = stacks_of(&input);
            assert_eq!(expected, split, "{layers:?}");
            assert!(lit.iter().all(|lit| !lit), "{layers:?}");
        }
    }

    /// A layer that stands and draws onto the ground is the last layer of
    /// the stack it ends: of the layers under it, of its own without any,
    /// or past a lit layer, whose stack holds slopes.
    #[test]
    fn a_layer_that_draws_onto_the_ground_ends_the_stack_it_draws_in() {
        type Case = (&'static [(u32, Option<Draped>)], &'static [&'static [u32]], &'static [bool]);
        let cases: [Case; 4] = [
            (&[(0, PLAIN), (1, ON_GROUND), (2, PLAIN)], &[&[0, 1], &[2]], &[false, false]),
            (&[(0, ON_GROUND), (1, PLAIN)], &[&[0], &[1]], &[false, false]),
            (&[(0, PLAIN), (1, STANDS), (2, ON_GROUND), (3, ON_GROUND)], &[&[0], &[2], &[3]], &[false; 3]),
            (&[(0, LIT), (1, ON_GROUND)], &[&[0], &[1]], &[true, false]),
        ];
        for (layers, stacks, lit) in cases {
            assert_eq!((stacks.iter().map(|stack| stack.to_vec()).collect(), lit.to_vec()), stacks_of(layers));
        }
    }

    /// A layer that the surface lights has a stack to itself, between the
    /// layers under and over it, but a layer that blends over a lit one
    /// blends over its colors, in one stack with it, which the surface
    /// doesn't light. A blend under a lit layer, or past a layer that
    /// stands, doesn't keep it in its stack.
    #[test]
    fn a_lit_layer_stands_alone_but_for_a_blend_over_it() {
        type Case = (&'static [(u32, Option<Draped>)], &'static [&'static [u32]], &'static [bool]);
        let cases: [Case; 4] = [
            (&[(0, PLAIN), (1, LIT), (2, PLAIN), (3, PLAIN)], &[&[0], &[1], &[2, 3]], &[false, true, false]),
            (&[(0, LIT), (1, LIT), (2, STANDS), (3, LIT)], &[&[0], &[1], &[3]], &[true, true, true]),
            (&[(0, PLAIN), (1, LIT), (2, PLAIN), (3, BLENDS), (4, LIT)], &[&[0, 1, 2, 3], &[4]], &[false, true]),
            (&[(0, BLENDS), (1, LIT), (2, STANDS), (3, BLENDS)], &[&[0], &[1], &[3]], &[false, true, false]),
        ];
        for (layers, stacks, lit) in cases {
            assert_eq!((stacks.iter().map(|stack| stack.to_vec()).collect(), lit.to_vec()), stacks_of(layers));
        }
    }

    #[test]
    fn only_mixed_blends_require_lighting_before_compositing() {
        let stacks = DrapeStacks::of([
            (0, Some(Draped::Plain(1.0))),
            (1, BLENDS),
            (2, PLAIN),
            (3, STANDS),
            (4, Some(Draped::Plain(0.5))),
            (5, Some(Draped::Blends(0.5))),
        ]);
        assert_eq!(stacks.layers(0), &[0, 1]);
        assert!(stacks.lights_before_blending(0));
        assert_eq!(stacks.lighting_mix(0), 0.0);
        assert_eq!(stacks.layers(1), &[2]);
        assert!(!stacks.lights_before_blending(1));
        assert_eq!(stacks.lighting_mix(2), 0.5);
    }

    /// Consecutive draped layers with different lighting mixes split into
    /// separate stacks so an unlit overlay (e.g. a navigation route) stays
    /// unlit above a lit basemap.
    #[test]
    fn differing_lighting_mix_splits_plain_drape_stacks() {
        let stacks = DrapeStacks::of([
            (0, Some(Draped::Plain(1.0))),
            (1, Some(Draped::Plain(1.0))),
            (2, Some(Draped::Plain(0.0))),
            (3, Some(Draped::Plain(0.5))),
        ]);
        assert_eq!(stacks.len(), 3);
        assert_eq!(stacks.layers(0), &[0, 1]);
        assert_eq!(stacks.lighting_mix(0), 1.0);
        assert_eq!(stacks.layers(1), &[2]);
        assert_eq!(stacks.lighting_mix(1), 0.0);
        assert_eq!(stacks.layers(2), &[3]);
        assert_eq!(stacks.lighting_mix(2), 0.5);
    }

    #[test]
    fn same_run_groups_only_contiguous_draped_stacks() {
        let stacks =
            DrapeStacks::of([(0, PLAIN), (1, LIT), (2, PLAIN), (3, STANDS), (4, PLAIN), (5, ON_GROUND), (6, PLAIN)]);
        assert_eq!(stacks.len(), 5);
        assert!(stacks.same_run(0, 1));
        assert!(stacks.same_run(1, 2));
        assert!(!stacks.same_run(2, 3));
        assert!(!stacks.same_run(3, 4));
    }
}
