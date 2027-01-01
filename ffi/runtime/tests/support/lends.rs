//! The tests' `lends` layer type, whose layers lend the frame's commands to
//! a host before the frame's passes and in its translucent pass, and tell a
//! host that drew how the renderer stopped, once the GPU is done with what
//! it drew: as the layer drops, or as the style gives the layer's id a new
//! host.

use std::any::Any;
use std::sync::{Arc, LazyLock};

use mln_engine::camera::FrameTransform;
use mln_engine::draw::{AfterGpu, Draws, GpuEnd, LendAt, Lent};
use mln_engine::layer::{EvaluateCx, Evaluation, FrameTile, Layer, LayerValues, NoTiles, PrepareCx};
use mln_engine::{Registry, RegistryBuilder};
use mln_runtime::{Applied, Error, Map, Reply, RuntimeOptions};
use mln_style::layer::{Layer as StyleLayer, LayerStyle, SourceKind, StyleLayerType};
use mln_style::property::LayerSchema;

use super::TestRuntime;

/// What draws a `lends` layer, on the thread that renders the map: a
/// `prerender` before the frame's passes, a `render` in its pass, and once
/// the renderer stopped after the host drew, a `deinitialize`, or a
/// `context_lost` where its graphics objects may be gone.
pub(crate) trait LendingHost: Send + Sync + 'static {
    fn prerender(&self, _parameters: &mut PrerenderParameters<'_>) {}

    fn render(&self, _parameters: &mut RenderParameters<'_>) {}

    fn deinitialize(&self) {}

    fn context_lost(&self) {}
}

/// The frame that a host draws into.
pub(crate) struct Frame {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) transform: FrameTransform,
}

/// The frame's commands outside its passes, as the backend's
/// `CustomLayerEncoder`.
pub(crate) struct PrerenderParameters<'a> {
    pub(crate) encoder: &'a mut dyn Any,
    pub(crate) frame: &'a Frame,
}

/// The frame's pass, as the backend's `CustomLayerPass`, and the depth of
/// the map's 2D layers at the layer's place.
pub(crate) struct RenderParameters<'a> {
    pub(crate) pass: &'a mut dyn Any,
    pub(crate) frame: &'a Frame,
    pub(crate) layer_depth: f64,
}

/// The built-ins and the `lends` layer type.
fn registry() -> Arc<Registry> {
    static REGISTRY: LazyLock<Arc<Registry>> = LazyLock::new(|| {
        let mut builder = RegistryBuilder::new();
        mln_builtins::register_builtins(&mut builder).unwrap();
        builder.add_layer_type::<Lending>().unwrap();
        builder.build()
    });
    Arc::clone(&REGISTRY)
}

/// A runtime whose maps can have `lends` layers.
pub(crate) fn runtime() -> TestRuntime {
    TestRuntime(mln_runtime::Runtime::with_registry(&RuntimeOptions::default(), registry()).unwrap())
}

/// A `lends` layer named `id` that `host` draws.
pub(crate) fn layer(id: &str, host: Arc<dyn LendingHost>) -> StyleLayer {
    let style = LayerStyle::new(Arc::new(Lends), id.to_owned(), String::new()).with_extra(host);
    StyleLayer::from_style(Arc::new(style), registry().style())
}

/// Adds a `lends` layer named `id` that `host` draws above `map`'s layers.
pub(crate) fn add_layer(map: &Map, id: &str, host: impl LendingHost, reply: Reply<Applied>) -> Result<(), Error> {
    map.add_style_layer(layer(id, Arc::new(host)), None, reply)
}

#[derive(Default)]
struct Lends;

impl StyleLayerType for Lends {
    fn schema(&self) -> &LayerSchema {
        static SCHEMA: LayerSchema =
            mln_style::static_layer_schema!("lends", SourceKind::None, false, &[], &[], &[], &[]);
        &SCHEMA
    }
}

struct Lending {
    host: Option<Arc<dyn LendingHost>>,
    /// Where the host's end waits for the GPU, once it drew.
    drew: Option<AfterGpu>,
}

impl Lending {
    fn end(&mut self) {
        if let (Some(host), Some(after_gpu)) = (self.host.take(), self.drew.take()) {
            after_gpu.push(move |end| match end {
                GpuEnd::Finished => host.deinitialize(),
                GpuEnd::Lost => host.context_lost(),
            });
        }
    }
}

impl Drop for Lending {
    fn drop(&mut self) {
        self.end();
    }
}

impl Layer for Lending {
    type Style = Lends;
    type Input = NoTiles;
    type Tile = ();

    fn new(values: &LayerValues) -> Self {
        Lending { host: values.style.extra_ref::<Arc<dyn LendingHost>>().cloned(), drew: None }
    }

    fn evaluate(&mut self, cx: EvaluateCx<'_>) -> Evaluation {
        let host = cx.evaluated.style.extra_ref::<Arc<dyn LendingHost>>();
        let same = matches!((&self.host, host), (Some(drawn), Some(host)) if Arc::ptr_eq(drawn, host));
        if !same {
            self.end();
            self.host = host.cloned();
        }
        Evaluation::TRANSLUCENT
    }

    fn prepare(&mut self, _cx: &mut PrepareCx<'_, '_, Self>, _tiles: &[FrameTile<'_, Self>], out: &mut Draws) {
        out.lend(LendAt::BeforePasses).lend(LendAt::Pass);
    }

    fn lend(&mut self, _at: LendAt, lent: Lent<'_>) {
        let Some(host) = &self.host else { return };
        let Lent { raw, frame, transform, layer_depth, after_gpu } = lent;
        self.drew.get_or_insert_with(|| after_gpu.clone());
        let frame = &Frame { width: frame.size().width, height: frame.size().height, transform: *transform };
        match layer_depth {
            None => host.prerender(&mut PrerenderParameters { encoder: raw, frame }),
            Some(layer_depth) => host.render(&mut RenderParameters { pass: raw, frame, layer_depth }),
        }
    }
}
