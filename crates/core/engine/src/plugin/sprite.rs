//! The native and isolated adapters both record into one engine draw group.

use mln_plugin::{PreparedSprite, Result, SpritePlugin, SpriteRenderCx, SpriteRequest, StyleImageInfo};

use super::layer::resources::EngineResources;
use crate::draw::{Group, Resources};

pub trait SpriteProvider: Send + Sync + 'static {
    fn name(&self) -> &str;
    fn prepare(&self, request: SpriteRequest<'_>) -> Result<PreparedSprite>;
    fn create(&self, info: StyleImageInfo, recipe: &[u8]) -> Result<Box<dyn SpriteRenderer>>;
}

pub struct SpriteResult {
    pub pixels: Option<Vec<u8>>,
    pub delay: Option<u64>,
}

pub trait SpriteRenderer {
    fn render(&mut self, time: Option<i64>, resources: &mut Resources<'_>, group: &mut Group) -> Result<SpriteResult>;
}

impl<P: SpritePlugin> SpriteProvider for P {
    fn name(&self) -> &str {
        SpritePlugin::name(self)
    }
    fn prepare(&self, request: SpriteRequest<'_>) -> Result<PreparedSprite> {
        SpritePlugin::prepare(self, request)
    }
    fn create(&self, info: StyleImageInfo, recipe: &[u8]) -> Result<Box<dyn SpriteRenderer>> {
        Ok(Box::new(Native(self.create_instance(info, recipe)?)))
    }
}

struct Native(Box<dyn mln_plugin::SpriteInstance>);
impl SpriteRenderer for Native {
    fn render(&mut self, time: Option<i64>, resources: &mut Resources<'_>, group: &mut Group) -> Result<SpriteResult> {
        let mut allocator = EngineResources { inner: resources };
        let mut cx = SpriteRenderCx::new(
            time,
            mln_plugin::Resources::from_backend(&mut allocator),
            mln_plugin::DrawGroup::from_backend(group),
        );
        self.0.render(&mut cx)?;
        let (pixels, delay) = cx.finish()?;
        Ok(SpriteResult { pixels, delay })
    }
}
