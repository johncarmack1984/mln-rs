use std::sync::Arc;

use crate::hash::HashMap;

/// A named asset in a plugin sprite collection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpriteAsset {
    pub url: Option<String>,
    pub options: String,
}

/// How a sprite collection resolves its images.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SpriteSource {
    /// A sprite sheet fetched from `{url}.json` and `{url}.png`.
    Sheet(String),
    /// An on-demand collection backed by a registered sprite provider plugin.
    Plugin { kind: String, template: Option<String>, assets: HashMap<String, SpriteAsset> },
}

impl Default for SpriteSource {
    fn default() -> Self {
        Self::Sheet(String::new())
    }
}

/// A sprite collection declared by a style: its id and how its images load.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sprite {
    pub id: String,
    pub source: Arc<SpriteSource>,
}

impl Sprite {
    /// A sprite sheet collection loaded from `sprite_url`.
    pub fn new(id: impl Into<String>, sprite_url: impl Into<String>) -> Self {
        Sprite { id: id.into(), source: Arc::new(SpriteSource::Sheet(sprite_url.into())) }
    }

    /// A sprite collection with an explicit [`SpriteSource`].
    pub fn from_source(id: impl Into<String>, source: SpriteSource) -> Self {
        Sprite { id: id.into(), source: Arc::new(source) }
    }

    /// How this sprite collection resolves its images.
    #[must_use]
    pub fn source(&self) -> &SpriteSource {
        &self.source
    }

    /// The sheet URL if this collection is a sprite sheet.
    #[must_use]
    pub fn sheet_url(&self) -> Option<&str> {
        match self.source.as_ref() {
            SpriteSource::Sheet(url) => Some(url.as_str()),
            SpriteSource::Plugin { .. } => None,
        }
    }

    /// Whether this collection resolves images on demand rather than from a
    /// sprite sheet.
    #[must_use]
    pub fn is_on_demand(&self) -> bool {
        !matches!(self.source.as_ref(), SpriteSource::Sheet(_))
    }
}
