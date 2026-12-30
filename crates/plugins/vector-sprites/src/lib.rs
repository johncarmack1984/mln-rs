//! Static SVG images for sprite collections.

use data_url::DataUrl;
use mln_plugin::{Error, PreparedSprite, Result, SpritePlugin, SpriteRequest, StyleImageInfo};
use resvg::{tiny_skia, usvg};
use serde::Deserialize;

pub struct Svg;

pub fn register(registrar: &mut impl mln_plugin::PluginRegistrar) -> Result<()> {
    registrar.add_sprite_plugin(Svg)
}

#[derive(Deserialize)]
struct Options {
    inline: Option<String>,
}

fn invalid(error: impl std::fmt::Display) -> Error {
    Error::invalid_argument(error.to_string())
}

impl SpritePlugin for Svg {
    fn name(&self) -> &'static str {
        "svg"
    }

    fn prepare(&self, request: SpriteRequest<'_>) -> Result<PreparedSprite> {
        let Options { inline } = serde_json::from_str(request.options).map_err(invalid)?;
        let source = match (inline.as_deref(), request.data) {
            (Some(xml), None) => xml.as_bytes(),
            (None, Some(bytes)) => bytes,
            _ => return Err(invalid("expected one SVG URL or inline document")),
        };
        if source.len() > 1024 * 1024 {
            return Err(invalid("SVG exceeds 1 MiB"));
        }
        let decoded;
        let mut xml = std::str::from_utf8(source).map_err(invalid)?;
        if xml.starts_with("data:") {
            let uri = DataUrl::process(xml).map_err(|_| invalid("invalid SVG data URI"))?;
            if !uri.mime_type().matches("image", "svg+xml") {
                return Err(invalid("expected image/svg+xml"));
            }
            (decoded, _) = uri.decode_to_vec().map_err(|_| invalid("invalid SVG data"))?;
            xml = std::str::from_utf8(&decoded).map_err(invalid)?;
        }
        render(xml, request.density)
    }
}

fn render(xml: &str, density: f32) -> Result<PreparedSprite> {
    // The host owns all file access. In particular, a downloaded document
    // cannot load a local file or recursively decode nested image documents.
    let options = usvg::Options {
        image_href_resolver: usvg::ImageHrefResolver {
            resolve_data: Box::new(|_, _, _| None),
            resolve_string: Box::new(|_, _| None),
        },
        ..Default::default()
    };
    let tree = usvg::Tree::from_str(xml, &options).map_err(invalid)?;
    let w = tree.size().width().ceil() as u32;
    let h = tree.size().height().ceil() as u32;
    if w == 0 || h == 0 || w > 1024 || h > 1024 {
        return Err(invalid("SVG dimensions outside 1..=1024 pixels"));
    }
    // Reduce the sampling density, preserving the logical size of the icon.
    let ratio = (density.ceil().clamp(1., 8.) as u32).min(1024 / w.max(h));
    let (width, height) = (w * ratio, h * ratio);
    let pixel_ratio = ratio as f32;
    let transform = tiny_skia::Transform::from_scale(pixel_ratio, pixel_ratio);
    let mut pixmap = tiny_skia::Pixmap::new(width, height).ok_or_else(|| invalid("invalid SVG size"))?;
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    Ok(PreparedSprite::Pixels { info: StyleImageInfo { width, height, pixel_ratio, sdf: false }, rgba: pixmap.take() })
}
