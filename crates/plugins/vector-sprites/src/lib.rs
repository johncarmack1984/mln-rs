//! Static SVG images for sprite collections.

use data_url::DataUrl;
use mln_plugin::{Error, PreparedSprite, Result, SpritePlugin, SpriteRequest, StyleImageInfo};
use mln_wire::json::Value;
use resvg::{tiny_skia, usvg};

pub struct Svg;

pub fn register(registrar: &mut impl mln_plugin::PluginRegistrar) -> Result<()> {
    registrar.add_sprite_plugin(Svg)
}

struct Options {
    inline: Option<String>,
    size: Option<f32>,
}

impl Options {
    fn parse(json: &str) -> Result<Self> {
        let value = mln_wire::json::parse_str(json).map_err(invalid)?;
        let obj = value.as_object().ok_or_else(|| invalid("expected JSON object"))?;
        let inline = match obj.get("inline") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_str().ok_or_else(|| invalid("expected string for inline"))?.to_owned()),
        };
        let size = match obj.get("size") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_f64().ok_or_else(|| invalid("expected number for size"))? as f32),
        };
        Ok(Self { inline, size })
    }
}

fn invalid(error: impl std::fmt::Display) -> Error {
    Error::invalid_argument(error.to_string())
}

impl SpritePlugin for Svg {
    fn name(&self) -> &'static str {
        "svg"
    }

    fn prepare(&self, request: SpriteRequest<'_>) -> Result<PreparedSprite> {
        let Options { inline, size } = Options::parse(request.options)?;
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
        render(xml, request.density, size)
    }
}

fn render(xml: &str, density: f32, target_size: Option<f32>) -> Result<PreparedSprite> {
    if let Some(target) = target_size
        && !(1.0..=1024.0).contains(&target)
    {
        return Err(invalid("SVG size outside 1..=1024 pixels"));
    }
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
    let svg = tree.size();
    let fit = target_size.map_or(1.0, |target| target / svg.width().max(svg.height()));
    let (w, h) = match target_size {
        Some(target) if svg.width() >= svg.height() => (target.ceil() as u32, (svg.height() * fit).ceil() as u32),
        Some(target) => ((svg.width() * fit).ceil() as u32, target.ceil() as u32),
        None => (svg.width().ceil() as u32, svg.height().ceil() as u32),
    };
    if w == 0 || h == 0 || w > 1024 || h > 1024 {
        return Err(invalid("SVG dimensions outside 1..=1024 pixels"));
    }
    // Reduce the sampling density, preserving the logical size of the icon.
    let ratio = (density.ceil().clamp(1., 8.) as u32).min(1024 / w.max(h));
    let (width, height) = (w * ratio, h * ratio);
    let pixel_ratio = ratio as f32;
    let scale = fit * pixel_ratio;
    let transform = if target_size.is_some() {
        let tx = ((width as f32 - svg.width() * scale) * 0.5).max(0.0);
        let ty = ((height as f32 - svg.height() * scale) * 0.5).max(0.0);
        tiny_skia::Transform::from_scale(scale, scale).post_translate(tx, ty)
    } else {
        tiny_skia::Transform::from_scale(scale, scale)
    };
    let mut pixmap = tiny_skia::Pixmap::new(width, height).ok_or_else(|| invalid("invalid SVG size"))?;
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    Ok(PreparedSprite::Pixels { info: StyleImageInfo { width, height, pixel_ratio, sdf: false }, rgba: pixmap.take() })
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECT_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 480"><rect width="640" height="480" fill="#2563eb"/></svg>"##;
    const HUGE_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="2048" height="2048"><circle cx="1024" cy="1024" r="1024" fill="#16a34a"/></svg>"##;

    fn prepare_info(svg: &str, options: &str, density: f32) -> StyleImageInfo {
        let PreparedSprite::Pixels { info, rgba } =
            Svg.prepare(SpriteRequest { name: "test", options, data: Some(svg.as_bytes()), density }).unwrap()
        else {
            unreachable!("expected pixels");
        };
        assert_eq!(rgba.len(), info.width as usize * info.height as usize * 4);
        assert!(rgba.as_chunks::<4>().0.iter().any(|px| px[3] > 0), "expected visible ink");
        info
    }

    #[test]
    fn size_option_preserves_aspect_ratio_and_logical_dimensions_across_densities() {
        for density in [1.0, 2.0, 4.0, 8.0] {
            let info = prepare_info(RECT_SVG, r#"{"size":36}"#, density);
            assert_eq!(info.pixel_ratio, density);
            assert_eq!(info.width, 36 * density as u32);
            assert_eq!(info.height, 27 * density as u32);
        }
    }

    #[test]
    fn size_option_scales_down_large_viewboxes() {
        assert!(
            Svg.prepare(SpriteRequest { name: "huge", options: "{}", data: Some(HUGE_SVG.as_bytes()), density: 1.0 })
                .is_err()
        );
        let info = prepare_info(HUGE_SVG, r#"{"size":32}"#, 3.0);
        assert_eq!((info.width, info.height, info.pixel_ratio), (96, 96, 3.0));
    }

    #[test]
    fn size_option_preserves_requested_scale_for_thin_aspect_ratios() {
        let thin = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 4"><rect width="100" height="4" fill="#ef4444"/></svg>"##;
        let PreparedSprite::Pixels { info, rgba } = Svg
            .prepare(SpriteRequest {
                name: "thin",
                options: r#"{"size":36}"#,
                data: Some(thin.as_bytes()),
                density: 1.0,
            })
            .unwrap()
        else {
            unreachable!("expected pixels");
        };
        assert_eq!((info.width, info.height, info.pixel_ratio), (36, 2, 1.0));
        // Both leftmost and rightmost columns carry ink (drawn at full 36px width).
        let pixels = rgba.as_chunks::<4>().0;
        assert!((0..2).any(|y| pixels[y * 36][3] > 0));
        assert!((0..2).any(|y| pixels[y * 36 + 35][3] > 0));
    }

    #[test]
    fn invalid_size_option_is_rejected() {
        for options in [r#"{"size":0}"#, r#"{"size":-4}"#, r#"{"size":1025}"#] {
            assert!(
                Svg.prepare(SpriteRequest { name: "bad", options, data: Some(RECT_SVG.as_bytes()), density: 1.0 })
                    .is_err(),
                "expected {options} to fail"
            );
        }
    }
}
