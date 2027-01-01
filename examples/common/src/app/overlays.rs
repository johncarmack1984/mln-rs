//! Global developer tool overlays (`Tile borders`, `Tile colors` and
//! `Label boxes`) layered on top of whichever style is currently loaded.

use mln_debug_overlays::{COLLISION_BOXES_LAYER_TYPE, TILE_BOUNDARIES_LAYER_TYPE, TILE_DEBUG_COLOR_EXPRESSION};
use mln_engine::Map;
use mln_style::Edit;

use super::{ToolState, Ui};

const TOOL_COLLISION_BOXES_ID: &str = "app-tool-collision-boxes";
const TOOL_TILE_BOUNDARIES_PREFIX: &str = "app-tool-tile-boundaries-";
const TOOL_TILE_TINT_SOURCE: &str = "app-tool-tile-tint-source";
const TOOL_TILE_TINT_LAYER: &str = "app-tool-tile-tint-layer";

impl ToolState {
    pub(super) fn ui(&mut self, ui: &mut Ui<'_>) {
        if let Some(cx) = ui.switch("label-boxes", "Label boxes", &mut self.label_boxes) {
            apply_tool_overlays(cx.map, *self);
        }
        if let Some(cx) = ui.switch("inspect", "Inspect", &mut self.inspect)
            && !self.inspect
        {
            cx.set_popup(None);
        }
    }
}

/// Returns whether `layer_id` belongs to a synthetic debug overlay added by
/// [`apply_tool_overlays`], so generic feature inspection skips it.
pub(super) fn is_tool_overlay_layer(layer_id: &str) -> bool {
    layer_id == TOOL_COLLISION_BOXES_ID
        || layer_id == TOOL_TILE_TINT_LAYER
        || layer_id.starts_with(TOOL_TILE_BOUNDARIES_PREFIX)
}

/// Applies the developer tool overlays (`org.maplibre.mlnrs.plugin.tile-boundaries`, a
/// faint `org.maplibre.mlnrs.plugin.tile-debug-color` tint, and
/// `org.maplibre.mlnrs.plugin.collision-boxes`) on top of the loaded style.
pub fn apply_tool_overlays(map: &mut Map, tools: ToolState) {
    let core = map;
    if !core.style_document_loaded() {
        return;
    }
    let existing_layers: Vec<String> =
        core.style().layers().map(|l| l.id().to_owned()).filter(|id| is_tool_overlay_layer(id)).collect();
    let has_tint_source = core.style().source(TOOL_TILE_TINT_SOURCE).is_some();
    let sources: Vec<String> = if tools.tile_borders {
        core.style()
            .sources()
            .iter()
            .filter(|s| {
                s.info().name != "raster-dem"
                    && s.id() != crate::style::TERRAIN_SOURCE
                    && s.id() != TOOL_TILE_TINT_SOURCE
            })
            .map(|s| s.id().to_owned())
            .collect()
    } else {
        Vec::new()
    };
    let _ = core.edit_loaded_style(|style| {
        for id in &existing_layers {
            let _ = style.apply(Edit::RemoveLayer(id.clone()));
        }
        if has_tint_source {
            let _ = style.apply(Edit::RemoveSource(TOOL_TILE_TINT_SOURCE.to_owned()));
        }
        Ok(())
    });
    if tools.tile_colors {
        let world = mln_wire::json!({
            "type": "geojson",
            "data": {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-179.9, -85.0], [179.9, -85.0], [179.9, 85.0], [-179.9, 85.0], [-179.9, -85.0]]]
                },
                "properties": {}
            }
        })
        .to_string();
        let _ = core.add_source_json(TOOL_TILE_TINT_SOURCE, &world);
    }
    let _ = core.edit_loaded_style(|style| {
        if tools.tile_colors {
            let tint = mln_wire::json!({
                "id": TOOL_TILE_TINT_LAYER,
                "type": "fill",
                "source": TOOL_TILE_TINT_SOURCE,
                "paint": { "fill-color": [TILE_DEBUG_COLOR_EXPRESSION, 0.14] }
            })
            .to_string();
            let _ = style.add_layer_json(&tint, None);
        }
        if tools.tile_borders {
            for (index, source_id) in sources.iter().enumerate() {
                let layer_id = format!("{TOOL_TILE_BOUNDARIES_PREFIX}{index}");
                let json = mln_wire::json!({
                    "id": layer_id,
                    "type": TILE_BOUNDARIES_LAYER_TYPE,
                    "source": source_id,
                    "paint": {
                        "tile-boundaries-color": "#0F5C99",
                        "tile-boundaries-width": 1.25
                    }
                })
                .to_string();
                let _ = style.add_layer_json(&json, None);
            }
        }
        if tools.label_boxes {
            let json = mln_wire::json!({
                "id": TOOL_COLLISION_BOXES_ID,
                "type": COLLISION_BOXES_LAYER_TYPE,
            })
            .to_string();
            let _ = style.add_layer_json(&json, None);
        }
        Ok(())
    });
}

#[cfg(test)]
mod tests {
    use mln_engine::{Context, ContextOptions, MapOptions};

    use crate::app::{App, ControlValue, Panel, TapEvent};

    #[test]
    fn disabling_inspect_dismisses_the_popup_and_keeps_label_boxes() {
        let context = Context::with_registry(&ContextOptions::default(), crate::registry()).unwrap();
        let mut map = context.create_map(MapOptions::default()).unwrap();
        map.load_style_json(r#"{"version":8,"sources":{},"layers":[]}"#);
        let mut app = App::new();
        app.edit(Panel::Tools.edit("label-boxes", ControlValue::Bool(true)), &mut map);
        app.edit(Panel::Tools.edit("inspect", ControlValue::Bool(true)), &mut map);
        assert!(app.can_hover());
        let tap = TapEvent { screen: mln_engine::geo::ScreenCoordinate::default(), lng_lat: None };
        app.scene.popup = Some(crate::app::schema::popup_from_hits(tap, None, 0));

        app.edit(Panel::Tools.edit("inspect", ControlValue::Bool(false)), &mut map);
        assert!(!app.can_hover());
        assert!(app.snapshot().popup.is_none());
        assert!(map.style().layers().any(|l| l.id() == super::TOOL_COLLISION_BOXES_ID));
    }
}
