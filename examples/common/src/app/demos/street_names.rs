//! Showcase: "Street names" (`mln-rs-regex`).
//!
//! Real OpenFreeMap (OpenStreetMap) street labels rewritten live with
//! `org.maplibre.mlnrs.plugin.regex-replace` and highlighted with `org.maplibre.mlnrs.plugin.regex-match`
//! anywhere on Earth.

use mln_regex::{REGEX_MATCH_EXPRESSION, REGEX_REPLACE_EXPRESSION};

use crate::app::{Base, Demo, DemoInfo, Scene, Ui};

const HIGHLIGHT_LAYER: &str = "sn-match-lines";
const LABEL_LAYER: &str = "sn-street-labels";

pub(crate) struct StreetNames {
    naming: &'static str,
    query: String,
}

impl Default for StreetNames {
    fn default() -> Self {
        Self { naming: "short", query: "Avenue|Boulevard".to_owned() }
    }
}

impl StreetNames {
    fn active_pattern(&self) -> String {
        let trimmed = self.query.trim();
        if trimmed.is_empty() { "^$".to_owned() } else { format!("(?i){trimmed}") }
    }

    fn label_expr(&self) -> mln_wire::json::Value {
        let base = mln_wire::json!(["coalesce", ["get", "name"], ""]);
        if self.naming == "short" {
            mln_wire::json!([
                REGEX_REPLACE_EXPRESSION,
                [
                    REGEX_REPLACE_EXPRESSION,
                    [
                        REGEX_REPLACE_EXPRESSION,
                        [
                            REGEX_REPLACE_EXPRESSION,
                            [REGEX_REPLACE_EXPRESSION, base, "\\bStreet$", "St"],
                            "\\bAvenue$",
                            "Ave"
                        ],
                        "\\bBoulevard$",
                        "Blvd"
                    ],
                    "\\bRoad$",
                    "Rd"
                ],
                "\\bDrive$",
                "Dr"
            ])
        } else {
            base
        }
    }

    fn match_expr(&self) -> mln_wire::json::Value {
        mln_wire::json!([REGEX_MATCH_EXPRESSION, ["coalesce", ["get", "name"], ""], self.active_pattern()])
    }

    fn line_color_expr(&self) -> mln_wire::json::Value {
        mln_wire::json!(["case", self.match_expr(), "#0F5C99", "rgba(100, 116, 139, 0.0)"])
    }

    fn line_width_expr(&self) -> mln_wire::json::Value {
        mln_wire::json!(["case", self.match_expr(), 5.5, 0.0])
    }

    fn text_color_expr(&self) -> mln_wire::json::Value {
        mln_wire::json!(["case", self.match_expr(), "#0F5C99", "#526071"])
    }

    fn text_size_expr(&self) -> mln_wire::json::Value {
        mln_wire::json!(["case", self.match_expr(), 13.0, 11.0])
    }

    pub(crate) fn build_style_json(&self) -> String {
        mln_wire::json!({
            "version": 8,
            "name": "OpenFreeMap · Streets",
            "glyphs": "https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf",
            "sources": {
                "openmaptiles": {
                    "type": "vector",
                    "url": "https://tiles.openfreemap.org/planet"
                }
            },
            "layers": [
                {
                    "id": "bg",
                    "type": "background",
                    "paint": { "background-color": "#f4f5f7" }
                },
                {
                    "id": "parks",
                    "type": "fill",
                    "source": "openmaptiles",
                    "source-layer": "park",
                    "paint": { "fill-color": "#e2efe0" }
                },
                {
                    "id": "water",
                    "type": "fill",
                    "source": "openmaptiles",
                    "source-layer": "water",
                    "paint": { "fill-color": "#cfe2f3" }
                },
                {
                    "id": "buildings",
                    "type": "fill",
                    "source": "openmaptiles",
                    "source-layer": "building",
                    "paint": { "fill-color": "#e7ebf0" }
                },
                {
                    "id": "roads-base",
                    "type": "line",
                    "source": "openmaptiles",
                    "source-layer": "transportation",
                    "layout": { "line-cap": "round", "line-join": "round" },
                    "paint": {
                        "line-color": "#ffffff",
                        "line-width": ["interpolate", ["linear"], ["zoom"], 12, 1.5, 16, 7.5]
                    }
                },
                {
                    "id": HIGHLIGHT_LAYER,
                    "type": "line",
                    "source": "openmaptiles",
                    "source-layer": "transportation_name",
                    "layout": { "line-cap": "round", "line-join": "round" },
                    "paint": {
                        "line-color": self.line_color_expr(),
                        "line-width": self.line_width_expr(),
                        "line-opacity": 0.72
                    }
                },
                {
                    "id": LABEL_LAYER,
                    "type": "symbol",
                    "source": "openmaptiles",
                    "source-layer": "transportation_name",
                    "layout": {
                        "symbol-placement": "line",
                        "text-field": self.label_expr(),
                        "text-font": ["Noto Sans Bold"],
                        "text-size": self.text_size_expr(),
                        "text-max-angle": 30
                    },
                    "paint": {
                        "text-color": self.text_color_expr(),
                        "text-halo-color": "#ffffff",
                        "text-halo-width": 2.0
                    }
                }
            ]
        })
        .to_string()
    }

    fn update_styles(&self, cx: &mut Scene<'_>) {
        cx.set_layer_property(HIGHLIGHT_LAYER, "line-color", &self.line_color_expr().to_string());
        cx.set_layer_property(HIGHLIGHT_LAYER, "line-width", &self.line_width_expr().to_string());
        cx.set_layer_property(LABEL_LAYER, "text-field", &self.label_expr().to_string());
        cx.set_layer_property(LABEL_LAYER, "text-color", &self.text_color_expr().to_string());
        cx.set_layer_property(LABEL_LAYER, "text-size", &self.text_size_expr().to_string());
    }
}

impl Demo for StreetNames {
    fn info() -> DemoInfo {
        DemoInfo {
            id: "street-names",
            title: "Street names",
            icon: "search",
            description: "Abbreviate real street labels or highlight by search.",
            base: Base::Standalone,
        }
    }

    fn ui(&mut self, ui: &mut Ui<'_>) {
        let stat = if self.query.trim().is_empty() {
            "Live OpenFreeMap street labels · Type to highlight".to_owned()
        } else {
            format!("Live OpenFreeMap streets · matching \"{}\"", self.query.trim())
        };

        if let Some(cx) =
            ui.choice("naming", "Label style", &mut self.naming, [("full", "Market Street"), ("short", "Market St")])
        {
            self.update_styles(cx);
        }
        if let Some((v, cx)) = ui.search("query", "Find streets", &self.query, "e.g. Avenue|Boulevard or ^M") {
            self.query = v;
            self.update_styles(cx);
        }
        ui.stat("status", stat);
    }

    fn open(&mut self, cx: &mut Scene<'_>) {
        cx.load_json(self.build_style_json(), false);
        cx.top_down(37.7885, -122.4085, 14.5);
    }
}
