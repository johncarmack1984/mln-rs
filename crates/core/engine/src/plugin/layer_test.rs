use mln_plugin::TileId;
use mln_style::tile_id::CanonicalTileID;

use super::convert::{overscaled_tile_id, unwrapped_tile_id};
use crate::tile::{OverscaledTileID, UnwrappedTileID};

#[test]
fn tile_ids_that_are_not_tiles_are_rejected() {
    let cases = [
        (
            "overscaled_z below canonical_z",
            TileId { overscaled_z: 1, wrap: 0, canonical_z: 2, canonical_x: 0, canonical_y: 0 },
            false,
            true,
        ),
        (
            "canonical_x outside the zoom",
            TileId { overscaled_z: 1, wrap: 0, canonical_z: 1, canonical_x: 2, canonical_y: 0 },
            false,
            false,
        ),
        (
            "canonical_y outside the zoom",
            TileId { overscaled_z: 1, wrap: 0, canonical_z: 1, canonical_x: 0, canonical_y: 2 },
            false,
            false,
        ),
        (
            "canonical_z above 32",
            TileId { overscaled_z: 33, wrap: 0, canonical_z: 33, canonical_x: 0, canonical_y: 0 },
            false,
            false,
        ),
    ];
    for (name, tile, overscaled_ok, unwrapped_ok) in cases {
        assert_eq!(overscaled_tile_id(tile).is_ok(), overscaled_ok, "overscaled: {name}");
        assert_eq!(unwrapped_tile_id(tile).is_ok(), unwrapped_ok, "unwrapped: {name}");
    }
}

#[test]
fn tile_ids_that_are_tiles_are_accepted() {
    let overscaled = TileId { overscaled_z: 3, wrap: 0, canonical_z: 2, canonical_x: 3, canonical_y: 0 };
    assert_eq!(overscaled_tile_id(overscaled).unwrap(), OverscaledTileID::with_zxy(3, 0, 2, 3, 0));
    let unwrapped = TileId { overscaled_z: 2, wrap: -1, canonical_z: 2, canonical_x: 3, canonical_y: 0 };
    assert_eq!(unwrapped_tile_id(unwrapped).unwrap(), UnwrappedTileID::with_wrap(-1, CanonicalTileID::new(2, 3, 0)));
}

#[test]
fn validate_layer_desc_rejects_invalid_resource_properties() {
    use mln_plugin::{LayerDesc, LayerInput, PropertyDefault, PropertyDesc, ResourceUse};

    use crate::plugin::validate_layer_desc;

    let resource_default =
        |usage| PropertyDefault::Resource { default_url: "https://example.invalid/a", usage, kind: 0 };

    let mut paint_layout_use = PropertyDesc::paint("res", resource_default(ResourceUse::LAYOUT));
    paint_layout_use.transitions = false;
    let desc = LayerDesc { properties: &[paint_layout_use], ..LayerDesc::new("test", LayerInput::GeometryTiles) };
    assert!(validate_layer_desc(&desc).is_err());

    let mut paint_data_driven = PropertyDesc::paint("res", resource_default(ResourceUse::DRAW));
    paint_data_driven.data_driven = true;
    paint_data_driven.transitions = false;
    let desc = LayerDesc { properties: &[paint_data_driven], ..LayerDesc::new("test", LayerInput::GeometryTiles) };
    assert!(validate_layer_desc(&desc).is_err());

    let mut layout_non_geometry = PropertyDesc::layout("res", resource_default(ResourceUse::LAYOUT));
    layout_non_geometry.transitions = false;
    let desc = LayerDesc { properties: &[layout_non_geometry], ..LayerDesc::new("test", LayerInput::Frame) };
    assert!(validate_layer_desc(&desc).is_err());

    let mut paint_lays_out = PropertyDesc::paint("res", resource_default(ResourceUse::DRAW));
    paint_lays_out.paint_lays_out = true;
    paint_lays_out.transitions = false;
    let desc = LayerDesc { properties: &[paint_lays_out], ..LayerDesc::new("test", LayerInput::GeometryTiles) };
    assert!(validate_layer_desc(&desc).is_err());

    let mut paint_transitions = PropertyDesc::paint("res", resource_default(ResourceUse::DRAW));
    paint_transitions.transitions = true;
    let desc = LayerDesc { properties: &[paint_transitions], ..LayerDesc::new("test", LayerInput::GeometryTiles) };
    assert!(validate_layer_desc(&desc).is_err());
}

#[test]
fn validate_layer_desc_rejects_invalid_map_properties() {
    use mln_plugin::{LayerDesc, LayerInput, PropertyDefault, PropertyDesc, ResourceUse};

    use crate::plugin::validate_layer_desc;

    let float_default = PropertyDefault::Float(1.0);
    let map_default = PropertyDefault::Map(&float_default);
    let nested_default = PropertyDefault::Map(&map_default);
    let res_default = PropertyDefault::Resource { default_url: "", usage: ResourceUse::DRAW, kind: 0 };
    let res_map_default = PropertyDefault::Map(&res_default);

    let layout_map = PropertyDesc::layout("m", map_default);
    let desc = LayerDesc { properties: &[layout_map], ..LayerDesc::new("test", LayerInput::GeometryTiles) };
    assert!(validate_layer_desc(&desc).is_err());

    let mut paint_lays_out_map = PropertyDesc::paint("m", map_default);
    paint_lays_out_map.paint_lays_out = true;
    let desc = LayerDesc { properties: &[paint_lays_out_map], ..LayerDesc::new("test", LayerInput::GeometryTiles) };
    assert!(validate_layer_desc(&desc).is_err());

    let nested_map = PropertyDesc::paint("m", nested_default);
    let desc = LayerDesc { properties: &[nested_map], ..LayerDesc::new("test", LayerInput::GeometryTiles) };
    assert!(validate_layer_desc(&desc).is_err());

    let res_map = PropertyDesc::paint("m", res_map_default);
    let desc = LayerDesc { properties: &[res_map], ..LayerDesc::new("test", LayerInput::GeometryTiles) };
    assert!(validate_layer_desc(&desc).is_err());
}

#[test]
fn validate_layer_desc_rejects_paint_flags_on_layout_properties() {
    use mln_plugin::{LayerDesc, LayerInput, PropertyDefault, PropertyDesc};

    use crate::plugin::validate_layer_desc;

    let error = |property| {
        let desc = LayerDesc { properties: &[property], ..LayerDesc::new("test", LayerInput::GeometryTiles) };
        validate_layer_desc(&desc).err().map(mln_plugin::Error::into_message)
    };
    let size = PropertyDesc::layout("size", PropertyDefault::Float(1.0));

    assert_eq!(error(size), None);
    assert_eq!(
        error(size.with_transitions(true)).as_deref(),
        Some("property 'size': layout properties do not support transitions")
    );
    assert_eq!(
        error(PropertyDesc { paint_lays_out: true, ..size }).as_deref(),
        Some("property 'size': layout properties cannot set paint_lays_out")
    );
}

#[test]
fn validate_layer_desc_rejects_more_enum_variants_than_a_u16_indexes() {
    use mln_plugin::{LayerDesc, LayerInput, PropertyDefault, PropertyDesc};
    use mln_style::layer::dynamic::MAX_ENUM_VARIANTS;

    use crate::plugin::validate_layer_desc;

    let names: Vec<String> = (0..=MAX_ENUM_VARIANTS).map(|i| i.to_string()).collect();
    let variants: Vec<&str> = names.iter().map(String::as_str).collect();
    let error = |variants| {
        let mode = PropertyDesc::paint("mode", PropertyDefault::Enum { variants, default_index: 0 });
        let desc = LayerDesc { properties: &[mode], ..LayerDesc::new("test", LayerInput::GeometryTiles) };
        validate_layer_desc(&desc).err().map(mln_plugin::Error::into_message)
    };
    assert_eq!(error(&variants[..MAX_ENUM_VARIANTS]), None);
    assert_eq!(error(&variants).as_deref(), Some("enum property 'mode' has 65537 variants, exceeding maximum (65536)"));
}
