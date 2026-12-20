//! The values of the style spec's property types: the enums, positions,
//! rotations, number and color arrays, variable anchor offsets and projection
//! definitions.

mod color_array;
mod enums;
mod number_array;
mod position;
mod projection_definition;
mod roof_direction;
mod rotation;
mod variable_anchor_offset_collection;

pub use color_array::ColorArray;
pub use enums::*;
pub use number_array::NumberArray;
pub use position::Position;
pub use projection_definition::{MAX_PROJECTION_NAME_LEN, ProjectionDefinition, ProjectionName};
pub(crate) use projection_definition::{
    is_interpolable_projection_name, is_namespaced_projection_name, is_plain_only_projection_name,
    is_valid_projection_name,
};
pub use roof_direction::RoofDirection;
pub use rotation::Rotation;
pub use variable_anchor_offset_collection::{AnchorOffsetPair, VariableAnchorOffsetCollection};
