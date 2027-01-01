//! How a label's glyphs or icon align with the map or the viewport.

use mln_style::layers::SymbolLayout;
use mln_style::types::{AlignmentType, SymbolPlacementType, TextRotationAlignmentType};

/// What a label aligns with: the map or the viewport.
#[derive(Clone, Copy, Debug, PartialEq, Eq, mln_wire::Wire)]
pub(crate) enum Alignment {
    Map,
    Viewport,
}

/// How a label pitches and rotates, once `auto` is resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq, mln_wire::Wire)]
pub(crate) struct LabelAlignment {
    pub(crate) pitch: Alignment,
    pub(crate) rotation: Alignment,
}

impl LabelAlignment {
    /// The alignment of the text of `layout`, whose `auto` alignments the
    /// layout resolved.
    #[must_use]
    pub(crate) fn text(layout: SymbolLayout<'_>) -> Self {
        LabelAlignment {
            pitch: match layout.text_pitch_alignment() {
                AlignmentType::Map => Alignment::Map,
                AlignmentType::Viewport | AlignmentType::Auto => Alignment::Viewport,
            },
            rotation: match layout.text_rotation_alignment() {
                TextRotationAlignmentType::Map => Alignment::Map,
                _ => Alignment::Viewport,
            },
        }
    }

    /// The alignment of the icons of `layout` that rotate in `rotation`:
    /// they pitch as `icon-pitch-alignment` says, or where that is `auto`,
    /// as they rotate.
    #[must_use]
    pub(crate) fn icon(layout: SymbolLayout<'_>, rotation: Alignment) -> Self {
        let pitch = match layout.icon_pitch_alignment() {
            AlignmentType::Map => Alignment::Map,
            AlignmentType::Viewport => Alignment::Viewport,
            AlignmentType::Auto => rotation,
        };
        LabelAlignment { pitch, rotation }
    }
}

/// What an icon whose `icon-rotation-alignment` is `alignment`, of a
/// layer placed as `placement`, rotates in: `auto` rotates the icons that
/// follow lines with the map.
#[must_use]
pub(crate) fn icon_rotation(alignment: AlignmentType, placement: SymbolPlacementType) -> Alignment {
    match alignment {
        AlignmentType::Viewport => Alignment::Viewport,
        AlignmentType::Auto if placement == SymbolPlacementType::Point => Alignment::Viewport,
        AlignmentType::Map | AlignmentType::Auto => Alignment::Map,
    }
}
