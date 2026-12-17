//! Sample complex scripts checked by the system-font tests.

pub(crate) struct Script {
    pub(crate) language: &'static str,
    pub(crate) probe: char,
}

pub(crate) const SCRIPTS: &[Script] = &[
    Script { language: "hi", probe: '\u{0915}' },
    Script { language: "bn", probe: '\u{0995}' },
    Script { language: "pa", probe: '\u{0A15}' },
    Script { language: "gu", probe: '\u{0A95}' },
    Script { language: "or", probe: '\u{0B15}' },
    Script { language: "ta", probe: '\u{0B95}' },
    Script { language: "te", probe: '\u{0C15}' },
    Script { language: "kn", probe: '\u{0C95}' },
    Script { language: "ml", probe: '\u{0D15}' },
    Script { language: "si", probe: '\u{0D9A}' },
    Script { language: "th", probe: '\u{0E01}' },
    Script { language: "lo", probe: '\u{0E81}' },
    Script { language: "bo", probe: '\u{0F40}' },
    Script { language: "my", probe: '\u{1000}' },
    Script { language: "km", probe: '\u{1780}' },
];
