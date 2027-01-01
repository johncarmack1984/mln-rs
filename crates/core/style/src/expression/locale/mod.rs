//! The locale services of the locale-sensitive expressions (`collator`,
//! `resolved-locale` and `number-format`). Like the HTTP transport, they are
//! the platform's where it has them, else a crate:
//!
//! - Apple platforms: Foundation's localized string comparison and
//!   `NSLocale`, and its number and measurement formatters.
//! - Android: the framework's ICU (`android.icu`), through JNI.
//! - wasm (the browser build): the browser's `Intl.Collator` and
//!   `Intl.NumberFormat`.
//! - Everywhere else: ICU4X, with the CLDR data it compiles into the library.
//!
//! Each backend provides a `Collator` and `format_number` with the same
//! contract, documented on the backend where it falls short:
//!
//! - An empty, malformed or unsupported language tag takes the default
//!   locale: the platform's, unless [`set_default_locale`] replaced it.
//! - A collator compares at the strength the sensitivity selects: base letters
//!   only, then diacritics, then case. Which letters differ only in diacritics
//!   depends on the locale and the platform.
//! - In the browser and on Android, a collator uses the locale's search
//!   collation (ECMA-402's `usage: "search"`), made for the matching that a
//!   style mostly compares strings for. In many languages it ignores diacritics
//!   that the sort order counts as letters of their own: without diacritics,
//!   Hungarian `Győr` equals `Gyor`. Its order for `<` and `>` can differ from
//!   the sort order. Foundation has no search collations, and ICU4X's compiled
//!   data leaves them out, so a collator there uses the sort order.
//! - The `co` (collation type), `kf` (case first) and `kn` (numeric) Unicode
//!   extensions of the tag select the collator's order where the platform
//!   supports them, and a supported `co` replaces the search collation. The
//!   collator's resolved locale is the language it compares in, with the
//!   extensions it honors.
//! - A number formats with the locale's digits, separators and grouping,
//!   rounded half to even to the fraction limits, which are at most
//!   [`MAX_FRACTION_DIGITS`]. With a currency, it takes
//!   the locale's currency pattern and symbol, and the currency's digits
//!   unless the limits override them. With a unit, it takes the locale's
//!   short pattern for the unit, as `Intl.NumberFormat` does by default.

use std::sync::OnceLock;

#[cfg(all(feature = "locale", target_os = "android"))]
mod android;
#[cfg(all(feature = "locale", target_vendor = "apple"))]
mod apple;
pub(crate) mod collator;
#[cfg(all(feature = "locale", not(any(target_family = "wasm", target_vendor = "apple", target_os = "android"))))]
mod icu4x;
#[cfg(all(feature = "locale", any(target_family = "wasm", target_vendor = "apple", target_os = "android", test)))]
mod keywords;
#[cfg(feature = "locale")]
mod unit;
#[cfg(all(feature = "locale", target_family = "wasm"))]
mod web;

#[cfg(all(feature = "locale", target_os = "android"))]
pub(crate) use android::{Collator, format_number};
#[cfg(all(feature = "locale", target_vendor = "apple"))]
pub(crate) use apple::{Collator, format_number};
#[cfg(all(feature = "locale", not(any(target_family = "wasm", target_vendor = "apple", target_os = "android"))))]
pub(crate) use icu4x::{Collator, format_number};
#[cfg(feature = "locale")]
pub(crate) use unit::Unit;
#[cfg(all(feature = "locale", target_family = "wasm"))]
pub(crate) use web::{Collator, format_number};

#[cfg(not(feature = "locale"))]
#[derive(Debug)]
pub(crate) struct Collator;

#[cfg(not(feature = "locale"))]
impl Collator {
    #[expect(clippy::unused_self, reason = "matches Collator API when locale feature is enabled")]
    pub(crate) fn compare(&self, a: &str, b: &str) -> std::cmp::Ordering {
        a.cmp(b)
    }

    #[expect(clippy::unused_self, reason = "matches Collator API when locale feature is enabled")]
    pub(crate) fn resolved_locale(&self) -> &'static str {
        ""
    }
}

static DEFAULT_LOCALE: OnceLock<String> = OnceLock::new();

/// Makes the locale that a BCP 47 language tag names the default locale, in
/// place of the platform's, for the rest of the process. Call it before
/// parsing an expression: parsing evaluates constant expressions, and a
/// backend may keep the default it first read. A tag whose language the
/// platform has no data for leaves the platform's default in place.
///
/// # Errors
///
/// When the default locale was set to another tag before.
pub fn set_default_locale(tag: &str) -> Result<(), String> {
    let set = DEFAULT_LOCALE.get_or_init(|| tag.to_owned());
    if set == tag { Ok(()) } else { Err(format!("The default locale is {set} already")) }
}

/// The tag that [`set_default_locale`] set.
#[cfg(feature = "locale")]
fn default_locale_override() -> Option<&'static str> {
    DEFAULT_LOCALE.get().map(String::as_str)
}

/// What a collator tells apart beyond base letters.
#[cfg(feature = "locale")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Sensitivity {
    pub(crate) case: bool,
    pub(crate) diacritics: bool,
}

/// What `number-format` formats a number as.
#[cfg(feature = "locale")]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Style<'a> {
    Decimal,
    /// An amount of a currency, by its upper-case ISO 4217 code.
    Currency(&'a str),
    /// A measure in a unit.
    Unit(Unit),
}

/// The most fraction digits a number formats with, as in `Intl.NumberFormat`.
#[cfg(feature = "locale")]
pub(crate) const MAX_FRACTION_DIGITS: u8 = 100;

/// The fraction digit limits of a number format, as the expression gives
/// them. Each is at most [`MAX_FRACTION_DIGITS`], and a minimum given with a
/// maximum is at most that maximum.
#[cfg(any(feature = "locale", test))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct FractionDigits {
    pub(crate) min: Option<u8>,
    pub(crate) max: Option<u8>,
}

#[cfg(any(feature = "locale", test))]
impl FractionDigits {
    /// The limits `min` and `max`.
    ///
    /// # Errors
    ///
    /// When both are given and `min` is larger than `max`.
    pub(crate) fn new(min: Option<u8>, max: Option<u8>) -> Result<Self, String> {
        if let (Some(min), Some(max)) = (min, max)
            && min > max
        {
            return Err(format!(
                "min-fraction-digits must be at most max-fraction-digits, but found {min} and {max} instead."
            ));
        }
        Ok(FractionDigits { min, max })
    }

    /// The minimum and maximum, with the defaults for the omitted ones: 0
    /// and 3, or the currency's digits for currency. An omitted maximum is at
    /// least the minimum, and an omitted minimum at most the maximum.
    #[cfg_attr(
        all(target_family = "wasm", not(test)),
        expect(dead_code, reason = "Intl.NumberFormat applies the defaults itself")
    )]
    pub(crate) fn resolve(self, currency_digits: Option<u8>) -> (u8, u8) {
        let (default_min, default_max) = currency_digits.map_or((0, 3), |digits| (digits, digits));
        let max = self.max.unwrap_or_else(|| default_max.max(self.min.unwrap_or(0)));
        let min = self.min.unwrap_or(default_min).min(max);
        (min, max)
    }
}

/// A `number-format` currency as an ISO 4217 code: three ASCII letters, in
/// upper case. Empty means none.
///
/// # Errors
///
/// When the currency isn't three ASCII letters.
#[cfg(any(feature = "locale", test))]
pub(crate) fn currency_code(currency: &str) -> Result<Option<String>, String> {
    if currency.is_empty() {
        return Ok(None);
    }
    if currency.len() == 3 && currency.bytes().all(|byte| byte.is_ascii_alphabetic()) {
        Ok(Some(currency.to_ascii_uppercase()))
    } else {
        Err(format!("{currency} is not an ISO 4217 currency code"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fraction_digits_take_the_defaults() {
        assert_eq!(FractionDigits::new(None, None).unwrap().resolve(None), (0, 3));
        assert_eq!(FractionDigits::new(Some(5), None).unwrap().resolve(None), (5, 5));
        assert_eq!(FractionDigits::new(None, Some(1)).unwrap().resolve(Some(2)), (1, 1));
        assert!(FractionDigits::new(Some(4), Some(2)).is_err());
        assert_eq!(FractionDigits::new(Some(2), Some(2)).unwrap().resolve(None), (2, 2));
        assert_eq!(FractionDigits::new(None, None).unwrap().resolve(Some(0)), (0, 0));
        assert_eq!(FractionDigits::new(Some(3), None).unwrap().resolve(Some(2)), (3, 3));
    }

    #[test]
    fn currency_codes_are_three_letters() {
        assert_eq!(currency_code(""), Ok(None));
        assert_eq!(currency_code("usd"), Ok(Some("USD".to_owned())));
        assert!(currency_code("US$").is_err());
        assert!(currency_code("EURO").is_err());
    }
}
