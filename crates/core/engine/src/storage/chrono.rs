// Durations and the monotonic clock are std::time's `Duration` and
// mln_style::time's `Instant`; this module has the wall-clock `Timestamp`.

/// A wall-clock time: a signed count of seconds since the Unix epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Timestamp(i64);

impl Timestamp {
    #[must_use]
    pub const fn from_secs(secs: i64) -> Self {
        Timestamp(secs)
    }

    #[must_use]
    pub const fn secs_since_epoch(self) -> i64 {
        self.0
    }
}

/// Returns the current wall-clock time, truncated toward zero to whole
/// seconds.
#[must_use]
pub fn now() -> Timestamp {
    let secs = match mln_style::time::SystemTime::now().duration_since(mln_style::time::UNIX_EPOCH) {
        Ok(d) => d.as_secs() as i64,
        Err(e) => -(e.duration().as_secs() as i64),
    };
    Timestamp(secs)
}

// Wall-clock formatting and parsing.

/// `gmtime_r` fields for `rfc1123`: (weekday 0 = Sunday, mday, month 0-11,
/// year, hour, minute, second).
#[cfg(any(test, not(target_family = "wasm")))]
fn gmtime(secs: i64) -> (usize, i64, usize, i64, i64, i64, i64) {
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let (hour, min, sec) = (rem / 3600, (rem % 3600) / 60, rem % 60);
    // 1970-01-01 was a Thursday.
    let wday = (days + 4).rem_euclid(7) as usize;
    // Civil from days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let mday = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (wday, mday, (month - 1) as usize, year, hour, min, sec)
}

/// Formats `timestamp` as an RFC 1123 date, e.g. "Sun, 06 Nov 1994 08:49:37
/// GMT". Formats any timestamp, including dates outside 1970..=9999.
#[cfg(any(test, not(target_family = "wasm")))]
#[must_use]
pub(crate) fn rfc1123(timestamp: Timestamp) -> String {
    const WEEK: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let (wday, mday, month, year, hour, min, sec) = gmtime(timestamp.secs_since_epoch());
    format!("{}, {:02} {} {:4} {:02}:{:02}:{:02} GMT", WEEK[wday], mday, MONTHS[month], year, hour, min, sec)
}

fn parse_u8_2(a: u8, b: u8) -> Option<u8> {
    let hi = a.checked_sub(b'0').filter(|&d| d < 10)?;
    let lo = b.checked_sub(b'0').filter(|&d| d < 10)?;
    Some(hi * 10 + lo)
}

fn parse_year_4(b: [u8; 4]) -> Option<u16> {
    Some(u16::from(parse_u8_2(b[0], b[1])?) * 100 + u16::from(parse_u8_2(b[2], b[3])?))
}

fn parse_hms(b: [u8; 8]) -> Option<(u8, u8, u8)> {
    if b[2] != b':' || b[5] != b':' {
        return None;
    }
    Some((parse_u8_2(b[0], b[1])?, parse_u8_2(b[3], b[4])?, parse_u8_2(b[6], b[7])?))
}

fn parse_month(b: [u8; 3]) -> Option<u8> {
    match &b {
        b"Jan" => Some(1),
        b"Feb" => Some(2),
        b"Mar" => Some(3),
        b"Apr" => Some(4),
        b"May" => Some(5),
        b"Jun" => Some(6),
        b"Jul" => Some(7),
        b"Aug" => Some(8),
        b"Sep" => Some(9),
        b"Oct" => Some(10),
        b"Nov" => Some(11),
        b"Dec" => Some(12),
        _ => None,
    }
}

fn is_short_weekday(b: &[u8]) -> bool {
    matches!(b, b"Sun" | b"Mon" | b"Tue" | b"Wed" | b"Thu" | b"Fri" | b"Sat")
}

fn is_long_weekday(b: &[u8]) -> bool {
    matches!(b, b"Sunday" | b"Monday" | b"Tuesday" | b"Wednesday" | b"Thursday" | b"Friday" | b"Saturday")
}

fn days_in_month(year: u16, month: u8) -> u8 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400) => 29,
        2 => 28,
        _ => 0,
    }
}

/// Days since 1970-01-01 (Howard Hinnant's inverse of `gmtime`).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// An HTTP date (`Expires`, `Last-Modified`, `Retry-After`, ...) in any of
/// the three formats RFC 9110 §5.6.7 has recipients accept: IMF-fixdate
/// ("Sun, 06 Nov 1994 08:49:37 GMT"), RFC 850 and asctime. `None` when it is
/// none of them or falls outside the years 1970 to 9999.
#[must_use]
pub(crate) fn parse_http_date(date: &str) -> Option<Timestamp> {
    let b = date.trim_ascii().as_bytes();
    let (year, mon, day, hms) = if let Ok(f) = <&[u8; 29]>::try_from(b) {
        // IMF-fixdate: "Sun, 06 Nov 1994 08:49:37 GMT"
        if !is_short_weekday(&f[..3])
            || &f[3..5] != b", "
            || f[7] != b' '
            || f[11] != b' '
            || f[16] != b' '
            || &f[25..29] != b" GMT"
        {
            return None;
        }
        (
            parse_year_4([f[12], f[13], f[14], f[15]])?,
            [f[8], f[9], f[10]],
            parse_u8_2(f[5], f[6])?,
            [f[17], f[18], f[19], f[20], f[21], f[22], f[23], f[24]],
        )
    } else if let Ok(f) = <&[u8; 24]>::try_from(b) {
        // asctime: "Sun Nov  6 08:49:37 1994"
        if !is_short_weekday(&f[..3]) || f[3] != b' ' || f[7] != b' ' || f[10] != b' ' || f[19] != b' ' {
            return None;
        }
        let day = if f[8] == b' ' { f[9].checked_sub(b'0').filter(|&d| d < 10)? } else { parse_u8_2(f[8], f[9])? };
        (
            parse_year_4([f[20], f[21], f[22], f[23]])?,
            [f[4], f[5], f[6]],
            day,
            [f[11], f[12], f[13], f[14], f[15], f[16], f[17], f[18]],
        )
    } else {
        // RFC 850: "Sunday, 06-Nov-94 08:49:37 GMT"
        let comma = b.iter().position(|&c| c == b',')?;
        let (weekday, rest) = b.split_at(comma);
        if !is_long_weekday(weekday) {
            return None;
        }
        let f = <&[u8; 24]>::try_from(rest).ok()?;
        if &f[0..2] != b", " || f[4] != b'-' || f[8] != b'-' || f[11] != b' ' || &f[20..24] != b" GMT" {
            return None;
        }
        let yy = parse_u8_2(f[9], f[10])?;
        let year = if yy < 70 { 2000 + u16::from(yy) } else { 1900 + u16::from(yy) };
        (year, [f[5], f[6], f[7]], parse_u8_2(f[2], f[3])?, [f[12], f[13], f[14], f[15], f[16], f[17], f[18], f[19]])
    };

    let month = parse_month(mon)?;
    let (hour, min, sec) = parse_hms(hms)?;
    if !(1970..=9999).contains(&year)
        || day == 0
        || day > days_in_month(year, month)
        || hour > 23
        || min > 59
        || sec > 59
    {
        return None;
    }
    let days = days_from_civil(i64::from(year), i64::from(month), i64::from(day));
    Some(Timestamp::from_secs(days * 86_400 + i64::from(hour) * 3600 + i64::from(min) * 60 + i64::from(sec)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc1123_formats_and_parses_back() {
        assert_eq!(rfc1123(Timestamp::from_secs(784_111_777)), "Sun, 06 Nov 1994 08:49:37 GMT");
        assert_eq!(rfc1123(Timestamp::from_secs(0)), "Thu, 01 Jan 1970 00:00:00 GMT");
        assert_eq!(rfc1123(Timestamp::from_secs(951_782_400)), "Tue, 29 Feb 2000 00:00:00 GMT");
        assert_eq!(
            parse_http_date(&rfc1123(Timestamp::from_secs(1_445_412_480))),
            Some(Timestamp::from_secs(1_445_412_480))
        );
    }

    #[test]
    fn an_http_date_parses_in_each_of_its_formats() {
        let date = Some(Timestamp::from_secs(784_111_777));
        assert_eq!(parse_http_date("Sun, 06 Nov 1994 08:49:37 GMT"), date);
        assert_eq!(parse_http_date("Sunday, 06-Nov-94 08:49:37 GMT"), date);
        assert_eq!(parse_http_date("Sun Nov  6 08:49:37 1994"), date);
        assert_eq!(parse_http_date("Sun Nov 16 08:49:37 1994"), Some(Timestamp::from_secs(784_975_777)));
        assert_eq!(parse_http_date("Thu, 01 Jan 1970 00:00:00 GMT"), Some(Timestamp::from_secs(0)));
        assert_eq!(parse_http_date("Tue, 29 Feb 2000 00:00:00 GMT"), Some(Timestamp::from_secs(951_782_400)));
        assert_eq!(parse_http_date("Tuesday, 29-Feb-00 00:00:00 GMT"), Some(Timestamp::from_secs(951_782_400)));
        assert_eq!(parse_http_date("Fri, 01 Jan 2100 00:00:00 GMT"), Some(Timestamp::from_secs(4_102_444_800)));
        assert_eq!(parse_http_date("Fri, 31 Dec 9999 23:59:59 GMT"), Some(Timestamp::from_secs(253_402_300_799)));
        assert_eq!(parse_http_date("Thu, 01 Jan 1960 00:00:00 GMT"), None);
        assert_eq!(parse_http_date("Sun, 06 Nov 1994 08:49:37 +0100"), None);
        assert_eq!(parse_http_date("Mon, 29 Feb 1999 00:00:00 GMT"), None);
        assert_eq!(parse_http_date("Sun, 31 Feb 1994 08:49:37 GMT"), None);
        assert_eq!(parse_http_date("Sun, 31 Apr 1994 08:49:37 GMT"), None);
        assert_eq!(parse_http_date("Sun, 00 Nov 1994 08:49:37 GMT"), None);
        assert_eq!(parse_http_date("Sun, 06 Nov 1994 24:00:00 GMT"), None);
        assert_eq!(parse_http_date("Sun, 06 Nov 1994 08:60:00 GMT"), None);
        assert_eq!(parse_http_date("Sun, 06 Nov 1994 08:49:60 GMT"), None);
        assert_eq!(parse_http_date("Xyz, 06 Nov 1994 08:49:37 GMT"), None);
        assert_eq!(parse_http_date("0"), None);
        assert_eq!(parse_http_date(""), None);
    }
}
