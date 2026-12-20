use std::io::{self, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;

use crate::storage::response::{Reason, ResourceError, Response};

/// The path bytes as they are (POSIX paths are bytes; on other platforms
/// paths are Unicode, so invalid UTF-8 is an error).
#[cfg_attr(unix, expect(clippy::unnecessary_wraps, reason = "only a non-Unix path can fail to convert"))]
pub(crate) fn path_from_utf8(path: &[u8]) -> Result<PathBuf, String> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        Ok(PathBuf::from(std::ffi::OsStr::from_bytes(path)))
    }
    #[cfg(not(unix))]
    {
        String::from_utf8(path.to_vec()).map(PathBuf::from).map_err(|_| "Invalid UTF-8 in path".to_owned())
    }
}

/// Percent-decodes the path portion of a local URL (`file://` or `mbtiles://`),
/// stripping the leading `/` before a Windows drive letter (e.g. `/C:/...`).
pub(crate) fn decode_url_path(raw: &str) -> Vec<u8> {
    #[cfg_attr(not(windows), expect(unused_mut, reason = "only Windows edits the path"))]
    let mut path: Vec<u8> = percent_encoding::percent_decode_str(raw).collect();
    #[cfg(windows)]
    {
        // file:///C:/path (and mbtiles:///C:/path) minus the scheme is /C:/path,
        // which Windows rejects as a path.
        if path.first() == Some(&b'/') && path.get(1).is_some_and(u8::is_ascii_alphabetic) && path.get(2) == Some(&b':')
        {
            path.remove(0);
        }
    }
    path
}

/// The file at `path`, read as [`read_range`] reads it.
#[cfg(test)]
pub(crate) fn read_file(path: &std::path::Path, data_range: Option<(u64, u64)>) -> io::Result<Vec<u8>> {
    read_range(std::fs::File::open(path)?, data_range)
}

type RangeRead = Result<(Vec<u8>, Option<u64>), (io::Error, Option<u64>)>;

/// All of `file`, or the bytes `first..=last` of `data_range`, as an HTTP
/// range request reads a resource: a range that runs past the end is the
/// bytes up to the end, and one that starts at or past the end, or ends
/// before it starts, fails with [`io::ErrorKind::InvalidInput`]. Ranged reads
/// also carry the file's total length, including when `first >= len`.
fn read_range_with_size(mut file: impl Read + Seek, data_range: Option<(u64, u64)>) -> RangeRead {
    let mut data = Vec::new();
    let Some((first, last)) = data_range else {
        file.read_to_end(&mut data).map_err(|e| (e, None))?;
        return Ok((data, None));
    };
    if last < first {
        return Err((
            io::Error::new(io::ErrorKind::InvalidInput, format!("the range {first}-{last} is inverted")),
            None,
        ));
    }
    let len = file.seek(SeekFrom::End(0)).map_err(|e| (e, None))?;
    if first >= len {
        return Err((
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("the range {first}-{last} starts past the end, {len} bytes"),
            ),
            Some(len),
        ));
    }
    file.seek(SeekFrom::Start(first)).map_err(|e| (e, Some(len)))?;
    // The range holds `last - first + 1` bytes, of which the file has the
    // ones before its end.
    file.take((last - first).saturating_add(1)).read_to_end(&mut data).map_err(|e| (e, Some(len)))?;
    Ok((data, Some(len)))
}

#[cfg(test)]
pub(crate) fn read_range(file: impl Read + Seek, data_range: Option<(u64, u64)>) -> io::Result<Vec<u8>> {
    read_range_with_size(file, data_range).map(|(data, _)| data).map_err(|(e, _)| e)
}

/// Reads `file` (or `data_range`) into a [`Response`], setting `total_size` on
/// ranged reads—including when the range starts at or past EOF.
pub(crate) fn range_response(file: impl Read + Seek, data_range: Option<(u64, u64)>, error_prefix: &str) -> Response {
    match read_range_with_size(file, data_range) {
        Ok((data, total_size)) => Response { total_size, ..Response::ok(Arc::new(data)) },
        Err((e, total_size)) => Response {
            total_size,
            ..Response::error(ResourceError::new(Reason::Other, format!("{error_prefix}: {e}")))
        },
    }
}

/// The file at `path`, or `data_range`'s bytes of it, or the error that
/// reading it ran into.
pub(crate) fn local_file_response(path: &[u8], data_range: Option<(u64, u64)>) -> Response {
    let path_display = String::from_utf8_lossy(path).into_owned();
    let path = match path_from_utf8(path) {
        Ok(path) => path,
        Err(message) => return Response::error(ResourceError::new(Reason::Other, message)),
    };

    // Open directly to avoid a TOCTOU metadata check; inspect metadata on the
    // open handle so directories are reported as not found.
    let file = match std::fs::File::open(&path) {
        Ok(file) => file,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            return Response::not_found(format!("Cannot find file {path_display}"));
        }
        Err(e) if e.kind() == io::ErrorKind::IsADirectory => {
            return Response::not_found(format!("Cannot read directory {path_display}"));
        }
        #[cfg(windows)]
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied && std::fs::metadata(&path).is_ok_and(|m| m.is_dir()) => {
            return Response::not_found(format!("Cannot read directory {path_display}"));
        }
        Err(e) => {
            return Response::error(ResourceError::new(Reason::Other, format!("Cannot read file {path_display}: {e}")));
        }
    };

    if file.metadata().is_ok_and(|metadata| metadata.is_dir()) {
        return Response::not_found(format!("Cannot read directory {path_display}"));
    }

    range_response(file, data_range, &format!("Cannot read file {path_display}"))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    /// Reads and seeks as its cursor does, but fails every read after its
    /// first `good` bytes.
    struct Failing {
        cursor: Cursor<Vec<u8>>,
        good: u64,
    }

    impl Read for Failing {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let left = self.good.saturating_sub(self.cursor.position());
            if left == 0 {
                return Err(io::Error::other("unreadable"));
            }
            let len = buffer.len().min(usize::try_from(left).unwrap_or(usize::MAX));
            self.cursor.read(&mut buffer[..len])
        }
    }

    impl Seek for Failing {
        fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
            self.cursor.seek(position)
        }
    }

    #[test]
    fn a_read_error_fails_the_read() {
        let failing = || Failing { cursor: Cursor::new(b"0123456789".to_vec()), good: 4 };
        assert_eq!("unreadable", read_range(failing(), None).unwrap_err().to_string());
        assert_eq!("unreadable", read_range(failing(), Some((2, 8))).unwrap_err().to_string());
        assert_eq!(b"123", &read_range(failing(), Some((1, 3))).unwrap()[..]);
    }

    #[test]
    fn a_range_reads_its_bytes_up_to_the_end() {
        let file = || Cursor::new(b"0123456789".to_vec());
        assert_eq!(b"0123456789", &read_range(file(), None).unwrap()[..]);
        assert_eq!(b"234", &read_range(file(), Some((2, 4))).unwrap()[..]);
        assert_eq!(b"9", &read_range(file(), Some((9, 9))).unwrap()[..]);
        assert_eq!(b"89", &read_range(file(), Some((8, 20))).unwrap()[..]);
        assert_eq!(b"0123456789", &read_range(file(), Some((0, u64::MAX))).unwrap()[..]);
        for range in [(10, 10), (11, 20), (5, 4)] {
            assert_eq!(io::ErrorKind::InvalidInput, read_range(file(), Some(range)).unwrap_err().kind(), "{range:?}");
        }
        assert_eq!(io::ErrorKind::InvalidInput, read_range(Cursor::new(Vec::new()), Some((0, 0))).unwrap_err().kind());
    }
}
