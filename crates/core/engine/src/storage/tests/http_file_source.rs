// The HTTP transport against a local HTTP server (httpmock), and over a
// transport of the test's that holds its transfers.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;

use httpmock::MockServer;
use parking_lot::Mutex;

use super::watch;
use crate::storage::chrono::{Timestamp, now, rfc1123};
use crate::storage::http_transport::{
    HttpTransport, RawResponse, TransferRequest, USER_AGENT, default_transport, same_origin,
};
use crate::storage::request::Request;
use crate::storage::resource::{Kind, LoadingMethod, Prior, Resource, TileFormat};
use crate::storage::response::{Reason, Response, ResponseBody};

fn transport() -> Arc<dyn HttpTransport> {
    default_transport(&Arc::from(USER_AGENT))
}

fn data(res: &Response) -> &[u8] {
    res.data().map(|d| d.as_slice()).expect("data")
}

/// What a response carries: its data, no content, absent tile, or error.
#[derive(Debug, PartialEq)]
enum Outcome<'a> {
    Data(&'a str),
    NoContent,
    AbsentTile,
    Error(Reason, &'a str),
}

/// Loads `resource` through `transport` with the host's `headers`, and returns
/// the response.
fn answer_with(transport: &dyn HttpTransport, resource: &Resource, headers: &[(&str, &str)]) -> Response {
    let (answered, answer) = std::sync::mpsc::channel();
    let (_request, responder) = Request::once(move |response| {
        let _ = answered.send(response);
    });
    let headers = headers.iter().map(|(name, value)| ((*name).to_owned(), (*value).to_owned())).collect();
    transport.start(TransferRequest::new(resource.clone(), headers, responder));
    answer.recv().expect("an answer")
}

/// Loads `resource` through `transport`, and returns the response.
fn answer_transport(transport: &dyn HttpTransport, resource: &Resource) -> Response {
    answer_with(transport, resource, &[])
}

/// Loads `url` through `transport`, and returns the response.
fn load_once(transport: &dyn HttpTransport, kind: Kind, url: String) -> Response {
    answer_transport(transport, &Resource::new(kind, url))
}

/// Loads the style at `url` through `transport` with the host's `headers`, and
/// returns the response.
fn load_with(transport: &dyn HttpTransport, url: String, headers: &[(&str, &str)]) -> Response {
    answer_with(transport, &Resource::new(Kind::Style, url), headers)
}

#[test]
fn a_status_becomes_data_no_content_or_an_error() {
    let cases = [
        (200, Kind::Unknown, "Hello World!", Outcome::Data("Hello World!")),
        (200, Kind::Unknown, "", Outcome::Data("")),
        (204, Kind::Unknown, "", Outcome::NoContent),
        (404, Kind::Tile, "", Outcome::AbsentTile),
        (404, Kind::Unknown, "", Outcome::Error(Reason::NotFound, "HTTP status code 404")),
        (500, Kind::Unknown, "Server Error!", Outcome::Error(Reason::Server, "HTTP status code 500")),
    ];
    for (status, kind, body, expected) in cases {
        let server = MockServer::start();
        server.mock(|when, then| {
            when.method("GET").path("/test");
            then.status(status).body(body);
        });

        let res = answer_transport(&*transport(), &Resource::new(kind, server.url("/test")));
        let outcome = match &res.body {
            ResponseBody::Data(bytes) => Outcome::Data(std::str::from_utf8(bytes).unwrap()),
            ResponseBody::NoContent => Outcome::NoContent,
            ResponseBody::AbsentTile => Outcome::AbsentTile,
            ResponseBody::Error(error) => Outcome::Error(error.reason, &error.message),
            ResponseBody::NotModified => panic!("{status}: unexpected NotModified: {res:?}"),
        };
        assert_eq!(expected, outcome, "{status} {kind:?}");
        if res.is_error() {
            assert_eq!(None, res.caching.expires, "an error has no caching rules: {status}");
        } else {
            // Without caching headers, a response is stale at once.
            assert!(res.caching.expires.is_some_and(|expires| expires <= now()), "{status}");
            assert!(!res.caching.must_revalidate && res.modified.is_none() && res.etag.is_none(), "{status}");
        }
    }
}

/// Keeps the transfers it starts, for the test to finish.
#[derive(Default)]
struct Held(Mutex<Vec<TransferRequest>>);

impl HttpTransport for Held {
    fn start(&self, request: TransferRequest) {
        self.0.lock().push(request);
    }
}

/// A request dropped while its transfer is in flight is never answered;
/// the transport goes on answering others.
#[test]
fn a_dropped_request_is_not_answered() {
    let held = Arc::new(Held::default());
    let resource = Resource::new(Kind::Unknown, "http://example.invalid/test".to_owned());
    let (answered, answers) = std::sync::mpsc::channel();
    let (dropped_transfer, dropped) = TransferRequest::answered(resource.clone(), {
        let answered = answered.clone();
        move |res| {
            let _ = answered.send(("dropped", res));
        }
    });
    let (kept_transfer, _kept) = TransferRequest::answered(resource, move |res| {
        let _ = answered.send(("kept", res));
    });
    held.start(dropped_transfer);
    held.start(kept_transfer);
    drop(dropped);

    // `finish` sends to the callback on this thread, so every answer is in
    // once the transfers have finished.
    let transfers = std::mem::take(&mut *held.0.lock());
    assert_eq!(2, transfers.len());
    for transfer in transfers {
        let body = Ok(b"Hello World!".to_vec());
        transfer.finish(Ok(RawResponse { status: 200, headers: Vec::new(), body, stale: false }));
    }
    let answers: Vec<_> = answers.try_iter().map(|(request, res)| (request, res.data().cloned())).collect();
    assert_eq!(vec![("kept", Some(Arc::new(b"Hello World!".to_vec())))], answers);
}

#[test]
fn a_range_request_returns_its_bytes() {
    let server = MockServer::start();
    server.mock(|when, then| {
        when.method("GET").path("/test").header("Range", "bytes=3-8");
        then.status(206).header("Content-Range", "bytes 3-8/12").body("lo Wor");
    });
    let mut resource = Resource::new(Kind::Unknown, server.url("/test"));
    resource.data_range = Some((3, 8));

    let res = answer_transport(&*transport(), &resource);
    assert_eq!(res.total_size, Some(12));
    assert_eq!((None, b"lo Wor".as_slice()), (res.error_ref(), data(&res)));
}

/// A server that ignores `Range` and answers 200 fails as soon as its
/// headers arrive, without waiting for (or reading) the body.
#[test]
fn a_200_to_a_range_request_fails_before_reading_the_body() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        let mut buffer = [0; 1024];
        while !request.ends_with(b"\r\n\r\n") {
            let read = stream.read(&mut buffer).unwrap();
            assert_ne!(read, 0, "the request ended early");
            request.extend_from_slice(&buffer[..read]);
        }
        let head = String::from_utf8_lossy(&request).to_ascii_lowercase();
        assert!(head.contains("\r\nrange: bytes=3-8\r\n"), "{head}");
        // Promise a 1 TiB body and send only a 2 KiB opening chunk (enough for
        // NSURLSession's MIME sniffer to deliver `didReceiveResponse:`): a
        // transport that waits for the body before checking the status hangs
        // until timeout or OOMs.
        let mut head_and_prefix =
            b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: 1099511627776\r\n\r\n"
                .to_vec();
        head_and_prefix.resize(head_and_prefix.len() + 2048, 0);
        stream.write_all(&head_and_prefix).unwrap();
        stream.flush().unwrap();
        // Wait for the client to drop the connection rather than sending the body.
        while stream.read(&mut buffer).is_ok_and(|read| read != 0) {}
    });

    let transport = transport();
    let mut resource = Resource::new(Kind::Unknown, format!("http://{addr}/archive.pmtiles"));
    resource.data_range = Some((3, 8));

    let res = answer_transport(&*transport, &resource);
    let error = res.error_ref().expect("error");
    assert_eq!(Reason::Other, error.reason, "{error:?}");
    assert!(error.message.contains("Range"), "{}", error.message);
    assert!(res.data().is_none());
    assert_eq!(None, res.caching.expires);
    // The connection closed without dropping the transport.
    server.join().unwrap();
    drop(transport);
}

#[test]
fn a_response_takes_its_validators_and_expiry_from_its_headers() {
    let server = MockServer::start();
    server.mock(|when, then| {
        when.method("GET").path("/test");
        then.status(200)
            .header("Last-Modified", rfc1123(Timestamp::from_secs(1_420_794_326)))
            .header("Expires", rfc1123(Timestamp::from_secs(2_000_000_000)))
            .header("ETag", "foo")
            .body("Hello World!");
    });

    let res = answer_transport(&*transport(), &Resource::new(Kind::Unknown, server.url("/test")));
    assert_eq!((None, b"Hello World!".as_slice()), (res.error_ref(), data(&res)));
    let expires = res.caching.expires.expect("expires").secs_since_epoch();
    assert!((expires - 2_000_000_000).abs() < 2, "expires at the Expires date");
    assert_eq!((Some(Timestamp::from_secs(1_420_794_326)), Some("foo")), (res.modified, res.etag.as_deref()));
}

const TOKEN_HEADER: &str = "X-Test-Token";
const TOKEN_VALUE: &str = "secret-token";

const TOKEN: &[(&str, &str)] = &[(TOKEN_HEADER, TOKEN_VALUE)];

#[test]
fn a_request_sends_the_hosts_headers() {
    let server = MockServer::start();
    let with_token = server.mock(|when, then| {
        when.method("GET").path("/with-token.json").header(TOKEN_HEADER, TOKEN_VALUE);
        then.status(200).body("with token");
    });
    let without = server.mock(|when, then| {
        when.method("GET").path("/without.json").header_missing(TOKEN_HEADER);
        then.status(200).body("without");
    });
    let transport = transport();

    let res = load_with(&*transport, server.url("/with-token.json"), TOKEN);
    assert!(!res.is_error());
    assert_eq!(b"with token", data(&res));

    let res = load_once(&*transport, Kind::Style, server.url("/without.json"));
    assert!(!res.is_error());
    assert_eq!(b"without", data(&res));
    with_token.assert_calls(1);
    without.assert_calls(1);
}

#[test]
fn a_redirect_keeps_headers_only_within_the_origin() {
    let other = MockServer::start();
    let elsewhere = other.mock(|when, then| {
        when.method("GET").path("/elsewhere.json").header_missing(TOKEN_HEADER);
        then.status(200).body("elsewhere");
    });
    let server = MockServer::start();
    server.mock(|when, then| {
        when.method("GET").path("/same-origin.json").header(TOKEN_HEADER, TOKEN_VALUE);
        then.status(302).header("Location", "/redirected.json");
    });
    let redirected = server.mock(|when, then| {
        when.method("GET").path("/redirected.json").header(TOKEN_HEADER, TOKEN_VALUE);
        then.status(200).body("redirected");
    });
    server.mock(|when, then| {
        when.method("GET").path("/cross-origin.json").header(TOKEN_HEADER, TOKEN_VALUE);
        then.status(302).header("Location", other.url("/elsewhere.json"));
    });
    let transport = transport();

    let res = load_with(&*transport, server.url("/same-origin.json"), TOKEN);
    assert!(!res.is_error());
    assert_eq!(b"redirected", data(&res));
    redirected.assert_calls(1);

    let res = load_with(&*transport, server.url("/cross-origin.json"), TOKEN);
    assert!(!res.is_error());
    assert_eq!(b"elsewhere", data(&res));
    elsewhere.assert_calls(1);
}

const MLT_ACCEPT: &str = "application/vnd.maplibre-tile, */*;q=0.1";

fn mlt_tile(url: &str) -> Resource {
    Resource::tile(url, 1.0, 0, 0, 0, mln_style::tileset::Scheme::Xyz, TileFormat::Mlt, LoadingMethod::All)
}

#[test]
fn a_tile_accepts_its_format_past_a_redirect_that_drops_the_hosts_headers() {
    let other = MockServer::start();
    let elsewhere = other.mock(|when, then| {
        when.method("GET").path("/elsewhere.mlt").header("Accept", MLT_ACCEPT).header_missing(TOKEN_HEADER);
        then.status(200).body("elsewhere");
    });
    let server = MockServer::start();
    server.mock(|when, then| {
        when.method("GET").path("/tile.mlt").header("Accept", MLT_ACCEPT).header(TOKEN_HEADER, TOKEN_VALUE);
        then.status(302).header("Location", other.url("/elsewhere.mlt"));
    });
    let res = answer_with(&*transport(), &mlt_tile(&server.url("/tile.mlt")), TOKEN);
    assert!(!res.is_error());
    assert_eq!(b"elsewhere", data(&res));
    elsewhere.assert_calls(1);
}

#[test]
fn a_hosts_accept_replaces_a_tiles() {
    let server = MockServer::start();
    let custom = server.mock(|when, then| {
        when.method("GET").path("/tile.mlt").header("Accept", "application/x-custom");
        then.status(200).body("custom");
    });
    let accept = [("Accept", "application/x-custom")];
    let res = answer_with(&*transport(), &mlt_tile(&server.url("/tile.mlt")), &accept);
    assert!(!res.is_error());
    assert_eq!(b"custom", data(&res));
    custom.assert_calls(1);
}

#[test]
fn a_hosts_accept_is_not_leaked_across_a_cross_origin_redirect() {
    let other = MockServer::start();
    let tile_elsewhere = other.mock(|when, then| {
        when.method("GET").path("/elsewhere.mlt").header("Accept", MLT_ACCEPT);
        then.status(200).body("tile-elsewhere");
    });
    let leaked_style = other.mock(|when, then| {
        when.method("GET").path("/elsewhere.json").header("Accept", "application/x-secret");
        then.status(500).body("leaked");
    });
    let style_elsewhere = other.mock(|when, then| {
        when.method("GET").path("/elsewhere.json");
        then.status(200).body("style-elsewhere");
    });
    let server = MockServer::start();
    server.mock(|when, then| {
        when.method("GET").path("/tile.mlt").header("Accept", "application/x-secret");
        then.status(302).header("Location", other.url("/elsewhere.mlt"));
    });
    server.mock(|when, then| {
        when.method("GET").path("/style.json").header("Accept", "application/x-secret");
        then.status(302).header("Location", other.url("/elsewhere.json"));
    });

    let transport = transport();
    let custom_accept = [("Accept", "application/x-secret")];

    let res = answer_with(&*transport, &mlt_tile(&server.url("/tile.mlt")), &custom_accept);
    assert!(!res.is_error());
    assert_eq!(b"tile-elsewhere", data(&res));
    tile_elsewhere.assert_calls(1);

    let res = load_with(&*transport, server.url("/style.json"), &custom_accept);
    assert!(!res.is_error());
    assert_eq!(b"style-elsewhere", data(&res));
    leaked_style.assert_calls(0);
    style_elsewhere.assert_calls(1);
}

/// The platform's transport hands the builder the response's `Content-Type`,
/// which it warns of on the thread the transfer ends on.
#[test]
fn a_tile_served_as_the_other_vector_format_warns_over_the_default_transport() {
    let server = MockServer::start();
    server.mock(|when, then| {
        when.method("GET").path("/tile.mlt");
        then.status(200).header("Content-Type", "application/x-protobuf").body("tile");
    });
    let url = server.url("/tile.mlt");
    let (warned, warnings) = std::sync::mpsc::channel();
    let _unwatch = watch({
        let url = url.clone();
        move |fields| {
            if fields.contains("content type isn't the tileset's tile format") && fields.contains(&url) {
                let _ = warned.send(());
            }
        }
    });

    let res = answer_transport(&*transport(), &mlt_tile(&url));
    assert!(!res.is_error());
    // The warning comes before the answer.
    assert_eq!(1, warnings.try_iter().count());
}

#[test]
fn user_agent_defaults_follow_redirects_and_the_hosts_stay_same_origin() {
    let other = MockServer::start();
    let elsewhere = other.mock(|when, then| {
        when.method("GET").path("/elsewhere.json").header("User-Agent", "RuntimeApp/1.0");
        then.status(200).body("elsewhere");
    });
    let server = MockServer::start();
    let direct = server.mock(|when, then| {
        when.method("GET").path("/default.json").header("User-Agent", "RuntimeApp/1.0");
        then.status(200).body("default");
    });
    server.mock(|when, then| {
        when.method("GET").path("/same-origin.json").header("User-Agent", "OverrideApp/2.0");
        then.status(302).header("Location", "/redirected.json");
    });
    let redirected = server.mock(|when, then| {
        when.method("GET").path("/redirected.json").header("User-Agent", "OverrideApp/2.0");
        then.status(200).body("redirected");
    });
    server.mock(|when, then| {
        when.method("GET").path("/cross-origin.json").header("User-Agent", "OverrideApp/2.0");
        then.status(302).header("Location", other.url("/elsewhere.json"));
    });

    let transport = default_transport(&Arc::from("RuntimeApp/1.0"));
    let res = load_once(&*transport, Kind::Style, server.url("/default.json"));
    assert!(!res.is_error());
    assert_eq!(b"default", data(&res));
    direct.assert_calls(1);

    let user_agent = [("User-Agent", "OverrideApp/2.0")];
    let res = load_with(&*transport, server.url("/same-origin.json"), &user_agent);
    assert!(!res.is_error());
    assert_eq!(b"redirected", data(&res));
    redirected.assert_calls(1);

    let res = load_with(&*transport, server.url("/cross-origin.json"), &user_agent);
    assert!(!res.is_error());
    assert_eq!(b"elsewhere", data(&res));
    elsewhere.assert_calls(1);
}

#[test]
fn origins_compare_scheme_host_and_effective_port() {
    assert!(same_origin("https://EXAMPLE.test/a", "https://example.test:443/b"));
    assert!(same_origin("http://example.test?a", "http://user@example.test:80#b"));
    assert!(same_origin("http://[::1]:8080/a", "http://[::1]:8080/b"));
    assert!(!same_origin("http://example.test/a", "https://example.test/b"));
    assert!(!same_origin("https://example.test/a", "https://other.test/b"));
    assert!(!same_origin("https://example.test:444/a", "https://example.test/b"));
    assert!(!same_origin("http://[::1]:8080/a", "http://[::1]:8081/b"));
    assert!(!same_origin("file:///a", "file:///a"));
    assert!(!same_origin("http:///a", "http:///a"));
}

/// A 503 is a server error that waits for its `Retry-After`, and a 408 a
/// connection error, which the online file source retries.
#[test]
fn unavailable_and_request_timeout_are_retried() {
    let server = MockServer::start();
    server.mock(|when, then| {
        when.method("GET").path("/unavailable");
        then.status(503).header("Retry-After", "120");
    });
    server.mock(|when, then| {
        when.method("GET").path("/timeout");
        then.status(408);
    });
    let transport = transport();

    let res = load_once(&*transport, Kind::Tile, server.url("/unavailable"));
    let error = res.error_ref().expect("error");
    assert_eq!(Reason::Server, error.reason);
    let retry_after = error.retry_after.expect("retry after").secs_since_epoch() - now().secs_since_epoch();
    assert!((118..=120).contains(&retry_after), "{retry_after}");

    let res = load_once(&*transport, Kind::Tile, server.url("/timeout"));
    assert_eq!(Reason::Connection, res.error_ref().expect("error").reason);
}

/// A request with a prior copy asks the server whether it changed: by its
/// `ETag` if it has one, else by its modification date.
#[test]
fn a_request_with_a_prior_copy_is_conditional() {
    let modified = Timestamp::from_secs(1_420_070_400);
    let server = MockServer::start();
    let by_etag = server.mock(|when, then| {
        when.method("GET").path("/etag").header("If-None-Match", "\"v1\"").header_missing("If-Modified-Since");
        then.status(304);
    });
    let by_date = server.mock(|when, then| {
        when.method("GET")
            .path("/modified")
            .header("If-Modified-Since", rfc1123(modified))
            .header_missing("If-None-Match");
        then.status(304);
    });
    let transport = transport();

    let mut resource = Resource::new(Kind::Unknown, server.url("/etag"));
    resource.prior = Some(Prior { etag: Some("\"v1\"".to_owned()), modified: Some(modified), ..Prior::default() });
    let res = answer_transport(&*transport, &resource);
    assert!(!res.is_error());
    assert!(res.is_not_modified());
    by_etag.assert_calls(1);

    let mut resource = Resource::new(Kind::Unknown, server.url("/modified"));
    resource.prior = Some(Prior { modified: Some(modified), ..Prior::default() });
    let res = answer_transport(&*transport, &resource);
    assert!(!res.is_error());
    assert!(res.is_not_modified());
    by_date.assert_calls(1);
}

/// A refused connection is a connection error, which the online file
/// source retries with a backoff.
#[test]
fn a_refused_connection_is_a_connection_error() {
    // Port 1 is reserved, and nothing listens on it: a freed ephemeral
    // port could be taken by another test's server before the dial.
    let res = load_once(&*transport(), Kind::Unknown, "http://127.0.0.1:1/test".to_owned());
    let error = res.error_ref().expect("error");
    assert_eq!(Reason::Connection, error.reason);
    assert!(res.data().is_none());
}
