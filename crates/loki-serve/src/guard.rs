//! Checks made before a request reaches a handler: the names a browser may
//! reach the server by, where the client connects from, and the API key.

use std::net::{IpAddr, SocketAddr};

use axum::extract::{ConnectInfo, Request};
use axum::http::{header, HeaderMap};

/// Name endings that never resolve through public DNS.
const PRIVATE_SUFFIXES: [&str; 5] = [".localhost", ".local", ".lan", ".internal", ".home.arpa"];

tokio::task_local! {
    static SCOPE: RequestScope;
}

/// Facts about the current request that its parsers need.
#[derive(Debug, Clone)]
pub(crate) struct RequestScope {
    /// The client runs on this computer, so it may name image files on it.
    pub local_client: bool,
    pub max_body_mib: usize,
    /// The name of the work that a program of this computer does, see [`crate::work`].
    pub work: Option<String>,
}

impl RequestScope {
    pub fn of(req: &Request, max_body_mib: usize) -> Self {
        let proxied = ["x-forwarded-for", "forwarded", "x-real-ip"]
            .iter()
            .any(|name| req.headers().contains_key(*name));
        let loopback = req
            .extensions()
            .get::<ConnectInfo<SocketAddr>>()
            .is_none_or(|ConnectInfo(addr)| addr.ip().to_canonical().is_loopback());
        let local_client = loopback && !proxied;
        let mut names = keys(req.headers()).filter_map(|key| crate::work::split(key).1);
        Self {
            local_client,
            max_body_mib,
            work: names.next().filter(|_| local_client).map(str::to_owned),
        }
    }

    pub async fn run<F: std::future::Future>(self, future: F) -> F::Output {
        SCOPE.scope(self, future).await
    }
}

/// The keys that a request brings.
pub(crate) fn keys(headers: &HeaderMap) -> impl Iterator<Item = &str> {
    let given = headers.get(header::AUTHORIZATION);
    let given = given
        .and_then(|value| value.to_str().ok())
        .and_then(|value| {
            value
                .strip_prefix("Bearer ")
                .or_else(|| value.strip_prefix("bearer "))
        });
    // The clients of Anthropic and of Google.
    let others = ["x-api-key", "x-goog-api-key"].into_iter();
    let others = others.filter_map(|name| headers.get(name)?.to_str().ok());
    given.into_iter().chain(others).map(str::trim)
}

/// The name of the work that the current request belongs to.
pub(crate) fn work() -> Option<String> {
    SCOPE.try_with(|scope| scope.work.clone()).ok().flatten()
}

/// Whether the current request may name image files on this computer.
pub(crate) fn local_files_allowed() -> bool {
    SCOPE.try_with(|scope| scope.local_client).unwrap_or(true)
}

/// Request body limit of the current request in MiB.
pub(crate) fn body_limit_mib() -> usize {
    SCOPE
        .try_with(|scope| scope.max_body_mib)
        .unwrap_or(crate::state::DEFAULT_MAX_BODY_MIB)
}

/// Compare two keys without stopping at the first difference.
pub(crate) fn same_key(given: &str, expected: &str) -> bool {
    given.len() == expected.len()
        && given
            .bytes()
            .zip(expected.bytes())
            .fold(0u8, |diff, (a, b)| diff | (a ^ b))
            == 0
}

/// The host of a `host[:port]` value, lowercase, without IPv6 brackets.
fn host_name(value: &str) -> String {
    let value = value.trim();
    let host = match value.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(rest),
        None if value.matches(':').count() == 1 => value.split(':').next().unwrap_or(value),
        None => value,
    };
    host.trim_end_matches('.').to_ascii_lowercase()
}

/// Names a web page of a stranger cannot have: addresses, names without a dot,
/// names outside public DNS, and those the user has listed.
fn is_known_host(value: &str, bound: &str, allowed: &[String]) -> bool {
    let host = host_name(value);
    host.parse::<IpAddr>().is_ok()
        || !host.contains('.')
        || PRIVATE_SUFFIXES.iter().any(|suffix| host.ends_with(suffix))
        || host == host_name(bound)
        || allowed
            .iter()
            .any(|name| name == "*" || host_name(name) == host)
}

/// Reject requests that a web page could have sent through the user's browser:
/// a name that points here only since the page was loaded (DNS rebinding), or a
/// foreign `Origin`. Only needed without an API key, which such a page lacks.
pub(crate) fn check_browser_origin(
    headers: &HeaderMap,
    bound: &str,
    allowed: &[String],
) -> Result<(), String> {
    if let Some(value) = headers.get(header::HOST) {
        let host = value.to_str().unwrap_or("");
        if host.is_empty() || !is_known_host(host, bound, allowed) {
            return Err(format!(
                "The host name '{}' is not allowed. Start the server with --allowed-hosts {} or with an API key.",
                host_name(host),
                host_name(host)
            ));
        }
    }
    let Some(origin) = headers.get(header::ORIGIN) else {
        return Ok(());
    };
    let origin = origin.to_str().unwrap_or("null");
    let known = match origin.split_once("://") {
        Some(("http" | "https", host)) => is_known_host(host, bound, allowed),
        // Desktop apps and editor extensions use schemes of their own.
        Some(_) => true,
        None => false,
    };
    if known {
        Ok(())
    } else {
        Err(format!(
            "Requests from the web page '{origin}' are not allowed. Start the server with --allowed-hosts or with an API key."
        ))
    }
}

/// Whether a server bound to `host` can only be reached from this computer.
pub(crate) fn is_loopback_bind(host: &str) -> bool {
    let host = host_name(host);
    host == "localhost" || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;

    fn check(host: Option<&str>, origin: Option<&str>) -> bool {
        let mut headers = HeaderMap::new();
        if let Some(host) = host {
            headers.insert(header::HOST, host.parse().unwrap());
        }
        if let Some(origin) = origin {
            headers.insert(header::ORIGIN, origin.parse().unwrap());
        }
        check_browser_origin(&headers, "0.0.0.0", &["ai.example.com".to_string()]).is_ok()
    }

    #[test]
    fn hosts_a_stranger_cannot_own_are_accepted() {
        for host in [
            "127.0.0.1:8080",
            "localhost:8080",
            "LOCALHOST",
            "[::1]:8080",
            "192.168.1.20:8080",
            "loki:8080",
            "desktop.local:8080",
            "gpu.lan",
            "app.localhost:3000",
            "ai.example.com",
            "ai.example.com.:443",
        ] {
            assert!(check(Some(host), None), "{host}");
        }
        assert!(check(None, None), "HTTP/1.0 clients send no Host");
    }

    #[test]
    fn foreign_names_and_pages_are_rejected() {
        for host in ["evil.com", "evil.com:8080", "localhost.evil.com", ""] {
            assert!(!check(Some(host), None), "{host}");
        }
        assert!(!check(Some("127.0.0.1:8080"), Some("https://evil.com")));
        assert!(!check(Some("127.0.0.1:8080"), Some("null")));
        assert!(check(Some("127.0.0.1:8080"), Some("http://localhost:3000")));
        assert!(check(Some("127.0.0.1:8080"), Some("vscode-webview://abc")));
    }

    #[test]
    fn keys_compare_by_value() {
        assert!(same_key("secret", "secret"));
        assert!(!same_key("secreT", "secret"));
        assert!(!same_key("secret1", "secret"));
        assert!(!same_key("", "secret"));
    }

    #[test]
    fn only_clients_on_this_computer_are_local() {
        let scope = |addr: Option<&str>, header: Option<&str>| {
            let mut req = Request::builder().body(Body::empty()).unwrap();
            if let Some(addr) = addr {
                let addr: SocketAddr = addr.parse().unwrap();
                req.extensions_mut().insert(ConnectInfo(addr));
            }
            if let Some(name) = header {
                req.headers_mut().insert(
                    axum::http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
                    "1.2.3.4".parse().unwrap(),
                );
            }
            RequestScope::of(&req, 1).local_client
        };
        assert!(scope(Some("127.0.0.1:5000"), None));
        assert!(scope(Some("[::ffff:127.0.0.1]:5000"), None));
        assert!(!scope(Some("192.168.1.9:5000"), None));
        assert!(!scope(Some("127.0.0.1:5000"), Some("x-forwarded-for")));
    }

    #[test]
    fn loopback_binds() {
        assert!(is_loopback_bind("127.0.0.1"));
        assert!(is_loopback_bind("localhost"));
        assert!(is_loopback_bind("::1"));
        assert!(!is_loopback_bind("0.0.0.0"));
        assert!(!is_loopback_bind("192.168.1.5"));
    }
}
