//! The chat page at `/`: static files inside the binary. They hold no
//! data, so they are served without a key and while the model is loading.

use axum::extract::Request;
use axum::http::{header, Method};
use axum::response::{IntoResponse, Response};

/// The page may load and contact this server only, whatever a model writes.
const POLICY: &str = "default-src 'none'; script-src 'self'; style-src 'self'; \
    img-src 'self' data: blob:; media-src blob:; connect-src 'self'; frame-src 'self'; \
    base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// Pages and drawings of the model run in this document. It has no origin, so it can neither
/// use the server nor the chats, and nothing in it reaches the network.
const PREVIEW_POLICY: &str = "sandbox allow-scripts allow-forms allow-pointer-lock; \
    default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' data: blob:; \
    style-src 'unsafe-inline' data:; img-src data: blob:; media-src data: blob:; \
    font-src data:; worker-src blob:; base-uri 'none'; form-action 'none'; \
    frame-ancestors 'self'";

const FILES: [(&str, &str, &str); 15] = [
    (
        "/",
        "text/html; charset=utf-8",
        include_str!("page/index.html"),
    ),
    (
        "/chat.css",
        "text/css; charset=utf-8",
        include_str!("page/chat.css"),
    ),
    (
        "/markdown.js",
        "text/javascript; charset=utf-8",
        include_str!("page/markdown.js"),
    ),
    (
        "/math.js",
        "text/javascript; charset=utf-8",
        include_str!("page/math.js"),
    ),
    (
        "/code.js",
        "text/javascript; charset=utf-8",
        include_str!("page/code.js"),
    ),
    (
        "/menus.js",
        "text/javascript; charset=utf-8",
        include_str!("page/menus.js"),
    ),
    (
        "/store.js",
        "text/javascript; charset=utf-8",
        include_str!("page/store.js"),
    ),
    (
        "/work.js",
        "text/javascript; charset=utf-8",
        include_str!("page/work.js"),
    ),
    (
        "/turns.js",
        "text/javascript; charset=utf-8",
        include_str!("page/turns.js"),
    ),
    (
        "/agents.js",
        "text/javascript; charset=utf-8",
        include_str!("page/agents.js"),
    ),
    (
        "/settings.js",
        "text/javascript; charset=utf-8",
        include_str!("page/settings.js"),
    ),
    (
        "/desk.js",
        "text/javascript; charset=utf-8",
        include_str!("page/desk.js"),
    ),
    (
        "/preview.html",
        "text/html; charset=utf-8",
        include_str!("page/preview.html"),
    ),
    (
        "/chat.js",
        "text/javascript; charset=utf-8",
        include_str!("page/chat.js"),
    ),
    (
        "/favicon.svg",
        "image/svg+xml",
        include_str!("page/favicon.svg"),
    ),
];

/// The file of the page that `req` asks for, if it does.
pub(crate) fn file(req: &Request) -> Option<Response> {
    if !matches!(*req.method(), Method::GET | Method::HEAD) {
        return None;
    }
    let (_, kind, body) = FILES
        .iter()
        .find(|(path, _, _)| *path == req.uri().path())?;
    let policy = match req.uri().path() {
        "/preview.html" => PREVIEW_POLICY,
        _ => POLICY,
    };
    let headers = [
        (header::CONTENT_TYPE, *kind),
        (header::CONTENT_SECURITY_POLICY, policy),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::REFERRER_POLICY, "no-referrer"),
        // A newer Loki on the same port must not meet an older script.
        (header::CACHE_CONTROL, "no-cache"),
    ];
    Some((headers, *body).into_response())
}

/// The address to open for a server listening on `addr`.
pub(crate) fn url(addr: std::net::SocketAddr) -> String {
    let port = addr.port();
    match addr.ip() {
        ip if ip.is_unspecified() => format!("http://127.0.0.1:{port}/"),
        _ => format!("http://{addr}/"),
    }
}

/// Open `url` in the default browser.
pub(crate) fn open_in_browser(url: &str) -> std::io::Result<()> {
    use std::process::{Command, Stdio};
    let mut command = if cfg!(windows) {
        let mut command = Command::new("rundll32.exe");
        command.arg("url.dll,FileProtocolHandler");
        command
    } else if cfg!(target_os = "macos") {
        Command::new("open")
    } else {
        Command::new("xdg-open")
    };
    let mut child = command
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    // Collect the helper when it ends, so that it does not stay as a zombie.
    std::thread::spawn(move || child.wait());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_address_can_be_opened() {
        assert_eq!(
            url("0.0.0.0:8080".parse().unwrap()),
            "http://127.0.0.1:8080/"
        );
        assert_eq!(url("[::]:81".parse().unwrap()), "http://127.0.0.1:81/");
        assert_eq!(url("[::1]:81".parse().unwrap()), "http://[::1]:81/");
    }

    #[test]
    fn the_page_needs_nothing_from_elsewhere() {
        for (path, _, body) in FILES {
            let outside = body
                .split("http")
                .skip(1)
                .filter(|rest| rest.starts_with("://") || rest.starts_with("s://"))
                // The names of SVG and MathML.
                .filter(|rest| !rest.starts_with("://www.w3.org/"))
                .count();
            assert_eq!(outside, 0, "{path}");
        }
    }
}
