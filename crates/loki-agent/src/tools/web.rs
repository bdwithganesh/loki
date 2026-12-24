//! `web_search` and `read_page`. Only public addresses can be reached: a model that was
//! talked into it by a web page must not read the router or other programs on this network.

use std::net::{IpAddr, SocketAddr};
use std::time::Duration;

use futures_util::StreamExt;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::{redirect, Client, Url};
use serde_json::Value;

use super::page;

/// Bytes of a page that are read.
const LARGEST: usize = 4 << 20;
const TIME: Duration = Duration::from_secs(25);

/// Who answers `web_search`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum Search {
    /// The search of Wikipedia: free, without an account.
    #[default]
    Wikipedia,
    /// A SearXNG server at this address, which allows the JSON format.
    Searxng(String),
    /// Brave Search with this key.
    Brave(String),
}

impl Search {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Wikipedia => "Wikipedia",
            Self::Searxng(_) => "SearXNG",
            Self::Brave(_) => "Brave Search",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Web {
    pub search: Search,
}

/// A page as text.
#[derive(Debug, Clone)]
pub struct Page {
    pub address: String,
    pub title: String,
    pub text: String,
    /// Labels and addresses of its links.
    pub links: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hit {
    pub title: String,
    pub address: String,
    pub text: String,
}

fn is_public(address: IpAddr) -> bool {
    match address.to_canonical() {
        IpAddr::V4(address) => {
            let [a, b, ..] = address.octets();
            !(address.is_private()
                || address.is_loopback()
                || address.is_link_local()
                || address.is_broadcast()
                || address.is_multicast()
                || address.is_documentation()
                || a == 0
                || a >= 240
                || (a == 100 && (64..128).contains(&b))
                || (a == 198 && (18..20).contains(&b))
                || address.octets()[..3] == [192, 0, 0])
        }
        IpAddr::V6(address) => {
            let first = address.segments()[0];
            // Global unicast, without the ranges that carry an IPv4 address inside.
            (first & 0xe000) == 0x2000
                && first != 0x2002
                && !(first == 0x2001 && address.segments()[1] == 0)
                && !(first == 0x2001 && address.segments()[1] == 0xdb8)
        }
    }
}

/// Resolves names to public addresses only, for the first request and every redirect.
struct PublicOnly;

impl Resolve for PublicOnly {
    fn resolve(&self, name: Name) -> Resolving {
        Box::pin(async move {
            let found = tokio::net::lookup_host((name.as_str(), 0)).await?;
            let public: Vec<SocketAddr> = found.filter(|at| is_public(at.ip())).collect();
            if public.is_empty() {
                return Err(format!("'{}' has no public address", name.as_str()).into());
            }
            Ok(Box::new(public.into_iter()) as Addrs)
        })
    }
}

/// Addresses written as numbers do not go through the resolver.
fn check(url: &Url) -> Result<(), String> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err("Only http and https addresses can be read.".to_owned());
    }
    let host = url.host_str().unwrap_or_default();
    let number = host.trim_matches(['[', ']']).parse::<IpAddr>();
    if number.is_ok_and(|address| !is_public(address)) || host.is_empty() {
        return Err("This address is not on the public internet.".to_owned());
    }
    Ok(())
}

// The other providers need a C compiler.
#[allow(deprecated)]
fn client(public_only: bool) -> Result<Client, String> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let mut client = Client::builder()
        .user_agent(concat!("loki/", env!("CARGO_PKG_VERSION")))
        .timeout(TIME)
        .connect_timeout(Duration::from_secs(10));
    if public_only {
        client = client
            .dns_resolver(std::sync::Arc::new(PublicOnly))
            // A proxy would resolve the names itself.
            .no_proxy()
            .redirect(redirect::Policy::custom(|attempt| {
                if attempt.previous().len() > 5 {
                    attempt.error("too many redirects")
                } else if let Err(problem) = check(attempt.url()) {
                    attempt.error(problem)
                } else {
                    attempt.follow()
                }
            }));
    }
    client.build().map_err(|error| error.to_string())
}

/// Do `work` on a thread of its own, since the caller may be part of a runtime.
fn wait<T: Send>(
    work: impl std::future::Future<Output = Result<T, String>> + Send,
) -> Result<T, String> {
    let run = || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| error.to_string())?
            .block_on(work)
    };
    let done = std::thread::scope(|scope| scope.spawn(run).join());
    done.unwrap_or_else(|_| Err("Reading from the network failed.".to_owned()))
}

/// The innermost reason: the outer ones only repeat the address.
fn reason(error: reqwest::Error) -> String {
    if error.is_timeout() {
        return "The server did not answer in time.".to_owned();
    }
    let mut source: &dyn std::error::Error = &error;
    while let Some(inner) = source.source() {
        source = inner;
    }
    source.to_string()
}

async fn json(request: reqwest::RequestBuilder) -> Result<Value, String> {
    let response = request.send().await.map_err(reason)?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("The search service answered with status {status}."));
    }
    let body = response.bytes().await.map_err(reason)?;
    serde_json::from_slice(&body).map_err(|_| "The search service sent no JSON.".to_owned())
}

impl Web {
    /// Read the page at `address`.
    pub fn read(&self, address: &str) -> Result<Page, String> {
        let address = address.trim();
        let address = if address.contains("://") {
            address.to_owned()
        } else {
            format!("https://{address}")
        };
        let url = Url::parse(&address).map_err(|_| format!("'{address}' is not an address."))?;
        check(&url)?;
        wait(async move {
            let response = client(true)?.get(url).send().await.map_err(reason)?;
            let (status, url) = (response.status(), response.url().clone());
            if !status.is_success() {
                return Err(format!("The server answered with status {status}."));
            }
            let kind = response.headers().get(reqwest::header::CONTENT_TYPE);
            let kind = kind
                .and_then(|kind| kind.to_str().ok())
                .unwrap_or("text/html");
            let kind = kind.to_ascii_lowercase();
            let readable = ["text/", "json", "xml", "javascript"];
            if !readable.iter().any(|part| kind.contains(part)) {
                return Err(format!("The address holds {kind}, not text."));
            }
            let mut body = Vec::new();
            let mut parts = response.bytes_stream();
            while let Some(part) = parts.next().await {
                body.extend_from_slice(&part.map_err(reason)?);
                if body.len() > LARGEST {
                    body.truncate(LARGEST);
                    break;
                }
            }
            let text = decode(&body, &kind);
            let mut page = if kind.contains("html") {
                page::read(&text, &url)
            } else {
                Page {
                    address: String::new(),
                    title: String::new(),
                    text,
                    links: Vec::new(),
                }
            };
            page.address = url.to_string();
            Ok(page)
        })
    }

    /// The best results for `query`; `language` is a code like `en` or `hi`.
    pub fn search(&self, query: &str, language: &str) -> Result<Vec<Hit>, String> {
        match &self.search {
            Search::Wikipedia => wikipedia(query, language),
            Search::Searxng(base) => {
                let mut url = Url::parse(base).map_err(|error| format!("{base}: {error}"))?;
                if let Ok(mut path) = url.path_segments_mut() {
                    path.pop_if_empty().push("search");
                }
                url.query_pairs_mut()
                    .append_pair("q", query)
                    .append_pair("format", "json");
                // The user has chosen this server; it is often on this computer.
                let found = wait(async move { json(client(false)?.get(url)).await })?;
                Ok(hits(&found["results"], "url", "content"))
            }
            Search::Brave(key) => {
                let url = Url::parse_with_params(
                    "https://api.search.brave.com/res/v1/web/search",
                    [("q", query), ("count", "8")],
                );
                let url = url.map_err(|error| error.to_string())?;
                let found = wait(async move {
                    let request = client(true)?.get(url);
                    json(request.header("X-Subscription-Token", key)).await
                })?;
                Ok(hits(&found["web"]["results"], "url", "description"))
            }
        }
    }
}

fn hits(results: &Value, address: &str, text: &str) -> Vec<Hit> {
    let field = |hit: &Value, name: &str| {
        let value = hit[name].as_str().unwrap_or_default();
        page::plain(value)
    };
    let results = results.as_array().into_iter().flatten();
    results
        .map(|hit| Hit {
            title: field(hit, "title"),
            address: hit[address].as_str().unwrap_or_default().to_owned(),
            text: field(hit, text),
        })
        .filter(|hit| !hit.address.is_empty())
        .take(8)
        .collect()
}

/// The first paragraphs of the articles that fit best.
fn wikipedia(query: &str, language: &str) -> Result<Vec<Hit>, String> {
    let known = (2..=12).contains(&language.len())
        && language.chars().all(|c| c.is_ascii_lowercase() || c == '-');
    let language = if known { language } else { "en" };
    let url = Url::parse_with_params(
        &format!("https://{language}.wikipedia.org/w/api.php"),
        [
            ("action", "query"),
            ("format", "json"),
            ("formatversion", "2"),
            ("generator", "search"),
            ("gsrsearch", query),
            ("gsrlimit", "6"),
            ("prop", "extracts|info"),
            ("inprop", "url"),
            ("exintro", "1"),
            ("explaintext", "1"),
            ("exchars", "700"),
            ("exlimit", "6"),
        ],
    );
    let url = url.map_err(|error| error.to_string())?;
    let found = wait(async move { json(client(true)?.get(url)).await })?;
    let mut pages = found["query"]["pages"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    pages.sort_by_key(|page| page["index"].as_i64());
    Ok(hits(&Value::Array(pages), "fullurl", "extract"))
}

/// Text in the encoding that the server or the page names. Pages that are not UTF-8 are
/// nearly always Latin-1 or its Windows variant.
fn decode(body: &[u8], kind: &str) -> String {
    match std::str::from_utf8(body) {
        Ok(text) => text.to_owned(),
        Err(error) if error.error_len().is_none() || kind.contains("utf-8") => {
            String::from_utf8_lossy(body).into_owned()
        }
        Err(_) => body.iter().map(|&byte| latin(byte)).collect(),
    }
}

fn latin(byte: u8) -> char {
    match byte {
        0x80 => '€',
        0x85 => '…',
        0x91 => '‘',
        0x92 => '’',
        0x93 => '“',
        0x94 => '”',
        0x96 => '–',
        0x97 => '—',
        _ => byte as char,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv4Addr;

    #[test]
    fn only_public_addresses_can_be_reached() {
        let web = Web {
            search: Search::default(),
        };
        for address in [
            "http://127.0.0.1:8080/",
            "http://2130706433/",
            "http://0x7f.1/",
            "http://[::1]/",
            "http://[::ffff:10.0.0.1]/",
            "http://192.168.1.1/",
            "http://169.254.169.254/latest/meta-data",
            "http://100.64.0.1/",
            "http://localhost:8080/",
            "file:///C:/Windows/win.ini",
            "ftp://example.com/",
        ] {
            assert!(web.read(address).is_err(), "{address}");
        }
        assert!(is_public(IpAddr::V4(Ipv4Addr::new(93, 184, 215, 14))));
        assert!(is_public("2606:4700::1111".parse().unwrap()));
        assert!(!is_public("fd00::1".parse().unwrap()));
        assert!(!is_public("2002:7f00:1::".parse().unwrap()));
    }
}
