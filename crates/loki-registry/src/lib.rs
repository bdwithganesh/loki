//! Curated GGUF model catalog and resumable Hugging Face downloader.

pub mod hub;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Once};
use std::time::Duration;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncWriteExt;

const DEFAULT_REVISION: &str = "main";
/// Attempts in a row that may fail without a single new byte.
const MAX_FAILURES: u32 = 6;
/// Wait before the second attempt; doubled for each further one.
const RETRY_DELAY: Duration = Duration::from_millis(if cfg!(test) { 5 } else { 1000 });

#[derive(Debug, Clone, Copy)]
pub struct ModelEntry {
    /// Short identifier used on the command line (`loki download <id>`).
    pub id: &'static str,
    pub name: &'static str,
    /// Hugging Face repository, e.g. `bartowski/SmolLM2-135M-Instruct-GGUF`.
    pub repo: &'static str,
    /// File name inside the repository.
    pub filename: &'static str,
    pub quantization: &'static str,
    /// Expected byte length of the final file (`0` when unknown).
    pub size_bytes: u64,
    pub architecture: &'static str,
    pub context_length: u32,
    pub description: &'static str,
}

/// Built-in catalog of small, freely redistributable GGUF checkpoints that the
/// engine supports natively. Larger models can always be fetched with
/// `loki download --repo <owner/repo> --file <name.gguf>`.
pub const CATALOG: &[ModelEntry] = &[
    ModelEntry {
        id: "smollm2-135m-instruct",
        name: "SmolLM2-135M-Instruct Q4_K_M",
        repo: "bartowski/SmolLM2-135M-Instruct-GGUF",
        filename: "SmolLM2-135M-Instruct-Q4_K_M.gguf",
        quantization: "Q4_K_M",
        size_bytes: 105_454_432,
        architecture: "llama",
        context_length: 8192,
        description: "Hugging Face SmolLM2 135M chat model. Fastest way to smoke-test the engine.",
    },
    ModelEntry {
        id: "qwen2.5-0.5b-instruct",
        name: "Qwen2.5-0.5B-Instruct Q4_K_M",
        repo: "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        filename: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        quantization: "Q4_K_M",
        size_bytes: 491_400_032,
        architecture: "qwen2",
        context_length: 32768,
        description: "Alibaba Qwen2.5 0.5B instruct model; good small bilingual chat model.",
    },
    ModelEntry {
        id: "qwen3-0.6b",
        name: "Qwen3-0.6B Q4_K_M",
        repo: "unsloth/Qwen3-0.6B-GGUF",
        filename: "Qwen3-0.6B-Q4_K_M.gguf",
        quantization: "Q4_K_M",
        size_bytes: 396_705_472,
        architecture: "qwen3",
        context_length: 40960,
        description: "Qwen3 0.6B hybrid thinking/non-thinking model (QK-norm attention).",
    },
    ModelEntry {
        id: "llama-3.2-1b-instruct",
        name: "Llama-3.2-1B-Instruct Q4_K_M",
        repo: "bartowski/Llama-3.2-1B-Instruct-GGUF",
        filename: "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        quantization: "Q4_K_M",
        size_bytes: 807_694_464,
        architecture: "llama",
        context_length: 131072,
        description: "Meta Llama 3.2 1B instruct model with a 128K context window.",
    },
    ModelEntry {
        id: "tinyllama-1.1b-chat",
        name: "TinyLlama-1.1B-Chat v1.0 Q4_K_M",
        repo: "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        filename: "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf",
        quantization: "Q4_K_M",
        size_bytes: 668_788_096,
        architecture: "llama",
        context_length: 2048,
        description: "TinyLlama 1.1B chat model with a SentencePiece tokenizer.",
    },
];

/// Return the built-in catalog.
pub fn catalog() -> &'static [ModelEntry] {
    CATALOG
}

/// Look up a catalog entry by its short id (case-insensitive).
pub fn find(id: &str) -> Option<&'static ModelEntry> {
    CATALOG.iter().find(|e| e.id.eq_ignore_ascii_case(id))
}

/// Default model file name for a catalog entry.
pub fn default_filename(entry: &ModelEntry) -> &'static str {
    entry.filename
}

/// Format speed for progress messages.
pub fn format_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

/// Build the Hugging Face resolve URL for a repo file.
pub fn hf_resolve_url(repo: &str, filename: &str, revision: Option<&str>) -> String {
    let revision = revision
        .filter(|r| !r.is_empty())
        .unwrap_or(DEFAULT_REVISION);
    let revision = hub::encode(revision, "");
    let filename = hub::encode(filename.trim_start_matches('/'), "/");
    format!("{}/{repo}/resolve/{revision}/{filename}", hub::endpoint())
}

/// Progress update delivered to a [`ProgressCallback`].
#[derive(Debug, Clone, Copy)]
pub struct DownloadProgress {
    pub downloaded: u64,
    pub total: Option<u64>,
}

impl DownloadProgress {
    pub fn fraction(&self) -> Option<f64> {
        self.total
            .filter(|t| *t > 0)
            .map(|t| (self.downloaded as f64 / t as f64).clamp(0.0, 1.0))
    }
}

pub type ProgressCallback = Arc<dyn Fn(DownloadProgress) + Send + Sync>;

#[derive(Debug, Error)]
pub enum RegistryError {
    #[error("unknown model '{0}' (run `loki models` to list the catalog)")]
    UnknownModel(String),
    #[error("no model file selected")]
    EmptyFilename,
    #[error("I/O error on {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("HTTP error: {0}")]
    Http(String),
    #[error("request timed out after {0} seconds")]
    Timeout(u64),
    #[error("the connection failed: {0}")]
    Connection(String),
    #[error("HTTP status {status} for {url}{}", status_hint(*.status))]
    Status { status: u16, url: String },
    #[error("download truncated: expected {expected} bytes, received {actual}")]
    Truncated { expected: u64, actual: u64 },
    #[error("{path} is damaged: its SHA-256 is {actual} instead of {expected}. It was removed; download it again")]
    Damaged {
        path: String,
        expected: String,
        actual: String,
    },
    #[error("not enough space in {folder}: {needed} needed, {free} free")]
    DiskFull {
        folder: String,
        needed: String,
        free: String,
    },
    #[error("{0} has no GGUF model. Name another repository, or a file with --repo and --file")]
    NoGguf(String),
    #[error("no model matches {wanted}. Available:\n{available}")]
    NoSuchVariant { wanted: String, available: String },
    #[error("several models match {wanted}. Name one of them after the colon:\n{available}")]
    Ambiguous { wanted: String, available: String },
    #[error("the repository has no file '{0}'")]
    NoSuchFile(String),
    #[error("the file name '{0}' cannot be used on this computer")]
    UnsafeName(String),
    #[error("TLS configuration error: {0}")]
    Tls(String),
}

fn status_hint(status: u16) -> &'static str {
    match status {
        401 | 403 => {
            ". The repository is private, gated or misspelled: accept its terms on the website and set HF_TOKEN to your access token"
        }
        404 => ". Check the names of the repository and the file",
        429 => ". The server asks to slow down; setting HF_TOKEN raises the limit",
        _ => "",
    }
}

impl RegistryError {
    fn status(status: reqwest::StatusCode, url: &str) -> Self {
        RegistryError::Status {
            status: status.as_u16(),
            url: url.to_string(),
        }
    }

    /// Whether trying again may help.
    fn is_transient(&self) -> bool {
        match self {
            RegistryError::Connection(_)
            | RegistryError::Timeout(_)
            | RegistryError::Truncated { .. } => true,
            RegistryError::Status { status, .. } => {
                matches!(status, 408 | 429 | 500 | 502 | 503 | 504)
            }
            _ => false,
        }
    }

    fn io(path: &Path, source: std::io::Error) -> Self {
        RegistryError::Io {
            path: path.display().to_string(),
            source,
        }
    }
}

static TLS_INIT: Once = Once::new();

/// Install the rustls ring crypto provider exactly once per process.
///
/// `reqwest` is built with `rustls-no-provider`, so this must run before the
/// first HTTPS client is created.
#[allow(deprecated)]
pub fn install_crypto_provider() {
    TLS_INIT.call_once(|| {
        // Another library may have installed a provider already; that is fine.
        let _ = rustls::crypto::ring::default_provider().install_default();
    });
}

/// Build the shared HTTP client used by downloads.
pub fn client() -> Result<reqwest::Client, RegistryError> {
    install_crypto_provider();
    reqwest::Client::builder()
        .user_agent(concat!("loki/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(120))
        .build()
        .map_err(|e| RegistryError::Http(e.to_string()))
}

/// Fetch a small text/JSON resource (used for metadata lookups).
pub async fn http_get_text(url: &str) -> Result<String, RegistryError> {
    let client = client()?;
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| http_error(e, url))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(RegistryError::status(status, url));
    }
    resp.text().await.map_err(|e| http_error(e, url))
}

fn http_error(err: reqwest::Error, url: &str) -> RegistryError {
    if err.is_timeout() {
        RegistryError::Timeout(120)
    } else if err.is_builder() || err.is_redirect() || err.is_decode() {
        RegistryError::Http(format!("{err} ({url})"))
    } else {
        connection_error(err, url)
    }
}

/// The innermost cause says what went wrong, the outer ones only where.
fn connection_error(err: reqwest::Error, url: &str) -> RegistryError {
    let mut reason = err.to_string();
    let mut source = std::error::Error::source(&err);
    while let Some(cause) = source {
        reason = cause.to_string();
        source = cause.source();
    }
    RegistryError::Connection(format!("{reason} ({url})"))
}

/// Path where a catalog model is stored inside `models_dir`.
pub fn model_path(models_dir: impl AsRef<Path>, entry: &ModelEntry) -> PathBuf {
    models_dir.as_ref().join(entry.filename)
}

/// Download a catalog entry into `models_dir` and return the final path.
pub async fn download_model(
    entry: &ModelEntry,
    models_dir: impl AsRef<Path>,
    force: bool,
    progress: Option<ProgressCallback>,
) -> Result<PathBuf, RegistryError> {
    let dest = model_path(&models_dir, entry);
    if !force && std::fs::metadata(&dest).is_ok_and(|meta| meta.len() == entry.size_bytes) {
        return Ok(dest);
    }
    download_from_repo(
        entry.repo,
        entry.filename,
        None,
        models_dir,
        force,
        progress,
    )
    .await
}

/// What is known about a file before its download.
#[derive(Debug, Clone, Default)]
pub struct Expected {
    pub size: Option<u64>,
    /// SHA-256 in hexadecimal.
    pub sha256: Option<String>,
}

/// Where the bytes of an unfinished download of `dest` are kept.
fn part_path(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

async fn length_of(path: &Path) -> Result<u64, RegistryError> {
    match tokio::fs::metadata(path).await {
        Ok(meta) => Ok(meta.len()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(RegistryError::io(path, e)),
    }
}

/// Download a file from an arbitrary URL to `dest`.
///
/// The bytes are collected in a `.part` file, which a later call continues, and
/// failed connections are tried again. `dest` only ever appears complete, with
/// the expected size and checksum.
pub async fn download_file(
    url: &str,
    dest: &Path,
    force: bool,
    expected: &Expected,
    progress: Option<ProgressCallback>,
) -> Result<PathBuf, RegistryError> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| RegistryError::io(parent, e))?;
    }
    let present = length_of(dest).await?;
    if !force && present > 0 && expected.size.is_none_or(|size| size == present) {
        if let Some(cb) = &progress {
            cb(DownloadProgress {
                downloaded: present,
                total: Some(present),
            });
        }
        return Ok(dest.to_path_buf());
    }

    let part = part_path(dest);
    let client = client()?;
    let mut failures = 0;
    loop {
        let before = length_of(&part).await?;
        match fetch_rest(&client, url, &part, before, expected.size, &progress).await {
            Ok(()) => break,
            Err(e) if e.is_transient() => {
                if length_of(&part).await? > before {
                    failures = 0;
                }
                failures += 1;
                if failures == MAX_FAILURES {
                    return Err(e);
                }
                tokio::time::sleep(RETRY_DELAY * 2u32.pow(failures - 1)).await;
            }
            Err(e) => return Err(e),
        }
    }
    if let Some(sha256) = &expected.sha256 {
        let actual = sha256_of(&part).await?;
        if !actual.eq_ignore_ascii_case(sha256) {
            tokio::fs::remove_file(&part)
                .await
                .map_err(|e| RegistryError::io(&part, e))?;
            return Err(RegistryError::Damaged {
                path: dest.display().to_string(),
                expected: sha256.clone(),
                actual,
            });
        }
    }
    tokio::fs::rename(&part, dest)
        .await
        .map_err(|e| RegistryError::io(dest, e))?;
    Ok(dest.to_path_buf())
}

/// Append to `part`, which holds the first `existing` bytes, what is missing.
async fn fetch_rest(
    client: &reqwest::Client,
    url: &str,
    part: &Path,
    mut existing: u64,
    size: Option<u64>,
    progress: &Option<ProgressCallback>,
) -> Result<(), RegistryError> {
    if existing > 0 && size == Some(existing) {
        return Ok(());
    }
    if size.is_some_and(|size| existing > size) {
        existing = 0;
    }
    let mut request = client.get(url);
    if existing > 0 {
        request = request.header(reqwest::header::RANGE, format!("bytes={existing}-"));
    }
    if let Some(token) = hub::token().filter(|_| url.starts_with(&hub::endpoint())) {
        request = request.bearer_auth(token);
    }
    let resp = request.send().await.map_err(|e| http_error(e, url))?;
    if !resp.status().is_success() {
        return Err(RegistryError::status(resp.status(), url));
    }
    // A full response replaces any partial data.
    let resumed = existing > 0 && resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    let mut downloaded = if resumed { existing } else { 0 };
    let total = resp.content_length().map(|len| len + downloaded).or(size);
    let mut file = tokio::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(resumed)
        .truncate(!resumed)
        .open(part)
        .await
        .map_err(|e| RegistryError::io(part, e))?;

    let report = |downloaded| {
        if let Some(cb) = progress {
            cb(DownloadProgress { downloaded, total });
        }
    };
    report(downloaded);
    let mut stream = resp.bytes_stream();
    let mut result = Ok(());
    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(chunk) => {
                file.write_all(&chunk)
                    .await
                    .map_err(|e| RegistryError::io(part, e))?;
                downloaded += chunk.len() as u64;
                report(downloaded);
            }
            Err(e) => {
                result = Err(connection_error(e, url));
                break;
            }
        }
    }
    // Also after a failure: the next attempt continues from these bytes.
    file.sync_all()
        .await
        .map_err(|e| RegistryError::io(part, e))?;
    result?;
    match size.or(total) {
        Some(expected) if expected != downloaded => Err(RegistryError::Truncated {
            expected,
            actual: downloaded,
        }),
        _ => Ok(()),
    }
}

async fn sha256_of(path: &Path) -> Result<String, RegistryError> {
    let file = path.to_path_buf();
    let hash = move || -> std::io::Result<String> {
        use std::io::Read;
        let mut file = std::fs::File::open(file)?;
        let mut context = ring::digest::Context::new(&ring::digest::SHA256);
        let mut buffer = vec![0u8; 4 << 20];
        loop {
            match file.read(&mut buffer)? {
                0 => break,
                n => context.update(&buffer[..n]),
            }
        }
        let digest = context.finish();
        Ok(digest.as_ref().iter().map(|b| format!("{b:02x}")).collect())
    };
    tokio::task::spawn_blocking(hash)
        .await
        .map_err(|e| RegistryError::io(path, std::io::Error::other(e)))?
        .map_err(|e| RegistryError::io(path, e))
}

/// Download the file `filename` of a Hugging Face repository.
pub async fn download_from_repo(
    repo: &str,
    filename: &str,
    revision: Option<&str>,
    models_dir: impl AsRef<Path>,
    force: bool,
    progress: Option<ProgressCallback>,
) -> Result<PathBuf, RegistryError> {
    let filename = filename.trim().trim_start_matches('/');
    if filename.is_empty() {
        return Err(RegistryError::EmptyFilename);
    }
    let files = hub::list_files(repo, revision).await?;
    let file = files
        .iter()
        .find(|file| file.path == filename)
        .ok_or_else(|| RegistryError::NoSuchFile(filename.to_string()))?;
    let one = std::slice::from_ref(file);
    let folder = models_dir.as_ref();
    let mut paths = hub::fetch(repo, revision, one, folder, force, |_| {}, progress).await?;
    Ok(paths.remove(0))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogEntryJson {
    pub id: String,
    pub name: String,
    pub repo: String,
    pub filename: String,
    pub quantization: String,
    pub size_bytes: u64,
    pub architecture: String,
    pub context_length: u32,
    pub description: String,
}

impl From<&ModelEntry> for CatalogEntryJson {
    fn from(e: &ModelEntry) -> Self {
        Self {
            id: e.id.to_string(),
            name: e.name.to_string(),
            repo: e.repo.to_string(),
            filename: e.filename.to_string(),
            quantization: e.quantization.to_string(),
            size_bytes: e.size_bytes,
            architecture: e.architecture.to_string(),
            context_length: e.context_length,
            description: e.description.to_string(),
        }
    }
}

/// JSON-friendly view of the catalog.
pub fn catalog_json() -> Vec<CatalogEntryJson> {
    CATALOG.iter().map(CatalogEntryJson::from).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn catalog_ids_and_filenames_are_unique() {
        let mut ids = HashSet::new();
        let mut files = HashSet::new();
        for entry in CATALOG {
            assert!(ids.insert(entry.id), "duplicate id {}", entry.id);
            assert!(
                files.insert(entry.filename),
                "duplicate file {}",
                entry.filename
            );
            assert!(entry.filename.ends_with(".gguf"));
            assert!(entry.size_bytes > 0);
            assert!(entry.context_length > 0);
            assert!(find(entry.id).is_some());
        }
    }

    #[test]
    fn builds_hf_urls() {
        assert_eq!(
            hf_resolve_url("org/repo", "model.gguf", None),
            "https://huggingface.co/org/repo/resolve/main/model.gguf"
        );
        assert_eq!(
            hf_resolve_url("org/repo", "/model.gguf", Some("v1")),
            "https://huggingface.co/org/repo/resolve/v1/model.gguf"
        );
    }

    #[test]
    fn formats_sizes() {
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1024), "1.00 KiB");
        assert_eq!(format_bytes(105_454_432), "100.57 MiB");
    }

    /// Answers each connection with the next of `replies`: status, the length
    /// it announces and the bytes it sends. Returns the URL and the requests.
    async fn serve(
        replies: Vec<(&'static str, usize, &'static [u8])>,
    ) -> (String, Arc<std::sync::Mutex<Vec<String>>>) {
        use tokio::io::AsyncReadExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/file.bin", listener.local_addr().unwrap());
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let requests = Arc::clone(&seen);
        tokio::spawn(async move {
            for (status, length, body) in replies {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap();
                let request = String::from_utf8_lossy(&buf[..n]).to_ascii_lowercase();
                requests.lock().unwrap().push(request);
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n"
                );
                sock.write_all(head.as_bytes()).await.unwrap();
                sock.write_all(body).await.unwrap();
            }
        });
        (url, seen)
    }

    fn fresh_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("loki-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// SHA-256 of `hello world`.
    const HELLO: &str = "B94D27B9934D3E08A52E52D7DA7DABFAC484EFE37A5380EE9088F7ACE2EFCDE9";

    fn hello() -> Expected {
        Expected {
            size: Some(11),
            sha256: Some(HELLO.to_string()),
        }
    }

    #[tokio::test]
    async fn an_interrupted_download_continues_where_it_stopped() {
        let dir = fresh_dir("resume");
        let dest = dir.join("file.bin");
        let (url, seen) = serve(vec![
            ("503 Service Unavailable", 0, b""),
            ("200 OK", 11, b"hello"),
            ("206 Partial Content", 6, b" world"),
        ])
        .await;
        download_file(&url, &dest, false, &hello(), None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello world");
        assert!(!part_path(&dest).exists());
        let seen = seen.lock().unwrap();
        assert_eq!(seen.len(), 3);
        assert!(!seen[1].contains("range:"));
        assert!(seen[2].contains("range: bytes=5-"));
        // The complete file is not asked for again: nobody would answer.
        download_file(&url, &dest, false, &hello(), None)
            .await
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn a_damaged_download_is_rejected_and_the_old_file_kept() {
        let dir = fresh_dir("damaged");
        let dest = dir.join("file.bin");
        std::fs::write(&dest, b"old").unwrap();
        let (url, _) = serve(vec![("200 OK", 11, b"hello_world")]).await;
        let err = download_file(&url, &dest, false, &hello(), None)
            .await
            .unwrap_err();
        assert!(matches!(err, RegistryError::Damaged { .. }), "{err}");
        assert_eq!(std::fs::read(&dest).unwrap(), b"old");
        assert!(!part_path(&dest).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn gives_up_when_nothing_arrives_or_the_file_is_missing() {
        let dir = fresh_dir("give-up");
        let dest = dir.join("file.bin");
        let (url, seen) = serve(vec![("404 Not Found", 0, b"")]).await;
        let err = download_file(&url, &dest, false, &hello(), None)
            .await
            .unwrap_err();
        assert!(matches!(err, RegistryError::Status { status: 404, .. }));
        assert_eq!(seen.lock().unwrap().len(), 1);
        let busy = vec![("503 Service Unavailable", 0, &b""[..]); MAX_FAILURES as usize];
        let (url, seen) = serve(busy).await;
        assert!(download_file(&url, &dest, false, &hello(), None)
            .await
            .is_err());
        assert_eq!(seen.lock().unwrap().len(), MAX_FAILURES as usize);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
