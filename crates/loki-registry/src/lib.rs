//! Curated GGUF model catalog and resumable Hugging Face downloader.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Once};
use std::time::Duration;

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::AsyncWriteExt;

const DEFAULT_REVISION: &str = "main";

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
    let filename = filename.trim_start_matches('/');
    format!("https://huggingface.co/{repo}/resolve/{revision}/{filename}")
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
    #[error("download failed with HTTP status {status} for {url}")]
    Status { status: u16, url: String },
    #[error("download truncated: expected {expected} bytes, received {actual}")]
    Truncated { expected: u64, actual: u64 },
    #[error("TLS configuration error: {0}")]
    Tls(String),
}

impl RegistryError {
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
        return Err(RegistryError::Status {
            status: status.as_u16(),
            url: url.to_string(),
        });
    }
    resp.text().await.map_err(|e| http_error(e, url))
}

fn http_error(err: reqwest::Error, url: &str) -> RegistryError {
    if err.is_timeout() {
        RegistryError::Timeout(120)
    } else {
        RegistryError::Http(format!("{err} ({url})"))
    }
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
    let url = hf_resolve_url(entry.repo, entry.filename, None);
    let dest = model_path(models_dir, entry);
    let expected = if entry.size_bytes > 0 {
        Some(entry.size_bytes)
    } else {
        None
    };
    download_file(&url, &dest, force, expected, progress).await
}

/// Download a file from an arbitrary URL to `dest`, resuming a `.part` file.
///
/// The final rename is atomic on the same volume.
pub async fn download_file(
    url: &str,
    dest: &Path,
    force: bool,
    expected_size: Option<u64>,
    progress: Option<ProgressCallback>,
) -> Result<PathBuf, RegistryError> {
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| RegistryError::io(parent, e))?;
    }
    if let Ok(meta) = tokio::fs::metadata(dest).await {
        if !force
            && expected_size
                .map(|size| meta.len() == size)
                .unwrap_or(meta.len() > 0)
        {
            if let Some(cb) = &progress {
                cb(DownloadProgress {
                    downloaded: meta.len(),
                    total: Some(meta.len()),
                });
            }
            return Ok(dest.to_path_buf());
        }
    }
    if force {
        match tokio::fs::remove_file(dest).await {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(RegistryError::io(dest, e)),
        }
    }

    let part_path = {
        let mut os = dest.as_os_str().to_os_string();
        os.push(".part");
        PathBuf::from(os)
    };
    let mut existing = match tokio::fs::metadata(&part_path).await {
        Ok(m) => m.len(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
        Err(e) => return Err(RegistryError::io(&part_path, e)),
    };
    if let Some(expected) = expected_size {
        if existing > expected {
            tokio::fs::remove_file(&part_path)
                .await
                .map_err(|e| RegistryError::io(&part_path, e))?;
            existing = 0;
        } else if existing == expected && existing > 0 {
            tokio::fs::rename(&part_path, dest)
                .await
                .map_err(|e| RegistryError::io(dest, e))?;
            return Ok(dest.to_path_buf());
        }
    }

    let client = client()?;
    let mut request = client.get(url);
    if existing > 0 {
        request = request.header(reqwest::header::RANGE, format!("bytes={existing}-"));
    }
    let resp = request.send().await.map_err(|e| http_error(e, url))?;
    let status = resp.status();
    let mut downloaded = existing;
    let total = resp
        .content_length()
        .map(|len| len.saturating_add(existing));
    let total = if status == reqwest::StatusCode::PARTIAL_CONTENT {
        total.or(expected_size)
    } else {
        resp.content_length().or(expected_size)
    };

    let mut file = if status == reqwest::StatusCode::PARTIAL_CONTENT && existing > 0 {
        let f = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&part_path)
            .await
            .map_err(|e| RegistryError::io(&part_path, e))?;
        f
    } else if status.is_success() {
        // A fresh 200 response replaces any partial data.
        downloaded = 0;
        let f = tokio::fs::File::create(&part_path)
            .await
            .map_err(|e| RegistryError::io(&part_path, e))?;
        f
    } else if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE
        && expected_size.map(|e| existing == e).unwrap_or(false)
    {
        tokio::fs::rename(&part_path, dest)
            .await
            .map_err(|e| RegistryError::io(dest, e))?;
        return Ok(dest.to_path_buf());
    } else {
        return Err(RegistryError::Status {
            status: status.as_u16(),
            url: url.to_string(),
        });
    };

    if let Some(cb) = &progress {
        cb(DownloadProgress { downloaded, total });
    }

    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| http_error(e, url))?;
        file.write_all(&chunk)
            .await
            .map_err(|e| RegistryError::io(&part_path, e))?;
        downloaded += chunk.len() as u64;
        if let Some(cb) = &progress {
            cb(DownloadProgress { downloaded, total });
        }
    }
    file.flush()
        .await
        .map_err(|e| RegistryError::io(&part_path, e))?;
    file.sync_all()
        .await
        .map_err(|e| RegistryError::io(&part_path, e))?;
    drop(file);

    if let Some(expected) = expected_size {
        if downloaded != expected {
            return Err(RegistryError::Truncated {
                expected,
                actual: downloaded,
            });
        }
    }
    if let Some(total) = total {
        if downloaded != total {
            return Err(RegistryError::Truncated {
                expected: total,
                actual: downloaded,
            });
        }
    }

    tokio::fs::rename(&part_path, dest)
        .await
        .map_err(|e| RegistryError::io(dest, e))?;
    Ok(dest.to_path_buf())
}

/// Download any GGUF file from `<repo>/resolve/<revision>/<filename>`.
pub async fn download_from_repo(
    repo: &str,
    filename: &str,
    revision: Option<&str>,
    models_dir: impl AsRef<Path>,
    force: bool,
    progress: Option<ProgressCallback>,
) -> Result<PathBuf, RegistryError> {
    if filename.trim().is_empty() {
        return Err(RegistryError::EmptyFilename);
    }
    let url = hf_resolve_url(repo, filename, revision);
    let file_name = Path::new(filename)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model.gguf".to_string());
    let dest = models_dir.as_ref().join(file_name);
    download_file(&url, &dest, force, None, progress).await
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

    #[tokio::test]
    async fn local_download_round_trip_and_resume() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        async fn serve_one(data: Vec<u8>, partial: bool) -> String {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            tokio::spawn(async move {
                let (mut sock, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 1024];
                let n = sock.read(&mut buf).await.unwrap();
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let (status, body) = if partial && req.contains("bytes=5-") {
                    ("206 Partial Content", data[5..].to_vec())
                } else {
                    ("200 OK", data.clone())
                };
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                sock.write_all(head.as_bytes()).await.unwrap();
                sock.write_all(&body).await.unwrap();
            });
            format!("http://{addr}/file.bin")
        }

        let dir = std::env::temp_dir().join(format!("loki-registry-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("file.bin");

        let url = serve_one(b"hello world".to_vec(), false).await;
        download_file(&url, &dest, false, Some(11), None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello world");

        // Resume: put a partial file in place and serve a 206 for the remainder.
        let _ = std::fs::remove_file(&dest);
        let part = dir.join("file.bin.part");
        std::fs::write(&part, b"hello").unwrap();
        let url = serve_one(b"hello world".to_vec(), true).await;
        download_file(&url, &dest, false, Some(11), None)
            .await
            .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"hello world");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
