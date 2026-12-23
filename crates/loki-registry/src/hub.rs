//! Models named by their Hugging Face repository, `owner/name[:quantization]`:
//! what a repository holds, which of it belongs together, and fetching it.

use std::path::{Path, PathBuf};

use reqwest::header;
use serde::Deserialize;

use crate::{client, download_file, http_error, Expected, ProgressCallback, RegistryError};

const DEFAULT_ENDPOINT: &str = "https://huggingface.co";
/// Taken when a repository is named without a quantization.
const DEFAULT_QUANT: &str = "Q4_K_M";
/// More pages than this of 1000 files each are no model repository.
const MAX_PAGES: usize = 20;

/// The hub to talk to: `HF_ENDPOINT` names a mirror.
pub fn endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .map(|url| url.trim().trim_end_matches('/').to_string())
        .filter(|url| !url.is_empty())
        .unwrap_or_else(|| DEFAULT_ENDPOINT.to_string())
}

/// The user's access token, for repositories that are private or gated.
pub(crate) fn token() -> Option<String> {
    std::env::var("HF_TOKEN")
        .ok()
        .map(|token| token.trim().to_string())
        .filter(|token| !token.is_empty())
}

/// A repository and, after a colon, the quantization or file wanted from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoSpec {
    pub repo: String,
    pub want: Option<String>,
}

impl RepoSpec {
    /// Read `owner/name[:want]`; `None` if `arg` does not have that form.
    pub fn parse(arg: &str) -> Option<Self> {
        let (repo, want) = match arg.split_once(':') {
            Some((repo, want)) => (repo, Some(want)),
            None => (arg, None),
        };
        let (owner, name) = repo.split_once('/')?;
        let valid = |part: &str| {
            !part.is_empty()
                && !part.starts_with('.')
                && part
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        };
        if !valid(owner) || !valid(name) || want.is_some_and(str::is_empty) {
            return None;
        }
        Some(Self {
            repo: repo.to_string(),
            want: want.map(str::to_string),
        })
    }

    /// The folder inside the models directory that its files are kept in.
    pub fn folder(&self) -> &str {
        self.repo.rsplit('/').next().unwrap_or(&self.repo)
    }
}

impl std::fmt::Display for RepoSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.want {
            Some(want) => write!(f, "{}:{want}", self.repo),
            None => write!(f, "{}", self.repo),
        }
    }
}

/// A file of a repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoFile {
    /// Path inside the repository, with forward slashes.
    pub path: String,
    pub size: u64,
    /// SHA-256 of large files, in hexadecimal.
    pub sha256: Option<String>,
}

impl RepoFile {
    fn name(&self) -> &str {
        self.path.rsplit('/').next().unwrap_or(&self.path)
    }

    pub(crate) fn expected(&self) -> Expected {
        Expected {
            size: Some(self.size),
            sha256: self.sha256.clone(),
        }
    }
}

/// One model: a single GGUF file or all parts of a split one, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variant {
    pub files: Vec<RepoFile>,
}

impl Variant {
    pub fn size(&self) -> u64 {
        self.files.iter().map(|file| file.size).sum()
    }

    /// Path of its first file.
    pub fn path(&self) -> &str {
        &self.files[0].path
    }
}

#[derive(Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: u64,
    lfs: Option<LfsEntry>,
}

#[derive(Deserialize)]
struct LfsEntry {
    oid: String,
    size: u64,
}

impl From<TreeEntry> for RepoFile {
    fn from(entry: TreeEntry) -> Self {
        let (size, sha256) = match entry.lfs {
            Some(lfs) => (lfs.size, Some(lfs.oid)),
            None => (entry.size, None),
        };
        Self {
            path: entry.path,
            size,
            sha256,
        }
    }
}

/// List the files of `repo`.
pub async fn list_files(
    repo: &str,
    revision: Option<&str>,
) -> Result<Vec<RepoFile>, RegistryError> {
    let endpoint = endpoint();
    let revision = encode(revision.filter(|r| !r.is_empty()).unwrap_or("main"), "");
    let mut url = format!("{endpoint}/api/models/{repo}/tree/{revision}?recursive=true");
    let client = client()?;
    let mut files = Vec::new();
    for _ in 0..MAX_PAGES {
        let mut request = client.get(&url);
        if let Some(token) = token() {
            request = request.bearer_auth(token);
        }
        let response = request.send().await.map_err(|e| http_error(e, &url))?;
        if !response.status().is_success() {
            return Err(RegistryError::status(response.status(), &url));
        }
        let next = response
            .headers()
            .get(header::LINK)
            .and_then(|link| next_page(link.to_str().ok()?))
            // The token goes with the request, so stay on the same server.
            .filter(|next| next.starts_with(&format!("{endpoint}/")));
        let page: Vec<TreeEntry> = response.json().await.map_err(|e| http_error(e, &url))?;
        files.extend(
            page.into_iter()
                .filter(|entry| entry.kind == "file")
                .map(RepoFile::from),
        );
        match next {
            Some(next) => url = next,
            None => break,
        }
    }
    Ok(files)
}

fn next_page(link: &str) -> Option<String> {
    let next = link.split(',').find(|part| part.contains("rel=\"next\""))?;
    Some(next.split_once('<')?.1.split_once('>')?.0.to_string())
}

/// Percent-encode a path, except for unreserved characters and those in `keep`.
pub(crate) fn encode(path: &str, keep: &str) -> String {
    path.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                char::from(b).to_string()
            }
            _ if keep.as_bytes().contains(&b) => char::from(b).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn is_projector(file: &RepoFile) -> bool {
    let name = file.name().to_ascii_lowercase();
    name.ends_with(".gguf") && name.contains("mmproj")
}

/// `name-00002-of-00005.gguf` as (`name`, 2, 5).
fn shard(path: &str) -> Option<(&str, usize, usize)> {
    let stem = path.strip_suffix(".gguf")?;
    let (rest, count) = stem.rsplit_once("-of-")?;
    let (name, number) = rest.rsplit_once('-')?;
    let digits = |s: &str| (s.len() == 5).then(|| s.parse().ok()).flatten();
    Some((name, digits(number)?, digits(count)?))
}

/// The complete models among `files`, smallest first.
pub fn variants(files: &[RepoFile]) -> Vec<Variant> {
    let mut found: Vec<Variant> = Vec::new();
    for file in files {
        let name = file.name().to_ascii_lowercase();
        if !name.ends_with(".gguf") || is_projector(file) || name.contains("imatrix") {
            continue;
        }
        match shard(&file.path) {
            None => found.push(Variant {
                files: vec![file.clone()],
            }),
            Some((name, 1, count)) => {
                let parts: Vec<RepoFile> = (1..=count)
                    .filter_map(|n| {
                        let path = format!("{name}-{n:05}-of-{count:05}.gguf");
                        files.iter().find(|file| file.path == path).cloned()
                    })
                    .collect();
                if parts.len() == count {
                    found.push(Variant { files: parts });
                }
            }
            Some(_) => {}
        }
    }
    found.sort_by_key(Variant::size);
    found
}

/// Whether `want` names `path`: the file itself, or a whole part of its name.
fn names(path: &str, want: &str) -> bool {
    let path = path.to_ascii_lowercase();
    let want = want.to_ascii_lowercase();
    let inside_word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
    path.match_indices(&want).any(|(at, _)| {
        !inside_word(path[..at].chars().next_back())
            && !inside_word(path[at + want.len()..].chars().next())
    })
}

/// The model that `spec` means among the files of its repository.
pub fn choose(spec: &RepoSpec, files: &[RepoFile]) -> Result<Variant, RegistryError> {
    let mut all = variants(files);
    if all.is_empty() {
        return Err(RegistryError::NoGguf(spec.repo.clone()));
    }
    if all.len() == 1 && spec.want.is_none() {
        return Ok(all.remove(0));
    }
    let want = spec.want.as_deref().unwrap_or(DEFAULT_QUANT);
    let mut matching: Vec<&Variant> = all.iter().filter(|v| names(v.path(), want)).collect();
    let is_draft = |v: &&Variant| ["mtp", "draft"].iter().any(|word| names(v.path(), word));
    if !matching.iter().all(is_draft) {
        matching.retain(|v| !is_draft(v));
    }
    // `Q4_K_M` means the plain one when there is a `UD-Q4_K_M` as well.
    if let Some(shortest) = matching.iter().map(|v| v.path().len()).min() {
        if matching
            .iter()
            .filter(|v| v.path().len() == shortest)
            .count()
            == 1
        {
            matching.retain(|v| v.path().len() == shortest);
        }
    }
    match matching.as_slice() {
        [one] => Ok((*one).clone()),
        [] => Err(RegistryError::NoSuchVariant {
            wanted: spec.to_string(),
            available: describe(&all),
        }),
        several => Err(RegistryError::Ambiguous {
            wanted: spec.to_string(),
            available: describe(&several.iter().map(|v| (*v).clone()).collect::<Vec<_>>()),
        }),
    }
}

/// The vision file to use with the models of a repository: the smallest that
/// keeps full precision, else the smallest.
pub fn projector(files: &[RepoFile]) -> Option<&RepoFile> {
    let smallest = |precise: bool| {
        files
            .iter()
            .filter(|file| is_projector(file) && (!precise || names(file.name(), "f16")))
            .min_by_key(|file| file.size)
    };
    smallest(true).or_else(|| smallest(false))
}

/// A list of variants for a person to choose from.
pub fn describe(variants: &[Variant]) -> String {
    variants
        .iter()
        .map(|v| format!("  {:>10}  {}", crate::format_bytes(v.size()), v.path()))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The name to store a file under. Names come from the server and must not
/// lead out of the folder.
fn local_name(file: &RepoFile) -> Result<&str, RegistryError> {
    let name = file.name();
    let safe = !name.starts_with('.')
        && !name.ends_with(['.', ' '])
        && !name.contains(|c: char| c.is_control() || r#"\/:*?"<>|"#.contains(c));
    if safe && !name.is_empty() {
        Ok(name)
    } else {
        Err(RegistryError::UnsafeName(file.path.clone()))
    }
}

/// Download `files` of a repository into `folder`, after making sure that they
/// fit on the disk. `started` is told about each file before its download.
pub async fn fetch(
    repo: &str,
    revision: Option<&str>,
    files: &[RepoFile],
    folder: &Path,
    force: bool,
    started: impl Fn(&RepoFile),
    progress: Option<ProgressCallback>,
) -> Result<Vec<PathBuf>, RegistryError> {
    std::fs::create_dir_all(folder).map_err(|e| RegistryError::io(folder, e))?;
    let mut missing = 0u64;
    let mut targets = Vec::with_capacity(files.len());
    for file in files {
        let target = folder.join(local_name(file)?);
        let length = |path: &Path| std::fs::metadata(path).map_or(0, |meta| meta.len());
        if force || length(&target) != file.size {
            missing += file.size.saturating_sub(length(&crate::part_path(&target)));
        }
        targets.push(target);
    }
    if let Some(free) = free_space(folder).filter(|free| *free < missing) {
        return Err(RegistryError::DiskFull {
            folder: folder.display().to_string(),
            needed: crate::format_bytes(missing),
            free: crate::format_bytes(free),
        });
    }
    for (file, target) in files.iter().zip(&targets) {
        started(file);
        let url = crate::hf_resolve_url(repo, &file.path, revision);
        download_file(&url, target, force, &file.expected(), progress.clone()).await?;
    }
    Ok(targets)
}

/// The model `spec` in the models directory, if it has been downloaded.
pub fn find_local(spec: &RepoSpec, models_dir: &Path) -> Option<PathBuf> {
    let folder = models_dir.join(spec.folder());
    let files: Vec<RepoFile> = std::fs::read_dir(&folder)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            Some(RepoFile {
                path: entry.file_name().into_string().ok()?,
                size: entry.metadata().ok().filter(|meta| meta.is_file())?.len(),
                sha256: None,
            })
        })
        .collect();
    let model = choose(spec, &files).ok()?;
    Some(folder.join(model.path()))
}

/// Free bytes for this user on the disk of `folder`, if that can be found out.
#[cfg(windows)]
pub fn free_space(folder: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            directory: *const u16,
            available: *mut u64,
            total: *mut u64,
            free: *mut u64,
        ) -> i32;
    }
    let path = std::path::absolute(folder).ok()?;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut available = 0u64;
    // SAFETY: `wide` ends with a zero, `available` outlives the call, and the
    // function takes null for the values that are not wanted.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(available)
}

/// Free bytes for this user on the disk of `folder`, if that can be found out.
#[cfg(not(windows))]
pub fn free_space(folder: &Path) -> Option<u64> {
    let output = std::process::Command::new("df")
        .arg("-Pk")
        .arg("--")
        .arg(folder)
        .output()
        .ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    let kib: u64 = text
        .lines()
        .nth(1)?
        .split_whitespace()
        .nth(3)?
        .parse()
        .ok()?;
    kib.checked_mul(1024)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files(list: &[(&str, u64)]) -> Vec<RepoFile> {
        list.iter()
            .map(|(path, size)| RepoFile {
                path: path.to_string(),
                size: *size,
                sha256: None,
            })
            .collect()
    }

    fn pick(spec: &str, list: &[(&str, u64)]) -> Result<Vec<String>, RegistryError> {
        choose(&RepoSpec::parse(spec).unwrap(), &files(list))
            .map(|v| v.files.into_iter().map(|file| file.path).collect())
    }

    #[test]
    fn reads_repository_names() {
        let spec = RepoSpec::parse("Qwen/Qwen3-0.6B-GGUF:Q8_0").unwrap();
        assert_eq!(spec.repo, "Qwen/Qwen3-0.6B-GGUF");
        assert_eq!(spec.want.as_deref(), Some("Q8_0"));
        assert_eq!(spec.folder(), "Qwen3-0.6B-GGUF");
        assert_eq!(RepoSpec::parse("a/b").unwrap().want, None);
        for bad in [
            "model.gguf",
            "a/b/c",
            "../b",
            "a/..",
            "/b",
            "a/",
            "a/b:",
            r"C:\models\a.gguf",
            "C:/models",
            "a b/c",
        ] {
            assert!(RepoSpec::parse(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn picks_the_quantization_that_was_named() {
        let repo = [
            ("README.md", 1),
            ("M-Q4_K_M.gguf", 40),
            ("M-Q4_K_S.gguf", 38),
            ("M-UD-Q4_K_XL.gguf", 42),
            ("M-Q8_0.gguf", 80),
            ("mmproj-F16.gguf", 9),
            ("mmproj-BF16.gguf", 9),
            ("imatrix.gguf", 1),
        ];
        assert_eq!(pick("a/b", &repo).unwrap(), ["M-Q4_K_M.gguf"]);
        assert_eq!(pick("a/b:q8_0", &repo).unwrap(), ["M-Q8_0.gguf"]);
        assert_eq!(pick("a/b:Q4_K_XL", &repo).unwrap(), ["M-UD-Q4_K_XL.gguf"]);
        assert_eq!(pick("a/b:M-Q8_0.gguf", &repo).unwrap(), ["M-Q8_0.gguf"]);
        let none = pick("a/b:Q4_K", &repo).unwrap_err().to_string();
        assert!(none.contains("M-Q4_K_S.gguf") && !none.contains("mmproj"));
        assert_eq!(projector(&files(&repo)).unwrap().path, "mmproj-F16.gguf");
        assert_eq!(pick("a/b", &[("only-Q2_K.gguf", 1)]).unwrap().len(), 1);
        assert!(matches!(
            pick("a/b", &[("model.safetensors", 1)]),
            Err(RegistryError::NoGguf(_))
        ));
    }

    #[test]
    fn finds_the_model_among_similar_files() {
        let repo = [
            ("M mtp-Q4_0.gguf", 1),
            ("M-long-name-Q4_0.gguf", 38),
            ("M-long-name-UD-Q4_0.gguf", 39),
        ];
        assert_eq!(pick("a/b:Q4_0", &repo).unwrap(), ["M-long-name-Q4_0.gguf"]);
        let twins = [("A-Q4_0.gguf", 1), ("B-Q4_0.gguf", 1)];
        assert!(matches!(
            pick("a/b:Q4_0", &twins),
            Err(RegistryError::Ambiguous { .. })
        ));
    }

    #[test]
    fn split_models_come_whole_and_in_order() {
        let repo = [
            ("Q4_K_M/M-Q4_K_M-00002-of-00002.gguf", 5),
            ("Q4_K_M/M-Q4_K_M-00001-of-00002.gguf", 7),
            ("Q8_0/M-Q8_0-00001-of-00003.gguf", 9),
        ];
        assert_eq!(
            pick("a/b:Q4_K_M", &repo).unwrap(),
            [
                "Q4_K_M/M-Q4_K_M-00001-of-00002.gguf",
                "Q4_K_M/M-Q4_K_M-00002-of-00002.gguf"
            ]
        );
        assert!(pick("a/b:Q8_0", &repo).is_err(), "two parts are missing");
    }

    #[test]
    fn names_from_the_server_stay_in_the_folder() {
        for (path, name) in [
            ("a/b.gguf", Some("b.gguf")),
            ("Qwen4 mtp-Q4_0.gguf", Some("Qwen4 mtp-Q4_0.gguf")),
            ("..", None),
            ("a/..\\..\\b.gguf", None),
            ("C:evil.gguf", None),
            ("a/", None),
            (".hidden", None),
        ] {
            let file = &files(&[(path, 1)])[0];
            assert_eq!(local_name(file).ok(), name, "{path}");
        }
    }

    #[test]
    fn follows_pages_and_encodes_paths() {
        let link = r#"<https://h.co/api?a=1&cursor=x>; rel="next""#;
        assert_eq!(next_page(link).unwrap(), "https://h.co/api?a=1&cursor=x");
        assert!(next_page(r#"<https://h.co>; rel="prev""#).is_none());
        assert_eq!(encode("a b/c#1.gguf", "/"), "a%20b/c%231.gguf");
        assert_eq!(encode("refs/pr/1", ""), "refs%2Fpr%2F1");
    }

    #[test]
    fn free_space_is_known_for_the_temporary_folder() {
        assert!(free_space(&std::env::temp_dir()).unwrap() > 0);
    }
}
