//! What can be set on the page while the server runs: the model and how it is loaded, who
//! answers searches, new models and skills. Everything is kept in one file, so that the
//! next start finds it again.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime};

use axum::extract::rejection::JsonRejection;
use axum::extract::{Path as UrlPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use loki_agent::{Project, Search, Skill};
use loki_engine::{Device, GpuLayers, KvCacheType};
use loki_registry::hub::{self, RepoSpec};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::common::{bad_request, json_rejection_response};
use crate::state::{load_engine, openai_error, without_panic, AppState, RequestId, ServerConfig};

/// How long the last answers of the old model are waited for.
const LAST_ANSWERS: Duration = Duration::from_secs(60);

#[derive(Default)]
pub(crate) struct Control {
    /// Another model is being loaded.
    changing: AtomicBool,
    /// Why the last change has failed.
    problem: Mutex<Option<String>>,
    download: Mutex<Option<Download>>,
    /// What the heads of model files say, by path and time of change.
    heads: Mutex<BTreeMap<PathBuf, (Option<SystemTime>, Head)>>,
}

struct Download {
    name: String,
    done: Arc<AtomicU64>,
    total: Arc<AtomicU64>,
    /// How it ended: the path of the model, or the reason.
    result: Option<Result<String, String>>,
    task: Option<tokio::task::AbortHandle>,
}

impl Control {
    pub(crate) fn changing(&self) -> bool {
        self.changing.load(Ordering::Acquire)
    }

    fn download(&self) -> MutexGuard<'_, Option<Download>> {
        self.download.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set_problem(&self, problem: Option<String>) {
        *self.problem.lock().unwrap_or_else(PoisonError::into_inner) = problem;
    }

    fn problem(&self) -> Option<String> {
        self.problem
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

/// How a model is loaded. What is not set is as on the command line, or automatic.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Choices {
    /// Tokens of a conversation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<usize>,
    /// Conversations that the model answers at the same moment.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub slots: Option<usize>,
    /// `auto`, `gpu` or `cpu`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    /// `auto`, `all` or a number.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_layers: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_mib: Option<u64>,
    /// `f16` or `int8`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parking_mib: Option<u64>,
    /// Disk for what was read of conversations; 0 keeps nothing there.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disk_mib: Option<u64>,
    /// Load the file for pictures, if the model has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<bool>,
}

impl Choices {
    /// The configuration for `model`, starting from the one of the command line.
    fn apply(&self, first: &ServerConfig, model: &Path) -> Result<ServerConfig, String> {
        let mut config = first.clone();
        if model != first.model_path {
            // These belong to the model of the command line.
            (config.model_alias, config.mmproj, config.draft_model) = (None, None, None);
            config.model_path = model.to_owned();
        }
        if config.mmproj.is_none() {
            config.mmproj = eyes_of(model);
        }
        if self.vision == Some(false) {
            config.mmproj = None;
        }
        if let Some(context) = self.context {
            if context < 256 {
                return Err("The context must have at least 256 tokens.".to_owned());
            }
            config.context_size = Some(context);
        }
        if let Some(slots) = self.slots {
            if !(1..=crate::memory::MAX_SLOTS).contains(&slots) {
                let most = crate::memory::MAX_SLOTS;
                return Err(format!("There can be 1 to {most} conversations at once."));
            }
            config.max_concurrency = slots;
        }
        if let Some(device) = &self.device {
            config.device = match device.as_str() {
                "auto" => Device::Auto,
                "gpu" => Device::Gpu,
                "cpu" => Device::Cpu,
                other => return Err(format!("There is no device '{other}'.")),
            };
        }
        if let Some(layers) = &self.gpu_layers {
            config.gpu_layers = match layers.as_str() {
                "auto" => GpuLayers::Auto,
                "all" => GpuLayers::All,
                number => GpuLayers::Fixed(
                    number
                        .parse()
                        .map_err(|_| format!("'{number}' is no number of layers."))?,
                ),
            };
        }
        if let Some(kind) = &self.kv_type {
            let parsed = kind.parse::<KvCacheType>();
            config.kv_type = parsed.map_err(|_| format!("There is no cache format '{kind}'."))?;
        }
        config.vram_budget_mib = self.vram_mib.or(config.vram_budget_mib);
        config.parking_mib = self.parking_mib.or(config.parking_mib);
        if let (Some(disk), Some(mib)) = (&mut config.disk_cache, self.disk_mib) {
            disk.mib = mib;
        }
        crate::memory::preflight_server_config(&config)?;
        Ok(config)
    }

    /// Without what the command line says for itself.
    fn under(mut self, given: &ServerConfig) -> Self {
        let plain = ServerConfig::new("");
        if given.context_size.is_some() {
            self.context = None;
        }
        if given.max_concurrency != 0 {
            self.slots = None;
        }
        if given.device != plain.device {
            self.device = None;
        }
        if given.gpu_layers != plain.gpu_layers {
            self.gpu_layers = None;
        }
        if given.vram_budget_mib.is_some() {
            self.vram_mib = None;
        }
        if given.kv_type != plain.kv_type {
            self.kv_type = None;
        }
        if given.parking_mib.is_some() {
            self.parking_mib = None;
        }
        if given.mmproj.is_some() {
            self.vision = None;
        }
        self
    }
}

/// Who answers searches, as it is kept and set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "by", rename_all = "lowercase")]
pub enum SearchChoice {
    Wikipedia,
    Searxng {
        address: String,
    },
    Brave {
        /// Left out: the key that is known already.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<String>,
    },
}

impl SearchChoice {
    fn search(&self, before: &Search) -> Result<Search, String> {
        Ok(match self {
            Self::Wikipedia => Search::Wikipedia,
            Self::Searxng { address } => {
                let address = address.trim().trim_end_matches('/');
                match address.split_once("://") {
                    Some(("http" | "https", _)) => Search::Searxng(address.to_owned()),
                    Some(_) => {
                        return Err("The address must begin with http:// or https://.".to_owned())
                    }
                    None if address.is_empty() => return Err("The address is missing.".to_owned()),
                    None => Search::Searxng(format!("http://{address}")),
                }
            }
            Self::Brave { key } => match (key.as_deref().map(str::trim), before) {
                (Some(key), _) if !key.is_empty() => Search::Brave(key.to_owned()),
                (_, Search::Brave(key)) => Search::Brave(key.clone()),
                _ => return Err("Brave Search needs a key.".to_owned()),
            },
        })
    }

    fn of(search: &Search) -> Self {
        match search {
            Search::Wikipedia => Self::Wikipedia,
            Search::Searxng(address) => Self::Searxng {
                address: address.clone(),
            },
            Search::Brave(key) => Self::Brave {
                key: Some(key.clone()),
            },
        }
    }
}

/// The file with what was set.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
struct Kept {
    /// The model that was used last.
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<PathBuf>,
    models: BTreeMap<String, Choices>,
    #[serde(skip_serializing_if = "Option::is_none")]
    search: Option<SearchChoice>,
}

impl Kept {
    fn read(file: Option<&Path>) -> Self {
        let text = file.and_then(|file| std::fs::read_to_string(file).ok());
        text.and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    }

    /// Change the file. A file that cannot be written changes nothing for this run.
    fn change(file: Option<&Path>, change: impl FnOnce(&mut Self)) {
        let Some(file) = file else { return };
        let mut kept = Self::read(Some(file));
        change(&mut kept);
        let write = || -> std::io::Result<()> {
            if let Some(folder) = file.parent() {
                std::fs::create_dir_all(folder)?;
            }
            let new = file.with_extension("new");
            std::fs::write(&new, serde_json::to_vec_pretty(&kept)?)?;
            std::fs::rename(&new, file)
        };
        if let Err(error) = write() {
            tracing::warn!(
                "the settings could not be kept in {}: {error}",
                file.display()
            );
        }
    }
}

/// The whole path, so that it is the same wherever Loki is started.
fn key_of(model: &Path) -> String {
    let whole = std::path::absolute(model).unwrap_or_else(|_| model.to_owned());
    whole.to_string_lossy().replace('\\', "/")
}

/// The configuration to start with: what the command line leaves open is as it was set on
/// the page for this model.
pub(crate) fn with_kept(mut config: ServerConfig) -> ServerConfig {
    let kept = Kept::read(config.settings_file.as_deref());
    if config.model_path.as_os_str().is_empty() {
        if let Some(model) = kept.model.filter(|model| model.exists()) {
            config.model_path = model;
        }
    }
    if config.agent.search == Search::Wikipedia {
        if let Some(Ok(search)) = kept.search.map(|choice| choice.search(&Search::Wikipedia)) {
            config.agent.search = search;
        }
    }
    let choices = kept.models.get(&key_of(&config.model_path)).cloned();
    let choices = choices.unwrap_or_default().under(&config);
    if config.model_path.as_os_str().is_empty() {
        return config;
    }
    let model = config.model_path.clone();
    choices.apply(&config, &model).unwrap_or(config)
}

/// What the head of a model file says.
#[derive(Debug, Clone, Default, Serialize)]
struct Head {
    architecture: Option<String>,
    context: Option<usize>,
    layers: Option<usize>,
    /// Its cache has a fixed size, to divide between a few long chats or many agents.
    together: bool,
    /// The GPU makes its answers one after the other.
    turns: bool,
    /// The file has an image encoder of its own.
    #[serde(skip)]
    sees: bool,
}

fn head_of(path: &Path) -> Head {
    let gguf = path
        .extension()
        .is_some_and(|end| end.eq_ignore_ascii_case("gguf"));
    let file = if gguf {
        loki_gguf::GgufFile::open_header_only(path).ok()
    } else {
        None
    };
    let Some(file) = file else {
        let container = loki_formats::LegacyV3File::open(path).ok();
        let text = container.as_ref().and_then(|file| file.component("text"));
        let number = |name: &str| {
            let value = text?.config.as_ref()?.get(name)?.as_u64()?;
            usize::try_from(value).ok()
        };
        return Head {
            architecture: loki_formats::architecture_of(path),
            context: number("max_position_embeddings"),
            layers: number("num_hidden_layers"),
            together: false,
            turns: true,
            sees: container
                .as_ref()
                .is_some_and(loki_formats::legacy_v3_vision::has_deepseek_v41_vision),
        };
    };
    let architecture = file.architecture().map(str::to_owned);
    // Not every file begins its keys with the name of its architecture.
    let number = |name: &str| {
        let end = format!(".{name}");
        let key = file.metadata().keys().find(|key| {
            key.strip_suffix(&end)
                .is_some_and(|begin| !begin.contains('.'))
        })?;
        usize::try_from(file.get_u64(key)?).ok()
    };
    let experts = number("expert_count").unwrap_or(0);
    let own = architecture
        .as_deref()
        .is_none_or(loki_engine::is_own_architecture);
    Head {
        context: number("context_length"),
        layers: number("block_count"),
        together: !own && experts == 0,
        turns: loki_engine::answers_in_turn(architecture.as_deref().unwrap_or_default(), experts),
        architecture,
        sees: false,
    }
}

#[derive(Debug, Clone, Serialize)]
struct Installed {
    /// Its path, as the page names it.
    id: String,
    name: String,
    bytes: u64,
    vision: bool,
    #[serde(flatten)]
    head: Head,
}

const PARTS: &str = "-00001-of-";

fn is_model(name: &str) -> bool {
    let name = name.to_lowercase();
    let part = name.contains("-of-") && !name.contains(PARTS);
    let other = ["mmproj", "mtp", "imatrix", "draft", "dflash", "engram"];
    let kind = name.ends_with(".gguf") || name.ends_with(".ninfer");
    kind && !part && !other.iter().any(|word| name.contains(word))
}

/// The architectures that see with a file of their own beside the model.
const SEEING: &[&str] = &[
    "qwen4exp",
    "muse-glimmer",
    "mimo2",
    "glm5-next",
    "minimaxm31_sakura",
];

/// The file with which this model sees, if it can and has one.
pub fn eyes_of(model: &Path) -> Option<PathBuf> {
    let projector = projector_of(model)?;
    let architecture = head_of(model).architecture?;
    SEEING.contains(&architecture.as_str()).then_some(projector)
}

/// The file for pictures that belongs to a model: it is alone with it in a folder.
fn projector_of(model: &Path) -> Option<PathBuf> {
    let files = std::fs::read_dir(model.parent()?).ok()?;
    let names: Vec<PathBuf> = files.flatten().map(|file| file.path()).collect();
    let name = |path: &Path| {
        path.file_name()
            .map(|name| name.to_string_lossy().to_lowercase())
    };
    let has = |path: &Path, word: &str| name(path).is_some_and(|name| name.contains(word));
    let families = names
        .iter()
        .filter(|path| name(path).is_some_and(|name| is_model(&name)));
    let stem =
        |path: &PathBuf| -> String { name(path).unwrap_or_default().chars().take(6).collect() };
    let families: std::collections::BTreeSet<String> = families.map(stem).collect();
    if families.len() > 1 {
        return None;
    }
    let mut found: Vec<PathBuf> = names
        .into_iter()
        .filter(|path| has(path, "mmproj") && has(path, ".gguf"))
        .collect();
    found.sort_by_key(|path| (!has(path, "f16"), path.clone()));
    found.into_iter().next()
}

/// A model as it is published: a folder with its configuration and weights.
fn has_weights(folder: &Path) -> bool {
    let files = std::fs::read_dir(folder).into_iter().flatten().flatten();
    let mut ends = files.filter_map(|file| Some(file.path().extension()?.to_owned()));
    ends.any(|end| end == "safetensors")
}

/// All models below the folder for models, and the one in use.
fn installed(state: &AppState) -> Vec<(PathBuf, Installed)> {
    fn collect(folder: &Path, depth: usize, found: &mut Vec<PathBuf>) {
        let files = std::fs::read_dir(folder).into_iter().flatten().flatten();
        for path in files.map(|file| file.path()) {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            if path.join("config.json").is_file() && has_weights(&path) {
                found.push(path.clone());
            } else if path.is_dir() {
                if depth < 3 && !name.starts_with('.') {
                    collect(&path, depth + 1, found);
                }
            } else if is_model(&name) {
                found.push(path.clone());
            }
        }
    }
    let config = state.config();
    let mut paths = Vec::new();
    if let Some(folder) = &config.models_dir {
        collect(folder, 0, &mut paths);
    }
    for path in [&config.model_path, &state.started_with().model_path] {
        let same = |other: &PathBuf| same_file(other, path);
        if !path.as_os_str().is_empty() && path.exists() && !paths.iter().any(same) {
            paths.push(path.clone());
        }
    }
    let describe = |path: PathBuf| {
        let meta = std::fs::metadata(&path).ok();
        let changed = meta.as_ref().and_then(|meta| meta.modified().ok());
        let mut heads = state
            .control()
            .heads
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let head = match heads.get(&path) {
            Some((time, head)) if *time == changed => head.clone(),
            _ => {
                let head = head_of(&path);
                heads.insert(path.clone(), (changed, head.clone()));
                head
            }
        };
        let file = path.file_name().unwrap_or_default().to_string_lossy();
        let name = file.trim_end_matches(".gguf").trim_end_matches(".ninfer");
        let bytes = match name.split_once(PARTS) {
            None if path.is_dir() => {
                let files = std::fs::read_dir(&path).into_iter().flatten().flatten();
                files
                    .filter_map(|file| file.metadata().ok())
                    .map(|meta| meta.len())
                    .sum()
            }
            None => meta.map_or(0, |meta| meta.len()),
            Some((begin, _)) => {
                let folder = path
                    .parent()
                    .and_then(|folder| std::fs::read_dir(folder).ok());
                let parts = folder.into_iter().flatten().flatten();
                let parts =
                    parts.filter(|part| part.file_name().to_string_lossy().starts_with(begin));
                parts
                    .filter_map(|part| part.metadata().ok())
                    .map(|meta| meta.len())
                    .sum()
            }
        };
        let installed = Installed {
            id: key_of(&path),
            name: name
                .split_once(PARTS)
                .map_or(name, |(name, _)| name)
                .to_owned(),
            bytes,
            vision: head.sees || eyes_of(&path).is_some(),
            head,
        };
        (path, installed)
    };
    let mut all: Vec<_> = paths.into_iter().map(describe).collect();
    all.sort_by_key(|(_, model)| (model.bytes, model.name.clone()));
    all
}

fn same_file(one: &Path, other: &Path) -> bool {
    let whole = |path: &Path| std::fs::canonicalize(path).ok();
    one == other || (whole(one).is_some() && whole(one) == whole(other))
}

/// Changes reach files and programs of this computer, so whoever can use the server from
/// elsewhere needs its key.
fn refuse(state: &AppState, rid: &RequestId) -> Option<Response> {
    let config = state.started_with();
    if state.api_key().is_some() || crate::guard::is_loopback_bind(&config.host) {
        return None;
    }
    let message = "This server can be reached from other computers. Start it with --api-key to change its settings here.";
    Some(openai_error(
        StatusCode::FORBIDDEN,
        "permission_error",
        "settings_locked",
        message,
        rid,
    ))
}

/// `GET /v1/server`
pub async fn about(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
) -> Response {
    let locked = refuse(&state, &rid).is_some();
    let work = move || {
        // First, so that what follows is of the new model if this says that it is there.
        let changing = state.control().changing();
        let config = state.config();
        let kept = Kept::read(config.settings_file.as_deref());
        let models: Vec<Installed> = installed(&state)
            .into_iter()
            .map(|(_, model)| model)
            .collect();
        let memory = loki_engine::memory::HostMemory::query();
        let info = state.model_info();
        let engine = state.engine();
        let current = models
            .iter()
            .find(|model| same_file(Path::new(&model.id), &config.model_path))
            .map(|model| model.id.clone());
        let download = state.control().download().as_ref().map(|download| {
            let (path, error) = match &download.result {
                Some(Ok(path)) => (Some(path.clone()), None),
                Some(Err(error)) => (None, Some(error.clone())),
                None => (None, None),
            };
            json!({
                "name": download.name,
                "done": download.done.load(Ordering::Relaxed),
                "total": download.total.load(Ordering::Relaxed),
                "model": path,
                "error": error,
            })
        });
        let given = |choice: bool| choice.then_some(true);
        let first = state.started_with();
        let plain = ServerConfig::new("");
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "locked": locked,
            "changing": changing,
            "problem": state.control().problem(),
            "ready": state.is_ready(),
            "model": current,
            "models": models,
            "models_folder": config.models_dir.as_ref().map(|path| path.display().to_string()),
            "choices": kept.models,
            // What the command line says is not remembered for the next start.
            "command_line": {
                "context": given(first.context_size.is_some()),
                "slots": given(first.max_concurrency != 0),
                "device": given(first.device != plain.device),
                "gpu_layers": given(first.gpu_layers != plain.gpu_layers),
                "vram_mib": given(first.vram_budget_mib.is_some()),
                "kv_type": given(first.kv_type != plain.kv_type),
                "parking_mib": given(first.parking_mib.is_some()),
            },
            "now": info.map(|info| json!({
                "context": info.context_capacity,
                "slots": info.max_slots,
                "backend": info.backend,
                "kv_type": info.kv_type,
                "vision": info.vision.is_some(),
                "parameters": info.n_params,
                "quantization": info.quantization,
                "architecture": info.architecture,
                "trained_context": info.context_length,
                "layers": info.n_layer,
                "warnings": info.warnings,
            })),
            "parked": engine.map(|engine| engine.parked()),
            "agents": state.listeners().runs(),
            "waiting": state.waiting_requests(),
            "memory": {"total": memory.total_bytes(), "free": memory.available_bytes()},
            "gpus": adapters(),
            "download": download,
            "search": match &config.agent.search {
                Search::Wikipedia => json!({"by": "wikipedia"}),
                Search::Searxng(address) => json!({"by": "searxng", "address": address}),
                Search::Brave(_) => json!({"by": "brave", "has_key": true}),
            },
            "catalog": catalog(&models),
        })
    };
    match tokio::task::spawn_blocking(work).await {
        Ok(about) => Json(about).into_response(),
        Err(_) => bad_request("settings", "The settings could not be read.", &rid),
    }
}

/// The names of the graphics processors, asked for once: that takes a moment.
fn adapters() -> &'static [String] {
    static NAMES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| {
        let mut names: Vec<String> = loki_engine::gpu::list_adapters()
            .into_iter()
            .filter(|adapter| adapter.device_type != "Cpu")
            .map(|adapter| adapter.name)
            .collect();
        names.sort();
        names.dedup();
        names
    })
}

/// Models that can be had with one click.
fn catalog(installed: &[Installed]) -> Vec<Value> {
    let there = |file: &str| {
        let file = file.trim_end_matches(".gguf");
        installed
            .iter()
            .any(|model| model.name.eq_ignore_ascii_case(file))
    };
    let entries = loki_registry::catalog().iter();
    entries
        .filter(|entry| !there(entry.filename))
        .map(|entry| {
            json!({
                "id": entry.id, "name": entry.name, "bytes": entry.size_bytes,
                "about": entry.description, "context": entry.context_length,
            })
        })
        .collect()
}

#[derive(Debug, Deserialize)]
pub struct Change {
    /// The `id` of an installed model.
    #[serde(default)]
    model: Option<String>,
    /// How to load it. Left out: as before.
    #[serde(default)]
    choices: Option<Choices>,
    #[serde(default)]
    search: Option<SearchChoice>,
}

/// `POST /v1/server`: change something. Another model is loaded in the background.
pub async fn change(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    body: Result<Json<Change>, JsonRejection>,
) -> Response {
    if let Some(refused) = refuse(&state, &rid) {
        return refused;
    }
    let Json(body) = match body {
        Ok(body) => body,
        Err(rejection) => return json_rejection_response(rejection, false, &rid),
    };
    let file = state.config().settings_file.clone();
    if let Some(choice) = &body.search {
        let mut config = (*state.config()).clone();
        match choice.search(&config.agent.search) {
            Ok(search) => config.agent.search = search,
            Err(error) => return bad_request("search", error, &rid),
        }
        let kept = SearchChoice::of(&config.agent.search);
        state.set_config(config);
        Kept::change(file.as_deref(), |all| all.search = Some(kept));
    }
    if body.model.is_none() && body.choices.is_none() {
        return Json(json!({"loading": false})).into_response();
    }
    let prepare = {
        let state = state.clone();
        move || -> Result<(ServerConfig, String, Choices), String> {
            let config = state.config();
            let path = match &body.model {
                Some(id) => installed(&state)
                    .into_iter()
                    .find(|(_, model)| model.id == *id)
                    .map(|(path, _)| path)
                    .ok_or_else(|| format!("There is no model '{id}' any more."))?,
                None => config.model_path.clone(),
            };
            if path.as_os_str().is_empty() {
                return Err("Choose a model first.".to_owned());
            }
            let key = key_of(&path);
            let kept = Kept::read(config.settings_file.as_deref());
            let choices = body.choices.or_else(|| kept.models.get(&key).cloned());
            let choices = choices.unwrap_or_default();
            let mut new = choices.apply(&state.started_with(), &path)?;
            new.agent = config.agent.clone();
            Ok((new, key, choices))
        }
    };
    let prepared = tokio::task::spawn_blocking(prepare).await;
    let (new, key, choices) = match prepared {
        Ok(Ok(prepared)) => prepared,
        Ok(Err(error)) => return bad_request("settings", error, &rid),
        Err(_) => return bad_request("settings", "The model could not be read.", &rid),
    };
    if state.control().changing.swap(true, Ordering::AcqRel) {
        return bad_request("changing", "Another model is being loaded already.", &rid);
    }
    state.control().set_problem(None);
    tokio::spawn(async move {
        let model = new.model_path.clone();
        if load_instead(&state, new).await {
            Kept::change(file.as_deref(), |all| {
                all.model = Some(PathBuf::from(key_of(&model)));
                all.models.insert(key, choices);
            });
        }
        state.control().changing.store(false, Ordering::Release);
    });
    (StatusCode::ACCEPTED, Json(json!({"loading": true}))).into_response()
}

/// Replace the model. If the new one cannot be loaded, the old one comes back.
async fn load_instead(state: &AppState, new: ServerConfig) -> bool {
    state.listeners().stop_all();
    let old = state.config();
    let name = |config: &ServerConfig| {
        let name = config.model_path.file_name().unwrap_or_default();
        name.to_string_lossy().into_owned()
    };
    if let Some(engine) = state.take_engine() {
        let since = std::time::Instant::now();
        while engine.handles() > 1 {
            if since.elapsed() > LAST_ANSWERS {
                state.control().set_problem(Some(
                    "The model is still answering another program. Try again later.".to_owned(),
                ));
                state.set_engine(engine);
                return false;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // Its memory is needed for the next one.
        let _ = tokio::task::spawn_blocking(move || drop(engine)).await;
    }
    let load = |config: Arc<ServerConfig>| async move {
        let load = move || {
            let path = config.model_path.clone();
            without_panic(|| load_engine(&config, path, config.context_size, config.device))
        };
        let loaded = tokio::task::spawn_blocking(load).await;
        loaded.unwrap_or_else(|error| Err(error.to_string()))
    };
    state.set_config(new);
    let error = match load(state.config()).await {
        Ok(engine) => {
            state.set_engine(engine);
            return true;
        }
        Err(error) => error,
    };
    tracing::warn!("{} could not be loaded: {error}", name(&state.config()));
    let mut problem = format!("{} could not be loaded: {error}", name(&state.config()));
    state.set_config((*old).clone());
    if !old.model_path.as_os_str().is_empty() {
        match load(old).await {
            Ok(engine) => {
                problem += "\nThe model from before is back.";
                state.set_engine(engine);
            }
            Err(error) => state.set_error(error),
        }
    }
    state.control().set_problem(Some(problem));
    false
}

#[derive(Debug, Deserialize)]
pub struct Wanted {
    /// `owner/name:Q4_K_M`, or an id of the catalog.
    model: String,
}

/// `POST /v1/server/download`: get a model from Hugging Face, with its file for pictures.
pub async fn download(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    body: Result<Json<Wanted>, JsonRejection>,
) -> Response {
    if let Some(refused) = refuse(&state, &rid) {
        return refused;
    }
    let Json(body) = match body {
        Ok(body) => body,
        Err(rejection) => return json_rejection_response(rejection, false, &rid),
    };
    let Some(folder) = state.config().models_dir.clone() else {
        return bad_request(
            "no_models_folder",
            "This server has no folder for models.",
            &rid,
        );
    };
    // People paste the address of the page.
    let wanted = body.model.trim().trim_end_matches('/');
    let wanted = wanted
        .strip_prefix("https://huggingface.co/")
        .unwrap_or(wanted);
    let entry = loki_registry::find(wanted);
    let spec = RepoSpec::parse(wanted);
    if entry.is_none() && spec.is_none() {
        let message = "Name a model as owner/name or owner/name:Q4_K_M.";
        return bad_request("unknown_model", message, &rid);
    }
    let mut current = state.control().download();
    if current
        .as_ref()
        .is_some_and(|download| download.result.is_none())
    {
        return bad_request("downloading", "Another model is being downloaded.", &rid);
    }
    let (done, total) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let work = {
        let (state, done, total) = (state.clone(), Arc::clone(&done), Arc::clone(&total));
        async move {
            let result = get(entry, spec, &folder, done, total).await;
            let result = result.map(|path| key_of(&path));
            if let Some(download) = state.control().download().as_mut() {
                download.result = Some(result);
            }
        }
    };
    *current = Some(Download {
        name: wanted.to_owned(),
        done,
        total,
        result: None,
        task: Some(tokio::spawn(work).abort_handle()),
    });
    (StatusCode::ACCEPTED, Json(json!({"downloading": wanted}))).into_response()
}

async fn get(
    entry: Option<&'static loki_registry::ModelEntry>,
    spec: Option<RepoSpec>,
    folder: &Path,
    done: Arc<AtomicU64>,
    total: Arc<AtomicU64>,
) -> Result<PathBuf, String> {
    let text = |error: loki_registry::RegistryError| error.to_string();
    // Bytes of the files that are complete already.
    let before = Arc::new(AtomicU64::new(0));
    let progress: loki_registry::ProgressCallback = {
        let before = Arc::clone(&before);
        Arc::new(move |progress: loki_registry::DownloadProgress| {
            done.store(
                before.load(Ordering::Relaxed) + progress.downloaded,
                Ordering::Relaxed,
            );
        })
    };
    if let Some(entry) = entry {
        total.store(entry.size_bytes, Ordering::Relaxed);
        let path = loki_registry::download_model(entry, folder, false, Some(progress));
        return path.await.map_err(text);
    }
    let spec = spec.ok_or("There is no such model.")?;
    let files = hub::list_files(&spec.repo, None).await.map_err(text)?;
    let mut wanted = hub::choose(&spec, &files).map_err(text)?.files;
    wanted.extend(hub::projector(&files).cloned());
    total.store(wanted.iter().map(|file| file.size).sum(), Ordering::Relaxed);
    let sizes: Vec<(String, u64)> = wanted
        .iter()
        .map(|file| (file.path.clone(), file.size))
        .collect();
    let started = move |file: &hub::RepoFile| {
        let earlier = sizes.iter().take_while(|(path, _)| *path != file.path);
        before.store(earlier.map(|(_, size)| size).sum(), Ordering::Relaxed);
    };
    let folder = folder.join(spec.folder());
    let paths = hub::fetch(
        &spec.repo,
        None,
        &wanted,
        &folder,
        false,
        started,
        Some(progress),
    );
    let first = paths.await.map_err(text)?.into_iter().next();
    first.ok_or_else(|| "The model has no files.".to_owned())
}

/// `DELETE /v1/server/download`: end it. What is there already is used the next time.
pub async fn end_download(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
) -> Response {
    if let Some(refused) = refuse(&state, &rid) {
        return refused;
    }
    let ended = state.control().download().take();
    if let Some(task) = ended.and_then(|download| download.task) {
        task.abort();
    }
    Json(json!({"downloading": null})).into_response()
}

/* ---------- Skills ---------- */

/// `GET /v1/skills`: all skills with their text.
pub async fn skills(State(state): State<AppState>) -> Response {
    let config = state.config();
    let own_names: Vec<String> = config
        .agent
        .skills
        .iter()
        .flat_map(|folder| {
            let mut skills = loki_agent::Skills::default();
            skills.add_folder(folder);
            skills
                .all()
                .iter()
                .map(|skill| skill.name.clone())
                .collect::<Vec<_>>()
        })
        .collect();
    let all = config.agent.all_skills();
    let all: Vec<Value> = all
        .all()
        .iter()
        .map(|skill| {
            json!({
                "name": skill.name,
                "description": skill.description,
                "body": skill.body,
                "yours": own_names.contains(&skill.name),
            })
        })
        .collect();
    Json(json!({ "skills": all })).into_response()
}

#[derive(Debug, Deserialize)]
pub struct NewSkill {
    description: String,
    body: String,
}

fn skill_file(state: &AppState, name: &str) -> Result<PathBuf, &'static str> {
    let plain = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-';
    if name.is_empty() || name.len() > 60 || !name.chars().all(plain) {
        return Err("The name of a skill has small letters, digits and hyphens only.");
    }
    let folder = state.config().agent.skills.first().cloned();
    let folder = folder.ok_or("This server has no folder for skills.")?;
    Ok(folder.join(format!("{name}.md")))
}

/// `PUT /v1/skills/{name}`: write a skill of the user. It replaces one of the same name.
pub async fn put_skill(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    UrlPath(name): UrlPath<String>,
    body: Result<Json<NewSkill>, JsonRejection>,
) -> Response {
    if let Some(refused) = refuse(&state, &rid) {
        return refused;
    }
    let Json(body) = match body {
        Ok(body) => body,
        Err(rejection) => return json_rejection_response(rejection, false, &rid),
    };
    let file = match skill_file(&state, &name) {
        Ok(file) => file,
        Err(error) => return bad_request("invalid_skill", error, &rid),
    };
    let description = body
        .description
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let text = format!(
        "---\nname: {name}\ndescription: {description}\n---\n\n{}\n",
        body.body.trim()
    );
    let good = Skill::parse(&text).is_some_and(|skill| !skill.description.is_empty());
    if !good {
        let message = "A skill needs a description and instructions.";
        return bad_request("invalid_skill", message, &rid);
    }
    let write = || {
        std::fs::create_dir_all(file.parent().unwrap_or(Path::new(".")))?;
        std::fs::write(&file, text)
    };
    match write() {
        Ok(()) => Json(json!({"saved": name})).into_response(),
        Err(error) => bad_request("not_saved", format!("{}: {error}", file.display()), &rid),
    }
}

/// `DELETE /v1/skills/{name}`: remove a skill of the user that was written on the page.
pub async fn delete_skill(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    UrlPath(name): UrlPath<String>,
) -> Response {
    if let Some(refused) = refuse(&state, &rid) {
        return refused;
    }
    let removed = skill_file(&state, &name)
        .map_err(str::to_owned)
        .and_then(|file| std::fs::remove_file(&file).map_err(|error| error.to_string()));
    match removed {
        Ok(()) => Json(json!({"deleted": name})).into_response(),
        Err(error) => bad_request("not_deleted", error, &rid),
    }
}

/* ---------- Memory ---------- */

/// Entries of a memory that are shown, the latest of them.
const ENTRIES: usize = 400;

/// The memory with this name, or the answer that there is none.
fn memory(state: &AppState, name: &str, rid: &RequestId) -> Result<Arc<Project>, Box<Response>> {
    if let Some(refused) = refuse(state, rid) {
        return Err(Box::new(refused));
    }
    let memories = state.config().agent.memories();
    let found = memories.into_iter().find(|(place, _)| *place == name);
    found.map(|(_, project)| project).ok_or_else(|| {
        Box::new(bad_request(
            "invalid_memory",
            "There is no such memory: 'chats' has notes for all chats, 'project' is there if the \
             server was started with --workspace.",
            rid,
        ))
    })
}

/// `GET /v1/memory`: what is remembered for later chats, the latest first.
pub async fn memories(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
) -> Response {
    if let Some(refused) = refuse(&state, &rid) {
        return refused;
    }
    // A large project may have to be read first.
    let read = tokio::task::spawn_blocking(move || {
        let memories = state.config().agent.memories().into_iter();
        let memories = memories.map(|(name, project)| {
            let entries = project.entries();
            let latest = entries.iter().rev().take(ENTRIES).map(|entry| {
                let mut shown = serde_json::to_value(entry).unwrap_or_default();
                shown["id"] = entry.id().into();
                shown
            });
            json!({
                "name": name,
                "folder": (name == "project").then(|| loki_agent::plain_path(project.root())),
                "count": entries.len(),
                "entries": latest.collect::<Vec<_>>(),
            })
        });
        memories.collect::<Vec<_>>()
    });
    match read.await {
        Ok(memories) => Json(json!({ "memories": memories })).into_response(),
        Err(error) => bad_request("not_read", error.to_string(), &rid),
    }
}

#[derive(Debug, Deserialize)]
pub struct NewNote {
    text: String,
}

/// `POST /v1/memory/{name}`: keep a note.
pub async fn remember(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    UrlPath(name): UrlPath<String>,
    body: Result<Json<NewNote>, JsonRejection>,
) -> Response {
    let Json(NewNote { text }) = match body {
        Ok(body) => body,
        Err(rejection) => return json_rejection_response(rejection, false, &rid),
    };
    match memory(&state, &name, &rid) {
        Ok(memory) => match memory.remember(&text) {
            Ok(is_new) => Json(json!({"kept": true, "is_new": is_new})).into_response(),
            Err(error) => bad_request("not_saved", error.to_string(), &rid),
        },
        Err(refused) => *refused,
    }
}

fn forget(state: &AppState, name: &str, id: Option<&str>, rid: &RequestId) -> Response {
    match memory(state, name, rid) {
        Ok(memory) => match memory.forget(id) {
            Ok(found) => Json(json!({"forgotten": found})).into_response(),
            Err(error) => bad_request("not_deleted", error.to_string(), rid),
        },
        Err(refused) => *refused,
    }
}

/// `DELETE /v1/memory/{name}`: forget everything in it.
pub async fn forget_all(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    UrlPath(name): UrlPath<String>,
) -> Response {
    forget(&state, &name, None, &rid)
}

/// `DELETE /v1/memory/{name}/{id}`
pub async fn forget_one(
    State(state): State<AppState>,
    Extension(rid): Extension<RequestId>,
    UrlPath((name, id)): UrlPath<(String, String)>,
) -> Response {
    forget(&state, &name, Some(&id), &rid)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str) -> PathBuf {
        let folder =
            std::env::temp_dir().join(format!("loki-control-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        folder
    }

    #[test]
    fn heads_tell_which_models_answer_in_turn() {
        let folder = folder("heads");
        let head = |arch: &str, experts: u32| {
            let mut file = loki_gguf::GgufBuilder::new();
            let text = loki_gguf::Value::String(arch.into());
            file.add_metadata("general.architecture", text);
            let experts = loki_gguf::Value::U32(experts);
            file.add_metadata(&format!("{arch}.expert_count"), experts);
            let path = folder.join(format!("{arch}.gguf"));
            std::fs::write(&path, file.build().unwrap()).unwrap();
            let head = head_of(&path);
            assert_eq!(head.architecture.as_deref(), Some(arch));
            (head.together, head.turns)
        };
        assert_eq!(head("qwen3", 0), (true, false));
        assert_eq!(head("qwen3moe", 128), (false, true));
        assert_eq!(head("muse-glimmer", 0), (false, false));
        assert_eq!(head("qwen4exp", 0), (false, true));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn choices_change_only_what_they_name() {
        let mut first = ServerConfig::new("first.gguf");
        (first.context_size, first.model_alias) = (Some(4096), Some("mine".to_owned()));
        let choices = Choices {
            slots: Some(20),
            gpu_layers: Some("12".to_owned()),
            kv_type: Some("int8".to_owned()),
            ..Choices::default()
        };
        let new = choices.apply(&first, Path::new("second.gguf")).unwrap();
        assert_eq!((new.context_size, new.max_concurrency), (Some(4096), 20));
        assert_eq!(
            (new.gpu_layers, new.kv_type),
            (GpuLayers::Fixed(12), KvCacheType::Int8)
        );
        assert_eq!(new.model_alias, None);
        let same = choices.apply(&first, Path::new("first.gguf")).unwrap();
        assert_eq!(same.model_alias.as_deref(), Some("mine"));
        let wrong = Choices {
            device: Some("quantum".to_owned()),
            ..Choices::default()
        };
        assert!(wrong.apply(&first, Path::new("x.gguf")).is_err());
        assert!(serde_json::from_str::<Choices>(r#"{"contxt": 3}"#).is_err());
    }

    #[test]
    fn what_was_set_is_there_at_the_next_start() {
        let folder = folder("kept");
        let model = folder.join("a.gguf");
        std::fs::write(&model, "x").unwrap();
        let file = folder.join("data").join("server.json");
        Kept::change(Some(&file), |all| {
            all.model = Some(model.clone());
            let choices = Choices {
                context: Some(9000),
                slots: Some(9),
                ..Choices::default()
            };
            all.models.insert(key_of(&model), choices);
            all.search = Some(SearchChoice::Searxng {
                address: "http://here:1/".to_owned(),
            });
        });
        let mut config = ServerConfig::new("");
        (config.settings_file, config.max_concurrency) = (Some(file), 3);
        let started_with = config.clone();
        let config = with_kept(config);
        assert!(same_file(&config.model_path, &model));
        // "All automatic" on the page leaves only what the command line said.
        let state = AppState::started(config.clone(), started_with);
        let automatic = Choices::default().apply(&state.started_with(), &model);
        let automatic = automatic.unwrap();
        assert_eq!(
            (automatic.context_size, automatic.max_concurrency),
            (None, 3)
        );
        // The command line has named the slots.
        assert_eq!(
            (config.context_size, config.max_concurrency),
            (Some(9000), 3)
        );
        assert_eq!(
            config.agent.search,
            Search::Searxng("http://here:1".to_owned())
        );
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn models_are_found_with_their_files() {
        assert!(is_model("Qwen3-8B-Q4_K_M.gguf") && is_model("big-00001-of-00003.gguf"));
        for other in [
            "mmproj-f16.gguf",
            "big-00002-of-00003.gguf",
            "notes.txt",
            "x-mtp.gguf",
            "DFlash2-x-Q8_0.gguf",
        ] {
            assert!(!is_model(other), "{other}");
        }
        let folder = folder("models");
        let model = folder.join("sees-q4.gguf");
        std::fs::write(&model, "x").unwrap();
        assert_eq!(projector_of(&model), None);
        for name in ["mmproj-bf32.gguf", "mmproj-f16.gguf"] {
            std::fs::write(folder.join(name), "x").unwrap();
        }
        assert_eq!(projector_of(&model), Some(folder.join("mmproj-f16.gguf")));
        // With two models in the folder nobody knows to which one it belongs.
        std::fs::write(folder.join("another.gguf"), "x").unwrap();
        assert_eq!(projector_of(&model), None);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
