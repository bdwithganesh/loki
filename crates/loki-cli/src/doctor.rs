//! `loki doctor`: what this computer has to offer, and what runs on it.

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::Args;
use loki::engine::memory::HostMemory;
use loki::engine::{gpu, gpu_memory};
use loki::gguf::{simd_backend, SimdBackend};
use loki::registry::{self, format_bytes, hub};
use serde::Serialize;

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

#[derive(Args, Debug)]
pub struct DoctorArgs {
    /// Print machine-readable JSON.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Serialize)]
struct Report {
    version: &'static str,
    system: String,
    cpu: Cpu,
    memory_bytes: Option<u64>,
    memory_available_bytes: Option<u64>,
    gpus: Vec<Gpu>,
    /// Video memory that a model may use, on the GPU that Loki takes.
    video_memory_bytes: Option<u64>,
    models_dir: PathBuf,
    disk_free_bytes: Option<u64>,
    models: Vec<Model>,
    advice: Vec<String>,
}

#[derive(Debug, Serialize)]
struct Cpu {
    name: String,
    threads: usize,
    kernels: &'static str,
}

#[derive(Debug, PartialEq, Serialize)]
struct Gpu {
    name: String,
    kind: String,
    apis: Vec<String>,
    driver: String,
}

#[derive(Debug, Serialize)]
struct Model {
    path: PathBuf,
    architecture: Option<String>,
    bytes: u64,
    runs: Runs,
    /// Why it cannot be loaded.
    problem: Option<String>,
}

/// Where the weights of a model find room.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Runs {
    Gpu,
    GpuAndMemory,
    Memory,
    /// Neither holds all of it.
    Disk,
    Not,
}

impl Runs {
    fn of(bytes: u64, video: Option<u64>, memory: Option<u64>) -> Self {
        // Next to the weights there are the context and intermediate results.
        let video = video.unwrap_or(0) / 10 * 9;
        let memory = memory.unwrap_or(0) / 6 * 5;
        match bytes {
            _ if bytes <= video => Self::Gpu,
            _ if bytes > video.saturating_add(memory) => Self::Disk,
            _ if video > 0 => Self::GpuAndMemory,
            _ => Self::Memory,
        }
    }

    fn describe(self) -> &'static str {
        match self {
            Self::Gpu => "on the GPU",
            Self::GpuAndMemory => "GPU and main memory",
            Self::Memory => "main memory",
            Self::Disk => "partly from the disk",
            Self::Not => "cannot be loaded",
        }
    }
}

pub fn run(args: DoctorArgs, models_dir: &Path) -> Result<()> {
    let report = examine(models_dir);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", render(&report));
    }
    Ok(())
}

fn examine(models_dir: &Path) -> Report {
    let memory = HostMemory::query();
    let gpus = unique_gpus(gpu::list_adapters());
    let video = gpu_memory::available_mib()
        .filter(|_| !gpus.is_empty())
        .map(|mib| mib * MIB);
    let models = find_models(models_dir)
        .into_iter()
        .map(|(path, bytes)| look_at(path, bytes, video, memory.total_bytes()))
        .collect();
    let mut report = Report {
        version: loki::VERSION,
        system: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        cpu: Cpu {
            name: cpu_name().unwrap_or_else(|| "unknown".into()),
            threads: std::thread::available_parallelism().map_or(1, usize::from),
            kernels: match simd_backend() {
                SimdBackend::Avx512 => "AVX-512",
                SimdBackend::Avx2 => "AVX2",
                SimdBackend::Neon => "NEON",
                SimdBackend::Scalar => "portable",
            },
        },
        memory_bytes: memory.total_bytes(),
        memory_available_bytes: memory.available_bytes(),
        gpus,
        video_memory_bytes: video,
        disk_free_bytes: hub::free_space(existing(models_dir)),
        models_dir: models_dir.to_path_buf(),
        models,
        advice: Vec::new(),
    };
    report.advice = advice(&report);
    report
}

/// The folder itself or, before the first download, the one it will be made in.
fn existing(folder: &Path) -> &Path {
    folder
        .ancestors()
        .find(|path| path.is_dir())
        .unwrap_or(Path::new("."))
}

/// One entry per device, which every graphics API reports once.
fn unique_gpus(adapters: Vec<gpu::GpuAdapterInfo>) -> Vec<Gpu> {
    let mut gpus: Vec<Gpu> = Vec::new();
    for adapter in adapters {
        match gpus.iter_mut().find(|gpu| gpu.name == adapter.name) {
            Some(gpu) => {
                if !gpu.apis.contains(&adapter.backend) {
                    gpu.apis.push(adapter.backend);
                }
                if gpu.driver.is_empty() {
                    gpu.driver = adapter.driver_info;
                }
            }
            None => gpus.push(Gpu {
                name: adapter.name,
                kind: match adapter.device_type.as_str() {
                    "DiscreteGpu" => "discrete".into(),
                    "IntegratedGpu" => "integrated".into(),
                    "VirtualGpu" => "virtual".into(),
                    other => other.to_lowercase(),
                },
                apis: vec![adapter.backend],
                driver: adapter.driver_info,
            }),
        }
    }
    gpus
}

/// Models in the folder and the ones below it, with their size.
fn find_models(models_dir: &Path) -> Vec<(PathBuf, u64)> {
    let mut found = Vec::new();
    let mut folders = vec![models_dir.to_path_buf()];
    folders.extend(entries(models_dir).into_iter().filter(|path| path.is_dir()));
    for folder in folders {
        let mut files = Vec::new();
        for path in entries(&folder).into_iter().filter(|path| path.is_file()) {
            let size = path.metadata().map_or(0, |meta| meta.len());
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                continue;
            };
            let name_lower = name.to_ascii_lowercase();
            if name_lower.ends_with(".gguf") {
                files.push(hub::RepoFile {
                    path: name.to_string(),
                    size,
                    sha256: None,
                });
            } else if name_lower.ends_with(".ninfer") && !name_lower.contains("engram") {
                found.push((path, size));
            }
        }
        // Leaves out the files for image input and puts split models together.
        for model in hub::variants(&files) {
            found.push((folder.join(model.path()), model.size()));
        }
        if folder.join("config.json").is_file() {
            let weights = |path: &PathBuf| {
                path.extension()
                    .is_some_and(|ext| ext == "safetensors" || ext == "bin")
            };
            let bytes = entries(&folder)
                .iter()
                .filter(|path| weights(path))
                .map(|path| path.metadata().map_or(0, |meta| meta.len()))
                .sum();
            if bytes > 0 {
                found.push((folder, bytes));
            }
        }
    }
    found.sort();
    found
}

fn entries(folder: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(folder)
        .map(|entries| entries.flatten().map(|entry| entry.path()).collect())
        .unwrap_or_default()
}

fn look_at(path: PathBuf, bytes: u64, video: Option<u64>, memory: Option<u64>) -> Model {
    let (architecture, problem) = match loki::formats::inspect(&path) {
        Ok(report) if report.loadable => (report.architecture, None),
        Ok(report) => {
            let problem = report.hint.unwrap_or_else(|| "not supported".into());
            (report.architecture, Some(problem))
        }
        Err(error) => (None, Some(error.to_string())),
    };
    Model {
        path,
        architecture,
        bytes,
        runs: match problem {
            Some(_) => Runs::Not,
            None => Runs::of(bytes, video, memory),
        },
        problem,
    }
}

fn advice(report: &Report) -> Vec<String> {
    let mut advice = Vec::new();
    if report.gpus.is_empty() {
        advice.push(
            "No GPU was found, so models run on the CPU. If there is one, install the current driver of its maker: Loki needs Vulkan, Direct3D 12 or Metal."
                .into(),
        );
    }
    if report.cpu.kernels == "portable" {
        advice.push(if cfg!(target_arch = "x86_64") {
            "The CPU has no AVX2, so work that is left to it takes several times longer.".into()
        } else {
            "The CPU kernels are not tuned for this processor yet. Prefer models that fit on the GPU.".into()
        });
    }
    if report.memory_available_bytes.is_some_and(|b| b < 4 * GIB) {
        advice.push(
            "Less than 4 GiB of main memory are free. Close other programs or use --low-memory."
                .into(),
        );
    }
    if report.models.iter().any(|m| m.runs == Runs::Disk) {
        advice.push(
            "Models larger than video and main memory together read weights from the disk while they answer. Keep them on the fastest NVMe drive you have."
                .into(),
        );
    }
    if report.models.iter().all(|m| m.runs == Runs::Not) {
        advice.push(match suggestion(report) {
            Some(id) => format!("There is no model that runs here yet. Start with: loki chat {id}"),
            None => {
                "There is no model that runs here yet. See `loki models` for small ones.".into()
            }
        });
    }
    advice
}

/// The largest model of the catalog that this computer holds easily.
fn suggestion(report: &Report) -> Option<&'static str> {
    let room = report
        .video_memory_bytes
        .max(report.memory_available_bytes.map(|bytes| bytes / 2))?;
    registry::catalog()
        .iter()
        .filter(|entry| entry.size_bytes * 2 < room)
        .max_by_key(|entry| entry.size_bytes)
        .map(|entry| entry.id)
}

fn render(report: &Report) -> String {
    let size = |bytes: Option<u64>| bytes.map_or("unknown".into(), format_bytes);
    let mut out = format!("Loki {} on {}\n\n", report.version, report.system);
    let mut line = |name: &str, text: String| out += &format!("{name:<14}{text}\n");
    let cpu = &report.cpu;
    line("Processor", cpu.name.clone());
    line(
        "",
        format!("{} threads, {} kernels", cpu.threads, cpu.kernels),
    );
    line(
        "Memory",
        format!(
            "{}, {} free",
            size(report.memory_bytes),
            size(report.memory_available_bytes)
        ),
    );
    for gpu in &report.gpus {
        line("GPU", gpu.name.clone());
        let mut details = vec![gpu.kind.clone(), gpu.apis.join(", ")];
        if !gpu.driver.is_empty() {
            details.push(format!("driver {}", gpu.driver));
        }
        line("", details.join("; "));
    }
    if let Some(video) = report.video_memory_bytes {
        line("Video memory", format!("{} usable", format_bytes(video)));
    }
    line(
        "Models in",
        format!(
            "{} ({} free)",
            report.models_dir.display(),
            size(report.disk_free_bytes)
        ),
    );
    if !report.models.is_empty() {
        out.push('\n');
    }
    let name = |model: &Model| {
        let path = model.path.strip_prefix(&report.models_dir);
        path.unwrap_or(&model.path).display().to_string()
    };
    let width = report.models.iter().map(|m| name(m).len()).max();
    for model in &report.models {
        out += &format!(
            "  {:<width$}  {:>10}  {}\n",
            name(model),
            format_bytes(model.bytes),
            model.problem.as_deref().unwrap_or(model.runs.describe()),
            width = width.unwrap_or(0)
        );
    }
    for advice in &report.advice {
        out += &format!("\n{advice}\n");
    }
    out
}

#[cfg(target_arch = "x86_64")]
fn cpu_name() -> Option<String> {
    use std::arch::x86_64::__cpuid;
    #[allow(unused_unsafe)]
    // SAFETY: every x86-64 processor has the instruction.
    let leaf = |leaf: u32| unsafe { __cpuid(leaf) };
    if leaf(0x8000_0000).eax < 0x8000_0004 {
        return None;
    }
    let bytes: Vec<u8> = (0x8000_0002..=0x8000_0004)
        .map(leaf)
        .flat_map(|r| [r.eax, r.ebx, r.ecx, r.edx])
        .flat_map(u32::to_le_bytes)
        .take_while(|&byte| byte != 0)
        .collect();
    let name = String::from_utf8_lossy(&bytes);
    Some(name.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|name| !name.is_empty())
}

#[cfg(target_os = "macos")]
#[cfg(not(target_arch = "x86_64"))]
fn cpu_name() -> Option<String> {
    let output = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()?;
    let name = String::from_utf8_lossy(&output.stdout).trim().to_string();
    Some(name).filter(|name| !name.is_empty())
}

#[cfg(not(any(target_arch = "x86_64", target_os = "macos")))]
fn cpu_name() -> Option<String> {
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let field = |name: &str| {
        let line = info.lines().find(|line| line.starts_with(name))?;
        Some(line.split_once(':')?.1.trim().to_string())
    };
    // ARM processors only have a number, unless the system names the computer.
    field("model name")
        .or_else(|| field("Model"))
        .or_else(|| field("CPU part").map(|part| format!("ARM processor, part {part}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report() -> Report {
        Report {
            version: "1.2.3",
            system: "test".into(),
            cpu: Cpu {
                name: "A processor".into(),
                threads: 8,
                kernels: "AVX2",
            },
            memory_bytes: Some(32 * GIB),
            memory_available_bytes: Some(20 * GIB),
            gpus: Vec::new(),
            video_memory_bytes: None,
            models_dir: "models".into(),
            disk_free_bytes: None,
            models: Vec::new(),
            advice: Vec::new(),
        }
    }

    #[test]
    fn tells_where_a_model_finds_room() {
        let of = |gib, video: u64, memory: u64| {
            Runs::of(gib * GIB, Some(video * GIB), Some(memory * GIB))
        };
        assert_eq!(of(10, 16, 32), Runs::Gpu);
        assert_eq!(of(16, 16, 32), Runs::GpuAndMemory);
        assert_eq!(of(10, 0, 32), Runs::Memory);
        assert_eq!(of(60, 16, 32), Runs::Disk);
        assert_eq!(Runs::of(1, None, None), Runs::Disk);
    }

    #[test]
    fn a_new_user_gets_a_command_to_start_with() {
        let mut report = report();
        report.advice = advice(&report);
        let text = render(&report);
        assert!(text.contains("loki chat "), "{text}");
        assert!(text.contains("No GPU was found"), "{text}");
        assert!(text.contains("unknown"), "{text}");
        report.memory_available_bytes = None;
        assert!(advice(&report)
            .iter()
            .any(|line| line.contains("loki models")));
    }

    #[test]
    fn devices_are_listed_once() {
        let adapter = |name: &str, backend: &str| gpu::GpuAdapterInfo {
            name: name.into(),
            backend: backend.into(),
            device_type: "DiscreteGpu".into(),
            vendor: 1,
            device: 2,
            driver: String::new(),
            driver_info: String::new(),
        };
        let gpus = unique_gpus(vec![
            adapter("A", "Vulkan"),
            adapter("B", "Vulkan"),
            adapter("A", "Dx12"),
        ]);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].apis, ["Vulkan", "Dx12"]);
        assert_eq!(gpus[0].kind, "discrete");
    }

    #[test]
    fn a_missing_folder_has_no_models() {
        let folder = Path::new("no/such/folder");
        assert!(find_models(folder).is_empty());
        assert!(existing(folder).is_dir());
    }
}
