//! Getting models: `loki download`, and models named by their repository in
//! `loki run`, `loki serve` and `loki chat`.

use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use clap::Args;
use loki::registry::{self, format_bytes, hub, hub::RepoSpec};

#[derive(Args, Debug)]
pub struct DownloadArgs {
    /// Hugging Face repository, `owner/name` or `owner/name:Q4_K_M` for a certain
    /// quantization, or an id of the built-in catalog (see `loki models`).
    #[arg(value_name = "MODEL")]
    id: Option<String>,
    /// Only show what the repository offers.
    #[arg(long, requires = "id")]
    list: bool,
    /// Get the file for image input (mmproj) as well.
    #[arg(long, requires = "id")]
    vision: bool,
    /// Hugging Face repository (owner/name) of a single file.
    #[arg(long)]
    repo: Option<String>,
    /// File name inside the repository.
    #[arg(long)]
    file: Option<String>,
    /// Git revision or branch.
    #[arg(long)]
    revision: Option<String>,
    /// Download again even if the file is there.
    #[arg(long)]
    force: bool,
    /// Explicit destination file path (only with --repo/--file).
    #[arg(long)]
    output: Option<PathBuf>,
}

pub async fn run(args: DownloadArgs, models_dir: &Path) -> Result<()> {
    let revision = args.revision.as_deref();
    let path = match (&args.id, &args.repo, &args.file) {
        (None, Some(repo), Some(file)) => {
            let progress = Some(progress());
            match &args.output {
                Some(output) => {
                    let url = registry::hf_resolve_url(repo, file, revision);
                    let expected = registry::Expected::default();
                    registry::download_file(&url, output, args.force, &expected, progress).await?
                }
                None => {
                    registry::download_from_repo(
                        repo, file, revision, models_dir, args.force, progress,
                    )
                    .await?
                }
            }
        }
        (Some(id), None, None) => match (registry::find(id), RepoSpec::parse(id)) {
            (Some(entry), _) => {
                if args.list || args.vision {
                    bail!("--list and --vision need a repository, not a catalog id");
                }
                registry::download_model(entry, models_dir, args.force, Some(progress())).await?
            }
            (None, Some(spec)) if args.list => return list(&spec, revision).await,
            (None, Some(spec)) => {
                fetch(&spec, revision, models_dir, args.force, args.vision).await?
            }
            (None, None) => bail!(
                "unknown model '{id}': name a repository as owner/name, or an id from `loki models`"
            ),
        },
        _ => bail!("name a model as owner/name[:quantization] or by its catalog id, or give both --repo and --file"),
    };
    end_progress();
    println!("{}", path.display());
    Ok(())
}

async fn list(spec: &RepoSpec, revision: Option<&str>) -> Result<()> {
    let files = hub::list_files(&spec.repo, revision).await?;
    let variants = hub::variants(&files);
    if variants.is_empty() {
        bail!("{} has no GGUF models", spec.repo);
    }
    println!("{}", hub::describe(&variants));
    if let Some(file) = hub::projector(&files) {
        println!(
            "\nReads images with --vision: {} ({})",
            file.path,
            format_bytes(file.size)
        );
    }
    Ok(())
}

/// Download the model that `spec` names; returns its (first) file.
async fn fetch(
    spec: &RepoSpec,
    revision: Option<&str>,
    models_dir: &Path,
    force: bool,
    vision: bool,
) -> Result<PathBuf> {
    let files = hub::list_files(&spec.repo, revision)
        .await
        .with_context(|| format!("cannot list the files of {}", spec.repo))?;
    let model = hub::choose(spec, &files)?;
    let mut wanted = model.files.clone();
    if vision {
        let file = hub::projector(&files)
            .with_context(|| format!("{} has no file for image input", spec.repo))?;
        wanted.push(file.clone());
    }
    eprintln!(
        "{}: {} in {} file{}",
        spec.repo,
        format_bytes(wanted.iter().map(|file| file.size).sum()),
        wanted.len(),
        if wanted.len() == 1 { "" } else { "s" }
    );
    let started = |file: &hub::RepoFile| {
        end_progress();
        eprintln!("{}", file.path);
    };
    let folder = models_dir.join(spec.folder());
    let paths = hub::fetch(
        &spec.repo,
        revision,
        &wanted,
        &folder,
        force,
        started,
        Some(progress()),
    )
    .await?;
    paths.into_iter().next().context("the model has no files")
}

/// For commands that start a model: download it first if `model` names one that is
/// not there yet. Everything else is left to the search for local models.
pub async fn ensure(model: &str, models_dir: &Path) -> Result<()> {
    if Path::new(model).exists() || models_dir.join(model).exists() {
        return Ok(());
    }
    if let Some(entry) = registry::find(model) {
        if !registry::model_path(models_dir, entry).exists() {
            eprintln!("Getting {} ({})", entry.id, format_bytes(entry.size_bytes));
            registry::download_model(entry, models_dir, false, Some(progress())).await?;
            end_progress();
        }
    } else if let Some(spec) = RepoSpec::parse(model) {
        if hub::find_local(&spec, models_dir).is_none() {
            fetch(&spec, None, models_dir, false, false).await?;
            end_progress();
        }
    }
    Ok(())
}

/// Speed over the last seconds, since the average of a download says little after
/// a slow start or a pause.
struct Meter {
    since: Instant,
    bytes: u64,
    speed: f64,
    shown: Option<Instant>,
}

impl Meter {
    const WINDOW: Duration = Duration::from_secs(3);

    fn new(bytes: u64, now: Instant) -> Self {
        Self {
            since: now,
            bytes,
            speed: 0.0,
            shown: None,
        }
    }

    /// Bytes per second, `0.0` while unknown.
    fn update(&mut self, bytes: u64, now: Instant) -> f64 {
        let elapsed = now - self.since;
        if bytes < self.bytes {
            // Another file.
            *self = Self::new(bytes, now);
        } else if elapsed >= Self::WINDOW {
            self.speed = (bytes - self.bytes) as f64 / elapsed.as_secs_f64();
            (self.since, self.bytes) = (now, bytes);
        } else if self.speed == 0.0 && elapsed >= Duration::from_millis(500) {
            return (bytes - self.bytes) as f64 / elapsed.as_secs_f64();
        }
        self.speed
    }

    /// Whether it is time for new output.
    fn due(&mut self, now: Instant, every: Duration) -> bool {
        let due = self.shown.is_none_or(|shown| now - shown >= every);
        if due {
            self.shown = Some(now);
        }
        due
    }
}

fn progress() -> registry::ProgressCallback {
    // A log file gets a line now and then instead of one that keeps changing.
    let terminal = io::stderr().is_terminal();
    let every = Duration::from_millis(if terminal { 200 } else { 10_000 });
    let meter: Mutex<Option<Meter>> = Mutex::new(None);
    Arc::new(move |p: registry::DownloadProgress| {
        let now = Instant::now();
        let mut meter = meter.lock().unwrap_or_else(|e| e.into_inner());
        let meter = meter.get_or_insert_with(|| Meter::new(p.downloaded, now));
        let speed = meter.update(p.downloaded, now);
        let done = p.total == Some(p.downloaded);
        if !meter.due(now, every) && !done {
            return;
        }
        let line = status(p.downloaded, p.total, speed);
        let mut stderr = io::stderr();
        let _ = if terminal {
            write!(stderr, "\r  {line:<64}")
        } else {
            writeln!(stderr, "  {line}")
        };
        let _ = stderr.flush();
    })
}

fn end_progress() {
    if io::stderr().is_terminal() {
        eprintln!();
    }
}

fn status(downloaded: u64, total: Option<u64>, speed: f64) -> String {
    let mut line = match total.filter(|&total| total > 0) {
        Some(total) => format!(
            "{:5.1}%  {} of {}",
            downloaded as f64 / total as f64 * 100.0,
            format_bytes(downloaded),
            format_bytes(total)
        ),
        None => format_bytes(downloaded),
    };
    if speed >= 1.0 {
        line += &format!("  {}/s", format_bytes(speed as u64));
        if let Some(rest) = total.map(|total| total.saturating_sub(downloaded)) {
            let seconds = (rest as f64 / speed).ceil() as u64;
            line += &format!("  {} left", duration(seconds));
        }
    }
    line
}

fn duration(seconds: u64) -> String {
    match seconds {
        0..60 => format!("{seconds} s"),
        60..3600 => format!("{} min {:02} s", seconds / 60, seconds % 60),
        _ => format!("{} h {:02} min", seconds / 3600, seconds / 60 % 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shows_progress_speed_and_the_time_left() {
        let mib = 1u64 << 20;
        let line = status(256 * mib, Some(1024 * mib), 64.0 * mib as f64);
        assert!(line.starts_with(" 25.0%"), "{line}");
        assert!(line.contains("/s") && line.ends_with("12 s left"), "{line}");
        // Neither a speed nor a size is known.
        assert_eq!(status(mib, None, 0.0), format_bytes(mib));
        assert_eq!(status(0, Some(0), 0.0), format_bytes(0));
        assert_eq!(duration(59), "59 s");
        assert_eq!(duration(3599), "59 min 59 s");
        assert_eq!(duration(7384), "2 h 03 min");
    }

    #[test]
    fn measures_the_present_speed() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut meter = Meter::new(1000, start);
        assert_eq!(meter.update(1100, at(100)), 0.0);
        assert_eq!(meter.update(2000, at(1000)), 1000.0);
        assert_eq!(meter.update(7000, at(3000)), 2000.0);
        // Within the next window the last speed stays.
        assert_eq!(meter.update(7001, at(4000)), 2000.0);
        assert_eq!(meter.update(7000, at(6000)), 0.0);
        // The next file starts anew.
        assert_eq!(meter.update(10, at(6100)), 0.0);
        assert!(meter.due(at(6100), Duration::from_secs(1)));
        assert!(!meter.due(at(6200), Duration::from_secs(1)));
        assert!(meter.due(at(7100), Duration::from_secs(1)));
    }
}
