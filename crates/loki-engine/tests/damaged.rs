//! A damaged model file is an error, or a model that says something else. It does not take a
//! server down that has other models.

use std::sync::atomic::{AtomicUsize, Ordering};

use loki_engine::damage::endure;
use loki_engine::{
    fixtures, Device, Engine, EngineError, EngineOptions, GenerateRequest, SamplingParams,
};
use loki_gguf::GgufFile;

/// Loads a file and lets the model say something.
fn say_something(bytes: Vec<u8>, device: Device) -> Result<usize, EngineError> {
    static FILES: AtomicUsize = AtomicUsize::new(0);
    let number = FILES.fetch_add(1, Ordering::Relaxed);
    let name = format!("loki-damaged-{}-{number}.gguf", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, bytes).unwrap();
    let run = || {
        let options = EngineOptions {
            device,
            context_size: Some(64),
            ..EngineOptions::default()
        };
        let engine = Engine::load(&path, options)?;
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 4,
            ignore_eos: true,
            ..SamplingParams::default()
        };
        let request = GenerateRequest::new("hello you", params);
        Ok(engine.generate(&request, None, |_| {})?.tokens.len())
    };
    let said = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run));
    // Nothing has it open any more.
    std::fs::remove_file(&path).ok();
    said.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
}

/// `RUNS` and `SEED` in the environment try more and others.
fn from_env(name: &str, usual: usize) -> usize {
    std::env::var(name).map_or(usual, |value| value.parse().unwrap())
}

const ARCHS: [&str; 6] = [
    "llama",
    "qwen2",
    "qwen3",
    "qwen3moe",
    "mixtral",
    "muse-glimmer",
];

fn small(arch: &str) -> GgufFile {
    GgufFile::from_bytes(fixtures::engine_tiny_gguf_bytes(arch).unwrap()).unwrap()
}

#[test]
fn damaged_files_do_not_stop_the_program() {
    let (runs, seed) = (from_env("RUNS", 400), from_env("SEED", 0));
    std::thread::scope(|scope| {
        for (at, arch) in ARCHS.iter().enumerate() {
            scope.spawn(move || {
                let use_it = |bytes| say_something(bytes, Device::Cpu);
                let works = endure(&small(arch), (seed * 100 + at) as u64, runs, use_it);
                println!("{arch}: {works} of {runs} still say something");
            });
        }
    });
}

#[cfg(feature = "gpu")]
#[test]
fn damaged_files_do_not_stop_the_program_on_a_gpu() {
    let (runs, seed) = (from_env("GPU_RUNS", 25), from_env("SEED", 0));
    for (at, arch) in ARCHS.iter().enumerate() {
        let use_it = |bytes| say_something(bytes, Device::Gpu);
        if let Err(err) = use_it(fixtures::engine_tiny_gguf_bytes(arch).unwrap()) {
            eprintln!("skipped: {err}");
            return;
        }
        let works = endure(&small(arch), (seed * 100 + at) as u64, runs, use_it);
        println!("{arch}: {works} of {runs} still say something");
    }
}
