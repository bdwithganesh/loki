//! What was read once is not read again: not when several conversations take turns, not when
//! others begin alike, and not after a restart. The answers must be those of a model that
//! reads everything.

use std::path::{Path, PathBuf};
use std::time::Duration;

use loki_engine::{
    fixtures, DeepSeekLoadExtras, Device, DiskCache, Engine, EngineOptions, GenerateRequest,
    GenerationOutput, GpuLayers, LogprobsConfig, SamplingParams,
};

#[derive(Default)]
struct Subject {
    model: PathBuf,
    /// The part of the model that sees.
    mmproj: Option<PathBuf>,
    device: Device,
    gpu_layers: GpuLayers,
    context: usize,
    no_engram: bool,
}

struct Answer {
    tokens: Vec<u32>,
    /// Tokens of the prompt that were not read.
    cached: usize,
    /// For each token the likeliest ones and their logarithmic probabilities.
    likely: Vec<Vec<(u32, f32)>>,
}

impl Answer {
    /// Whether this is what `other` says. A real model computes on the processor what does not
    /// fit into the GPU, and which part that is depends on what was asked before. So where two
    /// words are as good as equal it may take the other one.
    fn is_like(&self, other: &Self, equal: f32) -> bool {
        let differs = |at: &usize| self.tokens.get(*at) != other.tokens.get(*at);
        let Some(at) = (0..self.tokens.len().max(other.tokens.len())).find(differs) else {
            return true;
        };
        let close = |answer: &Self| {
            let likely = answer.likely.get(at);
            likely.is_some_and(|likely| likely.len() > 1 && likely[0].1 - likely[1].1 < equal)
        };
        close(self) && close(other)
    }
}

impl std::fmt::Debug for Answer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} cached, {:?}", self.cached, self.tokens)?;
        let gaps = self.likely.iter().filter(|likely| likely.len() > 1);
        let gaps: Vec<_> = gaps.map(|likely| likely[0].1 - likely[1].1).collect();
        write!(f, " by {gaps:.2?}")
    }
}

impl Subject {
    fn load(&self, disk: Option<&Path>) -> Engine {
        let options = EngineOptions {
            context_size: Some(self.context),
            device: self.device,
            max_slots: 1,
            gpu_layers: self.gpu_layers,
            mmproj: self.mmproj.clone(),
            prompt_cache: disk.is_some(),
            parking_mib: Some(2048),
            disk_cache: disk.map(|folder| DiskCache {
                worth: Duration::ZERO,
                ..DiskCache::new(folder, 8192)
            }),
            ..EngineOptions::default()
        };
        let extras = DeepSeekLoadExtras {
            no_engram: self.no_engram,
            ..DeepSeekLoadExtras::default()
        };
        let engine = Engine::load_with_engram(&self.model, options, &extras).unwrap();
        let warnings = &engine.info().warnings;
        assert!(!warnings.iter().any(|w| w.contains("disk")), "{warnings:?}");
        engine
    }
}

fn ask(engine: &Engine, prompt: &[u32]) -> Answer {
    let mut request = GenerateRequest::new("", SamplingParams::greedy(6));
    request.prompt_tokens = Some(prompt.to_vec());
    request.logprobs = Some(LogprobsConfig { top: 3 });
    answer(engine.generate_text(&request).unwrap())
}

/// The answer to a prompt with images.
fn look(engine: &Engine, prompt: &str, images: &[&[u8]]) -> Answer {
    let mut request = GenerateRequest::new(prompt, SamplingParams::greedy(12));
    request.logprobs = Some(LogprobsConfig { top: 3 });
    let images: Vec<Vec<u8>> = images.iter().map(|image| image.to_vec()).collect();
    answer(engine.generate_text_with_images(&request, &images).unwrap())
}

fn answer(done: GenerationOutput) -> Answer {
    let likely = done.token_logprobs.iter().map(|entry| {
        let top = entry.top.iter().map(|top| (top.token_id, top.logprob));
        top.collect()
    });
    Answer {
        likely: likely.collect(),
        tokens: done.tokens,
        cached: done.stats.cached_prompt_tokens,
    }
}

/// Prompts that begin with the same tokens, each going on in its own way.
struct Talks {
    begin: usize,
    all: usize,
    token: Box<dyn Fn(usize, usize) -> u32>,
}

impl Talks {
    fn talk(&self, who: usize) -> Vec<u32> {
        let who = |at: usize| if at < self.begin { 0 } else { who };
        (0..self.all).map(|at| (self.token)(who(at), at)).collect()
    }

    /// The same questions in the same order for every engine. `restart` gives a new one.
    /// The conversations go on with the answers that another engine has given, if any.
    fn ask_all(
        &self,
        engine: Engine,
        given: Option<&[Answer]>,
        restart: impl FnOnce(Engine) -> Engine,
    ) -> Vec<Answer> {
        let mut answers = Vec::new();
        let mut first = self.talk(1);
        answers.push(ask(&engine, &first));
        answers.push(ask(&engine, &self.talk(2)));
        // Where the second one went another way, the third one can go on.
        answers.push(ask(&engine, &self.talk(3)));
        first.extend(&given.unwrap_or(&answers)[0].tokens);
        first.extend([1, 2, 3]);
        answers.push(ask(&engine, &first));
        let engine = restart(engine);
        first.extend(&given.unwrap_or(&answers)[3].tokens);
        first.extend([3, 2, 1]);
        answers.push(ask(&engine, &first));
        answers.push(ask(&engine, &self.talk(4)));
        engine.clear_prompt_cache();
        assert_eq!(engine.parked().disk_bytes, 0);
        answers
    }

    fn are_read_once(&self, name: &str, subject: &Subject, cache: &Path, equal: f32) {
        // One after the other: two large models may not fit.
        let plain = self.ask_all(subject.load(None), None, |engine| engine);
        let kept = self.ask_all(subject.load(Some(cache)), Some(&plain), |engine| {
            drop(engine);
            let engine = subject.load(Some(cache));
            let parked = engine.parked();
            assert!(parked.disk_bytes > 0 && parked.bytes == 0, "{parked:?}");
            engine
        });
        // A checkpoint is up to 16 tokens before the end.
        let (all, begin) = (self.all - 20, self.begin - 20);
        let expected = [
            ("a new conversation", 0),
            ("one that begins alike", 0),
            ("another one", begin),
            ("the first one again", all),
            ("after a restart", all),
            ("a new one after a restart", begin),
        ];
        for (at, (what, cached)) in expected.into_iter().enumerate() {
            println!("{name}: {what}:\n    {:?}\n    {:?}", plain[at], kept[at]);
            assert!(kept[at].cached >= cached, "{name}: {what}: {:?}", kept[at]);
        }
        for (at, (what, _)) in expected.into_iter().enumerate() {
            assert!(plain[at].is_like(&kept[at], equal), "{name}: {what}");
        }
    }
}

fn new_folder(name: &str) -> PathBuf {
    let folder = std::env::temp_dir().join(format!("loki-kept-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    folder
}

fn tiny_models_read_once(device: Device, kinds: &[&str]) {
    for arch in kinds {
        let folder = new_folder(&format!("{arch}-{device:?}"));
        let subject = Subject {
            model: fixtures::write_tiny_fixture(&folder, arch).unwrap(),
            device,
            gpu_layers: match device {
                Device::Cpu => GpuLayers::Fixed(0),
                _ => GpuLayers::All,
            },
            context: 4096,
            no_engram: true,
            mmproj: None,
        };
        let about = subject.load(None);
        let (most, words) = (about.info().context_capacity, about.info().n_vocab as u32);
        drop(about);
        let talks = Talks {
            // Of a longer one, as much as fits.
            begin: (most * 5 / 12).min(700),
            all: (most * 3 / 4).min(1300),
            token: Box::new(move |who, at| {
                let (who, at) = (who as u32, at as u32 + 1);
                let mixed = at.wrapping_mul(2_654_435_761) ^ who.wrapping_mul(40_503);
                (mixed >> 7) % words
            }),
        };
        talks.are_read_once(
            &format!("{arch} {device:?}"),
            &subject,
            &folder.join("cache"),
            0.0,
        );
        std::fs::remove_dir_all(folder).unwrap();
    }
}

#[test]
fn tiny_models_read_once_on_the_processor() {
    let standard = ["llama", "qwen3", "qwen3moe"];
    let own = ["minimaxm31_sakura", "muse-glimmer", "deepseek_v41"];
    tiny_models_read_once(Device::Cpu, &standard);
    tiny_models_read_once(Device::Cpu, &own);
}

#[cfg(feature = "gpu")]
#[test]
fn tiny_models_read_once_on_the_gpu() {
    if loki_engine::gpu::list_adapters().is_empty() {
        return;
    }
    // The matrices of the tiny MiniMax are too small for the GPU.
    let kinds = ["llama", "qwen3", "qwen3moe", "muse-glimmer", "deepseek_v41"];
    tiny_models_read_once(Device::Gpu, &kinds);
}

/// `LOKI_KEPT_MODEL` names a model file, `LOKI_KEPT_TOKENS` the length of the prompts.
#[test]
fn a_real_model_reads_once() {
    let Some(model) = std::env::var_os("LOKI_KEPT_MODEL") else {
        return;
    };
    let all = std::env::var("LOKI_KEPT_TOKENS").map_or(700, |tokens| tokens.parse().unwrap());
    let subject = Subject {
        model: model.into(),
        device: Device::Auto,
        gpu_layers: GpuLayers::All,
        context: 16_384,
        ..Subject::default()
    };
    let folder = new_folder("real");
    let about = subject.load(None);
    let text = include_str!("../../../docs/REFERENCE.md");
    let words = about.tokenizer().encode_raw(text);
    println!("{}: {}", about.info().name, about.info().backend);
    drop(about);
    let talks = Talks {
        begin: all * 4 / 7,
        all,
        token: Box::new(move |who, at| words[(who * 1500 + at) % words.len()]),
    };
    let equal = std::env::var("LOKI_KEPT_EQUAL").map_or(0.1, |equal| equal.parse().unwrap());
    talks.are_read_once("real", &subject, &folder, equal);
    std::fs::remove_dir_all(folder).unwrap();
}

/// A conversation about images goes on, is asked about another image, and goes on after a
/// restart. `LOKI_KEPT_MMPROJ` names the part of `LOKI_KEPT_MODEL` that sees.
#[test]
fn a_real_model_sees_images_once() {
    let var = std::env::var_os;
    let (Some(model), Some(mmproj)) = (var("LOKI_KEPT_MODEL"), var("LOKI_KEPT_MMPROJ")) else {
        return;
    };
    let subject = Subject {
        model: model.into(),
        mmproj: Some(mmproj.into()),
        device: Device::Auto,
        gpu_layers: GpuLayers::All,
        context: 16_384,
        ..Subject::default()
    };
    let images: [&[u8]; 2] = [
        include_bytes!("../../../assets/chat-dark.png"),
        include_bytes!("../../../assets/chat-light.png"),
    ];
    let [one, other] = images;
    let text = &include_str!("../../../docs/REFERENCE.md")[..4000];
    let first = format!("{text}\n\nA picture:\n\u{fffc}\nWhat it shows, in one sentence:");
    let folder = new_folder("images");
    // How many tokens stand in front of the image.
    let before = std::cell::Cell::new(0);
    let ask_all = |cache: Option<&Path>, given: Option<&[Answer]>| {
        let mut engine = subject.load(cache);
        println!("{}: {}", engine.info().name, engine.info().backend);
        let (text, _) = first.split_once('\u{fffc}').unwrap();
        before.set(engine.tokenizer().encode_raw(text).len() + 2);
        let mut answers = vec![look(&engine, &first, &[one])];
        let said = |answers: &[Answer], engine: &Engine| {
            let tokens = &given.unwrap_or(answers)[0].tokens;
            engine.tokenizer().decode(tokens, true)
        };
        let next = format!("{first}{}\nAnd its colors:", said(&answers, &engine));
        answers.push(look(&engine, &next, &[one]));
        answers.push(look(&engine, &first, &[other]));
        let both = format!("{next} dark.\nThe next picture:\n\u{fffc}\nIt differs in");
        if cache.is_some() {
            drop(engine);
            engine = subject.load(cache);
        }
        answers.push(look(&engine, &both, &[one, other]));
        // The same tokens, but the images have changed places.
        answers.push(look(&engine, &both, &[other, one]));
        answers
    };
    let plain = ask_all(None, None);
    let kept = ask_all(Some(&folder), Some(&plain));
    let equal = std::env::var("LOKI_KEPT_EQUAL").map_or(0.1, |equal| equal.parse().unwrap());
    for (at, what) in [
        "new",
        "goes on",
        "another image",
        "after a restart",
        "changed places",
    ]
    .into_iter()
    .enumerate()
    {
        println!("{what}:\n    {:?}\n    {:?}", plain[at], kept[at]);
    }
    let cached: Vec<usize> = kept.iter().map(|answer| answer.cached).collect();
    let whole = cached[1];
    assert!(cached[0] == 0 && whole > 1000, "{cached:?}");
    assert!(cached[2] <= before.get(), "not its image: {cached:?}");
    // The last place to go on from is a little before the end.
    assert!(cached[3] + 64 > whole, "after a restart: {cached:?}");
    for (plain, kept) in plain.iter().zip(&kept) {
        assert!(plain.is_like(kept, equal));
    }
    std::fs::remove_dir_all(folder).unwrap();
}
