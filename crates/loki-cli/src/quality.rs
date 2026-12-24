//! `loki quality`: what tools, skills and checks change for a model, measured with tasks
//! whose answers a program knows.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::Result;
use clap::Args;
use loki::agent::quality::{self, Area, Mark, Setup};
use loki::agent::{Model, ModelError, Sandbox, Web};
use loki::serve::agent::{EngineModel, Stop};
use serde_json::json;

#[derive(Args, Debug)]
pub struct QualityArgs {
    /// Model file, folder, repository on Hugging Face or catalog id, as for `loki run`.
    pub model: String,
    /// Tasks of each of the ten areas.
    #[arg(long, default_value_t = 6)]
    pub count: usize,
    /// Other tasks of the same kinds for every number.
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Tasks of kinds that were not in view while the tools and checks were built.
    #[arg(long)]
    pub unseen: bool,
    /// Only areas whose name contains this text, e.g. `code` (repeatable).
    #[arg(long, value_name = "TEXT")]
    pub only: Vec<String>,
    #[arg(long = "ctx-size")]
    pub ctx_size: Option<usize>,
    /// Tokens of a reply at most, thinking included.
    #[arg(long, default_value_t = 6000)]
    pub max_tokens: usize,
    /// Do not let the model think before it answers.
    #[arg(long)]
    pub no_thinking: bool,
    #[arg(long)]
    pub temperature: Option<f32>,
    /// Let the model use the web as well.
    #[arg(long)]
    pub web: bool,
    /// Leave out the model alone or the one with tools.
    #[arg(long, value_enum)]
    pub just: Option<Side>,
    /// Write every task, answer and call into this file, as lines of JSON.
    #[arg(long, value_name = "FILE")]
    pub log: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum Side {
    Alone,
    Agent,
}

#[derive(Default)]
struct Sum {
    tasks: usize,
    right: [usize; 2],
    seconds: [f64; 2],
    /// Wrong and right answers with a warning.
    warned: [usize; 2],
}

pub fn run(args: &QualityArgs, engine: loki::Engine) -> Result<()> {
    let model = EngineModel::new(engine, Stop::new());
    let setup = Setup {
        sandbox: Sandbox::Process(std::env::current_exe()?),
        effort: args.no_thinking.then(|| "none".to_owned()),
        temperature: args.temperature,
        seed: Some(args.seed),
        tokens: args.max_tokens,
        web: args.web.then(|| Web {
            search: loki::agent::Search::default(),
        }),
    };
    let tasks = if args.unseen {
        quality::unseen(args.seed, args.count)
    } else {
        quality::tasks(args.seed, args.count)
    };
    let wanted = |area: Area| {
        let name = area.name();
        args.only.is_empty() || args.only.iter().any(|text| name.contains(text.as_str()))
    };
    let folder = std::env::temp_dir().join(format!("loki-quality-{}", std::process::id()));
    let mut log = args.log.as_ref().map(std::fs::File::create).transpose()?;
    let mut sums: BTreeMap<Area, Sum> = BTreeMap::new();
    if !model.knows_tools() {
        eprintln!("The template of this model has no tools: they are explained to it in words.");
    }
    for (number, task) in tasks.iter().filter(|task| wanted(task.area)).enumerate() {
        let own = folder.join(number.to_string());
        let marks = [
            (args.just != Some(Side::Agent)).then(|| quality::alone(&model, task, &setup)),
            (args.just != Some(Side::Alone)).then(|| quality::assisted(&model, task, &setup, &own)),
        ];
        let marks = marks.map(|mark| {
            mark.map(|mark| {
                mark.unwrap_or_else(|error: ModelError| Mark {
                    right: false,
                    answer: format!("[{error}]"),
                    seconds: 0.0,
                    calls: Vec::new(),
                    doubts: Vec::new(),
                })
            })
        });
        let sum = sums.entry(task.area).or_default();
        sum.tasks += 1;
        for (side, mark) in marks.iter().enumerate() {
            if let Some(mark) = mark {
                sum.right[side] += usize::from(mark.right);
                sum.seconds[side] += mark.seconds;
                if !mark.doubts.is_empty() {
                    sum.warned[usize::from(mark.right)] += 1;
                }
            }
        }
        let sign = |mark: &Option<Mark>| match mark {
            Some(mark) if mark.right => "right",
            Some(_) => "wrong",
            None => "-",
        };
        eprintln!(
            "{:>3} {:<24} alone {:<6} agent {}",
            number + 1,
            task.area.name(),
            sign(&marks[0]),
            sign(&marks[1])
        );
        if let Some(log) = &mut log {
            let mark = |mark: &Option<Mark>| {
                mark.as_ref().map(|mark| {
                    json!({"right": mark.right, "answer": mark.answer, "seconds": mark.seconds, "calls": mark.calls, "doubts": mark.doubts})
                })
            };
            let line = json!({
                "area": task.area.name(),
                "request": task.request,
                "expected": format!("{:?}", task.right),
                "alone": mark(&marks[0]),
                "agent": mark(&marks[1]),
            });
            use std::io::Write;
            writeln!(log, "{line}")?;
        }
    }
    let _ = std::fs::remove_dir_all(&folder);
    report(&sums);
    Ok(())
}

fn report(sums: &BTreeMap<Area, Sum>) {
    println!(
        "{:<24} {:>6} {:>12} {:>12}",
        "", "tasks", "alone", "with tools"
    );
    let mut all = Sum::default();
    for (area, sum) in sums {
        println!(
            "{:<24} {:>6} {:>12} {:>12}",
            area.name(),
            sum.tasks,
            sum.right[0],
            sum.right[1]
        );
        all.tasks += sum.tasks;
        for side in 0..2 {
            all.right[side] += sum.right[side];
            all.seconds[side] += sum.seconds[side];
            all.warned[side] += sum.warned[side];
        }
    }
    let percent = |right: usize| 100.0 * right as f64 / all.tasks.max(1) as f64;
    println!(
        "{:<24} {:>6} {:>10.0} % {:>10.0} %",
        "right",
        all.tasks,
        percent(all.right[0]),
        percent(all.right[1])
    );
    let each = |seconds: f64| seconds / all.tasks.max(1) as f64;
    println!(
        "{:<24} {:>6} {:>10.1} s {:>10.1} s",
        "time per task",
        "",
        each(all.seconds[0]),
        each(all.seconds[1])
    );
    println!(
        "With tools, {} of {} wrong answers and {} of {} right ones had a warning.",
        all.warned[0],
        all.tasks - all.right[1],
        all.warned[1],
        all.right[1]
    );
}
