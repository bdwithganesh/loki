//! Which models this program runs, and where the others are.
//!
//! Loki comes as two programs that share most of their code: `loki` for models of less than
//! 100 billion parameters, `loki-big-moe` for those that are larger than the memory of the
//! graphics card many times over. This file is where they differ.

/// The architectures that this program runs, as `general.architecture` names them.
pub const ARCHITECTURES: &[&str] = &[
    "llama",
    "mistral",
    "qwen2",
    "qwen3",
    "qwen3moe",
    "mixtral",
    "qwen4exp",
    "muse-glimmer",
];

/// Those of the other program, and the models that have them.
const ELSEWHERE: &[(&str, &str)] = &[
    ("glm5-next", "GLM-5.3-Flash"),
    ("mimo2", "MiMo-V2.6-Flash"),
    ("minimaxm31_sakura", "MiniMax-M3.1-Flash"),
    ("deepseek_v41", "DeepSeek-V4.1-Flash"),
];

/// Where a model with this architecture runs, if it is known and not here.
pub fn elsewhere(architecture: &str) -> Option<String> {
    let (_, model) = ELSEWHERE.iter().find(|(arch, _)| *arch == architecture)?;
    Some(format!(
        "{model} is one of the large models that run with loki-big-moe: https://github.com/bdwithganesh/loki-big-moe"
    ))
}
