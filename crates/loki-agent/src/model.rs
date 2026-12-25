//! What the loop needs from a model.

use serde_json::Value;

/// A question to the model. Messages and tools have the form of the OpenAI interface.
#[derive(Debug, Clone, Copy)]
pub struct Ask<'a> {
    pub messages: &'a [Value],
    pub tools: Option<&'a Value>,
    /// How long it may think: `none`, `low`, `medium`, `high`, or as it likes.
    pub effort: Option<&'a str>,
    pub temperature: Option<f32>,
    /// The same number gives the same reply again.
    pub seed: Option<u64>,
    /// Tokens of the reply at most.
    pub tokens: usize,
}

/// A call of a tool.
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Reply {
    pub text: String,
    pub thoughts: String,
    pub calls: Vec<Call>,
    /// The reply ended at the limit of its length.
    pub cut: bool,
    /// It was stopped because it repeated itself.
    pub endless: bool,
    pub read: usize,
    pub written: usize,
    /// Time spent on writing.
    pub milliseconds: f64,
}

/// A part of a reply that is being written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Piece<'a> {
    Thought(&'a str),
    Text(&'a str),
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ModelError {
    #[error("the conversation is longer than the context of the model")]
    TooLong,
    #[error("stopped")]
    Stopped,
    #[error("{0}")]
    Other(String),
}

/// Several helpers may ask it at the same time.
pub trait Model: Sync {
    /// Answer. `on` gets the reply while it is being written.
    fn ask(&self, ask: &Ask, on: &mut dyn FnMut(Piece)) -> Result<Reply, ModelError>;

    /// Tokens of the longest conversation.
    fn context(&self) -> usize;

    /// Tokens of a question, if that can be told without asking it.
    fn count(&self, _ask: &Ask) -> Option<usize> {
        None
    }

    /// Tokens that it reads in a second, if that is known by now.
    fn pace(&self) -> Option<f64> {
        None
    }

    /// The model was trained to call tools, and its template has a place for them.
    /// Others are taught it with words.
    fn knows_tools(&self) -> bool {
        true
    }

    /// The model is so small that instructions and tools that it does not need for a
    /// request make its answer worse.
    fn is_small(&self) -> bool {
        false
    }

    /// The model finds mistakes in its own sentences, and seldom where there are none.
    fn is_large(&self) -> bool {
        false
    }
}
