//! The harness around a model: a loop in which it uses tools, checks its work and
//! answers when it is done.
//!
//! - [`Model`]: whatever answers a conversation. The server and the terminal give the
//!   engine of Loki to it, tests a script.
//! - [`Toolbox`]: calculations in a sandbox, files, passages of documents, web pages,
//!   commands, and pages and pictures that the user's browser shows.
//! - [`Skills`]: instructions for kinds of work, chosen by what the user asks for.
//! - [`run`]: the loop.
//! - [`check`]: what an answer says without support in what was read and computed.

pub mod check;
mod first;
mod fold;
mod form;
mod helpers;
pub mod mcp;
mod model;
mod opinion;
mod pattern;
pub mod project;
mod prompt;
mod proof;
pub mod quality;
pub mod rank;
mod recipes;
mod repair;
mod run;
mod skills;
mod teach;
pub mod tools;

pub use helpers::{Doing, News, MOST_HELPERS};
pub use model::{Ask, Call, Model, ModelError, Piece, Reply};
pub use project::Project;
pub use prompt::{expand, instructions};
pub use run::{read_ahead, run, wants_helpers, Decision, End, Event, Finished, Options, User};
pub use skills::{Skill, Skills};
pub use tools::code::{serve_sandbox, Sandbox, SANDBOX_ARGUMENT};
pub use tools::files::{plain_path, Folder};
pub use tools::web::{Search, Web};
pub use tools::{Outcome, Place, Toolbox};
