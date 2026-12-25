//! `loki project` and `loki mcp`: what Loki knows about a project, for people and for
//! other programs. No model is needed.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use clap::{Args, Subcommand};
use loki::agent::project::memory::{ago, Kept};
use loki::agent::{mcp, Project};

use crate::agent::data_dir;

#[derive(Args, Debug, Clone)]
pub struct Place {
    /// The folder of the project. Default: the repository that you are in.
    #[arg(long, short = 'C', value_name = "DIR", global = true)]
    pub folder: Option<PathBuf>,
    /// Folder for what is known. Default: Loki in the data folder of the system.
    #[arg(long, env = "LOKI_DATA_DIR", value_name = "DIR", global = true)]
    pub data_dir: Option<PathBuf>,
}

impl Place {
    fn project(&self) -> Result<Arc<Project>> {
        let root = match &self.folder {
            Some(folder) => std::fs::canonicalize(folder)
                .with_context(|| format!("The folder {}", folder.display()))?,
            None => Project::root_for(&std::fs::canonicalize(".")?),
        };
        let data = self.data_dir.clone().or_else(data_dir);
        Ok(Project::of(&root, data.as_deref()))
    }
}

#[derive(Args, Debug)]
pub struct ProjectArgs {
    #[command(flatten)]
    pub place: Place,
    #[command(subcommand)]
    pub what: What,
}

#[derive(Subcommand, Debug)]
pub enum What {
    /// The folders and the most important files with what they define.
    Map {
        /// Only this folder or file.
        path: Option<String>,
    },
    /// Where a function, a type or a file is defined and used.
    Find { name: String },
    /// The passages that fit some words best.
    Search {
        #[arg(required = true)]
        words: Vec<String>,
    },
    /// Check a text about the project: which files and names in it do not exist? Ends with an
    /// error if there are some. Without words the text is read from the standard input.
    Check { text: Vec<String> },
    /// Notes, requests and changes of earlier sessions.
    Memory { words: Vec<String> },
    /// Keep a fact for all later sessions.
    Remember {
        #[arg(required = true)]
        text: Vec<String>,
    },
    /// Forget an entry of the memory. Without an id the entries are listed.
    Forget {
        id: Option<String>,
        /// Forget everything about this project.
        #[arg(long)]
        all: bool,
    },
}

/// Characters that are shown.
const MOST: usize = 12_000;

pub fn run(args: &ProjectArgs) -> Result<()> {
    let project = args.place.project()?;
    if !project.is_one() {
        bail!(
            "{} is no project. Name the folder of one with -C.",
            loki::agent::plain_path(project.root())
        );
    }
    let text = match &args.what {
        What::Map { path } => project.overview(path.as_deref().unwrap_or_default(), MOST),
        What::Find { name } => project.find(name, MOST),
        What::Search { words } => project.search(&words.join(" "), MOST),
        What::Check { text } => {
            let mut text = text.join(" ");
            if text.is_empty() {
                io::stdin().read_to_string(&mut text)?;
            }
            let doubts = project.doubts(&text, &|_| false);
            if !doubts.is_empty() {
                bail!("{}", doubts.join("\n"));
            }
            project.checked(&text)
        }
        What::Memory { words } => project.memory(&words.join(" "), MOST),
        What::Remember { text } => match project.remember(&text.join(" "))? {
            true => "Kept.".to_owned(),
            false => "This is known already.".to_owned(),
        },
        What::Forget {
            id: None,
            all: false,
        } => {
            let entries = project.entries();
            let lines = entries.iter().map(|entry| {
                let text = match &entry.what {
                    Kept::Note { text } => format!("note: {text}"),
                    Kept::Task { asked, .. } => format!("request: {asked}"),
                    Kept::Change { path, how, .. } => format!("{how}: {path}"),
                };
                format!("{}  {}, {text}", entry.id(), ago(entry.at))
            });
            lines.collect::<Vec<_>>().join("\n")
        }
        What::Forget { id, all } => {
            let id = id.as_deref().filter(|_| !all);
            match project.forget(id)? {
                true => "Forgotten.".to_owned(),
                false => "There is no such entry.".to_owned(),
            }
        }
    };
    let mut output = io::stdout().lock();
    // A closed pipe, as after `| head`, is no error.
    let _ = writeln!(output, "{}", text.trim_end());
    Ok(())
}

/// `loki mcp`: answers on the standard streams until the other program ends.
pub fn serve(place: &Place) -> Result<()> {
    let project = place.project()?;
    mcp::serve(&project, io::BufReader::new(io::stdin()), io::stdout())?;
    Ok(())
}

/// The command that starts [`serve`] for another program. None if this is no project.
pub fn mcp_command(data: Option<&Path>) -> Result<Option<Vec<String>>> {
    let root = Project::root_for(&std::fs::canonicalize(".")?);
    if !Project::of(&root, None).is_one() {
        return Ok(None);
    }
    let program = std::env::current_exe()?;
    let mut command = vec![program.display().to_string(), "mcp".to_owned()];
    if let Some(data) = data {
        command.extend(["--data-dir".to_owned(), data.display().to_string()]);
    }
    Ok(Some(command))
}
