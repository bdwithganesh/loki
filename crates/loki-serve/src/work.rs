//! What a program does for its user in a project, so that the next session knows it, also one
//! of another program: which request led to which changes, and how it was answered.
//!
//! Whoever starts a program with [`Named`] gives it a key with a name at its end. The file of
//! that name says which project it is about, so only someone who can read the folder of Loki
//! can write to its memory.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use loki_agent::Project;
use loki_engine::ChatMessage;

use crate::openai::OutputForm;
use crate::state::AppState;

/// Between the key for the server and the name of the work.
const MARK: &str = ".work-";
/// Requests with fewer tools are about something else, like a title for the conversation.
const FEWEST_TOOLS: usize = 3;
/// A file that is so old was left behind.
const OLD: Duration = Duration::from_secs(30 * 24 * 3600);

fn folder(data: &Path) -> PathBuf {
    data.join("launch").join("work")
}

/// Work in a project that a program is started for. It ends when this is dropped.
#[derive(Debug)]
pub struct Named {
    name: String,
    file: PathBuf,
}

impl Named {
    pub fn new(data: &Path, project: &Path) -> io::Result<Self> {
        use std::hash::{BuildHasher, RandomState};
        let folder = folder(data);
        std::fs::create_dir_all(&folder)?;
        for old in std::fs::read_dir(&folder)?.flatten() {
            let written = old.metadata().and_then(|about| about.modified()).ok();
            let age = written.and_then(|written| written.elapsed().ok());
            if age.is_some_and(|age| age > OLD) {
                let _ = std::fs::remove_file(old.path());
            }
        }
        // Its keys are random.
        let part = || RandomState::new().hash_one(std::process::id());
        let name = format!("{:016x}{:016x}", part(), part());
        let file = folder.join(&name);
        let project = project.to_str().ok_or(io::ErrorKind::InvalidInput)?;
        std::fs::write(&file, project)?;
        Ok(Self { name, file })
    }

    /// The key for the program, which has to use `key` for the server.
    pub fn key(&self, key: &str) -> String {
        format!("{key}{MARK}{}", self.name)
    }
}

impl Drop for Named {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.file);
    }
}

/// The key for the server, and the name of the work if there is one.
pub(crate) fn split(given: &str) -> (&str, Option<&str>) {
    match given.rsplit_once(MARK) {
        Some((key, name)) => (key, Some(name)),
        None => (given, None),
    }
}

fn project(data: &Path, name: &str) -> Option<Arc<Project>> {
    let is_name = name.len() == 32 && name.bytes().all(|c| c.is_ascii_hexdigit());
    let root = is_name.then(|| std::fs::read_to_string(folder(data).join(name)).ok())??;
    let project = Project::of(Path::new(&root), Some(data));
    project.is_one().then_some(project)
}

/// What the user said in the last of their messages, without what programs put around it.
fn request(messages: &[ChatMessage]) -> Option<String> {
    let users = messages
        .iter()
        .rev()
        .filter(|message| message.role == "user");
    let mut said = users.map(|message| without_blocks(&message.content));
    said.find(|text| !text.is_empty())
}

/// Leave out blocks like `<system-reminder>...</system-reminder>`.
fn without_blocks(text: &str) -> String {
    let mut rest = text;
    let mut said = String::new();
    while let Some(at) = rest.find('<') {
        let (before, block) = rest.split_at(at);
        said.push_str(before);
        let name = block[1..].split(|c: char| !(c.is_ascii_alphanumeric() || "-_".contains(c)));
        let name = name.into_iter().next().unwrap_or_default();
        // One word may be HTML that the user writes about.
        let end = format!("</{name}>");
        let end = block.find(&end).map(|at| at + end.len());
        let is_block = name.contains(['-', '_']);
        rest = match end.filter(|_| is_block) {
            Some(end) => &block[end..],
            None => {
                said.push('<');
                &block[1..]
            }
        };
    }
    said.push_str(rest);
    said.trim().to_owned()
}

/// One request of a program that works in a project.
pub(crate) struct Work {
    project: Arc<Project>,
    asked: String,
    form: OutputForm,
}

impl Work {
    /// The work that the current request belongs to. `tools` says how many it brings.
    pub(crate) fn of(
        state: &AppState,
        messages: &[ChatMessage],
        tools: usize,
        form: &OutputForm,
    ) -> Option<Self> {
        let name = crate::guard::work()?;
        if tools < FEWEST_TOOLS {
            return None;
        }
        let config = state.config();
        Some(Self {
            project: project(config.agent.data.as_deref()?, &name)?,
            asked: request(messages)?,
            form: form.clone(),
        })
    }

    /// See what the program has changed since its last request.
    pub(crate) fn begin(&self) {
        let (project, asked) = (Arc::clone(&self.project), self.asked.clone());
        tokio::task::spawn_blocking(move || project.look_for(&asked));
    }

    /// The model has answered with `content`: that may be the end of the work.
    pub(crate) fn end(self, content: &str) {
        let parsed = self.form.parse(content, "call_");
        let (text, calls) = match &parsed {
            Some(parsed) => (parsed.text.as_str(), parsed.calls.len()),
            None => (content, 0),
        };
        if calls == 0 && !text.trim().is_empty() {
            self.project.refresh(&self.asked);
            self.project.done(&self.asked, text);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_leads_to_the_project_while_the_work_lasts() {
        let data = std::env::temp_dir().join(format!("loki-work-{}", std::process::id()));
        let root = data.join("project");
        std::fs::create_dir_all(&root).unwrap();
        let named = Named::new(&data, &root).unwrap();
        let key = named.key("secret");
        let (server, name) = split(&key);
        assert_eq!(server, "secret");
        let name = name.unwrap().to_owned();
        assert_eq!(project(&data, &name).unwrap().root(), root);
        for wrong in [
            "",
            "..",
            "../../project",
            &name[1..],
            &name.replace(&name[..1], "x"),
        ] {
            assert!(project(&data, wrong).is_none(), "{wrong}");
        }
        drop(named);
        assert!(project(&data, &name).is_none());
        assert_eq!(split("secret"), ("secret", None));
        std::fs::remove_dir_all(data).unwrap();
    }

    #[test]
    fn the_request_is_what_the_user_said() {
        let user = |text: &str| ChatMessage::new("user", text);
        let reminder = "<system-reminder>\nToday is <b>Monday</b>.\n</system-reminder>";
        let messages = [
            user("First"),
            user(&format!("{reminder}\nMake <b> bold & a < b\n{reminder}")),
            user(reminder),
            user("<environment_context><cwd>C:\\</cwd></environment_context>"),
        ];
        assert_eq!(request(&messages).unwrap(), "Make <b> bold & a < b");
        assert_eq!(request(&messages[..1]).unwrap(), "First");
        assert_eq!(request(&messages[2..]), None);
        assert_eq!(without_blocks("a <b-c> d"), "a <b-c> d");
        assert_eq!(without_blocks("ü <"), "ü <");
    }
}
