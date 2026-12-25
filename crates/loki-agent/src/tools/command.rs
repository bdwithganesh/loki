//! `run_command`: a program of the user's computer, after the user has agreed to it.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::files::plain_path;
use super::Outcome;

const TIME: Duration = Duration::from_secs(180);
/// Bytes of output that are kept.
const OUTPUT: usize = 1 << 20;

pub fn run(folder: &Path, line: &str) -> Outcome {
    let mut command = if cfg!(windows) {
        let mut command = Command::new("powershell.exe");
        let line = format!(
            "[Console]::OutputEncoding=[Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'; {line}\nif ($null -ne $LASTEXITCODE) {{ exit $LASTEXITCODE }}"
        );
        command.args(["-NoProfile", "-NonInteractive", "-Command", &line]);
        command
    } else {
        let mut command = Command::new("sh");
        command.args(["-c", line]);
        command
    };
    let folder = if cfg!(windows) {
        PathBuf::from(plain_path(folder))
    } else {
        folder.to_owned()
    };
    command
        .current_dir(folder)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // A group of its own, so that all of its programs can be ended.
        command.process_group(0);
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error) => return Outcome::bad(format!("The command could not be started: {error}")),
    };
    let output = Arc::new(Mutex::new(Vec::new()));
    let readers = [
        child.stdout.take().map(|pipe| collect(pipe, &output)),
        child.stderr.take().map(|pipe| collect(pipe, &output)),
    ];
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) if started.elapsed() < TIME => {
                std::thread::sleep(Duration::from_millis(15));
            }
            _ => {
                end(&mut child);
                break None;
            }
        }
    };
    // A program in the background may hold the pipes open for ever.
    let until = Instant::now() + Duration::from_secs(1);
    while Instant::now() < until && readers.iter().flatten().any(|reader| !reader.is_finished()) {
        std::thread::sleep(Duration::from_millis(5));
    }
    let output = output
        .lock()
        .map(|output| output.clone())
        .unwrap_or_default();
    let output = String::from_utf8_lossy(&output).replace("\r\n", "\n");
    let output = output.trim_end();
    match status {
        Some(status) if status.success() && output.is_empty() => Outcome::good("Done, no output."),
        Some(status) if status.success() => Outcome::good(output),
        Some(status) => Outcome::bad(format!("{output}\n[The command failed: {status}]")),
        None => Outcome::bad(format!(
            "{output}\n[Stopped after {} seconds]",
            TIME.as_secs()
        )),
    }
}

fn collect(
    mut pipe: impl Read + Send + 'static,
    output: &Arc<Mutex<Vec<u8>>>,
) -> std::thread::JoinHandle<()> {
    let output = Arc::clone(output);
    std::thread::spawn(move || {
        let mut part = [0; 8192];
        while let Ok(count @ 1..) = pipe.read(&mut part) {
            if let Ok(mut output) = output.lock() {
                output.extend_from_slice(&part[..count]);
                if output.len() > OUTPUT {
                    let surplus = output.len() - OUTPUT;
                    output.drain(..surplus);
                }
            }
        }
    })
}

/// End a command with everything it has started.
fn end(child: &mut Child) {
    let id = child.id().to_string();
    let mut killer = if cfg!(windows) {
        let mut killer = Command::new("taskkill");
        killer.args(["/T", "/F", "/PID", &id]);
        killer
    } else {
        let mut killer = Command::new("kill");
        killer.args(["-KILL", "--", &format!("-{id}")]);
        killer
    };
    let _ = killer.stdout(Stdio::null()).stderr(Stdio::null()).status();
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commands_run_in_the_folder_and_tell_when_they_fail() {
        let folder = std::env::temp_dir();
        assert_eq!(run(&folder, "echo hello").text, "hello");
        let failed = run(&folder, "exit 3");
        assert!(!failed.ok && failed.text.contains('3'), "{}", failed.text);
    }
}
