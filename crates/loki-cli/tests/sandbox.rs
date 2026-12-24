//! Programs of a model run in a process of their own, which ends whatever they do.

use std::time::{Duration, Instant};

use loki::agent::Sandbox;

#[test]
fn no_program_holds_up_or_ends_loki() {
    let sandbox = Sandbox::Process(env!("CARGO_BIN_EXE_loki").into());
    assert_eq!(sandbox.run("print(6 * 7)", None, false).text, "42\n");
    assert_eq!(sandbox.syntax_error("let a = 1;"), None);
    assert!(sandbox.syntax_error("let = ;").is_some());
    assert_eq!(sandbox.mend("print('a\nb')}"), "print('a\\nb')");

    let started = Instant::now();
    // A list that is never closed, as models leave it when their answer is cut off.
    let row = "[[1, 5], [6, 7], [8, 10], [11, 12], [13, 14], [15, 16], [17, 18]],\n";
    let open = format!("const cases = [\n{}[[1, 5], [6", row.repeat(40));
    assert!(sandbox.syntax_error(&open).is_some());
    assert_eq!(sandbox.mend(&open), open);
    // More brackets than any stack holds.
    let deep = "(".repeat(300_000);
    assert!(sandbox.syntax_error(&deep).is_some());
    assert!(!sandbox.run(&deep, None, false).ok);
    assert!(
        started.elapsed() < Duration::from_secs(40),
        "{:?}",
        started.elapsed()
    );
}
