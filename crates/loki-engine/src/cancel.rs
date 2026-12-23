//! Lets a long computation notice that nobody waits for its result any more,
//! without handing a flag through every runner.

use std::cell::Cell;
use std::ptr::NonNull;

type Check<'a> = dyn Fn() -> bool + 'a;

thread_local! {
    static CHECK: Cell<Option<NonNull<Check<'static>>>> = const { Cell::new(None) };
}

/// Run `work`, during which [`requested`] asks `cancelled` on this thread.
pub(crate) fn scope<R>(cancelled: &dyn Fn() -> bool, work: impl FnOnce() -> R) -> R {
    struct Restore(Option<NonNull<Check<'static>>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CHECK.set(self.0);
        }
    }
    // SAFETY: only the lifetime changes. The pointer is gone before this function
    // returns, also when `work` panics, and it never leaves the thread.
    let check = unsafe {
        std::mem::transmute::<NonNull<Check<'_>>, NonNull<Check<'static>>>(NonNull::from(cancelled))
    };
    let _restore = Restore(CHECK.replace(Some(check)));
    work()
}

/// Whether the work of the enclosing [`scope`] was cancelled.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn requested() -> bool {
    // SAFETY: the pointer is valid while `scope` runs, and it is set only then.
    CHECK.get().is_some_and(|check| unsafe { check.as_ref()() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_enclosing_scope_is_asked() {
        assert!(!requested());
        scope(&|| true, || {
            assert!(requested());
            scope(&|| false, || assert!(!requested()));
            assert!(requested());
            std::thread::spawn(|| assert!(!requested())).join().unwrap();
        });
        assert!(!requested());
        let panicked = std::panic::catch_unwind(|| scope(&|| true, || panic!("stop")));
        assert!(panicked.is_err() && !requested());
    }
}
