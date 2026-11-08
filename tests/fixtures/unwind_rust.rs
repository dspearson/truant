// Panics unwinding through many small frames with Drop guards, plus one uncaught panic.
// Used to check that coverage-instrumented code stays unwindable.
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU32, Ordering};

static DROPS: AtomicU32 = AtomicU32::new(0);

struct Guard(u32);
impl Drop for Guard {
    fn drop(&mut self) {
        DROPS.fetch_add(self.0, Ordering::SeqCst);
    }
}

#[inline(never)]
fn leaf(x: u32) -> u32 {
    if x % 3 == 0 {
        panic!("leaf {}", x);
    }
    x * 2
}

#[inline(never)]
fn mid(x: u32) -> u32 {
    let _g = Guard(1);
    leaf(x) + 1
}

#[inline(never)]
fn mid2(x: u32) -> u32 {
    let _g = Guard(2);
    if x > 5 { mid(x - 1) } else { mid(x) + mid(x + 1) }
}

fn main() {
    // Silence the message for the panics we catch so stderr stays deterministic.
    panic::set_hook(Box::new(|_| {}));
    let mut sum: i64 = 0;
    let mut caught = 0;
    for i in 0..60u32 {
        match panic::catch_unwind(AssertUnwindSafe(|| mid2(i))) {
            Ok(v) => sum += v as i64,
            Err(e) => {
                caught += 1;
                let msg = e.downcast_ref::<String>().cloned().unwrap_or_default();
                sum -= msg.len() as i64;
            }
        }
    }
    println!("sum={} caught={} drops={}", sum, caught, DROPS.load(Ordering::SeqCst));

    // One uncaught panic: exit code 101 and a message on stderr. The default hook prints a
    // per-process thread id, so use a hook with deterministic output.
    panic::set_hook(Box::new(|info| {
        let msg = info.payload().downcast_ref::<String>().cloned().unwrap_or_default();
        eprintln!("uncaught panic: {msg}");
    }));
    let _g = Guard(7);
    leaf(3);
}
