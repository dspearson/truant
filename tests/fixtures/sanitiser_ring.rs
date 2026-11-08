// The consumer's side of the sidecar ring, as the validator in the campaign process reads it.
//
// Shared by tests/sanitiser_sidecar.rs (the Linux library) and the unit tests of the macOS
// variant in src/sidecar_preload.rs, which both pull it in with `include!`.
//
// Layout of the 64 KiB SysV segment: a 32-byte header (head and tail as u64, then the target
// pid, the violation byte and padding), then 2047 entries of 32 bytes each: function id (u8),
// seq (u32 at offset 4), and three u64 arguments. The producer protocol is described above
// `ring_write` in the library; the consumer's half is `Ring::take`.
#[allow(dead_code)]
pub mod ring {
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::time::Duration;

    pub const RING_BYTES: usize = 65536;
    pub const RING_HEADER: usize = 32;
    pub const RING_ENTRY: usize = 32;
    pub const RING_SLOTS: u64 = 2047;

    pub const FUNC_MALLOC: u8 = 1;
    pub const FUNC_FREE: u8 = 2;
    pub const FUNC_CALLOC: u8 = 3;
    pub const FUNC_REALLOC: u8 = 4;
    pub const FUNC_MEMCPY: u8 = 5;

    /// One record taken from the ring.
    #[derive(Clone, Copy, Debug)]
    pub struct Record {
        pub func: u8,
        pub a: u64,
        pub b: u64,
        pub c: u64,
    }

    pub struct Ring {
        id: i32,
        base: *mut u8,
    }

    // SAFETY: the mapping is only accessed through atomics and volatile reads, and the
    // pointer does not belong to a thread.
    unsafe impl Send for Ring {}
    unsafe impl Sync for Ring {}

    impl Ring {
        pub fn new() -> Ring {
            // SAFETY: IPC_PRIVATE always creates a new segment; both results are checked.
            let id =
                unsafe { libc::shmget(libc::IPC_PRIVATE, RING_BYTES, libc::IPC_CREAT | 0o600) };
            assert!(
                id >= 0,
                "shmget failed: {}",
                std::io::Error::last_os_error()
            );
            // SAFETY: `id` is a valid segment; the (void *)-1 failure value is checked.
            let base = unsafe { libc::shmat(id, std::ptr::null(), 0) };
            if base as isize == -1 {
                let err = std::io::Error::last_os_error();
                // SAFETY: `id` is valid; this only schedules removal.
                unsafe { libc::shmctl(id, libc::IPC_RMID, std::ptr::null_mut()) };
                panic!("shmat failed: {err}");
            }
            let base: *mut u8 = base.cast();
            // SAFETY: the mapping is RING_BYTES long; shmget memory starts zeroed, but say so.
            unsafe { std::ptr::write_bytes(base, 0, RING_BYTES) };
            Ring { id, base }
        }

        /// The id to put in `__TRUANT_SIDECAR_SHM_ID`.
        pub fn id(&self) -> i32 {
            self.id
        }

        pub fn head(&self) -> &AtomicU64 {
            // SAFETY: offset 0 of a page-aligned mapping that lives as long as `self`.
            unsafe { &*(self.base as *const AtomicU64) }
        }

        pub fn tail(&self) -> &AtomicU64 {
            // SAFETY: offset 8, 8-byte aligned, inside the mapping.
            unsafe { &*(self.base.add(8) as *const AtomicU64) }
        }

        fn entry(&self, pos: u64) -> *mut u8 {
            let slot = (pos % RING_SLOTS) as usize;
            // SAFETY: slot < RING_SLOTS, so the entry lies inside the mapping.
            unsafe { self.base.add(RING_HEADER + slot * RING_ENTRY) }
        }

        /// Take the record at `tail` if its producer has published it, and release its entry.
        pub fn take(&self) -> Option<Record> {
            let pos = self.tail().load(Ordering::Relaxed); // only the consumer writes tail
            let entry = self.entry(pos);
            // SAFETY: offset 4 of an entry is 4-byte aligned and inside the mapping.
            let seq = unsafe { &*(entry.add(4) as *const AtomicU32) };
            if seq.load(Ordering::Acquire) != (pos as u32).wrapping_add(1) {
                return None;
            }
            // SAFETY: the entry is complete (the acquire load above saw the producer's
            // release store), and its fields are aligned and inside the mapping.
            let record = unsafe {
                Record {
                    func: entry.read_volatile(),
                    a: (entry.add(8) as *const u64).read_volatile(),
                    b: (entry.add(16) as *const u64).read_volatile(),
                    c: (entry.add(24) as *const u64).read_volatile(),
                }
            };
            self.tail().store(pos + 1, Ordering::Release);
            Some(record)
        }
    }

    impl Default for Ring {
        fn default() -> Self {
            Ring::new()
        }
    }

    impl Drop for Ring {
        fn drop(&mut self) {
            // SAFETY: `base` came from a successful shmat and is detached once; the id is ours.
            unsafe {
                libc::shmdt(self.base.cast());
                libc::shmctl(self.id, libc::IPC_RMID, std::ptr::null_mut());
            }
        }
    }

    /// The number after `key` on the line of `stdout` that starts with it ("P 1234" gives
    /// 1234).
    pub fn printed_value(stdout: &str, key: &str) -> u64 {
        stdout
            .lines()
            .find_map(|line| {
                let value = line.strip_prefix(key)?.strip_prefix(' ')?;
                value.trim().parse().ok()
            })
            .unwrap_or_else(|| panic!("no {key} line in {stdout:?}"))
    }

    /// Check what arrived from a run of `sanitiser_ring_producer` with `threads` threads of
    /// `calls` calls each: every record is complete, and each thread's calls arrive intact, in
    /// the order the thread made them, none missing and none twice (the offsets into its buffer
    /// run 0, 1, 2, ... calls - 1). `stdout` is what the program printed (where the buffers
    /// are), `head` the ring's final head.
    pub fn check_stress(stdout: &str, records: &[Record], head: u64, threads: usize, calls: usize) {
        let mut buffers = vec![0u64; threads];
        for line in stdout.lines() {
            let mut words = line.split_whitespace();
            if words.next() == Some("BUF") {
                let t: usize = words.next().unwrap().parse().unwrap();
                buffers[t] = words.next().unwrap().parse().unwrap();
            }
        }
        assert!(buffers.iter().all(|&b| b != 0), "{stdout}");

        // Nothing is half-written, so every record that arrived has a real function id.
        for (i, r) in records.iter().enumerate() {
            assert!(
                (FUNC_MALLOC..=9).contains(&r.func),
                "record {i} is not a record: {r:?}"
            );
        }
        for (t, &base) in buffers.iter().enumerate() {
            let mut expected = 0u64;
            for r in records
                .iter()
                .filter(|r| r.func == FUNC_MEMCPY && r.a >= base && r.a < base + calls as u64 + 2)
            {
                assert_eq!(
                    r.a - base,
                    expected,
                    "thread {t}: a record is missing, repeated or out of order"
                );
                assert_eq!(
                    (r.b, r.c),
                    (r.a + 1, 1),
                    "thread {t}: a damaged record: {r:?}"
                );
                expected += 1;
            }
            assert_eq!(expected, calls as u64, "thread {t} lost records");
        }
        // All of it went through the ring more than once.
        assert!(head > RING_SLOTS, "the test did not wrap the ring");
    }

    /// Check what arrived from a run of `sanitiser_fork`: the parent's 100 copies, in order,
    /// and none of the forked child's.
    pub fn check_fork(stdout: &str, records: &[Record]) {
        let (parent, child) = (
            printed_value(stdout, "PARENT"),
            printed_value(stdout, "CHILD"),
        );
        // Offsets into a buffer of 52 bytes, in the order the records arrived.
        let copies = |base: u64| -> Vec<u64> {
            records
                .iter()
                .filter(|r| r.func == FUNC_MEMCPY && r.a >= base && r.a < base + 52)
                .map(|r| r.a - base)
                .collect()
        };
        let expected: Vec<u64> = (0..50).chain(0..50).collect();
        assert_eq!(copies(parent), expected, "the parent's records");
        let child_copies = copies(child);
        assert!(
            child_copies.is_empty(),
            "the forked child wrote {} records to its parent's ring",
            child_copies.len()
        );
    }

    /// Check what arrived from a run of `sanitiser_realloc_log`: the realloc that grew a block
    /// and the one that freed it, with their old and new pointers, and a realloc to NULL as
    /// the old block's malloc; nothing for the realloc that failed.
    pub fn check_realloc_log(stdout: &str, records: &[Record]) {
        let (p, q, s, huge) = (
            printed_value(stdout, "P"),
            printed_value(stdout, "Q"),
            printed_value(stdout, "S"),
            printed_value(stdout, "HUGE"),
        );
        // (old, new size, new) of every realloc record, in the order they arrived.
        let reallocs: Vec<(u64, u64, u64)> = records
            .iter()
            .filter(|r| r.func == FUNC_REALLOC)
            .map(|r| (r.a, r.b, r.c))
            .collect();
        let at = |wanted: (u64, u64, u64)| -> usize {
            let hits: Vec<usize> = reallocs
                .iter()
                .enumerate()
                .filter(|(_, got)| **got == wanted)
                .map(|(i, _)| i)
                .collect();
            assert_eq!(
                hits.len(),
                1,
                "{wanted:?} should be logged once, got {reallocs:?}"
            );
            hits[0]
        };
        let grew = at((p, 4096, q));
        let freed = at((q, 0, 0));
        let allocated = at((0, 32, s));
        assert!(
            grew < freed && freed < allocated,
            "the records are out of order: {reallocs:?}"
        );
        assert!(
            !reallocs.iter().any(|&(_, size, _)| size == huge),
            "a realloc that failed was logged: {reallocs:?}"
        );
    }

    /// Read the ring until `finished` is set and everything that was reserved has been taken.
    /// With `slow` the consumer stops now and then, so that the ring fills up and the
    /// producers have to wait for space.
    pub fn consume(ring: &Ring, finished: &AtomicBool, slow: bool) -> Vec<Record> {
        let mut records = Vec::new();
        let mut idle_since: Option<std::time::Instant> = None;
        loop {
            if let Some(record) = ring.take() {
                records.push(record);
                idle_since = None;
                if slow && records.len() % 20_000 == 0 {
                    std::thread::sleep(Duration::from_millis(3));
                }
                continue;
            }
            if finished.load(Ordering::Acquire) {
                if ring.head().load(Ordering::Acquire) == ring.tail().load(Ordering::Relaxed) {
                    return records;
                }
                // Reserved but never published: the producers are gone, so it never will be.
                let since = *idle_since.get_or_insert_with(std::time::Instant::now);
                assert!(
                    since.elapsed() < Duration::from_secs(10),
                    "an entry was reserved but never published (head {}, tail {})",
                    ring.head().load(Ordering::Relaxed),
                    ring.tail().load(Ordering::Relaxed)
                );
            }
            std::hint::spin_loop();
        }
    }
}
