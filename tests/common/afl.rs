//! A minimal stand-in for afl-fuzz: the shared-memory coverage bitmap and the forkserver
//! protocol, so the forkserver, persistent mode and coverage map of a rewritten binary
//! can be tested without AFL++ installed.
//!
//! The protocol, as afl-fuzz speaks it: the target gets a control pipe on fd 198 and a
//! status pipe on fd 199 and the bitmap's SysV id in `__AFL_SHM_ID`. It says hello (4
//! bytes). For every execution the fuzzer writes 4 bytes ("go"), reads the child's pid (4
//! bytes), then reads its wait status (4 bytes). A persistent child stops itself between
//! iterations, and the forkserver reports such a stop as a normal exit with status 0 so
//! that the fuzzer does not wait for a process that is merely paused.

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use super::{Outcome, run_command_with_limit};

/// Size of afl-fuzz's default coverage map.
pub const MAP_SIZE: usize = 65536;

/// The map size a forkserver greeting announces, read the way AFL++ reads it
/// (`FS_OPT_ENABLED`, `FS_OPT_MAPSIZE`, `FS_OPT_GET_MAPSIZE` of its `types.h`), or `None`
/// when it announces none. A greeting with any other option set would make afl-fuzz send
/// an answer that a plain forkserver does not expect, so that counts as `None` here too.
pub fn announced_map_size(hello: u32) -> Option<usize> {
    const FS_OPT_ENABLED: u32 = 0x8000_0001;
    const FS_OPT_MAPSIZE: u32 = 0x4000_0000;
    const SIZE_BITS: u32 = 0x00ff_fffe;
    if hello & FS_OPT_ENABLED != FS_OPT_ENABLED || hello & FS_OPT_MAPSIZE == 0 {
        return None;
    }
    if hello & !(FS_OPT_ENABLED | FS_OPT_MAPSIZE | SIZE_BITS) != 0 {
        return None;
    }
    Some((((hello & SIZE_BITS) >> 1) + 1) as usize)
}
const FORKSRV_FD: RawFd = 198;
/// How long to wait for the forkserver to answer before declaring it hung.
const ANSWER_LIMIT: Duration = Duration::from_secs(10);

/// A SysV shared-memory coverage bitmap, created the way afl-fuzz creates it.
pub struct Shm {
    id: i32,
    ptr: *mut u8,
}

// SAFETY: the mapping is only read through volatile loads and zeroed with a plain
// memset while the target is not running; the pointer is not tied to a thread.
unsafe impl Send for Shm {}

impl Shm {
    pub fn new() -> Shm {
        Shm::with_size(MAP_SIZE)
    }

    /// A segment of `size` bytes, [`MAP_SIZE`] or more: afl-fuzz can be given a bigger map
    /// than a target fills, and a target attaches all of whatever it is given. The
    /// methods below look at the first [`MAP_SIZE`] bytes.
    pub fn with_size(size: usize) -> Shm {
        assert!(size >= MAP_SIZE);
        // SAFETY: IPC_PRIVATE always creates a new segment; both results are checked.
        let id = unsafe { libc::shmget(libc::IPC_PRIVATE, size, libc::IPC_CREAT | 0o600) };
        assert!(
            id >= 0,
            "shmget failed: {}",
            std::io::Error::last_os_error()
        );
        // SAFETY: `id` is a valid segment; the (void *)-1 failure value is checked.
        let ptr = unsafe { libc::shmat(id, std::ptr::null(), 0) };
        if ptr as isize == -1 {
            let err = std::io::Error::last_os_error();
            // SAFETY: `id` is valid; this only schedules removal.
            unsafe { libc::shmctl(id, libc::IPC_RMID, std::ptr::null_mut()) };
            panic!("shmat failed: {err}");
        }
        let shm = Shm {
            id,
            ptr: ptr.cast(),
        };
        shm.clear();
        shm
    }

    /// The id to put in `__AFL_SHM_ID`.
    pub fn id(&self) -> i32 {
        self.id
    }

    pub fn clear(&self) {
        // SAFETY: `ptr` maps MAP_SIZE bytes until `drop`.
        unsafe { std::ptr::write_bytes(self.ptr, 0, MAP_SIZE) };
    }

    /// A copy of the bitmap. Call it while the target is stopped or finished.
    pub fn snapshot(&self) -> Vec<u8> {
        // SAFETY: `ptr` maps MAP_SIZE bytes until `drop`; volatile because another
        // process writes to the same memory.
        (0..MAP_SIZE)
            .map(|i| unsafe { self.ptr.add(i).read_volatile() })
            .collect()
    }

    /// Number of non-zero bytes: the edges that were hit.
    pub fn edges(&self) -> usize {
        self.snapshot().iter().filter(|&&b| b != 0).count()
    }
}

impl Default for Shm {
    fn default() -> Self {
        Shm::new()
    }
}

impl Drop for Shm {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from a successful shmat and is detached once; the id is ours.
        unsafe {
            libc::shmdt(self.ptr.cast());
            libc::shmctl(self.id, libc::IPC_RMID, std::ptr::null_mut());
        }
    }
}

/// Run `binary` once with `__AFL_SHM_ID` set and no forkserver pipes, the way
/// `--validate` and a bare `afl-showmap`-less run do. `stdin` is fed from a file.
pub fn run_with_shm(binary: &Path, shm: &Shm, stdin: &[u8], limit: Duration) -> Outcome {
    let mut input = tempfile::tempfile().expect("temporary input file");
    input.write_all(stdin).unwrap();
    input.seek(SeekFrom::Start(0)).unwrap();
    let mut cmd = Command::new(binary);
    cmd.env("__AFL_SHM_ID", shm.id().to_string())
        .stdin(Stdio::from(input));
    run_command_with_limit(cmd, limit)
}

/// How one forkserver execution ended.
#[derive(Debug, Clone, Copy)]
pub struct Exec {
    pub pid: i32,
    /// Raw wait status as the forkserver reports it.
    pub status: i32,
}

impl Exec {
    pub fn exit_code(&self) -> Option<i32> {
        libc::WIFEXITED(self.status).then(|| libc::WEXITSTATUS(self.status))
    }

    pub fn signal(&self) -> Option<i32> {
        libc::WIFSIGNALED(self.status).then(|| libc::WTERMSIG(self.status))
    }
}

/// A target running under a forkserver driven by this test, like afl-fuzz would.
pub struct ForkServer {
    child: Child,
    /// Our end of the control pipe; `None` once the fuzzer has hung up.
    control: Option<File>,
    status: File,
    input: File,
    last_pid: Option<i32>,
    pub shm: Shm,
}

impl ForkServer {
    /// Start `cmd` as the fuzzer would: coverage bitmap in the environment, control and
    /// status pipes on fds 198 and 199, a file as stdin. The target's stdout goes to
    /// `stdout` (or is discarded). Waits for the hello.
    pub fn start(mut cmd: Command, stdout: Option<File>) -> ForkServer {
        let shm = Shm::new();
        let (control_read, control_write) = pipe();
        let (status_read, status_write) = pipe();
        let input = tempfile::tempfile().expect("temporary input file");

        cmd.env("__AFL_SHM_ID", shm.id().to_string())
            .stdin(Stdio::from(input.try_clone().unwrap()))
            .stdout(stdout.map_or_else(Stdio::null, Stdio::from))
            .stderr(Stdio::null());
        // SAFETY: the closure only calls dup2, which is async-signal-safe. The originals
        // were created with O_CLOEXEC and disappear at exec; the duplicates do not.
        unsafe {
            cmd.pre_exec(move || {
                if libc::dup2(control_read, FORKSRV_FD) < 0
                    || libc::dup2(status_write, FORKSRV_FD + 1) < 0
                {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = None;
        for attempt in 0..5 {
            match cmd.spawn() {
                Ok(c) => {
                    child = Some(c);
                    break;
                }
                // A just-written executable can still be busy for a moment.
                Err(e) if e.raw_os_error() == Some(26) && attempt < 4 => {
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(e) => panic!("failed to start the target: {e}"),
            }
        }
        // Our copies of the child's ends must go, or EOF would never be seen.
        // SAFETY: both are valid descriptors owned here and not used again.
        unsafe {
            libc::close(control_read);
            libc::close(status_write);
        }

        let mut server = ForkServer {
            child: child.expect("spawned"),
            // SAFETY: freshly created descriptors that nothing else owns.
            control: Some(unsafe { File::from_raw_fd(control_write) }),
            status: unsafe { File::from_raw_fd(status_read) },
            input,
            last_pid: None,
            shm,
        };
        let mut hello = [0u8; 4];
        server
            .read_answer(&mut hello)
            .expect("the target did not say hello: no forkserver in the rewritten binary?");
        // AFL++ takes the size of the coverage map from the greeting. Without it (four zero
        // bytes) it assumes the largest map it supports, 8 MiB, and is several times slower.
        assert_eq!(
            announced_map_size(u32::from_le_bytes(hello)),
            Some(MAP_SIZE),
            "the forkserver's greeting {:#010x} does not announce the coverage map size",
            u32::from_le_bytes(hello)
        );
        server
    }

    /// pid of the child of the most recent execution.
    pub fn last_pid(&self) -> Option<i32> {
        self.last_pid
    }

    /// Close the control pipe, as afl-fuzz does when it is done, and wait for the forkserver
    /// to exit. Panics if it does not do so promptly (it would be running the target).
    pub fn hang_up(&mut self) -> std::process::ExitStatus {
        self.control = None;
        let deadline = Instant::now() + ANSWER_LIMIT;
        loop {
            if let Some(status) = self.child.try_wait().expect("try_wait failed") {
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "the forkserver did not exit after the control pipe closed"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn read_answer(&mut self, buf: &mut [u8]) -> std::io::Result<()> {
        read_exact_timeout(&self.status, buf, ANSWER_LIMIT)
    }

    /// One execution: `input` becomes the target's stdin (rewound, as afl-fuzz does), the
    /// bitmap is cleared, and the forkserver is told to go.
    pub fn run(&mut self, input: &[u8]) -> Exec {
        self.input.set_len(0).unwrap();
        self.input.seek(SeekFrom::Start(0)).unwrap();
        self.input.write_all(input).unwrap();
        self.input.seek(SeekFrom::Start(0)).unwrap();
        self.shm.clear();

        self.control
            .as_mut()
            .expect("the fuzzer already hung up")
            .write_all(&[0; 4])
            .expect("the forkserver is gone");
        let mut word = [0u8; 4];
        self.read_answer(&mut word)
            .expect("the forkserver did not report a child pid");
        let pid = i32::from_le_bytes(word);
        self.last_pid = Some(pid);
        self.read_answer(&mut word)
            .expect("the child neither finished nor stopped (did it hang?)");
        Exec {
            pid,
            status: i32::from_le_bytes(word),
        }
    }
}

impl Drop for ForkServer {
    fn drop(&mut self) {
        // A persistent child is parked in SIGSTOP; nobody else would ever collect it.
        if let Some(pid) = self.last_pid {
            // SAFETY: kill(2) with a pid number has no memory-safety requirements.
            unsafe { libc::kill(pid, libc::SIGKILL) };
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A pipe whose ends are closed on exec. Linux creates it that way atomically; elsewhere
/// (there is no `pipe2` on macOS) the flag is set right after.
fn pipe() -> (RawFd, RawFd) {
    let mut fds = [0 as RawFd; 2];
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `fds` has room for the two descriptors pipe2 writes.
        let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
        assert_eq!(rc, 0, "pipe2 failed: {}", std::io::Error::last_os_error());
    }
    #[cfg(not(target_os = "linux"))]
    {
        // SAFETY: `fds` has room for the two descriptors pipe writes.
        let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
        assert_eq!(rc, 0, "pipe failed: {}", std::io::Error::last_os_error());
        for fd in fds {
            // SAFETY: `fd` was just returned by pipe(2) and is open.
            let rc = unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
            assert_eq!(rc, 0, "fcntl failed: {}", std::io::Error::last_os_error());
        }
    }
    (fds[0], fds[1])
}

fn read_exact_timeout(file: &File, buf: &mut [u8], timeout: Duration) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind};
    let fd = file.as_raw_fd();
    let deadline = Instant::now() + timeout;
    let mut done = 0;
    while done < buf.len() {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(Error::new(ErrorKind::TimedOut, "timed out"));
        }
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let millis = i32::try_from(left.as_millis()).unwrap_or(i32::MAX);
        // SAFETY: `pfd` is a valid pollfd and the count is 1.
        let ready = unsafe { libc::poll(&mut pfd, 1, millis) };
        if ready < 0 {
            let err = Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if ready == 0 {
            continue;
        }
        let rest = &mut buf[done..];
        // SAFETY: `rest` is valid for writes of its length.
        let n = unsafe { libc::read(fd, rest.as_mut_ptr().cast(), rest.len()) };
        if n < 0 {
            let err = Error::last_os_error();
            if err.kind() == ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if n == 0 {
            return Err(Error::new(ErrorKind::UnexpectedEof, "end of stream"));
        }
        done += n as usize;
    }
    Ok(())
}
