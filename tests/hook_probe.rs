//! Shared pieces for the hook regression tests (included as `mod hook_probe;`).
//!
//! * `probe_*`: tiny handlers that check the stack alignment they were entered with and
//!   record the verdict in a RegContext field, so the exit code of the hooked program
//!   tells whether every call into a handler was ABI-aligned.
//! * `toml_bytes`: renders a byte slice the way the hook TOML wants it.

#![allow(dead_code)]

/// What an aligned probe adds to (or stores in) its RegContext field.
pub const OK_VALUE: u8 = 100;
/// What a misaligned probe adds (or stores); the low byte differs from `OK_VALUE`'s.
pub const BAD_VALUE: u32 = 1000;

/// How a probe reports its verdict.
#[derive(Clone, Copy)]
pub enum Style {
    /// `field += OK_VALUE` when aligned, `field += BAD_VALUE` otherwise. Several probes in
    /// one chain accumulate, so one misaligned call cannot hide behind a later aligned one.
    Add,
    /// `field = OK_VALUE` when aligned, `field = BAD_VALUE` otherwise.
    Set,
}

/// Probe for the System V x86-64 calling convention (RegContext pointer in `rdi`).
///
/// A correctly aligned call leaves `rsp % 16 == 8` on entry to the callee.
pub fn probe_sysv(field_offset: u8, style: Style) -> Vec<u8> {
    probe_x64(0x47, field_offset, style)
}

/// Probe for the Windows x64 calling convention (RegContext pointer in `rcx`).
pub fn probe_win64(field_offset: u8, style: Style) -> Vec<u8> {
    probe_x64(0x41, field_offset, style)
}

/// `base_modrm` is the ModRM byte of `[reg + disp8]` for the register that holds the
/// RegContext pointer (0x47 = rdi, 0x41 = rcx).
fn probe_x64(base_modrm: u8, field_offset: u8, style: Style) -> Vec<u8> {
    let mut v = vec![
        0x48, 0x89, 0xE0, // mov rax, rsp
        0x83, 0xE0, 0x0F, // and eax, 15
        0x83, 0xF8, 0x08, // cmp eax, 8
    ];
    let (ok, bad) = match style {
        Style::Add => (
            // add qword [reg+off], 100
            vec![0x48, 0x83, base_modrm, field_offset, OK_VALUE, 0xC3],
            // add qword [reg+off], 1000
            vec![
                0x48,
                0x81,
                base_modrm,
                field_offset,
                (BAD_VALUE & 0xff) as u8,
                (BAD_VALUE >> 8) as u8,
                0,
                0,
                0xC3,
            ],
        ),
        Style::Set => (
            // mov qword [reg+off], 100
            vec![
                0x48,
                0xC7,
                base_modrm,
                field_offset,
                OK_VALUE,
                0,
                0,
                0,
                0xC3,
            ],
            // mov qword [reg+off], 1000
            vec![
                0x48,
                0xC7,
                base_modrm,
                field_offset,
                (BAD_VALUE & 0xff) as u8,
                (BAD_VALUE >> 8) as u8,
                0,
                0,
                0xC3,
            ],
        ),
    };
    v.extend([0x75, ok.len() as u8]); // jne -> bad
    v.extend(ok);
    v.extend(bad);
    v
}

/// Probe for 32-bit PE (cdecl, RegContext pointer at `[esp+4]`): a call that follows the
/// i386 convention (16-byte aligned `esp` before the `call`) enters with `esp % 16 == 12`.
/// The verdict goes into the RegContext field at `field_offset` (eax is 28, ecx is 24),
/// as an add or a store.
pub fn probe_win32(field_offset: u8, style: Style) -> Vec<u8> {
    let mut v = vec![
        0x89, 0xE2, // mov edx, esp
        0x83, 0xE2, 0x0F, // and edx, 15
        0x8B, 0x44, 0x24, 0x04, // mov eax, [esp+4]   (RegContext*)
        0x83, 0xFA, 0x0C, // cmp edx, 12
    ];
    let (ok, bad) = match style {
        Style::Add => (
            // add dword [eax+off], 100
            vec![0x83, 0x40, field_offset, OK_VALUE, 0xC3],
            // add dword [eax+off], 1000
            vec![
                0x81,
                0x40,
                field_offset,
                (BAD_VALUE & 0xff) as u8,
                (BAD_VALUE >> 8) as u8,
                0,
                0,
                0xC3,
            ],
        ),
        Style::Set => (
            // mov dword [eax+off], 100
            vec![0xC7, 0x40, field_offset, OK_VALUE, 0, 0, 0, 0xC3],
            // mov dword [eax+off], 1000
            vec![
                0xC7,
                0x40,
                field_offset,
                (BAD_VALUE & 0xff) as u8,
                (BAD_VALUE >> 8) as u8,
                0,
                0,
                0xC3,
            ],
        ),
    };
    v.extend([0x75, ok.len() as u8]); // jne -> bad
    v.extend(ok);
    v.extend(bad);
    v
}

/// Compile `src` with a MinGW cross compiler (`x86_64-w64-mingw32-gcc` or
/// `i686-w64-mingw32-gcc`) into `dir/<name>.exe` without stripping, so `nm` still sees the
/// symbols. `None` when the compiler is missing or the compile fails.
pub fn mingw_compile(
    gcc: &str,
    dir: &std::path::Path,
    name: &str,
    src: &str,
) -> Option<std::path::PathBuf> {
    let src_path = dir.join(format!("{name}.c"));
    let bin = dir.join(format!("{name}.exe"));
    std::fs::write(&src_path, src).ok()?;
    let status = std::process::Command::new(gcc)
        .args(["-O0", "-o"])
        .arg(&bin)
        .arg(&src_path)
        .status()
        .ok()?;
    let _ = std::fs::remove_file(&src_path);
    status.success().then_some(bin)
}

/// Render bytes as a TOML array (`[0x48, 0x89, ...]`).
pub fn toml_bytes(bytes: &[u8]) -> String {
    let parts: Vec<String> = bytes.iter().map(|b| format!("{:#04x}", b)).collect();
    format!("[{}]", parts.join(", "))
}

/// Low byte of an exit code: what a process that returns `v` from `main` exits with.
pub fn exit_code_of(v: u32) -> i32 {
    (v & 0xff) as i32
}
