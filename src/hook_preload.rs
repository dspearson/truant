//! The companion library that connects hook handlers at run time.
//!
//! When hooks reference handler functions in a user-supplied .so (via `handler`
//! in the hook config), the rewritten binary needs a companion library
//! that dlopen()s the user's .so, dlsym()s each handler, and writes the resolved
//! function pointers to the data slots in the rewritten binary's new segment.
//!
//! This module generates the C source for that companion .so and compiles it.
//!
//! A rewritten ELF file names its companion as a library it needs, so the loader brings
//! the companion in whenever it loads the file: at program start, with a later `dlopen`,
//! and again after the file was unloaded. A Mach-O file does not name it; there the
//! companion is put into the process with `DYLD_INSERT_LIBRARIES`.
//!
//! A companion that is put into a process from outside (`LD_PRELOAD`,
//! `DYLD_INSERT_LIBRARIES`) is also in every process the hooked program starts
//! (`system()`, `fork` + `exec`), so its constructor first looks for the rewritten
//! object in the process and does nothing when there is none.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::hooks::{HookSource, ResolvedHook};

/// Information needed to generate the companion .so.
pub struct HookPreloadSpec {
    /// Absolute path to the user's hook library .so/.dylib.
    pub library_path: String,
    /// Handler symbols and their corresponding data slot VAs in the rewritten binary.
    pub handlers: Vec<(String, u64)>,
    /// Toggle byte VAs: (toggle_index, toggle_va) for each hook.
    /// Used to write initial toggle values from the companion .so.
    pub toggle_vas: Vec<(usize, u64)>,
    /// Whether the rewritten binary is position independent (ELF `ET_DYN`: a PIE
    /// executable or a shared object; every Mach-O image). The generated code finds the
    /// load base at run time either way, so this is informational for ELF.
    pub is_pie: bool,
    /// Whether the target is a Mach-O binary (macOS).
    pub is_macho: bool,
    /// The address and the value of the word that tells the rewritten object from every
    /// other rewritten object in the process (`PatchResult::hook_identity`). Without it
    /// the companion takes the first object whose new segment contains the first slot.
    pub identity: Option<(u64, u64)>,
}

/// Whether an ELF with this `e_type` is loaded at a run-time chosen base address: PIE
/// executables and shared objects are `ET_DYN`; only `ET_EXEC` has fixed addresses.
#[must_use]
pub fn elf_is_pie(e_type: u16) -> bool {
    e_type == goblin::elf::header::ET_DYN
}

/// Whether `name` is a C identifier (`[A-Za-z_][A-Za-z0-9_]*`).
///
/// Handler names end up in generated C source, so anything else is rejected.
#[must_use]
pub fn is_c_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c == '_' || c.is_ascii_alphabetic())
        && chars.all(|c| c == '_' || c.is_ascii_alphanumeric())
}

/// Build a HookPreloadSpec from resolved hooks and config.
///
/// A relative `library_path` is made absolute against the current directory: the
/// companion runs in whatever directory the hooked program is started from.
pub fn build_preload_spec(
    hooks: &[ResolvedHook],
    library_path: &Path,
    hook_data_va: u64,
    toggle_data_va: u64,
    is_pie: bool,
    is_macho: bool,
    identity: Option<(u64, u64)>,
) -> Option<HookPreloadSpec> {
    let mut handlers = Vec::new();
    let mut toggle_vas = Vec::new();

    for hook in hooks {
        if let HookSource::LibrarySymbol {
            ref name,
            data_slot_index,
        } = hook.source
        {
            let slot_va = hook_data_va + (data_slot_index as u64) * 8;
            handlers.push((name.clone(), slot_va));
        }
        let tva = toggle_data_va + hook.toggle_index as u64;
        toggle_vas.push((hook.toggle_index, tva));
    }

    if handlers.is_empty() {
        return None;
    }

    let library_path =
        std::path::absolute(library_path).unwrap_or_else(|_| library_path.to_path_buf());
    Some(HookPreloadSpec {
        library_path: library_path.to_string_lossy().into_owned(),
        handlers,
        toggle_vas,
        is_pie,
        is_macho,
        identity,
    })
}

/// `s` as a C string literal, quotes included.
fn c_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            // Trigraph introducer; octal (not hex) escapes below so that a following
            // digit cannot extend them.
            '?' => out.push_str("\\?"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\{:03o}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Generate C source for the companion preload library.
fn generate_source(spec: &HookPreloadSpec) -> String {
    let mut src = String::with_capacity(4096);

    src.push_str(
        r#"/* truant hook companion -- preload handler resolver.
 * Generated by: truant rewrite --hooks
 * Resolves hook handler symbols and writes function pointers to data slots.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
"#,
    );

    if spec.is_macho {
        src.push_str(
            r#"
#include <mach/mach.h>
#include <mach/mach_vm.h>

/* Write to a code-signed page using the mach_vm_remap alias technique.
 *
 * On ARM64 macOS, code-signing enforcement prevents ALL writes to pages
 * belonging to a signed binary — vm_protect, mprotect, and mmap(MAP_FIXED)
 * all fail.  The workaround (used by Frida, Substrate, etc.) is:
 *   1. mach_vm_remap() creates a second virtual mapping to the same physical
 *      page(s) — this alias is NOT covered by the code signature.
 *   2. vm_protect() on the alias to make it writable.
 *   3. Write through the alias — this modifies the underlying physical page.
 *   4. Deallocate the alias (the original mapping still sees the writes). */
static int write_via_remap(uintptr_t addr, const void *src, size_t len) {
    mach_port_t task = mach_task_self();
    uintptr_t page_sz = (uintptr_t)vm_page_size;
    uintptr_t page_mask = page_sz - 1;
    uintptr_t page = addr & ~page_mask;
    uintptr_t end  = (addr + len + page_mask) & ~page_mask;
    mach_vm_size_t region_sz = end - page;
    uintptr_t offset_in_page = addr - page;
    kern_return_t kr;

    /* Step 1: create a shared alias of the target page(s). */
    mach_vm_address_t alias = 0;
    vm_prot_t cur_prot, max_prot;
    kr = mach_vm_remap(task, &alias, region_sz, 0,
                       VM_FLAGS_ANYWHERE,
                       task, (mach_vm_address_t)page,
                       FALSE, /* copy=FALSE → shared mapping */
                       &cur_prot, &max_prot, VM_INHERIT_NONE);
    if (kr != KERN_SUCCESS) {
        fprintf(stderr, "truant hook: mach_vm_remap(0x%lx, 0x%lx) failed: %s\n",
                (unsigned long)page, (unsigned long)region_sz,
                mach_error_string(kr));
        return -1;
    }

    /* Step 2: make the alias writable.
     * First try without changing max_prot. If that fails (e.g. x86_64 macOS
     * where max_prot may not include WRITE), elevate max_prot first. */
    kr = vm_protect(task, (vm_address_t)alias, (vm_size_t)region_sz,
                    0, VM_PROT_READ | VM_PROT_WRITE);
    if (kr != KERN_SUCCESS) {
        /* Elevate max_prot then retry current prot. */
        kr = vm_protect(task, (vm_address_t)alias, (vm_size_t)region_sz,
                        1, VM_PROT_READ | VM_PROT_WRITE | VM_PROT_EXECUTE);
        if (kr == KERN_SUCCESS) {
            kr = vm_protect(task, (vm_address_t)alias, (vm_size_t)region_sz,
                            0, VM_PROT_READ | VM_PROT_WRITE);
        }
        if (kr != KERN_SUCCESS) {
            fprintf(stderr, "truant hook: vm_protect alias(0x%llx) failed: %s\n",
                    (unsigned long long)alias, mach_error_string(kr));
            mach_vm_deallocate(task, alias, region_sz);
            return -1;
        }
    }

    /* Step 3: write through the alias. */
    memcpy((void *)(uintptr_t)(alias + offset_in_page), src, len);

    /* Step 4: deallocate the alias (original mapping retains the writes). */
    mach_vm_deallocate(task, alias, region_sz);
    return 0;
}

#include <mach-o/dyld.h>
#include <mach-o/loader.h>

/* The rewritten image is the one that has a truant segment (__TR_COV, or __TR_DAT
 * when the data page is split off) containing the hook data slots. Any other
 * process that inherited DYLD_INSERT_LIBRARIES has no such image and is left alone.
 * On success *base is the image's slide, so slot addresses are base + VA. */
static int truant_find_image(uintptr_t slot_va, uintptr_t *base) {
    uint32_t count = _dyld_image_count();
    for (uint32_t i = 0; i < count; i++) {
        const struct mach_header_64 *mh =
            (const struct mach_header_64 *)_dyld_get_image_header(i);
        if (!mh || mh->magic != MH_MAGIC_64) {
            continue;
        }
        const struct load_command *lc = (const struct load_command *)(mh + 1);
        for (uint32_t c = 0; c < mh->ncmds; c++) {
            if (lc->cmd == LC_SEGMENT_64) {
                const struct segment_command_64 *seg =
                    (const struct segment_command_64 *)lc;
                if ((strncmp(seg->segname, "__TR_COV", 16) == 0 ||
                     strncmp(seg->segname, "__TR_DAT", 16) == 0) &&
                    slot_va >= seg->vmaddr && slot_va - seg->vmaddr < seg->vmsize) {
                    *base = (uintptr_t)_dyld_get_image_vmaddr_slide(i);
                    return 1;
                }
            }
            lc = (const struct load_command *)((const char *)lc + lc->cmdsize);
        }
    }
    return 0;
}
"#,
        );
    } else {
        // Which object is this companion's? Its new segment carries truant's marker and
        // contains the slots; that is true of every rewritten object with a similar
        // layout, so the object also has to hold its identity word.
        let is_mine = match spec.identity {
            Some((va, value)) => format!(
                " &&\n            0x{va:x}ULL >= ph->p_vaddr && 0x{va:x}ULL - ph->p_vaddr + 8 <= ph->p_filesz &&\n            *(const uint64_t *)(info->dlpi_addr + 0x{va:x}ULL) == 0x{value:x}ULL"
            ),
            None => String::new(),
        };
        src.push_str(&format!(
            r#"
#include <link.h>

/* The rewritten object is the one with a PT_LOAD that carries truant's marker
 * (p_paddr), contains the hook data slots and holds the identity word this library
 * was built for: another rewritten object in the same process is not it. It may be
 * the main executable (PIE or not) or a shared object, and the same file can be
 * loaded more than once. A process that inherited LD_PRELOAD (system(), fork + exec
 * of another program) has no such object and is left alone. */
#define TRUANT_MAX_OBJECTS 8
struct truant_find {{
    uintptr_t slot_va;
    /* load bias: slot address = base + VA (0 for a non-PIE executable) */
    uintptr_t base[TRUANT_MAX_OBJECTS];
    int found;
}};

static int truant_find_cb(struct dl_phdr_info *info, size_t size, void *data) {{
    struct truant_find *f = (struct truant_find *)data;
    (void)size;
    for (int i = 0; i < info->dlpi_phnum; i++) {{
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type == PT_LOAD && ph->p_paddr == 0x{marker:x}ULL &&
            f->slot_va >= ph->p_vaddr && f->slot_va - ph->p_vaddr < ph->p_memsz{is_mine}) {{
            if (f->found < TRUANT_MAX_OBJECTS)
                f->base[f->found++] = (uintptr_t)info->dlpi_addr;
            break;
        }}
    }}
    return 0;
}}
"#,
            marker = crate::elf::TRUANT_SEGMENT_PADDR,
        ));
    }

    src.push_str("\n__attribute__((constructor))\nstatic void truant_hook_init(void) {\n");

    // Only the process that contains the rewritten object is patched.
    let first_slot = spec.handlers.first().map_or(0, |(_, va)| *va);
    if spec.is_macho {
        src.push_str(&format!(
            "    uintptr_t base = 0;\n    if (!truant_find_image(0x{first_slot:x}ULL, &base)) {{\n"
        ));
    } else {
        src.push_str(&format!(
            "    struct truant_find f = {{ 0x{first_slot:x}ULL, {{ 0 }}, 0 }};\n    dl_iterate_phdr(truant_find_cb, &f);\n    if (!f.found) {{\n"
        ));
    }
    src.push_str("        /* Not the rewritten program (a child that inherited the preload). */\n");
    src.push_str("        return;\n");
    src.push_str("    }\n\n");

    // dlopen the user's hook library
    src.push_str(&format!(
        "    void *lib = dlopen({}, RTLD_NOW);\n",
        c_string(&spec.library_path),
    ));
    src.push_str("    if (!lib) {\n");
    src.push_str("        fprintf(stderr, \"truant hook: dlopen failed: %s\\n\", dlerror());\n");
    src.push_str("        abort();\n");
    src.push_str("    }\n\n");

    // For each handler, dlsym and write to the data slot VA. Two hooks may name the same
    // handler, so the pointer variables are numbered rather than named after it.
    // On macOS ARM64, code-signing prevents direct writes to the binary's
    // address space — use write_via_remap() instead.
    for (i, (name, slot_va)) in spec.handlers.iter().enumerate() {
        let literal = c_string(name);
        src.push_str(&format!(
            "    void *hook_ptr_{i} = dlsym(lib, {literal});\n"
        ));
        src.push_str(&format!("    if (!hook_ptr_{i}) {{\n"));
        src.push_str(&format!(
            "        fprintf(stderr, \"truant hook: dlsym(%s) failed: %s\\n\", {literal}, dlerror());\n"
        ));
        src.push_str("        abort();\n");
        src.push_str("    }\n");

        if spec.is_macho {
            // Use mach_vm_remap alias technique to write through code-signed pages.
            src.push_str(&format!(
                "    if (write_via_remap(base + 0x{slot_va:x}ULL, &hook_ptr_{i}, sizeof(void *)) != 0) {{\n"
            ));
            src.push_str(&format!(
                "        fprintf(stderr, \"truant hook: write_via_remap(%s) failed\\n\", {literal});\n"
            ));
            src.push_str("        abort();\n");
            src.push_str("    }\n\n");
        } else {
            src.push_str(&format!(
                "    for (int k = 0; k < f.found; k++)\n        *(void **)(f.base[k] + 0x{slot_va:x}ULL) = hook_ptr_{i};\n\n"
            ));
        }
    }

    // Write initial toggle values alongside handler pointers.
    // Toggle bytes are already initialised in the segment data, but when PIE is
    // active the companion .so can also verify/reinforce the toggle state at
    // runtime (useful for debuggers that want to flip toggles).
    if !spec.toggle_vas.is_empty() {
        src.push_str("    /* Toggle bytes are initialised in the rewritten binary's\n");
        src.push_str("     * data segment.  No runtime action needed here. */\n");
    }

    src.push_str("}\n");
    src
}

/// The compiler arguments that turn `source` into the companion library `lib`.
///
/// `-ldl` comes after the source: with `--as-needed`, which many toolchains default to,
/// a library named before the objects that use it is dropped and `dlopen` stays
/// undefined (on glibc before 2.34, where `dlopen` is in libdl).
fn compiler_args(is_macho: bool, lib: &Path, source: &Path) -> Vec<OsString> {
    let mut args: Vec<OsString> = if is_macho {
        vec!["-dynamiclib".into(), "-O2".into()]
    } else {
        vec!["-shared".into(), "-fPIC".into(), "-O2".into()]
    };
    args.push("-o".into());
    args.push(lib.into());
    args.push(source.into());
    args.push("-ldl".into());
    args
}

/// Removes the generated source file when it goes out of scope, whether or not the
/// compile succeeded.
struct RemoveOnDrop<'a>(&'a Path);

impl Drop for RemoveOnDrop<'_> {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(self.0);
    }
}

/// Generate the companion preload .so.
///
/// Writes a C source file next to `output_path`, compiles it (and removes the source
/// again), and returns the absolute path to the resulting `.so`.
pub fn generate_hook_preload_lib(
    output_path: &Path,
    spec: &HookPreloadSpec,
    is_macho: bool,
) -> Result<PathBuf> {
    let lib_path = hook_preload_lib_path(output_path, is_macho);
    let lib_path = std::path::absolute(&lib_path).unwrap_or(lib_path);
    let src_path = lib_path.with_extension("c");
    compile(spec, &src_path, &lib_path, is_macho)?;
    tracing::info!(
        "hook preload: compiled companion library {} ({} bytes)",
        lib_path.display(),
        std::fs::metadata(&lib_path).map(|m| m.len()).unwrap_or(0),
    );
    Ok(lib_path)
}

/// A companion library that is built and waits, under another name, to take its place.
///
/// An ELF file names its companion, so the companion has to exist before the file is
/// written; and a rewrite that fails has to leave a previous output, with its companion,
/// as it was. The library is therefore built in a directory of its own next to where it
/// is going to be, and [`put_in_place`](Self::put_in_place) renames it. Dropped before
/// that, it leaves nothing behind.
pub struct PendingHookPreloadLib {
    /// Holds the built library; removed, with whatever is left in it, when this is dropped.
    dir: tempfile::TempDir,
    built: PathBuf,
    path: PathBuf,
}

impl PendingHookPreloadLib {
    /// Build the companion library that is going to be at `lib_path` (ELF).
    pub fn build(lib_path: &Path, spec: &HookPreloadSpec) -> Result<Self> {
        // The rewritten file names the companion by this path, and the companion hands
        // the path of the handler library to `dlopen`.
        for (what, path) in [
            (
                "the companion library of the hooks",
                lib_path.as_os_str().as_encoded_bytes(),
            ),
            ("the handler library", spec.library_path.as_bytes()),
        ] {
            if let Some(token) = loader_token(path) {
                bail!(
                    "the path of {what}, {}, contains `${token}`: the dynamic loader puts \
                     something else in its place when it is given the path, and looks for \
                     another file. Use a path without `$ORIGIN`, `$LIB` and `$PLATFORM`",
                    String::from_utf8_lossy(path)
                );
            }
        }

        let parent = lib_path
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let dir = tempfile::Builder::new()
            .prefix(".truant-")
            .tempdir_in(parent)
            .with_context(|| format!("failed to create a directory in {}", parent.display()))?;
        let built = dir.path().join("hook_preload.so");
        compile(spec, &dir.path().join("hook_preload.c"), &built, false)?;
        Ok(Self {
            dir,
            built,
            path: lib_path.to_path_buf(),
        })
    }

    /// Give the library its name; a library that had it is replaced in one step.
    pub fn put_in_place(self) -> Result<PathBuf> {
        std::fs::rename(&self.built, &self.path).with_context(|| {
            format!(
                "failed to put the hook companion library in place at {}",
                self.path.display()
            )
        })?;
        tracing::info!(
            "hook preload: compiled companion library {} ({} bytes)",
            self.path.display(),
            std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0),
        );
        drop(self.dir);
        Ok(self.path)
    }
}

/// The dynamic string token of the GNU loader that the path `name` contains, if any.
///
/// The loader replaces `$ORIGIN`, `$LIB` and `$PLATFORM` (also written `${ORIGIN}` and so
/// on) in the name of a needed library and in the file name `dlopen` is given: a path
/// that contains one of them names another file to it. A longer word that begins like a
/// token (`$LIBS`) is not one.
#[must_use]
pub fn loader_token(name: &[u8]) -> Option<&'static str> {
    const TOKENS: [&str; 3] = ["ORIGIN", "LIB", "PLATFORM"];
    for at in (0..name.len()).filter(|&at| name[at] == b'$') {
        let rest = &name[at + 1..];
        let (rest, curly) = match rest.strip_prefix(b"{") {
            Some(inside) => (inside, true),
            None => (rest, false),
        };
        for token in TOKENS {
            let Some(after) = rest.strip_prefix(token.as_bytes()) else {
                continue;
            };
            let next = after.first().copied();
            let ends_here = if curly {
                next == Some(b'}')
            } else {
                !next.is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_')
            };
            if ends_here {
                return Some(token);
            }
        }
    }
    None
}

/// Write the companion's C source to `src_path`, compile it to `lib_path`, and remove the
/// source again.
fn compile(spec: &HookPreloadSpec, src_path: &Path, lib_path: &Path, is_macho: bool) -> Result<()> {
    // Handler names are pasted into C source; refuse anything that is not an identifier.
    for (name, _) in &spec.handlers {
        if !is_c_identifier(name) {
            bail!(
                "hook handler name {name:?} is not a C identifier \
                 ([A-Za-z_][A-Za-z0-9_]*)"
            );
        }
    }

    let source = generate_source(spec);
    std::fs::write(src_path, &source)
        .with_context(|| format!("failed to write {}", src_path.display()))?;
    let _remove_source = RemoveOnDrop(src_path);

    let compilers = ["cc", "gcc", "clang"];
    let mut errors = Vec::new();
    let args = compiler_args(is_macho, lib_path, src_path);

    for compiler in &compilers {
        match std::process::Command::new(compiler).args(&args).output() {
            Ok(output) if output.status.success() => return Ok(()),
            Ok(output) => errors.push(format!(
                "{compiler}: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            )),
            Err(e) => errors.push(format!("{compiler}: {e}")),
        }
    }

    bail!(
        "failed to compile hook companion preload library:\n  {}",
        errors.join("\n  "),
    );
}

/// Compute the path for the hook preload library.
pub fn hook_preload_lib_path(output_path: &Path, is_macho: bool) -> PathBuf {
    let mut name = output_path.file_name().unwrap_or_default().to_os_string();
    if is_macho {
        name.push(".hook_preload.dylib");
    } else {
        name.push(".hook_preload.so");
    }
    output_path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(handlers: &[(&str, u64)], is_pie: bool, is_macho: bool) -> HookPreloadSpec {
        HookPreloadSpec {
            library_path: "/opt/hooks/libhook.so".to_string(),
            handlers: handlers.iter().map(|(n, v)| (n.to_string(), *v)).collect(),
            toggle_vas: vec![(0, 0x22100)],
            is_pie,
            is_macho,
            identity: None,
        }
    }

    #[test]
    fn the_tokens_of_the_loader_are_found_in_a_path() {
        for (path, token) in [
            ("/work/out.hook_preload.so", None),
            ("/work/$LIB/out.hook_preload.so", Some("LIB")),
            ("/work/a$LIB/out.hook_preload.so", Some("LIB")),
            ("/work/${LIB}x/out.so", Some("LIB")),
            ("/work/$ORIGIN", Some("ORIGIN")),
            ("/$PLATFORM-builds/out.so", Some("PLATFORM")),
            ("/work/${ORIGIN}/out.so", Some("ORIGIN")),
            // Not tokens: a longer word, a brace that does not close, another word, no word.
            ("/work/$LIBS/out.so", None),
            ("/work/$LIB_64/out.so", None),
            ("/work/${LIB/out.so", None),
            ("/work/${LIBS}/out.so", None),
            ("/work/$HOME/out.so", None),
            ("/work/price$/out.so", None),
            ("/work/$$/out.so", None),
            // The second of two decides.
            ("/work/$LIBS/$ORIGIN.so", Some("ORIGIN")),
        ] {
            assert_eq!(loader_token(path.as_bytes()), token, "{path}");
        }
    }

    #[test]
    fn test_hook_preload_lib_path() {
        let p = hook_preload_lib_path(Path::new("/tmp/foo.rewritten"), false);
        assert_eq!(p, PathBuf::from("/tmp/foo.rewritten.hook_preload.so"));
    }

    #[test]
    fn test_hook_preload_lib_path_macho() {
        let p = hook_preload_lib_path(Path::new("/tmp/foo.rewritten"), true);
        assert_eq!(p, PathBuf::from("/tmp/foo.rewritten.hook_preload.dylib"));
    }

    #[test]
    fn test_generate_source_non_pie() {
        let spec = HookPreloadSpec {
            library_path: "./my_hooks.so".to_string(),
            handlers: vec![
                ("my_pre_hook".to_string(), 0x600100),
                ("my_replace".to_string(), 0x600108),
            ],
            toggle_vas: vec![(0, 0x600200), (1, 0x600201)],
            is_pie: false,
            is_macho: false,
            identity: None,
        };
        let src = generate_source(&spec);
        assert!(src.contains("dlopen(\"./my_hooks.so\""));
        assert!(src.contains("dlsym(lib, \"my_pre_hook\")"));
        assert!(src.contains("dlsym(lib, \"my_replace\")"));
        assert!(src.contains("0x600100"));
        assert!(src.contains("0x600108"));
    }

    #[test]
    fn test_generate_source_pie() {
        let src = generate_source(&spec(&[("handler_a", 0x22000)], true, false));
        assert!(src.contains("dl_iterate_phdr"));
        assert!(src.contains("f.base[k] + 0x22000"));
    }

    /// Two rewritten objects in one process have their new segments at similar addresses:
    /// the companion takes the one that holds the identity word it was built for, and
    /// looks at every object, since the same file can be loaded twice.
    #[test]
    fn the_companion_looks_for_the_identity_of_its_object() {
        let mut with = spec(&[("handler_a", 0x22000)], true, false);
        with.identity = Some((0x22008, 0xfeed_f00d_1234_5678));
        let src = generate_source(&with);
        assert!(
            src.contains(
                "*(const uint64_t *)(info->dlpi_addr + 0x22008ULL) == 0xfeedf00d12345678ULL"
            ),
            "{src}"
        );
        // The word is read only where the file has it.
        assert!(
            src.contains("0x22008ULL - ph->p_vaddr + 8 <= ph->p_filesz"),
            "{src}"
        );
        let callback = &src[src.find("truant_find_cb").unwrap()..src.find("constructor").unwrap()];
        assert!(
            !callback.contains("return 1"),
            "the search stops early:\n{callback}"
        );

        let without = generate_source(&spec(&[("handler_a", 0x22000)], true, false));
        assert!(
            !without.contains("uint64_t *)(info->dlpi_addr"),
            "{without}"
        );
    }

    /// The load base comes from the object that carries truant's marker, for a PIE
    /// executable, a non-PIE one and a shared object alike, and a process without that
    /// object is left alone.
    #[test]
    fn test_generate_source_finds_the_rewritten_object() {
        for is_pie in [false, true] {
            let src = generate_source(&spec(&[("handler_a", 0x22000)], is_pie, false));
            let marker = format!("{:x}ULL", crate::elf::TRUANT_SEGMENT_PADDR);
            assert!(src.contains(&marker), "marker {marker} missing:\n{src}");
            assert!(src.contains("if (!f.found)"), "{src}");
            // The gate comes before anything is loaded or written.
            let gate = src.find("if (!f.found)").unwrap();
            assert!(gate < src.find("dlopen(").unwrap());
            assert!(gate < src.find("*(void **)").unwrap());
        }
    }

    /// `static` is not allowed on a nested function: the helper is at file scope.
    #[test]
    fn test_generate_source_has_no_nested_functions() {
        for macho in [false, true] {
            let src = generate_source(&spec(&[("handler_a", 0x22000)], true, macho));
            let mut depth = 0i32;
            for line in src.lines() {
                if depth > 0 && line.trim_start().starts_with("static ") && line.contains('(') {
                    panic!("nested function definition: {line}");
                }
                depth += line.matches('{').count() as i32 - line.matches('}').count() as i32;
            }
        }
    }

    #[test]
    fn test_generate_source_pie_macho() {
        let src = generate_source(&spec(&[("handler_a", 0x22000)], true, true));
        assert!(src.contains("_dyld_get_image_vmaddr_slide"));
        assert!(src.contains("__TR_COV"));
        assert!(!src.contains("dl_iterate_phdr"));
        assert!(src.contains("base + 0x22000"));
        // The image is found by its truant segment, like the ELF object by its marker.
        assert!(src.contains("truant_find_image"));
        // Must use mach_vm_remap alias technique on macOS
        assert!(
            src.contains("write_via_remap"),
            "macOS source must use write_via_remap()"
        );
        assert!(
            src.contains("mach_vm_remap"),
            "macOS source must use mach_vm_remap"
        );
        assert!(
            src.contains("mach/mach_vm.h"),
            "macOS source must include mach/mach_vm.h"
        );
    }

    /// Two hooks may use the same handler: each gets its own pointer variable (they used
    /// to be named after the handler, so the second one was a redefinition).
    #[test]
    fn test_generate_source_numbers_pointer_variables() {
        for macho in [false, true] {
            let src = generate_source(&spec(&[("h", 0x22000), ("h", 0x22008)], true, macho));
            assert!(
                src.contains("void *hook_ptr_0 = dlsym(lib, \"h\");"),
                "{src}"
            );
            assert!(
                src.contains("void *hook_ptr_1 = dlsym(lib, \"h\");"),
                "{src}"
            );
            assert_eq!(src.matches("void *h_ptr").count(), 0);
        }
    }

    #[test]
    fn test_generate_source_escapes_the_library_path() {
        let mut s = spec(&[("h", 0x22000)], true, false);
        s.library_path = "/tmp/a\"b\\c\nd?e.so".to_string();
        let src = generate_source(&s);
        assert!(
            src.contains(r#"dlopen("/tmp/a\"b\\c\nd\?e.so", RTLD_NOW)"#),
            "{src}"
        );
    }

    /// The generated C compiles (syntax only), for both the PIE-style and the fixed-address
    /// executable and with duplicate handlers. It is the companion of an ELF file and uses
    /// what the C library of Linux has (`link.h`, `dl_iterate_phdr`): the C compiler of
    /// another system has no business with it.
    #[cfg(target_os = "linux")]
    #[test]
    fn test_generated_source_is_valid_c() {
        use std::io::Write;
        let have_cc = std::process::Command::new("cc")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !have_cc {
            eprintln!("SKIP: no C compiler");
            return;
        }
        for is_pie in [false, true] {
            let src = generate_source(&spec(
                &[("h", 0x22000), ("h", 0x22008), ("g", 0x22010)],
                is_pie,
                false,
            ));
            let mut child = std::process::Command::new("cc")
                .args(["-fsyntax-only", "-Wall", "-Werror", "-x", "c", "-"])
                .stdin(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .expect("spawn cc");
            child
                .stdin
                .take()
                .unwrap()
                .write_all(src.as_bytes())
                .unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(
                out.status.success(),
                "generated C does not compile (is_pie={is_pie}):\n{}\n{src}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn test_c_identifier_check() {
        for ok in ["h", "_h", "my_handler", "a1", "_Z3foov", "H_2"] {
            assert!(is_c_identifier(ok), "{ok}");
        }
        for bad in [
            "",
            "1a",
            "a-b",
            "a b",
            "a\"; system(\"id\"); //",
            "a.b",
            "é",
            "a\n",
        ] {
            assert!(!is_c_identifier(bad), "{bad:?}");
        }
    }

    #[test]
    fn test_generate_hook_preload_lib_rejects_odd_handler_names() {
        let s = spec(&[("a\"; system(\"id\"); //", 0x22000)], true, false);
        let err = generate_hook_preload_lib(Path::new("/nonexistent/out"), &s, false)
            .expect_err("odd handler name must be refused before anything is written");
        assert!(err.to_string().contains("not a C identifier"), "{err}");
    }

    #[test]
    fn test_elf_is_pie() {
        assert!(elf_is_pie(goblin::elf::header::ET_DYN));
        assert!(!elf_is_pie(goblin::elf::header::ET_EXEC));
    }

    #[test]
    fn test_compiler_args_put_ldl_after_the_source() {
        for macho in [false, true] {
            let args = compiler_args(macho, Path::new("/o/lib.so"), Path::new("/o/lib.c"));
            let pos = |what: &str| args.iter().position(|a| a == what).unwrap();
            assert!(pos("-ldl") > pos("/o/lib.c"), "{args:?}");
            assert_eq!(args[pos("-o") + 1], "/o/lib.so");
        }
    }

    #[test]
    fn test_build_preload_spec_no_library_hooks() {
        let hooks = vec![ResolvedHook {
            target_va: 0x401000,
            file_offset: 0x1000,
            displaced_bytes: vec![0x90; 5],
            displaced_len: 5,
            mode: crate::hooks::HookMode::Pre,
            source: HookSource::Shellcode(vec![0xC3]),
            condition: None,
            toggle_index: 0,
            initial_enabled: true,
            return_slot_index: None,
        }];
        assert!(
            build_preload_spec(
                &hooks,
                Path::new("./lib.so"),
                0x500000,
                0x500100,
                false,
                false,
                None
            )
            .is_none()
        );
    }

    #[test]
    fn test_build_preload_spec_with_library_hooks() {
        let hooks = vec![ResolvedHook {
            target_va: 0x401000,
            file_offset: 0x1000,
            displaced_bytes: vec![0x90; 5],
            displaced_len: 5,
            mode: crate::hooks::HookMode::Pre,
            source: HookSource::LibrarySymbol {
                name: "my_hook".to_string(),
                data_slot_index: 0,
            },
            condition: None,
            toggle_index: 0,
            initial_enabled: true,
            return_slot_index: None,
        }];
        let spec = build_preload_spec(
            &hooks,
            Path::new("./lib.so"),
            0x500000,
            0x500100,
            false,
            false,
            Some((0x500008, 0x1234)),
        );
        assert!(spec.is_some());
        let spec = spec.expect("hook library spec should be Some");
        assert_eq!(spec.handlers.len(), 1);
        assert_eq!(spec.handlers[0].0, "my_hook");
        assert_eq!(spec.handlers[0].1, 0x500000);
        // The library path is absolute: the program is started from any directory.
        assert!(
            Path::new(&spec.library_path).is_absolute(),
            "{}",
            spec.library_path
        );
        assert!(spec.library_path.ends_with("lib.so"));
    }
}
