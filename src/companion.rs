//! A companion library waits under another name until the rewritten file is in place.
//!
//! The libraries that a rewrite builds next to its output are the heap sanitiser, the
//! sidecar sanitiser, the companion of hooks with handlers from a library, and for a
//! Windows program the DLL of the heap sanitiser. Each is built before the output is put
//! in place, and takes its name behind it: see [`PendingCompanion`].

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// The C compilers tried for a companion library, in order.
const C_COMPILERS: [&str; 3] = ["cc", "gcc", "clang"];

/// A companion library that is built and waits, under another name, to take its place.
///
/// A rewrite that fails has to leave a previous output, with its companions, as it was;
/// and an ELF file that names its companion cannot be loaded without it. So a companion
/// is built before the rewritten file is put in place, in a directory of its own next to
/// where it is going to be, and [`put_in_place`](Self::put_in_place) renames it. Its
/// source is written into that directory as well: nothing is written under a name next
/// to the output that a file of the user's could have. Dropped before it is put in place,
/// it leaves nothing behind.
pub struct PendingCompanion {
    /// Holds the source and the built library; removed, with whatever is left in it, when
    /// this is dropped.
    dir: tempfile::TempDir,
    built: PathBuf,
    path: PathBuf,
    /// What the library is, as the messages name it: "heap san preload library".
    what: &'static str,
}

impl PendingCompanion {
    /// A place to build the library that is going to be at `path`.
    pub(crate) fn begin(what: &'static str, path: &Path) -> Result<Self> {
        let name = path
            .file_name()
            .with_context(|| format!("{} does not name a file", path.display()))?;
        let parent = path
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let dir = tempfile::Builder::new()
            .prefix(".truant-")
            .tempdir_in(parent)
            .with_context(|| format!("failed to create a directory in {}", parent.display()))?;
        // Under the name it is going to have: a linker for Windows names a DLL after its
        // file, and the import of the rewritten program goes by that name.
        let built = dir.path().join(name);
        Ok(Self {
            dir,
            built,
            path: path.to_path_buf(),
            what,
        })
    }

    /// Where the source of the library is written.
    pub(crate) fn source(&self) -> PathBuf {
        self.dir.path().join("companion.c")
    }

    /// Where the compiler has to put the library.
    #[cfg(any(feature = "coverage", test))]
    pub(crate) fn built(&self) -> &Path {
        &self.built
    }

    /// Where the library is going to be.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// What the library is, as the messages name it.
    #[cfg(feature = "coverage")]
    pub(crate) fn what(&self) -> &'static str {
        self.what
    }

    /// Compile `source` into the library with the first of `cc`, `gcc` and `clang` that
    /// works: a shared object, or a dynamic library for macOS when `is_macho`. When no
    /// compiler works the error says what every one of them reported, so that a compiler
    /// that is not installed can be told apart from a source that does not compile.
    pub(crate) fn compile(&self, source: &str, is_macho: bool) -> Result<()> {
        let src_path = self.source();
        std::fs::write(&src_path, source)
            .with_context(|| format!("failed to write {}", src_path.display()))?;
        let args = compiler_args(is_macho, &self.built, &self.path, &src_path);

        let mut failures = Vec::new();
        for compiler in C_COMPILERS {
            match std::process::Command::new(compiler).args(&args).output() {
                Ok(output) if output.status.success() => return Ok(()),
                Ok(output) => {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    let said = if stderr.trim().is_empty() {
                        format!("exited with {}", output.status)
                    } else {
                        // Keep a multi-line diagnostic readable under the compiler's name.
                        stderr.trim_end().replace('\n', "\n    ")
                    };
                    failures.push(format!("{compiler}: {said}"));
                }
                Err(e) => failures.push(format!("{compiler}: {e}")),
            }
        }
        bail!(
            "failed to compile the {}; no C compiler worked:\n  {}",
            self.what,
            failures.join("\n  ")
        );
    }

    /// Give the library its name; a library that had it is replaced in one step.
    pub fn put_in_place(self) -> Result<PathBuf> {
        std::fs::rename(&self.built, &self.path).with_context(|| {
            format!(
                "failed to put the {} in place at {}",
                self.what,
                self.path.display()
            )
        })?;
        tracing::info!(
            "compiled the {} {} ({} bytes)",
            self.what,
            self.path.display(),
            std::fs::metadata(&self.path).map(|m| m.len()).unwrap_or(0),
        );
        drop(self.dir);
        Ok(self.path)
    }
}

/// The compiler arguments that turn `source` into a companion library at `built` that is
/// going to be at `path`.
///
/// A dynamic library for macOS records where it is installed, and by default that is
/// where the linker wrote it: it is told the place the library is going to have.
///
/// `-ldl` comes after the source: with `--as-needed`, which many toolchains default to,
/// a library named before the objects that use it is dropped and `dlopen` stays
/// undefined (on glibc before 2.34, where `dlopen` and `dlsym` are in libdl).
fn compiler_args(is_macho: bool, built: &Path, path: &Path, source: &Path) -> Vec<OsString> {
    let mut args: Vec<OsString> = if is_macho {
        vec![
            "-dynamiclib".into(),
            "-O2".into(),
            "-install_name".into(),
            path.into(),
        ]
    } else {
        vec!["-shared".into(), "-fPIC".into(), "-O2".into()]
    };
    args.push("-o".into());
    args.push(built.into());
    args.push(source.into());
    args.push("-ldl".into());
    args
}

/// `path` made absolute against the current directory (symbolic links are left alone).
///
/// The generated libraries are used through `LD_PRELOAD` / `DYLD_INSERT_LIBRARIES`, and the
/// loader looks a bare file name up in the library path and a relative directory in the
/// working directory, so a path that is only right from one directory is a trap for the
/// user who copies the hint truant prints.
#[cfg(feature = "coverage")]
pub(crate) fn absolute_path(path: &Path) -> Result<PathBuf> {
    std::path::absolute(path).with_context(|| format!("cannot make {} absolute", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entries(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// A library that is given up before it is put in place leaves nothing: not itself,
    /// not its source, not the directory it was built in. What stood at its place stays.
    #[test]
    fn a_companion_that_is_given_up_leaves_what_was_there() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out.heap_san.so");
        std::fs::write(&path, b"the library of the output before").unwrap();
        std::fs::write(dir.path().join("out.heap_san.c"), b"a file of the user's").unwrap();
        let before = entries(dir.path());

        let pending = PendingCompanion::begin("library of a test", &path).unwrap();
        std::fs::write(pending.source(), b"int x;").unwrap();
        std::fs::write(pending.built(), b"a new library").unwrap();
        assert_eq!(pending.path(), path);
        assert_eq!(
            entries(dir.path()).len(),
            before.len() + 1,
            "its own directory"
        );
        drop(pending);

        assert_eq!(entries(dir.path()), before);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"the library of the output before"
        );
        assert_eq!(
            std::fs::read(dir.path().join("out.heap_san.c")).unwrap(),
            b"a file of the user's"
        );
    }

    /// Put in place, the library has its name and nothing else is left.
    #[test]
    fn a_companion_that_is_put_in_place_takes_the_name() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out.heap_san.so");
        std::fs::write(&path, b"the library of the output before").unwrap();

        let pending = PendingCompanion::begin("library of a test", &path).unwrap();
        // (It waits under the name it is going to have.)
        assert_eq!(pending.built().file_name(), path.file_name());
        assert_ne!(pending.built(), path);
        std::fs::write(pending.source(), b"int x;").unwrap();
        std::fs::write(pending.built(), b"a new library").unwrap();
        assert_eq!(pending.put_in_place().unwrap(), path);

        assert_eq!(entries(dir.path()), ["out.heap_san.so"]);
        assert_eq!(std::fs::read(&path).unwrap(), b"a new library");
    }

    /// A library that could not be built is not put in place, and the error names it.
    #[test]
    fn a_companion_that_was_not_built_is_not_put_in_place() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out.heap_san.so");
        let pending = PendingCompanion::begin("library of a test", &path).unwrap();
        let err = pending.put_in_place().expect_err("nothing was built");
        assert!(format!("{err:#}").contains("library of a test"), "{err:#}");
        assert_eq!(entries(dir.path()), Vec::<String>::new());
    }

    /// A dynamic library for macOS is told the place it is going to have, not the one it
    /// is built at; the libraries that the source needs come behind it.
    #[test]
    fn the_compiler_is_told_where_the_library_is_going_to_be() {
        let (built, path, source) = (
            Path::new("/d/.truant-x/out.dylib"),
            Path::new("/d/out.dylib"),
            Path::new("/d/.truant-x/companion.c"),
        );
        let text = |args: Vec<OsString>| {
            args.iter()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join(" ")
        };
        assert_eq!(
            text(compiler_args(true, built, path, source)),
            "-dynamiclib -O2 -install_name /d/out.dylib -o /d/.truant-x/out.dylib \
             /d/.truant-x/companion.c -ldl"
        );
        assert_eq!(
            text(compiler_args(false, built, path, source)),
            "-shared -fPIC -O2 -o /d/.truant-x/out.dylib /d/.truant-x/companion.c -ldl"
        );
    }
}
