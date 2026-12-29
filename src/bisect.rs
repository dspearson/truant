//! Which coverage patch does a program not survive?
//!
//! A program that works, and whose rewritten copy does not, was broken by something the
//! rewrite did. [`search`] finds out whether that is one of the coverage patches, and which:
//! it has the file rewritten with ever fewer of its blocks patched (a [`PatchFilter`] for
//! every [`Trial`]) and is told each time whether the result fails.
//!
//! The search goes by the blocks of the plan in address order. It looks for the shortest
//! run of blocks from the first one on with which the program fails, then for the latest
//! start of a run that ends there and still fails. What is left is one block in most cases.
//! When it is more, the program fails only with several patches at once, and the search
//! says which of them it knows.
//!
//! Four things are checked besides. A program that fails with a single block patched,
//! whichever of three unrelated blocks it is (of a plan that has more than those three),
//! does not fail because of a patch. A program that still fails when everything but the
//! blocks found is patched has more than one patch that it does not survive. Two blocks
//! are named only when each of them alone has been tried once more and found to work.
//! And the blocks found are tried a second time at the end: a test that fails and then
//! passes on the same file cannot be searched with.

use std::collections::HashMap;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::{CpuArchitecture, PatchFilter, PlannedPatch};

/// One rewrite that the search wants tried.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trial {
    /// Which blocks are patched in it. It never lets through what the caller's own filter
    /// leaves out, and for the trial with every block it is the caller's filter itself.
    pub filter: PatchFilter,
    /// How many blocks of the plan that is.
    pub blocks: usize,
    /// The same in words, for a line of progress: "734 blocks from 0x401000 to 0x40d2a0".
    pub what: String,
}

/// The patches that a search ends with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Culprit {
    /// The program fails with this one block patched and nothing else.
    One(u64),
    /// It fails with these two blocks patched and nothing else, and works with only the
    /// second of them.
    Two(u64, u64),
    /// It fails with every block from `first` to `last` patched (`count` blocks) and
    /// nothing else. It works when the first or the last of them is left out, and the two
    /// alone are not enough.
    Run { first: u64, last: u64, count: usize },
}

/// What a search found out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finding {
    /// The program works with every block patched: there is nothing to look for.
    NothingFails,
    /// The program fails with a single block patched, and that for each of the blocks at
    /// these addresses, which have nothing to do with one another. It is no particular
    /// patch that it does not survive.
    AnyPatch(Vec<u64>),
    /// The program failed with these blocks patched and worked when the same was tried
    /// again: the test does not give one answer.
    Unsteady(Culprit),
    /// The search came to these two blocks as a pair that the program fails with only
    /// together, and with the one at `alone` patched and nothing else it fails after all:
    /// an answer that the search went by was not the one the test gives now.
    NotAPair { culprit: Culprit, alone: u64 },
    /// The program fails with these blocks patched and nothing else.
    Found {
        culprit: Culprit,
        /// Whether it works with every block patched but these. `None` when there is no
        /// other block.
        rest_works: Option<bool>,
    },
}

/// Find the coverage patch that makes a program fail.
///
/// `blocks` are the addresses of the patches of the plan under the filter `base`, in
/// ascending order ([`crate::RewriteResult::patch_plan`]). `fails` has the file rewritten
/// with the filter of the trial and says whether the result fails. The first trial is the
/// one with every block. With no block patched the program is taken to work: the caller
/// has seen the original pass.
pub fn search<E>(
    blocks: &[u64],
    base: &PatchFilter,
    fails: impl FnMut(&Trial) -> Result<bool, E>,
) -> Result<Finding, E> {
    let count = blocks.len();
    let mut asked = Asked {
        blocks,
        base,
        fails,
        known: HashMap::new(),
    };
    if count == 0 || !asked.run(0, count)? {
        return Ok(Finding::NothingFails);
    }

    // One patch far from the others: a program that fails with any of them fails with
    // what every rewrite does, or because its file is not the one it was. That is said
    // of a plan with more blocks than the three that are tried: when they are all there
    // is, each of them may as well be a patch that the program does not survive.
    let apart = [count - 1, 0, count / 2];
    if count > apart.len() {
        let mut failing = Vec::new();
        for &block in &apart {
            if !asked.run(block, block + 1)? {
                break;
            }
            failing.push(blocks[block]);
        }
        if failing.len() == apart.len() {
            failing.sort_unstable();
            return Ok(Finding::AnyPatch(failing));
        }
    }

    // The shortest run of blocks from the first one on with which the program fails.
    let (mut works, mut broken) = (0, count);
    while broken - works > 1 {
        let middle = works + (broken - works) / 2;
        if asked.run(0, middle)? {
            broken = middle;
        } else {
            works = middle;
        }
    }
    let end = broken;
    // The latest start of a run that ends there and still fails.
    let (mut start, mut fine) = (0, end);
    while fine - start > 1 {
        let middle = start + (fine - start) / 2;
        if asked.run(middle, end)? {
            start = middle;
        } else {
            fine = middle;
        }
    }

    let (first, last) = (blocks[start], blocks[end - 1]);
    let culprit = match end - start {
        1 => Culprit::One(first),
        2 => Culprit::Two(first, last),
        // Are the two ends enough, or does something between them belong to it?
        _ if asked.two(start, end - 1)? => Culprit::Two(first, last),
        between => Culprit::Run {
            first,
            last,
            count: between,
        },
    };
    let named = match culprit {
        Culprit::One(_) => 1,
        Culprit::Two(..) => 2,
        Culprit::Run { count, .. } => count,
    };
    let rest_works = if named < count {
        Some(!asked.all_but(&culprit)?)
    } else {
        None
    };
    // Two blocks are named when neither is enough alone. The search has not asked that of
    // each (of the first never), and it came to them by answers that were given once: a
    // test that passed by chance names an innocent block beside the one that matters. So
    // each is tried alone now, whatever is known about it.
    if let Culprit::Two(..) = culprit {
        for block in [start, end - 1] {
            if asked.alone_again(block)? {
                return Ok(Finding::NotAPair {
                    culprit,
                    alone: blocks[block],
                });
            }
        }
    }
    // Once more, and last, so that the file the caller is left with is the one with these
    // patches and nothing else.
    if !asked.again(&culprit, start, end)? {
        return Ok(Finding::Unsteady(culprit));
    }
    Ok(Finding::Found {
        culprit,
        rest_works,
    })
}

/// The blocks of the plan, the caller's filter, and what has been tried.
struct Asked<'a, F> {
    blocks: &'a [u64],
    base: &'a PatchFilter,
    fails: F,
    known: HashMap<PatchFilter, bool>,
}

impl<E, F: FnMut(&Trial) -> Result<bool, E>> Asked<'_, F> {
    /// Does the program fail with the blocks `from..to` of the plan patched?
    fn run(&mut self, from: usize, to: usize) -> Result<bool, E> {
        let trial = self.run_of(from, to);
        self.ask(trial)
    }

    fn run_of(&self, from: usize, to: usize) -> Trial {
        let (first, last) = (self.blocks[from], self.blocks[to - 1]);
        if from == 0 && to == self.blocks.len() {
            return Trial {
                filter: self.base.clone(),
                blocks: to,
                what: format!("all {to} blocks"),
            };
        }
        // One range from the first of them to the last, cut down to what the caller's
        // filter lets through. (A range for every block would make a filter that takes
        // a time for every block which grows with their number.)
        let (start, end) = (first, last.saturating_add(1));
        let only = if self.base.only.is_empty() {
            vec![(start, end)]
        } else {
            self.base
                .only
                .iter()
                .map(|&(from, to)| (from.max(start), to.min(end)))
                .filter(|&(from, to)| from < to)
                .collect()
        };
        debug_assert!(!only.is_empty(), "the blocks of the plan pass the filter");
        Trial {
            filter: PatchFilter {
                only,
                exclude: self.base.exclude.clone(),
            },
            blocks: to - from,
            what: if to - from == 1 {
                format!("the block at {first:#x}")
            } else {
                format!("{} blocks from {first:#x} to {last:#x}", to - from)
            },
        }
    }

    fn two_of(&self, one: usize, other: usize) -> Trial {
        let (one, other) = (self.blocks[one], self.blocks[other]);
        Trial {
            filter: PatchFilter {
                only: vec![
                    (one, one.saturating_add(1)),
                    (other, other.saturating_add(1)),
                ],
                exclude: self.base.exclude.clone(),
            },
            blocks: 2,
            what: format!("the blocks at {one:#x} and {other:#x}"),
        }
    }

    /// Does it fail with these two blocks patched and nothing else?
    fn two(&mut self, one: usize, other: usize) -> Result<bool, E> {
        let trial = self.two_of(one, other);
        self.ask(trial)
    }

    /// Does it fail with every block patched but those of `culprit`?
    fn all_but(&mut self, culprit: &Culprit) -> Result<bool, E> {
        let (left_out, what) = match *culprit {
            Culprit::One(va) => (
                vec![(va, va.saturating_add(1))],
                format!("every block but the one at {va:#x}"),
            ),
            Culprit::Two(one, other) => (
                vec![
                    (one, one.saturating_add(1)),
                    (other, other.saturating_add(1)),
                ],
                format!("every block but those at {one:#x} and {other:#x}"),
            ),
            Culprit::Run { first, last, count } => (
                vec![(first, last.saturating_add(1))],
                format!("every block but the {count} from {first:#x} to {last:#x}"),
            ),
        };
        let blocks = self.blocks.len()
            - match *culprit {
                Culprit::One(_) => 1,
                Culprit::Two(..) => 2,
                Culprit::Run { count, .. } => count,
            };
        let mut exclude = self.base.exclude.clone();
        exclude.extend(left_out);
        self.ask(Trial {
            filter: PatchFilter {
                only: self.base.only.clone(),
                exclude,
            },
            blocks,
            what,
        })
    }

    /// The blocks of `culprit` (the blocks `start..end` of the plan, or the two ends of
    /// them) once more, whatever is known about them.
    fn again(&mut self, culprit: &Culprit, start: usize, end: usize) -> Result<bool, E> {
        let mut trial = match culprit {
            Culprit::Two(..) => self.two_of(start, end - 1),
            Culprit::One(_) | Culprit::Run { .. } => self.run_of(start, end),
        };
        trial.what.push_str(", once more");
        (self.fails)(&trial)
    }

    /// One block of the plan alone, once more, whatever is known about it.
    fn alone_again(&mut self, block: usize) -> Result<bool, E> {
        let va = self.blocks[block];
        let trial = Trial {
            filter: PatchFilter {
                only: vec![(va, va.saturating_add(1))],
                exclude: self.base.exclude.clone(),
            },
            blocks: 1,
            what: format!("the block at {va:#x} alone, once more"),
        };
        (self.fails)(&trial)
    }

    fn ask(&mut self, trial: Trial) -> Result<bool, E> {
        if let Some(&failed) = self.known.get(&trial.filter) {
            return Ok(failed);
        }
        let failed = (self.fails)(&trial)?;
        self.known.insert(trial.filter, failed);
        Ok(failed)
    }
}

/// The shell that runs the test line of a search, as it is named to the user.
pub const TEST_SHELL: &str = if cfg!(windows) { "cmd /S /C" } else { "sh -c" };

/// The command that runs the test line `command` of a search on the program at `file`:
/// the shell with the line, the path of the program in `TRUANT_REWRITTEN`, and nothing to
/// read.
///
/// On Windows the shell is `cmd`, which reads its command line itself. An argument is
/// handed to a program with a backslash in front of every quote in it, which a program
/// written in C takes off again and `cmd` does not: a line with a quote in it would not
/// reach `cmd` as it was written. So the line is put on the command line as it is,
/// between one pair of quotes, and `/S` has `cmd` take off exactly that pair.
pub fn test_command(command: &str, file: &Path) -> Command {
    #[cfg(windows)]
    let mut test = {
        use std::os::windows::process::CommandExt;
        let mut test = Command::new("cmd");
        test.args(["/S", "/C"]).raw_arg(format!("\"{command}\""));
        test
    };
    #[cfg(not(windows))]
    let mut test = {
        let mut test = Command::new("sh");
        test.arg("-c").arg(command);
        test
    };
    test.env("TRUANT_REWRITTEN", file).stdin(Stdio::null());
    test
}

/// The bytes of the original program that `patch` replaces, and the instructions they
/// are: one line with the address and the bytes, and one line for every instruction.
/// `image` is the input file.
pub fn original_code(image: &[u8], architecture: CpuArchitecture, patch: &PlannedPatch) -> String {
    let bytes = usize::try_from(patch.file_offset)
        .ok()
        .and_then(|start| image.get(start..start.checked_add(patch.len)?));
    let Some(bytes) = bytes else {
        return format!(
            "  {:#x}: {} bytes that are not in the file\n",
            patch.va, patch.len
        );
    };
    let hex: Vec<String> = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    let mut text = format!("  {:#x}: {}\n", patch.va, hex.join(" "));
    for (va, instruction) in instructions(bytes, architecture, patch.va) {
        text.push_str(&format!("      {va:#x}  {instruction}\n"));
    }
    text
}

/// The instructions in `bytes`, which lie at `va`, as text.
fn instructions(bytes: &[u8], architecture: CpuArchitecture, va: u64) -> Vec<(u64, String)> {
    match architecture {
        CpuArchitecture::X86 | CpuArchitecture::X86_64 => {
            use iced_x86::{Decoder, DecoderOptions, Formatter, IntelFormatter};
            let bitness = if architecture == CpuArchitecture::X86 {
                32
            } else {
                64
            };
            let mut formatter = IntelFormatter::new();
            let options = formatter.options_mut();
            options.set_first_operand_char_index(8);
            options.set_space_after_operand_separator(true);
            options.set_rip_relative_addresses(true);
            options.set_hex_prefix("0x");
            options.set_hex_suffix("");
            options.set_uppercase_hex(false);
            Decoder::with_ip(bitness, bytes, va, DecoderOptions::NONE)
                .into_iter()
                .map(|instruction| {
                    let mut text = String::new();
                    if instruction.is_invalid() {
                        text.push_str("(no instruction)");
                    } else {
                        formatter.format(&instruction, &mut text);
                    }
                    (instruction.ip(), text)
                })
                .collect()
        }
        CpuArchitecture::AArch64 => aarch64_instructions(bytes, va),
    }
}

#[cfg(feature = "aarch64")]
fn aarch64_instructions(bytes: &[u8], va: u64) -> Vec<(u64, String)> {
    use capstone::prelude::*;
    let Ok(capstone) = Capstone::new()
        .arm64()
        .mode(arch::arm64::ArchMode::Arm)
        .build()
    else {
        return Vec::new();
    };
    let Ok(decoded) = capstone.disasm_all(bytes, va) else {
        return Vec::new();
    };
    decoded
        .iter()
        .map(|instruction| {
            let text = format!(
                "{:<8}{}",
                instruction.mnemonic().unwrap_or("?"),
                instruction.op_str().unwrap_or("")
            );
            (instruction.address(), text.trim_end().to_string())
        })
        .collect()
}

#[cfg(not(feature = "aarch64"))]
fn aarch64_instructions(_bytes: &[u8], _va: u64) -> Vec<(u64, String)> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How the test line `command` ends on the program at `file`.
    fn status_of(command: &str, file: &Path) -> Option<i32> {
        test_command(command, file)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("the shell runs")
            .code()
    }

    #[cfg(unix)]
    #[test]
    fn a_test_line_is_run_by_the_shell_as_it_was_written() {
        let line = r#"test "$TRUANT_REWRITTEN" = "a program" || exit 7"#;
        assert_eq!(status_of(line, Path::new("a program")), Some(0));
        assert_eq!(status_of(line, Path::new("another")), Some(7));
    }

    /// `cmd` reads its command line itself. It knows nothing of the `\"` that stands for
    /// a quote in the command line of a program written in C, which is how an argument
    /// with a quote in it is handed to a program: a line with a quote in it reached `cmd`
    /// with a backslash in front of each, and what stood between the quotes was no path
    /// any more. A path with a space in it has to stand between quotes.
    #[cfg(windows)]
    #[test]
    fn a_test_line_is_run_by_the_shell_as_it_was_written() {
        // A program that is there, and that ends well when it is asked for its tests:
        // this one.
        let me = std::env::current_exe().expect("the program of the tests");
        assert_eq!(status_of(r#""%TRUANT_REWRITTEN%" --list"#, &me), Some(0));
        // The status of the line is the status of what it runs.
        assert_eq!(status_of(r#""%ComSpec%" /C exit 5"#, &me), Some(5));
        // And what stands between quotes is compared as it stands.
        let line = r#"if "%TRUANT_REWRITTEN%"=="a program" (exit /B 0) else (exit /B 7)"#;
        assert_eq!(status_of(line, Path::new("a program")), Some(0));
        assert_eq!(status_of(line, Path::new("another")), Some(7));
        // The line is read as one that is typed: a program at a path with a space in it
        // runs when the path stands between quotes, and is not found when it does not.
        // (Without `/S`, `cmd` keeps the quotes around a line that is nothing but the
        // name of a program, and runs it.)
        let shell = std::env::var_os("ComSpec").expect("ComSpec");
        let dir = tempfile::tempdir().expect("a directory");
        let spaced = dir.path().join("a shell.exe");
        std::fs::copy(&shell, &spaced).expect("a copy of the shell");
        let spaced = spaced.to_str().expect("a path in UTF-8");
        assert_eq!(status_of(&format!(r#""{spaced}" /C exit 5"#), &me), Some(5));
        assert_ne!(status_of(spaced, &me), Some(0));
    }

    /// A program with `blocks` that fails as `breaks` says of the blocks that are patched.
    /// Every trial is checked: its filter lets through blocks of the plan only, and as
    /// many as it says. `others` are blocks that the caller's filter leaves out.
    struct Program<'a> {
        blocks: &'a [u64],
        others: &'a [u64],
        breaks: &'a dyn Fn(&[u64]) -> bool,
        trials: Vec<Trial>,
    }

    impl Program<'_> {
        fn fails(&mut self, trial: &Trial) -> Result<bool, String> {
            let patched: Vec<u64> = self
                .blocks
                .iter()
                .copied()
                .filter(|&va| trial.filter.allows(va))
                .collect();
            assert_eq!(patched.len(), trial.blocks, "{}", trial.what);
            assert!(!patched.is_empty(), "{}", trial.what);
            for &other in self.others {
                assert!(
                    !trial.filter.allows(other),
                    "{}: {other:#x} is not in the plan",
                    trial.what
                );
            }
            self.trials.push(trial.clone());
            Ok((self.breaks)(&patched))
        }
    }

    fn find(blocks: &[u64], breaks: &dyn Fn(&[u64]) -> bool) -> (Finding, usize) {
        let mut program = Program {
            blocks,
            others: &[],
            breaks,
            trials: Vec::new(),
        };
        let finding = search(blocks, &PatchFilter::default(), |trial| {
            program.fails(trial)
        })
        .unwrap();
        (finding, program.trials.len())
    }

    fn plan(count: u64) -> Vec<u64> {
        (0..count).map(|block| 0x1000 + block * 7).collect()
    }

    /// The most trials a search over `count` blocks may take: every block and three single
    /// ones, two searches by halves, the two ends, the rest, each of two alone, and the
    /// blocks found again.
    fn at_most(count: usize) -> usize {
        let halvings = usize::BITS as usize - count.leading_zeros() as usize;
        4 + 2 * halvings + 5
    }

    #[test]
    fn one_patch_is_found_wherever_it_is() {
        for count in 1..=40u64 {
            let blocks = plan(count);
            for &bad in &blocks {
                let (finding, trials) = find(&blocks, &|patched| patched.contains(&bad));
                assert_eq!(
                    finding,
                    Finding::Found {
                        culprit: Culprit::One(bad),
                        rest_works: (count > 1).then_some(true),
                    },
                    "{count} blocks, {bad:#x}"
                );
                assert!(
                    trials <= at_most(blocks.len()),
                    "{count} blocks, {bad:#x}: {trials} trials"
                );
            }
        }
        // A plan of a million blocks is searched with a few dozen rewrites.
        let blocks = plan(1_000_000);
        let bad = blocks[654_321];
        let (finding, trials) = find(&blocks, &|patched| patched.binary_search(&bad).is_ok());
        assert!(
            matches!(finding, Finding::Found { culprit: Culprit::One(va), .. } if va == bad),
            "{finding:?}"
        );
        assert!(trials <= 50, "{trials} trials");
    }

    #[test]
    fn two_patches_that_break_it_only_together_are_both_named() {
        for count in 2..=24u64 {
            let blocks = plan(count);
            for (at, &one) in blocks.iter().enumerate() {
                for &other in &blocks[at + 1..] {
                    let (finding, _) = find(&blocks, &|patched| {
                        patched.contains(&one) && patched.contains(&other)
                    });
                    assert_eq!(
                        finding,
                        Finding::Found {
                            culprit: Culprit::Two(one, other),
                            rest_works: (count > 2).then_some(true),
                        },
                        "{count} blocks, {one:#x} and {other:#x}"
                    );
                }
            }
        }
    }

    #[test]
    fn more_than_two_that_belong_together_are_named_by_their_ends() {
        let blocks = plan(30);
        let needed = [blocks[4], blocks[11], blocks[19]];
        let (finding, _) = find(&blocks, &|patched| {
            needed.iter().all(|va| patched.contains(va))
        });
        assert_eq!(
            finding,
            Finding::Found {
                culprit: Culprit::Run {
                    first: blocks[4],
                    last: blocks[19],
                    count: 16,
                },
                rest_works: Some(true),
            }
        );
    }

    #[test]
    fn a_second_patch_that_breaks_it_is_not_passed_over_in_silence() {
        let blocks = plan(30);
        let bad = [blocks[7], blocks[22]];
        let (finding, _) = find(&blocks, &|patched| {
            bad.iter().any(|va| patched.contains(va))
        });
        assert_eq!(
            finding,
            Finding::Found {
                culprit: Culprit::One(blocks[7]),
                rest_works: Some(false),
            }
        );
        // The first and the last block, each alone: still two patches, since one in the
        // middle leaves the program working.
        let bad = [blocks[0], blocks[29]];
        let (finding, _) = find(&blocks, &|patched| {
            bad.iter().any(|va| patched.contains(va))
        });
        assert_eq!(
            finding,
            Finding::Found {
                culprit: Culprit::One(blocks[0]),
                rest_works: Some(false),
            }
        );
    }

    #[test]
    fn a_program_that_fails_whatever_is_patched_is_told_from_one_bad_patch() {
        for count in 4..=20u64 {
            let blocks = plan(count);
            let (finding, trials) = find(&blocks, &|_| true);
            let apart = vec![
                blocks[0],
                blocks[blocks.len() / 2],
                blocks[blocks.len() - 1],
            ];
            assert_eq!(finding, Finding::AnyPatch(apart), "{count} blocks");
            assert!(trials <= 4, "{count} blocks: {trials} trials");
        }
        // With one block there is nothing to compare it with.
        let blocks = plan(1);
        let (finding, _) = find(&blocks, &|_| true);
        assert_eq!(
            finding,
            Finding::Found {
                culprit: Culprit::One(blocks[0]),
                rest_works: None,
            }
        );
    }

    /// Two or three blocks that each break the program are all there is to try: that
    /// says nothing against each of them being a bad patch. The first is named, and that
    /// the program still fails without it.
    #[test]
    fn a_plan_of_two_or_three_blocks_is_too_small_to_blame_every_rewrite() {
        for count in 2..=3u64 {
            let blocks = plan(count);
            let (finding, _) = find(&blocks, &|_| true);
            assert_eq!(
                finding,
                Finding::Found {
                    culprit: Culprit::One(blocks[0]),
                    rest_works: Some(false),
                },
                "{count} blocks"
            );
        }
    }

    /// A test that passes once by chance, the first time the bad block is tried alone,
    /// leads the search to that block and its neighbour as a pair. Each of the two is
    /// tried alone before a pair is named, and the bad one fails.
    #[test]
    fn a_pair_is_not_named_before_each_of_the_two_was_tried_alone_again() {
        let blocks = plan(16);
        let bad = blocks[5];
        let mut asked_alone = 0;
        let mut trials = Vec::new();
        let finding = search(&blocks, &PatchFilter::default(), |trial| {
            let alone = trial.blocks == 1 && trial.filter.allows(bad);
            if alone {
                asked_alone += 1;
            }
            trials.push(trial.what.clone());
            Ok::<bool, String>(trial.filter.allows(bad) && !(alone && asked_alone == 1))
        })
        .unwrap();
        assert_eq!(
            finding,
            Finding::NotAPair {
                culprit: Culprit::Two(blocks[4], bad),
                alone: bad,
            },
            "{trials:?}"
        );
        assert_eq!(
            trials.last().unwrap(),
            &format!("the block at {bad:#x} alone, once more")
        );

        // A real pair: each alone is tried again and works, and the pair comes last.
        let (one, other) = (blocks[3], blocks[11]);
        let mut trials = Vec::new();
        let finding = search(&blocks, &PatchFilter::default(), |trial| {
            trials.push(trial.what.clone());
            Ok::<bool, String>(trial.filter.allows(one) && trial.filter.allows(other))
        })
        .unwrap();
        assert_eq!(
            finding,
            Finding::Found {
                culprit: Culprit::Two(one, other),
                rest_works: Some(true),
            }
        );
        let n = trials.len();
        assert_eq!(
            trials[n - 3..],
            [
                format!("the block at {one:#x} alone, once more"),
                format!("the block at {other:#x} alone, once more"),
                format!("the blocks at {one:#x} and {other:#x}, once more"),
            ]
        );
    }

    #[test]
    fn a_program_that_works_is_said_to_work_after_one_trial() {
        let blocks = plan(100);
        let (finding, trials) = find(&blocks, &|_| false);
        assert_eq!((finding, trials), (Finding::NothingFails, 1));
        assert_eq!(find(&[], &|_| true), (Finding::NothingFails, 0));
    }

    #[test]
    fn the_first_trial_is_the_filter_of_the_caller_and_no_trial_goes_beyond_it() {
        // The caller patches two stretches and leaves a hole in the second. Blocks lie
        // everywhere: in the stretches, in the hole, between and outside.
        let base = PatchFilter {
            only: vec![(0x1000, 0x1100), (0x2000, 0x2200)],
            exclude: vec![(0x2080, 0x20c0)],
        };
        let everywhere: Vec<u64> = (0..0x400u64).map(|block| 0xf00 + block * 8).collect();
        let (blocks, others): (Vec<u64>, Vec<u64>) =
            everywhere.iter().partition(|&&va| base.allows(va));
        assert!(blocks.len() > 50 && others.len() > 50);
        for &bad in &blocks {
            let breaks = |patched: &[u64]| patched.contains(&bad);
            let mut program = Program {
                blocks: &everywhere,
                others: &others,
                breaks: &breaks,
                trials: Vec::new(),
            };
            let finding = search(&blocks, &base, |trial| program.fails(trial)).unwrap();
            assert_eq!(
                finding,
                Finding::Found {
                    culprit: Culprit::One(bad),
                    rest_works: Some(true),
                },
                "{bad:#x}"
            );
            assert_eq!(program.trials[0].filter, base);
            assert_eq!(program.trials[0].blocks, blocks.len());
        }
    }

    #[test]
    fn a_test_that_changes_its_mind_is_found_out() {
        let blocks = plan(16);
        let bad = blocks[5];
        let mut asked_alone = 0;
        let finding = search(&blocks, &PatchFilter::default(), |trial| {
            let alone = trial.blocks == 1 && trial.filter.allows(bad);
            if alone {
                asked_alone += 1;
            }
            // The block alone fails the first time it is tried and never again.
            Ok::<bool, String>(trial.filter.allows(bad) && !(alone && asked_alone > 1))
        })
        .unwrap();
        assert_eq!(finding, Finding::Unsteady(Culprit::One(bad)));
    }

    #[test]
    fn the_blocks_found_are_the_last_thing_tried() {
        let blocks = plan(64);
        let (one, other) = (blocks[9], blocks[40]);
        let breaks = |patched: &[u64]| patched.contains(&one) && patched.contains(&other);
        let mut program = Program {
            blocks: &blocks,
            others: &[],
            breaks: &breaks,
            trials: Vec::new(),
        };
        search(&blocks, &PatchFilter::default(), |trial| {
            program.fails(trial)
        })
        .unwrap();
        let last = program.trials.last().unwrap();
        assert_eq!(last.blocks, 2);
        assert!(last.filter.allows(one) && last.filter.allows(other));
        assert_eq!(
            last.what,
            format!("the blocks at {one:#x} and {other:#x}, once more")
        );
    }

    #[test]
    fn a_trial_that_cannot_be_made_ends_the_search() {
        let blocks = plan(16);
        let mut trials = 0;
        let result = search(&blocks, &PatchFilter::default(), |_| {
            trials += 1;
            if trials == 4 {
                Err("the rewrite failed")
            } else {
                Ok(true)
            }
        });
        assert_eq!(result, Err("the rewrite failed"));
    }

    #[test]
    fn the_code_under_a_patch_is_shown_as_bytes_and_instructions() {
        // push rbp; mov rbp, rsp; mov eax, 7; call +0x10 (to 0x40101e)
        let code = [
            0x55, 0x48, 0x89, 0xe5, 0xb8, 0x07, 0x00, 0x00, 0x00, 0xe8, 0x10, 0x00, 0x00, 0x00,
        ];
        let mut image = vec![0u8; 0x40];
        image.extend_from_slice(&code);
        let patch = PlannedPatch {
            va: 0x401000,
            file_offset: 0x40,
            len: 9,
        };
        let text = original_code(&image, CpuArchitecture::X86_64, &patch);
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], "  0x401000: 55 48 89 e5 b8 07 00 00 00", "{text}");
        assert_eq!(lines.len(), 4, "{text}");
        assert!(
            lines[1].contains("0x401000") && lines[1].contains("push"),
            "{text}"
        );
        assert!(
            lines[2].contains("0x401001") && lines[2].contains("rbp, rsp"),
            "{text}"
        );
        assert!(
            lines[3].contains("0x401004") && lines[3].contains("eax, 7"),
            "{text}"
        );
        #[cfg(feature = "aarch64")]
        {
            // stp x29, x30, [sp, #-16]!
            let patch = PlannedPatch {
                va: 0x10_0000,
                file_offset: 0,
                len: 4,
            };
            let text = original_code(&[0xfd, 0x7b, 0xbf, 0xa9], CpuArchitecture::AArch64, &patch);
            let lines: Vec<&str> = text.lines().collect();
            assert_eq!(lines[0], "  0x100000: fd 7b bf a9", "{text}");
            assert!(
                lines.len() == 2 && lines[1].contains("0x100000") && lines[1].contains("stp"),
                "{text}"
            );
        }
        // A plan that does not fit the file is said, not a panic.
        let beyond = PlannedPatch {
            file_offset: image.len() as u64 - 2,
            ..patch
        };
        assert!(
            original_code(&image, CpuArchitecture::X86_64, &beyond).contains("not in the file")
        );
    }
}
