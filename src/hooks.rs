//! Hook configuration parsing and symbol resolution.
//!
//! Reads a TOML hook specification and resolves symbol names / hex VAs to
//! concrete file offsets and displaced bytes, ready for trampoline generation.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::elf::ElfContext;
use crate::macho::MachOContext;

/// The most hooks one configuration may define.
///
/// Hooks that share a target are chained into one trampoline, so a huge count is not
/// merely slow to apply: it produces a handler call per hook on every execution of the
/// target. A thousand is far more than anyone writes by hand.
pub const MAX_HOOKS: usize = 1024;

/// Top-level hook configuration from TOML.
///
/// Every table of the format rejects keys it does not know: a misspelt key (`shellcod`,
/// `condition = { reg = ... }`) used to be ignored, so the hook failed with an unrelated
/// message or ran without the setting.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookConfig {
    /// Optional hook library .so path (for handler functions resolved at runtime).
    #[serde(default)]
    pub hooks: Option<HookMeta>,
    /// Individual hook definitions.
    #[serde(rename = "hook", default)]
    pub hook: Vec<HookDef>,
}

/// The `[hooks]` table in the TOML.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookMeta {
    /// Path to the .so containing handler functions.
    pub library: Option<PathBuf>,
}

/// A single `[[hook]]` entry.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookDef {
    /// Target: symbol name or "0x..." hex VA.
    pub target: String,
    /// Hook mode: pre, post, or replace.
    pub mode: HookMode,
    /// Handler function name (dlsym'd from the hook library).
    pub handler: Option<String>,
    /// Raw shellcode bytes (alternative to handler).
    pub shellcode: Option<Vec<u8>>,
    /// Optional condition: hook only fires when predicate is true.
    pub condition: Option<HookCondition>,
    /// Whether this hook starts enabled (default: true).
    /// The toggle byte in the data segment can be flipped at runtime.
    #[serde(default = "default_enabled")]
    pub enabled: bool,
}

fn default_enabled() -> bool {
    true
}

/// Condition predicate for conditional hooks.
///
/// The hook only fires when the specified register value satisfies the
/// comparison against the given value. Checked at runtime inside the
/// trampoline after saving registers into the RegContext. On x86 and x86-64 a `return`
/// hook checks it when the function is entered, against the registers as the function
/// received them.
///
/// TOML example:
/// ```toml
/// condition = { register = "rdi", op = "gte", value = 65536 }
/// ```
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HookCondition {
    /// Register name. x86_64: rax, rbx, rcx, rdx, rsi, rdi, rbp, rsp,
    /// r8-r15. AArch64: x0-x30.
    pub register: String,
    /// Comparison operator.
    pub op: CondOp,
    /// Value to compare against (unsigned). For bit_set/bit_clear this is a
    /// bitmask, not a bit number.
    pub value: u64,
}

/// Comparison operators for hook conditions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CondOp {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Greater than (unsigned).
    Gt,
    /// Greater than or equal (unsigned).
    Gte,
    /// Less than (unsigned).
    Lt,
    /// Less than or equal (unsigned).
    Lte,
    /// All bits in value are set: (reg & value) == value.
    BitSet,
    /// All bits in value are clear: (reg & value) == 0.
    BitClear,
}

/// Hook insertion mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HookMode {
    /// Call handler before the original code.
    Pre,
    /// Call handler after the displaced instructions.
    Post,
    /// Replace the original: handler receives pointer to original stub.
    Replace,
    /// Call handler when the hooked function returns (fires at RET, not entry).
    ///
    /// On x86 and x86-64 the hook's `condition` and toggle are evaluated when the function
    /// is ENTERED, where the arguments are still in their registers; the handler sees the
    /// registers as the function left them. At most 32 activations of the function are
    /// hooked at the same time (recursion depth plus concurrent threads): one more runs
    /// without the hook.
    Return,
}

/// Where the hook handler code lives.
#[derive(Debug, Clone)]
pub enum HookSource {
    /// Handler is a symbol in the companion .so; its resolved address will be
    /// written to the data slot at `data_slot_index` (index into the hook data area).
    LibrarySymbol {
        name: String,
        data_slot_index: usize,
    },
    /// Raw shellcode embedded directly in the rewritten binary.
    Shellcode(Vec<u8>),
}

/// A fully resolved hook ready for trampoline generation.
#[derive(Debug, Clone)]
pub struct ResolvedHook {
    /// Virtual address of the hook target.
    pub target_va: u64,
    /// File offset corresponding to target_va.
    pub file_offset: u64,
    /// The bytes displaced by our JMP (copied into the trampoline).
    pub displaced_bytes: Vec<u8>,
    /// Length of displaced bytes.
    pub displaced_len: usize,
    /// Hook mode.
    pub mode: HookMode,
    /// Where the handler code comes from.
    pub source: HookSource,
    /// Optional runtime condition for the hook.
    pub condition: Option<HookCondition>,
    /// Index into the toggle byte area (sequential across all hooks).
    pub toggle_index: usize,
    /// Initial value of the toggle byte (true = enabled).
    pub initial_enabled: bool,
    /// Index into the return-address slot area (only set for Return mode hooks).
    /// Each Return hook gets an 8-byte slot to save/restore the original return address.
    /// Only the AArch64 generator uses it; the x86 generators keep a pool of slots inside
    /// the return trampoline blob so that recursion and threads do not share one slot.
    pub return_slot_index: Option<usize>,
}

/// Parse a hook configuration TOML file.
pub fn parse_hook_config(path: &Path) -> Result<HookConfig> {
    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read hook config {}", path.display()))?;
    let config: HookConfig = toml::from_str(&contents)
        .with_context(|| format!("failed to parse hook config {}", path.display()))?;
    validate_hook_config(&config)?;
    Ok(config)
}

/// Check what the types cannot: that there are hooks, not too many, and that no required
/// string is empty.
fn validate_hook_config(config: &HookConfig) -> Result<()> {
    if config.hook.is_empty() {
        bail!(
            "the hook config defines no hooks; add at least one [[hook]] table (a misspelt \
             table name is rejected as an unknown key)"
        );
    }
    if config.hook.len() > MAX_HOOKS {
        bail!(
            "too many hooks: the hook config defines {}, the limit is {}",
            config.hook.len(),
            MAX_HOOKS,
        );
    }
    if library_path(config).is_some_and(|p| p.as_os_str().is_empty()) {
        bail!("[hooks] 'library' is empty; give the path of the handler library");
    }

    // Validate each hook definition.
    for (i, hook) in config.hook.iter().enumerate() {
        if hook.target.is_empty() {
            bail!(
                "hook[{}]: 'target' is empty; give a symbol name or a \"0x...\" address",
                i
            );
        }
        if hook.handler.as_ref().is_some_and(|name| name.is_empty()) {
            bail!(
                "hook[{}] (target={}): 'handler' is empty; give the name of a function in the \
                 [hooks] library",
                i,
                hook.target
            );
        }
        if hook.shellcode.as_ref().is_some_and(|code| code.is_empty()) {
            bail!(
                "hook[{}] (target={}): 'shellcode' is empty; give at least one instruction \
                 (for example [0xC3] to return immediately)",
                i,
                hook.target
            );
        }
        match (&hook.handler, &hook.shellcode) {
            (None, None) => bail!(
                "hook[{}] (target={}): must specify either 'handler' or 'shellcode'",
                i,
                hook.target
            ),
            (Some(_), Some(_)) => bail!(
                "hook[{}] (target={}): cannot specify both 'handler' and 'shellcode'",
                i,
                hook.target
            ),
            _ => {}
        }
        if hook.handler.is_some() {
            // Must have a library specified.
            let has_lib = config
                .hooks
                .as_ref()
                .and_then(|m| m.library.as_ref())
                .is_some();
            if !has_lib {
                bail!(
                    "hook[{}] (target={}): 'handler' requires [hooks] library to be set",
                    i,
                    hook.target,
                );
            }
        }
    }

    Ok(())
}

/// Valid x86_64 register names for condition checks.
const X86_64_REGS: &[&str] = &[
    "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "rsp", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

/// Validate a register name for the given architecture.
const PE32_REGS: &[&str] = &[
    "eax", "ebx", "ecx", "edx", "esi", "edi", "ebp", "esp", "eip", "eflags",
];

fn validate_condition_register(register: &str, is_aarch64: bool, is_pe32: bool) -> Result<()> {
    if is_aarch64 {
        if let Some(rest) = register.strip_prefix('x')
            && let Ok(n) = rest.parse::<u32>()
            && n <= 30
        {
            return Ok(());
        }
        bail!("invalid AArch64 register '{}' (expected x0-x30)", register);
    } else if is_pe32 {
        if PE32_REGS.contains(&register) {
            return Ok(());
        }
        bail!(
            "invalid PE32 register '{}' (expected one of: {})",
            register,
            PE32_REGS.join(", "),
        );
    } else {
        if X86_64_REGS.contains(&register) {
            return Ok(());
        }
        bail!(
            "invalid x86_64 register '{}' (expected one of: {})",
            register,
            X86_64_REGS.join(", "),
        );
    }
}

/// Parse a target string: "0x..." hex VA or symbol name.
fn parse_target(target: &str) -> TargetSpec {
    if let Some(hex) = target
        .strip_prefix("0x")
        .or_else(|| target.strip_prefix("0X"))
        && let Ok(va) = u64::from_str_radix(hex, 16)
    {
        return TargetSpec::Va(va);
    }
    TargetSpec::Symbol(target.to_string())
}

enum TargetSpec {
    Va(u64),
    Symbol(String),
}

/// Abstraction over platform-specific hook resolution details.
///
/// Each binary format implements this to provide symbol lookup,
/// executable section checks, and displaced byte extraction.
trait HookResolver {
    /// Look up a symbol name and return its VA.
    fn lookup_symbol(&self, index: usize, name: &str) -> Result<u64>;
    /// Verify a VA is in an executable section and return (section_va, file_offset).
    fn verify_executable(&self, index: usize, target: &str, va: u64) -> Result<(u64, u64)>;
    /// Extract displaced bytes at the given VA.
    fn extract_displaced(&self, index: usize, target: &str, va: u64) -> Result<(Vec<u8>, usize)>;
    /// Whether the target architecture uses AArch64 register names.
    fn is_aarch64(&self) -> bool;
    /// Whether the target is PE32 (uses x86 32-bit register names).
    fn is_pe32(&self) -> bool {
        false
    }
    /// Whether library handler names are pasted into generated C source (the companion
    /// preload library of ELF and Mach-O), and so have to be C identifiers.
    fn handler_names_are_c_identifiers(&self) -> bool {
        false
    }
    /// Why library handlers (`handler = ...`) cannot work for this binary, if they cannot.
    fn library_handler_problem(&self) -> Option<&'static str> {
        None
    }
}

/// Generic hook resolution using a platform-specific `HookResolver`.
fn resolve_hooks_generic(
    config: &HookConfig,
    resolver: &dyn HookResolver,
) -> Result<Vec<ResolvedHook>> {
    let mut resolved = Vec::with_capacity(config.hook.len());
    let mut data_slot_index = 0usize;
    let mut return_slot_counter = 0usize;

    for (i, hook) in config.hook.iter().enumerate() {
        if hook.handler.is_some()
            && let Some(problem) = resolver.library_handler_problem()
        {
            bail!(
                "hook[{}] (target={}): 'handler' cannot be used: {}",
                i,
                hook.target,
                problem,
            );
        }
        let target_va = match parse_target(&hook.target) {
            TargetSpec::Va(va) => va,
            TargetSpec::Symbol(name) => resolver.lookup_symbol(i, &name)?,
        };

        let (sec_va, sec_offset) = resolver.verify_executable(i, &hook.target, target_va)?;
        let (displaced_bytes, displaced_len) =
            resolver.extract_displaced(i, &hook.target, target_va)?;
        // In AArch64 code the patch of a hook is one word, and no later check looks at it
        // (in x86 code the plan does: `plan::check_against_code`). A word that only traps
        // would trap in the trampoline instead, at an address that whatever handles the
        // trap knows nothing of.
        if resolver.is_aarch64()
            && displaced_bytes
                .first_chunk::<4>()
                .is_some_and(|word| crate::disasm::aarch64_only_traps(u32::from_le_bytes(*word)))
        {
            bail!(
                "hook[{}] (target={}): the instruction at 0x{:x} only traps (`brk`, `hlt` or \
                 `udf`). What handles a trap is told the address at which it happened, and \
                 may look that address up: carried into a trampoline, the instruction would \
                 trap at another address. Choose the function that calls this one",
                i,
                hook.target,
                target_va,
            );
        }
        let file_offset = (target_va - sec_va) + sec_offset;

        if let Some(ref cond) = hook.condition {
            validate_condition_register(&cond.register, resolver.is_aarch64(), resolver.is_pe32())
                .with_context(|| {
                    format!(
                        "hook[{}] (target={}): invalid condition register",
                        i, hook.target,
                    )
                })?;
        }

        let source = match (&hook.handler, &hook.shellcode) {
            (Some(name), _) => {
                if resolver.handler_names_are_c_identifiers()
                    && !crate::hook_preload::is_c_identifier(name)
                {
                    bail!(
                        "hook[{}] (target={}): handler name {:?} is not a C identifier \
                         ([A-Za-z_][A-Za-z0-9_]*)",
                        i,
                        hook.target,
                        name,
                    );
                }
                let idx = data_slot_index;
                data_slot_index += 1;
                HookSource::LibrarySymbol {
                    name: name.clone(),
                    data_slot_index: idx,
                }
            }
            (_, Some(code)) => HookSource::Shellcode(code.clone()),
            _ => unreachable!("validated in parse_hook_config"),
        };

        let ret_slot = if hook.mode == HookMode::Return {
            let idx = return_slot_counter;
            return_slot_counter += 1;
            Some(idx)
        } else {
            None
        };

        resolved.push(ResolvedHook {
            target_va,
            file_offset,
            displaced_bytes,
            displaced_len,
            mode: hook.mode,
            source,
            condition: hook.condition.clone(),
            toggle_index: i,
            initial_enabled: hook.enabled,
            return_slot_index: ret_slot,
        });
    }

    check_shared_targets(config, &resolved)?;
    Ok(resolved)
}

/// Refuse hooks that cannot share a target.
///
/// Pre and post hooks on one address are chained into a single trampoline. A `replace`
/// hook takes the place of the function, so it can neither be doubled (the later handler
/// would overwrite the earlier one's result and the original would never run) nor be
/// combined with a hook that expects the original to run; a `return` hook rewrites the
/// return address and has no chained form. The chain generators refuse these too, but
/// only with a message about trampoline generation, and the PE patcher only warned.
fn check_shared_targets(config: &HookConfig, resolved: &[ResolvedHook]) -> Result<()> {
    let mut by_address: std::collections::BTreeMap<u64, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, hook) in resolved.iter().enumerate() {
        by_address.entry(hook.target_va).or_default().push(i);
    }
    let target = |i: usize| config.hook.get(i).map_or("?", |def| def.target.as_str());

    for (va, group) in by_address.iter().filter(|(_, group)| group.len() > 1) {
        let replaces: Vec<usize> = group
            .iter()
            .copied()
            .filter(|&i| resolved[i].mode == HookMode::Replace)
            .collect();
        if let [first, second, ..] = replaces[..] {
            bail!(
                "hook[{first}] (target={}) and hook[{second}] (target={}) both replace 0x{va:x}: \
                 a function can be replaced only once",
                target(first),
                target(second),
            );
        }
        for (mode, name) in [(HookMode::Replace, "replace"), (HookMode::Return, "return")] {
            if let Some(&i) = group.iter().find(|&&i| resolved[i].mode == mode) {
                let other = group
                    .iter()
                    .copied()
                    .find(|&j| j != i)
                    .expect("a shared target has two hooks");
                bail!(
                    "hook[{i}] (target={}) is a {name} hook on 0x{va:x}, which hook[{other}] \
                     (target={}) also hooks: a {name} hook cannot share its target with another \
                     hook",
                    target(i),
                    target(other),
                );
            }
        }
    }
    Ok(())
}

/// Resolve hook definitions to concrete VAs and displaced bytes.
///
/// A symbol name is looked up among the symbols that `.symtab` and `.dynsym` define. A
/// name that is an import (a function of another object) resolves to the PLT stub that the
/// program calls it through, which is where the hook goes.
pub fn resolve_hooks(
    config: &HookConfig,
    data: &[u8],
    ctx: &ElfContext,
    min_displaced_bytes: usize,
) -> Result<Vec<ResolvedHook>> {
    let symbols = ElfSymbols::parse(data)?;
    let resolver = ElfResolver {
        symbols,
        data,
        ctx,
        min_displaced_bytes,
    };
    resolve_hooks_generic(config, &resolver)
}

/// A symbol that an ELF binary defines.
#[derive(Debug, Clone, Copy)]
struct SymbolDef {
    va: u64,
    /// `STB_LOCAL`, `STB_GLOBAL` or `STB_WEAK`.
    binding: u8,
    /// `STT_FUNC`, `STT_GNU_IFUNC`, ...
    kind: u8,
}

/// The names that an ELF binary can be hooked by.
#[derive(Debug, Default)]
struct ElfSymbols {
    /// Defined symbols by name, one entry per distinct address (a symbol that both
    /// `.symtab` and `.dynsym` list is one entry).
    defined: HashMap<String, Vec<SymbolDef>>,
    /// Imported functions the program calls through a PLT stub, with the stub's address.
    plt_stubs: HashMap<String, u64>,
    /// Every imported name (undefined symbol), whether or not it has a stub.
    imports: HashSet<String>,
}

impl ElfSymbols {
    fn parse(data: &[u8]) -> Result<Self> {
        use goblin::elf::Elf;

        let elf = Elf::parse(data).context("failed to parse ELF for symbol resolution")?;
        let mut symbols = ElfSymbols::default();
        // A non-PIE executable that takes an imported function's address gets a canonical
        // PLT entry, and the undefined dynamic symbol carries that entry's address.
        let mut canonical: HashMap<String, u64> = HashMap::new();

        for (table, strtab) in [(&elf.syms, &elf.strtab), (&elf.dynsyms, &elf.dynstrtab)] {
            for sym in table.iter() {
                let Some(name) = strtab.get_at(sym.st_name).filter(|n| !n.is_empty()) else {
                    continue;
                };
                if sym.st_shndx == 0 {
                    // SHN_UNDEF: defined by another object.
                    symbols.imports.insert(name.to_string());
                    if sym.st_value != 0 {
                        canonical.entry(name.to_string()).or_insert(sym.st_value);
                    }
                    continue;
                }
                if sym.st_value == 0 {
                    continue;
                }
                let defs = symbols.defined.entry(name.to_string()).or_default();
                if defs.iter().all(|d| d.va != sym.st_value) {
                    defs.push(SymbolDef {
                        va: sym.st_value,
                        binding: sym.st_bind(),
                        kind: sym.st_type(),
                    });
                }
            }
        }

        symbols.plt_stubs = find_plt_stubs(&elf, data);
        for (name, va) in canonical {
            symbols.plt_stubs.entry(name).or_insert(va);
        }
        Ok(symbols)
    }
}

/// The PLT stub of every imported function that the binary calls through one.
///
/// A stub is a few instructions that jump through a GOT slot, and the relocation of that
/// slot names the import. So decode the PLT sections for the jumps through the GOT, then map
/// the slot of each to the name its relocation (`JUMP_SLOT` or `GLOB_DAT`) gives. This
/// covers the classic lazy `.plt`, the `endbr64` stubs of `.plt.sec` and `.plt.got`,
/// without relying on any entry size or the order of the relocations.
fn find_plt_stubs(elf: &goblin::elf::Elf, data: &[u8]) -> HashMap<String, u64> {
    use goblin::elf::{header::EM_AARCH64, reloc};

    let aarch64 = elf.header.e_machine == EM_AARCH64;
    let (jump_slot, glob_dat) = if aarch64 {
        (reloc::R_AARCH64_JUMP_SLOT, reloc::R_AARCH64_GLOB_DAT)
    } else {
        (reloc::R_X86_64_JUMP_SLOT, reloc::R_X86_64_GLOB_DAT)
    };

    // GOT slot -> the import that fills it.
    let mut slots: HashMap<u64, &str> = HashMap::new();
    for r in elf.pltrelocs.iter().chain(elf.dynrelas.iter()) {
        if r.r_type != jump_slot && r.r_type != glob_dat {
            continue;
        }
        let Some(sym) = elf.dynsyms.get(r.r_sym) else {
            continue;
        };
        if sym.st_shndx != 0 {
            continue;
        }
        if let Some(name) = elf.dynstrtab.get_at(sym.st_name).filter(|n| !n.is_empty()) {
            slots.entry(r.r_offset).or_insert(name);
        }
    }

    // name -> (section rank, stub); a better-ranked section wins.
    let mut found: HashMap<&str, (u8, u64)> = HashMap::new();
    for sh in &elf.section_headers {
        let rank = match elf.shdr_strtab.get_at(sh.sh_name) {
            Some(".plt.sec") => 0,
            Some(".plt") => 1,
            Some(".plt.got") => 2,
            _ => continue,
        };
        let Some(bytes) = file_range(data, sh.sh_offset, sh.sh_size) else {
            continue;
        };
        let stubs = if aarch64 {
            aarch64_plt_stubs(bytes, sh.sh_addr)
        } else {
            x86_64_plt_stubs(bytes, sh.sh_addr)
        };
        for (stub_va, slot_va) in stubs {
            if let Some(&name) = slots.get(&slot_va)
                && found.get(name).is_none_or(|&(best, _)| rank < best)
            {
                found.insert(name, (rank, stub_va));
            }
        }
    }
    found
        .into_iter()
        .map(|(name, (_, va))| (name.to_string(), va))
        .collect()
}

/// `data[offset..offset + size]`, or `None` when the range is not inside the file.
fn file_range(data: &[u8], offset: u64, size: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(usize::try_from(size).ok()?)?;
    data.get(start..end)
}

/// The stubs of an x86-64 PLT section at `va`, as (address of the stub, GOT slot it jumps
/// through). A stub is `[endbr64] [bnd] jmp qword [rip + disp]`; the address is that of the
/// `endbr64` when there is one, because that is where a call lands.
fn x86_64_plt_stubs(bytes: &[u8], va: u64) -> Vec<(u64, u64)> {
    use iced_x86::{Code, Decoder, DecoderOptions};

    let mut decoder = Decoder::with_ip(64, bytes, va, DecoderOptions::NONE);
    let mut stubs = Vec::new();
    let mut endbr: Option<u64> = None;
    while decoder.can_decode() {
        let insn = decoder.decode();
        if insn.code() == Code::Endbr64 {
            endbr = Some(insn.ip());
            continue;
        }
        if insn.code() == Code::Jmp_rm64 && insn.is_ip_rel_memory_operand() {
            let start = endbr.filter(|&ip| ip + 4 == insn.ip()).unwrap_or(insn.ip());
            stubs.push((start, insn.ip_rel_memory_address()));
        }
        endbr = None;
    }
    stubs
}

/// The stubs of an AArch64 PLT section at `va`, as (address of the stub, GOT slot it loads
/// from). A stub is `[bti] adrp x16, page; ldr x17, [x16, #off]; add x16, x16, #off; br x17`;
/// the address is that of the `bti` when there is one, because that is where a call lands
/// (and it is a position-independent instruction to displace).
fn aarch64_plt_stubs(bytes: &[u8], va: u64) -> Vec<(u64, u64)> {
    const BTI_C: u32 = 0xD503_245F;
    const BTI_J: u32 = 0xD503_249F;
    const BTI_JC: u32 = 0xD503_24DF;

    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let mut stubs = Vec::new();
    for i in 0..words.len().saturating_sub(1) {
        let (adrp, ldr) = (words[i], words[i + 1]);
        // adrp x16, <page>   and   ldr x17, [x16, #imm]
        if adrp & 0x9F00_001F != 0x9000_0010 || ldr & 0xFFC0_03FF != 0xF940_0211 {
            continue;
        }
        let pc = va.wrapping_add(4 * i as u64);
        let imm21 = (((adrp >> 5) & 0x7_FFFF) << 2) | ((adrp >> 29) & 3);
        let imm21 = ((imm21 as i32) << 11) >> 11; // sign-extend 21 bits
        let page = (pc & !0xFFF).wrapping_add((i64::from(imm21) << 12) as u64);
        let slot = page.wrapping_add(u64::from((ldr >> 10) & 0xFFF) * 8);
        let start = if i > 0 && matches!(words[i - 1], BTI_C | BTI_J | BTI_JC) {
            pc - 4
        } else {
            pc
        };
        stubs.push((start, slot));
    }
    stubs
}

struct ElfResolver<'a> {
    symbols: ElfSymbols,
    data: &'a [u8],
    ctx: &'a ElfContext,
    min_displaced_bytes: usize,
}

impl ElfResolver<'_> {
    /// The address for a name that has definitions: the one definition, or an error that
    /// says why the name cannot be hooked.
    fn pick_definition(&self, index: usize, name: &str, defs: &[SymbolDef]) -> Result<u64> {
        let mut candidates = defs.to_vec();
        candidates.sort_by_key(|d| d.va);
        if candidates.len() > 1 {
            // A variable that shares its name with a function does not make it ambiguous.
            let code: Vec<SymbolDef> = candidates
                .iter()
                .copied()
                .filter(|d| self.ctx.exec_section_for_va(d.va).is_some())
                .collect();
            if !code.is_empty() {
                candidates = code;
            }
        }
        if candidates.len() > 1 {
            let list: Vec<String> = candidates
                .iter()
                .map(|d| {
                    let binding = match d.binding {
                        goblin::elf::sym::STB_LOCAL => "local",
                        goblin::elf::sym::STB_WEAK => "weak",
                        _ => "global",
                    };
                    format!("0x{:x} ({binding})", d.va)
                })
                .collect();
            bail!(
                "hook[{}]: symbol '{}' is ambiguous, it is defined {} times: {}; use one of these \
                 addresses as the target instead (for example target = \"0x{:x}\")",
                index,
                name,
                candidates.len(),
                list.join(", "),
                candidates[0].va,
            );
        }
        let def = candidates[0];
        if def.kind == goblin::elf::sym::STT_GNU_IFUNC {
            bail!(
                "hook[{}]: '{}' is a GNU indirect function (ifunc): its symbol (0x{:x}) is the \
                 resolver that the dynamic loader runs while it processes relocations, not the \
                 function the program calls. Hook the implementation that the resolver selects \
                 (find it with nm or a debugger) by its address instead",
                index,
                name,
                def.va,
            );
        }
        Ok(def.va)
    }
}

impl HookResolver for ElfResolver<'_> {
    fn lookup_symbol(&self, index: usize, name: &str) -> Result<u64> {
        if let Some(defs) = self.symbols.defined.get(name) {
            return self.pick_definition(index, name, defs);
        }
        if let Some(&stub) = self.symbols.plt_stubs.get(name) {
            tracing::info!(
                "hook[{}]: '{}' is imported; hooking its PLT stub at 0x{:x}",
                index,
                name,
                stub,
            );
            return Ok(stub);
        }
        if self.symbols.imports.contains(name) {
            bail!(
                "hook[{}]: '{}' is imported from another object, but the binary has no PLT stub \
                 for it (calls go through the GOT directly, as when built with -fno-plt), so \
                 there is no code of its own to hook; use the address of a caller instead",
                index,
                name,
            );
        }
        bail!(
            "hook[{}]: symbol '{}' not found in binary (searched .symtab, .dynsym and the PLT \
             stubs of imported functions)",
            index,
            name,
        )
    }

    fn library_handler_problem(&self) -> Option<&'static str> {
        (!self.ctx.is_dynamic && !self.ctx.is_shared_object).then_some(
            "the binary is statically linked, and the handler library is brought into the \
             program by the dynamic loader, which a statically linked executable does not \
             have (the hook would call address 0); use 'shellcode' for this binary",
        )
    }

    fn verify_executable(&self, index: usize, target: &str, va: u64) -> Result<(u64, u64)> {
        let (sec_va, sec_offset, _) = self.ctx.exec_section_for_va(va).ok_or_else(|| {
            anyhow::anyhow!(
                "hook[{}] (target={}): VA 0x{:x} is not in any executable section",
                index,
                target,
                va,
            )
        })?;
        Ok((sec_va, sec_offset))
    }

    fn extract_displaced(&self, index: usize, target: &str, va: u64) -> Result<(Vec<u8>, usize)> {
        crate::disasm::extract_displaced_bytes(self.data, self.ctx, va, self.min_displaced_bytes)
            .with_context(|| {
                format!(
                    "hook[{}] (target={}): failed to extract displaced bytes at 0x{:x}",
                    index, target, va,
                )
            })
    }

    fn is_aarch64(&self) -> bool {
        self.ctx.e_machine == 183
    }

    fn handler_names_are_c_identifiers(&self) -> bool {
        true
    }
}

/// Resolve hook definitions for Mach-O binaries.
///
/// Scans nlist_64 entries from LC_SYMTAB for symbol name lookups.
/// Rejects duplicate targets (same VA).
pub fn resolve_hooks_macho(
    config: &HookConfig,
    data: &[u8],
    ctx: &MachOContext,
) -> Result<Vec<ResolvedHook>> {
    let sym_map = build_symbol_map_macho(data)?;
    let resolver = MachOResolver { sym_map, data, ctx };
    resolve_hooks_generic(config, &resolver)
}

/// ARM64 Mach-O CPU type constant.
const CPU_TYPE_ARM64: u32 = 0x0100_000C;

struct MachOResolver<'a> {
    sym_map: HashMap<String, u64>,
    data: &'a [u8],
    ctx: &'a MachOContext,
}

impl HookResolver for MachOResolver<'_> {
    fn lookup_symbol(&self, index: usize, name: &str) -> Result<u64> {
        self.sym_map
            .get(name)
            .or_else(|| {
                let prefixed = format!("_{}", name);
                self.sym_map.get(prefixed.as_str())
            })
            .copied()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "hook[{}]: symbol '{}' not found in Mach-O (searched LC_SYMTAB nlist entries)",
                    index,
                    name,
                )
            })
    }

    fn verify_executable(&self, index: usize, target: &str, va: u64) -> Result<(u64, u64)> {
        let text = &self.ctx.text;
        if va < text.va || va >= text.va + text.size {
            bail!(
                "hook[{}] (target={}): VA 0x{:x} is outside __text (0x{:x}..0x{:x})",
                index,
                target,
                va,
                text.va,
                text.va + text.size,
            );
        }
        let file_offset = crate::macho::va_to_file_offset_macho(va, self.ctx).ok_or_else(|| {
            anyhow::anyhow!(
                "hook[{}] (target={}): VA 0x{:x} has no file mapping",
                index,
                target,
                va,
            )
        })? as u64;
        // For Mach-O, sec_va concept doesn't apply the same way — the file_offset
        // is absolute, so we set sec_va = va and sec_offset = file_offset so that
        // (target_va - sec_va) + sec_offset == file_offset.
        Ok((va, file_offset))
    }

    fn extract_displaced(&self, index: usize, target: &str, va: u64) -> Result<(Vec<u8>, usize)> {
        if self.ctx.cputype == CPU_TYPE_ARM64 {
            let file_offset =
                crate::macho::va_to_file_offset_macho(va, self.ctx).ok_or_else(|| {
                    anyhow::anyhow!(
                        "hook[{}] (target={}): VA 0x{:x} has no file mapping",
                        index,
                        target,
                        va,
                    )
                })?;
            if file_offset + 4 > self.data.len() {
                bail!(
                    "hook[{}] (target={}): VA 0x{:x} too close to end of file for displaced bytes",
                    index,
                    target,
                    va,
                );
            }
            Ok((self.data[file_offset..file_offset + 4].to_vec(), 4))
        } else {
            crate::macho_disasm::extract_displaced_bytes_macho(self.data, self.ctx, va, 5)
                .with_context(|| {
                    format!(
                        "hook[{}] (target={}): failed to extract displaced bytes at 0x{:x}",
                        index, target, va,
                    )
                })
        }
    }

    fn is_aarch64(&self) -> bool {
        self.ctx.cputype == CPU_TYPE_ARM64
    }

    fn handler_names_are_c_identifiers(&self) -> bool {
        true
    }
}

/// Build a symbol name → VA map from a Mach-O's nlist_64 entries (LC_SYMTAB).
fn build_symbol_map_macho(data: &[u8]) -> Result<std::collections::HashMap<String, u64>> {
    use goblin::mach::Mach;

    let mut map = std::collections::HashMap::new();

    match Mach::parse(data).context("failed to parse Mach-O for symbol resolution")? {
        Mach::Binary(macho) => {
            if let Some(symbols) = macho.symbols {
                for (name, nlist) in symbols.iter().flatten() {
                    if nlist.n_value != 0 && !name.is_empty() && (nlist.n_type & 0x0E) == 0x0E
                    // N_SECT
                    {
                        // Store both the raw name and stripped underscore prefix
                        map.insert(name.to_string(), nlist.n_value);
                        if let Some(stripped) = name.strip_prefix('_') {
                            map.entry(stripped.to_string()).or_insert(nlist.n_value);
                        }
                    }
                }
            }
        }
        _ => bail!("expected single Mach-O binary, got fat/other"),
    }

    Ok(map)
}

/// Resolve hook definitions for PE binaries.
///
/// Scans PE export directory and import table for symbol name lookups.
/// For imports, locates the IAT thunk stub in .text (`jmp [rip+disp32]` in a 64-bit
/// image, `jmp [abs32]` in a 32-bit one) and hooks that stub — analogous to ELF PLT hooks.
/// Rejects duplicate targets (same VA).
///
/// A `replace` hook in a 32-bit image is also checked here: its trampoline returns to the
/// caller in the function's place and has to remove the arguments from the stack that the
/// function would have removed (`ret N`). A function for which the image does not say how
/// it returns is refused, rather than replaced by something that returns differently.
pub fn resolve_hooks_pe(
    config: &HookConfig,
    data: &[u8],
    ctx: &crate::pe::PeContext,
) -> Result<Vec<ResolvedHook>> {
    let sym_map = build_symbol_map_pe(data)?;
    let import_thunk_map = build_import_thunk_map(data, ctx);
    let resolver = PeResolver {
        sym_map,
        import_thunk_map,
        data,
        ctx,
    };
    let resolved = resolve_hooks_generic(config, &resolver)?;

    if !ctx.is_64bit && resolved.iter().any(|hook| hook.mode == HookMode::Replace) {
        let function_starts = crate::pe_disasm::known_function_starts(data, ctx);
        for (i, hook) in resolved.iter().enumerate() {
            if hook.mode != HookMode::Replace {
                continue;
            }
            crate::pe_disasm::callee_pop_bytes(data, ctx, &function_starts, hook.target_va)
                .with_context(|| {
                    format!(
                        "hook[{}] (target={}): cannot tell how the function returns, which a \
                         replace hook in a 32-bit image has to do in its place (use a pre or \
                         a return hook, or replace a function that calls it)",
                        i,
                        config.hook.get(i).map_or("?", |def| def.target.as_str()),
                    )
                })?;
        }
    }
    Ok(resolved)
}

struct PeResolver<'a> {
    sym_map: HashMap<String, u64>,
    import_thunk_map: HashMap<String, u64>,
    data: &'a [u8],
    ctx: &'a crate::pe::PeContext,
}

impl HookResolver for PeResolver<'_> {
    fn lookup_symbol(&self, index: usize, name: &str) -> Result<u64> {
        if let Some(&va) = self.sym_map.get(name) {
            Ok(va)
        } else if let Some(&va) = self.import_thunk_map.get(name) {
            Ok(va)
        } else if let Some(import) = self.ctx.imports.iter().find(|imp| imp.name == name) {
            // The counterpart of an ELF binary built with -fno-plt.
            bail!(
                "hook[{}]: '{}' is imported from {}, but the program has no stub of its own for \
                 it (its calls go through the import address table directly, as code that \
                 declares the function __declspec(dllimport) does), so there is no code here to \
                 hook; use the address of a caller instead",
                index,
                name,
                import.dll,
            )
        } else {
            bail!(
                "hook[{}]: symbol '{}' not found in PE exports or imports",
                index,
                name
            )
        }
    }

    fn verify_executable(&self, index: usize, target: &str, va: u64) -> Result<(u64, u64)> {
        let (sec_va, sec_offset, _) =
            crate::pe::exec_section_for_va(va, self.ctx).ok_or_else(|| {
                anyhow::anyhow!(
                    "hook[{}] (target={}): VA 0x{:x} is not in any executable section",
                    index,
                    target,
                    va,
                )
            })?;
        Ok((sec_va, sec_offset))
    }

    fn extract_displaced(&self, index: usize, target: &str, va: u64) -> Result<(Vec<u8>, usize)> {
        crate::pe_disasm::extract_displaced_bytes_pe(self.data, self.ctx, va, 5).with_context(
            || {
                format!(
                    "hook[{}] (target={}): failed to extract displaced bytes at 0x{:x}",
                    index, target, va,
                )
            },
        )
    }

    fn is_aarch64(&self) -> bool {
        false
    }

    fn is_pe32(&self) -> bool {
        !self.ctx.is_64bit
    }
}

/// Build a map from import function names to their IAT thunk VAs.
///
/// For each PE import, scans .text for the thunk (`FF 25`: `jmp [rip+disp32]`, or
/// `jmp [abs32]` in a 32-bit image) that references the import's IAT slot. This is the
/// PE analogue of an ELF PLT stub. Multiple imports with the same name (from different
/// DLLs) will use the first thunk found.
fn build_import_thunk_map(
    data: &[u8],
    ctx: &crate::pe::PeContext,
) -> std::collections::HashMap<String, u64> {
    let mut map = std::collections::HashMap::new();

    for imp in &ctx.imports {
        if imp.name.is_empty() || imp.name.starts_with("ORDINAL ") {
            continue;
        }
        if let Some(thunk_va) = crate::pe::find_iat_thunk(data, ctx, imp.iat_rva) {
            // First match wins — if the same name is imported from multiple DLLs,
            // only the first thunk is used. Users can always target by VA for
            // disambiguation.
            map.entry(imp.name.clone()).or_insert(thunk_va);
        }
    }

    map
}

/// Build a symbol name → VA map from a PE's export directory (exported functions only).
/// Import resolution is handled separately via `build_import_thunk_map`.
fn build_symbol_map_pe(data: &[u8]) -> Result<std::collections::HashMap<String, u64>> {
    use goblin::pe::PE;

    let pe = PE::parse(data).context("failed to parse PE for symbol resolution")?;
    let mut map = std::collections::HashMap::new();

    let image_base = pe
        .header
        .optional_header
        .as_ref()
        .map(|oh| oh.windows_fields.image_base)
        .unwrap_or(0);

    for export in &pe.exports {
        if export.rva != 0
            && let Some(name) = export.name
            && !name.is_empty()
        {
            map.insert(name.to_string(), image_base + export.rva as u64);
        }
    }

    Ok(map)
}

/// Return the number of data slots needed for library symbol hooks.
#[must_use]
pub fn count_library_hooks(hooks: &[ResolvedHook]) -> usize {
    hooks
        .iter()
        .filter(|h| matches!(h.source, HookSource::LibrarySymbol { .. }))
        .count()
}

/// Return the number of return-address slots needed for Return mode hooks.
#[must_use]
pub fn count_return_hooks(hooks: &[ResolvedHook]) -> usize {
    hooks.iter().filter(|h| h.mode == HookMode::Return).count()
}

/// Return the library path from the hook config, if any.
#[must_use]
pub fn library_path(config: &HookConfig) -> Option<&Path> {
    config.hooks.as_ref().and_then(|m| m.library.as_deref())
}

/// Look at the library that the handlers of `resolved` come from, for an ELF target of the
/// machine `e_machine`.
///
/// The companion library loads the handler library whenever the rewritten file is loaded,
/// and looks every handler up in it. When either fails the process is aborted there and
/// then, long after the rewrite reported success. What is certain to fail is an error
/// here: a file that is no ELF shared library, or one for another machine. What may fail
/// comes back as text for a warning: a library that cannot be read now can be there when
/// it is needed, and a handler that the library does not define itself can come from a
/// library it needs (`dlsym` looks there too).
pub fn check_elf_handler_library(
    library: &Path,
    resolved: &[ResolvedHook],
    e_machine: u16,
) -> Result<Vec<String>> {
    let mut handlers: Vec<&str> = resolved
        .iter()
        .filter_map(|hook| match &hook.source {
            HookSource::LibrarySymbol { name, .. } => Some(name.as_str()),
            HookSource::Shellcode(_) => None,
        })
        .collect();
    handlers.sort_unstable();
    handlers.dedup();
    if handlers.is_empty() {
        return Ok(Vec::new());
    }

    let data = match std::fs::read(library) {
        Ok(data) => data,
        Err(e) => {
            return Ok(vec![format!(
                "the handler library {} cannot be read ({e}), so its handlers were not looked \
                 at. A rewritten file that is loaded while the library is not there aborts",
                library.display()
            )]);
        }
    };
    let elf = goblin::elf::Elf::parse(&data).map_err(|e| {
        anyhow::anyhow!(
            "the handler library {} is not an ELF file ({e}): the dynamic loader cannot load it",
            library.display()
        )
    })?;
    if elf.header.e_type != goblin::elf::header::ET_DYN {
        bail!(
            "the handler library {} is not a shared library (ELF type {}): the dynamic loader \
             cannot load it. Build it with `-shared -fPIC`",
            library.display(),
            goblin::elf::header::et_to_str(elf.header.e_type)
        );
    }
    if elf.header.e_machine != e_machine {
        bail!(
            "the handler library {} is for another machine ({}) than the file to rewrite ({}): \
             the dynamic loader cannot load it into that file's process",
            library.display(),
            crate::detect::elf_machine_name(elf.header.e_machine),
            crate::detect::elf_machine_name(e_machine)
        );
    }

    let defined: HashSet<&str> = elf
        .dynsyms
        .iter()
        .filter(|symbol| symbol.st_shndx != goblin::elf::section_header::SHN_UNDEF as usize)
        .filter_map(|symbol| elf.dynstrtab.get_at(symbol.st_name))
        .collect();
    Ok(handlers
        .into_iter()
        .filter(|name| !defined.contains(name))
        .map(|name| {
            format!(
                "the handler library {} does not define `{name}` (`nm -D --defined-only` lists \
                 what it defines). Unless a library it needs does, a process that loads the \
                 rewritten file aborts: the handler cannot be found",
                library.display()
            )
        })
        .collect())
}

/// The name of a hook mode as written in the TOML.
fn mode_name(mode: HookMode) -> &'static str {
    match mode {
        HookMode::Pre => "pre",
        HookMode::Post => "post",
        HookMode::Replace => "replace",
        HookMode::Return => "return",
    }
}

/// The name of a condition operator as written in the TOML.
fn cond_op_name(op: CondOp) -> &'static str {
    match op {
        CondOp::Eq => "eq",
        CondOp::Ne => "ne",
        CondOp::Gt => "gt",
        CondOp::Gte => "gte",
        CondOp::Lt => "lt",
        CondOp::Lte => "lte",
        CondOp::BitSet => "bit_set",
        CondOp::BitClear => "bit_clear",
    }
}

/// The plan for `--dry-run --hooks`: what the rewriter will do for these hooks, as text.
///
/// `resolved` is what [`resolve_hooks`] (or the Mach-O / PE variant) returned for `config`:
/// one entry per `[[hook]]`, in order. The text lists, per hook, the address its target
/// resolved to (a name that is an import shows the PLT stub's address), the mode, where
/// the handler comes from, the condition, whether it starts enabled and the instruction
/// bytes the patch displaces; then every address that several hooks share, which run as
/// one chain, in this order. Nothing is written anywhere: the caller prints it.
pub fn describe_hook_plan(config: &HookConfig, resolved: &[ResolvedHook]) -> String {
    use std::fmt::Write as _;

    let plural = |n: usize| if n == 1 { "" } else { "s" };
    let mut out = String::new();
    let _ = writeln!(
        out,
        "hook plan: {} hook{}",
        resolved.len(),
        plural(resolved.len())
    );
    if let Some(library) = library_path(config) {
        let _ = writeln!(out, "  handler library: {}", library.display());
    }
    for (i, hook) in resolved.iter().enumerate() {
        let target = config.hook.get(i).map_or("?", |def| def.target.as_str());
        let _ = writeln!(out, "  hook[{i}] {target} -> 0x{:x}", hook.target_va);
        let _ = writeln!(out, "    mode: {}", mode_name(hook.mode));
        let handler = match &hook.source {
            HookSource::Shellcode(code) => {
                format!("shellcode, {} byte{}", code.len(), plural(code.len()))
            }
            HookSource::LibrarySymbol { name, .. } => {
                format!("`{name}` from the handler library")
            }
        };
        let _ = writeln!(out, "    handler: {handler}");
        if let Some(cond) = &hook.condition {
            let _ = writeln!(
                out,
                "    condition: {} {} {:#x}",
                cond.register,
                cond_op_name(cond.op),
                cond.value
            );
        }
        if !hook.initial_enabled {
            let _ = writeln!(out, "    starts disabled (its toggle byte is 0)");
        }
        let bytes: Vec<String> = hook
            .displaced_bytes
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let _ = writeln!(
            out,
            "    patch: displaces {} byte{} at file offset 0x{:x}: {}",
            hook.displaced_len,
            plural(hook.displaced_len),
            hook.file_offset,
            bytes.join(" ")
        );
    }

    let mut by_address: std::collections::BTreeMap<u64, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, hook) in resolved.iter().enumerate() {
        by_address.entry(hook.target_va).or_default().push(i);
    }
    for (va, indices) in by_address.iter().filter(|(_, v)| v.len() > 1) {
        let list: Vec<String> = indices.iter().map(|i| format!("hook[{i}]")).collect();
        let _ = writeln!(
            out,
            "  {} share 0x{va:x}: one trampoline runs them in this order",
            list.join(", ")
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_target_hex() {
        match parse_target("0x4012a0") {
            TargetSpec::Va(va) => assert_eq!(va, 0x4012a0),
            _ => panic!("expected VA"),
        }
        match parse_target("0X1000") {
            TargetSpec::Va(va) => assert_eq!(va, 0x1000),
            _ => panic!("expected VA"),
        }
    }

    #[test]
    fn test_parse_target_symbol() {
        match parse_target("TIFFReadEncodedStrip") {
            TargetSpec::Symbol(name) => assert_eq!(name, "TIFFReadEncodedStrip"),
            _ => panic!("expected Symbol"),
        }
    }

    #[test]
    fn test_parse_hook_config_shellcode() {
        let toml = r#"
[[hook]]
target = "0x4012a0"
mode = "pre"
shellcode = [0x90, 0x90, 0xC3]
"#;
        let config: HookConfig = toml::from_str(toml).expect("valid TOML for shellcode test");
        assert_eq!(config.hook.len(), 1);
        assert_eq!(config.hook[0].mode, HookMode::Pre);
        assert_eq!(
            config.hook[0]
                .shellcode
                .as_ref()
                .expect("shellcode should be set"),
            &[0x90, 0x90, 0xC3]
        );
    }

    #[test]
    fn test_parse_hook_config_handler() {
        let toml = r#"
[hooks]
library = "./my_hooks.so"

[[hook]]
target = "main"
mode = "replace"
handler = "my_handler"
"#;
        let config: HookConfig = toml::from_str(toml).expect("valid TOML for handler test");
        assert_eq!(config.hook.len(), 1);
        assert_eq!(config.hook[0].mode, HookMode::Replace);
        assert_eq!(
            config.hook[0]
                .handler
                .as_ref()
                .expect("handler should be set"),
            "my_handler"
        );
        assert_eq!(
            config
                .hooks
                .as_ref()
                .expect("hooks table should be present")
                .library
                .as_ref()
                .expect("library should be set")
                .to_str()
                .expect("library path should be valid UTF-8"),
            "./my_hooks.so"
        );
    }

    #[test]
    fn test_parse_hook_config_multiple() {
        let toml = r#"
[hooks]
library = "./hooks.so"

[[hook]]
target = "0x4012a0"
mode = "pre"
handler = "pre_hook"

[[hook]]
target = "some_func"
mode = "post"
shellcode = [0xC3]

[[hook]]
target = "0x401000"
mode = "replace"
handler = "replace_hook"
"#;
        let config: HookConfig = toml::from_str(toml).expect("valid TOML for multiple hooks test");
        assert_eq!(config.hook.len(), 3);
        assert_eq!(config.hook[0].mode, HookMode::Pre);
        assert_eq!(config.hook[1].mode, HookMode::Post);
        assert_eq!(config.hook[2].mode, HookMode::Replace);
    }

    #[test]
    fn test_validate_handler_without_library() {
        let toml = r#"
[[hook]]
target = "main"
mode = "pre"
handler = "my_handler"
"#;
        let config: HookConfig =
            toml::from_str(toml).expect("valid TOML for handler-without-library test");
        let _path = Path::new("/dev/null");
        // parse_hook_config validates, but we can test validate logic directly
        for (i, hook) in config.hook.iter().enumerate() {
            if hook.handler.is_some() {
                let has_lib = config
                    .hooks
                    .as_ref()
                    .and_then(|m| m.library.as_ref())
                    .is_some();
                assert!(!has_lib, "hook[{}] should fail: no library", i);
            }
        }
    }

    #[test]
    fn test_validate_neither_handler_nor_shellcode() {
        let toml = r#"
[[hook]]
target = "main"
mode = "pre"
"#;
        let config: HookConfig =
            toml::from_str(toml).expect("valid TOML for neither-handler-nor-shellcode test");
        for hook in &config.hook {
            assert!(hook.handler.is_none() && hook.shellcode.is_none());
        }
    }

    #[test]
    fn test_hook_mode_deserialise() {
        assert_eq!(
            toml::from_str::<HookDef>(
                r#"target = "x"
mode = "pre""#
            )
            .expect("valid TOML for pre mode")
            .mode,
            HookMode::Pre,
        );
        assert_eq!(
            toml::from_str::<HookDef>(
                r#"target = "x"
mode = "post""#
            )
            .expect("valid TOML for post mode")
            .mode,
            HookMode::Post,
        );
        assert_eq!(
            toml::from_str::<HookDef>(
                r#"target = "x"
mode = "replace""#
            )
            .expect("valid TOML for replace mode")
            .mode,
            HookMode::Replace,
        );
    }

    #[test]
    fn test_parse_hook_with_condition() {
        let toml = r#"
[[hook]]
target = "0x401000"
mode = "pre"
shellcode = [0xC3]
condition = { register = "rdi", op = "gte", value = 65536 }
"#;
        let config: HookConfig = toml::from_str(toml).expect("valid TOML for condition test");
        assert_eq!(config.hook.len(), 1);
        let cond = config.hook[0]
            .condition
            .as_ref()
            .expect("condition should be set");
        assert_eq!(cond.register, "rdi");
        assert_eq!(cond.op, CondOp::Gte);
        assert_eq!(cond.value, 65536);
    }

    #[test]
    fn test_parse_hook_without_condition() {
        let toml = r#"
[[hook]]
target = "0x401000"
mode = "pre"
shellcode = [0xC3]
"#;
        let config: HookConfig = toml::from_str(toml).expect("valid TOML for no-condition test");
        assert!(config.hook[0].condition.is_none());
    }

    #[test]
    fn test_parse_condition_all_ops() {
        for op in ["eq", "ne", "gt", "gte", "lt", "lte", "bit_set", "bit_clear"] {
            let toml = format!(
                r#"target = "x"
mode = "pre"
shellcode = [0xC3]
condition = {{ register = "rax", op = "{}", value = 1 }}"#,
                op,
            );
            let def: HookDef = toml::from_str(&toml)
                .unwrap_or_else(|e| panic!("failed to parse op '{}': {}", op, e));
            assert!(def.condition.is_some(), "condition missing for op '{}'", op);
        }
    }

    /// Which condition values the TOML parser delivers as a `u64`.
    #[test]
    fn test_condition_value_range() {
        let parse = |value: &str| -> Option<u64> {
            let toml = format!(
                "target = \"x\"\nmode = \"pre\"\nshellcode = [0xC3]\n\
                 condition = {{ register = \"rax\", op = \"eq\", value = {value} }}"
            );
            toml::from_str::<HookDef>(&toml)
                .ok()
                .and_then(|d| d.condition)
                .map(|c| c.value)
        };
        for (text, expected) in [
            ("0", Some(0)),
            ("9223372036854775807", Some(i64::MAX as u64)),
            ("0x8000_0000", Some(0x8000_0000)),
            // The whole unsigned range can be written, in decimal and in hex.
            ("9223372036854775808", Some(1 << 63)),
            ("18446744073709551615", Some(u64::MAX)),
            ("0xFFFF_FFFF_FFFF_FFFF", Some(u64::MAX)),
            // Out of range or not an integer.
            ("18446744073709551616", None),
            ("-1", None),
            ("1.5", None),
            ("\"1\"", None),
        ] {
            assert_eq!(parse(text), expected, "value = {text}");
        }
    }

    // -----------------------------------------------------------------------
    // Config validation (B7)
    // -----------------------------------------------------------------------

    /// Parse and validate the text of a hook config the way `parse_hook_config` does.
    fn parse_text(text: &str) -> Result<HookConfig> {
        let config: HookConfig = toml::from_str(text)?;
        validate_hook_config(&config)?;
        Ok(config)
    }

    fn one_hook(extra: &str) -> String {
        format!("[[hook]]\ntarget = \"f\"\nmode = \"pre\"\nshellcode = [0xC3]\n{extra}\n")
    }

    #[test]
    fn test_unknown_keys_are_rejected_at_every_level() {
        let cases = [
            (one_hook("shellcod = [0xC3]"), "shellcod"),
            (one_hook("enable = false"), "enable"),
            (
                one_hook("condition = { register = \"rdi\", op = \"eq\", value = 1, junk = 2 }"),
                "junk",
            ),
            (
                one_hook("condition = { reg = \"rdi\", op = \"eq\", value = 1 }"),
                "reg",
            ),
            (
                format!("[hooks]\nlibary = \"x.so\"\n{}", one_hook("")),
                "libary",
            ),
            (format!("[defaults]\nx = 1\n{}", one_hook("")), "defaults"),
        ];
        for (text, key) in cases {
            let err = parse_text(&text).expect_err(&text).to_string();
            assert!(
                err.contains("unknown field") && err.contains(key),
                "{key}: {err}"
            );
        }
        parse_text(&one_hook("")).expect("a valid config still parses");
    }

    #[test]
    fn test_config_without_hooks_is_an_error() {
        for text in ["", "# nothing\n", "[hooks]\nlibrary = \"x.so\"\n"] {
            let err = parse_text(text).expect_err(text).to_string();
            assert!(err.contains("no hooks"), "{text:?}: {err}");
        }
    }

    #[test]
    fn test_hook_count_cap() {
        let at_cap: String = (0..MAX_HOOKS).map(|_| one_hook("")).collect();
        assert_eq!(
            parse_text(&at_cap).expect("at the cap").hook.len(),
            MAX_HOOKS
        );
        let over: String = (0..=MAX_HOOKS).map(|_| one_hook("")).collect();
        let err = parse_text(&over).expect_err("over the cap").to_string();
        assert!(err.contains("too many hooks"), "{err}");
        assert!(err.contains(&MAX_HOOKS.to_string()), "{err}");
    }

    #[test]
    fn test_empty_strings_are_errors() {
        let empty_target = "[[hook]]\ntarget = \"\"\nmode = \"pre\"\nshellcode = [0xC3]\n";
        let empty_handler = "[hooks]\nlibrary = \"x.so\"\n[[hook]]\ntarget = \"f\"\nmode = \"pre\"\nhandler = \"\"\n";
        let empty_library =
            "[hooks]\nlibrary = \"\"\n[[hook]]\ntarget = \"f\"\nmode = \"pre\"\nhandler = \"h\"\n";
        for (text, what) in [
            (empty_target, "'target' is empty"),
            (empty_handler, "'handler' is empty"),
            (empty_library, "'library' is empty"),
        ] {
            let err = parse_text(text).expect_err(text).to_string();
            assert!(err.contains(what), "{what}: {err}");
        }
    }

    fn resolved(va: u64, mode: HookMode, source: HookSource) -> ResolvedHook {
        ResolvedHook {
            target_va: va,
            file_offset: va.saturating_sub(0x400000),
            displaced_bytes: vec![0xFF, 0x25, 0xD2, 0x2F, 0x00, 0x00],
            displaced_len: 6,
            mode,
            source,
            condition: None,
            toggle_index: 0,
            initial_enabled: true,
            return_slot_index: None,
        }
    }

    #[test]
    fn test_shared_targets() {
        let config = |modes: &[&str]| {
            let text: String = modes
                .iter()
                .map(|m| format!("[[hook]]\ntarget = \"f\"\nmode = \"{m}\"\nshellcode = [0xC3]\n"))
                .collect();
            parse_text(&text).expect("config")
        };
        let hooks_for = |config: &HookConfig, vas: &[u64]| -> Vec<ResolvedHook> {
            config
                .hook
                .iter()
                .zip(vas)
                .map(|(def, &va)| resolved(va, def.mode, HookSource::Shellcode(vec![0xC3])))
                .collect()
        };
        let ok = |modes: &[&str], vas: &[u64]| {
            let c = config(modes);
            check_shared_targets(&c, &hooks_for(&c, vas)).is_ok()
        };
        let err = |modes: &[&str], vas: &[u64]| {
            let c = config(modes);
            check_shared_targets(&c, &hooks_for(&c, vas))
                .expect_err("must be refused")
                .to_string()
        };

        // Chains of pre and post hooks are fine, and hooks on different targets never share.
        assert!(ok(&["pre", "pre", "post"], &[0x1000; 3]));
        assert!(ok(&["replace", "pre", "return"], &[0x1000, 0x2000, 0x3000]));
        assert!(ok(&["replace"], &[0x1000]));

        let message = err(&["replace", "pre", "replace"], &[0x1000; 3]);
        assert!(
            message.contains("hook[0]") && message.contains("hook[2]"),
            "{message}"
        );
        assert!(message.contains("0x1000"), "{message}");
        assert!(message.contains("replaced only once"), "{message}");

        for modes in [["replace", "pre"], ["pre", "replace"], ["post", "replace"]] {
            let message = err(&modes, &[0x1000; 2]);
            assert!(message.contains("replace hook cannot share"), "{message}");
        }
        for modes in [["return", "pre"], ["pre", "return"], ["return", "return"]] {
            let message = err(&modes, &[0x1000; 2]);
            assert!(message.contains("return hook cannot share"), "{message}");
        }
    }

    #[test]
    fn test_describe_hook_plan() {
        let config = parse_text(
            "[hooks]\nlibrary = \"/opt/h.so\"\n\
             [[hook]]\ntarget = \"malloc\"\nmode = \"pre\"\nshellcode = [0xC3]\n\
             [[hook]]\ntarget = \"0x401126\"\nmode = \"return\"\nhandler = \"on_return\"\n\
             condition = { register = \"rdi\", op = \"bit_set\", value = 0x80 }\nenabled = false\n\
             [[hook]]\ntarget = \"f\"\nmode = \"post\"\nshellcode = [0x90, 0xC3]\n",
        )
        .expect("config");
        let mut hooks = vec![
            resolved(0x401050, HookMode::Pre, HookSource::Shellcode(vec![0xC3])),
            resolved(
                0x401126,
                HookMode::Return,
                HookSource::LibrarySymbol {
                    name: "on_return".into(),
                    data_slot_index: 0,
                },
            ),
            resolved(
                0x401126,
                HookMode::Post,
                HookSource::Shellcode(vec![0x90, 0xC3]),
            ),
        ];
        hooks[1].condition = config.hook[1].condition.clone();
        hooks[1].initial_enabled = false;

        let plan = describe_hook_plan(&config, &hooks);
        for expected in [
            "hook plan: 3 hooks",
            "handler library: /opt/h.so",
            "hook[0] malloc -> 0x401050",
            "mode: pre",
            "handler: shellcode, 1 byte\n",
            "hook[1] 0x401126 -> 0x401126",
            "mode: return",
            "handler: `on_return` from the handler library",
            "condition: rdi bit_set 0x80",
            "starts disabled",
            "hook[2] f -> 0x401126",
            "handler: shellcode, 2 bytes",
            "displaces 6 bytes at file offset 0x1050: ff 25 d2 2f 00 00",
            "hook[1], hook[2] share 0x401126: one trampoline runs them in this order",
        ] {
            assert!(plan.contains(expected), "missing {expected:?} in:\n{plan}");
        }
        // Only the one hook that has a condition, or starts disabled, says so.
        assert_eq!(plan.matches("condition:").count(), 1, "{plan}");
        assert_eq!(plan.matches("starts disabled").count(), 1, "{plan}");
    }

    #[test]
    fn test_validate_condition_register_x86_64() {
        assert!(validate_condition_register("rax", false, false).is_ok());
        assert!(validate_condition_register("r15", false, false).is_ok());
        assert!(validate_condition_register("rdi", false, false).is_ok());
        assert!(validate_condition_register("x0", false, false).is_err());
        assert!(validate_condition_register("eax", false, false).is_err());
    }

    #[test]
    fn test_parse_hook_enabled_default() {
        let toml = r#"
[[hook]]
target = "0x401000"
mode = "pre"
shellcode = [0xC3]
"#;
        let config: HookConfig = toml::from_str(toml).expect("valid TOML for enabled-default test");
        assert!(config.hook[0].enabled, "enabled should default to true");
    }

    #[test]
    fn test_parse_hook_enabled_false() {
        let toml = r#"
[[hook]]
target = "0x401000"
mode = "pre"
shellcode = [0xC3]
enabled = false
"#;
        let config: HookConfig = toml::from_str(toml).expect("valid TOML for enabled-false test");
        assert!(
            !config.hook[0].enabled,
            "enabled should be false when explicitly set"
        );
    }

    #[test]
    fn test_validate_condition_register_aarch64() {
        assert!(validate_condition_register("x0", true, false).is_ok());
        assert!(validate_condition_register("x30", true, false).is_ok());
        assert!(validate_condition_register("x31", true, false).is_err());
        assert!(validate_condition_register("rax", true, false).is_err());
    }

    #[test]
    fn test_hook_mode_return_deserialise() {
        let def: HookDef = toml::from_str(
            r#"target = "x"
mode = "return""#,
        )
        .expect("valid TOML for return mode");
        assert_eq!(def.mode, HookMode::Return);
    }

    #[test]
    fn test_return_hook_slot_index() {
        // Verify that return_slot_index is assigned only for Return mode hooks.
        let toml = r#"
[hooks]
library = "./hooks.so"

[[hook]]
target = "0x4000"
mode = "pre"
handler = "pre_fn"

[[hook]]
target = "0x5000"
mode = "return"
handler = "ret_fn"

[[hook]]
target = "0x6000"
mode = "return"
handler = "ret_fn2"

[[hook]]
target = "0x7000"
mode = "post"
handler = "post_fn"
"#;
        let config: HookConfig = toml::from_str(toml).expect("valid TOML for return-slot test");
        assert_eq!(config.hook.len(), 4);
        assert_eq!(config.hook[0].mode, HookMode::Pre);
        assert_eq!(config.hook[1].mode, HookMode::Return);
        assert_eq!(config.hook[2].mode, HookMode::Return);
        assert_eq!(config.hook[3].mode, HookMode::Post);

        // We can't run resolve_hooks without a real ELF, but we can verify
        // the slot assignment logic directly by simulating it.
        let mut return_slot_counter = 0usize;
        let mut slots = Vec::new();
        for hook in &config.hook {
            if hook.mode == HookMode::Return {
                slots.push(Some(return_slot_counter));
                return_slot_counter += 1;
            } else {
                slots.push(None);
            }
        }
        assert_eq!(slots, vec![None, Some(0), Some(1), None]);
    }

    // -----------------------------------------------------------------------
    // PLT stubs of imports (B6)
    // -----------------------------------------------------------------------

    /// `jmp qword [rip + disp]` at `ip`, jumping through the GOT slot `slot`.
    fn jmp_through(ip: u64, slot: u64) -> Vec<u8> {
        let mut v = vec![0xFF, 0x25];
        v.extend_from_slice(&((slot as i64 - (ip as i64 + 6)) as i32).to_le_bytes());
        v
    }

    #[test]
    fn test_x86_64_plt_stubs_classic_lazy_plt() {
        // PLT0 (push GOT+8; jmp *GOT+16), then 16-byte entries: jmp *slot; push n; jmp PLT0.
        let va = 0x401020u64;
        let mut code = vec![0xFF, 0x35, 0, 0, 0, 0];
        code.extend(jmp_through(va + 6, 0x404010));
        code.extend([0x0F, 0x1F, 0x40, 0x00]); // nop padding to 16
        for (n, slot) in [0x404018u64, 0x404020].into_iter().enumerate() {
            let at = va + code.len() as u64;
            code.extend(jmp_through(at, slot));
            code.push(0x68); // push n
            code.extend((n as u32).to_le_bytes());
            code.push(0xE9); // jmp PLT0
            code.extend(((va as i64 - (at as i64 + 16)) as i32).to_le_bytes());
        }
        let stubs = x86_64_plt_stubs(&code, va);
        // PLT0 also jumps through the GOT (slot 0x404010); the caller maps slots to names,
        // and no relocation fills that one.
        assert_eq!(
            stubs,
            [(va + 6, 0x404010), (va + 16, 0x404018), (va + 32, 0x404020)]
        );
    }

    #[test]
    fn test_x86_64_plt_stubs_ibt_stub_starts_at_the_endbr() {
        // .plt.sec entry: endbr64; bnd jmp *slot(%rip); nopw
        let va = 0x401070u64;
        let mut code = vec![0xF3, 0x0F, 0x1E, 0xFA, 0xF2];
        code.extend(jmp_through(va + 5, 0x404000));
        code.extend([0x0F, 0x1F, 0x44, 0x00, 0x00]);
        // .plt.got entry without IBT: jmp *slot; xchg ax, ax
        let second = va + code.len() as u64;
        code.extend(jmp_through(second, 0x403fe0));
        code.extend([0x66, 0x90]);
        let stubs = x86_64_plt_stubs(&code, va);
        assert_eq!(stubs, [(va, 0x404000), (second, 0x403fe0)]);
    }

    #[test]
    fn test_x86_64_plt_stubs_garbage_and_empty_sections() {
        assert!(x86_64_plt_stubs(&[], 0x1000).is_empty());
        assert!(x86_64_plt_stubs(&[0xFF; 33], 0x1000).is_empty());
        // A jump through a register or an absolute address is not a GOT stub.
        assert!(x86_64_plt_stubs(&[0xFF, 0xE0, 0xCC, 0xCC], 0x1000).is_empty());
    }

    /// `adrp x16, page` at `pc`.
    fn adrp_x16(pc: u64, target_page: u64) -> u32 {
        let imm21 =
            (((target_page & !0xFFF) as i64 - (pc & !0xFFF) as i64) >> 12) as u32 & 0x1F_FFFF;
        0x9000_0010 | ((imm21 & 3) << 29) | ((imm21 >> 2) << 5)
    }

    /// `ldr x17, [x16, #offset]`
    fn ldr_x17(offset: u32) -> u32 {
        0xF940_0211 | ((offset / 8) << 10)
    }

    fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn test_aarch64_plt_stubs() {
        const BR_X17: u32 = 0xD61F_0220;
        const ADD_X16: u32 = 0x9100_0210;
        const BTI_C: u32 = 0xD503_245F;
        let va = 0x400400u64;
        // PLT0 (stp; adrp x16; ldr x17 [GOT+16]; add; br), a stub without bti, one with.
        let plt0 = [
            0xA9BF_7BF0u32,
            adrp_x16(va + 4, 0x412000),
            ldr_x17(0x10),
            ADD_X16,
            BR_X17,
        ];
        let plain = [adrp_x16(va + 20, 0x412000), ldr_x17(0x18), ADD_X16, BR_X17];
        let with_bti = [
            BTI_C,
            adrp_x16(va + 40, 0x412000),
            ldr_x17(0x20),
            ADD_X16,
            BR_X17,
        ];
        let before = [adrp_x16(va + 56, 0x3FF000), ldr_x17(0x8), ADD_X16, BR_X17];
        let mut all = Vec::new();
        all.extend(plt0);
        all.extend(plain);
        all.extend(with_bti);
        all.extend(before);
        let stubs = aarch64_plt_stubs(&words(&all), va);
        assert_eq!(
            stubs,
            [
                (va + 4, 0x412010),  // PLT0 loads GOT[2]; no relocation fills it
                (va + 20, 0x412018), // plain stub
                (va + 36, 0x412020), // starts at the bti, not at the adrp
                (va + 56, 0x3FF008), // a GOT before the PLT: negative page offset
            ]
        );
        assert!(aarch64_plt_stubs(&[], va).is_empty());
        assert!(aarch64_plt_stubs(&[1, 2, 3], va).is_empty());
    }

    /// The words above are what a disassembler calls `adrp x16`, `ldr x17, [x16, #n]`.
    #[cfg(feature = "aarch64")]
    #[test]
    fn test_aarch64_plt_encodings_match_capstone() {
        use capstone::prelude::*;
        let cs = Capstone::new()
            .arm64()
            .mode(arch::arm64::ArchMode::Arm)
            .build()
            .expect("capstone");
        let text = |w: u32, addr: u64| {
            let insns = cs.disasm_all(&w.to_le_bytes(), addr).expect("disasm");
            let i = insns.iter().next().expect("one instruction");
            format!(
                "{} {}",
                i.mnemonic().unwrap_or(""),
                i.op_str().unwrap_or("")
            )
        };
        assert_eq!(
            text(adrp_x16(0x400414, 0x412000), 0x400414),
            "adrp x16, #0x412000"
        );
        assert_eq!(
            text(adrp_x16(0x400414, 0x3FF000), 0x400414),
            "adrp x16, #0x3ff000"
        );
        assert_eq!(text(ldr_x17(0x18), 0), "ldr x17, [x16, #0x18]");
    }
}
