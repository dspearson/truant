use anyhow::{Result, bail};

/// Binary format of a target file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryFormat {
    Elf,
    MachO,
    Fat,
    Pe,
}

/// CPU architecture of a target binary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuArchitecture {
    X86,
    X86_64,
    AArch64,
}

/// File offset of the `PE\0\0` signature of a file that starts with `MZ`, if it has a valid one.
///
/// The offset is the `e_lfanew` field of the DOS header; it is attacker controlled, so it is
/// only returned when the four signature bytes are really in the file.
fn pe_signature_offset(data: &[u8]) -> Option<usize> {
    let e_lfanew = u32::from_le_bytes(data.get(60..64)?.try_into().ok()?) as usize;
    let end = e_lfanew.checked_add(4)?;
    (data.get(e_lfanew..end)? == b"PE\0\0").then_some(e_lfanew)
}

/// The architecture of a PE image, from the `Machine` field of its COFF header.
///
/// Only x86 and x86-64 images can be rewritten: the init code, the trampolines and the
/// block decoder are x86. Any other machine type (ARM, ARM64, Itanium, ...) is an error,
/// not something to treat as the nearest architecture we know.
pub fn pe_machine_architecture(machine: u16) -> Result<CpuArchitecture> {
    match machine {
        0x014C => Ok(CpuArchitecture::X86),
        0x8664 => Ok(CpuArchitecture::X86_64),
        other => {
            let name = match other {
                0x01C0 => " (ARM)",
                0x01C2 => " (ARM Thumb)",
                0x01C4 => " (ARM Thumb-2)",
                0xAA64 => " (ARM64)",
                0xA641 => " (ARM64EC)",
                0xA64E => " (ARM64X)",
                0x0200 => " (Itanium)",
                _ => "",
            };
            bail!(
                "unsupported PE machine type 0x{other:04x}{name}: only x86 (0x014c) and x86-64 \
                 (0x8664) images can be rewritten"
            )
        }
    }
}

/// The major version of the oldest Java class files (JDK 1.0). In a class file the version
/// stands where a universal Mach-O file has the number of its architectures.
const JAVA_CLASS_FIRST_VERSION: u32 = 45;

/// Detect the binary format from the first 4 magic bytes.
///
/// Returns `Ok(BinaryFormat::Elf)` for ELF binaries (`\x7fELF`).
/// Returns `Ok(BinaryFormat::MachO)` for Mach-O binaries (all four magic variants).
/// Returns `Ok(BinaryFormat::Pe)` for a file that starts with `MZ` and has a `PE\0\0`
/// signature where its DOS header says it is; a bare DOS executable is not a PE image.
/// Returns `Err` for unknown formats or files shorter than 4 bytes.
pub fn detect_format(data: &[u8]) -> Result<BinaryFormat> {
    if data.len() < 4 {
        bail!("file too short to detect format ({} bytes)", data.len());
    }
    let magic = &data[..4];
    // ELF magic: 0x7f 'E' 'L' 'F'
    if magic == b"\x7fELF" {
        return Ok(BinaryFormat::Elf);
    }
    // Mach-O big-endian 32-bit (MH_MAGIC): 0xFE 0xED 0xFA 0xCE
    if magic == b"\xfe\xed\xfa\xce" {
        return Ok(BinaryFormat::MachO);
    }
    // Mach-O big-endian 64-bit (MH_MAGIC_64): 0xFE 0xED 0xFA 0xCF
    if magic == b"\xfe\xed\xfa\xcf" {
        return Ok(BinaryFormat::MachO);
    }
    // Mach-O little-endian 32-bit (MH_CIGAM): 0xCE 0xFA 0xED 0xFE
    if magic == b"\xce\xfa\xed\xfe" {
        return Ok(BinaryFormat::MachO);
    }
    // Mach-O little-endian 64-bit (MH_CIGAM_64): 0xCF 0xFA 0xED 0xFE
    if magic == b"\xcf\xfa\xed\xfe" {
        return Ok(BinaryFormat::MachO);
    }
    // Fat (universal) binary: 0xCAFEBABE or 0xCAFEBABF (big-endian)
    if magic == b"\xca\xfe\xba\xbe" || magic == b"\xca\xfe\xba\xbf" {
        // A Java class file begins with the same four bytes. Where a universal binary has
        // the number of its architectures (a handful), a class file has its version, minor
        // and major: 45 for the first Java and more for every one since.
        let count = data
            .get(4..8)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]));
        if magic[3] == 0xbe && count.is_some_and(|count| count >= JAVA_CLASS_FIRST_VERSION) {
            bail!(
                "this is a Java class file (it begins with the same four bytes as a universal \
                 Mach-O file): bytecode, not a binary that can be rewritten"
            );
        }
        return Ok(BinaryFormat::Fat);
    }
    // PE/COFF: MZ magic (0x4D5A), then the PE signature where e_lfanew says it is.
    if magic[0] == 0x4D && magic[1] == 0x5A {
        if pe_signature_offset(data).is_some() {
            return Ok(BinaryFormat::Pe);
        }
        bail!("file starts with MZ but has no PE signature at the offset its DOS header gives");
    }
    bail!("unknown binary format (magic: {:02x?})", magic);
}

/// What `e_machine` of an ELF header stands for, for a message: the number, and the name
/// of the machines a user is likely to meet.
pub(crate) fn elf_machine_name(e_machine: u16) -> String {
    let name = match e_machine {
        0x03 => "x86, 32-bit",
        0x08 => "MIPS",
        0x14 => "PowerPC, 32-bit",
        0x15 => "PowerPC, 64-bit",
        0x16 => "S/390",
        0x28 => "ARM, 32-bit",
        0x3E => "x86-64",
        0xB7 => "AArch64",
        0xF3 => "RISC-V",
        0x102 => "LoongArch",
        _ => return format!("e_machine 0x{e_machine:04x}"),
    };
    format!("{name}, e_machine 0x{e_machine:04x}")
}

/// Detect the CPU architecture from a binary.
///
/// Parses the format-specific header after calling `detect_format`.
/// For ELF: inspects e_machine (0x3E → X86_64, 0xB7 → AArch64).
/// For Mach-O: inspects cputype field (parsed via goblin).
/// For PE: inspects the COFF Machine field (0x14C → X86, 0x8664 → X86_64); ARM, ARM64 and
/// every other machine type are errors.
/// Returns `Err` for unsupported architectures or parse failures.
pub fn detect_architecture(data: &[u8]) -> Result<CpuArchitecture> {
    let format = detect_format(data)?;
    match format {
        BinaryFormat::Elf => {
            // ELF e_machine is at byte offset 18 (2 bytes, little-endian for x86_64)
            // Per the ELF spec: e_ident[16] + e_type[2] + e_machine[2]
            if data.len() < 20 {
                bail!("ELF too short to read e_machine");
            }
            // e_ident[EI_DATA]: 1 is little-endian, 2 big-endian. Every field of a
            // big-endian file is the other way round, and so is all that is written here.
            if data[5] == 2 {
                let e_machine = u16::from_be_bytes([data[18], data[19]]);
                bail!(
                    "big-endian ELF files are not supported (this one is for {})",
                    elf_machine_name(e_machine)
                );
            }
            let e_machine = u16::from_le_bytes([data[18], data[19]]);
            match e_machine {
                0x3E => Ok(CpuArchitecture::X86_64),
                0xB7 => Ok(CpuArchitecture::AArch64),
                other => bail!(
                    "unsupported ELF machine: {}. Code for x86-64 and for AArch64 is rewritten",
                    elf_machine_name(other)
                ),
            }
        }
        BinaryFormat::MachO => {
            // Use goblin for Mach-O parsing
            // cputype is at offset 0 in the Mach-O header (after magic)
            // CPU_TYPE_X86_64 = 0x01000007, CPU_TYPE_ARM64 = 0x0100000C
            if data.len() < 8 {
                bail!("Mach-O too short to read cputype");
            }
            // Determine endianness from magic
            // MH_MAGIC (0xFEEDFACE/CF) starts with 0xFE in file = big-endian
            // MH_CIGAM (0xCEFAEDFE/CFFAEDFE) starts with 0xCE/CF in file = little-endian
            let is_big_endian = data[0] == 0xFE;
            let cputype = if is_big_endian {
                u32::from_be_bytes([data[4], data[5], data[6], data[7]])
            } else {
                u32::from_le_bytes([data[4], data[5], data[6], data[7]])
            };
            // CPU_TYPE_X86_64 = 0x01000007
            // CPU_TYPE_ARM64  = 0x0100000C
            match cputype {
                0x01000007 => Ok(CpuArchitecture::X86_64),
                0x0100000C => Ok(CpuArchitecture::AArch64),
                other => bail!("unsupported Mach-O cputype: 0x{:08x}", other),
            }
        }
        BinaryFormat::Fat => {
            bail!("fat binary architecture detection requires slice extraction first")
        }
        BinaryFormat::Pe => {
            // The COFF Machine field is the first field after the PE signature.
            let sig = pe_signature_offset(data).ok_or_else(|| {
                anyhow::anyhow!("PE has no signature at the offset e_lfanew gives")
            })?;
            let machine = sig
                .checked_add(4)
                .and_then(|start| data.get(start..start.checked_add(2)?))
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .ok_or_else(|| anyhow::anyhow!("PE too short to read the COFF Machine field"))?;
            pe_machine_architecture(machine)
        }
    }
}

/// The marker the Go linker puts in front of the build information of a program.
const GO_BUILD_INFO_MAGIC: &[u8] = b"\xff Go buildinf:";

/// True if the file carries the Go runtime: a program or library built by the Go
/// toolchain. Every such file since Go 1.13 has the build information marker, whatever
/// the format, and stripping does not remove it.
pub fn is_go_program(data: &[u8]) -> bool {
    let first = GO_BUILD_INFO_MAGIC[0];
    let mut from = 0;
    while let Some(at) = data[from..].iter().position(|&b| b == first) {
        let at = from + at;
        if data[at..].starts_with(GO_BUILD_INFO_MAGIC) {
            return true;
        }
        from = at + 1;
    }
    false
}

/// What a .NET program that was compiled ahead of time offers to a debugger, which finds
/// by it the runtime that is linked into such a program.
const DOTNET_AHEAD_SYMBOL: &str = "DotNetRuntimeDebugHeader";

/// True if the file is a .NET program or library compiled ahead of time ("Native AOT"):
/// machine code with a small runtime linked in, in any of the three formats.
///
/// That runtime turns a fault into an exception by the address of the instruction that
/// faulted. A reference is stored through a helper of the runtime, and a store through a
/// null reference faults inside the helper: the runtime throws a `NullReferenceException`
/// when the address is one of the places it knows in its helpers, and lets the program die
/// when it is not.
pub fn is_dotnet_compiled_ahead(data: &[u8]) -> bool {
    match detect_format(data) {
        Ok(BinaryFormat::Elf) => goblin::elf::Elf::parse(data).is_ok_and(|elf| {
            let defines = |syms: &goblin::elf::Symtab, names: &goblin::strtab::Strtab| {
                syms.iter().any(|s| {
                    s.st_shndx != 0 && names.get_at(s.st_name) == Some(DOTNET_AHEAD_SYMBOL)
                })
            };
            defines(&elf.dynsyms, &elf.dynstrtab) || defines(&elf.syms, &elf.strtab)
        }),
        Ok(BinaryFormat::Pe) => goblin::pe::PE::parse(data).is_ok_and(|pe| {
            pe.exports
                .iter()
                .any(|export| export.name == Some(DOTNET_AHEAD_SYMBOL))
        }),
        // A C name has an underscore in front in a Mach-O file.
        Ok(BinaryFormat::MachO) => crate::macho::symbol_names(data)
            .any(|name| name.strip_prefix(b"_") == Some(DOTNET_AHEAD_SYMBOL.as_bytes())),
        _ => false,
    }
}

/// True if the runtime in this file knows a fault by the address of the instruction that
/// faulted: the Go runtime, which makes a panic of a nil pointer that the program can
/// recover from, and the runtime of a .NET program compiled ahead of time (see
/// [`is_dotnet_compiled_ahead`]). In such a file no instruction that can fault is moved.
pub fn knows_faults_by_address(data: &[u8]) -> bool {
    is_go_program(data) || is_dotnet_compiled_ahead(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `--info` called a Java class file a universal Mach-O file.
    #[test]
    fn a_java_class_file_is_not_a_universal_binary() {
        // Java 25 (major 69), Java 1.1 (minor 3, major 45), a class with preview features.
        for version in [[0, 0, 0, 69], [0, 3, 0, 45], [0xff, 0xff, 0, 65]] {
            let class = [&[0xca, 0xfe, 0xba, 0xbe][..], &version, &[0, 0x2e]].concat();
            let err = detect_format(&class).expect_err("a class file is no binary");
            assert!(err.to_string().contains("Java class file"), "{err}");
        }
        // Universal binaries: two architectures, and the 64-bit kind, which no class file
        // can be taken for.
        let fat = [0xca, 0xfe, 0xba, 0xbe, 0, 0, 0, 2, 0, 0, 0, 7];
        assert_eq!(detect_format(&fat).unwrap(), BinaryFormat::Fat);
        let fat64 = [0xca, 0xfe, 0xba, 0xbf, 0, 0, 0, 69];
        assert_eq!(detect_format(&fat64).unwrap(), BinaryFormat::Fat);
        // Too short to say: left to the reader of universal binaries.
        assert_eq!(
            detect_format(&[0xca, 0xfe, 0xba, 0xbe]).unwrap(),
            BinaryFormat::Fat
        );
    }

    #[test]
    fn test_detect_format_elf() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(b"\x7fELF");
        let result = detect_format(&data);
        assert!(result.is_ok(), "expected Ok for ELF magic");
        assert_eq!(
            result.expect("ELF format detection should succeed"),
            BinaryFormat::Elf
        );
    }

    #[test]
    fn test_detect_format_macho_le32() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(b"\xfe\xed\xfa\xce");
        let result = detect_format(&data);
        assert!(result.is_ok(), "expected Ok for Mach-O LE32 magic");
        assert_eq!(
            result.expect("Mach-O LE32 format detection should succeed"),
            BinaryFormat::MachO
        );
    }

    #[test]
    fn test_detect_format_macho_le64() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(b"\xfe\xed\xfa\xcf");
        let result = detect_format(&data);
        assert!(result.is_ok(), "expected Ok for Mach-O LE64 magic");
        assert_eq!(
            result.expect("Mach-O LE64 format detection should succeed"),
            BinaryFormat::MachO
        );
    }

    #[test]
    fn test_detect_format_macho_be32() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(b"\xce\xfa\xed\xfe");
        let result = detect_format(&data);
        assert!(result.is_ok(), "expected Ok for Mach-O BE32 magic");
        assert_eq!(
            result.expect("Mach-O BE32 format detection should succeed"),
            BinaryFormat::MachO
        );
    }

    /// A header for an ELF file of `class` (1 = 32-bit, 2 = 64-bit), byte order `data`
    /// (1 = little-endian, 2 = big-endian) and `machine`.
    fn elf_header(class: u8, data: u8, machine: u16) -> Vec<u8> {
        let mut header = vec![0u8; 64];
        header[..4].copy_from_slice(b"\x7fELF");
        header[4] = class;
        header[5] = data;
        let machine = if data == 2 {
            machine.to_be_bytes()
        } else {
            machine.to_le_bytes()
        };
        header[18..20].copy_from_slice(&machine);
        header
    }

    /// A file for another machine is refused with the name of the machine, and a
    /// big-endian file as such: its fields would be read the wrong way round (AArch64
    /// big-endian used to be "e_machine 0xb700").
    #[test]
    fn an_elf_file_for_another_machine_is_refused_by_name() {
        assert_eq!(
            detect_architecture(&elf_header(2, 1, 0x3E)).unwrap(),
            CpuArchitecture::X86_64
        );
        assert_eq!(
            detect_architecture(&elf_header(2, 1, 0xB7)).unwrap(),
            CpuArchitecture::AArch64
        );
        for (machine, name) in [
            (0xF3u16, "RISC-V"),
            (0x28, "ARM, 32-bit"),
            (0x1234, "0x1234"),
        ] {
            let said = detect_architecture(&elf_header(2, 1, machine))
                .unwrap_err()
                .to_string();
            assert!(
                said.contains("unsupported ELF machine") && said.contains(name),
                "{said}"
            );
        }
        for (machine, name) in [
            (0xB7u16, "AArch64"),
            (0x16, "S/390"),
            (0x15, "PowerPC, 64-bit"),
        ] {
            let said = detect_architecture(&elf_header(2, 2, machine))
                .unwrap_err()
                .to_string();
            assert!(said.contains("big-endian") && said.contains(name), "{said}");
        }
    }

    #[test]
    fn test_detect_format_unknown() {
        let data = vec![0u8; 8];
        let result = detect_format(&data);
        assert!(result.is_err(), "expected Err for unknown magic");
    }

    #[test]
    fn test_detect_format_too_short() {
        let data = b"\x7f";
        let result = detect_format(data);
        assert!(result.is_err(), "expected Err for file too short");
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn test_detect_arch_x86_64() {
        let data = std::fs::read("/usr/bin/true").expect("could not read /usr/bin/true");
        let result = detect_architecture(&data);
        assert!(
            result.is_ok(),
            "expected Ok for /usr/bin/true: {:?}",
            result.err()
        );
        assert_eq!(
            result.expect("x86_64 architecture detection should succeed"),
            CpuArchitecture::X86_64
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    #[test]
    fn test_detect_arch_aarch64_system() {
        let data = std::fs::read("/usr/bin/true").expect("could not read /usr/bin/true");
        let result = detect_architecture(&data);
        assert!(
            result.is_ok(),
            "expected Ok for /usr/bin/true: {:?}",
            result.err()
        );
        assert_eq!(
            result.expect("aarch64 architecture detection should succeed"),
            CpuArchitecture::AArch64
        );
    }

    #[test]
    fn test_detect_format_macho_cigam64() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(b"\xcf\xfa\xed\xfe");
        assert_eq!(detect_format(&data).unwrap(), BinaryFormat::MachO);
    }

    #[test]
    fn test_detect_format_fat() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(b"\xca\xfe\xba\xbe");
        assert_eq!(detect_format(&data).unwrap(), BinaryFormat::Fat);
    }

    #[test]
    fn test_detect_format_fat_64() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(b"\xca\xfe\xba\xbf");
        assert_eq!(detect_format(&data).unwrap(), BinaryFormat::Fat);
    }

    #[test]
    fn test_detect_format_pe() {
        // Minimal MZ + PE signature
        let mut data = vec![0u8; 128];
        data[0] = 0x4D; // 'M'
        data[1] = 0x5A; // 'Z'
        data[60..64].copy_from_slice(&64u32.to_le_bytes()); // e_lfanew = 64
        data[64..68].copy_from_slice(b"PE\0\0");
        assert_eq!(detect_format(&data).unwrap(), BinaryFormat::Pe);
    }

    #[test]
    fn test_detect_format_mz_without_pe_sig() {
        // An MZ header with no PE signature is a DOS executable (or garbage), not a PE
        // image: every size of such a file is an error, none is "detected as PE".
        for len in [2usize, 8, 63, 64, 128] {
            let mut data = vec![0u8; len];
            data[0] = 0x4D;
            data[1] = 0x5A;
            assert!(
                detect_format(&data).is_err(),
                "{len}-byte MZ file without a PE signature must not be a PE"
            );
        }
        // e_lfanew points at something that is not "PE\0\0".
        let mut data = vec![0u8; 128];
        data[0] = 0x4D;
        data[1] = 0x5A;
        data[60..64].copy_from_slice(&64u32.to_le_bytes());
        data[64..68].copy_from_slice(b"NE\0\0");
        let err = detect_format(&data).unwrap_err();
        assert!(
            format!("{err:#}").contains("PE signature"),
            "unhelpful error: {err:#}"
        );
    }

    #[test]
    fn test_detect_format_pe_signature_offset_out_of_file() {
        // e_lfanew beyond the file, at the very end, and at the largest value (which must
        // not overflow when 4 is added on a 32-bit target).
        for e_lfanew in [128u32, 126, 125, 0x7FFF_FFFF, 0xFFFF_FFFC, 0xFFFF_FFFF] {
            let mut data = vec![0u8; 128];
            data[0] = 0x4D;
            data[1] = 0x5A;
            data[60..64].copy_from_slice(&e_lfanew.to_le_bytes());
            assert!(
                detect_format(&data).is_err(),
                "e_lfanew {e_lfanew:#x} leaves no room for a signature"
            );
            assert!(detect_architecture(&data).is_err());
        }
    }

    #[test]
    fn test_detect_format_empty() {
        assert!(detect_format(&[]).is_err());
    }

    #[test]
    fn test_detect_format_three_bytes() {
        assert!(detect_format(&[0x7f, b'E', b'L']).is_err());
    }

    #[test]
    fn test_detect_arch_elf_x86_64() {
        let mut data = vec![0u8; 24];
        data[0..4].copy_from_slice(b"\x7fELF");
        data[18..20].copy_from_slice(&0x3Eu16.to_le_bytes()); // e_machine = EM_X86_64
        assert_eq!(detect_architecture(&data).unwrap(), CpuArchitecture::X86_64);
    }

    #[test]
    fn test_detect_arch_elf_aarch64() {
        let mut data = vec![0u8; 24];
        data[0..4].copy_from_slice(b"\x7fELF");
        data[18..20].copy_from_slice(&0xB7u16.to_le_bytes()); // e_machine = EM_AARCH64
        assert_eq!(
            detect_architecture(&data).unwrap(),
            CpuArchitecture::AArch64
        );
    }

    #[test]
    fn test_detect_arch_elf_unsupported() {
        let mut data = vec![0u8; 24];
        data[0..4].copy_from_slice(b"\x7fELF");
        data[18..20].copy_from_slice(&0x28u16.to_le_bytes()); // e_machine = EM_ARM (32-bit)
        assert!(detect_architecture(&data).is_err());
    }

    #[test]
    fn test_detect_arch_macho_le_x86_64() {
        let mut data = vec![0u8; 12];
        data[0..4].copy_from_slice(b"\xcf\xfa\xed\xfe"); // MH_CIGAM_64 (little-endian)
        data[4..8].copy_from_slice(&0x0100_0007u32.to_le_bytes()); // CPU_TYPE_X86_64
        assert_eq!(detect_architecture(&data).unwrap(), CpuArchitecture::X86_64);
    }

    #[test]
    fn test_detect_arch_macho_le_arm64() {
        let mut data = vec![0u8; 12];
        data[0..4].copy_from_slice(b"\xcf\xfa\xed\xfe"); // MH_CIGAM_64 (little-endian)
        data[4..8].copy_from_slice(&0x0100_000Cu32.to_le_bytes()); // CPU_TYPE_ARM64
        assert_eq!(
            detect_architecture(&data).unwrap(),
            CpuArchitecture::AArch64
        );
    }

    #[test]
    fn test_detect_arch_macho_be_x86_64() {
        let mut data = vec![0u8; 12];
        data[0..4].copy_from_slice(b"\xfe\xed\xfa\xcf"); // MH_MAGIC_64 (big-endian)
        data[4..8].copy_from_slice(&0x0100_0007u32.to_be_bytes()); // CPU_TYPE_X86_64
        assert_eq!(detect_architecture(&data).unwrap(), CpuArchitecture::X86_64);
    }

    #[test]
    fn test_detect_arch_pe_x86_64() {
        let mut data = vec![0u8; 128];
        data[0] = 0x4D;
        data[1] = 0x5A;
        data[60..64].copy_from_slice(&64u32.to_le_bytes());
        data[64..68].copy_from_slice(b"PE\0\0");
        data[68..70].copy_from_slice(&0x8664u16.to_le_bytes()); // IMAGE_FILE_MACHINE_AMD64
        assert_eq!(detect_architecture(&data).unwrap(), CpuArchitecture::X86_64);
    }

    #[test]
    fn test_detect_arch_pe_x86() {
        let mut data = vec![0u8; 128];
        data[0] = 0x4D;
        data[1] = 0x5A;
        data[60..64].copy_from_slice(&64u32.to_le_bytes());
        data[64..68].copy_from_slice(b"PE\0\0");
        data[68..70].copy_from_slice(&0x014Cu16.to_le_bytes()); // IMAGE_FILE_MACHINE_I386
        assert_eq!(detect_architecture(&data).unwrap(), CpuArchitecture::X86);
    }

    #[test]
    fn test_detect_arch_pe_arm_is_rejected() {
        // The PE rewriter only knows x86: an ARM or ARM64 image would get x86 init code and
        // x86 trampolines written into it, so none of them is an architecture we handle.
        for (machine, name) in [
            (0xAA64u16, "ARM64"),
            (0x01C0, "ARM"),
            (0x01C4, "Thumb-2"),
            (0xA641, "ARM64EC"),
            (0x0200, "Itanium"),
            (0x0000, "0x0000"),
        ] {
            let mut data = vec![0u8; 128];
            data[0] = 0x4D;
            data[1] = 0x5A;
            data[60..64].copy_from_slice(&64u32.to_le_bytes());
            data[64..68].copy_from_slice(b"PE\0\0");
            data[68..70].copy_from_slice(&machine.to_le_bytes());
            let err = detect_architecture(&data).expect_err("machine must be rejected");
            let msg = format!("{err:#}");
            assert!(
                msg.contains(name) && msg.contains("only x86"),
                "machine {machine:#06x}: unhelpful error: {msg}"
            );
        }
    }

    #[test]
    fn test_detect_arch_elf_truncated() {
        let data = b"\x7fELF"; // 4 bytes — not enough for e_machine at offset 18
        assert!(detect_architecture(data).is_err());
    }

    #[test]
    fn test_detect_arch_fat_errors() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(b"\xca\xfe\xba\xbe");
        assert!(detect_architecture(&data).is_err()); // Fat needs slice extraction
    }

    #[test]
    fn a_go_program_is_known_by_its_build_information() {
        let mut data = vec![0u8; 64];
        data.extend_from_slice(b"\xff Go buildinf:\x08\x02");
        data.extend_from_slice(&[0xff; 8]);
        assert!(is_go_program(&data));
        // Right at the end of the file, and behind bytes that start like the marker.
        assert!(is_go_program(b"\xff\xff Go\xff Go buildinf:"));
    }

    #[test]
    fn other_files_are_not_go_programs() {
        assert!(!is_go_program(b""));
        assert!(!is_go_program(b"\x7fELF and nothing else"));
        assert!(!is_go_program(&[0xff; 4096]));
        // The marker cut short by the end of the file, and the text without its first byte.
        assert!(!is_go_program(b"some bytes \xff Go buildinf"));
        assert!(!is_go_program(b" Go buildinf: go1.22"));
    }
}
