//! Fat (universal) binary support: extract slices, instrument each, re-package.

use crate::{RewriteConfig, RewriteResult};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};

const FAT_MAGIC: u32 = 0xCAFE_BABE;
const FAT_MAGIC_64: u32 = 0xCAFE_BABF;
/// `struct fat_header`: magic and `nfat_arch`.
const FAT_HEADER_LEN: usize = 8;
/// `struct fat_arch` and `struct fat_arch_64`.
const FAT_ARCH_LEN: usize = 20;
const FAT_ARCH_64_LEN: usize = 32;
/// The most architectures a fat file may list.
const MAX_FAT_ARCHS: u32 = 16;

const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;

/// The largest alignment of a slice, as a power of two: `lipo` writes none above it and
/// takes none.
const MAX_SLICE_ALIGN: u32 = 15;

/// A single slice in a fat binary.
#[derive(Debug)]
struct FatSlice {
    cpu_type: u32,
    cpu_subtype: u32,
    offset: usize,
    size: usize,
    align: u32,
}

/// Detect whether data starts with fat binary magic.
pub fn is_fat_binary(data: &[u8]) -> bool {
    if data.len() < 8 {
        return false;
    }
    let magic = u32::from_be_bytes(data[0..4].try_into().expect("slice is 4 bytes"));
    magic == FAT_MAGIC || magic == FAT_MAGIC_64
}

fn be32(data: &[u8], offset: usize) -> Result<u32> {
    let bytes = offset
        .checked_add(4)
        .and_then(|end| data.get(offset..end))
        .context("fat header is truncated")?;
    Ok(u32::from_be_bytes(
        bytes.try_into().expect("slice is 4 bytes"),
    ))
}

fn be64(data: &[u8], offset: usize) -> Result<u64> {
    let bytes = offset
        .checked_add(8)
        .and_then(|end| data.get(offset..end))
        .context("fat header is truncated")?;
    Ok(u64::from_be_bytes(
        bytes.try_into().expect("slice is 8 bytes"),
    ))
}

/// Parse the fat header and return the slice descriptors.
///
/// Every slice is checked against the file: it must lie inside it, after the table of
/// descriptors (a slice that starts inside the header would alias the header itself), and its
/// end must not overflow.
fn parse_fat_header(data: &[u8]) -> Result<Vec<FatSlice>> {
    if data.len() < FAT_HEADER_LEN {
        bail!("fat binary too short");
    }
    let is_64 = be32(data, 0)? == FAT_MAGIC_64;
    let nfat_arch = be32(data, 4)?;

    if nfat_arch == 0 || nfat_arch > MAX_FAT_ARCHS {
        bail!("invalid fat_header nfat_arch: {}", nfat_arch);
    }

    let arch_len = if is_64 { FAT_ARCH_64_LEN } else { FAT_ARCH_LEN };
    let table_end = FAT_HEADER_LEN + nfat_arch as usize * arch_len;
    if table_end > data.len() {
        bail!(
            "fat binary truncated in {} entries",
            if is_64 { "fat_arch_64" } else { "fat_arch" }
        );
    }

    let mut slices = Vec::with_capacity(nfat_arch as usize);
    for i in 0..nfat_arch as usize {
        let at = FAT_HEADER_LEN + i * arch_len;
        let cpu_type = be32(data, at)?;
        let cpu_subtype = be32(data, at + 4)?;
        let (offset, size, align) = if is_64 {
            (
                be64(data, at + 8)?,
                be64(data, at + 16)?,
                be32(data, at + 24)?,
            )
        } else {
            (
                u64::from(be32(data, at + 8)?),
                u64::from(be32(data, at + 12)?),
                be32(data, at + 16)?,
            )
        };

        let end = offset.checked_add(size).with_context(|| {
            format!("fat slice {i}: offset 0x{offset:x} + size 0x{size:x} overflows")
        })?;
        if end > data.len() as u64 {
            bail!(
                "fat slice {} extends beyond file ({} + {} > {})",
                i,
                offset,
                size,
                data.len()
            );
        }
        if offset < table_end as u64 {
            bail!(
                "fat slice {i} starts at offset {offset}, inside the fat header (which ends at \
                 {table_end})"
            );
        }
        if align > MAX_SLICE_ALIGN {
            bail!(
                "fat slice {i}: its alignment is 2^{align}, and no universal binary has one \
                 above 2^{MAX_SLICE_ALIGN}"
            );
        }
        // Both are below data.len() now.
        slices.push(FatSlice {
            cpu_type,
            cpu_subtype,
            offset: offset as usize,
            size: size as usize,
            align,
        });
    }

    Ok(slices)
}

/// A short architecture name for file names, such as `x86_64` or `arm64`.
fn arch_name(cpu_type: u32, cpu_subtype: u32) -> String {
    // The top byte of the subtype carries capability bits (CPU_SUBTYPE_LIB64 and others).
    let subtype = cpu_subtype & 0x00FF_FFFF;
    match (cpu_type, subtype) {
        (CPU_TYPE_X86_64, 8) => "x86_64h".into(),
        (CPU_TYPE_X86_64, _) => "x86_64".into(),
        (CPU_TYPE_ARM64, 2) => "arm64e".into(),
        (CPU_TYPE_ARM64, _) => "arm64".into(),
        _ => format!("cpu{cpu_type:08x}"),
    }
}

/// The CPU type of the machine this program runs on, if it is one a Mach-O slice can have.
fn host_cpu_type() -> Option<u32> {
    if cfg!(target_arch = "aarch64") {
        Some(CPU_TYPE_ARM64)
    } else if cfg!(target_arch = "x86_64") {
        Some(CPU_TYPE_X86_64)
    } else {
        None
    }
}

/// Where the companion libraries of the slices end up.
///
/// A slice's companion library is written next to the slice's (temporary) output, named
/// after it. The libraries for the sanitisers are built from the same source for every
/// slice, so one copy next to the real output is enough. The hook library embeds addresses
/// of its slice and is therefore kept once per architecture.
#[derive(Default)]
struct Companions {
    /// (library built for a slice, where it is kept)
    keep: Vec<(PathBuf, PathBuf)>,
    heap_san: Option<PathBuf>,
    sidecar_san: Option<PathBuf>,
    /// The hook library of the slice that matches the host, else the first.
    hook_preload: Option<PathBuf>,
    hook_is_host: bool,
    /// Architecture names used so far, to keep per-architecture names distinct.
    used_names: Vec<String>,
}

/// The name a slice's companion library gets next to `final_output`: the library was
/// created as `<slice output><suffix>` and becomes `<final output>[.<arch>]<suffix>`, as an
/// absolute path like that of every other companion (the loader looks a bare file name up
/// in the library path and a relative directory in the working directory: a path that is
/// only right from one directory is a trap for the user who copies the hint).
fn companion_destination(
    final_output: &Path,
    slice_output: &Path,
    companion: &Path,
    arch: Option<&str>,
) -> Option<PathBuf> {
    let slice_name = slice_output.file_name()?.to_str()?;
    let companion_name = companion.file_name()?.to_str()?;
    let suffix = companion_name.strip_prefix(slice_name)?;
    let mut name = final_output.file_name()?.to_os_string();
    if let Some(arch) = arch {
        name.push(".");
        name.push(arch);
    }
    name.push(suffix);
    let destination = final_output.with_file_name(name);
    Some(std::path::absolute(&destination).unwrap_or(destination))
}

impl Companions {
    /// Note the companion libraries `result` produced for one slice.
    fn record(
        &mut self,
        result: &RewriteResult,
        slice_output: &Path,
        final_output: &Path,
        slice: &FatSlice,
    ) {
        let mut arch = arch_name(slice.cpu_type, slice.cpu_subtype);
        if self.used_names.contains(&arch) {
            arch = format!("{arch}-{}", self.used_names.len());
        }
        self.used_names.push(arch.clone());

        if self.heap_san.is_none()
            && let Some(lib) = &result.preload_lib_path
            && let Some(dest) = companion_destination(final_output, slice_output, lib, None)
        {
            self.keep.push((lib.clone(), dest.clone()));
            self.heap_san = Some(dest);
        }
        if self.sidecar_san.is_none()
            && let Some(lib) = &result.sidecar_san_lib_path
            && let Some(dest) = companion_destination(final_output, slice_output, lib, None)
        {
            self.keep.push((lib.clone(), dest.clone()));
            self.sidecar_san = Some(dest);
        }
        if let Some(lib) = &result.hook_preload_lib_path
            && let Some(dest) = companion_destination(final_output, slice_output, lib, Some(&arch))
        {
            self.keep.push((lib.clone(), dest.clone()));
            let is_host = host_cpu_type() == Some(slice.cpu_type);
            if self.hook_preload.is_none() || (is_host && !self.hook_is_host) {
                self.hook_preload = Some(dest);
                self.hook_is_host = is_host;
            }
        }
    }

    /// Put the libraries in their final places, each whole or not at all: a library that
    /// had the name stays as it is until the new one is complete, and is not written into.
    fn install(&self) -> Result<()> {
        for (from, to) in &self.keep {
            let library = std::fs::read(from)
                .with_context(|| format!("failed to read companion library {}", from.display()))?;
            crate::write_output(to, &library).with_context(|| {
                format!(
                    "failed to put companion library {} in place at {}",
                    from.display(),
                    to.display()
                )
            })?;
            tracing::info!("companion library: {}", to.display());
        }
        Ok(())
    }
}

/// Rewrite a fat binary by instrumenting each Mach-O slice individually.
///
/// Every slice is rewritten with the caller's settings (a slice that cannot honour them,
/// for example a persistent address that is not in its `__text`, fails the whole rewrite).
/// With `dry_run` the slices are analysed and nothing is written.
pub fn rewrite_fat(config: &RewriteConfig) -> Result<RewriteResult> {
    let data = std::fs::read(&config.input)
        .with_context(|| format!("failed to read {}", config.input.display()))?;

    let slices = parse_fat_header(&data)?;
    tracing::info!("fat binary: {} slices", slices.len());

    // A slice that is itself a fat file would be unpacked again and again.
    for (i, slice) in slices.iter().enumerate() {
        if is_fat_binary(&data[slice.offset..slice.offset + slice.size]) {
            bail!("fat slice {i} is itself a fat binary");
        }
    }

    // Slices are handed to the single-binary rewrite through files in a private directory
    // that is removed when this function returns, on every path.
    let workdir = tempfile::Builder::new()
        .prefix("truant-fat-")
        .tempdir()
        .context("failed to create a temporary directory for the fat slices")?;

    let mut instrumented: Vec<(u32, u32, u32, Vec<u8>)> = Vec::new();
    let mut total = RewriteResult {
        blocks_instrumented: 0,
        blocks_skipped: 0,
        segment_va: 0,
        segment_size: 0,
        output_path: None,
        heap_san_intercepted: 0,
        preload_lib_path: None,
        sidecar_san_lib_path: None,
        persistent_mode: config.persistent_addr.is_some(),
        hooks_applied: 0,
        hook_preload_lib_path: None,
        hook_plan: None,
        patch_plan: Vec::new(),
    };
    let mut companions = Companions::default();

    for (i, slice) in slices.iter().enumerate() {
        let slice_data = &data[slice.offset..slice.offset + slice.size];

        tracing::info!(
            "instrumenting fat slice {}: cputype=0x{:08x} offset=0x{:x} size={}",
            i,
            slice.cpu_type,
            slice.offset,
            slice.size,
        );

        let tmp_in = workdir.path().join(format!("slice{i}.in"));
        let tmp_out = workdir.path().join(format!("slice{i}"));
        std::fs::write(&tmp_in, slice_data)
            .with_context(|| format!("failed to write fat slice {i} to {}", tmp_in.display()))?;

        let slice_config = RewriteConfig {
            input: tmp_in,
            output: tmp_out.clone(),
            #[cfg(feature = "coverage")]
            validate: false,
            ..config.clone()
        };

        let result = crate::rewrite(&slice_config).with_context(|| {
            format!(
                "failed to instrument fat slice {i} (cputype 0x{:08x})",
                slice.cpu_type
            )
        })?;

        total.blocks_instrumented += result.blocks_instrumented;
        total.blocks_skipped += result.blocks_skipped;
        total.heap_san_intercepted += result.heap_san_intercepted;
        total.hooks_applied += result.hooks_applied;
        if let Some(plan) = &result.hook_plan {
            // One plan per slice: the addresses differ between architectures.
            let all = total.hook_plan.get_or_insert_with(String::new);
            all.push_str(&format!(
                "slice {i} (cputype 0x{:08x}):\n{plan}",
                slice.cpu_type
            ));
        }
        if !config.dry_run {
            // Of several slices the last one is reported, as before.
            total.segment_va = result.segment_va;
            total.segment_size = result.segment_size;
            companions.record(&result, &tmp_out, &config.output, slice);
            let instrumented_data = std::fs::read(&tmp_out)
                .with_context(|| format!("failed to read back fat slice {i}"))?;
            instrumented.push((
                slice.cpu_type,
                slice.cpu_subtype,
                slice.align,
                instrumented_data,
            ));
        }
    }

    if config.dry_run {
        tracing::info!(
            "dry run of fat binary {} ({} slices, {} blocks)",
            config.input.display(),
            slices.len(),
            total.blocks_instrumented,
        );
        return Ok(total);
    }

    // Re-package as fat binary
    let fat_data = build_fat_binary(&instrumented)?;
    // Signed before it is put in place (fat binaries contain Mach-O slices).
    crate::write_signed_output(&config.output, &fat_data)?;
    companions.install()?;

    tracing::info!(
        "wrote fat binary {} ({} bytes, {} slices, {} total blocks)",
        config.output.display(),
        fat_data.len(),
        instrumented.len(),
        total.blocks_instrumented,
    );

    total.output_path = Some(config.output.clone());
    total.preload_lib_path = companions.heap_san;
    total.sidecar_san_lib_path = companions.sidecar_san;
    total.hook_preload_lib_path = companions.hook_preload;
    Ok(total)
}

/// Build a fat binary from instrumented slices.
fn build_fat_binary(slices: &[(u32, u32, u32, Vec<u8>)]) -> Result<Vec<u8>> {
    let nfat = slices.len();
    // fat_header (8) + fat_arch entries (20 each)
    let header_size = FAT_HEADER_LEN + nfat * FAT_ARCH_LEN;

    let mut result = Vec::new();

    // fat_header
    result.extend_from_slice(&FAT_MAGIC.to_be_bytes()); // magic
    result.extend_from_slice(&(nfat as u32).to_be_bytes()); // nfat_arch

    // Calculate slice offsets: each slice aligned to its alignment
    let mut current_offset = header_size as u64;
    let mut offsets = Vec::new();

    for (_, _, align, data) in slices {
        // (No alignment above 2^15 gets here: `parse_fat_header` refuses it.)
        let alignment = 1u64 << *align;
        current_offset = current_offset.div_ceil(alignment) * alignment;
        offsets.push(u32::try_from(current_offset).context(
            "a rewritten slice would start beyond 4 GiB, which a 32-bit fat header cannot hold",
        )?);
        current_offset += data.len() as u64;
    }

    // Write fat_arch entries
    for (i, (cpu_type, cpu_subtype, align, data)) in slices.iter().enumerate() {
        result.extend_from_slice(&cpu_type.to_be_bytes());
        result.extend_from_slice(&cpu_subtype.to_be_bytes());
        result.extend_from_slice(&offsets[i].to_be_bytes());
        let size = u32::try_from(data.len()).context(
            "a rewritten slice is larger than 4 GiB, which a 32-bit fat header cannot hold",
        )?;
        result.extend_from_slice(&size.to_be_bytes());
        result.extend_from_slice(&align.to_be_bytes());
    }

    // Write slice data with padding
    for (i, (_, _, _, data)) in slices.iter().enumerate() {
        let target = offsets[i] as usize;
        result.resize(target, 0);
        result.extend_from_slice(data);
    }

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_is_fat_binary() {
        let mut data = vec![0u8; 16];
        data[0..4].copy_from_slice(&0xCAFEBABEu32.to_be_bytes());
        assert!(is_fat_binary(&data));

        data[0..4].copy_from_slice(&0xCAFEBABFu32.to_be_bytes());
        assert!(is_fat_binary(&data));

        data[0..4].copy_from_slice(&0xFEEDFACFu32.to_le_bytes());
        assert!(!is_fat_binary(&data));
    }

    /// A slice lies at a multiple of its own alignment, which is what its entry in the
    /// header says of it. An alignment of 2^15 was written into the entry as it came, and
    /// the slice was put at a multiple of 2^14.
    #[test]
    fn a_slice_lies_at_a_multiple_of_the_alignment_its_entry_names() {
        let slices = [
            (CPU_TYPE_X86_64, 3, 12, vec![1u8; 10]),
            (CPU_TYPE_ARM64, 0, 15, vec![2u8; 10]),
            (CPU_TYPE_ARM64, 2, 14, vec![3u8; 10]),
        ];
        let fat = build_fat_binary(&slices).unwrap();
        let read = parse_fat_header(&fat).unwrap();
        let places: Vec<(usize, u32)> = read.iter().map(|s| (s.offset, s.align)).collect();
        assert_eq!(places, [(0x1000, 12), (0x8000, 15), (0xC000, 14)]);
        for (slice, (.., data)) in read.iter().zip(&slices) {
            assert_eq!(fat[slice.offset..slice.offset + slice.size], data[..]);
        }
    }

    /// `lipo` writes no alignment above 2^15 and takes none, and a file that names a
    /// larger one would be padded by as much: by gigabytes, for a number in a header.
    #[test]
    fn an_alignment_above_what_a_universal_binary_has_is_refused() {
        let with_align = |align: u32| {
            let mut data = vec![0u8; 48];
            data[0..4].copy_from_slice(&0xCAFEBABEu32.to_be_bytes());
            data[4..8].copy_from_slice(&1u32.to_be_bytes());
            data[8..12].copy_from_slice(&0x01000007u32.to_be_bytes());
            data[12..16].copy_from_slice(&3u32.to_be_bytes());
            data[16..20].copy_from_slice(&28u32.to_be_bytes());
            data[20..24].copy_from_slice(&16u32.to_be_bytes());
            data[24..28].copy_from_slice(&align.to_be_bytes());
            parse_fat_header(&data)
        };
        assert_eq!(with_align(15).unwrap()[0].align, 15);
        for align in [16, 31, 64, u32::MAX] {
            let refused = with_align(align).unwrap_err().to_string();
            assert!(refused.contains("alignment"), "{align}: {refused}");
        }
    }

    #[test]
    fn test_parse_fat_header() {
        let mut data = vec![0u8; 48];
        // magic = 0xCAFEBABE
        data[0..4].copy_from_slice(&0xCAFEBABEu32.to_be_bytes());
        // nfat_arch = 1
        data[4..8].copy_from_slice(&1u32.to_be_bytes());
        // fat_arch: cputype
        data[8..12].copy_from_slice(&0x01000007u32.to_be_bytes());
        // cpusubtype
        data[12..16].copy_from_slice(&3u32.to_be_bytes());
        // offset
        data[16..20].copy_from_slice(&28u32.to_be_bytes());
        // size
        data[20..24].copy_from_slice(&16u32.to_be_bytes());
        // align
        data[24..28].copy_from_slice(&14u32.to_be_bytes());

        let slices = parse_fat_header(&data).expect("fat header should parse successfully");
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].cpu_type, 0x01000007);
        assert_eq!(slices[0].offset, 28);
        assert_eq!(slices[0].size, 16);
    }

    #[test]
    fn test_is_fat_binary_too_short() {
        assert!(!is_fat_binary(&[]));
        assert!(!is_fat_binary(&[0xCA, 0xFE]));
    }

    #[test]
    fn test_parse_fat_header_truncated() {
        let data = vec![0u8; 4];
        assert!(parse_fat_header(&data).is_err());
    }

    #[test]
    fn test_parse_fat_header_zero_slices() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(&0xCAFEBABEu32.to_be_bytes());
        data[4..8].copy_from_slice(&0u32.to_be_bytes()); // nfat_arch = 0
        assert!(parse_fat_header(&data).is_err());
    }

    #[test]
    fn test_parse_fat_header_too_many_slices() {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(&0xCAFEBABEu32.to_be_bytes());
        data[4..8].copy_from_slice(&17u32.to_be_bytes()); // nfat_arch = 17 (> limit of 16)
        assert!(parse_fat_header(&data).is_err());
    }

    /// A fat64 header with one entry and room for 0x100 bytes after it.
    fn fat64_with(offset: u64, size: u64) -> Vec<u8> {
        let mut data = vec![0u8; 0x100];
        data[0..4].copy_from_slice(&FAT_MAGIC_64.to_be_bytes());
        data[4..8].copy_from_slice(&1u32.to_be_bytes());
        data[16..24].copy_from_slice(&offset.to_be_bytes());
        data[24..32].copy_from_slice(&size.to_be_bytes());
        data
    }

    #[test]
    fn test_parse_fat64_header_rejects_overflowing_ranges() {
        let ok = parse_fat_header(&fat64_with(0x40, 0x10)).expect("a plain fat64 entry");
        assert_eq!((ok[0].offset, ok[0].size), (0x40, 0x10));
        for (offset, size) in [
            (0xFFFF_FFFF_FFFF_FF00, 0x200),
            (0x40, u64::MAX),
            (u64::MAX, u64::MAX),
            (0x40, 0x1000),
        ] {
            assert!(
                parse_fat_header(&fat64_with(offset, size)).is_err(),
                "offset 0x{offset:x} size 0x{size:x}"
            );
        }
    }

    #[test]
    fn test_parse_fat_header_rejects_a_slice_inside_the_header() {
        // fat_arch_64 entries end at 8 + 32 = 40.
        assert!(parse_fat_header(&fat64_with(0, 0x80)).is_err());
        assert!(parse_fat_header(&fat64_with(39, 4)).is_err());
        assert!(parse_fat_header(&fat64_with(40, 4)).is_ok());
    }

    #[test]
    fn test_arch_names() {
        assert_eq!(arch_name(CPU_TYPE_X86_64, 3), "x86_64");
        assert_eq!(arch_name(CPU_TYPE_X86_64, 0x8000_0003), "x86_64");
        assert_eq!(arch_name(CPU_TYPE_X86_64, 8), "x86_64h");
        assert_eq!(arch_name(CPU_TYPE_ARM64, 0), "arm64");
        assert_eq!(arch_name(CPU_TYPE_ARM64, 0x8000_0002), "arm64e");
        assert_eq!(arch_name(0x1234, 0), "cpu00001234");
    }

    #[test]
    fn test_companion_destination() {
        // (A directory that is absolute on every system: on Windows `/out` has no drive,
        // and the destination, which is absolute, gets one.)
        let out = std::path::absolute("/out").unwrap();
        let dest = |arch| {
            companion_destination(
                &out.join("app"),
                Path::new("/work/slice1"),
                Path::new("/work/slice1.hook_preload.dylib"),
                arch,
            )
        };
        assert_eq!(dest(None), Some(out.join("app.hook_preload.dylib")));
        assert_eq!(
            dest(Some("arm64")),
            Some(out.join("app.arm64.hook_preload.dylib"))
        );
        // A library that is not named after the slice output is not ours to move.
        assert_eq!(
            companion_destination(
                &out.join("app"),
                Path::new("/work/slice1"),
                Path::new("/elsewhere/libfoo.dylib"),
                None
            ),
            None
        );
    }

    /// The library of an output that is named by a relative path is named by an absolute
    /// one: the hint that is printed with it has to hold from every directory.
    #[test]
    fn a_companion_of_a_universal_binary_is_named_by_an_absolute_path() {
        let here = std::env::current_dir().unwrap();
        assert_eq!(
            companion_destination(
                Path::new("app.out"),
                Path::new("/work/slice0"),
                Path::new("/work/slice0.heap_san.dylib"),
                None
            ),
            Some(here.join("app.out.heap_san.dylib"))
        );
        assert_eq!(
            companion_destination(
                Path::new("to/app.out"),
                Path::new("/work/slice1"),
                Path::new("/work/slice1.hook_preload.dylib"),
                Some("arm64")
            ),
            Some(here.join("to/app.out.arm64.hook_preload.dylib"))
        );
    }

    /// A library takes its place whole: the one that had the name is replaced, not written
    /// into. (Its other name, here a hard link, keeps what it had.)
    #[test]
    fn a_companion_of_a_universal_binary_takes_its_place_whole() {
        let work = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let final_output = out_dir.path().join("app");
        let before = out_dir.path().join("app.heap_san.dylib");
        let other_name = out_dir.path().join("the library before");
        std::fs::write(&before, "the library before").unwrap();
        std::fs::hard_link(&before, &other_name).unwrap();

        let slice = FatSlice {
            cpu_type: CPU_TYPE_ARM64,
            cpu_subtype: 0,
            offset: 0,
            size: 0,
            align: 14,
        };
        let slice_output = work.path().join("slice0");
        let result = slice_result(&slice_output, false, true);
        std::fs::write(result.preload_lib_path.as_ref().unwrap(), "a new library").unwrap();
        let mut companions = Companions::default();
        companions.record(&result, &slice_output, &final_output, &slice);
        companions.install().unwrap();

        assert_eq!(std::fs::read_to_string(&before).unwrap(), "a new library");
        assert_eq!(
            std::fs::read_to_string(&other_name).unwrap(),
            "the library before"
        );
        let mut names: Vec<_> = std::fs::read_dir(out_dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["app.heap_san.dylib", "the library before"]);
    }

    fn slice_result(slice_output: &Path, hook: bool, heap: bool) -> RewriteResult {
        let named = |suffix: &str| {
            let mut name = slice_output.file_name().unwrap().to_os_string();
            name.push(suffix);
            slice_output.with_file_name(name)
        };
        RewriteResult {
            blocks_instrumented: 1,
            blocks_skipped: 0,
            segment_va: 0,
            segment_size: 0,
            output_path: Some(slice_output.to_path_buf()),
            heap_san_intercepted: 0,
            preload_lib_path: heap.then(|| named(".heap_san.dylib")),
            sidecar_san_lib_path: None,
            persistent_mode: false,
            hooks_applied: 0,
            hook_preload_lib_path: hook.then(|| named(".hook_preload.dylib")),
            hook_plan: None,
            patch_plan: Vec::new(),
        }
    }

    #[test]
    fn test_companions_are_kept_once_per_kind_and_per_architecture() {
        let work = tempfile::tempdir().unwrap();
        let out_dir = tempfile::tempdir().unwrap();
        let final_output = out_dir.path().join("app");
        let slices = [
            FatSlice {
                cpu_type: CPU_TYPE_X86_64,
                cpu_subtype: 3,
                offset: 0,
                size: 0,
                align: 12,
            },
            FatSlice {
                cpu_type: CPU_TYPE_ARM64,
                cpu_subtype: 0,
                offset: 0,
                size: 0,
                align: 14,
            },
        ];
        let mut companions = Companions::default();
        for (i, slice) in slices.iter().enumerate() {
            let slice_output = work.path().join(format!("slice{i}"));
            let result = slice_result(&slice_output, true, true);
            for lib in [&result.preload_lib_path, &result.hook_preload_lib_path] {
                std::fs::write(lib.as_ref().unwrap(), format!("slice {i}")).unwrap();
            }
            companions.record(&result, &slice_output, &final_output, slice);
        }
        companions.install().unwrap();

        // The sanitiser library is one file (from the first slice) ...
        let heap = companions.heap_san.clone().unwrap();
        assert_eq!(heap, out_dir.path().join("app.heap_san.dylib"));
        assert_eq!(std::fs::read_to_string(&heap).unwrap(), "slice 0");
        // ... the hook library one per architecture, with that slice's contents.
        for (arch, i) in [("x86_64", 0), ("arm64", 1)] {
            let lib = out_dir
                .path()
                .join(format!("app.{arch}.hook_preload.dylib"));
            assert_eq!(std::fs::read_to_string(lib).unwrap(), format!("slice {i}"));
        }
        // The reported hook library is the host's when the host is one of the slices.
        let host = host_cpu_type().and_then(|h| slices.iter().position(|s| s.cpu_type == h));
        let reported = companions.hook_preload.unwrap();
        let want = match host {
            Some(1) => "app.arm64.hook_preload.dylib",
            _ => "app.x86_64.hook_preload.dylib",
        };
        assert_eq!(reported, out_dir.path().join(want));
        // Nothing but the three libraries was created.
        assert_eq!(std::fs::read_dir(out_dir.path()).unwrap().count(), 3);
    }
}
