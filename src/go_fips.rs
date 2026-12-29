//! The self-check of a Go program in FIPS 140 mode.
//!
//! A Go program (Go 1.24 and later) carries a record that its linker made, `go:fipsinfo`: a
//! sum over the code and the data of its cryptographic module, and where those lie. With
//! `GODEBUG=fips140=on`, or built to run that way, the program makes the sum again at its
//! start, from its memory, and ends with `fips140: verification mismatch` if the two
//! differ. A patch in that code changes the sum: a rewritten program ended at its start in
//! that mode.
//!
//! The linker makes the sum when it has written the file, from the file, and once more
//! when another linker has put the file together. The rewrite is one more step that
//! changes the code, so it makes the sum again in the same way, as its last step. It does
//! that only where it reads the record as the linker wrote it: where the sum of the file as
//! it came, made that way, is the one that stands in the record.

use goblin::Object;

/// What the record begins with.
const MAGIC: &[u8; 16] = b"\xff Go fipsinfo \xff\x00";
/// How long the sum is: it follows the magic.
const SUM_LEN: usize = 32;
/// What the sum is made over first.
const HEADER: &[u8] = b"go fips object v1\n";
/// The parts that the sum is made over: the code, the read-only data, and the data without
/// and with pointers. Behind the sum the record holds its own address and then, for each
/// part, where it begins and where it ends.
const PARTS: usize = 4;

/// What is known of the self-check of a file before it is rewritten.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelfCheck {
    /// The file has no record of one: it is no Go program, or one of a Go before 1.24. Or
    /// its linker left the sum empty, and the program does not run in that mode at all.
    Absent,
    /// The record is read as the linker wrote it. It lies at this address.
    Understood { record: u64 },
    /// There is a record, and it is not read as the linker wrote it: why.
    NotUnderstood(&'static str),
}

/// The bits of a pointer of the record that are its address. In a Mach-O file that another
/// linker put together, the high bits say how the loader is to change the pointer (a chain
/// of fixups), and the rest may count from the start of the image: the Go linker clears
/// those bits and goes by how far a pointer is from the one that the record holds to
/// itself. No program has an address with one of them set.
const ADDRESS_BITS: u64 = (1 << 48) - 1;

/// Where the bytes of a file that are loaded lie in it: the address, the offset in the
/// file and the length in the file of every piece.
struct Image {
    pieces: Vec<(u64, u64, u64)>,
}

impl Image {
    fn of(data: &[u8]) -> Option<Self> {
        match Object::parse(data).ok()? {
            Object::Elf(elf) => Some(Self {
                pieces: elf
                    .program_headers
                    .iter()
                    .filter(|ph| ph.p_type == goblin::elf::program_header::PT_LOAD)
                    .map(|ph| (ph.p_vaddr, ph.p_offset, ph.p_filesz))
                    .collect(),
            }),
            // (A program for 32-bit Windows has no such record: the Go toolchain makes
            // none there.)
            Object::PE(pe) if pe.is_64 => Some(Self {
                pieces: pe
                    .sections
                    .iter()
                    .map(|section| {
                        (
                            pe.image_base.saturating_add(section.virtual_address.into()),
                            section.pointer_to_raw_data.into(),
                            section.size_of_raw_data.into(),
                        )
                    })
                    .collect(),
            }),
            Object::Mach(goblin::mach::Mach::Binary(macho)) => Some(Self {
                pieces: macho
                    .segments
                    .iter()
                    .map(|segment| (segment.vmaddr, segment.fileoff, segment.filesize))
                    .collect(),
            }),
            _ => None,
        }
    }

    /// The address of the byte at `offset` of the file.
    fn address_of(&self, offset: usize) -> Option<u64> {
        let offset = offset as u64;
        self.pieces.iter().find_map(|&(va, at, len)| {
            let within = offset.checked_sub(at).filter(|&within| within < len)?;
            va.checked_add(within)
        })
    }

    /// Where the bytes lie in the file that are loaded from the address `start` up to
    /// `end`. They are of one piece, as the Go linker asks of every part, and may end
    /// where the piece ends.
    fn range_of(&self, start: u64, end: u64) -> Option<std::ops::Range<usize>> {
        self.pieces.iter().find_map(|&(va, at, len)| {
            let from = at.checked_add(start.checked_sub(va)?)?;
            let to = at.checked_add(end.checked_sub(va).filter(|&to| to <= len)?)?;
            Some(usize::try_from(from).ok()?..usize::try_from(to).ok()?)
        })
    }
}

/// The record of the self-check in a file.
struct Record {
    /// The address at which the record is loaded.
    address: u64,
    /// Whether the pointer that the record holds to itself leads there.
    names_itself: bool,
    /// Where the sum stands in the file.
    sum_at: usize,
    /// Where each part begins and ends, by address.
    parts: [(u64, u64); PARTS],
}

/// The record at `at` of the file, where the magic stands, if the place is loaded. What
/// it names is taken by how far it is from the record itself.
fn record_at(data: &[u8], image: &Image, at: usize) -> Option<Record> {
    let address = image.address_of(at)?;
    let pointers = data.get(at + MAGIC.len() + SUM_LEN..)?;
    let pointer = |index: usize| -> Option<u64> {
        let bytes = pointers.get(index * 8..)?.first_chunk::<8>()?;
        Some(u64::from_le_bytes(*bytes) & ADDRESS_BITS)
    };
    let itself = pointer(0)?;
    let named = |index: usize| -> Option<u64> {
        Some(address.wrapping_add(pointer(index)?.wrapping_sub(itself)))
    };
    let mut parts = [(0, 0); PARTS];
    for (index, part) in parts.iter_mut().enumerate() {
        *part = (named(1 + 2 * index)?, named(2 + 2 * index)?);
    }
    // The pointer is the address of the record or, where the pointers of a file count
    // from the start of its image, how far that is from where the file begins.
    let names_itself = itself == address
        || image
            .address_of(0)
            .is_some_and(|start| itself == address.wrapping_sub(start));
    Some(Record {
        address,
        names_itself,
        sum_at: at + MAGIC.len(),
        parts,
    })
}

/// The sum as the Go linker makes it: an HMAC-SHA-256 with a key of 32 zero bytes over a
/// header and, for each part, its length (eight bytes, the high one first) and its bytes.
/// None if a part does not lie in the file.
fn sum(data: &[u8], image: &Image, record: &Record) -> Option<[u8; SUM_LEN]> {
    let mut hmac = Hmac::new(&[0; 32]);
    hmac.update(HEADER);
    for &(start, end) in &record.parts {
        let bytes = data.get(image.range_of(start, end)?)?;
        hmac.update(&(bytes.len() as u64).to_be_bytes());
        hmac.update(bytes);
    }
    Some(hmac.finish())
}

/// Where the magic stands in a file.
fn magic_in(data: &[u8]) -> impl Iterator<Item = usize> + '_ {
    let mut from = 0;
    std::iter::from_fn(move || {
        while let Some(at) = data.get(from..)?.iter().position(|&b| b == MAGIC[0]) {
            let at = from + at;
            from = at + 1;
            if data[at..].starts_with(MAGIC) {
                return Some(at);
            }
        }
        None
    })
}

/// What is known of the self-check of `data`, the file as it came.
///
/// The record is where the magic stands and the sum behind it is the one that this makes
/// of the file. Where the magic stands with another sum, it is a record that is not
/// understood if it holds a pointer to itself, as every record does. Otherwise it is no
/// record: the same sixteen bytes stand in the data of a program that deals with such
/// records, as the Go linker does, and as this program does.
pub fn self_check(data: &[u8]) -> SelfCheck {
    // (The file is read as a program when the magic is found in it: most have none.)
    let mut image = None;
    let mut seen = false;
    for at in magic_in(data) {
        let Some(image) = image.get_or_insert_with(|| Image::of(data)) else {
            return SelfCheck::Absent;
        };
        let Some(record) = record_at(data, image, at) else {
            continue;
        };
        let stored = &data[record.sum_at..record.sum_at + SUM_LEN];
        if stored.iter().all(|&b| b == 0) {
            continue;
        }
        if sum(data, image, &record).is_some_and(|made| made == stored) {
            return SelfCheck::Understood {
                record: record.address,
            };
        }
        seen |= record.names_itself;
    }
    if seen {
        SelfCheck::NotUnderstood("its sum is not the one that this makes of the file")
    } else {
        SelfCheck::Absent
    }
}

/// Make the sum of the self-check again for `image`, a file that was rewritten, whose
/// record lies at the address `record` and was understood before. Says whether the sum
/// changed.
pub fn renew(image: &mut [u8], record: u64) -> Result<bool, &'static str> {
    let layout = Image::of(image).ok_or("the rewritten file is not read")?;
    let record = magic_in(image)
        .find(|&at| layout.address_of(at) == Some(record))
        .and_then(|at| record_at(image, &layout, at))
        .ok_or("the record is not where it was")?;
    let made = sum(image, &layout, &record)
        .ok_or("a part that the record names does not lie in the rewritten file")?;
    let stored = &mut image[record.sum_at..record.sum_at + SUM_LEN];
    let changed = *stored != made;
    stored.copy_from_slice(&made);
    Ok(changed)
}

/// SHA-256 (FIPS 180-4): the one hash that the rewrite needs.
struct Sha256 {
    state: [u32; 8],
    block: [u8; 64],
    filled: usize,
    length: u64,
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            block: [0; 64],
            filled: 0,
            length: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.length = self.length.wrapping_add(data.len() as u64);
        while !data.is_empty() {
            let take = (64 - self.filled).min(data.len());
            self.block[self.filled..self.filled + take].copy_from_slice(&data[..take]);
            self.filled += take;
            data = &data[take..];
            if self.filled == 64 {
                self.compress();
                self.filled = 0;
            }
        }
    }

    fn finish(mut self) -> [u8; 32] {
        let bits = self.length.wrapping_mul(8);
        self.update(&[0x80]);
        while self.filled != 56 {
            self.update(&[0]);
        }
        self.update(&bits.to_be_bytes());
        let mut out = [0; 32];
        for (bytes, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.state) {
            *bytes = word.to_be_bytes();
        }
        out
    }

    fn compress(&mut self) {
        let mut w = [0u32; 64];
        for (word, bytes) in w.iter_mut().zip(self.block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(*bytes);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choose = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(choose)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (state, value) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *state = state.wrapping_add(value);
        }
    }
}

/// HMAC-SHA-256 (RFC 2104).
struct Hmac {
    inner: Sha256,
    outer: Sha256,
}

impl Hmac {
    fn new(key: &[u8]) -> Self {
        let mut block = [0u8; 64];
        if key.len() > block.len() {
            let mut hash = Sha256::new();
            hash.update(key);
            block[..32].copy_from_slice(&hash.finish());
        } else {
            block[..key.len()].copy_from_slice(key);
        }
        let mut inner = Sha256::new();
        inner.update(&block.map(|b| b ^ 0x36));
        let mut outer = Sha256::new();
        outer.update(&block.map(|b| b ^ 0x5c));
        Self { inner, outer }
    }

    fn update(&mut self, data: &[u8]) {
        self.inner.update(data);
    }

    fn finish(mut self) -> [u8; 32] {
        self.outer.update(&self.inner.finish());
        self.outer.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn unhex(text: &str) -> [u8; 32] {
        let mut out = [0; 32];
        for (byte, pair) in out.iter_mut().zip(text.as_bytes().as_chunks::<2>().0) {
            *byte = u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap();
        }
        out
    }

    fn sha256(data: &[u8]) -> String {
        let mut hash = Sha256::new();
        hash.update(data);
        hex(&hash.finish())
    }

    fn hmac(key: &[u8], data: &[u8]) -> String {
        let mut hmac = Hmac::new(key);
        hmac.update(data);
        hex(&hmac.finish())
    }

    /// The answers of FIPS 180-4 and of another implementation: an empty message, one
    /// block, a message whose padding takes a block of its own, and many blocks.
    #[test]
    fn sha256_gives_the_known_answers() {
        assert_eq!(
            sha256(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256(&[b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    /// What is hashed in pieces is hashed as a whole, wherever the pieces end.
    #[test]
    fn sha256_in_pieces_is_sha256_of_the_whole() {
        let data: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
        let whole = sha256(&data);
        for cut in [1, 55, 56, 63, 64, 65, 119, 128, 299] {
            let mut hash = Sha256::new();
            hash.update(&data[..cut]);
            hash.update(&data[cut..]);
            assert_eq!(hex(&hash.finish()), whole, "cut at {cut}");
        }
    }

    /// Cases 1, 2 and 6 of RFC 4231 (a short key, a key of text, a key longer than a
    /// block), and the key and the header of the Go linker.
    #[test]
    fn hmac_gives_the_known_answers() {
        assert_eq!(
            hmac(&[0x0b; 20], b"Hi There"),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        assert_eq!(
            hmac(b"Jefe", b"what do ya want for nothing?"),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert_eq!(
            hmac(
                &[0xaa; 131],
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            ),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
        assert_eq!(
            hmac(&[0; 32], HEADER),
            "c718edf6385616dec86265de665e41c597676fab0daa4344256d667fa1d36065"
        );
    }

    /// Where the test files are loaded.
    const BASE: u64 = 0x40_0000;
    /// Where their record lies in them.
    const RECORD: usize = 0x140;
    /// The sum of the four parts of the test files, made by another implementation.
    const SUM: &str = "c072dd46abbd44c55354d22928a817ddfdf1bc841578c59606138debe95d5321";
    /// The same with the code changed as [`patch`] changes it.
    const SUM_PATCHED: &str = "6f02ffcecace673a002a88b9914101d7e8df20f1c6106451f544882788791805";

    /// The four parts and, at [`RECORD`], the record with `sum`, in a file of 0x1b8 bytes
    /// whose first 0x100 are left for its headers. `pointer` makes of an address what
    /// stands in the file.
    fn body(sum: &[u8; 32], pointer: impl Fn(u64) -> u64) -> Vec<u8> {
        let mut file = vec![0u8; 0x1b8];
        file[0x100..0x110].copy_from_slice(b"CODECODECODECODE");
        file[0x110..0x118].copy_from_slice(b"readonly");
        file[0x120..0x124].copy_from_slice(b"data");
        file[0x130] = b'd';
        file[RECORD..RECORD + 16].copy_from_slice(MAGIC);
        file[RECORD + 16..RECORD + 48].copy_from_slice(sum);
        let addresses = [
            0x140, 0x100, 0x110, 0x110, 0x118, 0x120, 0x124, 0x130, 0x131,
        ];
        for (index, offset) in addresses.into_iter().enumerate() {
            let at = RECORD + 48 + index * 8;
            file[at..at + 8].copy_from_slice(&pointer(BASE + offset).to_le_bytes());
        }
        file
    }

    /// An ELF file of one loaded piece.
    fn elf(sum: &[u8; 32]) -> Vec<u8> {
        let mut file = body(sum, |address| address);
        let len = file.len() as u64;
        file[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        file[0x10..0x12].copy_from_slice(&2u16.to_le_bytes()); // an executable
        file[0x12..0x14].copy_from_slice(&62u16.to_le_bytes()); // x86-64
        file[0x14..0x18].copy_from_slice(&1u32.to_le_bytes());
        file[0x18..0x20].copy_from_slice(&(BASE + 0x100).to_le_bytes());
        file[0x20..0x28].copy_from_slice(&64u64.to_le_bytes()); // the program headers
        file[0x34..0x36].copy_from_slice(&64u16.to_le_bytes());
        file[0x36..0x38].copy_from_slice(&56u16.to_le_bytes());
        file[0x38..0x3a].copy_from_slice(&1u16.to_le_bytes());
        file[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        // One loaded piece: the whole file.
        file[0x40..0x44].copy_from_slice(&1u32.to_le_bytes());
        file[0x44..0x48].copy_from_slice(&7u32.to_le_bytes());
        file[0x50..0x58].copy_from_slice(&BASE.to_le_bytes());
        file[0x58..0x60].copy_from_slice(&BASE.to_le_bytes());
        file[0x60..0x68].copy_from_slice(&len.to_le_bytes());
        file[0x68..0x70].copy_from_slice(&len.to_le_bytes());
        file[0x70..0x78].copy_from_slice(&0x1000u64.to_le_bytes());
        file
    }

    /// A Mach-O file of one segment. `pointer` makes of an address what stands in the
    /// file.
    fn macho(sum: &[u8; 32], pointer: impl Fn(u64) -> u64) -> Vec<u8> {
        let mut file = body(sum, pointer);
        let len = file.len() as u64;
        let header: [u32; 8] = [0xfeed_facf, 0x0100_0007, 3, 2, 1, 72, 0, 0];
        for (index, word) in header.into_iter().enumerate() {
            file[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        // LC_SEGMENT_64: the whole file, at BASE.
        file[0x20..0x24].copy_from_slice(&0x19u32.to_le_bytes());
        file[0x24..0x28].copy_from_slice(&72u32.to_le_bytes());
        file[0x28..0x2e].copy_from_slice(b"__DATA");
        file[0x38..0x40].copy_from_slice(&BASE.to_le_bytes());
        file[0x40..0x48].copy_from_slice(&len.to_le_bytes());
        file[0x50..0x58].copy_from_slice(&len.to_le_bytes());
        file[0x58..0x5c].copy_from_slice(&7u32.to_le_bytes());
        file[0x5c..0x60].copy_from_slice(&3u32.to_le_bytes());
        file
    }

    /// What a patch does to the code of the test files.
    fn patch(file: &mut [u8]) {
        file[0x104..0x108].copy_from_slice(b"code");
    }

    fn stored(file: &[u8]) -> String {
        hex(&file[RECORD + 16..RECORD + 48])
    }

    const UNDERSTOOD: SelfCheck = SelfCheck::Understood {
        record: BASE + RECORD as u64,
    };

    #[test]
    fn the_record_is_understood_where_its_sum_is_the_one_made_of_the_file() {
        assert_eq!(self_check(&elf(&unhex(SUM))), UNDERSTOOD);
        // Another sum: a Go that makes it in another way, or a file that was changed.
        assert_eq!(
            self_check(&elf(&unhex(SUM_PATCHED))),
            SelfCheck::NotUnderstood("its sum is not the one that this makes of the file")
        );
        // A part that does not lie in the file.
        let mut file = elf(&unhex(SUM));
        file[RECORD + 48 + 16..RECORD + 48 + 24].copy_from_slice(&(BASE + 0x2000).to_le_bytes());
        assert!(matches!(self_check(&file), SelfCheck::NotUnderstood(_)));
        // A part that ends in front of where it begins.
        let mut file = elf(&unhex(SUM));
        file[RECORD + 48 + 16..RECORD + 48 + 24].copy_from_slice(&(BASE + 0x0f0).to_le_bytes());
        assert!(matches!(self_check(&file), SelfCheck::NotUnderstood(_)));
    }

    #[test]
    fn a_file_without_a_record_has_no_self_check() {
        // The linker left the sum empty.
        assert_eq!(self_check(&elf(&[0; 32])), SelfCheck::Absent);
        // No magic: its last byte is another, and all else is as in a record.
        let mut file = elf(&unhex(SUM));
        file[RECORD + 15] = 1;
        assert_eq!(self_check(&file), SelfCheck::Absent);
        // The magic where nothing is loaded: behind the end of the piece.
        let mut file = elf(&unhex(SUM));
        file[0x60..0x68].copy_from_slice(&0x140u64.to_le_bytes());
        assert_eq!(self_check(&file), SelfCheck::Absent);
        // The record cut short.
        let file = elf(&unhex(SUM));
        assert_eq!(self_check(&file[..0x1b0]), SelfCheck::Absent);
        // No program at all.
        assert_eq!(
            self_check(b"\xff Go fipsinfo \xff\x00 and nothing else"),
            SelfCheck::Absent
        );
        assert_eq!(self_check(b""), SelfCheck::Absent);
    }

    /// The Go linker has the magic in its data as well as in its record. What follows it
    /// there is no record, with the record and without it: a record holds a pointer to
    /// itself.
    #[test]
    fn the_same_bytes_elsewhere_are_not_the_record() {
        let mut file = elf(&unhex(SUM));
        file[0xc0..0xd0].copy_from_slice(MAGIC);
        file[0xd0..0xf0].copy_from_slice(&[7; 32]);
        assert_eq!(self_check(&file), UNDERSTOOD);
        // The record is found again among them, by its address.
        patch(&mut file);
        assert_eq!(renew(&mut file, BASE + RECORD as u64), Ok(true));
        assert_eq!(stored(&file), SUM_PATCHED);
        file[RECORD + 15] = 1;
        assert_eq!(self_check(&file), SelfCheck::Absent);
    }

    /// A part lies in one piece of the file, as the Go linker asks of it: it may end where
    /// the piece ends, and it does not go on into what follows the piece in the file.
    #[test]
    fn a_part_is_of_one_piece_and_may_end_where_the_piece_ends() {
        // The code alone is loaded once more, at another address, and the record names it
        // there: the header of that piece stands in front of the one of the whole file.
        const CODE: u64 = BASE + 0x1000;
        let mut file = elf(&unhex(SUM));
        file.copy_within(0x40..0x78, 0x78);
        file[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes());
        file[0x48..0x50].copy_from_slice(&0x100u64.to_le_bytes());
        file[0x50..0x58].copy_from_slice(&CODE.to_le_bytes());
        file[0x60..0x68].copy_from_slice(&0x10u64.to_le_bytes());
        file[0x68..0x70].copy_from_slice(&0x10u64.to_le_bytes());
        let code = RECORD + 48 + 8;
        file[code..code + 8].copy_from_slice(&CODE.to_le_bytes());
        file[code + 8..code + 16].copy_from_slice(&(CODE + 0x10).to_le_bytes());
        assert_eq!(self_check(&file), UNDERSTOOD);
        // Eight bytes more follow the piece in the file, and are not of it.
        file[code + 8..code + 16].copy_from_slice(&(CODE + 0x18).to_le_bytes());
        assert_eq!(
            renew(&mut file, BASE + RECORD as u64),
            Err("a part that the record names does not lie in the rewritten file")
        );
    }

    #[test]
    fn the_sum_is_made_again_for_a_file_that_was_changed() {
        let mut file = elf(&unhex(SUM));
        let record = BASE + RECORD as u64;
        // Nothing changed: the sum stays.
        assert_eq!(renew(&mut file, record), Ok(false));
        assert_eq!(stored(&file), SUM);
        patch(&mut file);
        assert_eq!(renew(&mut file, record), Ok(true));
        assert_eq!(stored(&file), SUM_PATCHED);
        assert_eq!(self_check(&file), UNDERSTOOD);
        // The record is looked for where it was, and nowhere else.
        assert_eq!(
            renew(&mut file, record + 8),
            Err("the record is not where it was")
        );
        assert_eq!(
            renew(&mut file, BASE + 0x4000),
            Err("the record is not where it was")
        );
        assert_eq!(stored(&file), SUM_PATCHED);
        // What stands at that address is no longer the record, though all behind its first
        // bytes is as in one: nothing is written there.
        let mut other = elf(&unhex(SUM));
        patch(&mut other);
        other[RECORD + 15] = 1;
        assert_eq!(
            renew(&mut other, record),
            Err("the record is not where it was")
        );
        assert_eq!(stored(&other), SUM);
        // A part that no longer lies in the file.
        file[RECORD + 48 + 16..RECORD + 48 + 24].copy_from_slice(&(BASE + 0x2000).to_le_bytes());
        assert_eq!(
            renew(&mut file, record),
            Err("a part that the record names does not lie in the rewritten file")
        );
        assert_eq!(
            renew(&mut [0u8; 64], record),
            Err("the rewritten file is not read")
        );
    }

    /// In a Mach-O file that another linker put together, a pointer counts from the start
    /// of the image and has bits on top that are for the loader. The parts are found by
    /// how far they are from the record, as the Go linker finds them.
    #[test]
    fn a_mach_o_file_is_read_by_how_far_its_parts_are_from_the_record() {
        // Addresses as they are.
        assert_eq!(
            self_check(&macho(&unhex(SUM), |address| address)),
            UNDERSTOOD
        );
        // From the start of the image, with the bits of a chain on top: how far it is to
        // the next pointer of the chain, which is not the same for every pointer.
        let chained = |address: u64| (address - BASE) | (address & 0x1f) << 51;
        let mut file = macho(&unhex(SUM), chained);
        assert_eq!(self_check(&file), UNDERSTOOD);
        // With another sum it is a record all the same: its pointer to itself says so.
        assert!(matches!(
            self_check(&macho(&unhex(SUM_PATCHED), chained)),
            SelfCheck::NotUnderstood(_)
        ));
        patch(&mut file);
        assert_eq!(renew(&mut file, BASE + RECORD as u64), Ok(true));
        assert_eq!(stored(&file), SUM_PATCHED);
    }

    /// Two pieces that are loaded one right behind the other and do not lie so in the
    /// file: the second begins at the address where the first ends, and what is loaded
    /// there is the start of the second.
    #[test]
    fn a_piece_ends_in_front_of_the_address_at_which_the_next_begins() {
        // The first 0x80 bytes of the file at BASE + 0x1000, and what begins at 0x100 right
        // behind them, at BASE + 0x1080.
        const MOVED: u64 = 0xf80;
        let mut file = elf(&unhex(SUM));
        file.copy_within(0x40..0x78, 0x78);
        file[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes());
        file[0x50..0x58].copy_from_slice(&(BASE + 0x1000).to_le_bytes());
        file[0x60..0x68].copy_from_slice(&0x80u64.to_le_bytes());
        file[0x68..0x70].copy_from_slice(&0x80u64.to_le_bytes());
        file[0x80..0x88].copy_from_slice(&0x100u64.to_le_bytes());
        file[0x88..0x90].copy_from_slice(&(BASE + 0x1080).to_le_bytes());
        file[0x98..0xa0].copy_from_slice(&0xb8u64.to_le_bytes());
        file[0xa0..0xa8].copy_from_slice(&0xb8u64.to_le_bytes());
        for index in 0..9 {
            let at = RECORD + 48 + index * 8;
            let was = u64::from_le_bytes(file[at..at + 8].try_into().unwrap());
            file[at..at + 8].copy_from_slice(&(was + MOVED).to_le_bytes());
        }
        let record = BASE + MOVED + RECORD as u64;
        assert_eq!(self_check(&file), SelfCheck::Understood { record });
        patch(&mut file);
        assert_eq!(renew(&mut file, record), Ok(true));
        assert_eq!(stored(&file), SUM_PATCHED);
    }

    /// An ELF file names more than what is loaded: a note, here, whose header says that
    /// the same addresses lie elsewhere in the file. Only what is loaded counts.
    #[test]
    fn only_the_loaded_pieces_of_an_elf_file_say_where_its_bytes_lie() {
        let mut file = elf(&unhex(SUM));
        // The header of the loaded piece moves behind that of a note.
        file.copy_within(0x40..0x78, 0x78);
        file[0x38..0x3a].copy_from_slice(&2u16.to_le_bytes());
        file[0x40..0x44].copy_from_slice(&4u32.to_le_bytes()); // PT_NOTE
        file[0x48..0x50].copy_from_slice(&0u64.to_le_bytes()); // at the start of the file
        file[0x50..0x58].copy_from_slice(&(BASE + 0x100).to_le_bytes());
        file[0x60..0x68].copy_from_slice(&0x100u64.to_le_bytes());
        assert_eq!(self_check(&file), UNDERSTOOD);
    }
}
