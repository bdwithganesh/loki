//! Minimal, hardened ZIP archive reader for PyTorch `torch.save` checkpoints.
//!
//! Supports stored (method 0, zero-copy mmap slices) and raw deflate (method 8,
//! via pure-Rust `flate2`) members, ZIP64 archives, strict central-directory
//! validation, CRC32 verification, encryption/multi-disk rejection, path
//! traversal rejection and zip-bomb limits. No member is ever written to disk;
//! all parsing works on a read-only mmap with checked arithmetic.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::Path;

use flate2::read::DeflateDecoder;
use flate2::Crc;
use loki_gguf::{Backing, GgufError};

use crate::error::{io_at, FormatError};

const EOCD_SIG: u32 = 0x0605_4b50;
const ZIP64_EOCD_SIG: u32 = 0x0606_4b50;
const ZIP64_LOCATOR_SIG: u32 = 0x0706_4b50;
const CENTRAL_SIG: u32 = 0x0201_4b50;
const LOCAL_SIG: u32 = 0x0403_4b50;
const ZIP64_EXTRA_ID: u16 = 0x0001;
/// Maximum EOCD search window: 22-byte fixed record + 65535-byte comment.
const MAX_EOCD_SEARCH: u64 = 22 + 65_535;
pub const MAX_ZIP_MEMBERS: usize = 100_000;
const MAX_MEMBER_NAME: usize = 8_192;
/// Absolute cap on total uncompressed bytes across all members (128 GiB).
const MAX_TOTAL_UNCOMPRESSED: u64 = 128 << 30;
/// Allowance over `4 * file_len` for the archive total size cap.
const TOTAL_SLACK: u64 = 1 << 30;
/// Per-entry ratio guard: `uncompressed <= 1000 * compressed + 1 MiB`.
const RATIO_MULTIPLIER: u128 = 1000;
const RATIO_SLACK: u128 = 1 << 20;

fn zip_err(member: impl Into<String>, detail: impl Into<String>) -> FormatError {
    FormatError::Zip {
        member: member.into(),
        detail: detail.into(),
    }
}

fn rd_u16(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn rd_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn rd_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

/// One validated central-directory entry.
#[derive(Debug, Clone)]
pub struct ZipMember {
    pub name: String,
    pub method: u16,
    pub crc32: u32,
    pub comp_size: u64,
    pub uncomp_size: u64,
    /// Absolute offset of the member payload in the archive file.
    pub data_start: u64,
}

/// A validated ZIP archive backed by a read-only mmap.
pub struct ZipArchive {
    path: std::path::PathBuf,
    backing: Backing,
    file_len: u64,
    members: Vec<ZipMember>,
    index: HashMap<String, usize>,
}

impl std::fmt::Debug for ZipArchive {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZipArchive")
            .field("path", &self.path)
            .field("file_len", &self.file_len)
            .field("members", &self.members.len())
            .finish()
    }
}

fn validate_member_name(name_bytes: &[u8]) -> Result<String, String> {
    if name_bytes.is_empty() {
        return Err("empty member name".into());
    }
    if name_bytes.len() > MAX_MEMBER_NAME {
        return Err(format!(
            "member name length {} exceeds limit {MAX_MEMBER_NAME}",
            name_bytes.len()
        ));
    }
    let name = std::str::from_utf8(name_bytes)
        .map_err(|_| "member name is not valid UTF-8".to_string())?;
    if name.contains('\0') {
        return Err("member name contains a NUL byte".into());
    }
    if name.contains('\\') {
        return Err(format!("member name '{name}' contains a backslash"));
    }
    if name.starts_with('/') {
        return Err(format!("member name '{name}' is absolute"));
    }
    if name.len() >= 2 && name.as_bytes()[1] == b':' {
        return Err(format!("member name '{name}' has a drive prefix"));
    }
    for comp in name.split('/') {
        if comp.is_empty() || comp == "." || comp == ".." {
            return Err(format!(
                "member name '{name}' contains a forbidden path component"
            ));
        }
    }
    Ok(name.to_string())
}

fn crc_of_slice(data: &[u8]) -> u32 {
    let mut crc = Crc::new();
    crc.update(data);
    crc.sum()
}

/// Stream-decompress a raw-deflate payload, returning its bytes when
/// `collect` is set. Always verifies declared size and CRC32.
fn deflate_member(
    compressed: &[u8],
    uncomp_size: u64,
    expected_crc: u32,
    member: &str,
    collect: bool,
) -> Result<Option<Vec<u8>>, FormatError> {
    let uncomp_usize = usize::try_from(uncomp_size).map_err(|_| FormatError::Limits {
        what: format!("uncompressed size of zip member '{member}'"),
        limit: usize::MAX as u64,
    })?;
    let mut out = if collect {
        Some(Vec::with_capacity(uncomp_usize.min(64 << 20)))
    } else {
        None
    };
    let mut decoder = DeflateDecoder::new(compressed);
    let mut buf = [0u8; 64 * 1024];
    let mut crc = Crc::new();
    let mut total: u64 = 0;
    loop {
        let n = decoder.read(&mut buf).map_err(|e| {
            zip_err(
                member,
                format!("deflate stream error after {total} bytes: {e}"),
            )
        })?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > uncomp_size {
            return Err(zip_err(
                member,
                format!(
                    "decompressed data exceeds declared size {uncomp_size} bytes (zip bomb guard)"
                ),
            ));
        }
        crc.update(&buf[..n]);
        if let Some(out) = out.as_mut() {
            out.extend_from_slice(&buf[..n]);
        }
    }
    if total != uncomp_size {
        return Err(zip_err(
            member,
            format!("decompressed size {total} does not match declared size {uncomp_size}"),
        ));
    }
    let actual = crc.sum();
    if actual != expected_crc {
        return Err(zip_err(
            member,
            format!("CRC32 mismatch: expected {expected_crc:#010x}, computed {actual:#010x}"),
        ));
    }
    Ok(out)
}

impl ZipArchive {
    /// Open and validate a ZIP archive's structure (EOCD/ZIP64, central and
    /// local headers, member names and bounds). Member payloads are NOT read
    /// or decompressed here; [`ZipArchive::read_member`] and
    /// [`ZipArchive::verify_member`] perform declared-size and CRC32 checks
    /// when payload data is actually accessed.
    pub fn open(path: &Path) -> Result<Self, FormatError> {
        Self::open_internal(path)
    }

    /// Header-only open (identical structural validation to [`ZipArchive::open`]);
    /// provided as the explicit metadata-only entry point for inspection.
    pub fn open_metadata(path: &Path) -> Result<Self, FormatError> {
        Self::open_internal(path)
    }

    fn open_internal(path: &Path) -> Result<Self, FormatError> {
        let path = path.to_path_buf();
        let backing = match Backing::open(&path) {
            Ok(b) => b,
            Err(GgufError::Io(e)) => return Err(io_at(&path, e)),
            Err(GgufError::UnexpectedEof(_)) => {
                return Err(zip_err(
                    "<archive>",
                    "file is empty or truncated (not a ZIP archive)",
                ))
            }
            Err(e) => return Err(zip_err("<archive>", e.to_string())),
        };
        let bytes = backing.as_slice();
        let file_len = backing.len() as u64;
        if file_len < 22 {
            return Err(zip_err(
                "<archive>",
                format!("file is too short ({file_len} bytes) for a ZIP archive"),
            ));
        }

        // Locate the end-of-central-directory record in the final 65,557 bytes.
        let tail_start = file_len - MAX_EOCD_SEARCH.min(file_len);
        let tail = &bytes[tail_start as usize..];
        let mut eocd_rel: Option<usize> = None;
        let mut i = tail.len().saturating_sub(22);
        loop {
            if rd_u32(tail, i) == EOCD_SIG {
                let comment_len = rd_u16(tail, i + 20) as usize;
                if i + 22 + comment_len == tail.len() {
                    eocd_rel = Some(i);
                    break;
                }
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
        let eocd_pos = tail_start
            + eocd_rel.ok_or_else(|| {
                zip_err(
                    "<archive>",
                    "end-of-central-directory record not found (not a ZIP archive or truncated)",
                )
            })? as u64;
        let eocd = &bytes[eocd_pos as usize..(eocd_pos as usize + 22)];
        let disk_no = rd_u16(eocd, 4);
        let cd_disk = rd_u16(eocd, 6);
        let entries_disk = rd_u16(eocd, 8);
        let entries_total16 = rd_u16(eocd, 10);
        let cd_size32 = rd_u32(eocd, 12);
        let cd_offset32 = rd_u32(eocd, 16);
        if disk_no != 0 || cd_disk != 0 || entries_disk != entries_total16 {
            return Err(zip_err(
                "<archive>",
                "multi-disk ZIP archives are not supported",
            ));
        }

        let need_zip64 =
            entries_total16 == 0xFFFF || cd_size32 == 0xFFFF_FFFF || cd_offset32 == 0xFFFF_FFFF;
        let (entries_total, cd_size, cd_offset, cd_limit) = if need_zip64 {
            let locator_pos = eocd_pos
                .checked_sub(20)
                .ok_or_else(|| zip_err("<archive>", "ZIP64 locator missing before EOCD record"))?;
            let loc = &bytes[locator_pos as usize..(locator_pos as usize + 20)];
            if rd_u32(loc, 0) != ZIP64_LOCATOR_SIG {
                return Err(zip_err(
                    "<archive>",
                    "ZIP64 end-of-central-directory locator not found",
                ));
            }
            let eocd64_disk = rd_u32(loc, 4);
            let eocd64_offset = rd_u64(loc, 8);
            let total_disks = rd_u32(loc, 16);
            if eocd64_disk != 0 || total_disks != 1 {
                return Err(zip_err(
                    "<archive>",
                    "multi-disk ZIP64 archives are not supported",
                ));
            }
            if eocd64_offset
                .checked_add(56)
                .map_or(true, |end| end > locator_pos)
            {
                return Err(zip_err(
                    "<archive>",
                    "ZIP64 EOCD record offset is outside the archive",
                ));
            }
            let rec = &bytes[eocd64_offset as usize..(eocd64_offset as usize + 56)];
            if rd_u32(rec, 0) != ZIP64_EOCD_SIG {
                return Err(zip_err(
                    "<archive>",
                    "invalid ZIP64 end-of-central-directory record signature",
                ));
            }
            let record_size = rd_u64(rec, 4);
            if record_size < 44 {
                return Err(zip_err(
                    "<archive>",
                    format!("invalid ZIP64 EOCD record size {record_size}"),
                ));
            }
            if eocd64_offset
                .checked_add(12)
                .and_then(|v| v.checked_add(record_size))
                .map_or(true, |end| end > locator_pos)
            {
                return Err(zip_err(
                    "<archive>",
                    "ZIP64 EOCD record extends past its locator",
                ));
            }
            let d_no = rd_u32(rec, 16);
            let d_cd = rd_u32(rec, 20);
            let e_disk = rd_u64(rec, 24);
            let e_total = rd_u64(rec, 32);
            let size = rd_u64(rec, 40);
            let offset = rd_u64(rec, 48);
            if d_no != 0 || d_cd != 0 || e_disk != e_total {
                return Err(zip_err(
                    "<archive>",
                    "multi-disk ZIP64 archives are not supported",
                ));
            }
            (e_total, size, offset, eocd64_offset)
        } else {
            (
                entries_total16 as u64,
                cd_size32 as u64,
                cd_offset32 as u64,
                eocd_pos,
            )
        };
        if entries_total > MAX_ZIP_MEMBERS as u64 {
            return Err(FormatError::Limits {
                what: format!("ZIP member count in {}", path.display()),
                limit: MAX_ZIP_MEMBERS as u64,
            });
        }
        let cd_end = cd_offset
            .checked_add(cd_size)
            .ok_or_else(|| zip_err("<archive>", "central directory offset/size overflow"))?;
        if cd_end > cd_limit || cd_end > file_len {
            return Err(zip_err(
                "<archive>",
                format!("central directory range [{cd_offset}, {cd_end}) is outside the archive"),
            ));
        }

        let total_cap = (((file_len as u128) * 4 + TOTAL_SLACK as u128)
            .min(MAX_TOTAL_UNCOMPRESSED as u128)) as u64;

        let mut members: Vec<ZipMember> = Vec::with_capacity(entries_total as usize);
        let mut index: HashMap<String, usize> = HashMap::with_capacity(entries_total as usize);
        let mut seen_names: HashSet<String> = HashSet::with_capacity(entries_total as usize);
        let mut cursor = cd_offset;
        let mut total_uncomp: u64 = 0;
        for n in 0..entries_total {
            if cursor.checked_add(46).map_or(true, |end| end > cd_end) {
                return Err(zip_err(
                    "<archive>",
                    format!("central directory truncated at entry {n}"),
                ));
            }
            let h = &bytes[cursor as usize..(cursor as usize + 46)];
            if rd_u32(h, 0) != CENTRAL_SIG {
                return Err(zip_err(
                    "<archive>",
                    format!("bad central directory signature at entry {n}"),
                ));
            }
            let flags = rd_u16(h, 8);
            let method = rd_u16(h, 10);
            let crc32 = rd_u32(h, 16);
            let comp32 = rd_u32(h, 20);
            let uncomp32 = rd_u32(h, 24);
            let name_len = rd_u16(h, 28) as u64;
            let extra_len = rd_u16(h, 30) as u64;
            let comment_len = rd_u16(h, 32) as u64;
            let disk_start16 = rd_u16(h, 34);
            let local_offset32 = rd_u32(h, 42);
            let var_len = name_len
                .checked_add(extra_len)
                .and_then(|v| v.checked_add(comment_len))
                .ok_or_else(|| zip_err("<archive>", "central directory entry length overflow"))?;
            let entry_end = cursor
                .checked_add(46)
                .and_then(|v| v.checked_add(var_len))
                .ok_or_else(|| zip_err("<archive>", "central directory entry overflow"))?;
            if entry_end > cd_end {
                return Err(zip_err(
                    "<archive>",
                    format!("central directory entry {n} extends past the central directory"),
                ));
            }
            let name_bytes = &bytes[(cursor + 46) as usize..(cursor + 46 + name_len) as usize];
            let name = validate_member_name(name_bytes).map_err(|e| zip_err("<archive>", e))?;
            let extra = &bytes
                [(cursor + 46 + name_len) as usize..(cursor + 46 + name_len + extra_len) as usize];

            let mut comp_size = comp32 as u64;
            let mut uncomp_size = uncomp32 as u64;
            let mut local_offset = local_offset32 as u64;
            let mut disk_start = disk_start16 as u32;
            let need_uncomp = uncomp32 == 0xFFFF_FFFF;
            let need_comp = comp32 == 0xFFFF_FFFF;
            let need_offset = local_offset32 == 0xFFFF_FFFF;
            let need_disk = disk_start16 == 0xFFFF;
            if need_uncomp || need_comp || need_offset || need_disk {
                let mut found = false;
                let mut epos = 0usize;
                while epos + 4 <= extra.len() {
                    let id = rd_u16(extra, epos);
                    let sz = rd_u16(extra, epos + 2) as usize;
                    let data_start = epos + 4;
                    let data_end = data_start
                        .checked_add(sz)
                        .ok_or_else(|| zip_err(&name, "ZIP extra field length overflow"))?;
                    if data_end > extra.len() {
                        return Err(zip_err(&name, "truncated extra field in central directory"));
                    }
                    if id == ZIP64_EXTRA_ID {
                        found = true;
                        let mut p = data_start;
                        if need_uncomp {
                            if p + 8 > data_end {
                                return Err(zip_err(
                                    &name,
                                    "ZIP64 extra field is missing the uncompressed size",
                                ));
                            }
                            uncomp_size = rd_u64(extra, p);
                            p += 8;
                        }
                        if need_comp {
                            if p + 8 > data_end {
                                return Err(zip_err(
                                    &name,
                                    "ZIP64 extra field is missing the compressed size",
                                ));
                            }
                            comp_size = rd_u64(extra, p);
                            p += 8;
                        }
                        if need_offset {
                            if p + 8 > data_end {
                                return Err(zip_err(
                                    &name,
                                    "ZIP64 extra field is missing the local header offset",
                                ));
                            }
                            local_offset = rd_u64(extra, p);
                            p += 8;
                        }
                        if need_disk {
                            if p + 4 > data_end {
                                return Err(zip_err(
                                    &name,
                                    "ZIP64 extra field is missing the disk start",
                                ));
                            }
                            disk_start = rd_u32(extra, p);
                        }
                        break;
                    }
                    epos = data_end;
                }
                if !found {
                    return Err(zip_err(
                        &name,
                        "ZIP64 sentinel values are present but the ZIP64 extra field is missing",
                    ));
                }
            }
            if disk_start != 0 {
                return Err(zip_err(&name, "multi-disk ZIP archives are not supported"));
            }
            if flags & 0x0001 != 0 || flags & 0x0040 != 0 || flags & 0x2000 != 0 || method == 99 {
                return Err(zip_err(&name, "encrypted ZIP members are not supported"));
            }
            if method != 0 && method != 8 {
                return Err(zip_err(
                    &name,
                    format!("unsupported compression method {method} (only stored and deflate)"),
                ));
            }
            if method == 0 && comp_size != uncomp_size {
                return Err(zip_err(
                    &name,
                    format!(
                        "stored member has compressed size {comp_size} but uncompressed size {uncomp_size}"
                    ),
                ));
            }
            let ratio_limit = (comp_size as u128) * RATIO_MULTIPLIER + RATIO_SLACK;
            if (uncomp_size as u128) > ratio_limit {
                return Err(FormatError::Limits {
                    what: format!("uncompressed size of zip member '{name}' (ratio guard)"),
                    limit: ratio_limit.min(u64::MAX as u128) as u64,
                });
            }
            total_uncomp = total_uncomp
                .checked_add(uncomp_size)
                .ok_or_else(|| zip_err("<archive>", "total uncompressed size overflow"))?;
            if total_uncomp > total_cap {
                return Err(FormatError::Limits {
                    what: format!(
                        "total uncompressed size of ZIP archive {} (zip bomb guard)",
                        path.display()
                    ),
                    limit: total_cap,
                });
            }
            if !seen_names.insert(name.clone()) {
                return Err(zip_err(&name, "duplicate member name"));
            }

            // Validate the local file header so metadata cannot point anywhere else.
            let lh_end = local_offset
                .checked_add(30)
                .ok_or_else(|| zip_err(&name, "local header offset overflow"))?;
            if lh_end > cd_offset {
                return Err(zip_err(
                    &name,
                    "local header offset is outside the data area",
                ));
            }
            let lh = &bytes[local_offset as usize..lh_end as usize];
            if rd_u32(lh, 0) != LOCAL_SIG {
                return Err(zip_err(&name, "bad local file header signature"));
            }
            let local_flags = rd_u16(lh, 6);
            let local_method = rd_u16(lh, 8);
            let local_crc = rd_u32(lh, 14);
            let local_name_len = rd_u16(lh, 26) as u64;
            let local_extra_len = rd_u16(lh, 28) as u64;
            if local_flags & 0x0001 != 0 || local_flags & 0x0040 != 0 || local_flags & 0x2000 != 0 {
                return Err(zip_err(&name, "encrypted ZIP members are not supported"));
            }
            if local_method != method {
                return Err(zip_err(
                    &name,
                    format!(
                        "local header compression method {local_method} differs from central directory method {method}"
                    ),
                ));
            }
            if local_flags & 0x0008 == 0 && local_crc != crc32 {
                return Err(zip_err(
                    &name,
                    format!(
                        "local header CRC {local_crc:#010x} differs from central directory CRC {crc32:#010x}"
                    ),
                ));
            }
            let local_name_start = lh_end;
            let local_name_end = local_name_start
                .checked_add(local_name_len)
                .ok_or_else(|| zip_err(&name, "local header name length overflow"))?;
            let data_start = local_name_end
                .checked_add(local_extra_len)
                .ok_or_else(|| zip_err(&name, "local header extra length overflow"))?;
            if local_name_end > cd_offset
                || &bytes[local_name_start as usize..local_name_end as usize] != name.as_bytes()
            {
                return Err(zip_err(
                    &name,
                    "local header name does not match central directory",
                ));
            }
            let data_end = data_start
                .checked_add(comp_size)
                .ok_or_else(|| zip_err(&name, "member data range overflow"))?;
            if data_end > cd_offset || data_end > file_len {
                return Err(zip_err(
                    &name,
                    "member data extends outside the archive data area",
                ));
            }

            index.insert(name.clone(), members.len());
            members.push(ZipMember {
                name,
                method,
                crc32,
                comp_size,
                uncomp_size,
                data_start,
            });
            cursor = entry_end;
        }
        if cursor != cd_end {
            return Err(zip_err(
                "<archive>",
                format!(
                    "central directory size mismatch: parsed {} of {} bytes",
                    cursor - cd_offset,
                    cd_size
                ),
            ));
        }

        Ok(Self {
            path,
            backing,
            file_len,
            members,
            index,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Borrowed byte range of the mapped archive file (bounds-checked).
    pub fn backing_range(&self, start: u64, end: u64) -> Option<&[u8]> {
        let s = usize::try_from(start).ok()?;
        let e = usize::try_from(end).ok()?;
        if s > e {
            return None;
        }
        self.backing.as_slice().get(s..e)
    }

    pub fn members(&self) -> &[ZipMember] {
        &self.members
    }

    pub fn member_index(&self, name: &str) -> Option<usize> {
        self.index.get(name).copied()
    }

    pub fn member(&self, idx: usize) -> Option<&ZipMember> {
        self.members.get(idx)
    }

    /// View a stored member's bytes zero-copy; `None` for deflated members.
    pub fn member_slice(&self, idx: usize) -> Option<&[u8]> {
        let m = self.members.get(idx)?;
        if m.method != 0 {
            return None;
        }
        let start = usize::try_from(m.data_start).ok()?;
        let len = usize::try_from(m.uncomp_size).ok()?;
        let end = start.checked_add(len)?;
        self.backing.as_slice().get(start..end)
    }

    /// Verify a member's payload size and CRC32 without retaining it (stored
    /// members are checksummed over the mmap slice; deflated members are
    /// stream-decompressed and discarded). Bounds/structural headers were
    /// already validated by [`ZipArchive::open`].
    pub fn verify_member(&self, idx: usize) -> Result<(), FormatError> {
        let m = self.members.get(idx).ok_or_else(|| {
            zip_err(
                "<archive>",
                format!("internal member index {idx} out of range"),
            )
        })?;
        if m.method == 0 {
            let slice = self
                .member_slice(idx)
                .ok_or_else(|| zip_err(&m.name, "stored member range is outside the archive"))?;
            let actual = crc_of_slice(slice);
            if actual != m.crc32 {
                return Err(zip_err(
                    &m.name,
                    format!(
                        "CRC32 mismatch: expected {:#010x}, computed {actual:#010x}",
                        m.crc32
                    ),
                ));
            }
            Ok(())
        } else {
            let len = usize::try_from(m.comp_size).map_err(|_| FormatError::Limits {
                what: format!("compressed size of zip member '{}'", m.name),
                limit: usize::MAX as u64,
            })?;
            let start = usize::try_from(m.data_start).map_err(|_| FormatError::Limits {
                what: format!("offset of zip member '{}'", m.name),
                limit: usize::MAX as u64,
            })?;
            let compressed = self
                .backing
                .as_slice()
                .get(start..start + len)
                .ok_or_else(|| zip_err(&m.name, "deflate member range is outside the archive"))?;
            deflate_member(compressed, m.uncomp_size, m.crc32, &m.name, false)?;
            Ok(())
        }
    }

    /// Read and validate one member, decompressing deflated members. The
    /// returned bytes are independent of the archive backing.
    pub fn read_member(&self, idx: usize) -> Result<Vec<u8>, FormatError> {
        let m = self.members.get(idx).ok_or_else(|| {
            zip_err(
                "<archive>",
                format!("internal member index {idx} out of range"),
            )
        })?;
        if m.method == 0 {
            let slice = self
                .member_slice(idx)
                .ok_or_else(|| zip_err(&m.name, "stored member range is outside the archive"))?;
            let actual = crc_of_slice(slice);
            if actual != m.crc32 {
                return Err(zip_err(
                    &m.name,
                    format!(
                        "CRC32 mismatch: expected {:#010x}, computed {actual:#010x}",
                        m.crc32
                    ),
                ));
            }
            return Ok(slice.to_vec());
        }
        let len = usize::try_from(m.comp_size).map_err(|_| FormatError::Limits {
            what: format!("compressed size of zip member '{}'", m.name),
            limit: usize::MAX as u64,
        })?;
        let start = usize::try_from(m.data_start).map_err(|_| FormatError::Limits {
            what: format!("offset of zip member '{}'", m.name),
            limit: usize::MAX as u64,
        })?;
        let compressed = self
            .backing
            .as_slice()
            .get(start..start + len)
            .ok_or_else(|| zip_err(&m.name, "deflate member range is outside the archive"))?;
        deflate_member(compressed, m.uncomp_size, m.crc32, &m.name, true)?
            .ok_or_else(|| zip_err(&m.name, "internal error: deflate member was not collected"))
    }

    pub fn into_backing(self) -> Backing {
        self.backing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn member_name_validation() {
        assert_eq!(
            validate_member_name(b"archive/data/0").unwrap(),
            "archive/data/0"
        );
        for bad in [
            &b""[..],
            b"/abs",
            b"../escape",
            b"archive/../x",
            b"archive\\x",
            b"C:drive",
            b"archive//x",
            b"archive/./x",
        ] {
            assert!(validate_member_name(bad).is_err(), "{bad:?}");
        }
    }
}
