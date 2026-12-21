//! Discovery and naming helpers for split (multi-shard) GGUF files.
//!
//! Standard split GGUF files use llama.cpp's naming convention
//! `<prefix>-NNNNN-of-MMMMM.gguf` (1-based shard number and total shard count)
//! and carry `split.no` (0-based), `split.count` and `split.tensors.count`
//! metadata entries in every shard.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::GgufError;

/// Parsed llama.cpp-style split shard filename: `<prefix>-NNNNN-of-MMMMM.gguf`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitShardName {
    /// File name prefix before the `-NNNNN-of-MMMMM.gguf` suffix.
    pub prefix: String,
    /// Zero-based shard index (`00001` maps to `0`).
    pub index: u32,
    /// Total number of shards (`of-00004` maps to `4`).
    pub total: u32,
}

impl SplitShardName {
    /// Canonical file name for shard `index` of `total`.
    pub fn file_name_for(prefix: &str, index: u32, total: u32) -> String {
        format!("{prefix}-{:05}-of-{:05}.gguf", index + 1, total)
    }

    /// Path of shard `index` of `total` in `dir` for this prefix.
    pub fn shard_path(&self, dir: &Path, index: u32, total: u32) -> PathBuf {
        dir.join(Self::file_name_for(&self.prefix, index, total))
    }
}

/// Parse a split GGUF shard file name. Returns `None` when the name does not
/// match `<prefix>-NNNNN-of-MMMMM.gguf` (5-digit 1-based shard number and
/// 5-digit total count, `.gguf` extension).
pub fn parse_split_file_name(file_name: &str) -> Option<SplitShardName> {
    let lower = file_name.to_ascii_lowercase();
    if !lower.ends_with(".gguf") {
        return None;
    }
    let stem = &file_name[..file_name.len() - ".gguf".len()];
    let (head, total_str) = stem.rsplit_once("-of-")?;
    let (prefix, no_str) = head.rsplit_once('-')?;
    let five_digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if prefix.is_empty() || !five_digits(no_str) || !five_digits(total_str) {
        return None;
    }
    let no: u32 = no_str.parse().ok()?;
    let total: u32 = total_str.parse().ok()?;
    if no == 0 || total == 0 {
        return None;
    }
    Some(SplitShardName {
        prefix: prefix.to_string(),
        index: no - 1,
        total,
    })
}

/// True when `file_name` follows the split GGUF `-NNNNN-of-MMMMM.gguf` naming.
pub fn is_split_file_name(file_name: &str) -> bool {
    parse_split_file_name(file_name).is_some()
}

/// Case-insensitive grouping key for a shard prefix. Windows/NTFS treats
/// prefixes case-insensitively, and grouping universally keeps directory
/// discovery consistent across platforms.
fn normalized_prefix(prefix: &str) -> String {
    prefix.to_lowercase()
}

#[derive(Debug, Clone)]
pub(crate) struct SplitGroup {
    /// Representative original-case prefix (from the first shard seen).
    pub prefix: String,
    pub total: u32,
    pub files: BTreeMap<u32, PathBuf>,
}

/// Summary of one multi-shard split GGUF set found in a directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitShardSetInfo {
    pub prefix: String,
    pub total: u32,
    pub present: u32,
}

/// Group `(file_name, path)` entries into split shard sets. Files that do not
/// match the split convention and `*-00001-of-00001.gguf` single-file names are
/// ignored. Prefixes are grouped case-insensitively; two entries mapping to the
/// same `(prefix, total, shard index)` are rejected instead of silently
/// overwriting one another.
pub(crate) fn group_split_entries(
    dir: &Path,
    entries: impl IntoIterator<Item = (String, PathBuf)>,
) -> Result<Vec<SplitGroup>, GgufError> {
    let mut groups: BTreeMap<(String, u32), SplitGroup> = BTreeMap::new();
    for (name, path) in entries {
        let Some(parsed) = parse_split_file_name(&name) else {
            continue;
        };
        // A 1-of-1 name is an ordinary single-file GGUF (opened directly via
        // the unchanged contiguous path); it is not a split shard set.
        if parsed.total <= 1 {
            continue;
        }
        let key = (normalized_prefix(&parsed.prefix), parsed.total);
        let group = groups.entry(key).or_insert_with(|| SplitGroup {
            prefix: parsed.prefix.clone(),
            total: parsed.total,
            files: BTreeMap::new(),
        });
        if let Some(existing) = group.files.get(&parsed.index) {
            let existing_name = existing.file_name().and_then(|n| n.to_str()).unwrap_or("?");
            return Err(GgufError::SplitDiscovery {
                path: dir.to_path_buf(),
                detail: format!(
                    "duplicate split GGUF shard for prefix '{}' total {} at shard {}/{} (split.no={}): '{name}' conflicts with '{existing_name}'",
                    group.prefix,
                    group.total,
                    parsed.index + 1,
                    group.total,
                    parsed.index
                ),
            });
        }
        group.files.insert(parsed.index, path);
    }
    Ok(groups.into_values().collect())
}

/// Scan the top-level files of `dir` for multi-shard GGUF shard sets grouped by
/// `(case-insensitive prefix, total)`. Subdirectories (for example download
/// caches), files that do not follow the split naming convention (for example a
/// single-file `mmproj-*.gguf` companion), `*.incomplete` files and 1-of-1
/// single-file names are ignored. A split-named companion (for example
/// `mmproj-*-00001-of-00002.gguf`) forms its own shard set.
pub(crate) fn scan_split_groups(dir: &Path) -> Result<Vec<SplitGroup>, GgufError> {
    // `Path::new("")` joins to bare relative names; reading `""` itself is not
    // portable, so scan the current directory in that case.
    let scan_dir = if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    };
    let entries = std::fs::read_dir(scan_dir).map_err(|e| GgufError::SplitDiscovery {
        path: dir.to_path_buf(),
        detail: format!("cannot read directory: {e}"),
    })?;
    let mut split_files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| GgufError::SplitDiscovery {
            path: dir.to_path_buf(),
            detail: format!("cannot read directory entry: {e}"),
        })?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        split_files.push((name.to_string(), path));
    }
    group_split_entries(dir, split_files)
}

fn missing_shards_error(
    model: PathBuf,
    prefix: &str,
    total: u32,
    files: &BTreeMap<u32, PathBuf>,
) -> GgufError {
    let missing: Vec<String> = (0..total)
        .filter(|idx| !files.contains_key(idx))
        .map(|idx| {
            format!(
                "{} (shard {}/{} of split.no={})",
                SplitShardName::file_name_for(prefix, idx, total),
                idx + 1,
                total,
                idx
            )
        })
        .collect();
    GgufError::SplitMissingShard {
        model: model.display().to_string(),
        count: total,
        missing: if missing.is_empty() {
            format!("{} of {total}", files.len())
        } else {
            missing.join(", ")
        },
    }
}

fn extra_shard_error(path: &Path, group: &SplitGroup, count: u32, idx: u32) -> GgufError {
    let extra = group
        .files
        .get(&idx)
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("?");
    GgufError::SplitDiscovery {
        path: path.to_path_buf(),
        detail: format!(
            "extra split shard '{extra}': shard index {} is out of range for split.count={count}",
            idx + 1
        ),
    }
}

/// Locate the complete split GGUF shard set in `dir` (top-level files only).
/// Returns `Ok(None)` when no multi-shard file follows the split naming
/// convention.
pub fn discover_split_shards_in_dir(dir: &Path) -> Result<Option<Vec<PathBuf>>, GgufError> {
    let groups = scan_split_groups(dir)?;
    if groups.is_empty() {
        return Ok(None);
    }
    if groups.len() > 1 {
        let sets: Vec<String> = groups
            .iter()
            .map(|g| {
                format!(
                    "{}-*-of-{:05}.gguf ({} files)",
                    g.prefix,
                    g.total,
                    g.files.len()
                )
            })
            .collect();
        return Err(GgufError::SplitDiscovery {
            path: dir.to_path_buf(),
            detail: format!("multiple split GGUF shard sets found: {}", sets.join("; ")),
        });
    }
    let group = &groups[0];
    for idx in group.files.keys() {
        if *idx >= group.total {
            return Err(extra_shard_error(dir, group, group.total, *idx));
        }
    }
    if group.files.len() as u32 != group.total {
        return Err(missing_shards_error(
            dir.join(&group.prefix),
            &group.prefix,
            group.total,
            &group.files,
        ));
    }
    let paths: Vec<PathBuf> = (0..group.total)
        .map(|idx| group.files[&idx].clone())
        .collect();
    Ok(Some(paths))
}

/// Resolve the ordered shard paths for a split GGUF opened from one shard
/// `path` whose metadata declares `split.count = count`.
pub(crate) fn resolve_split_shard_paths(
    path: &Path,
    count: u32,
) -> Result<Vec<PathBuf>, GgufError> {
    if count <= 1 {
        return Ok(vec![path.to_path_buf()]);
    }
    // A bare relative file name has parent `Some("")` (or `None` on some
    // platforms): keep the empty prefix so joined sibling names stay bare.
    let dir = path.parent().unwrap_or_else(|| Path::new(""));
    let file_name =
        path.file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| GgufError::SplitDiscovery {
                path: path.to_path_buf(),
                detail: "path has no UTF-8 file name".into(),
            })?;
    let Some(parsed) = parse_split_file_name(file_name) else {
        return Err(GgufError::SplitDiscovery {
            path: path.to_path_buf(),
            detail: format!(
                "file name '{file_name}' does not follow the '-NNNNN-of-MMMMM.gguf' split naming convention; open a standard-named shard or the model directory instead"
            ),
        });
    };
    if parsed.total != count {
        return Err(GgufError::SplitMetadata(format!(
            "shard file name '{file_name}' declares {} shards but split.count={count}",
            parsed.total
        )));
    }
    let groups = scan_split_groups(dir)?;
    let norm_prefix = normalized_prefix(&parsed.prefix);
    let mut matching: Option<&SplitGroup> = None;
    for group in &groups {
        if normalized_prefix(&group.prefix) != norm_prefix {
            continue;
        }
        if group.total != count {
            return Err(GgufError::SplitDiscovery {
                path: path.to_path_buf(),
                detail: format!(
                    "extra/conflicting split shard set for prefix '{}': found total {} alongside split.count={count}",
                    group.prefix, group.total
                ),
            });
        }
        matching = Some(group);
    }
    let group = matching.ok_or_else(|| GgufError::SplitDiscovery {
        path: path.to_path_buf(),
        detail: format!(
            "shard set for prefix '{}' with {count} shards was not found in the directory scan",
            parsed.prefix
        ),
    })?;
    for idx in group.files.keys() {
        if *idx >= count {
            return Err(extra_shard_error(path, group, count, *idx));
        }
    }
    // Use the actual scanned sibling file names (which may differ in prefix
    // case on case-insensitive filesystems) joined with the original `dir`;
    // for the opened shard reuse `path` verbatim so bare relative names match.
    let files: BTreeMap<u32, PathBuf> = group
        .files
        .iter()
        .map(|(idx, scanned)| {
            if *idx == parsed.index {
                (*idx, path.to_path_buf())
            } else {
                let name = scanned.file_name().unwrap_or(scanned.as_os_str());
                (*idx, dir.join(name))
            }
        })
        .collect();
    if files.len() as u32 != count {
        let model = dir.join(&parsed.prefix);
        return Err(missing_shards_error(model, &parsed.prefix, count, &files));
    }
    Ok((0..count).map(|idx| files[&idx].clone()).collect())
}

/// Expected canonical shard path for `prefix` in `dir` at `index`/`total`.
pub fn split_shard_path(dir: &Path, prefix: &str, index: u32, total: u32) -> PathBuf {
    dir.join(SplitShardName::file_name_for(prefix, index, total))
}

/// Summary of multi-shard split GGUF sets found in `dir` (top-level files,
/// case-insensitive prefix grouping, 1-of-1 single-file names excluded).
/// Used by format detection so its notes use the same grouping rules as
/// [`discover_split_shards_in_dir`].
pub fn split_shard_sets_in_dir(dir: &Path) -> Result<Vec<SplitShardSetInfo>, GgufError> {
    Ok(scan_split_groups(dir)?
        .into_iter()
        .map(|g| SplitShardSetInfo {
            prefix: g.prefix,
            total: g.total,
            present: g.files.len() as u32,
        })
        .collect())
}

/// True when `dir` contains at least one multi-shard split GGUF shard set
/// (top-level files only, same rules as [`discover_split_shards_in_dir`]).
pub fn dir_has_split_shards(dir: &Path) -> bool {
    split_shard_sets_in_dir(dir)
        .map(|sets| !sets.is_empty())
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str) -> (String, PathBuf) {
        (name.to_string(), PathBuf::from(name))
    }

    #[test]
    fn parses_standard_split_file_names() {
        let p = parse_split_file_name("GLM-5.3-Flash-UD-Q3_K_XL-00001-of-00004.gguf").unwrap();
        assert_eq!(p.prefix, "GLM-5.3-Flash-UD-Q3_K_XL");
        assert_eq!((p.index, p.total), (0, 4));
        assert_eq!(
            p.shard_path(Path::new("C:/models"), 3, 4),
            PathBuf::from("C:/models/GLM-5.3-Flash-UD-Q3_K_XL-00004-of-00004.gguf")
        );
        let p = parse_split_file_name("model-00005-of-00005.gguf").unwrap();
        assert_eq!((p.index, p.total), (4, 5));
        // Non-matching names.
        for name in [
            "model.gguf",
            "model-00001-of-00004.gguf.incomplete",
            "model-1-of-4.gguf",
            "model-00000-of-00004.gguf",
            "model-00001-of-00004.bin",
            "-00001-of-00004.gguf",
        ] {
            assert!(parse_split_file_name(name).is_none(), "{name}");
        }
        assert!(is_split_file_name("model-00001-of-00002.gguf"));
        // Out-of-range shard numbers still parse so validation can report extras.
        let extra = parse_split_file_name("model-00005-of-00004.gguf").unwrap();
        assert_eq!((extra.index, extra.total), (4, 4));
    }

    #[test]
    fn groups_split_entries_case_insensitively_and_ignores_single_file_names() {
        let dir = Path::new("d");
        let groups = group_split_entries(
            dir,
            vec![
                entry("Model-Q4-00001-of-00002.gguf"),
                entry("MODEL-Q4-00002-of-00002.gguf"),
                entry("model-00001-of-00001.gguf"),
                entry("mmproj-f16.gguf"),
            ],
        )
        .unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].prefix, "Model-Q4");
        assert_eq!(groups[0].total, 2);
        assert_eq!(groups[0].files.len(), 2);
        assert_eq!(
            groups[0].files[&0],
            PathBuf::from("Model-Q4-00001-of-00002.gguf")
        );
        assert_eq!(
            groups[0].files[&1],
            PathBuf::from("MODEL-Q4-00002-of-00002.gguf")
        );

        // Only 1-of-1 and non-matching names: no multi-shard groups.
        let groups = group_split_entries(
            dir,
            vec![
                entry("model-00001-of-00001.gguf"),
                entry("mmproj-f16.gguf"),
                entry("model-00001-of-00002.gguf.incomplete"),
            ],
        )
        .unwrap();
        assert!(groups.is_empty());

        // Two distinct prefixes stay two groups.
        let groups = group_split_entries(
            dir,
            vec![
                entry("alpha-00001-of-00002.gguf"),
                entry("beta-00001-of-00002.gguf"),
            ],
        )
        .unwrap();
        assert_eq!(groups.len(), 2);
    }

    #[test]
    fn rejects_duplicate_shard_index_after_case_normalization() {
        let err = group_split_entries(
            Path::new("d"),
            vec![
                entry("model-00001-of-00002.gguf"),
                entry("MODEL-00001-of-00002.gguf"),
            ],
        )
        .unwrap_err();
        match &err {
            GgufError::SplitDiscovery { detail, .. } => {
                assert!(detail.contains("duplicate split GGUF shard"), "{detail}");
                assert!(detail.contains("model-00001-of-00002.gguf"), "{detail}");
                assert!(detail.contains("MODEL-00001-of-00002.gguf"), "{detail}");
            }
            other => panic!("expected SplitDiscovery, got {other:?}"),
        }
    }
}
