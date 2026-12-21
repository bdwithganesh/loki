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

#[derive(Debug, Clone)]
pub(crate) struct SplitGroup {
    pub prefix: String,
    pub total: u32,
    pub files: BTreeMap<u32, PathBuf>,
}

/// Scan the top-level files of `dir` for split GGUF shard sets grouped by
/// `(prefix, total)`. Subdirectories (for example download caches) and files
/// that do not follow the split naming convention (for example `mmproj-*.gguf`
/// or `*.incomplete`) are ignored.
pub(crate) fn scan_split_groups(dir: &Path) -> Result<Vec<SplitGroup>, GgufError> {
    let entries = std::fs::read_dir(dir).map_err(|e| GgufError::SplitDiscovery {
        path: dir.to_path_buf(),
        detail: format!("cannot read directory: {e}"),
    })?;
    let mut groups: BTreeMap<(String, u32), BTreeMap<u32, PathBuf>> = BTreeMap::new();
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
        let Some(parsed) = parse_split_file_name(name) else {
            continue;
        };
        groups
            .entry((parsed.prefix, parsed.total))
            .or_default()
            .insert(parsed.index, path);
    }
    Ok(groups
        .into_iter()
        .map(|((prefix, total), files)| SplitGroup {
            prefix,
            total,
            files,
        })
        .collect())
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

/// Locate the complete split GGUF shard set in `dir` (top-level files only).
/// Returns `Ok(None)` when no file follows the split naming convention.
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
    if group.total <= 1 {
        return Err(GgufError::SplitDiscovery {
            path: dir.to_path_buf(),
            detail: format!(
                "split GGUF file name '{}' declares only {} shard",
                SplitShardName::file_name_for(&group.prefix, 0, group.total),
                group.total
            ),
        });
    }
    for idx in group.files.keys() {
        if *idx >= group.total {
            let invalid = group
                .files
                .get(idx)
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .unwrap_or("?");
            return Err(GgufError::SplitDiscovery {
                path: dir.to_path_buf(),
                detail: format!(
                    "extra split shard '{invalid}': shard index {} is out of range for split.count={}",
                    idx + 1,
                    group.total
                ),
            });
        }
    }
    if let Some(first_missing) = (0..group.total).find(|idx| !group.files.contains_key(idx)) {
        let missing = SplitShardName::file_name_for(&group.prefix, first_missing, group.total);
        return Err(GgufError::SplitMissingShard {
            model: dir.join(&group.prefix).display().to_string(),
            count: group.total,
            missing: format!(
                "{} (shard {}/{} of split.no={first_missing})",
                missing,
                first_missing + 1,
                group.total
            ),
        });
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
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name =
        path.file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| GgufError::SplitDiscovery {
                path: path.to_path_buf(),
                detail: "path has no UTF-8 file name".into(),
            })?;
    let groups = scan_split_groups(dir)?;

    if let Some(parsed) = parse_split_file_name(file_name) {
        if parsed.total != count {
            return Err(GgufError::SplitMetadata(format!(
                "shard file name '{file_name}' declares {} shards but split.count={count}",
                parsed.total
            )));
        }
        // Reject extra or conflicting shard files that share this prefix.
        for group in &groups {
            if group.prefix != parsed.prefix {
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
            for idx in group.files.keys() {
                if *idx >= count {
                    let extra = group
                        .files
                        .get(idx)
                        .and_then(|p| p.file_name())
                        .and_then(|n| n.to_str())
                        .unwrap_or("?");
                    return Err(GgufError::SplitDiscovery {
                        path: path.to_path_buf(),
                        detail: format!(
                            "extra split shard '{extra}': shard index {} is out of range for split.count={count}",
                            idx + 1
                        ),
                    });
                }
            }
        }
        let expected_dir = dir;
        let model = expected_dir.join(&parsed.prefix);
        let files: BTreeMap<u32, PathBuf> = (0..count)
            .filter_map(|idx| {
                let p = parsed.shard_path(expected_dir, idx, count);
                p.is_file().then_some((idx, p))
            })
            .collect();
        if files.len() as u32 != count {
            return Err(missing_shards_error(model, &parsed.prefix, count, &files));
        }
        return Ok((0..count).map(|idx| files[&idx].clone()).collect());
    }

    // Non-standard file name: sibling shards cannot be named deterministically.
    let _ = groups;
    Err(GgufError::SplitDiscovery {
        path: path.to_path_buf(),
        detail: format!(
            "file name '{file_name}' does not follow the '-NNNNN-of-MMMMM.gguf' split naming convention; open a standard-named shard or the model directory instead"
        ),
    })
}

/// Expected canonical shard path for `prefix` in `dir` at `index`/`total`.
pub fn split_shard_path(dir: &Path, prefix: &str, index: u32, total: u32) -> PathBuf {
    dir.join(SplitShardName::file_name_for(prefix, index, total))
}

/// True when `dir` contains at least one file following the split GGUF naming
/// convention (top-level files only).
pub fn dir_has_split_shards(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.filter_map(|e| e.ok()).any(|e| {
        e.path().is_file()
            && e.file_name()
                .to_str()
                .is_some_and(|name| parse_split_file_name(name).is_some())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
