use semver::{Comparator, Op, Version, VersionReq};

use crate::error::{KbError, KbResult};
use crate::types::VersionBounds;

/// Multiplier for major version component in packed `i64` semver integers.
pub const VERSION_MAJOR_MULTIPLIER: i64 = 1_000_000;
/// Multiplier for minor version component in packed `i64` semver integers.
pub const VERSION_MINOR_MULTIPLIER: i64 = 1_000;
/// Maximum minor/patch component packed without carrying into the next bucket.
pub const VERSION_COMPONENT_CAP: u64 = 999;
/// Lower sentinel for unbounded packed version ranges.
pub const VERSION_NUM_MIN: i64 = 0;
/// Upper sentinel for unbounded packed version ranges.
pub const VERSION_NUM_MAX: i64 = i64::MAX;

/// Pack `(major, minor, patch)` into an `i64` using `major * 1_000_000 + minor * 1_000 + patch`.
///
/// Minor and patch components above `999` are clamped to `999` to prevent cross-bucket overflow;
/// LanceDB SQL pre-filtering uses these bounds strictly as a sound superset before exact
/// `semver::VersionReq::matches` verification in Rust.
pub fn pack_version_parts(major: u64, minor: u64, patch: u64) -> i64 {
    let max_major = (VERSION_NUM_MAX / VERSION_MAJOR_MULTIPLIER) as u64;
    let maj = major.min(max_major) as i64;
    let min = minor.min(VERSION_COMPONENT_CAP) as i64;
    let pat = patch.min(VERSION_COMPONENT_CAP) as i64;
    maj.saturating_mul(VERSION_MAJOR_MULTIPLIER)
        .saturating_add(min * VERSION_MINOR_MULTIPLIER)
        .saturating_add(pat)
}

/// Pack a parsed [`semver::Version`] into an integer for LanceDB / DataFusion SQL pre-filtering.
pub fn pack_semver(version: &Version) -> i64 {
    pack_version_parts(version.major, version.minor, version.patch)
}

/// Parse a target version string (e.g. `"3.8.0"`, `"v3.8.0"`, `"3.8.0-rc.1"`, `"15.3"`, `"15"`).
///
/// Accepts full semver strings as well as 1- or 2-segment shorthand (`"15"` → `15.0.0`,
/// `"15.3"` → `15.3.0`) while rejecting wildcards, range operators, or malformed tokens.
pub fn parse_semver_version(raw: &str) -> KbResult<Version> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(KbError::BadRequest(
            "version string must not be empty".into(),
        ));
    }
    let stripped = strip_v_prefix(trimmed);
    if let Ok(v) = Version::parse(stripped) {
        return Ok(v);
    }

    // Allow concise target versions like "15" -> 15.0.0 or "15.3" -> 15.3.0
    if !stripped.contains(['-', '+', '*', 'x', 'X']) {
        let parts: Vec<&str> = stripped.split('.').collect();
        if (parts.len() == 1 || parts.len() == 2)
            && parts
                .iter()
                .all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        {
            let major = parts[0].parse::<u64>().map_err(|e| {
                KbError::BadRequest(format!("invalid major version in `{raw}`: {e}"))
            })?;
            let minor = if parts.len() == 2 {
                parts[1].parse::<u64>().map_err(|e| {
                    KbError::BadRequest(format!("invalid minor version in `{raw}`: {e}"))
                })?
            } else {
                0
            };
            return Ok(Version::new(major, minor, 0));
        }
    }

    Err(KbError::BadRequest(format!(
        "invalid semver version `{raw}`"
    )))
}

/// Parse and integer-pack a target version string.
pub fn pack_version_str(raw: &str) -> KbResult<i64> {
    let v = parse_semver_version(raw)?;
    Ok(pack_semver(&v))
}

/// Compiled semver range supporting exact matching (including `||` unions) and sound packed SQL bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VersionRangeSpec {
    raw: String,
    clauses: Vec<VersionReq>,
    bounds: VersionBounds,
}

impl VersionRangeSpec {
    /// Parse a version range specification such as:
    /// - `"3.x"`, `"15.x"`, `"3.8.x"`, `"3.*"`, `"*"`
    /// - `">=3.0.0, <4.0.0"`, `">=3.0.0 <4.0.0"`, `"3.0.0 - 4.2.0"`
    /// - `"^3.8.0"`, `"~1.2.3"`
    /// - Exact versions: `"3.8.0"`, `"=3.8.0"`, `"v3.8.0"`, `"3.8.0-rc.1"`
    /// - Prerelease ranges: `">=3.0.0-alpha.1, <4.0.0"`
    /// - OR unions: `"14.x || 15.x"`
    pub fn parse(raw: &str) -> KbResult<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(KbError::BadRequest(
                "version_range must not be empty".into(),
            ));
        }

        let mut clauses = Vec::new();
        for part in trimmed.split("||") {
            let clause = part.trim();
            if clause.is_empty() {
                return Err(KbError::BadRequest(format!(
                    "empty clause in version_range `{raw}`"
                )));
            }
            clauses.push(parse_single_clause_req(clause)?);
        }

        let bounds = compute_union_bounds(&clauses);
        Ok(Self {
            raw: trimmed.to_string(),
            clauses,
            bounds,
        })
    }

    /// Original trimmed range expression.
    pub fn raw(&self) -> &str {
        &self.raw
    }

    /// Underlying AND-clauses (length 1 for non-union ranges).
    pub fn clauses(&self) -> &[VersionReq] {
        &self.clauses
    }

    /// Sound superset packed integer bounds for LanceDB SQL pre-filtering.
    pub fn bounds(&self) -> VersionBounds {
        self.bounds
    }

    /// Exact semver match against a parsed [`semver::Version`].
    pub fn matches(&self, version: &Version) -> bool {
        self.clauses.iter().any(|req| req.matches(version))
    }

    /// Exact semver match against a version string (e.g. `"3.8.0"`, `"15.3"`, `"3.8.0-rc.1"`).
    pub fn matches_str(&self, version_raw: &str) -> KbResult<bool> {
        let version = parse_semver_version(version_raw)?;
        Ok(self.matches(&version))
    }
}

/// Parse a single (non-`||`) version requirement expression into a [`semver::VersionReq`].
///
/// Shorthands like `"3.x"`, `"15.x"`, `"3.8"`, and `"15"` expand to wildcard series (`3.*`,
/// `15.*`, `3.8.*`, `15.*`). Bare 3-segment versions like `"3.8.0"` or `"3.8.0-rc.1"` parse
/// as exact pins (`=3.8.0`, `=3.8.0-rc.1`); use `"^3.8.0"` explicitly for caret semantics.
pub fn parse_version_req(raw: &str) -> KbResult<VersionReq> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(KbError::BadRequest(
            "version_range must not be empty".into(),
        ));
    }
    if trimmed.contains("||") {
        return Err(KbError::BadRequest(format!(
            "version_range `{raw}` contains `||` union; use `VersionRangeSpec::parse`"
        )));
    }
    parse_single_clause_req(trimmed)
}

/// Compute sound inclusive packed integer bounds `(version_min_num, version_max_num)` for a [`VersionReq`].
pub fn compute_version_bounds(req: &VersionReq) -> VersionBounds {
    if req.comparators.is_empty() {
        return VersionBounds::unbounded();
    }

    let mut min_num = VERSION_NUM_MIN;
    let mut max_num = VERSION_NUM_MAX;

    for comp in &req.comparators {
        let cb = comparator_bounds(comp, &req.comparators);
        min_num = min_num.max(cb.version_min_num);
        max_num = max_num.min(cb.version_max_num);
    }

    VersionBounds::new(min_num, max_num)
}

/// Parse a version range string and return its integer-packed SQL pre-filter bounds.
pub fn version_range_bounds(raw: &str) -> KbResult<VersionBounds> {
    Ok(VersionRangeSpec::parse(raw)?.bounds())
}

/// Parse both a range string and a target version string, returning whether they match exactly.
pub fn matches_version_range(range_raw: &str, version_raw: &str) -> KbResult<bool> {
    let spec = VersionRangeSpec::parse(range_raw)?;
    spec.matches_str(version_raw)
}

/// Normalize a taxonomy identifier (`domain`, `scope`, `library`) into a clean lowercase slug.
pub fn normalize_taxonomy_slug(raw: &str) -> Option<String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

fn compute_union_bounds(clauses: &[VersionReq]) -> VersionBounds {
    let mut min_num = VERSION_NUM_MAX;
    let mut max_num = -1_i64;
    let mut any_non_empty = false;

    for req in clauses {
        let b = compute_version_bounds(req);
        if !b.is_empty() {
            any_non_empty = true;
            min_num = min_num.min(b.version_min_num);
            max_num = max_num.max(b.version_max_num);
        }
    }

    if any_non_empty {
        VersionBounds::new(min_num, max_num)
    } else if let Some(first) = clauses.first() {
        compute_version_bounds(first)
    } else {
        VersionBounds::new(1, 0)
    }
}

fn comparator_bounds(comp: &Comparator, all_comparators: &[Comparator]) -> VersionBounds {
    let maj = comp.major;
    let min_opt = comp.minor;
    let pat_opt = comp.patch;
    let has_pre = !comp.pre.is_empty();

    match comp.op {
        Op::Exact => match (min_opt, pat_opt) {
            (Some(m), Some(p)) => {
                let packed = pack_version_parts(maj, m, p);
                VersionBounds::new(packed, packed)
            }
            (Some(m), None) => VersionBounds::new(
                pack_version_parts(maj, m, 0),
                pack_version_parts(maj, m, VERSION_COMPONENT_CAP),
            ),
            (None, _) => VersionBounds::new(
                pack_version_parts(maj, 0, 0),
                pack_version_parts(maj, VERSION_COMPONENT_CAP, VERSION_COMPONENT_CAP),
            ),
        },
        Op::Greater => {
            let lower = if has_pre {
                // `>M.m.p-alpha` matches `M.m.p-beta` and `M.m.p`, which share the same packed int.
                pack_version_parts(maj, min_opt.unwrap_or(0), pat_opt.unwrap_or(0))
            } else {
                match (min_opt, pat_opt) {
                    (Some(m), Some(p)) => {
                        if p < VERSION_COMPONENT_CAP {
                            pack_version_parts(maj, m, p).saturating_add(1)
                        } else {
                            // Keep sound when patch >= 999 (clamped bucket).
                            pack_version_parts(maj, m, VERSION_COMPONENT_CAP)
                        }
                    }
                    (Some(m), None) => {
                        if m < VERSION_COMPONENT_CAP {
                            pack_version_parts(maj, m + 1, 0)
                        } else {
                            pack_version_parts(maj, VERSION_COMPONENT_CAP, 0)
                        }
                    }
                    (None, _) => pack_version_parts(maj.saturating_add(1), 0, 0),
                }
            };
            VersionBounds::new(lower, VERSION_NUM_MAX)
        }
        Op::GreaterEq => VersionBounds::new(
            pack_version_parts(maj, min_opt.unwrap_or(0), pat_opt.unwrap_or(0)),
            VERSION_NUM_MAX,
        ),
        Op::Less => {
            let m = min_opt.unwrap_or(0);
            let p = pat_opt.unwrap_or(0);
            // A peer comparator with a prerelease on `(maj, m, p)` (e.g. `>=3.0.0-alpha.1, <3.0.0`)
            // permits prereleases like `3.0.0-beta.1`, which pack to the same integer as `3.0.0`.
            let peer_has_pre_on_boundary = all_comparators.iter().any(|peer| {
                !peer.pre.is_empty()
                    && peer.major == maj
                    && peer.minor.unwrap_or(0) == m
                    && peer.patch.unwrap_or(0) == p
            });
            let upper = if has_pre
                || peer_has_pre_on_boundary
                || m > VERSION_COMPONENT_CAP
                || p > VERSION_COMPONENT_CAP
            {
                // Keep boundary inclusive in SQL pre-filter so exact Rust `VersionReq` decides.
                pack_version_parts(maj, m, p)
            } else {
                pack_version_parts(maj, m, p) - 1
            };
            VersionBounds::new(VERSION_NUM_MIN, upper)
        }
        Op::LessEq => {
            let upper = match (min_opt, pat_opt) {
                (Some(m), Some(p)) => pack_version_parts(maj, m, p),
                (Some(m), None) => pack_version_parts(maj, m, VERSION_COMPONENT_CAP),
                (None, _) => pack_version_parts(maj, VERSION_COMPONENT_CAP, VERSION_COMPONENT_CAP),
            };
            VersionBounds::new(VERSION_NUM_MIN, upper)
        }
        Op::Tilde => {
            let lower = pack_version_parts(maj, min_opt.unwrap_or(0), pat_opt.unwrap_or(0));
            let upper = match min_opt {
                Some(m) => pack_version_parts(maj, m, VERSION_COMPONENT_CAP),
                None => pack_version_parts(maj, VERSION_COMPONENT_CAP, VERSION_COMPONENT_CAP),
            };
            VersionBounds::new(lower, upper)
        }
        Op::Caret => {
            let lower = pack_version_parts(maj, min_opt.unwrap_or(0), pat_opt.unwrap_or(0));
            let upper = if maj > 0 {
                pack_version_parts(maj, VERSION_COMPONENT_CAP, VERSION_COMPONENT_CAP)
            } else {
                match (min_opt, pat_opt) {
                    (Some(m), _) if m > 0 => pack_version_parts(0, m, VERSION_COMPONENT_CAP),
                    (Some(0), Some(p)) => pack_version_parts(0, 0, p),
                    (Some(0), None) => pack_version_parts(0, 0, VERSION_COMPONENT_CAP),
                    (None, _) => {
                        pack_version_parts(0, VERSION_COMPONENT_CAP, VERSION_COMPONENT_CAP)
                    }
                    _ => pack_version_parts(0, VERSION_COMPONENT_CAP, VERSION_COMPONENT_CAP),
                }
            };
            VersionBounds::new(lower, upper)
        }
        Op::Wildcard => match min_opt {
            Some(m) => VersionBounds::new(
                pack_version_parts(maj, m, 0),
                pack_version_parts(maj, m, VERSION_COMPONENT_CAP),
            ),
            None => VersionBounds::new(
                pack_version_parts(maj, 0, 0),
                pack_version_parts(maj, VERSION_COMPONENT_CAP, VERSION_COMPONENT_CAP),
            ),
        },
        _ => VersionBounds::unbounded(),
    }
}

fn parse_single_clause_req(clause: &str) -> KbResult<VersionReq> {
    let trimmed = clause.trim();
    if trimmed.is_empty() {
        return Err(KbError::BadRequest(
            "version_range clause must not be empty".into(),
        ));
    }

    // Handle hyphen range shorthand: e.g. "3.0.0 - 4.2.0" or "3.0 - 4.2"
    if let Some((lhs, rhs)) = split_hyphen_range(trimmed) {
        let lower = normalize_comparator(&format!(">={lhs}"))?;
        let upper = normalize_comparator(&format!("<={rhs}"))?;
        let combined = format!("{lower}, {upper}");
        return VersionReq::parse(&combined).map_err(|e| {
            KbError::BadRequest(format!(
                "invalid hyphen version_range `{clause}` (normalized `{combined}`): {e}"
            ))
        });
    }

    let raw_tokens = tokenize_comparators(trimmed)?;
    if raw_tokens.is_empty() {
        return Err(KbError::BadRequest(format!(
            "invalid empty version_range `{clause}`"
        )));
    }

    let mut normalized = Vec::with_capacity(raw_tokens.len());
    for tok in raw_tokens {
        normalized.push(normalize_comparator(&tok)?);
    }

    let joined = normalized.join(", ");
    VersionReq::parse(&joined).map_err(|e| {
        KbError::BadRequest(format!(
            "invalid version_range `{clause}` (normalized `{joined}`): {e}"
        ))
    })
}

fn split_hyphen_range(s: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = s.split_once(" - ")?;
    let lhs = lhs.trim();
    let rhs = rhs.trim();
    if lhs.is_empty() || rhs.is_empty() || rhs.contains(" - ") {
        return None;
    }
    // Reject if either side already starts with a comparator operator or contains commas.
    if lhs.contains(',') || rhs.contains(',') {
        return None;
    }
    Some((lhs, rhs))
}

fn tokenize_comparators(clause: &str) -> KbResult<Vec<String>> {
    let mut out = Vec::new();
    for comma_part in clause.split(',') {
        let seg = comma_part.trim();
        if seg.is_empty() {
            return Err(KbError::BadRequest(format!(
                "empty comparator segment in version_range `{clause}`"
            )));
        }
        let mut iter = seg.split_whitespace().peekable();
        while let Some(word) = iter.next() {
            if is_standalone_operator(word) {
                let Some(next) = iter.next() else {
                    return Err(KbError::BadRequest(format!(
                        "dangling operator `{word}` in version_range `{clause}`"
                    )));
                };
                out.push(format!("{word}{next}"));
            } else {
                out.push(word.to_string());
            }
        }
    }
    Ok(out)
}

fn is_standalone_operator(s: &str) -> bool {
    matches!(s, ">=" | "<=" | "==" | ">" | "<" | "=" | "^" | "~")
}

fn strip_v_prefix(s: &str) -> &str {
    if let Some(rest) = s.strip_prefix(['v', 'V'])
        && rest.bytes().next().is_some_and(|b| b.is_ascii_digit())
    {
        return rest;
    }
    s
}

fn split_operator(tok: &str) -> (Option<&'static str>, &str) {
    let trimmed = tok.trim();
    for (prefix, canon) in [
        (">=", ">="),
        ("<=", "<="),
        ("==", "="),
        (">", ">"),
        ("<", "<"),
        ("=", "="),
        ("^", "^"),
        ("~", "~"),
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return (Some(canon), rest.trim());
        }
    }
    (None, trimmed)
}

fn is_wildcard_component(seg: &str) -> bool {
    matches!(seg, "*" | "x" | "X")
}

fn is_digits(seg: &str) -> bool {
    !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit())
}

fn normalize_comparator(raw_tok: &str) -> KbResult<String> {
    let (op_opt, body_raw) = split_operator(raw_tok);
    if body_raw.is_empty() {
        return Err(KbError::BadRequest(format!(
            "missing version in comparator `{raw_tok}`"
        )));
    }
    let body = strip_v_prefix(body_raw);

    // Split core numeric/wildcard portion from optional `-prerelease` / `+build` suffix.
    let suffix_idx = body.find(['-', '+']).unwrap_or(body.len());
    let (core, suffix) = body.split_at(suffix_idx);
    let parts: Vec<&str> = core.split('.').collect();
    if parts.is_empty() || parts.len() > 3 {
        return Err(KbError::BadRequest(format!(
            "invalid semver comparator `{raw_tok}`"
        )));
    }

    let has_wildcard = parts.iter().any(|p| is_wildcard_component(p));
    if has_wildcard {
        if !suffix.is_empty() {
            return Err(KbError::BadRequest(format!(
                "wildcard comparator `{raw_tok}` cannot have a prerelease/build suffix"
            )));
        }
        return normalize_wildcard_comparator(raw_tok, op_opt, &parts);
    }

    // Validate all numeric core segments.
    if !parts.iter().all(|p| is_digits(p)) {
        return Err(KbError::BadRequest(format!(
            "non-numeric version segment in `{raw_tok}`"
        )));
    }

    match op_opt {
        Some(op) => Ok(format!("{op}{core}{suffix}")),
        None => {
            if !suffix.is_empty() {
                if parts.len() != 3 {
                    return Err(KbError::BadRequest(format!(
                        "prerelease version `{raw_tok}` requires major.minor.patch"
                    )));
                }
                return Ok(format!("={core}{suffix}"));
            }
            match parts.len() {
                1 => Ok(format!("{}.*", parts[0])),
                2 => Ok(format!("{}.{}.*", parts[0], parts[1])),
                3 => Ok(format!("={core}")),
                _ => unreachable!(),
            }
        }
    }
}

fn normalize_wildcard_comparator(
    raw_tok: &str,
    op_opt: Option<&'static str>,
    parts: &[&str],
) -> KbResult<String> {
    // Supported wildcard patterns: "*", "*.*", "*.*.*", "M.*", "M.*.*", "M.m.*"
    let pattern = match parts {
        [a] if is_wildcard_component(a) => None,
        [a, b] if is_wildcard_component(a) && is_wildcard_component(b) => None,
        [a, b, c]
            if is_wildcard_component(a) && is_wildcard_component(b) && is_wildcard_component(c) =>
        {
            None
        }
        [maj, b] if is_digits(maj) && is_wildcard_component(b) => Some((*maj, None)),
        [maj, b, c] if is_digits(maj) && is_wildcard_component(b) && is_wildcard_component(c) => {
            Some((*maj, None))
        }
        [maj, min, c] if is_digits(maj) && is_digits(min) && is_wildcard_component(c) => {
            Some((*maj, Some(*min)))
        }
        _ => {
            return Err(KbError::BadRequest(format!(
                "unsupported wildcard pattern in `{raw_tok}`"
            )));
        }
    };

    match (op_opt, pattern) {
        (None | Some("="), None) => Ok("*".to_string()),
        (None | Some("="), Some((maj, None))) => Ok(format!("{maj}.*")),
        (None | Some("="), Some((maj, Some(min)))) => Ok(format!("{maj}.{min}.*")),
        (Some(">="), Some((maj, None))) => Ok(format!(">={maj}.0.0")),
        (Some(">="), Some((maj, Some(min)))) => Ok(format!(">={maj}.{min}.0")),
        (Some("<"), Some((maj, None))) => Ok(format!("<{maj}.0.0")),
        (Some("<"), Some((maj, Some(min)))) => Ok(format!("<{maj}.{min}.0")),
        (Some("<="), Some((maj, None))) => Ok(format!("<={maj}")),
        (Some("<="), Some((maj, Some(min)))) => Ok(format!("<={maj}.{min}")),
        (Some(">"), Some((maj, None))) => Ok(format!(">{maj}")),
        (Some(">"), Some((maj, Some(min)))) => Ok(format!(">{maj}.{min}")),
        (Some("^"), Some((maj, None))) => Ok(format!("^{maj}")),
        (Some("^"), Some((maj, Some(min)))) => Ok(format!("^{maj}.{min}")),
        (Some("~"), Some((maj, None))) => Ok(format!("~{maj}")),
        (Some("~"), Some((maj, Some(min)))) => Ok(format!("~{maj}.{min}")),
        _ => Err(KbError::BadRequest(format!(
            "cannot combine operator with unbounded wildcard in `{raw_tok}`"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_semver_with_exact_formula() {
        assert_eq!(pack_version_str("0.0.0").unwrap(), 0);
        assert_eq!(pack_version_str("0.41.0").unwrap(), 41_000);
        assert_eq!(pack_version_str("3.8.0").unwrap(), 3_008_000);
        assert_eq!(pack_version_str("v3.13.0").unwrap(), 3_013_000);
        assert_eq!(pack_version_str("15.3.1").unwrap(), 15_003_001);
        assert_eq!(pack_version_str("15.3").unwrap(), 15_003_000);
        assert_eq!(pack_version_str("15").unwrap(), 15_000_000);
        assert_eq!(pack_version_str("3.8.0-rc.1").unwrap(), 3_008_000);
        assert_eq!(pack_version_parts(3, 1500, 2000), 3_999_999);
    }

    #[test]
    fn shorthand_major_and_minor_wildcards_match_and_bound_accurately() {
        let r3 = VersionRangeSpec::parse("3.x").unwrap();
        assert_eq!(r3.bounds(), VersionBounds::new(3_000_000, 3_999_999));
        assert!(r3.matches_str("3.0.0").unwrap());
        assert!(r3.matches_str("3.13.0").unwrap());
        assert!(!r3.matches_str("2.9.9").unwrap());
        assert!(!r3.matches_str("4.0.0").unwrap());

        let r15 = VersionRangeSpec::parse("15.x").unwrap();
        assert_eq!(r15.bounds(), VersionBounds::new(15_000_000, 15_999_999));
        assert!(r15.matches_str("15.3.0").unwrap());
        assert!(!r15.matches_str("14.2.5").unwrap());
        assert!(!r15.matches_str("16.0.0").unwrap());

        let r38 = VersionRangeSpec::parse("3.8.X").unwrap();
        assert_eq!(r38.bounds(), VersionBounds::new(3_008_000, 3_008_999));
        assert!(r38.matches_str("3.8.0").unwrap());
        assert!(r38.matches_str("3.8.42").unwrap());
        assert!(!r38.matches_str("3.9.0").unwrap());

        let r_bare_major = VersionRangeSpec::parse("15").unwrap();
        assert_eq!(r_bare_major.bounds(), r15.bounds());
        assert!(r_bare_major.matches_str("15.4.1").unwrap());

        let r_bare_minor = VersionRangeSpec::parse("v3.8").unwrap();
        assert_eq!(r_bare_minor.bounds(), r38.bounds());
        assert!(r_bare_minor.matches_str("3.8.9").unwrap());
        assert!(!r_bare_minor.matches_str("3.9.0").unwrap());
    }

    #[test]
    fn compound_ranges_and_hyphen_ranges_work() {
        let spec = VersionRangeSpec::parse(">=3.0.0, <4.0.0").unwrap();
        assert_eq!(spec.bounds(), VersionBounds::new(3_000_000, 3_999_999));
        assert!(spec.matches_str("3.0.0").unwrap());
        assert!(spec.matches_str("3.99.5").unwrap());
        assert!(!spec.matches_str("2.99.9").unwrap());
        assert!(!spec.matches_str("4.0.0").unwrap());

        // Space-separated npm style & whitespace after operators
        let spaced = VersionRangeSpec::parse(">= 3.2.0 < 3.10.0").unwrap();
        assert_eq!(spaced.bounds(), VersionBounds::new(3_002_000, 3_009_999));
        assert!(spaced.matches_str("3.2.0").unwrap());
        assert!(spaced.matches_str("3.9.9").unwrap());
        assert!(!spaced.matches_str("3.10.0").unwrap());
        assert!(!spaced.matches_str("3.1.9").unwrap());

        // Hyphen range
        let hyphen = VersionRangeSpec::parse("1.2.0 - 2.4.5").unwrap();
        assert_eq!(hyphen.bounds(), VersionBounds::new(1_002_000, 2_004_005));
        assert!(hyphen.matches_str("1.2.0").unwrap());
        assert!(hyphen.matches_str("2.4.5").unwrap());
        assert!(!hyphen.matches_str("2.4.6").unwrap());

        // OR union
        let union = VersionRangeSpec::parse("14.x || 16.x").unwrap();
        assert_eq!(union.bounds(), VersionBounds::new(14_000_000, 16_999_999));
        assert!(union.matches_str("14.2.0").unwrap());
        assert!(!union.matches_str("15.0.0").unwrap());
        assert!(union.matches_str("16.1.0").unwrap());
    }

    #[test]
    fn exact_versions_and_prereleases_match_strictly() {
        let exact = VersionRangeSpec::parse("3.8.0").unwrap();
        assert_eq!(exact.bounds(), VersionBounds::new(3_008_000, 3_008_000));
        assert!(exact.matches_str("3.8.0").unwrap());
        assert!(!exact.matches_str("3.8.1").unwrap());
        assert!(!exact.matches_str("3.9.0").unwrap());
        assert!(!exact.matches_str("3.8.0-rc.1").unwrap());

        let exact_eq = VersionRangeSpec::parse("==v3.8.0").unwrap();
        assert_eq!(exact_eq.bounds(), VersionBounds::new(3_008_000, 3_008_000));
        assert!(exact_eq.matches_str("3.8.0").unwrap());
        assert!(!exact_eq.matches_str("3.8.1").unwrap());

        let pre_exact = VersionRangeSpec::parse("3.8.0-rc.1").unwrap();
        assert_eq!(pre_exact.bounds(), VersionBounds::new(3_008_000, 3_008_000));
        assert!(pre_exact.matches_str("3.8.0-rc.1").unwrap());
        assert!(!pre_exact.matches_str("3.8.0-rc.2").unwrap());
        assert!(!pre_exact.matches_str("3.8.0").unwrap());

        let pre_range = VersionRangeSpec::parse(">=3.0.0-alpha.1, <4.0.0").unwrap();
        assert_eq!(pre_range.bounds(), VersionBounds::new(3_000_000, 3_999_999));
        assert!(pre_range.matches_str("3.0.0-alpha.1").unwrap());
        assert!(pre_range.matches_str("3.0.0-rc.2").unwrap());
        assert!(pre_range.matches_str("3.0.0").unwrap());
        assert!(pre_range.matches_str("3.8.0").unwrap());
        assert!(!pre_range.matches_str("3.0.0-alpha.0").unwrap());
        assert!(!pre_range.matches_str("4.0.0").unwrap());

        // Exclusive upper bound with prerelease must remain a sound superset for SQL pre-filtering
        let pre_lt = VersionRangeSpec::parse(">=3.0.0-alpha.1, <3.0.0-rc.2").unwrap();
        let rc1 = parse_semver_version("3.0.0-rc.1").unwrap();
        assert!(pre_lt.matches(&rc1));
        assert!(pre_lt.bounds().contains(pack_semver(&rc1)));
        assert!(!pre_lt.matches_str("3.0.0-rc.2").unwrap());
        assert!(!pre_lt.matches_str("3.0.0").unwrap());

        // Peer prerelease lower bound with stable exclusive upper bound (`>=3.0.0-alpha.1, <3.0.0`)
        let pre_lt_stable = VersionRangeSpec::parse(">=3.0.0-alpha.1, <3.0.0").unwrap();
        let beta1 = parse_semver_version("3.0.0-beta.1").unwrap();
        assert!(pre_lt_stable.matches(&beta1));
        assert_eq!(pre_lt_stable.bounds(), VersionBounds::new(3_000_000, 3_000_000));
        assert!(pre_lt_stable.bounds().contains(pack_semver(&beta1)));
        assert!(!pre_lt_stable.matches_str("3.0.0").unwrap());

        let pre_lt_zero = VersionRangeSpec::parse(">=0.0.0-alpha.1, <0.0.0").unwrap();
        let zero_beta = parse_semver_version("0.0.0-beta.1").unwrap();
        assert!(pre_lt_zero.matches(&zero_beta));
        assert_eq!(pre_lt_zero.bounds(), VersionBounds::new(0, 0));
        assert!(pre_lt_zero.bounds().contains(pack_semver(&zero_beta)));
        assert!(!pre_lt_zero.matches_str("0.0.0").unwrap());
    }

    #[test]
    fn caret_tilde_and_zero_major_bounds_match_semver() {
        let caret_0 = VersionRangeSpec::parse("^0.41.0").unwrap();
        assert_eq!(caret_0.bounds(), VersionBounds::new(41_000, 41_999));
        assert!(caret_0.matches_str("0.41.0").unwrap());
        assert!(caret_0.matches_str("0.41.9").unwrap());
        assert!(!caret_0.matches_str("0.42.0").unwrap());

        let caret_00 = VersionRangeSpec::parse("^0.0.3").unwrap();
        assert_eq!(caret_00.bounds(), VersionBounds::new(3, 3));
        assert!(caret_00.matches_str("0.0.3").unwrap());
        assert!(!caret_00.matches_str("0.0.4").unwrap());

        let tilde = VersionRangeSpec::parse("~1.2.3").unwrap();
        assert_eq!(tilde.bounds(), VersionBounds::new(1_002_003, 1_002_999));
        assert!(tilde.matches_str("1.2.3").unwrap());
        assert!(tilde.matches_str("1.2.9").unwrap());
        assert!(!tilde.matches_str("1.3.0").unwrap());

        let star = VersionRangeSpec::parse("*").unwrap();
        assert_eq!(star.bounds(), VersionBounds::unbounded());
        assert!(star.matches_str("0.0.1").unwrap());
        assert!(star.matches_str("99.99.99").unwrap());
    }

    #[test]
    fn sql_bounds_are_always_a_sound_superset_of_exact_semver_matches() {
        let ranges = [
            "*",
            "3.x",
            "15.x",
            "3.8.x",
            "0.41.x",
            "3.8.0",
            "=3.8.0",
            "3.8.0-rc.1",
            "^3.8.0",
            "^0.41.0",
            "^0.0.3",
            "^0.0",
            "^0",
            "~1.2.3",
            "~1.2",
            "~1",
            ">=3.0.0, <4.0.0",
            ">3.0.0, <=3.8.0",
            ">3.0.0-alpha.1, <3.0.0-rc.2",
            ">=3.0.0-alpha.1, <3.0.0",
            ">=0.0.0-alpha.1, <0.0.0",
            ">=3.0.0-alpha.1, <4.0.0",
            "<0.0.0",
            ">=4.0.0, <3.0.0",
            "1.2.0 - 2.0.0",
            "14.x || 15.x",
            ">3.8",
            "<=3.8",
        ];
        let versions = [
            "0.0.0-alpha.1",
            "0.0.0-beta.1",
            "0.0.0",
            "0.0.1",
            "0.0.3",
            "0.0.4",
            "0.41.0",
            "0.41.5",
            "0.42.0",
            "1.0.0",
            "1.2.0",
            "1.2.3",
            "1.2.9",
            "1.3.0",
            "2.0.0",
            "2.0.1",
            "3.0.0-alpha.1",
            "3.0.0-beta.1",
            "3.0.0-rc.1",
            "3.0.0-rc.2",
            "3.0.0",
            "3.0.1",
            "3.8.0-rc.1",
            "3.8.0",
            "3.8.1",
            "3.9.0",
            "3.999.999",
            "4.0.0",
            "14.0.0",
            "14.9.1",
            "15.0.0",
            "15.3.2",
            "16.0.0",
        ];

        for range_str in ranges {
            let spec = VersionRangeSpec::parse(range_str)
                .unwrap_or_else(|e| panic!("failed to parse `{range_str}`: {e}"));
            let bounds = spec.bounds();
            for ver_str in versions {
                let ver = parse_semver_version(ver_str).unwrap();
                if spec.matches(&ver) {
                    let packed = pack_semver(&ver);
                    assert!(
                        bounds.contains(packed),
                        "SOUNDNESS VIOLATION: range `{range_str}` matched `{ver_str}` (packed={packed}), but bounds={bounds:?} excluded it!"
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_ranges_and_versions() {
        for bad in [
            "", "   ", "abc", "3.*.1", "3.x-rc.1", ">= ", "14.x ||", "1.2.3.4",
        ] {
            assert!(
                VersionRangeSpec::parse(bad).is_err(),
                "expected invalid range `{bad}` to error"
            );
        }
        for bad_ver in ["", "3.x", ">=3.0.0", "1.2.3.4", "not-a-version"] {
            assert!(
                parse_semver_version(bad_ver).is_err(),
                "expected invalid version `{bad_ver}` to error"
            );
        }
        assert!(parse_version_req("14.x || 15.x").is_err());
    }

    #[test]
    fn unsatisfiable_range_has_empty_bounds() {
        let empty = VersionRangeSpec::parse(">=4.0.0, <3.0.0").unwrap();
        assert!(empty.bounds().is_empty());
        assert!(!empty.matches_str("3.5.0").unwrap());
    }

    #[test]
    fn convenience_helpers_and_slug_normalization_work() {
        assert!(matches_version_range(">=3.0.0, <4.0.0", "3.13.0").unwrap());
        assert!(!matches_version_range(">=3.0.0, <4.0.0", "4.0.0").unwrap());
        assert_eq!(
            version_range_bounds("3.x").unwrap(),
            VersionBounds::new(3_000_000, 3_999_999)
        );
        assert_eq!(
            normalize_taxonomy_slug("  Payments  ").as_deref(),
            Some("payments")
        );
        assert_eq!(normalize_taxonomy_slug("   "), None);
    }
}
