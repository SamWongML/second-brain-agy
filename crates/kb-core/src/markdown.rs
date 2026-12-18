use std::path::Path;
use std::sync::LazyLock;

use pulldown_cmark::{Event, Options, Parser, Tag, TagEnd};
use regex::Regex;

use crate::error::{KbError, KbResult};
use crate::frontmatter::parse_frontmatter;
use crate::tokens::{estimate_tokens, normalize_vault_path};
use crate::types::{
    AutoFenceSpan, Frontmatter, HeadingNode, MarkdownLinkRef, PinCallout, WikilinkRef,
};

static WIKILINK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\[\[([^\]|#]+)(?:#[^\]|]+)?(?:\|([^\]]+))?\]\]").unwrap());

pub const AUTO_FENCE_START: &str = "<!-- kb:auto:start -->";
pub const AUTO_FENCE_END: &str = "<!-- kb:auto:end -->";

#[derive(Debug, Clone)]
pub struct ParsedMarkdown {
    pub frontmatter: Frontmatter,
    pub body: String,
    pub body_start_line: usize,
    pub headings: Vec<HeadingNode>,
    pub wikilinks: Vec<WikilinkRef>,
    pub markdown_links: Vec<MarkdownLinkRef>,
    pub pin_callouts: Vec<PinCallout>,
    pub auto_fences: Vec<AutoFenceSpan>,
    pub l0_abstract: String,
}

/// Parse Markdown structure (frontmatter, heading hierarchy, wikilinks skipping code blocks,
/// `> [!important]` / `> [!pin]` callouts, and `<!-- kb:auto:start/end -->` spans).
pub fn parse_markdown(raw: &str) -> KbResult<ParsedMarkdown> {
    let (frontmatter, body) = parse_frontmatter(raw)?;
    let prefix_bytes = raw.len().saturating_sub(body.len());
    let fm_line_count = raw[..prefix_bytes].lines().count();
    let body_start_line = fm_line_count + 1;

    let raw_lines: Vec<&str> = body.split_inclusive('\n').collect();
    let lines: Vec<&str> = raw_lines
        .iter()
        .map(|l| l.trim_end_matches(['\r', '\n']))
        .collect();
    let mut active_fence: Option<(u8, usize)> = None;
    let mut headings: Vec<HeadingNode> = Vec::new();
    let mut heading_stack: Vec<(u8, String)> = Vec::new();
    let mut wikilinks: Vec<WikilinkRef> = Vec::new();
    let mut pin_callouts: Vec<PinCallout> = Vec::new();
    let mut auto_fences: Vec<AutoFenceSpan> = Vec::new();

    // Extract frontmatter supersedes/depends_on wikilinks too
    for raw_link in frontmatter
        .supersedes
        .iter()
        .chain(frontmatter.depends_on.iter())
    {
        for cap in WIKILINK_RE.captures_iter(raw_link) {
            wikilinks.push(WikilinkRef {
                target: cap[1].trim().to_string(),
                alias: cap.get(2).map(|m| m.as_str().trim().to_string()),
                line: 1,
            });
        }
    }

    let mut active_callout: Option<(String, usize, Vec<String>)> = None;
    let mut active_auto_fence: Option<(usize, usize)> = None;
    let mut byte_offset = prefix_bytes;

    for (idx, (&raw_line, &line)) in raw_lines.iter().zip(lines.iter()).enumerate() {
        let abs_line = body_start_line + idx;
        let trimmed = line.trim_start();

        // Track CommonMark fenced code blocks (matching exact fence char and >= opening length)
        if let Some((f_char, f_len)) = active_fence {
            if is_closing_fence(trimmed, f_char, f_len) {
                active_fence = None;
            }
            byte_offset += raw_line.len();
            continue;
        } else if let Some((f_char, f_len)) = parse_opening_fence(trimmed) {
            active_fence = Some((f_char, f_len));
            byte_offset += raw_line.len();
            continue;
        }

        // Track opt-in auto-fenced blocks (storing exact byte offsets into `raw`, CRLF-safe)
        if let Some(rel_start) = line.find(AUTO_FENCE_START) {
            active_auto_fence = Some((byte_offset + rel_start, abs_line));
        } else if let Some(rel_end) = line.find(AUTO_FENCE_END)
            && let Some((start_b, start_l)) = active_auto_fence.take()
        {
            auto_fences.push(AutoFenceSpan {
                byte_start: start_b,
                byte_end: byte_offset + rel_end + AUTO_FENCE_END.len(),
                line_start: start_l,
                line_end: abs_line,
            });
        }

        // Track Obsidian > [!important] and > [!pin] callouts
        if let Some(rest) = trimmed.strip_prefix('>') {
            let inner = rest.trim_start();
            let lower = inner.to_ascii_lowercase();
            if lower.starts_with("[!important]") || lower.starts_with("[!pin]") {
                if let Some((kind, l_start, buf)) = active_callout.take() {
                    pin_callouts.push(PinCallout {
                        kind,
                        line_start: l_start,
                        line_end: abs_line.saturating_sub(1),
                        content: buf.join("\n"),
                    });
                }
                let kind = if lower.starts_with("[!important]") {
                    "important"
                } else {
                    "pin"
                };
                active_callout = Some((kind.to_string(), abs_line, vec![inner.to_string()]));
            } else if let Some((_, _, ref mut buf)) = active_callout {
                buf.push(inner.to_string());
            }
        } else if let Some((kind, l_start, buf)) = active_callout.take() {
            pin_callouts.push(PinCallout {
                kind,
                line_start: l_start,
                line_end: abs_line.saturating_sub(1),
                content: buf.join("\n"),
            });
        }

        // Track ATX headings (# .. ######)
        if let Some((level, title)) = parse_atx_heading(trimmed) {
            while let Some((top_lvl, _)) = heading_stack.last() {
                if *top_lvl >= level {
                    heading_stack.pop();
                } else {
                    break;
                }
            }
            let prefix_hashes = "#".repeat(level as usize);
            heading_stack.push((level, format!("{prefix_hashes} {title}")));
            let disambiguated = heading_stack
                .iter()
                .map(|(_, t)| t.as_str())
                .collect::<Vec<_>>()
                .join(" > ");

            headings.push(HeadingNode {
                level,
                title,
                disambiguated_path: disambiguated,
                line_start: abs_line,
                line_end: abs_line,
                token_estimate: 0,
            });
        }

        // Extract [[wikilinks]] outside single or multi-backtick inline code spans
        let cleaned_inline = strip_inline_code(line);
        for cap in WIKILINK_RE.captures_iter(&cleaned_inline) {
            wikilinks.push(WikilinkRef {
                target: cap[1].trim().to_string(),
                alias: cap.get(2).map(|m| m.as_str().trim().to_string()),
                line: abs_line,
            });
        }

        byte_offset += raw_line.len();
    }

    if let Some((kind, l_start, buf)) = active_callout.take() {
        pin_callouts.push(PinCallout {
            kind,
            line_start: l_start,
            line_end: body_start_line + lines.len().saturating_sub(1),
            content: buf.join("\n"),
        });
    }

    // Compute line_end and token_estimate for each heading section
    let total_last_line = body_start_line + lines.len().saturating_sub(1);
    for idx in 0..headings.len() {
        let lvl = headings[idx].level;
        let mut end = total_last_line;
        for next in &headings[idx + 1..] {
            if next.level <= lvl {
                end = next.line_start.saturating_sub(1);
                break;
            }
        }
        headings[idx].line_end = end.max(headings[idx].line_start);
        let rel_start = headings[idx].line_start.saturating_sub(body_start_line);
        let rel_end = headings[idx]
            .line_end
            .saturating_sub(body_start_line)
            .min(lines.len().saturating_sub(1));
        if rel_start <= rel_end && rel_start < lines.len() {
            let section_text = lines[rel_start..=rel_end].join("\n");
            headings[idx].token_estimate = estimate_tokens(&section_text);
        }
    }

    let markdown_links = extract_markdown_links(&body, body_start_line);
    let l0_abstract = build_l0_abstract(&frontmatter, &body);

    Ok(ParsedMarkdown {
        frontmatter,
        body,
        body_start_line,
        headings,
        wikilinks,
        markdown_links,
        pin_callouts,
        auto_fences,
        l0_abstract,
    })
}

/// Extract standard Markdown relative vault links `[label](target.md#anchor)` using the
/// `pulldown-cmark` AST (automatically skipping fenced code blocks, indented code blocks,
/// inline code spans, and embedded images `![alt](...)`).
///
/// External URLs (`http://`, `https://`, `mailto:`, `data:`, `javascript:`, etc.) and pure
/// local fragment anchors (`#heading`) are excluded cleanly. Relative prefixes (`./`, `../`)
/// are preserved on `target` so callers can resolve against the source document directory and
/// reject vault escapes fail-closed via [`resolve_relative_vault_link`].
pub fn extract_markdown_links(body: &str, body_start_line: usize) -> Vec<MarkdownLinkRef> {
    if body.is_empty() {
        return Vec::new();
    }

    let mut line_starts = vec![0usize];
    for (idx, b) in body.bytes().enumerate() {
        if b == b'\n' && idx + 1 < body.len() {
            line_starts.push(idx + 1);
        }
    }
    let start_line_base = body_start_line.max(1);
    let line_of_byte = |byte_offset: usize| -> usize {
        let idx = line_starts
            .partition_point(|&start| start <= byte_offset)
            .saturating_sub(1);
        start_line_base + idx
    };

    struct ActiveLink {
        dest_url: String,
        line: usize,
        label: String,
    }

    let opts = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    let parser = Parser::new_ext(body, opts).into_offset_iter();

    let mut out = Vec::new();
    let mut stack: Vec<ActiveLink> = Vec::new();

    for (event, range) in parser {
        match event {
            Event::Start(Tag::Link { dest_url, .. }) => {
                stack.push(ActiveLink {
                    dest_url: dest_url.into_string(),
                    line: line_of_byte(range.start),
                    label: String::new(),
                });
            }
            Event::End(TagEnd::Link) => {
                if let Some(link) = stack.pop()
                    && let Some((target, anchor)) = parse_relative_markdown_href(&link.dest_url)
                {
                    out.push(MarkdownLinkRef {
                        target,
                        anchor,
                        label: link.label.trim().to_string(),
                        line: link.line,
                    });
                }
            }
            Event::Text(text) | Event::Code(text) => {
                if let Some(active) = stack.last_mut() {
                    active.label.push_str(&text);
                }
            }
            Event::SoftBreak | Event::HardBreak => {
                if let Some(active) = stack.last_mut()
                    && !active.label.ends_with(' ')
                {
                    active.label.push(' ');
                }
            }
            _ => {}
        }
    }

    out
}

/// Split a Markdown link `dest_url` into `(target_path, optional_anchor)` if it is a relative
/// vault link; returns `None` for external URLs (`http://`, `https://`, `mailto:`, any URI
/// scheme) and pure local fragment anchors (`#section`).
fn parse_relative_markdown_href(raw_url: &str) -> Option<(String, Option<String>)> {
    let trimmed = raw_url.trim().trim_matches('<').trim_matches('>').trim();
    if trimmed.is_empty() || trimmed.starts_with('#') || has_uri_scheme(trimmed) {
        return None;
    }

    let (before_anchor, anchor) = match trimmed.split_once('#') {
        Some((p, a)) => {
            let clean_a = a.trim();
            (
                p.trim(),
                (!clean_a.is_empty()).then(|| clean_a.to_string()),
            )
        }
        None => (trimmed, None),
    };

    // Strip any query string (`?foo=bar`) from target path cleanly.
    let path_only = before_anchor
        .split_once('?')
        .map(|(p, _)| p)
        .unwrap_or(before_anchor)
        .trim()
        .replace('\\', "/");

    if path_only.is_empty() {
        return None;
    }

    Some((path_only, anchor))
}

fn has_uri_scheme(url: &str) -> bool {
    let Some((scheme, _)) = url.split_once(':') else {
        return false;
    };
    let mut chars = scheme.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_alphabetic()
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
}

/// Resolve a relative vault link target against `source_rel_path`'s parent directory, failing
/// closed (`None`) on absolute paths, URI schemes, `..` traversal escaping the vault root, or
/// internal `.git`/`.obsidian`/`.kb` paths.
pub fn resolve_relative_vault_link(source_rel_path: &str, raw_target: &str) -> Option<String> {
    let (target_path, _) = parse_relative_markdown_href(raw_target)?;
    if target_path.starts_with('/') {
        return None;
    }

    let mut parts: Vec<String> = Path::new(&source_rel_path.replace('\\', "/"))
        .parent()
        .map(|p| {
            p.components()
                .filter_map(|c| match c {
                    std::path::Component::Normal(seg) => {
                        let s = seg.to_string_lossy();
                        (!s.is_empty()).then(|| s.into_owned())
                    }
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default();

    for seg in target_path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                // Fail closed: escaping above vault root is strictly rejected.
                parts.pop()?;
            }
            other => parts.push(other.to_string()),
        }
    }

    if parts.is_empty() {
        return None;
    }

    normalize_vault_path(&parts.join("/")).ok()
}

/// Parse a trimmed ATX Markdown heading line (`#`..`######`) into `(level, title)`.
pub fn parse_atx_heading(trimmed: &str) -> Option<(u8, String)> {
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = &trimmed[hashes..];
    if !rest.starts_with(' ') && !rest.starts_with('\t') {
        return None;
    }
    let title = rest.trim().trim_end_matches('#').trim().to_string();
    if title.is_empty() {
        return None;
    }
    Some((hashes as u8, title))
}

fn parse_opening_fence(trimmed: &str) -> Option<(u8, usize)> {
    let first = *trimmed.as_bytes().first()?;
    if first != b'`' && first != b'~' {
        return None;
    }
    let count = trimmed.bytes().take_while(|&b| b == first).count();
    if count < 3 {
        return None;
    }
    // CommonMark: backtick info strings cannot contain backticks
    if first == b'`' && trimmed[count..].contains('`') {
        return None;
    }
    Some((first, count))
}

fn is_closing_fence(trimmed: &str, fence_char: u8, min_len: usize) -> bool {
    let count = trimmed.bytes().take_while(|&b| b == fence_char).count();
    count >= min_len && trimmed[count..].trim().is_empty()
}

/// Split a single line into `(is_code_span, slice)` chunks respecting CommonMark multi-backtick spans.
fn split_inline_code_spans(line: &str) -> Vec<(bool, &str)> {
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut plain_start = 0usize;

    while pos < bytes.len() {
        if bytes[pos] != b'`' {
            pos += 1;
            continue;
        }
        let open_start = pos;
        while pos < bytes.len() && bytes[pos] == b'`' {
            pos += 1;
        }
        let ticks = pos - open_start;

        // Find matching closing run of exact length `ticks`
        let mut scan = pos;
        let mut matched_end = None;
        while scan < bytes.len() {
            if bytes[scan] == b'`' {
                let close_start = scan;
                while scan < bytes.len() && bytes[scan] == b'`' {
                    scan += 1;
                }
                if scan - close_start == ticks {
                    matched_end = Some(scan);
                    break;
                }
            } else {
                scan += 1;
            }
        }

        if let Some(end) = matched_end {
            if open_start > plain_start {
                out.push((false, &line[plain_start..open_start]));
            }
            out.push((true, &line[open_start..end]));
            pos = end;
            plain_start = end;
        }
    }

    if plain_start < line.len() {
        out.push((false, &line[plain_start..]));
    }
    out
}

fn strip_inline_code(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    for (is_code, seg) in split_inline_code_spans(line) {
        if !is_code {
            out.push_str(seg);
        }
    }
    out
}

fn build_l0_abstract(fm: &Frontmatter, body: &str) -> String {
    let mut summary_lines = Vec::new();
    for line in body.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') || t.starts_with("```") || t.starts_with("<!--") {
            continue;
        }
        summary_lines.push(t);
        if summary_lines.join(" ").len() >= 220 {
            break;
        }
    }
    let joined = summary_lines.join(" ");
    if joined.is_empty() {
        fm.title
            .clone()
            .unwrap_or_else(|| "(empty note)".to_string())
    } else if joined.len() > 240 {
        let mut end = 240;
        while end > 0 && !joined.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &joined[..end])
    } else {
        joined
    }
}

/// Extract the exact text of a section addressed by disambiguated path (e.g. `"## Parent > ### Child"`)
/// or plain heading title.
pub fn extract_section(
    raw: &str,
    parsed: &ParsedMarkdown,
    section_query: &str,
    path_for_err: &str,
) -> KbResult<(usize, usize, String)> {
    let target = find_heading(parsed, section_query, path_for_err)?;
    let all_lines: Vec<&str> = raw.lines().collect();
    let start_idx = target.line_start.saturating_sub(1).min(all_lines.len());
    let end_idx = target.line_end.min(all_lines.len());
    let text = all_lines[start_idx..end_idx].join("\n");
    Ok((target.line_start, target.line_end, text))
}

/// Replace the body of a specific heading section while preserving the heading line and the rest of the file.
pub fn patch_section(
    raw: &str,
    section_query: &str,
    new_content: &str,
    path_for_err: &str,
) -> KbResult<String> {
    let parsed = parse_markdown(raw)?;
    let target = find_heading(&parsed, section_query, path_for_err)?;
    let all_lines: Vec<&str> = raw.lines().collect();
    let heading_idx = target.line_start.saturating_sub(1);
    let end_idx = target.line_end.min(all_lines.len());

    let mut out = Vec::new();
    // Lines up to and including the target heading line
    out.extend(
        all_lines[..=heading_idx.min(all_lines.len().saturating_sub(1))]
            .iter()
            .map(|s| s.to_string()),
    );
    if !new_content.is_empty() {
        out.push(new_content.trim_end_matches('\n').to_string());
    }
    if end_idx < all_lines.len() {
        out.extend(all_lines[end_idx..].iter().map(|s| s.to_string()));
    }
    let mut joined = out.join("\n");
    if raw.ends_with('\n') || !joined.ends_with('\n') {
        joined.push('\n');
    }
    Ok(joined)
}

/// Replace content strictly inside the first `<!-- kb:auto:start --> ... <!-- kb:auto:end -->`
/// fence outside code blocks (CRLF-safe).
pub fn patch_auto_fence(raw: &str, new_content: &str, path_for_err: &str) -> KbResult<String> {
    let parsed = parse_markdown(raw)?;
    let Some(span) = parsed.auto_fences.first() else {
        return Err(KbError::SectionNotFound {
            path: path_for_err.to_string(),
            section: AUTO_FENCE_START.to_string(),
        });
    };

    let prefix = &raw[..span.byte_start + AUTO_FENCE_START.len()];
    let suffix = &raw[span.byte_end - AUTO_FENCE_END.len()..];
    Ok(format!("{prefix}\n{}\n{suffix}", new_content.trim()))
}

/// AST/fence-safe vault wikilink rewriter that skips fenced code blocks (including nested
/// multi-backtick fences) and single/multi-backtick inline code spans.
pub fn rewrite_wikilinks_safe(raw: &str, old_target: &str, new_target: &str) -> (String, usize) {
    let mut active_fence: Option<(u8, usize)> = None;
    let mut replacements = 0usize;
    let mut out_lines = Vec::new();

    for line in raw.lines() {
        let trimmed = line.trim_start();
        if let Some((f_char, f_len)) = active_fence {
            if is_closing_fence(trimmed, f_char, f_len) {
                active_fence = None;
            }
            out_lines.push(line.to_string());
            continue;
        } else if let Some((f_char, f_len)) = parse_opening_fence(trimmed) {
            active_fence = Some((f_char, f_len));
            out_lines.push(line.to_string());
            continue;
        }

        // Preserve single and multi-backtick inline code spans untouched
        let mut rebuilt = String::with_capacity(line.len());
        for (is_code, seg) in split_inline_code_spans(line) {
            if is_code {
                rebuilt.push_str(seg);
            } else {
                let replaced = WIKILINK_RE.replace_all(seg, |caps: &regex::Captures| {
                    let full = &caps[0];
                    let target = caps[1].trim();
                    if target.eq_ignore_ascii_case(old_target) {
                        replacements += 1;
                        full.replacen(target, new_target, 1)
                    } else {
                        full.to_string()
                    }
                });
                rebuilt.push_str(&replaced);
            }
        }
        out_lines.push(rebuilt);
    }

    let mut res = out_lines.join("\n");
    if raw.ends_with('\n') {
        res.push('\n');
    }
    (res, replacements)
}

fn find_heading<'a>(
    parsed: &'a ParsedMarkdown,
    section_query: &str,
    path_for_err: &str,
) -> KbResult<&'a HeadingNode> {
    let q = section_query.trim();
    if let Some(h) = parsed
        .headings
        .iter()
        .find(|h| h.disambiguated_path.eq_ignore_ascii_case(q))
    {
        return Ok(h);
    }
    if let Some(h) = parsed.headings.iter().find(|h| {
        h.title
            .eq_ignore_ascii_case(q.trim_start_matches('#').trim())
    }) {
        return Ok(h);
    }
    Err(KbError::SectionNotFound {
        path: path_for_err.to_string(),
        section: section_query.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_disambiguated_headings_callouts_and_skips_code_wikilinks() {
        let doc = "---\ntitle: Architecture\n---\n\n# Overview\nSee [[RealLink]].\n\n## Alpha\n### Details\nAlpha detail.\n\n## Beta\n### Details\nBeta detail.\n\n> [!important]\n> Never break ACID.\n\n```rust\n// [[CodeFakeLink]]\n```\nInline `[[InlineFake]]` vs [[SecondLink|alias]].\n";
        let parsed = parse_markdown(doc).unwrap();
        assert_eq!(parsed.headings.len(), 5);
        assert_eq!(
            parsed.headings[4].disambiguated_path,
            "# Overview > ## Beta > ### Details"
        );
        assert_eq!(parsed.pin_callouts.len(), 1);
        assert_eq!(parsed.pin_callouts[0].kind, "important");
        let targets: Vec<&str> = parsed.wikilinks.iter().map(|w| w.target.as_str()).collect();
        assert_eq!(targets, vec!["RealLink", "SecondLink"]);

        let patched = patch_section(
            doc,
            "# Overview > ## Beta > ### Details",
            "Updated Beta!",
            "a.md",
        )
        .unwrap();
        assert!(patched.contains("Alpha detail."));
        assert!(patched.contains("Updated Beta!"));
        assert!(!patched.contains("Beta detail."));
    }

    #[test]
    fn wikilink_rewrite_skips_fences_and_inline_code() {
        let doc = "Link [[OldNote]], `[[OldNote]]`, and ``[[OldNote]]``.\n````md\n```rust\n[[OldNote]]\n```\n[[OldNote]]\n````\n";
        let (out, count) = rewrite_wikilinks_safe(doc, "OldNote", "NewNote");
        assert_eq!(count, 1);
        assert!(out.contains("Link [[NewNote]], `[[OldNote]]`, and ``[[OldNote]]``."));
        assert!(out.contains("```rust\n[[OldNote]]\n```\n[[OldNote]]"));
    }

    #[test]
    fn patch_auto_fence_skips_code_blocks_and_handles_crlf() {
        let doc = "---\r\ntitle: Guide\r\n---\r\n\r\n```md\r\n<!-- kb:auto:start -->\r\nExample inside fence\r\n<!-- kb:auto:end -->\r\n```\r\n\r\n<!-- kb:auto:start -->\r\nOld real content\r\n<!-- kb:auto:end -->\r\n";
        let patched = patch_auto_fence(doc, "New real content", "guide.md").unwrap();
        assert!(patched.contains("Example inside fence"));
        assert!(patched.contains("New real content"));
        assert!(!patched.contains("Old real content"));
    }

    #[test]
    fn extracts_standard_markdown_links_via_ast_skipping_code_images_and_external_urls() {
        let doc = concat!(
            "---\n",
            "title: Multi-Hop RFC\n",
            "---\n",
            "\n",
            "# Overview\n",
            "See [LanceDB Spec](./specs/lancedb.md#outbox) and [**ADR-42** `retry`](../adrs/adr-42.md#retry-policy).\n",
            "External [Website](https://example.com/docs), [HTTP](http://localhost:8080), [Email](mailto:ops@example.com), [Local](#overview), and ![Diagram](assets/arch.png) are skipped.\n",
            "Inline `[InlineFake](fake.md#nope)` and ``[DoubleTick](fake2.md)`` are skipped.\n",
            "\n",
            "| Doc | Ref |\n",
            "| --- | --- |\n",
            "| Policy | [Security Policy](policies/sec.md) |\n",
            "\n",
            "```markdown\n",
            "[FencedBacktick](fenced.md#bad)\n",
            "```\n",
            "~~~\n",
            "[FencedTilde](tilde.md)\n",
            "~~~\n",
            "\n",
            "    [IndentedCode](indented.md)\n",
            "\n",
            "Final [Sibling](sibling.md).\n",
        );

        let parsed = parse_markdown(doc).unwrap();
        assert_eq!(parsed.markdown_links.len(), 4);

        assert_eq!(
            parsed.markdown_links[0],
            MarkdownLinkRef {
                target: "./specs/lancedb.md".to_string(),
                anchor: Some("outbox".to_string()),
                label: "LanceDB Spec".to_string(),
                line: 6,
            }
        );
        assert_eq!(
            parsed.markdown_links[1],
            MarkdownLinkRef {
                target: "../adrs/adr-42.md".to_string(),
                anchor: Some("retry-policy".to_string()),
                label: "ADR-42 retry".to_string(),
                line: 6,
            }
        );
        assert_eq!(
            parsed.markdown_links[2],
            MarkdownLinkRef {
                target: "policies/sec.md".to_string(),
                anchor: None,
                label: "Security Policy".to_string(),
                line: 12,
            }
        );
        assert_eq!(
            parsed.markdown_links[3],
            MarkdownLinkRef {
                target: "sibling.md".to_string(),
                anchor: None,
                label: "Sibling".to_string(),
                line: 23,
            }
        );
    }

    #[test]
    fn resolve_relative_vault_link_resolves_paths_and_rejects_escapes_fail_closed() {
        assert_eq!(
            resolve_relative_vault_link("wiki/adr-001.md", "./specs/ppr.md").as_deref(),
            Some("wiki/specs/ppr.md")
        );
        assert_eq!(
            resolve_relative_vault_link("wiki/sub/adr.md", "../shared/policy.md#sec").as_deref(),
            Some("wiki/shared/policy.md")
        );
        assert_eq!(
            resolve_relative_vault_link("wiki/adr.md", "sibling.md").as_deref(),
            Some("wiki/sibling.md")
        );
        assert_eq!(
            resolve_relative_vault_link("index.md", "wiki/adr.md").as_deref(),
            Some("wiki/adr.md")
        );
        // Vault root escapes MUST fail closed
        assert_eq!(
            resolve_relative_vault_link("wiki/adr.md", "../../etc/passwd"),
            None
        );
        assert_eq!(
            resolve_relative_vault_link("wiki/adr.md", "sub/../../../outside.md"),
            None
        );
        assert_eq!(
            resolve_relative_vault_link("index.md", "../outside.md"),
            None
        );
        // Absolute, URI schemes, and internal dirs MUST fail closed
        assert_eq!(
            resolve_relative_vault_link("wiki/adr.md", "/etc/passwd"),
            None
        );
        assert_eq!(
            resolve_relative_vault_link("wiki/adr.md", "https://example.com/a.md"),
            None
        );
        assert_eq!(
            resolve_relative_vault_link("wiki/adr.md", "../.kb/catalog.db"),
            None
        );
        assert_eq!(
            resolve_relative_vault_link("wiki/adr.md", "../.git/config"),
            None
        );
    }
}
