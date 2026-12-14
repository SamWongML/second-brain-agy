//! Production-grade `pulldown-cmark` AST Markdown chunker for Document & Structure Intelligence.
//!
//! Enforces hard structural invariants:
//! - NEVER splits inside a fenced or indented `Tag::CodeBlock` (including nested backticks/tildes)
//! - NEVER splits inside a GFM `Tag::Table`
//! - NEVER splits inside an Obsidian/GFM Callout `Tag::BlockQuote` (`> [!...]`)
//! - Oversized atomic blocks (`> max_chars`) become their own intact standalone chunk attached
//!   to the active heading section with `is_atomic_block: true` and zero overlap
//! - Prepends a deterministic contextual breadcrumb prefix to every chunk's searchable text
//! - Chunks each heading section independently so sibling-section edits preserve bit-identical
//!   `chunk_hash` values for unchanged sections (enabling chunk-level Merkle CDC vector reuse)

use pulldown_cmark::{Event, HeadingLevel, Options, Parser, Tag, TagEnd};

use crate::blake3::blake3_hex;
use crate::tokens::{estimate_tokens, pretokenize_identifiers};

/// Tuning parameters for AST-aware Markdown chunking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkerConfig {
    /// Soft target chunk body size in chars (~350–550 tokens => ~1,400–2,200 chars).
    pub target_chars: usize,
    /// Minimum preferred chunk body size before flushing at soft boundaries.
    pub min_chars: usize,
    /// Hard upper bound in chars for non-atomic prose chunks (oversized atomic blocks bypass this).
    pub max_chars: usize,
    /// Modest trailing prose overlap in chars between consecutive prose chunks in the same section.
    /// Zero overlap is ALWAYS enforced across atomic block boundaries.
    pub overlap_chars: usize,
}

impl Default for ChunkerConfig {
    fn default() -> Self {
        Self {
            target_chars: 1_800,
            min_chars: 1_400,
            max_chars: 2_200,
            overlap_chars: 150,
        }
    }
}

/// Document-level metadata injected into every chunk's deterministic contextual breadcrumb
/// and high-weight `title_headings_tags` FTS5 field.
#[derive(Debug, Clone)]
pub struct ChunkContext<'a> {
    pub title: &'a str,
    pub doc_type: &'a str,
    pub status: &'a str,
    pub domain: Option<&'a str>,
    pub library: Option<&'a str>,
    pub scope: Option<&'a str>,
    pub tags: &'a [String],
}

/// A single structurally intact Markdown chunk emitted by [`chunk_markdown_ast`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarkdownChunk {
    /// Active disambiguated heading hierarchy (e.g. `"# Overview > ## Retry Policy"`).
    pub section_path: String,
    /// Deterministic contextual breadcrumb prefix (`[<doc_type> | <status> | <domain/library>] <Title> > <Heading>`).
    pub breadcrumb: String,
    /// Exact raw chunk body text (with optional prose overlap, never bisecting atomic blocks).
    pub body: String,
    /// Full searchable/embeddable text: `format!("{breadcrumb}\n\n{body}")`.
    pub searchable_text: String,
    /// Promoted 3.0x FTS5 column combining document title, heading hierarchy, tags, and taxonomy.
    pub title_headings_tags: String,
    /// Compound/technical identifier tokens (deduplicated against plain body words) for 1.5x FTS5 column.
    pub ident_tokens: String,
    /// 1-based inclusive starting line number in the original document (accounting for frontmatter).
    pub line_start: usize,
    /// 1-based inclusive ending line number in the original document.
    pub line_end: usize,
    /// Approximate token count of `searchable_text`.
    pub token_count: usize,
    /// Deterministic BLAKE3 hex hash of `searchable_text` (breadcrumb + body).
    pub chunk_hash: String,
    /// True if this chunk represents an intact standalone atomic block (code fence, table, or callout).
    pub is_atomic_block: bool,
    /// True if this chunk contains a pinned/critical callout (`> [!pin]`, `> [!important]`, `> [!warning]`, `> [!caution]`, `> [!danger]`).
    pub is_pinned_callout: bool,
}

/// Build the deterministic contextual breadcrumb prepended to every chunk.
///
/// Format: `[<doc_type> | <status> | <domain/library/scope>] <Title> > <Heading Path>`
pub fn format_chunk_breadcrumb(ctx: &ChunkContext<'_>, section_path: &str) -> String {
    let doc_type = if ctx.doc_type.trim().is_empty() {
        "note"
    } else {
        ctx.doc_type.trim()
    };
    let status = if ctx.status.trim().is_empty() {
        "active"
    } else {
        ctx.status.trim()
    };

    let mut qualifiers = Vec::new();
    for val in [ctx.domain, ctx.library, ctx.scope].into_iter().flatten() {
        let trimmed = val.trim();
        if !trimmed.is_empty()
            && !qualifiers
                .iter()
                .any(|q: &&str| q.eq_ignore_ascii_case(trimmed))
        {
            qualifiers.push(trimmed);
        }
    }

    let meta = if qualifiers.is_empty() {
        format!("{doc_type} | {status}")
    } else {
        format!("{doc_type} | {status} | {}", qualifiers.join("/"))
    };

    let title = ctx.title.trim();
    let sec = section_path.trim();
    if sec.is_empty() || sec == title {
        format!("[{meta}] {title}")
    } else {
        format!("[{meta}] {title} > {sec}")
    }
}

/// Build the 3.0x FTS5 `title_headings_tags` field from document metadata and active heading path.
fn build_title_headings_tags(ctx: &ChunkContext<'_>, section_path: &str) -> String {
    let mut parts = Vec::new();
    let title = ctx.title.trim();
    if !title.is_empty() {
        parts.push(title.to_string());
    }
    for seg in section_path.split('>') {
        let clean = seg.trim().trim_start_matches('#').trim();
        if !clean.is_empty() && !parts.iter().any(|p| p.eq_ignore_ascii_case(clean)) {
            parts.push(clean.to_string());
        }
    }
    for tag in ctx.tags {
        let clean = tag.trim();
        if !clean.is_empty() && !parts.iter().any(|p| p.eq_ignore_ascii_case(clean)) {
            parts.push(clean.to_string());
        }
    }
    for val in [ctx.domain, ctx.library, ctx.scope].into_iter().flatten() {
        let clean = val.trim();
        if !clean.is_empty() && !parts.iter().any(|p| p.eq_ignore_ascii_case(clean)) {
            parts.push(clean.to_string());
        }
    }
    parts.join(" ")
}

#[derive(Debug, Clone)]
struct AstBlock {
    raw: String,
    line_start: usize,
    line_end: usize,
    is_atomic: bool,
    is_pinned_callout: bool,
}

#[derive(Debug, Clone)]
struct HeadingSection {
    section_path: String,
    heading_level: u8,
    heading_raw: Option<String>,
    heading_line_start: usize,
    heading_line_end: usize,
    has_child_heading: bool,
    blocks: Vec<AstBlock>,
}

struct LineIndex {
    starts: Vec<usize>,
    body_start_line: usize,
}

impl LineIndex {
    fn new(body: &str, body_start_line: usize) -> Self {
        let mut starts = vec![0usize];
        for (idx, b) in body.bytes().enumerate() {
            if b == b'\n' && idx + 1 < body.len() {
                starts.push(idx + 1);
            }
        }
        Self {
            starts,
            body_start_line: body_start_line.max(1),
        }
    }

    fn line_of_byte(&self, byte_offset: usize) -> usize {
        let idx = self
            .starts
            .partition_point(|&start| start <= byte_offset)
            .saturating_sub(1);
        self.body_start_line + idx
    }

    fn span_lines(&self, body: &str, byte_start: usize, byte_end: usize) -> (usize, usize, String) {
        let clamped_start = byte_start.min(body.len());
        let clamped_end = byte_end.min(body.len()).max(clamped_start);
        let slice = &body[clamped_start..clamped_end];

        // Trim leading blank newlines (preserving leading horizontal indentation for code blocks)
        let leading_nl = slice
            .bytes()
            .take_while(|&b| b == b'\n' || b == b'\r')
            .count();
        let trimmed_start = clamped_start + leading_nl;
        let after_lead = &body[trimmed_start..clamped_end];

        // Trim trailing newlines/CRs so line_end lands on the last actual content line
        let trimmed = after_lead.trim_end_matches(['\r', '\n']);
        let trimmed_end = trimmed_start + trimmed.len();

        let line_start = self.line_of_byte(trimmed_start);
        let last_byte = if trimmed_end > trimmed_start {
            trimmed_end - 1
        } else {
            trimmed_start
        };
        let line_end = self.line_of_byte(last_byte).max(line_start);
        (line_start, line_end, trimmed.to_string())
    }
}

/// Chunk a Markdown document body using `pulldown-cmark` AST events with exact source offsets.
///
/// - `body`: Markdown body after YAML frontmatter (e.g. `ParsedMarkdown.body`).
/// - `body_start_line`: 1-based line number of the first line of `body` in the source file
///   (e.g. `ParsedMarkdown.body_start_line`, or `1` when there is no frontmatter).
/// - `ctx`: Document metadata for deterministic contextual breadcrumbs & `title_headings_tags`.
/// - `config`: Target/max/overlap char budgets.
pub fn chunk_markdown_ast(
    body: &str,
    body_start_line: usize,
    ctx: &ChunkContext<'_>,
    config: &ChunkerConfig,
) -> Vec<MarkdownChunk> {
    if body.trim().is_empty() {
        return Vec::new();
    }

    let line_idx = LineIndex::new(body, body_start_line);
    let sections = parse_sections_ast(body, &line_idx, ctx.title);

    let mut chunks = Vec::new();
    for sec in &sections {
        if sec.blocks.is_empty() {
            // Preserve heading-only leaf sections (e.g. stub notes) without emitting noise for parent wrappers
            if !sec.has_child_heading
                && let Some(ref h_raw) = sec.heading_raw
                && !h_raw.trim().is_empty()
            {
                chunks.push(finalize_chunk(
                    ctx,
                    &sec.section_path,
                    h_raw.clone(),
                    sec.heading_line_start,
                    sec.heading_line_end,
                    false,
                    false,
                ));
            }
            continue;
        }
        pack_section_blocks(sec, ctx, config, &mut chunks);
    }
    chunks
}

fn heading_level_to_u8(level: HeadingLevel) -> u8 {
    match level {
        HeadingLevel::H1 => 1,
        HeadingLevel::H2 => 2,
        HeadingLevel::H3 => 3,
        HeadingLevel::H4 => 4,
        HeadingLevel::H5 => 5,
        HeadingLevel::H6 => 6,
    }
}

fn parse_sections_ast(body: &str, line_idx: &LineIndex, doc_title: &str) -> Vec<HeadingSection> {
    let opts = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    let parser = Parser::new_ext(body, opts).into_offset_iter();

    let mut sections: Vec<HeadingSection> = Vec::new();
    let mut heading_stack: Vec<(u8, String)> = Vec::new();

    // Active top-level construct state
    #[derive(Debug)]
    enum ActiveTop {
        Heading {
            level: u8,
            start: usize,
            end: usize,
            title_buf: String,
        },
        Block {
            start: usize,
            end: usize,
            is_code_or_table: bool,
            is_blockquote: bool,
            contains_atomic: bool,
        },
        List {
            active_item: Option<ActiveListItem>,
        },
    }

    #[derive(Debug)]
    struct ActiveListItem {
        start: usize,
        end: usize,
        contains_atomic: bool,
        contains_callout: bool,
        contains_pinned_callout: bool,
    }

    let mut depth: usize = 0;
    let mut active: Option<ActiveTop> = None;

    let ensure_intro_section = |sections: &mut Vec<HeadingSection>| {
        if sections.is_empty() {
            sections.push(HeadingSection {
                section_path: if doc_title.trim().is_empty() {
                    "(root)".to_string()
                } else {
                    doc_title.trim().to_string()
                },
                heading_level: 0,
                heading_raw: None,
                heading_line_start: line_idx.body_start_line,
                heading_line_end: line_idx.body_start_line,
                has_child_heading: false,
                blocks: Vec::new(),
            });
        }
    };

    for (event, range) in parser {
        match event {
            Event::Start(tag) => {
                if depth == 0 {
                    match tag {
                        Tag::Heading { level, .. } => {
                            active = Some(ActiveTop::Heading {
                                level: heading_level_to_u8(level),
                                start: range.start,
                                end: range.end,
                                title_buf: String::new(),
                            });
                        }
                        Tag::CodeBlock(_) | Tag::Table(_) => {
                            active = Some(ActiveTop::Block {
                                start: range.start,
                                end: range.end,
                                is_code_or_table: true,
                                is_blockquote: false,
                                contains_atomic: true,
                            });
                        }
                        Tag::BlockQuote(_) => {
                            active = Some(ActiveTop::Block {
                                start: range.start,
                                end: range.end,
                                is_code_or_table: false,
                                is_blockquote: true,
                                contains_atomic: false,
                            });
                        }
                        Tag::List(_) => {
                            active = Some(ActiveTop::List { active_item: None });
                        }
                        _ => {
                            active = Some(ActiveTop::Block {
                                start: range.start,
                                end: range.end,
                                is_code_or_table: false,
                                is_blockquote: false,
                                contains_atomic: false,
                            });
                        }
                    }
                    depth = 1;
                } else {
                    depth += 1;
                    match active.as_mut() {
                        Some(ActiveTop::Heading { end, .. }) => {
                            *end = (*end).max(range.end);
                        }
                        Some(ActiveTop::Block {
                            end,
                            contains_atomic,
                            ..
                        }) => {
                            *end = (*end).max(range.end);
                            if matches!(tag, Tag::CodeBlock(_) | Tag::Table(_)) {
                                *contains_atomic = true;
                            }
                        }
                        Some(ActiveTop::List { active_item }) => {
                            if depth == 2 && matches!(tag, Tag::Item) {
                                *active_item = Some(ActiveListItem {
                                    start: range.start,
                                    end: range.end,
                                    contains_atomic: false,
                                    contains_callout: false,
                                    contains_pinned_callout: false,
                                });
                            } else if let Some(item) = active_item.as_mut() {
                                item.end = item.end.max(range.end);
                                if matches!(tag, Tag::CodeBlock(_) | Tag::Table(_)) {
                                    item.contains_atomic = true;
                                } else if matches!(tag, Tag::BlockQuote(_)) {
                                    let (_, _, slice) =
                                        line_idx.span_lines(body, range.start, range.end);
                                    if let Some(kind) = detect_callout_kind(&slice) {
                                        item.contains_callout = true;
                                        item.contains_atomic = true;
                                        if is_pinned_callout_kind(&kind) {
                                            item.contains_pinned_callout = true;
                                        }
                                    }
                                }
                            }
                        }
                        None => {}
                    }
                }
            }
            Event::End(tag_end) => {
                if depth == 0 {
                    continue;
                }
                match active.as_mut() {
                    Some(ActiveTop::Heading { end, .. }) => {
                        *end = (*end).max(range.end);
                    }
                    Some(ActiveTop::Block { end, .. }) => {
                        *end = (*end).max(range.end);
                    }
                    Some(ActiveTop::List { active_item }) => {
                        if depth == 2 && matches!(tag_end, TagEnd::Item) {
                            if let Some(mut item) = active_item.take() {
                                item.end = item.end.max(range.end);
                                let (l_start, l_end, raw) =
                                    line_idx.span_lines(body, item.start, item.end);
                                if !raw.trim().is_empty() {
                                    ensure_intro_section(&mut sections);
                                    if let Some(sec) = sections.last_mut() {
                                        sec.blocks.push(AstBlock {
                                            raw,
                                            line_start: l_start,
                                            line_end: l_end,
                                            is_atomic: item.contains_atomic
                                                || item.contains_callout,
                                            is_pinned_callout: item.contains_pinned_callout,
                                        });
                                    }
                                }
                            }
                        } else if let Some(item) = active_item.as_mut() {
                            item.end = item.end.max(range.end);
                        }
                    }
                    None => {}
                }

                depth -= 1;
                if depth == 0
                    && let Some(finished) = active.take()
                {
                    match finished {
                        ActiveTop::Heading {
                            level,
                            start,
                            end,
                            title_buf,
                        } => {
                            let title = title_buf.trim().to_string();
                            let (l_start, l_end, raw) = line_idx.span_lines(body, start, end);
                            // Mark immediate parent section as having a child heading if nested
                            if let Some(prev) = sections.last_mut()
                                && prev.heading_level > 0
                                && level > prev.heading_level
                            {
                                prev.has_child_heading = true;
                            }
                            while let Some((top_lvl, _)) = heading_stack.last() {
                                if *top_lvl >= level {
                                    heading_stack.pop();
                                } else {
                                    break;
                                }
                            }
                            let label = if title.is_empty() {
                                raw.trim().to_string()
                            } else {
                                format!("{} {}", "#".repeat(level as usize), title)
                            };
                            heading_stack.push((level, label));
                            let disambiguated = heading_stack
                                .iter()
                                .map(|(_, t)| t.as_str())
                                .collect::<Vec<_>>()
                                .join(" > ");

                            // If we previously created an intro section before the first heading
                            // and it had content, preserve `(Intro)` suffix for clarity.
                            if sections.len() == 1
                                && sections[0].heading_level == 0
                                && !sections[0].blocks.is_empty()
                                && !doc_title.trim().is_empty()
                            {
                                sections[0].section_path = format!("{} (Intro)", doc_title.trim());
                            }

                            sections.push(HeadingSection {
                                section_path: disambiguated,
                                heading_level: level,
                                heading_raw: Some(raw),
                                heading_line_start: l_start,
                                heading_line_end: l_end,
                                has_child_heading: false,
                                blocks: Vec::new(),
                            });
                        }
                        ActiveTop::Block {
                            start,
                            end,
                            is_code_or_table,
                            is_blockquote,
                            contains_atomic,
                        } => {
                            let (l_start, l_end, raw) = line_idx.span_lines(body, start, end);
                            if !raw.trim().is_empty() {
                                let callout_kind = if is_blockquote {
                                    detect_callout_kind(&raw)
                                } else {
                                    None
                                };
                                let is_pinned = callout_kind
                                    .as_deref()
                                    .is_some_and(is_pinned_callout_kind);
                                let is_atomic =
                                    is_code_or_table || contains_atomic || callout_kind.is_some();

                                ensure_intro_section(&mut sections);
                                if let Some(sec) = sections.last_mut() {
                                    sec.blocks.push(AstBlock {
                                        raw,
                                        line_start: l_start,
                                        line_end: l_end,
                                        is_atomic,
                                        is_pinned_callout: is_pinned,
                                    });
                                }
                            }
                        }
                        ActiveTop::List { .. } => {}
                    }
                }
            }
            Event::Text(text) | Event::Code(text) => match active.as_mut() {
                Some(ActiveTop::Heading { title_buf, end, .. }) => {
                    title_buf.push_str(&text);
                    *end = (*end).max(range.end);
                }
                Some(ActiveTop::Block { end, .. }) => {
                    *end = (*end).max(range.end);
                }
                Some(ActiveTop::List {
                    active_item: Some(item),
                }) => {
                    item.end = item.end.max(range.end);
                }
                _ => {}
            },
            Event::SoftBreak | Event::HardBreak => match active.as_mut() {
                Some(ActiveTop::Heading { title_buf, end, .. }) => {
                    title_buf.push(' ');
                    *end = (*end).max(range.end);
                }
                Some(ActiveTop::Block { end, .. }) => {
                    *end = (*end).max(range.end);
                }
                Some(ActiveTop::List {
                    active_item: Some(item),
                }) => {
                    item.end = item.end.max(range.end);
                }
                _ => {}
            },
            Event::Html(_) | Event::InlineHtml(_) => {
                if depth == 0 {
                    let (l_start, l_end, raw) = line_idx.span_lines(body, range.start, range.end);
                    if !raw.trim().is_empty() {
                        ensure_intro_section(&mut sections);
                        if let Some(sec) = sections.last_mut() {
                            sec.blocks.push(AstBlock {
                                raw,
                                line_start: l_start,
                                line_end: l_end,
                                is_atomic: false,
                                is_pinned_callout: false,
                            });
                        }
                    }
                } else {
                    match active.as_mut() {
                        Some(ActiveTop::Block { end, .. }) => {
                            *end = (*end).max(range.end);
                        }
                        Some(ActiveTop::List {
                            active_item: Some(item),
                        }) => {
                            item.end = item.end.max(range.end);
                        }
                        _ => {}
                    }
                }
            }
            Event::Rule
            | Event::FootnoteReference(_)
            | Event::TaskListMarker(_)
            | Event::InlineMath(_)
            | Event::DisplayMath(_) => {
                match active.as_mut() {
                    Some(ActiveTop::Block { end, .. }) => {
                        *end = (*end).max(range.end);
                    }
                    Some(ActiveTop::List {
                        active_item: Some(item),
                    }) => {
                        item.end = item.end.max(range.end);
                    }
                    _ => {}
                }
            }
        }
    }

    sections
}

/// Detect Obsidian / GitHub Alert callout blockquotes such as `> [!pin]`, `> [!important]`,
/// `> [!warning]`, `> [!caution]`, `> [!note]`, `> [!tip]`, `> [!danger]`, etc.
fn detect_callout_kind(raw_blockquote: &str) -> Option<String> {
    let first_line = raw_blockquote
        .lines()
        .find(|l| !l.trim().is_empty())?
        .trim_start();
    let after_gt = first_line.strip_prefix('>')?.trim_start();
    let after_marker = after_gt.strip_prefix("[!")?;
    let close_idx = after_marker.find(']')?;
    let kind = after_marker[..close_idx].trim();
    if !kind.is_empty()
        && kind
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        Some(kind.to_ascii_lowercase())
    } else {
        None
    }
}

fn is_pinned_callout_kind(kind_lower: &str) -> bool {
    matches!(
        kind_lower,
        "pin" | "important" | "warning" | "caution" | "danger"
    )
}

fn pack_section_blocks(
    sec: &HeadingSection,
    ctx: &ChunkContext<'_>,
    config: &ChunkerConfig,
    out: &mut Vec<MarkdownChunk>,
) {
    let max_chars = config.max_chars.max(256);
    let target_chars = config.target_chars.min(max_chars).max(128);
    let overlap_chars = config.overlap_chars.min(max_chars / 3);

    struct PendingBlock {
        raw: String,
        line_start: usize,
        line_end: usize,
        is_atomic: bool,
        is_pinned_callout: bool,
    }

    let mut cur: Vec<PendingBlock> = Vec::new();
    let mut cur_len: usize = 0;

    let flush = |cur: &mut Vec<PendingBlock>, cur_len: &mut usize, out: &mut Vec<MarkdownChunk>| {
        if cur.is_empty() {
            return;
        }
        let line_start = cur.first().map(|b| b.line_start).unwrap_or(1);
        let line_end = cur.last().map(|b| b.line_end).unwrap_or(line_start);
        let all_atomic = cur.iter().all(|b| b.is_atomic);
        let is_pinned = cur.iter().any(|b| b.is_pinned_callout);
        let body = cur
            .iter()
            .map(|b| b.raw.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        out.push(finalize_chunk(
            ctx,
            &sec.section_path,
            body,
            line_start,
            line_end,
            all_atomic,
            is_pinned,
        ));
        cur.clear();
        *cur_len = 0;
    };

    for block in &sec.blocks {
        // Case 1: Oversized atomic block (> max_chars) -> ALWAYS its own intact standalone chunk, 0 overlap!
        if block.is_atomic && block.raw.len() > max_chars {
            flush(&mut cur, &mut cur_len, out);
            out.push(finalize_chunk(
                ctx,
                &sec.section_path,
                block.raw.clone(),
                block.line_start,
                block.line_end,
                true,
                block.is_pinned_callout,
            ));
            continue;
        }

        // Case 2: Oversized plain prose block (> max_chars) -> split cleanly on sentence/line/word boundaries
        if !block.is_atomic && block.raw.len() > max_chars {
            let prev_tail_overlap = if !cur.is_empty() && cur.last().is_some_and(|b| !b.is_atomic) {
                cur.last().and_then(|b| extract_prose_overlap(&b.raw, b.line_start, overlap_chars))
            } else {
                None
            };
            flush(&mut cur, &mut cur_len, out);

            let pieces = split_oversized_prose(
                &block.raw,
                block.line_start,
                max_chars,
                target_chars,
                overlap_chars,
            );
            for (idx, (piece_text, p_start, p_end)) in pieces.into_iter().enumerate() {
                if idx == 0
                    && let Some((ov_text, ov_line)) = prev_tail_overlap.as_ref()
                    && ov_text.len() + 2 + piece_text.len() <= max_chars
                {
                    let combined = format!("{ov_text}\n\n{piece_text}");
                    out.push(finalize_chunk(
                        ctx,
                        &sec.section_path,
                        combined,
                        *ov_line,
                        p_end,
                        false,
                        false,
                    ));
                    continue;
                }
                out.push(finalize_chunk(
                    ctx,
                    &sec.section_path,
                    piece_text,
                    p_start,
                    p_end,
                    false,
                    false,
                ));
            }
            continue;
        }

        // Case 3: Normal block (atomic or prose <= max_chars)
        let sep = if cur.is_empty() { 0 } else { 2 };
        let projected = cur_len + sep + block.raw.len();
        let should_flush = !cur.is_empty()
            && (projected > max_chars
                || (cur_len >= config.min_chars && projected > target_chars && !block.is_atomic));

        if should_flush {
            // Carry modest overlap ONLY for prose -> prose splits (NEVER across atomic boundaries)
            let carry_overlap = if !block.is_atomic && cur.last().is_some_and(|b| !b.is_atomic) {
                cur.last().and_then(|b| extract_prose_overlap(&b.raw, b.line_start, overlap_chars))
            } else {
                None
            };

            flush(&mut cur, &mut cur_len, out);

            if let Some((ov_text, ov_line)) = carry_overlap
                && ov_text.len() + 2 + block.raw.len() <= max_chars
            {
                let ov_line_end = ov_line + ov_text.lines().count().saturating_sub(1);
                cur_len = ov_text.len();
                cur.push(PendingBlock {
                    raw: ov_text,
                    line_start: ov_line,
                    line_end: ov_line_end,
                    is_atomic: false,
                    is_pinned_callout: false,
                });
            }
        }

        let sep_now = if cur.is_empty() { 0 } else { 2 };
        cur_len += sep_now + block.raw.len();
        cur.push(PendingBlock {
            raw: block.raw.clone(),
            line_start: block.line_start,
            line_end: block.line_end,
            is_atomic: block.is_atomic,
            is_pinned_callout: block.is_pinned_callout,
        });
    }

    flush(&mut cur, &mut cur_len, out);
}

/// Extract up to `overlap_chars` from the tail of a prose block on a clean word/sentence boundary,
/// returning `(overlap_text, 1_based_start_line)`.
fn extract_prose_overlap(
    prose: &str,
    prose_line_start: usize,
    overlap_chars: usize,
) -> Option<(String, usize)> {
    if overlap_chars == 0 || prose.trim().is_empty() {
        return None;
    }
    if prose.len() <= overlap_chars {
        return Some((prose.to_string(), prose_line_start));
    }

    let mut start = prose.len().saturating_sub(overlap_chars);
    while start < prose.len() && !prose.is_char_boundary(start) {
        start += 1;
    }
    // Snap forward to the next whitespace boundary so we never chop a word in half
    if let Some(ws_rel) = prose[start..].find(char::is_whitespace) {
        let candidate = start + ws_rel;
        let trimmed_tail = prose[candidate..].trim_start();
        if !trimmed_tail.is_empty() {
            let actual_start = prose.len() - trimmed_tail.len();
            let newlines_before = prose[..actual_start].bytes().filter(|&b| b == b'\n').count();
            return Some((trimmed_tail.to_string(), prose_line_start + newlines_before));
        }
    }

    let tail = prose[start..].trim();
    if tail.is_empty() {
        None
    } else {
        let newlines_before = prose[..start].bytes().filter(|&b| b == b'\n').count();
        Some((tail.to_string(), prose_line_start + newlines_before))
    }
}

/// Split an oversized single prose paragraph (`> max_chars`) cleanly at sentence, newline,
/// or whitespace boundaries with modest overlap while tracking exact 1-based line numbers.
fn split_oversized_prose(
    prose: &str,
    prose_line_start: usize,
    max_chars: usize,
    target_chars: usize,
    overlap_chars: usize,
) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let total = prose.len();

    while start < total {
        // Skip leading whitespace on subsequent slices
        while start < total {
            let ch = prose[start..].chars().next().unwrap();
            if ch.is_whitespace() {
                start += ch.len_utf8();
            } else {
                break;
            }
        }
        if start >= total {
            break;
        }

        let remaining = total - start;
        let end = if remaining <= max_chars {
            total
        } else {
            let hard_end = floor_char_boundary(prose, start + max_chars);
            let soft_start = floor_char_boundary(prose, start + (target_chars / 2).max(1));
            find_clean_prose_split(prose, soft_start, hard_end).unwrap_or(hard_end)
        };

        let slice = prose[start..end].trim_end();
        if !slice.is_empty() {
            let lines_before = prose[..start].bytes().filter(|&b| b == b'\n').count();
            let lines_in_slice = slice.bytes().filter(|&b| b == b'\n').count();
            let l_start = prose_line_start + lines_before;
            let l_end = l_start + lines_in_slice;
            out.push((slice.to_string(), l_start, l_end));
        }

        if end >= total {
            break;
        }

        // Advance with modest overlap (strictly guaranteeing forward progress on a UTF-8 boundary!)
        let min_next = ceil_char_boundary(prose, start + 1);
        let mut next_start = end.saturating_sub(overlap_chars).max(min_next);
        next_start = ceil_char_boundary(prose, next_start);
        if let Some(ws_rel) = prose[next_start..end].find(char::is_whitespace) {
            let candidate = next_start + ws_rel;
            if candidate > start && candidate < end {
                next_start = candidate;
            }
        }
        start = next_start.max(min_next);
    }
    out
}

fn find_clean_prose_split(text: &str, min_pos: usize, max_pos: usize) -> Option<usize> {
    if min_pos >= max_pos {
        return None;
    }
    let window = &text[min_pos..max_pos];
    // Prefer newline boundary
    if let Some(rel) = window.rfind('\n') {
        return Some(min_pos + rel + 1);
    }
    // Prefer sentence ending (`. `, `! `, `? `)
    for pat in [". ", "! ", "? "] {
        if let Some(rel) = window.rfind(pat) {
            return Some(min_pos + rel + 1);
        }
    }
    // Fallback to whitespace
    if let Some(rel) = window.rfind(char::is_whitespace) {
        return Some(min_pos + rel);
    }
    None
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn finalize_chunk(
    ctx: &ChunkContext<'_>,
    section_path: &str,
    body: String,
    line_start: usize,
    line_end: usize,
    is_atomic_block: bool,
    is_pinned_callout: bool,
) -> MarkdownChunk {
    let breadcrumb = format_chunk_breadcrumb(ctx, section_path);
    let searchable_text = format!("{breadcrumb}\n\n{body}");
    let title_headings_tags = build_title_headings_tags(ctx, section_path);
    let ident_tokens = pretokenize_identifiers(&searchable_text);
    let token_count = estimate_tokens(&searchable_text);
    let chunk_hash = blake3_hex(searchable_text.as_bytes());

    MarkdownChunk {
        section_path: section_path.to_string(),
        breadcrumb,
        body,
        searchable_text,
        title_headings_tags,
        ident_tokens,
        line_start,
        line_end: line_end.max(line_start),
        token_count,
        chunk_hash,
        is_atomic_block,
        is_pinned_callout,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::markdown::parse_markdown;

    fn sample_ctx<'a>(tags: &'a [String]) -> ChunkContext<'a> {
        ChunkContext {
            title: "Retry Architecture",
            doc_type: "adr",
            status: "active",
            domain: Some("platform"),
            library: Some("lancedb"),
            scope: None,
            tags,
        }
    }

    #[test]
    fn never_bisects_fenced_code_blocks_including_oversized_and_nested_fences() {
        let tags = vec!["resilience".to_string(), "rust".to_string()];
        let ctx = sample_ctx(&tags);

        // Build an oversized >2800-char Rust fenced code block + a nested 4-backtick / tilde block
        let mut big_code = String::from("```rust\n");
        for i in 0..80 {
            big_code.push_str(&format!(
                "pub fn retry_step_{i:02}(attempt: u32) -> Result<(), RetryError> {{ Ok(()) }}\n"
            ));
        }
        big_code.push_str("```");
        assert!(big_code.len() > 2_500);

        let nested_md = "\
````markdown
Outer markdown example:
```rust
fn inner_example() {}
```
~~~bash
echo \"tilde block inside\"
~~~
````";

        let body = format!(
            "# Overview\n\nIntro paragraph explaining retry semantics.\n\n{big_code}\n\n## Nested Examples\n\n{nested_md}\n\nClosing paragraph.\n"
        );

        let chunks = chunk_markdown_ast(&body, 1, &ctx, &ChunkerConfig::default());
        assert!(chunks.len() >= 3);

        // Find oversized code chunk: MUST be completely intact and marked is_atomic_block = true
        let code_chunk = chunks
            .iter()
            .find(|c| c.body.contains("retry_step_00"))
            .expect("missing oversized code chunk");
        assert!(code_chunk.is_atomic_block);
        assert!(
            code_chunk.body.starts_with("```rust\n") && code_chunk.body.ends_with("```"),
            "oversized code fence was bisected: {:?}",
            &code_chunk.body[..40.min(code_chunk.body.len())]
        );
        assert!(code_chunk.body.contains("retry_step_79"));
        assert_eq!(code_chunk.section_path, "# Overview");
        // Zero prose overlap leaked into oversized atomic block
        assert!(!code_chunk.body.contains("Intro paragraph"));

        // Nested 4-backtick fence containing ``` and ~~~ MUST stay intact in one chunk
        let nested_chunk = chunks
            .iter()
            .find(|c| c.body.contains("Outer markdown example"))
            .expect("missing nested fence chunk");
        assert!(nested_chunk.body.contains("fn inner_example()"));
        assert!(nested_chunk.body.contains("echo \"tilde block inside\""));
        assert!(nested_chunk.body.contains("````"));
        assert_eq!(nested_chunk.section_path, "# Overview > ## Nested Examples");
    }

    #[test]
    fn never_bisects_markdown_tables_even_when_oversized() {
        let tags = vec!["benchmarks".to_string()];
        let ctx = sample_ctx(&tags);

        let mut big_table = String::from(
            "| Engine | Quantization | Recall@10 | Latency p95 | Notes |\n\
             | --- | --- | --- | --- | --- |\n",
        );
        for i in 0..45 {
            big_table.push_str(&format!(
                "| Engine-{i:02} | IVF_RQ 1-bit | 0.962 | 12.4ms | High-throughput filtered benchmark row {i:02} |\n"
            ));
        }
        assert!(big_table.len() > 2_500);

        let body = format!(
            "# Benchmarks\n\nSummary before table.\n\n{big_table}\nSummary after table.\n"
        );
        let chunks = chunk_markdown_ast(&body, 1, &ctx, &ChunkerConfig::default());

        let table_chunk = chunks
            .iter()
            .find(|c| c.body.contains("| Engine | Quantization |"))
            .expect("missing table chunk");
        assert!(table_chunk.is_atomic_block);
        assert!(table_chunk.body.contains("Engine-00"));
        assert!(table_chunk.body.contains("Engine-44"));
        assert!(!table_chunk.body.contains("Summary before table."));
        assert!(!table_chunk.body.contains("Summary after table."));
    }

    #[test]
    fn never_bisects_callout_blockquotes_and_preserves_pinned_flag() {
        let tags = vec!["safety".to_string()];
        let ctx = sample_ctx(&tags);

        let mut big_callout = String::from("> [!warning] Critical ACID Invariant\n");
        for i in 0..45 {
            big_callout.push_str(&format!(
                "> Rule {i:02}: Never issue ON DELETE CASCADE against the standalone lance_outbox table.\n"
            ));
        }
        assert!(big_callout.len() > 2_500);

        let small_pin = "> [!pin]\n> Always run WAL checkpoints on idle compaction.\n";

        let body = format!(
            "# Invariants\n\nProse intro.\n\n{big_callout}\n\n## Operations\n\n{small_pin}\n"
        );
        let chunks = chunk_markdown_ast(&body, 1, &ctx, &ChunkerConfig::default());

        let warn_chunk = chunks
            .iter()
            .find(|c| c.body.contains("[!warning]"))
            .expect("missing warning callout chunk");
        assert!(warn_chunk.is_atomic_block);
        assert!(warn_chunk.is_pinned_callout);
        assert!(warn_chunk.body.contains("Rule 00:"));
        assert!(warn_chunk.body.contains("Rule 44:"));
        assert!(!warn_chunk.body.contains("Prose intro."));

        let pin_chunk = chunks
            .iter()
            .find(|c| c.body.contains("[!pin]"))
            .expect("missing pin callout chunk");
        assert!(pin_chunk.is_pinned_callout);
        assert!(pin_chunk.is_atomic_block);
    }

    #[test]
    fn deterministic_contextual_breadcrumbs_and_exact_one_based_line_numbers() {
        let raw = "\
---
title: Retry Architecture
type: adr
status: active
domain: platform
library: lancedb
tags:
  - resilience
  - rag
---

# Overview
Line 13 intro paragraph.

## Retry Policy
Line 16 policy text.
Line 17 policy continuation.
";
        let parsed = parse_markdown(raw).unwrap();
        let ctx = ChunkContext {
            title: parsed.frontmatter.title.as_deref().unwrap_or("Untitled"),
            doc_type: parsed.frontmatter.doc_type.as_deref().unwrap_or("note"),
            status: parsed.frontmatter.status.as_deref().unwrap_or("active"),
            domain: parsed.frontmatter.domain.as_deref(),
            library: parsed.frontmatter.library.as_deref(),
            scope: parsed.frontmatter.scope.as_deref(),
            tags: &parsed.frontmatter.tags,
        };

        let chunks = chunk_markdown_ast(
            &parsed.body,
            parsed.body_start_line,
            &ctx,
            &ChunkerConfig::default(),
        );
        assert_eq!(chunks.len(), 2);

        assert_eq!(
            chunks[0].breadcrumb,
            "[adr | active | platform/lancedb] Retry Architecture > # Overview"
        );
        assert!(chunks[0].searchable_text.starts_with(&chunks[0].breadcrumb));
        assert_eq!(chunks[0].line_start, 13);
        assert_eq!(chunks[0].line_end, 13);

        assert_eq!(
            chunks[1].breadcrumb,
            "[adr | active | platform/lancedb] Retry Architecture > # Overview > ## Retry Policy"
        );
        assert_eq!(chunks[1].line_start, 16);
        assert_eq!(chunks[1].line_end, 17);
        assert!(chunks[1].title_headings_tags.contains("Retry Architecture"));
        assert!(chunks[1].title_headings_tags.contains("Retry Policy"));
        assert!(chunks[1].title_headings_tags.contains("resilience"));
        assert!(chunks[1].title_headings_tags.contains("platform"));
        assert!(chunks[1].title_headings_tags.contains("lancedb"));
    }

    #[test]
    fn chunk_hash_remains_stable_for_unchanged_sections_when_sibling_section_is_edited() {
        let tags = vec!["architecture".to_string()];
        let ctx = sample_ctx(&tags);

        let v1 = "\
# Architecture

## Section Alpha
Initial alpha notes describing SQLiteWAL compaction.

## Section Beta
Stable beta specification covering ExponentialBackoff and ECONNRESET handling.

## Section Gamma
Final gamma notes about zero-downtime migration.
";

        let v2 = "\
# Architecture

## Section Alpha
Completely rewritten alpha section with many extra lines!
Extra paragraph line 1.
Extra paragraph line 2.
Extra paragraph line 3.

Added another paragraph inside Section Alpha to shift all downstream line numbers.

## Section Beta
Stable beta specification covering ExponentialBackoff and ECONNRESET handling.

## Section Gamma
Final gamma notes about zero-downtime migration.
";

        let c1 = chunk_markdown_ast(v1, 1, &ctx, &ChunkerConfig::default());
        let c2 = chunk_markdown_ast(v2, 1, &ctx, &ChunkerConfig::default());
        assert_eq!(c1.len(), 3);
        assert_eq!(c2.len(), 3);

        // Alpha changed -> hash MUST differ
        assert_ne!(c1[0].chunk_hash, c2[0].chunk_hash);

        // Beta and Gamma line numbers shifted, yet their chunk_hash MUST remain bit-identical!
        assert!(c2[1].line_start > c1[1].line_start);
        assert_eq!(c1[1].chunk_hash, c2[1].chunk_hash);
        assert!(c2[2].line_start > c1[2].line_start);
        assert_eq!(c1[2].chunk_hash, c2[2].chunk_hash);
    }

    #[test]
    fn prose_splits_use_modest_overlap_and_never_split_mid_word() {
        let tags = vec![];
        let ctx = sample_ctx(&tags);
        let cfg = ChunkerConfig {
            target_chars: 600,
            min_chars: 400,
            max_chars: 700,
            overlap_chars: 120,
        };

        let mut body = String::from("# Long Prose\n\n");
        for i in 0..8 {
            body.push_str(&format!(
                "Paragraph {i:02} discusses deterministic retrieval pipelines, semantic caching, and predictable latency across local storage engines without sacrificing correctness.\n\n"
            ));
        }

        let chunks = chunk_markdown_ast(&body, 1, &ctx, &cfg);
        assert!(chunks.len() >= 2);
        for c in &chunks {
            assert!(
                c.body.len() <= cfg.max_chars,
                "prose chunk exceeded max_chars ({} > {})",
                c.body.len(),
                cfg.max_chars
            );
            assert!(!c.is_atomic_block);
        }
        // Verify overlap: tail text from chunk 0 appears at start of chunk 1
        let tail_phrase = "sacrificing correctness.";
        assert!(chunks[0].body.contains(tail_phrase));
        assert!(
            chunks[1].body.contains(tail_phrase),
            "expected prose overlap between consecutive prose chunks"
        );
    }

    #[test]
    fn multibyte_utf8_cjk_and_emoji_oversized_prose_and_overlap_never_panic() {
        let tags = vec!["i18n".to_string()];
        let ctx = sample_ctx(&tags);
        let cfg = ChunkerConfig {
            target_chars: 400,
            min_chars: 300,
            max_chars: 480,
            overlap_chars: 95,
        };

        // 1. Single huge spaceless CJK + 4-byte emoji paragraph exceeding max_chars (tests floor/ceil char boundaries)
        let spaceless_unit = "日本語テストアーキテクチャ設計記録🚀🔐⚡🧠";
        let huge_spaceless = spaceless_unit.repeat(45);
        assert!(huge_spaceless.len() > cfg.max_chars * 3);

        // 2. Multiple shorter multibyte prose paragraphs with spaces (tests extract_prose_overlap across paragraphs)
        let mut multi_para = String::new();
        for i in 0..6 {
            multi_para.push_str(&format!(
                "段落{i:02} 🚀 ローカル検索パイプラインと暗号化プライバシー保護 🔐 設計メモ ⚡ 検証済み。\n\n"
            ));
        }

        let body = format!("# 多言語テスト 🧠\n\n{huge_spaceless}\n\n## 複数段落\n\n{multi_para}");
        let chunks = chunk_markdown_ast(&body, 1, &ctx, &cfg);
        assert!(chunks.len() >= 5);
        for c in &chunks {
            assert!(!c.body.is_empty());
            assert!(
                c.body.len() <= cfg.max_chars,
                "multibyte prose chunk exceeded max_chars ({} > {})",
                c.body.len(),
                cfg.max_chars
            );
            assert!(c.line_start >= 1 && c.line_end >= c.line_start);
        }
        // Verify overlap in multi-paragraph CJK/emoji section
        let sec2: Vec<&MarkdownChunk> = chunks
            .iter()
            .filter(|c| c.section_path.contains("複数段落"))
            .collect();
        assert!(sec2.len() >= 2);
        assert!(
            sec2[1].body.contains("検証済み。") || sec2[1].body.contains("設計メモ"),
            "expected valid UTF-8 prose overlap in multibyte section, got: {}",
            sec2[1].body
        );
    }

    #[test]
    fn never_bisects_indented_code_blocks_including_oversized() {
        let tags = vec!["indented".to_string()];
        let ctx = sample_ctx(&tags);

        let small_indented = "    let small_flag = true;\n    println!(\"{small_flag}\");\n";

        // Build an oversized >2600-char 4-space indented code block (CodeBlockKind::Indented)
        let mut big_indented = String::new();
        for i in 0..80 {
            big_indented.push_str(&format!(
                "    fn indented_step_{i:02}(val: usize) -> usize {{ val.saturating_add({i}) }}\n"
            ));
        }
        assert!(big_indented.len() > 2_500);

        let body = format!(
            "# Indented Examples\n\nShort intro before indented block.\n\n{big_indented}\n## Small Indented\n\n{small_indented}\n"
        );
        let chunks = chunk_markdown_ast(&body, 1, &ctx, &ChunkerConfig::default());

        let big_chunk = chunks
            .iter()
            .find(|c| c.body.contains("indented_step_00"))
            .expect("missing oversized indented code block chunk");
        assert!(big_chunk.is_atomic_block);
        assert!(
            big_chunk.body.contains("indented_step_79"),
            "oversized indented code block was bisected"
        );
        assert!(
            !big_chunk.body.contains("Short intro before indented block."),
            "zero prose overlap should leak into oversized indented code block"
        );
        assert_eq!(big_chunk.section_path, "# Indented Examples");

        let small_chunk = chunks
            .iter()
            .find(|c| c.body.contains("let small_flag = true;"))
            .expect("missing small indented code block chunk");
        assert!(small_chunk.is_atomic_block);
        assert!(small_chunk.body.contains("println!"));
        assert_eq!(
            small_chunk.section_path,
            "# Indented Examples > ## Small Indented"
        );
    }
}
