//! Incremental Tree-sitter `cAST` (EMNLP 2025 split-then-merge) syntax chunker &
//! exact symbol / import / call graph extractor for Rust, TypeScript/TSX, Python, and Go.

use std::collections::BTreeSet;

use kb_core::{
    ChunkRecord, CorpusKind, DocStatus, KbError, KbResult, PrivacyLevel, SymbolRecord, TrustTier,
    blake3_hex, estimate_tokens, pretokenize_code,
};
use tree_sitter::{Language, Node, Parser};

const DEFAULT_MAX_CHUNK_CHARS: usize = 2_400;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeLanguage {
    Rust,
    TypeScript,
    Tsx,
    Python,
    Go,
}

impl CodeLanguage {
    pub fn from_path(path: &str) -> Option<Self> {
        let ext = path.rsplit('.').next()?.to_ascii_lowercase();
        match ext.as_str() {
            "rs" => Some(Self::Rust),
            "ts" | "mts" | "cts" => Some(Self::TypeScript),
            "tsx" | "jsx" => Some(Self::Tsx),
            "py" => Some(Self::Python),
            "go" => Some(Self::Go),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::TypeScript => "typescript",
            Self::Tsx => "tsx",
            Self::Python => "python",
            Self::Go => "go",
        }
    }

    fn ts_language(&self) -> Language {
        match self {
            Self::Rust => tree_sitter_rust::LANGUAGE.into(),
            Self::TypeScript => tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into(),
            Self::Tsx => tree_sitter_typescript::LANGUAGE_TSX.into(),
            Self::Python => tree_sitter_python::LANGUAGE.into(),
            Self::Go => tree_sitter_go::LANGUAGE.into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CastOutput {
    pub chunks: Vec<ChunkRecord>,
    pub symbols: Vec<SymbolRecord>,
    pub file_imports: Vec<String>,
}

/// Parse source code using Tree-sitter and perform recursive split-then-merge `cAST` chunking
/// plus deterministic symbol, import, and call extraction (zero LLM extraction on code).
pub fn parse_code_cast(
    doc_id: &str,
    rel_path: &str,
    source: &str,
    lang: CodeLanguage,
    status: DocStatus,
    trust_tier: TrustTier,
    privacy: PrivacyLevel,
) -> KbResult<CastOutput> {
    let mut parser = Parser::new();
    parser
        .set_language(&lang.ts_language())
        .map_err(|e| KbError::Internal(format!("tree-sitter language error: {e}")))?;

    let tree = parser
        .parse(source, None)
        .ok_or_else(|| KbError::Internal(format!("tree-sitter parse failed for {rel_path}")))?;

    let root = tree.root_node();
    let src_bytes = source.as_bytes();

    // 1. Extract top-level & nested symbols + imports + outgoing call identifiers
    let mut symbols = Vec::new();
    let mut file_imports = BTreeSet::new();
    extract_ast_metadata(
        root,
        src_bytes,
        doc_id,
        rel_path,
        lang,
        &mut symbols,
        &mut file_imports,
    );

    // 2. Recursive split-then-merge cAST chunking
    let raw_spans = split_then_merge_nodes(root, src_bytes, DEFAULT_MAX_CHUNK_CHARS);
    let mut chunks = Vec::with_capacity(raw_spans.len().max(1));

    if raw_spans.is_empty() && !source.trim().is_empty() {
        let total_lines = source.lines().count().max(1);
        let sym_names = symbols
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        chunks.push(ChunkRecord {
            chunk_id: format!("{doc_id}#c0"),
            doc_id: doc_id.to_string(),
            rel_path: rel_path.to_string(),
            corpus_kind: CorpusKind::Code,
            section_path: format!("{rel_path}::file"),
            line_start: 1,
            line_end: total_lines,
            symbols: sym_names,
            code_tokens: pretokenize_code(source),
            prose: source.to_string(),
            content_hash: blake3_hex(source.as_bytes()),
            token_count: estimate_tokens(source),
            status,
            trust_tier,
            privacy,
            valid_from_epoch: None,
            valid_until_epoch: None,
            is_pinned_callout: false,
        });
    } else {
        for (idx, span) in raw_spans.into_iter().enumerate() {
            let text = &source[span.start_byte..span.end_byte];
            if text.trim().is_empty() {
                continue;
            }
            let overlapping_syms: Vec<&str> = symbols
                .iter()
                .filter(|s| s.line_start <= span.line_end && s.line_end >= span.line_start)
                .map(|s| s.name.as_str())
                .collect();
            let primary_sym = overlapping_syms.first().copied().unwrap_or("module");
            chunks.push(ChunkRecord {
                chunk_id: format!("{doc_id}#c{idx}"),
                doc_id: doc_id.to_string(),
                rel_path: rel_path.to_string(),
                corpus_kind: CorpusKind::Code,
                section_path: format!("{rel_path}::{primary_sym}"),
                line_start: span.line_start,
                line_end: span.line_end,
                symbols: overlapping_syms.join(" "),
                code_tokens: pretokenize_code(text),
                prose: text.to_string(),
                content_hash: blake3_hex(text.as_bytes()),
                token_count: estimate_tokens(text),
                status,
                trust_tier,
                privacy,
                valid_from_epoch: None,
                valid_until_epoch: None,
                is_pinned_callout: false,
            });
        }
    }

    Ok(CastOutput {
        chunks,
        symbols,
        file_imports: file_imports.into_iter().collect(),
    })
}

#[derive(Debug, Clone)]
struct ByteSpan {
    start_byte: usize,
    end_byte: usize,
    line_start: usize,
    line_end: usize,
}

/// Core cAST split-then-merge algorithm:
/// - Recursively splits children whose size exceeds `max_chars`
/// - Merges adjacent small sibling spans up to `max_chars`
fn split_then_merge_nodes(node: Node<'_>, src: &[u8], max_chars: usize) -> Vec<ByteSpan> {
    let mut cursor = node.walk();
    let children: Vec<Node<'_>> = node.named_children(&mut cursor).collect();
    if children.is_empty() {
        if node.end_byte() > node.start_byte() {
            return vec![ByteSpan {
                start_byte: node.start_byte(),
                end_byte: node.end_byte(),
                line_start: node.start_position().row + 1,
                line_end: node.end_position().row + 1,
            }];
        }
        return Vec::new();
    }

    // Split step
    let mut pieces: Vec<ByteSpan> = Vec::new();
    for child in children {
        let len = child.end_byte().saturating_sub(child.start_byte());
        if len == 0 {
            continue;
        }
        if len <= max_chars || child.named_child_count() == 0 {
            pieces.push(ByteSpan {
                start_byte: child.start_byte(),
                end_byte: child.end_byte(),
                line_start: child.start_position().row + 1,
                line_end: child.end_position().row + 1,
            });
        } else {
            let sub = split_then_merge_nodes(child, src, max_chars);
            if sub.is_empty() {
                pieces.push(ByteSpan {
                    start_byte: child.start_byte(),
                    end_byte: child.end_byte(),
                    line_start: child.start_position().row + 1,
                    line_end: child.end_position().row + 1,
                });
            } else {
                pieces.extend(sub);
            }
        }
    }

    // Merge step: coalesce consecutive sibling spans while total size <= max_chars
    let mut merged: Vec<ByteSpan> = Vec::new();
    for piece in pieces {
        if let Some(last) = merged.last_mut() {
            let combined_len = piece.end_byte.saturating_sub(last.start_byte);
            if combined_len <= max_chars {
                last.end_byte = piece.end_byte;
                last.line_end = piece.line_end.max(last.line_end);
                continue;
            }
        }
        merged.push(piece);
    }

    let _ = src;
    merged
}

fn extract_ast_metadata(
    node: Node<'_>,
    src: &[u8],
    doc_id: &str,
    rel_path: &str,
    lang: CodeLanguage,
    symbols: &mut Vec<SymbolRecord>,
    file_imports: &mut BTreeSet<String>,
) {
    let kind = node.kind();

    // Capture imports
    let is_import = matches!(
        (lang, kind),
        (
            CodeLanguage::Rust,
            "use_declaration" | "extern_crate_declaration"
        ) | (
            CodeLanguage::TypeScript | CodeLanguage::Tsx,
            "import_statement" | "import_declaration"
        ) | (
            CodeLanguage::Python,
            "import_statement" | "import_from_statement"
        ) | (CodeLanguage::Go, "import_spec" | "import_declaration")
    );
    if is_import && let Ok(txt) = node.utf8_text(src) {
        let cleaned = clean_import_text(txt);
        if !cleaned.is_empty() {
            file_imports.insert(cleaned);
        }
    }

    // Capture definitions
    let symbol_kind = match (lang, kind) {
        (CodeLanguage::Rust, "function_item") => Some("function"),
        (CodeLanguage::Rust, "struct_item") => Some("struct"),
        (CodeLanguage::Rust, "enum_item") => Some("enum"),
        (CodeLanguage::Rust, "trait_item") => Some("trait"),
        (CodeLanguage::Rust, "impl_item") => Some("impl"),
        (CodeLanguage::Rust, "mod_item") => Some("module"),
        (CodeLanguage::TypeScript | CodeLanguage::Tsx, "function_declaration") => Some("function"),
        (CodeLanguage::TypeScript | CodeLanguage::Tsx, "method_definition") => Some("method"),
        (CodeLanguage::TypeScript | CodeLanguage::Tsx, "class_declaration") => Some("class"),
        (CodeLanguage::TypeScript | CodeLanguage::Tsx, "interface_declaration") => {
            Some("interface")
        }
        (CodeLanguage::TypeScript | CodeLanguage::Tsx, "type_alias_declaration") => Some("type"),
        (CodeLanguage::Python, "function_definition") => Some("function"),
        (CodeLanguage::Python, "class_definition") => Some("class"),
        (CodeLanguage::Go, "function_declaration") => Some("function"),
        (CodeLanguage::Go, "method_declaration") => Some("method"),
        (CodeLanguage::Go, "type_spec") => Some("type"),
        _ => None,
    };

    if let Some(sk) = symbol_kind
        && let Some(name) = extract_symbol_name(node, src, lang)
    {
        let mut calls = BTreeSet::new();
        collect_calls(node, src, lang, &mut calls);
        calls.remove(&name);
        let line_start = node.start_position().row + 1;
        let line_end = node.end_position().row + 1;
        symbols.push(SymbolRecord {
            symbol_id: format!("{rel_path}::{name}@{line_start}"),
            doc_id: doc_id.to_string(),
            rel_path: rel_path.to_string(),
            name,
            kind: sk.to_string(),
            language: lang.as_str().to_string(),
            line_start,
            line_end,
            calls: calls.into_iter().collect(),
            imports: Vec::new(),
        });
    }

    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        extract_ast_metadata(child, src, doc_id, rel_path, lang, symbols, file_imports);
    }
}

fn extract_symbol_name(node: Node<'_>, src: &[u8], lang: CodeLanguage) -> Option<String> {
    if let Some(name_node) = node.child_by_field_name("name")
        && let Ok(t) = name_node.utf8_text(src)
    {
        return Some(t.trim().to_string());
    }
    if lang == CodeLanguage::Rust
        && node.kind() == "impl_item"
        && let Some(ty) = node.child_by_field_name("type")
        && let Ok(t) = ty.utf8_text(src)
    {
        return Some(format!("impl {}", t.trim()));
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        if matches!(
            child.kind(),
            "identifier" | "type_identifier" | "property_identifier" | "field_identifier"
        ) && let Ok(t) = child.utf8_text(src)
        {
            return Some(t.trim().to_string());
        }
    }
    None
}

fn collect_calls(node: Node<'_>, src: &[u8], lang: CodeLanguage, calls: &mut BTreeSet<String>) {
    let is_call = matches!(
        (lang, node.kind()),
        (CodeLanguage::Rust, "call_expression" | "macro_invocation")
            | (
                CodeLanguage::TypeScript | CodeLanguage::Tsx | CodeLanguage::Go,
                "call_expression"
            )
            | (CodeLanguage::Python, "call")
    );
    if is_call {
        let callee = node
            .child_by_field_name("function")
            .or_else(|| node.child_by_field_name("macro"))
            .or_else(|| node.named_child(0));
        if let Some(c) = callee
            && let Ok(txt) = c.utf8_text(src)
        {
            let short = txt
                .trim()
                .rsplit(['.', ':', '>'])
                .next()
                .unwrap_or(txt.trim())
                .trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '_');
            if !short.is_empty() && short.len() <= 80 {
                calls.insert(short.to_string());
            }
        }
    }
    let mut cursor = node.walk();
    for child in node.named_children(&mut cursor) {
        collect_calls(child, src, lang, calls);
    }
}

fn clean_import_text(raw: &str) -> String {
    raw.lines()
        .map(str::trim)
        .collect::<Vec<_>>()
        .join(" ")
        .trim_end_matches(';')
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rust_symbols_imports_calls_and_cast_chunks() {
        let code = r#"
use std::collections::HashMap;
use kb_core::Frontmatter;

pub struct GraphEngine {
    nodes: HashMap<String, u32>,
}

impl GraphEngine {
    pub fn run_ppr(&self, seed: &str) -> f32 {
        let score = self.helper_weight(seed);
        normalize_score(score)
    }

    fn helper_weight(&self, seed: &str) -> f32 {
        self.nodes.get(seed).copied().unwrap_or(0) as f32
    }
}

pub fn normalize_score(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}
"#;
        let out = parse_code_cast(
            "doc1",
            "repos/kb/graph.rs",
            code,
            CodeLanguage::Rust,
            DocStatus::Active,
            TrustTier::TrustedLocal,
            PrivacyLevel::Standard,
        )
        .unwrap();

        assert!(!out.chunks.is_empty());
        assert!(
            out.file_imports
                .iter()
                .any(|i| i.contains("kb_core::Frontmatter"))
        );
        let run_ppr = out.symbols.iter().find(|s| s.name == "run_ppr").unwrap();
        assert!(run_ppr.calls.iter().any(|c| c == "helper_weight"));
        assert!(run_ppr.calls.iter().any(|c| c == "normalize_score"));
    }

    #[test]
    fn parses_typescript_python_and_go() {
        let ts = "import { run } from './engine';\nexport function queryGraph(q: string) { return run(q); }\n";
        let out_ts = parse_code_cast(
            "d_ts",
            "repos/app/query.ts",
            ts,
            CodeLanguage::TypeScript,
            DocStatus::Active,
            TrustTier::TrustedLocal,
            PrivacyLevel::Standard,
        )
        .unwrap();
        assert!(
            out_ts
                .symbols
                .iter()
                .any(|s| s.name == "queryGraph" && s.calls.contains(&"run".to_string()))
        );

        let py = "from store import open_db\ndef build_index(path):\n    return open_db(path)\n";
        let out_py = parse_code_cast(
            "d_py",
            "repos/py/index.py",
            py,
            CodeLanguage::Python,
            DocStatus::Active,
            TrustTier::TrustedLocal,
            PrivacyLevel::Standard,
        )
        .unwrap();
        assert!(
            out_py
                .symbols
                .iter()
                .any(|s| s.name == "build_index" && s.calls.contains(&"open_db".to_string()))
        );

        let go = "package main\nimport \"fmt\"\nfunc Serve() { fmt.Println(\"ok\") }\n";
        let out_go = parse_code_cast(
            "d_go",
            "repos/go/main.go",
            go,
            CodeLanguage::Go,
            DocStatus::Active,
            TrustTier::TrustedLocal,
            PrivacyLevel::Standard,
        )
        .unwrap();
        assert!(
            out_go
                .symbols
                .iter()
                .any(|s| s.name == "Serve" && s.calls.contains(&"Println".to_string()))
        );
    }
}
