use thiserror::Error;

/// Structured domain error codes surfaced through MCP and CLI responses.
#[derive(Debug, Error)]
pub enum KbError {
    #[error("CONFLICT_CAS_MISMATCH: expected hash {expected}, actual hash {actual}")]
    CasMismatch { expected: String, actual: String },

    #[error(
        "CONFLICT_BRIDGE_REQUIRED: Obsidian is running without an active CLI/REST bridge; enable Obsidian CLI (`~/.obsidian-cli.sock`) or REST bridge, or opt into State C quiet-window mode"
    )]
    ConflictBridgeRequired,

    #[error("POLICY_PINNED_NOTE: refusing to modify pinned note `{path}` via MCP")]
    PinnedNoteProtected { path: String },

    #[error("POLICY_TRUST_ELEVATION_BLOCKED: {reason}")]
    TrustElevationBlocked { reason: String },

    #[error("POLICY_PRIVACY_BLOCKED: {reason}")]
    PrivacyBlocked { reason: String },

    #[error(
        "POLICY_LICENSE_BLOCKED: model `{model}` requires personal non-commercial opt-in (`vault_profile = personal_non_commercial` AND `allow_non_commercial_models = true`)"
    )]
    LicenseBlocked { model: String },

    #[error(
        "POLICY_FP16_BANNED: raw FP16 embedding model `{model}` is banned due to EmbeddingGemma 2 activation overflow NaN bug; use q8_0/BF16/QAT"
    )]
    Fp16Banned { model: String },

    #[error(
        "POLICY_MODEL_BANNED: model `{model}` exceeds the 16 GB M2 Pro unified memory envelope"
    )]
    ModelBanned { model: String },

    #[error(
        "INVALID_FRONTMATTER_NESTED: frontmatter key `{key}` contains a nested object; Obsidian-native flat YAML only"
    )]
    NestedFrontmatterRejected { key: String },

    #[error("INVALID_PATH: path `{path}` escapes vault boundary or is forbidden")]
    InvalidPath { path: String },

    #[error("NOT_FOUND: {0}")]
    NotFound(String),

    #[error("BAD_REQUEST: {0}")]
    BadRequest(String),

    #[error("SECTION_NOT_FOUND: section `{section}` not found in `{path}`")]
    SectionNotFound { path: String, section: String },

    #[error("EMBEDDER_NAN: embedding vector contained NaN or infinite values")]
    EmbedderNan,

    #[error("STORAGE_ERROR: {0}")]
    Storage(String),

    #[error("IO_ERROR: {0}")]
    Io(#[from] std::io::Error),

    #[error("INTERNAL_ERROR: {0}")]
    Internal(String),
}

impl KbError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::CasMismatch { .. } => "CONFLICT_CAS_MISMATCH",
            Self::ConflictBridgeRequired => "CONFLICT_BRIDGE_REQUIRED",
            Self::PinnedNoteProtected { .. } => "POLICY_PINNED_NOTE",
            Self::TrustElevationBlocked { .. } => "POLICY_TRUST_ELEVATION_BLOCKED",
            Self::PrivacyBlocked { .. } => "POLICY_PRIVACY_BLOCKED",
            Self::LicenseBlocked { .. } => "POLICY_LICENSE_BLOCKED",
            Self::Fp16Banned { .. } => "POLICY_FP16_BANNED",
            Self::ModelBanned { .. } => "POLICY_MODEL_BANNED",
            Self::NestedFrontmatterRejected { .. } => "INVALID_FRONTMATTER_NESTED",
            Self::InvalidPath { .. } => "INVALID_PATH",
            Self::NotFound(_) => "NOT_FOUND",
            Self::BadRequest(_) => "BAD_REQUEST",
            Self::SectionNotFound { .. } => "SECTION_NOT_FOUND",
            Self::EmbedderNan => "EMBEDDER_NAN",
            Self::Storage(_) => "STORAGE_ERROR",
            Self::Io(_) => "IO_ERROR",
            Self::Internal(_) => "INTERNAL_ERROR",
        }
    }
}

pub type KbResult<T> = Result<T, KbError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn privacy_blocked_error_code_and_display() {
        let err = KbError::PrivacyBlocked {
            reason: "source_path disabled".into(),
        };
        assert_eq!(err.code(), "POLICY_PRIVACY_BLOCKED");
        assert_eq!(
            err.to_string(),
            "POLICY_PRIVACY_BLOCKED: source_path disabled"
        );
    }
}
