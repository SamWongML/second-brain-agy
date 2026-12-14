mod cloud_util;
pub mod decisions;
pub mod embedder;
pub mod extractor;
pub mod local_reranker;

pub use decisions::{
    CreateDecisionRequest, CreateDecisionResponse, DecisionAnswer, DecisionQuestion,
    DecisionTransport, DecisionUsage, GeminiDecisionClient, PromptFeedback, RerankBatchResult,
    RerankCandidate, RerankScore, TransportFuture, analyze_score_distribution, cmp_score_desc,
    escape_untrusted_delimiters, passes_cloud_early_exit, wrap_untrusted_data,
};
pub use embedder::{
    DeterministicHashEmbedder, EmbedOutcome, EmbedTask, EmbedTransport, EmbedTransportFuture,
    EmbedderBackend, OllamaEmbedder, finalize_mrl_vector,
};
pub use extractor::{
    ExtractionTransport, ExtractionTransportFuture, ReqwestExtractionTransport, SelectiveExtractor,
    apply_graph_overrides, extract_gliner_windowed_local, load_graph_overrides,
    parse_canonical_claims_markdown, qualifies_for_selective_extraction,
};
pub use local_reranker::{
    LexicalFallbackReranker, LlamaServerReranker, LlamaServerTransport, LlamaTransportFuture,
    LocalCandidate, LocalRerankScore, LocalRerankerEngine, LogisticCalibrator, OllamaSystemOneGate,
    SystemOneVerdict, ZerankOnnxReranker, format_mxbai_qwen25_pair, sigmoid,
    zerank_zelo_probability,
};
