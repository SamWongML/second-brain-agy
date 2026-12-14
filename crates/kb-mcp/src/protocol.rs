//! Dual-era MCP JSON-RPC 2.0 dispatcher supporting:
//! - **MCP `2026-07-28`** (stateless core, `server/discover`, `ttlMs` + `cacheScope: "private"`,
//!   optional `io.modelcontextprotocol/tasks` `SEP-2663` extension, zero deprecated `Sampling` SEP-2577)
//! - **MCP `2025-11-25`** (legacy `initialize` handshake + `Mcp-Session-Id` tracking)

use std::sync::Arc;

use kb_engine::{
    AdminRequest, BrainEngine, GraphRequest, IngestRequest, QueryRequest, ReadRequest, WriteRequest,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::schema::all_tool_definitions;

pub const PROTOCOL_2026_07_28: &str = "2026-07-28";
pub const PROTOCOL_2025_11_25: &str = "2025-11-25";

#[derive(Debug, Clone, Deserialize)]
pub struct JsonRpcRequest {
    #[serde(default)]
    pub jsonrpc: String,
    pub id: Option<Value>,
    pub method: String,
    #[serde(default)]
    pub params: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcResponse {
    pub jsonrpc: String,
    pub id: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<JsonRpcError>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JsonRpcError {
    pub code: i32,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<Value>,
}

impl JsonRpcResponse {
    pub fn ok(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: Some(result),
            error: None,
        }
    }

    pub fn err(id: Value, code: i32, message: impl Into<String>, data: Option<Value>) -> Self {
        Self {
            jsonrpc: "2.0".to_string(),
            id,
            result: None,
            error: Some(JsonRpcError {
                code,
                message: message.into(),
                data,
            }),
        }
    }
}

pub struct McpDispatcher {
    pub engine: Arc<BrainEngine>,
}

impl McpDispatcher {
    pub fn new(engine: Arc<BrainEngine>) -> Self {
        Self { engine }
    }

    fn cache_meta(&self) -> Value {
        json!({
            "ttlMs": self.engine.config.server.resource_ttl_ms,
            "cacheScope": "private"
        })
    }

    fn server_info(&self) -> Value {
        json!({
            "name": "kb-second-brain",
            "version": env!("CARGO_PKG_VERSION")
        })
    }

    fn capabilities(&self) -> Value {
        // Note: Deprecated Sampling (SEP-2577) and removed SEP-1686 Tasks are intentionally omitted.
        // Optional SEP-2663 `io.modelcontextprotocol/tasks` extension wraps universal job_id polling.
        json!({
            "tools": { "listChanged": false },
            "resources": { "subscribe": false, "listChanged": false },
            "extensions": {
                "io.modelcontextprotocol/tasks": {
                    "version": "2026-07-28",
                    "methods": ["tasks/get", "tasks/cancel"]
                }
            }
        })
    }

    /// Handle a single MCP JSON-RPC request or notification with cooperative `CancellationToken`.
    /// Returns `None` for notifications (no `id`).
    pub async fn dispatch(
        &self,
        req: JsonRpcRequest,
        protocol_header: Option<&str>,
        cancel: CancellationToken,
    ) -> Option<JsonRpcResponse> {
        // Notifications have no `id` and expect no JSON-RPC response body
        let id = req.id.clone()?;

        if cancel.is_cancelled() {
            return Some(JsonRpcResponse::err(
                id,
                -32000,
                "request cancelled by client disconnect",
                None,
            ));
        }

        let result = match req.method.as_str() {
            // =================================================================
            // MCP 2026-07-28 Stateless Discovery (triggers detached warmup!)
            // =================================================================
            "server/discover" => {
                self.engine.warmup_embedder_detached();
                Ok(json!({
                    "protocolVersion": PROTOCOL_2026_07_28,
                    "supportedProtocolVersions": [PROTOCOL_2026_07_28, PROTOCOL_2025_11_25],
                    "serverInfo": self.server_info(),
                    "capabilities": self.capabilities(),
                    "instructions": "Next-gen Second Brain KB: use kb_query for <=2-hop hybrid+PPR retrieval, kb_read for kb:// URIs + blake3 CAS hashes, kb_graph for frontier expansion, kb_write for CAS-guarded edits, kb_ingest for external/local sources, kb_admin for health/spend/reindex.",
                    "_meta": self.cache_meta()
                }))
            }

            // =================================================================
            // MCP 2025-11-25 Legacy Handshake (dual-era compatibility)
            // =================================================================
            "initialize" => {
                self.engine.warmup_embedder_detached();
                let requested = req
                    .params
                    .get("protocolVersion")
                    .and_then(|v| v.as_str())
                    .or(protocol_header)
                    .unwrap_or(PROTOCOL_2025_11_25);
                let negotiated = if requested == PROTOCOL_2026_07_28 {
                    PROTOCOL_2026_07_28
                } else {
                    PROTOCOL_2025_11_25
                };
                Ok(json!({
                    "protocolVersion": negotiated,
                    "serverInfo": self.server_info(),
                    "capabilities": self.capabilities(),
                    "_meta": self.cache_meta()
                }))
            }

            "ping" => Ok(json!({})),

            // =================================================================
            // Tools
            // =================================================================
            "tools/list" => {
                self.engine.warmup_embedder_detached();
                Ok(json!({
                    "tools": all_tool_definitions(),
                    "_meta": self.cache_meta()
                }))
            }

            "tools/call" => self.handle_tool_call(&req.params, cancel).await,

            // =================================================================
            // Dual-Exposed kb:// Resources (SEP-2549 ttlMs + cacheScope: private)
            // =================================================================
            "resources/list" => match self.engine.list_resources() {
                Ok(items) => {
                    let resources: Vec<Value> = items
                        .into_iter()
                        .map(|(uri, name, mime)| {
                            json!({
                                "uri": uri,
                                "name": name,
                                "mimeType": mime
                            })
                        })
                        .collect();
                    Ok(json!({
                        "resources": resources,
                        "_meta": self.cache_meta()
                    }))
                }
                Err(e) => Err((-32000, e.to_string(), Some(json!({ "code": e.code() })))),
            },

            "resources/templates/list" => Ok(json!({
                "resourceTemplates": [
                    {
                        "uriTemplate": "kb://doc/{path}",
                        "name": "Vault Document",
                        "description": "Read full Markdown content and blake3 hash",
                        "mimeType": "text/markdown"
                    },
                    {
                        "uriTemplate": "kb://toc/{path}",
                        "name": "Document L1 Outline",
                        "description": "Read PageIndex L1 heading outline",
                        "mimeType": "application/json"
                    },
                    {
                        "uriTemplate": "kb://claims/{path}",
                        "name": "Document Extracted Claims",
                        "description": "Read extracted and canonical graph claims for a document",
                        "mimeType": "application/json"
                    }
                ],
                "_meta": self.cache_meta()
            })),

            "resources/read" => {
                let uri = req.params.get("uri").and_then(|v| v.as_str()).unwrap_or("");
                if uri.is_empty() {
                    Err((-32602, "resources/read requires `uri`".to_string(), None))
                } else {
                    let read_req = ReadRequest {
                        target: uri.to_string(),
                        view: kb_core::ReadView::Full,
                        section: None,
                        line_start: None,
                        line_end: None,
                    };
                    match self.engine.kb_read(&read_req) {
                        Ok(resp) => {
                            let text = serde_json::to_string(&resp).unwrap_or_default();
                            Ok(json!({
                                "contents": [{
                                    "uri": uri,
                                    "mimeType": "application/json",
                                    "text": text
                                }],
                                "_meta": self.cache_meta()
                            }))
                        }
                        Err(e) => Err((-32000, e.to_string(), Some(json!({ "code": e.code() })))),
                    }
                }
            }

            // =================================================================
            // Optional SEP-2663 `io.modelcontextprotocol/tasks` Extension
            // =================================================================
            "tasks/get" => {
                let task_id = req
                    .params
                    .get("taskId")
                    .or_else(|| req.params.get("job_id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                match self.engine.get_job(task_id) {
                    Some(rec) => Ok(json!({
                        "taskId": rec.job_id,
                        "status": rec.state,
                        "statusMessage": rec.message,
                        "progress": rec.progress_pct,
                        "result": rec.result
                    })),
                    None => Err((-32004, format!("task `{task_id}` not found"), None)),
                }
            }

            "tasks/cancel" => {
                let task_id = req
                    .params
                    .get("taskId")
                    .or_else(|| req.params.get("job_id"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                match self.engine.cancel_job(task_id) {
                    Some(rec) => Ok(json!({
                        "taskId": rec.job_id,
                        "status": rec.state,
                        "statusMessage": rec.message
                    })),
                    None => Err((-32004, format!("task `{task_id}` not found"), None)),
                }
            }

            other => Err((-32601, format!("method `{other}` not found"), None)),
        };

        Some(match result {
            Ok(v) => JsonRpcResponse::ok(id, v),
            Err((code, msg, data)) => JsonRpcResponse::err(id, code, msg, data),
        })
    }

    async fn handle_tool_call(
        &self,
        params: &Value,
        cancel: CancellationToken,
    ) -> Result<Value, (i32, String, Option<Value>)> {
        let name = params
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| (-32602, "tools/call requires `name`".to_string(), None))?;
        let args = params
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| json!({}));

        let exec_fut = async {
            match name {
                "kb_query" => {
                    let req: QueryRequest = serde_json::from_value(args)
                        .map_err(|e| kb_core::KbError::BadRequest(e.to_string()))?;
                    // MCP calls ALWAYS enforce CallerContext::McpAgent (zero local_only hits!)
                    let resp = self
                        .engine
                        .kb_query(&req, kb_core::CallerContext::McpAgent)
                        .await?;
                    serde_json::to_value(resp)
                        .map_err(|e| kb_core::KbError::Internal(e.to_string()))
                }
                "kb_read" => {
                    let req: ReadRequest = serde_json::from_value(args)
                        .map_err(|e| kb_core::KbError::BadRequest(e.to_string()))?;
                    let resp = self.engine.kb_read(&req)?;
                    serde_json::to_value(resp)
                        .map_err(|e| kb_core::KbError::Internal(e.to_string()))
                }
                "kb_graph" => {
                    let req: GraphRequest = serde_json::from_value(args)
                        .map_err(|e| kb_core::KbError::BadRequest(e.to_string()))?;
                    let resp = self.engine.kb_graph(&req)?;
                    serde_json::to_value(resp)
                        .map_err(|e| kb_core::KbError::Internal(e.to_string()))
                }
                "kb_write" => {
                    let req: WriteRequest = serde_json::from_value(args)
                        .map_err(|e| kb_core::KbError::BadRequest(e.to_string()))?;
                    // MCP calls ALWAYS pass is_mcp_agent = true (fail-closed pinned & trust elevation!)
                    let resp = self.engine.kb_write(&req, true).await?;
                    serde_json::to_value(resp)
                        .map_err(|e| kb_core::KbError::Internal(e.to_string()))
                }
                "kb_ingest" => {
                    let req: IngestRequest = serde_json::from_value(args)
                        .map_err(|e| kb_core::KbError::BadRequest(e.to_string()))?;
                    let resp = self.engine.kb_ingest(&req, true).await?;
                    serde_json::to_value(resp)
                        .map_err(|e| kb_core::KbError::Internal(e.to_string()))
                }
                "kb_admin" => {
                    let req: AdminRequest = serde_json::from_value(args)
                        .map_err(|e| kb_core::KbError::BadRequest(e.to_string()))?;
                    self.engine.kb_admin(&req).await
                }
                other => Err(kb_core::KbError::BadRequest(format!(
                    "unknown tool `{other}`"
                ))),
            }
        };

        let outcome = tokio::select! {
            _ = cancel.cancelled() => {
                return Err((-32000, "tool call cancelled on client disconnect".to_string(), None));
            }
            res = exec_fut => res,
        };

        // Always emit compact JSON inside content[0].text (avoids Cursor/Goose empty-result bugs)
        match outcome {
            Ok(val) => {
                let compact = serde_json::to_string(&val).unwrap_or_else(|_| "{}".to_string());
                Ok(json!({
                    "content": [{ "type": "text", "text": compact }],
                    "isError": false
                }))
            }
            Err(e) => {
                let err_json = serde_json::to_string(&json!({
                    "error_code": e.code(),
                    "message": e.to_string()
                }))
                .unwrap_or_default();
                Ok(json!({
                    "content": [{ "type": "text", "text": err_json }],
                    "isError": true
                }))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[tokio::test]
    async fn mcp_dispatcher_kb_query_enforces_mcp_agent_privacy_fence() {
        let dir = TempDir::new().unwrap();
        let mut cfg = BrainEngine::init_vault(dir.path()).unwrap();
        cfg.cloud.enabled = false;
        std::fs::create_dir_all(dir.path().join("secrets")).unwrap();
        std::fs::write(
            dir.path().join("secrets/private-creds.md"),
            "---\ntitle: Private Creds\nstatus: active\n---\n# Creds\nMCP_FORBIDDEN_SECRET_MARKER_001\n",
        )
        .unwrap();
        std::fs::write(
            dir.path().join("wiki/public-note.md"),
            "---\ntitle: Public Note\nstatus: active\ndomain: architecture\n---\n# Public\nMCP_PUBLIC_MARKER_002 architecture overview.\n",
        )
        .unwrap();

        let engine = BrainEngine::open(cfg.clone(), true).unwrap();
        engine.reindex_all().await.unwrap();
        let dispatcher = McpDispatcher::new(engine);

        // 1. Secret query via MCP tools/call MUST return 0 hits!
        let secret_rpc = dispatcher
            .dispatch(
                JsonRpcRequest {
                    jsonrpc: "2.0".into(),
                    id: Some(json!(1)),
                    method: "tools/call".into(),
                    params: json!({
                        "name": "kb_query",
                        "arguments": {
                            "query": "MCP_FORBIDDEN_SECRET_MARKER_001",
                            "mode": "lexical",
                            "local_only": true
                        }
                    }),
                },
                None,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        let text = secret_rpc.result.unwrap()["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(!text.contains("MCP_FORBIDDEN_SECRET_MARKER_001"));
        assert!(!text.contains("secrets/private-creds.md"));

        // 2. Public query with taxonomy `domain` filter succeeds via MCP tools/call
        let pub_rpc = dispatcher
            .dispatch(
                JsonRpcRequest {
                    jsonrpc: "2.0".into(),
                    id: Some(json!(2)),
                    method: "tools/call".into(),
                    params: json!({
                        "name": "kb_query",
                        "arguments": {
                            "query": "MCP_PUBLIC_MARKER_002",
                            "domain": "architecture",
                            "local_only": true
                        }
                    }),
                },
                None,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        let pub_text = pub_rpc.result.unwrap()["content"][0]["text"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(pub_text.contains("wiki/public-note.md"));
        assert!(!pub_text.contains("lsp_hints"));
    }
}
