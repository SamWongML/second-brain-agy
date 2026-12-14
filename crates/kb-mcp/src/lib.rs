//! `kb-mcp` — Official `rmcp 3.13.0` MCP Transport & Server layer for Second Brain (`kb`).
//!
//! Exports:
//! - [`KbMcpServer`]: Official `rmcp::ServerHandler` backed by `Arc<BrainEngine>`
//! - [`HttpServerConfig`], [`serve_http`], [`spawn_http_server`], [`build_http_router`], [`RunningHttpServer`]
//! - [`serve_stdio`], [`serve_stdio_pipes`], [`serve_stdio_transport`], [`serve_stdio_proxy`]
//! - [`schema_flat`]: Union-free JSON Schema flattener & validator (**0 `anyOf`/`oneOf`/`allOf`**)
//! - [`HealthEndpointResponse`], [`DaemonProxyRequest`], [`DaemonProxyResponse`], [`DAEMON_TOKEN_FILENAME`], [`read_daemon_token`]

pub mod resources;
pub mod schema_flat;
pub mod security_middleware;
pub mod server_rmcp;
pub mod stdio;
pub mod tools;

#[cfg(test)]
mod tests;

pub use schema_flat::{
    assert_union_free_schema, find_forbidden_schema_keywords, flat_input_schema_for,
    flatten_union_free_schema,
};
pub use security_middleware::{
    DAEMON_TOKEN_FILENAME, DaemonTokenGuard, LoopbackSecurityLayer, LoopbackSecurityService,
    generate_daemon_token, read_daemon_token, resolve_loopback_bind_addr, validate_host_and_origin,
    verify_bearer_token,
};
pub use server_rmcp::{
    DaemonProxyRequest, DaemonProxyResponse, HealthEndpointResponse, HttpServerConfig, KbMcpServer,
    PROTOCOL_2025_11_25, PROTOCOL_2026_07_28, RunningHttpServer, build_http_router, serve_http,
    spawn_http_server,
};
pub use stdio::{serve_stdio, serve_stdio_pipes, serve_stdio_proxy, serve_stdio_transport};
pub use tools::{all_tool_definitions, build_mcp_tools};
