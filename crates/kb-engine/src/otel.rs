//! Optional OpenTelemetry (OTLP/HTTP) span export for Langfuse, Arize Phoenix, and OTel Collectors.
//!
//! Zero-overhead by design:
//! - When neither `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, `OTEL_EXPORTER_OTLP_ENDPOINT`, nor
//!   `config.telemetry.otlp_endpoint` is configured, [`init_tracing_with_otel`] installs ONLY the
//!   standard `tracing_subscriber::fmt` (stderr) + `EnvFilter` layer and returns a no-op
//!   [`OtelGuard`].
//! - When configured, it attaches an OTLP/HTTP [`SdkTracerProvider`] (`http/protobuf` by default,
//!   or `http/json` via `OTEL_EXPORTER_OTLP_PROTOCOL=http/json`) via `tracing-opentelemetry` and
//!   flushes spans cleanly on [`OtelGuard::drop`].

pub use kb_core::DEFAULT_OTEL_SERVICE_NAME;
use kb_core::{KbError, KbResult, TelemetryConfig};
use opentelemetry::trace::TracerProvider as _;
use opentelemetry_otlp::{Protocol, SpanExporter, WithExportConfig};
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::trace::SdkTracerProvider;
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// Standard OpenTelemetry base endpoint environment variable.
pub const OTEL_EXPORTER_OTLP_ENDPOINT_ENV: &str = "OTEL_EXPORTER_OTLP_ENDPOINT";

/// Signal-specific OpenTelemetry traces endpoint environment variable (takes priority over base).
pub const OTEL_EXPORTER_OTLP_TRACES_ENDPOINT_ENV: &str = "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT";

/// Standard OpenTelemetry transport protocol environment variable (`http/protobuf` | `http/json`).
pub const OTEL_EXPORTER_OTLP_PROTOCOL_ENV: &str = "OTEL_EXPORTER_OTLP_PROTOCOL";

/// Signal-specific OpenTelemetry traces protocol environment variable.
pub const OTEL_EXPORTER_OTLP_TRACES_PROTOCOL_ENV: &str = "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL";

/// RAII handle guarding an optional OpenTelemetry [`SdkTracerProvider`].
///
/// Dropping the guard flushes pending batched spans and shuts down the exporter cleanly.
/// When OTel is unconfigured, this guard is a zero-cost no-op.
pub struct OtelGuard {
    provider: Option<SdkTracerProvider>,
    endpoint: Option<String>,
    service_name: String,
}

impl OtelGuard {
    /// Construct a zero-overhead no-op guard (used when OTel export is disabled).
    pub fn noop(service_name: impl Into<String>) -> Self {
        Self {
            provider: None,
            endpoint: None,
            service_name: service_name.into(),
        }
    }

    /// Returns `true` when an active OTLP span exporter is wired into `tracing`.
    pub fn is_otel_enabled(&self) -> bool {
        self.provider.is_some()
    }

    /// Effective normalized OTLP/HTTP traces endpoint, if OTel is enabled.
    pub fn effective_endpoint(&self) -> Option<&str> {
        self.endpoint.as_deref()
    }

    /// Configured OpenTelemetry `service.name` resource attribute.
    pub fn service_name(&self) -> &str {
        &self.service_name
    }

    /// Explicitly flush and shut down the underlying [`SdkTracerProvider`], if enabled.
    pub fn shutdown(&mut self) {
        if let Some(provider) = self.provider.take() {
            let _ = provider.force_flush();
            let _ = provider.shutdown();
        }
    }
}

impl Drop for OtelGuard {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Resolve the active OTLP endpoint with standard precedence:
/// 1. `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`
/// 2. `OTEL_EXPORTER_OTLP_ENDPOINT`
/// 3. `config_endpoint` (`config.telemetry.otlp_endpoint`)
pub fn resolve_otlp_endpoint(config_endpoint: Option<&str>) -> Option<String> {
    resolve_otlp_endpoint_with(config_endpoint, |k| std::env::var(k).ok())
}

fn resolve_otlp_endpoint_with<F>(config_endpoint: Option<&str>, env_get: F) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    for key in [
        OTEL_EXPORTER_OTLP_TRACES_ENDPOINT_ENV,
        OTEL_EXPORTER_OTLP_ENDPOINT_ENV,
    ] {
        if let Some(raw) = env_get(key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    config_endpoint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

/// Normalize and validate an OTLP/HTTP traces endpoint URL (compatible with OTel Collector,
/// Langfuse `/api/public/otel`, and Arize Phoenix `/v1/traces`).
pub fn normalize_otlp_traces_endpoint(raw: &str) -> KbResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(KbError::BadRequest(
            "OTLP endpoint must not be empty".to_string(),
        ));
    }
    if !(trimmed.starts_with("http://") || trimmed.starts_with("https://")) {
        return Err(KbError::BadRequest(format!(
            "unsupported OTLP endpoint `{trimmed}`: expected http:// or https:// OTLP/HTTP URL"
        )));
    }
    let without_trailing = trimmed.trim_end_matches('/');
    // Split scheme + authority from path to decide whether `/v1/traces` should be appended.
    let after_scheme = without_trailing
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or("");
    if after_scheme.is_empty() || after_scheme.starts_with('/') {
        return Err(KbError::BadRequest(format!(
            "invalid OTLP endpoint `{trimmed}`: missing host"
        )));
    }
    let path_part = after_scheme
        .find('/')
        .map(|idx| &after_scheme[idx..])
        .unwrap_or("");
    if path_part.is_empty() || path_part == "/" || path_part.ends_with("/api/public/otel") {
        Ok(format!("{without_trailing}/v1/traces"))
    } else {
        Ok(without_trailing.to_string())
    }
}

/// Resolve OTLP HTTP wire protocol from environment (`http/json` or default `http/protobuf`).
pub fn resolve_otlp_protocol() -> Protocol {
    for key in [
        OTEL_EXPORTER_OTLP_TRACES_PROTOCOL_ENV,
        OTEL_EXPORTER_OTLP_PROTOCOL_ENV,
    ] {
        if let Ok(raw) = std::env::var(key) {
            let norm = raw.trim().to_ascii_lowercase();
            if norm == "http/json" || norm == "json" {
                return Protocol::HttpJson;
            }
            if norm == "http/protobuf" || norm == "http/proto" || norm == "protobuf" {
                return Protocol::HttpBinary;
            }
        }
    }
    Protocol::HttpBinary
}

/// Build a configured [`SdkTracerProvider`] targeting `endpoint` over OTLP/HTTP (compatible with
/// Langfuse, Arize Phoenix, Jaeger, and standard OTel Collectors).
pub fn build_otlp_tracer_provider(
    endpoint: &str,
    service_name: &str,
) -> KbResult<(SdkTracerProvider, String)> {
    let normalized = normalize_otlp_traces_endpoint(endpoint)?;
    let svc = if service_name.trim().is_empty() {
        DEFAULT_OTEL_SERVICE_NAME.to_string()
    } else {
        service_name.trim().to_string()
    };

    let exporter = SpanExporter::builder()
        .with_http()
        .with_protocol(resolve_otlp_protocol())
        .with_endpoint(normalized.clone())
        .build()
        .map_err(|e| KbError::Internal(format!("failed to build OTLP HTTP span exporter: {e}")))?;

    let resource = Resource::builder().with_service_name(svc).build();
    let provider = SdkTracerProvider::builder()
        .with_resource(resource)
        .with_batch_exporter(exporter)
        .build();

    Ok((provider, normalized))
}

/// Initialize global `tracing` + optional OTel exporter directly from [`TelemetryConfig`].
pub fn init_tracing_from_config(
    cfg: &TelemetryConfig,
    default_env_filter: &str,
) -> KbResult<OtelGuard> {
    let endpoint = cfg.effective_otlp_endpoint();
    init_tracing_with_otel(endpoint.as_deref(), &cfg.service_name, default_env_filter)
}

/// Initialize global `tracing` subscriber (writing formatted logs to `stderr` so MCP `stdio`
/// stdout frames remain uncorrupted) with an optional OpenTelemetry OTLP/HTTP span export layer.
///
/// - When `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, `OTEL_EXPORTER_OTLP_ENDPOINT`, and
///   `config_endpoint` are all unset/empty, installs NO OTel layer (zero overhead) and returns a
///   no-op [`OtelGuard`].
/// - Safe to call in binaries and tests (`try_init` avoids panicking if a subscriber was already
///   registered).
pub fn init_tracing_with_otel(
    config_endpoint: Option<&str>,
    service_name: &str,
    default_env_filter: &str,
) -> KbResult<OtelGuard> {
    let svc = if service_name.trim().is_empty() {
        DEFAULT_OTEL_SERVICE_NAME.to_string()
    } else {
        service_name.trim().to_string()
    };
    let env_filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new(default_env_filter));
    let fmt_layer = tracing_subscriber::fmt::layer().with_writer(std::io::stderr);

    let Some(raw_endpoint) = resolve_otlp_endpoint(config_endpoint) else {
        let _ = tracing_subscriber::registry()
            .with(env_filter)
            .with(fmt_layer)
            .try_init();
        return Ok(OtelGuard::noop(svc));
    };

    let (provider, normalized_endpoint) = build_otlp_tracer_provider(&raw_endpoint, &svc)?;
    let tracer = provider.tracer(svc.clone());
    opentelemetry::global::set_tracer_provider(provider.clone());

    let otel_layer = tracing_opentelemetry::layer().with_tracer(tracer);
    let _ = tracing_subscriber::registry()
        .with(env_filter)
        .with(fmt_layer)
        .with(otel_layer)
        .try_init();

    Ok(OtelGuard {
        provider: Some(provider),
        endpoint: Some(normalized_endpoint),
        service_name: svc,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_endpoint_prefers_env_over_config_and_handles_unset_as_noop() {
        assert_eq!(resolve_otlp_endpoint_with(None, |_| None), None);
        assert_eq!(resolve_otlp_endpoint_with(Some("   "), |_| None), None);
        assert_eq!(
            resolve_otlp_endpoint_with(Some("http://127.0.0.1:6006"), |_| None).as_deref(),
            Some("http://127.0.0.1:6006")
        );
        assert_eq!(
            resolve_otlp_endpoint_with(Some("http://config:4318"), |k| {
                (k == OTEL_EXPORTER_OTLP_ENDPOINT_ENV).then(|| "http://env:4318".to_string())
            })
            .as_deref(),
            Some("http://env:4318")
        );
        assert_eq!(
            resolve_otlp_endpoint_with(Some("http://config:4318"), |k| match k {
                OTEL_EXPORTER_OTLP_TRACES_ENDPOINT_ENV => {
                    Some("http://traces-env:4318/v1/traces".to_string())
                }
                OTEL_EXPORTER_OTLP_ENDPOINT_ENV => Some("http://base-env:4318".to_string()),
                _ => None,
            })
            .as_deref(),
            Some("http://traces-env:4318/v1/traces")
        );
    }

    #[test]
    fn normalize_otlp_endpoint_supports_collector_phoenix_and_langfuse_urls() {
        assert_eq!(
            normalize_otlp_traces_endpoint("http://127.0.0.1:4318").unwrap(),
            "http://127.0.0.1:4318/v1/traces"
        );
        assert_eq!(
            normalize_otlp_traces_endpoint("http://127.0.0.1:6006/").unwrap(),
            "http://127.0.0.1:6006/v1/traces"
        );
        assert_eq!(
            normalize_otlp_traces_endpoint("http://localhost:3000/api/public/otel").unwrap(),
            "http://localhost:3000/api/public/otel/v1/traces"
        );
        assert_eq!(
            normalize_otlp_traces_endpoint("https://cloud.langfuse.com/api/public/otel/v1/traces")
                .unwrap(),
            "https://cloud.langfuse.com/api/public/otel/v1/traces"
        );
        assert!(normalize_otlp_traces_endpoint("").is_err());
        assert!(normalize_otlp_traces_endpoint("grpc://localhost:4317").is_err());
        assert!(normalize_otlp_traces_endpoint("http://").is_err());
    }

    #[test]
    fn build_otlp_provider_succeeds_for_valid_http_endpoint_and_noop_guard_is_disabled() {
        let noop = OtelGuard::noop("second-brain-kb");
        assert!(!noop.is_otel_enabled());
        assert!(noop.effective_endpoint().is_none());
        assert_eq!(noop.service_name(), "second-brain-kb");

        let (provider, normalized) =
            build_otlp_tracer_provider("http://127.0.0.1:4318", "second-brain-kb").unwrap();
        assert_eq!(normalized, "http://127.0.0.1:4318/v1/traces");
        let mut guard = OtelGuard {
            provider: Some(provider),
            endpoint: Some(normalized),
            service_name: "second-brain-kb".to_string(),
        };
        assert!(guard.is_otel_enabled());
        assert_eq!(
            guard.effective_endpoint(),
            Some("http://127.0.0.1:4318/v1/traces")
        );
        guard.shutdown();
        assert!(!guard.is_otel_enabled());
    }
}
