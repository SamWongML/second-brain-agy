"""Structured JSON-RPC 2.0 error codes and exception types for kb-sidecar."""

from __future__ import annotations

from typing import Any

# Standard JSON-RPC 2.0 error codes
ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603

# Application-specific JSON-RPC 2.0 error codes (-32000 to -32099)
ERR_LICENSE_POLICY = -32001
ERR_CAPABILITY_UNAVAILABLE = -32002
ERR_SECURITY_BLOCKED = -32003
ERR_ETL_FAILURE = -32004
ERR_MODEL_FAILURE = -32005


class SidecarRpcError(Exception):
    """Base structured error serialized directly to a JSON-RPC 2.0 error object."""

    def __init__(
        self,
        code: int,
        message: str,
        *,
        data: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    def to_rpc_error(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.data is not None:
            payload["data"] = self.data
        return payload


class InvalidParamsError(SidecarRpcError):
    def __init__(self, message: str, *, field: str | None = None) -> None:
        data: dict[str, Any] = {"kind": "invalid_params"}
        if field is not None:
            data["field"] = field
        super().__init__(ERR_INVALID_PARAMS, message, data=data)


class LicensePolicyError(SidecarRpcError):
    def __init__(self, target: str, reason: str, license_name: str) -> None:
        super().__init__(
            ERR_LICENSE_POLICY,
            f"Blocked by commercial-safe license policy: '{target}' ({license_name}). {reason}",
            data={
                "kind": "license_policy_violation",
                "target": target,
                "license": license_name,
                "reason": reason,
            },
        )


class CapabilityUnavailableError(SidecarRpcError):
    def __init__(self, capability: str, install_hint: str) -> None:
        super().__init__(
            ERR_CAPABILITY_UNAVAILABLE,
            f"Optional sidecar capability '{capability}' is not installed. {install_hint}",
            data={
                "kind": "capability_unavailable",
                "capability": capability,
                "install_hint": install_hint,
            },
        )


class SecurityBlockedError(SidecarRpcError):
    def __init__(self, target: str, reason: str) -> None:
        super().__init__(
            ERR_SECURITY_BLOCKED,
            f"Blocked by sidecar security policy: {reason}",
            data={
                "kind": "security_blocked",
                "target": target,
                "reason": reason,
            },
        )


class EtlError(SidecarRpcError):
    def __init__(self, engine: str, message: str, *, target: str | None = None) -> None:
        data: dict[str, Any] = {"kind": "etl_error", "engine": engine}
        if target is not None:
            data["target"] = target
        super().__init__(ERR_ETL_FAILURE, message, data=data)


class ModelError(SidecarRpcError):
    def __init__(self, model: str, message: str) -> None:
        super().__init__(
            ERR_MODEL_FAILURE,
            message,
            data={"kind": "model_error", "model": model},
        )
