"""Real Apache-2.0 Crawl4AI web crawling and SSRF protection tests over Unix socket."""

from __future__ import annotations

from pathlib import Path

from conftest import rpc_request, spawn_sidecar, stop_sidecar

from kb_sidecar.errors import ERR_INVALID_PARAMS, ERR_SECURITY_BLOCKED


def test_crawl_local_http_docs_with_crawl4ai_over_unix_socket(
    sidecar_socket: Path,
    local_doc_server: str,
) -> None:
    target_url = f"{local_doc_server}/guide"

    resp = rpc_request(
        sidecar_socket,
        "crawl_url",
        {"url": target_url, "max_chars": None, "allow_localhost": True},
        req_id=201,
        timeout=60.0,
    )
    assert "error" not in resp, f"Unexpected RPC error: {resp}"
    res = resp["result"]

    assert res["engine"] == "crawl4ai"
    assert res["url"] == target_url
    assert res["title"] == "Second Brain v2 Architecture Guide"

    md = res["markdown"]
    assert "Second Brain v2 Retrieval Architecture" in md
    assert "Outbox Reconciliation Guarantees" in md
    assert "lance_outbox" in md
    assert "flush_outbox" in md
    assert "checkout_latest" in md
    # Nav and footer boilerplate must be stripped
    assert "NAV_BOILERPLATE_TOKEN_XYZ" not in md
    assert "FOOTER_BOILERPLATE_TOKEN_ABC" not in md

    meta = res["metadata"]
    assert meta["status_code"] == 200
    assert meta["truncated"] is False
    assert meta["trust_tier"] == "untrusted_external"
    assert meta["char_count"] == len(md)


def test_crawl_url_max_chars_truncation_and_safe_redirect(
    sidecar_socket: Path,
    local_doc_server: str,
) -> None:
    # Truncation check
    resp_trunc = rpc_request(
        sidecar_socket,
        "crawl_url",
        {"url": f"{local_doc_server}/guide", "max_chars": 120, "allow_localhost": True},
        req_id=202,
    )
    assert "error" not in resp_trunc
    res = resp_trunc["result"]
    assert len(res["markdown"]) <= 120
    assert res["metadata"]["truncated"] is True

    # Safe redirect (/safe-redirect -> /guide)
    resp_redir = rpc_request(
        sidecar_socket,
        "crawl_url",
        {"url": f"{local_doc_server}/safe-redirect", "allow_localhost": True},
        req_id=203,
    )
    assert "error" not in resp_redir
    redir_res = resp_redir["result"]
    assert redir_res["url"] == f"{local_doc_server}/guide"
    assert redir_res["metadata"]["redirects_followed"] == 1
    assert "Outbox Reconciliation Guarantees" in redir_res["markdown"]


def test_crawl_url_ssrf_guard_blocks_unsafe_targets(
    sidecar_socket: Path,
    local_doc_server: str,
) -> None:
    blocked_cases = [
        ("file:///etc/passwd", True),
        ("ftp://example.com/file.txt", True),
        ("raw://<html><body>hi</body></html>", True),
        ("http://169.254.169.254/latest/meta-data/", True),
        ("http://metadata.google.internal/computeMetadata/v1/", True),
        ("http://10.0.0.1/internal", True),
        ("http://192.168.1.1/router", True),
        ("http://[::ffff:169.254.169.254]/latest/meta-data/", True),
        # Loopback blocked when allow_localhost is omitted / false
        (f"{local_doc_server}/guide", False),
        # Redirect to cloud metadata endpoint must be blocked even with allow_localhost=True
        (f"{local_doc_server}/ssrf-redirect", True),
    ]

    for idx, (url, allow_local) in enumerate(blocked_cases, start=210):
        params: dict[str, object] = {"url": url}
        if allow_local:
            params["allow_localhost"] = True
        resp = rpc_request(sidecar_socket, "crawl_url", params, req_id=idx)
        assert "error" in resp, f"Expected SSRF block for {url} (allow_localhost={allow_local})"
        assert resp["error"]["code"] == ERR_SECURITY_BLOCKED, (
            f"Expected -32003 for {url}, got {resp['error']}"
        )
        assert resp["error"]["data"]["kind"] == "security_blocked"

    # Invalid max_chars
    bad_max = rpc_request(
        sidecar_socket,
        "crawl_url",
        {"url": f"{local_doc_server}/guide", "max_chars": 0, "allow_localhost": True},
        req_id=299,
    )
    assert bad_max["error"]["code"] == ERR_INVALID_PARAMS


def test_server_cli_allow_localhost_flag_enables_local_crawl(
    short_sock_dir: Path,
    local_doc_server: str,
) -> None:
    sock = short_sock_dir / "local-crawl.sock"
    proc = spawn_sidecar(sock, idle_timeout=30, allow_localhost=True)
    try:
        # Without per-request allow_localhost, server --allow-localhost allows 127.0.0.1
        resp = rpc_request(
            sock,
            "crawl_url",
            {"url": f"{local_doc_server}/guide", "max_chars": None},
            req_id=301,
        )
        assert "error" not in resp
        assert "Second Brain v2 Retrieval Architecture" in resp["result"]["markdown"]

        # Cloud metadata MUST still be blocked even with --allow-localhost!
        meta_resp = rpc_request(
            sock,
            "crawl_url",
            {"url": "http://169.254.169.254/latest/meta-data/"},
            req_id=302,
        )
        assert meta_resp["error"]["code"] == ERR_SECURITY_BLOCKED
    finally:
        stop_sidecar(proc, sock)
