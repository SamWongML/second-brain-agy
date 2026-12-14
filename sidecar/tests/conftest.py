"""Shared test fixtures and Unix domain socket JSON-RPC 2.0 client helpers."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

SIDECAR_ROOT = Path(__file__).resolve().parent.parent


def rpc_request(
    socket_path: Path,
    method: str,
    params: dict[str, Any] | None = None,
    *,
    req_id: int | str = 1,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Send a single newline-delimited JSON-RPC 2.0 request over AF_UNIX."""
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        payload["params"] = params
    return rpc_raw(socket_path, json.dumps(payload) + "\n", timeout=timeout)


def rpc_raw(socket_path: Path, raw_line: str, *, timeout: float = 30.0) -> dict[str, Any]:
    """Send a raw newline-terminated payload over AF_UNIX and parse one JSON line back."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(socket_path))
        sock.sendall(raw_line.encode("utf-8"))
        data = bytearray()
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            data.extend(chunk)
            if b"\n" in chunk:
                break
    line = data.split(b"\n", 1)[0].decode("utf-8")
    return json.loads(line)


def wait_for_socket(socket_path: Path, proc: subprocess.Popen[str], timeout: float = 10.0) -> None:
    """Wait until the sidecar Unix socket accepts connections."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stdout, stderr = proc.communicate(timeout=2)
            raise RuntimeError(
                f"Sidecar exited prematurely (rc={proc.returncode}): "
                f"stdout={stdout!r} stderr={stderr!r}"
            )
        if socket_path.exists():
            try:
                resp = rpc_request(socket_path, "health", timeout=2.0)
                if resp.get("result", {}).get("status") == "ok":
                    return
            except OSError:
                pass
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for sidecar socket {socket_path}")


def spawn_sidecar(
    socket_path: Path,
    *,
    idle_timeout: int = 120,
    allow_localhost: bool = False,
    extra_args: list[str] | None = None,
) -> subprocess.Popen[str]:
    """Launch `python -m kb_sidecar.server` as a subprocess."""
    cmd = [
        sys.executable,
        "-m",
        "kb_sidecar.server",
        "--socket",
        str(socket_path),
        "--idle-timeout",
        str(idle_timeout),
    ]
    if allow_localhost:
        cmd.append("--allow-localhost")
    if extra_args:
        cmd.extend(extra_args)

    env = os.environ.copy()
    env.setdefault("CRAWL4AI_NO_CLOUD_NOTICE", "1")
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    proc = subprocess.Popen(
        cmd,
        cwd=str(SIDECAR_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    wait_for_socket(socket_path, proc)
    return proc


def stop_sidecar(proc: subprocess.Popen[str], socket_path: Path) -> None:
    """Cleanly stop a spawned sidecar process."""
    if proc.poll() is None:
        try:
            rpc_request(socket_path, "shutdown", timeout=5.0)
            proc.wait(timeout=5.0)
        except Exception:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


@pytest.fixture
def short_sock_dir() -> Iterator[Path]:
    """Short temporary directory under /tmp to stay well below macOS 104-byte AF_UNIX limit."""
    with tempfile.TemporaryDirectory(prefix="kbs-", dir="/tmp") as td:
        yield Path(td)


@pytest.fixture(scope="module")
def sidecar_socket() -> Iterator[Path]:
    """Module-scoped running sidecar process for fast ETL & RPC integration tests."""
    with tempfile.TemporaryDirectory(prefix="kbs-mod-", dir="/tmp") as td:
        sock = Path(td) / "sidecar.sock"
        proc = spawn_sidecar(sock, idle_timeout=120, allow_localhost=False)
        try:
            yield sock
        finally:
            stop_sidecar(proc, sock)


SAMPLE_DOCS_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Second Brain v2 Architecture Guide</title>
</head>
<body>
  <header>
    <nav>
      <a href="/">Home</a>
      <a href="/pricing">Pricing</a>
      <a href="/signin">Sign In</a>
      <span>NAV_BOILERPLATE_TOKEN_XYZ</span>
    </nav>
  </header>
  <main>
    <article>
      <h1>Second Brain v2 Retrieval Architecture</h1>
      <p>
        The v2 retrieval plane pairs Embedded LanceDB with IVF_RQ quantization and a slim
        SQLite WAL catalog using a standalone non-cascading lance_outbox table.
      </p>
      <h2>Outbox Reconciliation Guarantees</h2>
      <p>
        Every document delete writes a durable tombstone to lance_outbox inside the same
        SQLite transaction so crash recovery replays deletes with zero ghost chunks.
      </p>
      <pre><code class="language-rust">pub async fn flush_outbox(store: &amp;CatalogSqlite, lance: &amp;LanceIndex) -&gt; Result&lt;usize&gt; {
    let batch = store.claim_outbox_batch(128)?;
    lance.apply_batch(&amp;batch).await?;
    lance.checkout_latest().await?;
    Ok(batch.len())
}</code></pre>
    </article>
  </main>
  <footer>
    <p>FOOTER_BOILERPLATE_TOKEN_ABC Copyright 2026 Example Corp. Cookie Settings.</p>
  </footer>
</body>
</html>
"""


@pytest.fixture(scope="module")
def local_doc_server() -> Iterator[str]:
    """Local 127.0.0.1 HTTP server serving realistic HTML docs and redirect test routes."""

    class DocsHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/guide":
                body = SAMPLE_DOCS_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/safe-redirect":
                self.send_response(302)
                self.send_header("Location", "/guide")
                self.end_headers()
                return
            if self.path == "/ssrf-redirect":
                self.send_response(302)
                self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = HTTPServer(("127.0.0.1", 0), DocsHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
