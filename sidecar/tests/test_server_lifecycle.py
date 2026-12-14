"""Tests for Unix domain socket server lifecycle, JSON-RPC framing, and idle auto-reap."""

from __future__ import annotations

import json
import os
import signal
import socket
import stat
import subprocess
import time
from pathlib import Path

from conftest import SIDECAR_ROOT, rpc_raw, rpc_request, spawn_sidecar, stop_sidecar, wait_for_socket


def test_health_socket_permissions_and_shutdown(short_sock_dir: Path) -> None:
    sock = short_sock_dir / "sidecar.sock"
    proc = spawn_sidecar(sock, idle_timeout=60)
    try:
        # Socket must be mode 0600 (owner read/write only)
        mode = stat.S_IMODE(os.lstat(sock).st_mode)
        assert mode == 0o600

        resp = rpc_request(sock, "health", req_id=42)
        assert resp["jsonrpc"] == "2.0"
        assert resp["id"] == 42
        result = resp["result"]
        assert result["status"] == "ok"
        assert result["pid"] == proc.pid
        assert result["idle_timeout_secs"] == 60
        assert isinstance(result["idle_timeout_secs"], int)
        assert isinstance(result["capabilities"], dict)
        assert set(result["capabilities"].keys()) == {"mlx", "docling", "crawl4ai"}
        assert result["capabilities"]["docling"] is True
        assert result["capabilities"]["crawl4ai"] is True
        assert isinstance(result["capabilities"]["mlx"], bool)
        assert result["loaded_models"] == []

        evict_resp = rpc_request(sock, "evict_models", req_id="ev-1")
        assert evict_resp["id"] == "ev-1"
        assert evict_resp["result"] == {"evicted": []}

        shut_resp = rpc_request(sock, "shutdown", req_id=99)
        assert shut_resp["id"] == 99
        assert shut_resp["result"] == {"status": "shutting_down"}

        rc = proc.wait(timeout=5.0)
        assert rc == 0
        assert not sock.exists()
    finally:
        stop_sidecar(proc, sock)


def test_idle_auto_reap_exits_cleanly_and_removes_socket(short_sock_dir: Path) -> None:
    sock = short_sock_dir / "idle.sock"
    proc = spawn_sidecar(sock, idle_timeout=2)
    try:
        health = rpc_request(sock, "health", req_id=1)
        assert health["result"]["idle_timeout_secs"] == 2

        t0 = time.monotonic()
        rc = proc.wait(timeout=8.0)
        elapsed = time.monotonic() - t0

        assert rc == 0
        assert elapsed >= 1.5
        assert not sock.exists()
    finally:
        stop_sidecar(proc, sock)


def test_sigterm_graceful_shutdown_cleans_socket(short_sock_dir: Path) -> None:
    sock = short_sock_dir / "sigterm.sock"
    proc = spawn_sidecar(sock, idle_timeout=120)
    try:
        assert sock.exists()
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=5.0)
        assert rc == 0
        assert not sock.exists()
    finally:
        stop_sidecar(proc, sock)


def test_stale_socket_is_cleaned_up_on_start(short_sock_dir: Path) -> None:
    sock = short_sock_dir / "stale.sock"
    # Create an orphaned Unix socket file with nobody listening on it.
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(sock))
    stale.close()
    assert sock.exists()

    proc = spawn_sidecar(sock, idle_timeout=30)
    try:
        resp = rpc_request(sock, "health", req_id=1)
        assert resp["result"]["status"] == "ok"
    finally:
        stop_sidecar(proc, sock)


def test_persistent_connection_and_jsonrpc_error_codes(short_sock_dir: Path) -> None:
    sock = short_sock_dir / "proto.sock"
    proc = spawn_sidecar(sock, idle_timeout=30)
    try:
        # Send multiple requests over a single persistent Unix socket connection.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(5.0)
            conn.connect(str(sock))
            reader = conn.makefile("r", encoding="utf-8")

            requests = [
                '{"jsonrpc":"2.0","id":1,"method":"health"}\n',
                '{"jsonrpc":"2.0","id":2,"method":"nonexistent_method","params":{}}\n',
                '{"jsonrpc":"2.0","id":3,"method":"health","params":["bad"]}\n',
                '{"jsonrpc":"1.0","id":4,"method":"health"}\n',
                "{not valid json\n",
            ]
            for req in requests:
                conn.sendall(req.encode("utf-8"))
                resp = json.loads(reader.readline())
                if resp.get("id") == 1:
                    assert resp["result"]["status"] == "ok"
                elif resp.get("id") == 2:
                    assert resp["error"]["code"] == -32601
                elif resp.get("id") == 3:
                    assert resp["error"]["code"] == -32602
                elif resp.get("id") == 4:
                    assert resp["error"]["code"] == -32600
                else:
                    assert resp["id"] is None
                    assert resp["error"]["code"] == -32700

        # Also verify standalone raw parse error path
        err = rpc_raw(sock, "[]\n")
        assert err["error"]["code"] == -32600
    finally:
        stop_sidecar(proc, sock)


def test_console_script_entrypoint_works(short_sock_dir: Path) -> None:
    sock = short_sock_dir / "cli.sock"
    bin_path = SIDECAR_ROOT / ".venv" / "bin" / "kb-sidecar"
    assert bin_path.exists(), f"Expected installed entry point script at {bin_path}"

    proc = subprocess.Popen(
        [str(bin_path), "--socket", str(sock), "--idle-timeout", "30"],
        cwd=str(SIDECAR_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        wait_for_socket(sock, proc)
        resp = rpc_request(sock, "health", req_id=1)
        assert resp["result"]["status"] == "ok"
        rpc_request(sock, "shutdown", req_id=2)
        assert proc.wait(timeout=5.0) == 0
        assert not sock.exists()
    finally:
        stop_sidecar(proc, sock)


def test_refuses_to_overwrite_non_socket_or_live_socket(short_sock_dir: Path) -> None:
    import sys

    # 1. Refuses to delete a regular file
    regular_file = short_sock_dir / "regular.txt"
    regular_file.write_text("do not delete", encoding="utf-8")
    res_file = subprocess.run(
        [
            sys.executable,
            "-m",
            "kb_sidecar.server",
            "--socket",
            str(regular_file),
            "--idle-timeout",
            "5",
        ],
        cwd=str(SIDECAR_ROOT),
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert res_file.returncode != 0
    assert regular_file.read_text(encoding="utf-8") == "do not delete"

    # 2. Refuses to stomp an actively listening sidecar socket
    live_sock = short_sock_dir / "live.sock"
    proc = spawn_sidecar(live_sock, idle_timeout=30)
    try:
        res_dup = subprocess.run(
            [
                sys.executable,
                "-m",
                "kb_sidecar.server",
                "--socket",
                str(live_sock),
                "--idle-timeout",
                "5",
            ],
            cwd=str(SIDECAR_ROOT),
            capture_output=True,
            text=True,
            timeout=10.0,
        )
        assert res_dup.returncode != 0
        # Original server must still be healthy
        assert rpc_request(live_sock, "health", req_id=1)["result"]["status"] == "ok"
    finally:
        stop_sidecar(proc, live_sock)


def test_lazy_startup_does_not_import_heavy_backends() -> None:
    import sys

    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, kb_sidecar.server as srv; "
                "assert srv.is_docling_available() is True; "
                "assert srv.is_crawl4ai_available() is True; "
                "heavy = {'docling', 'crawl4ai', 'torch', 'mlx', 'playwright'}; "
                "loaded = sorted(heavy & set(sys.modules)); "
                "assert not loaded, f'Heavy modules eagerly imported: {loaded}'"
            ),
        ],
        cwd=str(SIDECAR_ROOT),
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert probe.returncode == 0, f"Lazy import check failed: {probe.stderr}"

