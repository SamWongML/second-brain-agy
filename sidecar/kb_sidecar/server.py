"""Unix Domain Socket JSON-RPC 2.0 server for kb-sidecar.

Entry points:
    python -m kb_sidecar.server --socket /path/to/.kb/sidecar.sock --idle-timeout 120
    kb-sidecar --socket /path/to/.kb/sidecar.sock --idle-timeout 120

Transport:
    Newline-delimited JSON-RPC 2.0 over an AF_UNIX stream socket (mode 0600).
    Supports multiple sequential requests per connection and concurrent connections.
    Uses pure Python stdlib at startup so cold boot is instant and baseline RSS is minimal.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import importlib.util
import json
import logging
import os
import signal
import socket
import stat
import sys
import time
from pathlib import Path
from typing import Any

from kb_sidecar.errors import (
    ERR_INTERNAL,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE,
    InvalidParamsError,
    SidecarRpcError,
)
from kb_sidecar.mlx_models import MlxModelManager, is_mlx_available

logger = logging.getLogger("kb_sidecar.server")

# 32 MiB frame limit to accommodate large batch embeddings and parsed Markdown documents.
MAX_FRAME_BYTES = 32 * 1024 * 1024


def is_docling_available() -> bool:
    """Check whether Docling is installed without importing it."""
    return importlib.util.find_spec("docling") is not None


def is_crawl4ai_available() -> bool:
    """Check whether Crawl4AI is installed without importing it."""
    return importlib.util.find_spec("crawl4ai") is not None


def _env_truthy(name: str) -> bool:
    val = os.environ.get(name, "").strip().lower()
    return val in {"1", "true", "yes", "on"}


def _prepare_socket_path(socket_path: Path) -> None:
    """Ensure parent directory exists and clean up any stale Unix socket."""
    socket_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        st = os.lstat(socket_path)
    except FileNotFoundError:
        return

    if not stat.S_ISSOCK(st.st_mode):
        raise RuntimeError(
            f"Refusing to overwrite non-socket path at {socket_path}"
        )

    # Probe whether an active server is already listening on this socket.
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(0.5)
    try:
        probe.connect(str(socket_path))
    except (ConnectionRefusedError, FileNotFoundError):
        # Stale socket from a crashed process — safe to unlink.
        try:
            socket_path.unlink()
        except FileNotFoundError:
            pass
    except OSError:
        # Other connect errors (e.g. ENOENT/ENOTSOCK) -> try removing stale file.
        try:
            socket_path.unlink()
        except FileNotFoundError:
            pass
    else:
        raise RuntimeError(
            f"Another kb-sidecar instance is already listening on {socket_path}"
        )
    finally:
        probe.close()


def _make_success_response(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": result,
    }


def _make_error_response(
    req_id: Any,
    code: int,
    message: str,
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": err,
    }


class SidecarServer:
    """Asyncio AF_UNIX newline-delimited JSON-RPC 2.0 sidecar server."""

    def __init__(
        self,
        socket_path: Path,
        *,
        idle_timeout_secs: int = 120,
        allow_localhost: bool = False,
    ) -> None:
        if idle_timeout_secs < 0:
            raise ValueError("idle_timeout_secs must be >= 0")
        self.socket_path = socket_path
        self.idle_timeout_secs = int(idle_timeout_secs)
        self.allow_localhost = bool(allow_localhost)
        self.mlx_manager = MlxModelManager()

        self._last_activity = time.monotonic()
        self._active_requests = 0
        self._shutdown_event = asyncio.Event()
        self._server: asyncio.AbstractServer | None = None
        self._socket_identity: tuple[int, int] | None = None
        self._client_tasks: set[asyncio.Task[None]] = set()
        self._client_writers: set[asyncio.StreamWriter] = set()

    def request_shutdown(self) -> None:
        """Signal the server event loop to begin clean shutdown."""
        self._shutdown_event.set()

    def _touch_activity(self) -> None:
        self._last_activity = time.monotonic()

    def _evict_all(self) -> list[str]:
        evicted = self.mlx_manager.evict_all()
        # Evict any cached Docling converter if docling_etl was imported.
        docling_mod = sys.modules.get("kb_sidecar.docling_etl")
        if docling_mod is not None:
            clear_fn = getattr(docling_mod, "clear_converter_cache", None)
            if callable(clear_fn):
                clear_fn()
        gc.collect()
        return evicted

    def _cleanup_socket(self) -> None:
        if self._socket_identity is None:
            return
        try:
            st = os.lstat(self.socket_path)
            if (st.st_dev, st.st_ino) == self._socket_identity:
                self.socket_path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        except OSError as exc:
            logger.warning("Failed to remove socket %s: %s", self.socket_path, exc)
        finally:
            self._socket_identity = None

    async def _idle_watchdog(self) -> None:
        if self.idle_timeout_secs <= 0:
            return
        poll_interval = min(0.25, max(0.05, self.idle_timeout_secs / 10.0))
        while not self._shutdown_event.is_set():
            await asyncio.sleep(poll_interval)
            if self._active_requests == 0:
                idle_for = time.monotonic() - self._last_activity
                if idle_for >= self.idle_timeout_secs:
                    logger.info(
                        "Sidecar idle for %.2fs (limit %ds); reaping cleanly.",
                        idle_for,
                        self.idle_timeout_secs,
                    )
                    self._shutdown_event.set()
                    return

    async def serve(self) -> None:
        """Bind the Unix socket, serve JSON-RPC requests, and exit cleanly on shutdown/idle."""
        _prepare_socket_path(self.socket_path)

        old_umask = os.umask(0o177)
        try:
            self._server = await asyncio.start_unix_server(
                self._handle_client,
                path=str(self.socket_path),
                limit=MAX_FRAME_BYTES,
            )
            os.chmod(self.socket_path, 0o600)
            st = os.lstat(self.socket_path)
            self._socket_identity = (st.st_dev, st.st_ino)
        finally:
            os.umask(old_umask)

        self._touch_activity()

        loop = asyncio.get_running_loop()
        installed_signals: list[int] = []
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self.request_shutdown)
                installed_signals.append(sig)
            except (NotImplementedError, RuntimeError):
                pass

        watchdog_task = asyncio.create_task(self._idle_watchdog())
        try:
            await self._shutdown_event.wait()
        finally:
            watchdog_task.cancel()
            try:
                await watchdog_task
            except asyncio.CancelledError:
                pass

            for sig in installed_signals:
                try:
                    loop.remove_signal_handler(sig)
                except (NotImplementedError, RuntimeError):
                    pass

            if self._server is not None:
                self._server.close()

            # Allow any in-flight responses (e.g. `shutdown`) to finish draining.
            if self._client_tasks:
                _, pending = await asyncio.wait(self._client_tasks, timeout=0.5)
                for writer in list(self._client_writers):
                    try:
                        writer.close()
                    except Exception:
                        pass
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)

            if self._server is not None:
                try:
                    await asyncio.wait_for(self._server.wait_closed(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass

            self._evict_all()
            self._cleanup_socket()

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._client_tasks.add(task)
        self._client_writers.add(writer)
        try:
            while not self._shutdown_event.is_set():
                try:
                    raw_line = await reader.readline()
                except ValueError as exc:
                    # Frame exceeded MAX_FRAME_BYTES
                    resp = _make_error_response(
                        None,
                        ERR_INVALID_REQUEST,
                        f"Request frame exceeds maximum size ({MAX_FRAME_BYTES} bytes): {exc}",
                    )
                    await self._write_response(writer, resp)
                    break

                if not raw_line:
                    break

                stripped = raw_line.strip()
                if not stripped:
                    continue

                response, should_shutdown = await self._process_raw_request(stripped)
                if response is not None:
                    await self._write_response(writer, response)

                if should_shutdown:
                    self.request_shutdown()
                    break
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
            pass
        finally:
            self._client_writers.discard(writer)
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass
            if task is not None:
                self._client_tasks.discard(task)

    @staticmethod
    async def _write_response(
        writer: asyncio.StreamWriter,
        payload: dict[str, Any],
    ) -> None:
        encoded = (json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n").encode(
            "utf-8"
        )
        writer.write(encoded)
        await writer.drain()

    async def _process_raw_request(
        self,
        raw_bytes: bytes,
    ) -> tuple[dict[str, Any] | None, bool]:
        self._active_requests += 1
        self._touch_activity()
        try:
            try:
                text = raw_bytes.decode("utf-8")
                obj = json.loads(text)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return _make_error_response(None, ERR_PARSE, f"Parse error: {exc}"), False

            if not isinstance(obj, dict):
                return (
                    _make_error_response(
                        None,
                        ERR_INVALID_REQUEST,
                        "Invalid Request: JSON-RPC payload must be a JSON object",
                    ),
                    False,
                )

            has_id = "id" in obj
            req_id = obj.get("id")
            if has_id and req_id is not None and not isinstance(req_id, (str, int)):
                return (
                    _make_error_response(
                        None,
                        ERR_INVALID_REQUEST,
                        "Invalid Request: `id` must be a string, integer, or null",
                    ),
                    False,
                )
            if isinstance(req_id, bool):
                return (
                    _make_error_response(
                        None,
                        ERR_INVALID_REQUEST,
                        "Invalid Request: `id` must not be a boolean",
                    ),
                    False,
                )

            if obj.get("jsonrpc") != "2.0":
                return (
                    _make_error_response(
                        req_id if has_id else None,
                        ERR_INVALID_REQUEST,
                        'Invalid Request: `jsonrpc` must be "2.0"',
                    ),
                    False,
                )

            method = obj.get("method")
            if not isinstance(method, str) or not method:
                return (
                    _make_error_response(
                        req_id if has_id else None,
                        ERR_INVALID_REQUEST,
                        "Invalid Request: `method` must be a non-empty string",
                    ),
                    False,
                )

            raw_params = obj.get("params")
            if raw_params is None:
                params: dict[str, Any] = {}
            elif isinstance(raw_params, dict):
                params = raw_params
            else:
                return (
                    _make_error_response(
                        req_id if has_id else None,
                        InvalidParamsError("`params` must be a JSON object").code,
                        "Invalid params: `params` must be a JSON object",
                    ),
                    False,
                )

            try:
                result, should_shutdown = await self._dispatch(method, params)
            except SidecarRpcError as exc:
                if not has_id:
                    return None, False
                return (
                    _make_error_response(req_id, exc.code, exc.message, exc.data),
                    False,
                )
            except Exception as exc:
                logger.exception("Unhandled error in RPC method %s", method)
                if not has_id:
                    return None, False
                return (
                    _make_error_response(
                        req_id,
                        ERR_INTERNAL,
                        f"Internal error in `{method}`: {exc}",
                        {"kind": "internal_error", "method": method},
                    ),
                    False,
                )

            if not has_id:
                return None, should_shutdown
            return _make_success_response(req_id, result), should_shutdown
        finally:
            self._active_requests -= 1
            self._touch_activity()

    async def _dispatch(
        self,
        method: str,
        params: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        if method == "health":
            return (
                {
                    "status": "ok",
                    "pid": os.getpid(),
                    "idle_timeout_secs": self.idle_timeout_secs,
                    "capabilities": {
                        "mlx": is_mlx_available(),
                        "docling": is_docling_available(),
                        "crawl4ai": is_crawl4ai_available(),
                    },
                    "loaded_models": self.mlx_manager.loaded_models(),
                },
                False,
            )

        if method == "shutdown":
            return {"status": "shutting_down"}, True

        if method == "evict_models":
            evicted = await asyncio.to_thread(self._evict_all)
            return {"evicted": evicted}, False

        if method == "embed":
            model = params.get("model")
            texts = params.get("texts")
            dimensions = params.get("dimensions", None)
            is_query = _parse_bool_param(params, "is_query", default=False)
            allow_nc = _parse_bool_param(params, "allow_non_commercial", default=False)
            result = await asyncio.to_thread(
                self.mlx_manager.embed,
                model=model,
                texts=texts,
                dimensions=dimensions,
                is_query=is_query,
                allow_non_commercial=allow_nc,
            )
            return result, False

        if method == "rerank":
            model = params.get("model")
            query = params.get("query")
            documents = params.get("documents")
            top_n = params.get("top_n", None)
            allow_nc = _parse_bool_param(params, "allow_non_commercial", default=False)
            result = await asyncio.to_thread(
                self.mlx_manager.rerank,
                model=model,
                query=query,
                documents=documents,
                top_n=top_n,
                allow_non_commercial=allow_nc,
            )
            return result, False

        if method == "parse_document":
            path = params.get("path")
            raw_fmt = params.get("format")
            fmt = "auto" if raw_fmt is None else raw_fmt
            raw_engine = params.get("engine")
            engine = "docling" if raw_engine is None else raw_engine
            ocr = _parse_bool_param(params, "ocr", default=False)
            allow_nc = _parse_bool_param(params, "allow_non_commercial", default=False)
            from kb_sidecar.docling_etl import parse_document

            result = await asyncio.to_thread(
                parse_document,
                path=path,
                fmt=fmt,
                engine=engine,
                ocr=ocr,
                allow_non_commercial=allow_nc,
            )
            return result, False

        if method == "crawl_url":
            url = params.get("url")
            max_chars = params.get("max_chars", None)
            raw_engine = params.get("engine")
            engine = "crawl4ai" if raw_engine is None else raw_engine
            allow_nc = _parse_bool_param(params, "allow_non_commercial", default=False)
            req_allow_local = _parse_bool_param(
                params,
                "allow_localhost",
                default=self.allow_localhost,
            )
            from kb_sidecar.crawl_etl import crawl_url

            result = await crawl_url(
                url=url,
                max_chars=max_chars,
                engine=engine,
                allow_localhost=req_allow_local,
                allow_non_commercial=allow_nc,
            )
            return result, False

        raise SidecarRpcError(
            ERR_METHOD_NOT_FOUND,
            f"Method not found: '{method}'",
            data={"kind": "method_not_found", "method": method},
        )


def _parse_bool_param(
    params: dict[str, Any],
    key: str,
    *,
    default: bool,
) -> bool:
    if key not in params or params[key] is None:
        return default
    val = params[key]
    if not isinstance(val, bool):
        raise InvalidParamsError(f"`{key}` must be a boolean", field=key)
    return val


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kb-sidecar",
        description="Optional lazy-reaped Unix domain socket JSON-RPC 2.0 sidecar for second-brain-agy",
    )
    parser.add_argument(
        "--socket",
        type=Path,
        default=Path(".kb/sidecar.sock"),
        help="Path to the AF_UNIX socket (default: .kb/sidecar.sock)",
    )
    parser.add_argument(
        "--idle-timeout",
        type=int,
        default=120,
        help="Idle auto-reap timeout in seconds (0 disables auto-reap; default: 120)",
    )
    parser.add_argument(
        "--allow-localhost",
        action="store_true",
        default=_env_truthy("KB_SIDECAR_ALLOW_LOCALHOST"),
        help="Allow crawl_url requests targeting loopback addresses (127.0.0.1 / ::1 / localhost)",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("KB_SIDECAR_LOG_LEVEL", "WARNING"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity to stderr (default: WARNING)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stderr,
    )

    server = SidecarServer(
        socket_path=args.socket,
        idle_timeout_secs=args.idle_timeout,
        allow_localhost=args.allow_localhost,
    )
    try:
        asyncio.run(server.serve())
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        logger.error("kb-sidecar failed: %s", exc)
        print(f"kb-sidecar error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
