"""Apache-2.0 Crawl4AI web URL ETL adapter with SSRF protection.

Design invariants:
- Pure lazy imports: never imports `crawl4ai` or `aiohttp` at module import time.
- Uses Crawl4AI's `AsyncWebCrawler` + `AsyncHTTPCrawlerStrategy` with lxml content pruning
  to strip nav/footer/header boilerplate and return clean `fit_markdown` / `markdown`
  without requiring a heavy Chromium browser download.
- Strict SSRF guard:
  - Always blocks non-HTTP(S) schemes (`file://`, `ftp://`, `raw://`, `data:`, etc.).
  - Always blocks cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`,
    link-local `169.254.0.0/16` & `fe80::/10`, `fd00:ec2::254`), unspecified/multicast/
    reserved IPs, and RFC1918/ULA private LAN addresses.
  - Blocks loopback (`127.0.0.0/8`, `::1`, `localhost`) by default unless explicitly
    permitted via `allow_localhost=True` (e.g., for local integration tests).
  - Validates every HTTP redirect hop against the same SSRF guard before following.
"""

from __future__ import annotations

import asyncio
import importlib.util
import ipaddress
import os
import re
import socket
from typing import Any
from urllib.parse import urljoin, urlsplit

from kb_sidecar.errors import (
    CapabilityUnavailableError,
    EtlError,
    InvalidParamsError,
    SecurityBlockedError,
)
from kb_sidecar.policy import validate_license

_ALLOWED_SCHEMES = {"http", "https"}
_BLOCKED_HOSTNAMES = {
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "instance-data",
    "instance-data.ec2.internal",
}
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_AWS_IPV6_METADATA = ipaddress.ip_address("fd00:ec2::254")
_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_MAX_REDIRECTS = 5
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_REDIRECT_STATUS_RE = re.compile(r"\b(301|302|303|307|308)\b")


def is_crawl4ai_available() -> bool:
    """Return True if Crawl4AI is installed without importing it."""
    return importlib.util.find_spec("crawl4ai") is not None


def _check_ip_allowed(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    raw_url: str,
    allow_localhost: bool,
) -> None:
    # Unwrap IPv4-mapped IPv6 addresses (e.g., ::ffff:169.254.169.254 or ::ffff:127.0.0.1)
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    if ip_obj == _AWS_IPV6_METADATA or ip_obj.is_link_local:
        raise SecurityBlockedError(
            raw_url,
            f"Access to link-local / cloud metadata address ({ip_obj}) is forbidden",
        )
    if ip_obj.is_unspecified or ip_obj.is_multicast or ip_obj.is_reserved:
        raise SecurityBlockedError(
            raw_url,
            f"Access to non-routable IP address ({ip_obj}) is forbidden",
        )
    if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in _CGNAT_NET:
        raise SecurityBlockedError(
            raw_url,
            f"Access to shared/CGNAT address ({ip_obj}) is forbidden",
        )
    if ip_obj.is_loopback:
        if not allow_localhost:
            raise SecurityBlockedError(
                raw_url,
                f"Access to loopback address ({ip_obj}) is blocked by default; "
                "pass allow_localhost=true or start sidecar with --allow-localhost",
            )
        return
    if ip_obj.is_private:
        raise SecurityBlockedError(
            raw_url,
            f"Access to private network address ({ip_obj}) is forbidden",
        )


def _resolve_and_validate_url_sync(url: str, *, allow_localhost: bool) -> str:
    if not isinstance(url, str) or not url.strip():
        raise InvalidParamsError("`url` must be a non-empty string", field="url")

    cleaned = url.strip()
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise SecurityBlockedError(
            cleaned,
            f"Disallowed URL scheme '{parsed.scheme or '<empty>'}'; only http and https are allowed",
        )

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise InvalidParamsError("`url` must include a valid hostname", field="url")

    if hostname in _BLOCKED_HOSTNAMES:
        raise SecurityBlockedError(
            cleaned,
            f"Access to metadata hostname '{hostname}' is forbidden",
        )

    port = parsed.port or (443 if scheme == "https" else 80)

    # First check direct IP literals (also catches bracketed IPv6).
    try:
        literal_ip = ipaddress.ip_address(hostname)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        _check_ip_allowed(literal_ip, raw_url=cleaned, allow_localhost=allow_localhost)
        return cleaned

    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise EtlError(
            "crawl4ai",
            f"Failed to resolve hostname '{hostname}': {exc}",
            target=cleaned,
        ) from exc

    if not addr_infos:
        raise EtlError(
            "crawl4ai",
            f"No IP addresses resolved for hostname '{hostname}'",
            target=cleaned,
        )

    seen_ips: set[str] = set()
    for info in addr_infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = str(sockaddr[0])
        if ip_str in seen_ips:
            continue
        seen_ips.add(ip_str)
        # Strip IPv6 zone ID if present (e.g., fe80::1%en0)
        ip_clean = ip_str.split("%", 1)[0]
        ip_obj = ipaddress.ip_address(ip_clean)
        _check_ip_allowed(ip_obj, raw_url=cleaned, allow_localhost=allow_localhost)

    return cleaned


async def validate_crawl_url(url: str, *, allow_localhost: bool = False) -> str:
    """Validate URL scheme, hostname, and resolved IP addresses against SSRF rules."""
    return await asyncio.to_thread(
        _resolve_and_validate_url_sync,
        url,
        allow_localhost=allow_localhost,
    )


async def _probe_redirect_location(url: str) -> tuple[int, str | None]:
    """Inspect a 3xx redirect response without following it."""
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=10, connect=5)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async with session.get(url, allow_redirects=False) as resp:
            location = resp.headers.get("Location")
            return resp.status, location


def _extract_markdown_text(result: Any) -> str:
    md_obj = getattr(result, "markdown", None)
    if md_obj is None:
        return ""
    if isinstance(md_obj, str):
        return md_obj.strip()
    fit_md = getattr(md_obj, "fit_markdown", None)
    if isinstance(fit_md, str) and fit_md.strip():
        return fit_md.strip()
    raw_md = getattr(md_obj, "raw_markdown", None)
    if isinstance(raw_md, str) and raw_md.strip():
        return raw_md.strip()
    return str(md_obj).strip()


def _extract_title(result: Any, markdown: str) -> str | None:
    meta = getattr(result, "metadata", None)
    if isinstance(meta, dict):
        raw_title = meta.get("title")
        if isinstance(raw_title, str) and raw_title.strip():
            return raw_title.strip()
    for line in markdown.splitlines():
        m = _HEADING_RE.match(line.strip())
        if m:
            return m.group(2).strip()
    return None


async def crawl_url(
    *,
    url: str,
    max_chars: int | None = None,
    engine: str = "crawl4ai",
    allow_localhost: bool = False,
    allow_non_commercial: bool = False,
) -> dict[str, Any]:
    """Fetch a web URL via Apache-2.0 Crawl4AI and return clean Markdown."""
    if not isinstance(url, str) or not url.strip():
        raise InvalidParamsError("`url` must be a non-empty string", field="url")
    if max_chars is not None:
        if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars <= 0:
            raise InvalidParamsError(
                "`max_chars` must be a positive integer or null",
                field="max_chars",
            )
    if not isinstance(engine, str) or not engine.strip():
        raise InvalidParamsError("`engine` must be a non-empty string", field="engine")

    engine_norm = engine.strip().lower()
    validate_license(engine_norm, allow_non_commercial=allow_non_commercial)
    if engine_norm != "crawl4ai":
        raise InvalidParamsError(
            f"Unsupported web ETL engine '{engine}'. Only 'crawl4ai' is supported.",
            field="engine",
        )

    validated_url = await validate_crawl_url(url, allow_localhost=allow_localhost)

    if not is_crawl4ai_available():
        raise CapabilityUnavailableError(
            "crawl4ai",
            "Install ETL support with `uv sync --extra etl`.",
        )

    # Suppress promotional cloud banner before importing crawl4ai.
    os.environ.setdefault("CRAWL4AI_NO_CLOUD_NOTICE", "1")

    from crawl4ai import AsyncWebCrawler, CacheMode, CrawlerRunConfig, HTTPCrawlerConfig
    from crawl4ai.async_crawler_strategy import AsyncHTTPCrawlerStrategy
    from crawl4ai.async_logger import AsyncLogger
    from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

    try:
        from crawl4ai.content_filter_strategy import (
            PruningContentFilterLXML as ContentFilterCls,
        )
    except ImportError:
        from crawl4ai.content_filter_strategy import (  # type: ignore[no-redef]
            PruningContentFilter as ContentFilterCls,
        )

    quiet_logger = AsyncLogger(verbose=False)
    http_cfg = HTTPCrawlerConfig(follow_redirects=False)
    strategy = AsyncHTTPCrawlerStrategy(browser_config=http_cfg, logger=quiet_logger)
    md_generator = DefaultMarkdownGenerator(
        content_filter=ContentFilterCls(threshold=0.35, threshold_type="fixed")
    )
    run_cfg = CrawlerRunConfig(
        cache_mode=CacheMode.BYPASS,
        markdown_generator=md_generator,
        excluded_tags=["nav", "footer", "header", "aside", "script", "style", "noscript"],
        verbose=False,
    )

    current_url = validated_url
    redirects_followed = 0
    crawl_result: Any = None

    try:
        async with AsyncWebCrawler(crawler_strategy=strategy, logger=quiet_logger) as crawler:
            while True:
                crawl_result = await crawler.arun(url=current_url, config=run_cfg)
                if getattr(crawl_result, "success", False):
                    break

                err_msg = str(getattr(crawl_result, "error_message", "") or "")
                # If Crawl4AI stopped on a 3xx redirect (because follow_redirects=False),
                # inspect the Location header and validate it through our SSRF guard.
                if _REDIRECT_STATUS_RE.search(err_msg) and redirects_followed < _MAX_REDIRECTS:
                    status_code, location = await _probe_redirect_location(current_url)
                    if status_code in _REDIRECT_STATUSES and location:
                        next_url = urljoin(current_url, location)
                        current_url = await validate_crawl_url(
                            next_url,
                            allow_localhost=allow_localhost,
                        )
                        redirects_followed += 1
                        continue

                raise EtlError(
                    "crawl4ai",
                    f"Crawl4AI failed to fetch '{current_url}': {err_msg or 'unknown error'}",
                    target=current_url,
                )
    except (SecurityBlockedError, EtlError, InvalidParamsError, CapabilityUnavailableError):
        raise
    except Exception as exc:
        raise EtlError(
            "crawl4ai",
            f"Crawl4AI error while fetching '{current_url}': {exc}",
            target=current_url,
        ) from exc

    markdown = _extract_markdown_text(crawl_result)
    truncated = False
    if max_chars is not None and len(markdown) > max_chars:
        markdown = markdown[:max_chars].rstrip()
        truncated = True

    title = _extract_title(crawl_result, markdown)
    status_code = getattr(crawl_result, "status_code", None)

    return {
        "markdown": markdown,
        "title": title,
        "url": current_url,
        "engine": "crawl4ai",
        "metadata": {
            "requested_url": validated_url,
            "final_url": current_url,
            "status_code": status_code,
            "redirects_followed": redirects_followed,
            "char_count": len(markdown),
            "truncated": truncated,
            "trust_tier": "untrusted_external",
        },
    }
