"""MIT Docling ETL adapter for parsing PDF, DOCX, and PPTX into clean Markdown.

Design invariants:
- Pure lazy imports: never imports `docling` or `torch` at module import time.
- Disables remote services (`enable_remote_services=False`) for local-first privacy.
- Preserves headings and structured Markdown tables via Docling's DocumentConverter.
- Enforces the commercial-safe license guard before any parsing work.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import re
import threading
from pathlib import Path
from typing import Any

from kb_sidecar.errors import (
    CapabilityUnavailableError,
    EtlError,
    InvalidParamsError,
)
from kb_sidecar.policy import validate_license

_SUPPORTED_FORMATS = {"pdf", "docx", "pptx", "auto"}
_EXT_TO_FORMAT = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
}
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

_CONVERTER_LOCK = threading.Lock()
_CACHED_CONVERTERS: dict[bool, Any] = {}


def is_docling_available() -> bool:
    """Return True if Docling is installed without importing it."""
    return importlib.util.find_spec("docling") is not None


def clear_converter_cache() -> None:
    """Drop cached Docling converter instances and free memory."""
    with _CONVERTER_LOCK:
        _CACHED_CONVERTERS.clear()
    gc.collect()


def _get_converter(*, enable_ocr: bool = False) -> Any:
    with _CONVERTER_LOCK:
        cached = _CACHED_CONVERTERS.get(enable_ocr)
        if cached is not None:
            return cached

    # Suppress noisy HF progress bars on stderr/stdout inside the daemon.
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pdf_options = PdfPipelineOptions(
        do_ocr=enable_ocr,
        do_table_structure=True,
        enable_remote_services=False,
    )
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
        }
    )

    with _CONVERTER_LOCK:
        _CACHED_CONVERTERS[enable_ocr] = converter
    return converter


def _extract_title_and_headings(doc: Any, markdown: str) -> tuple[str | None, int]:
    """Extract document title (preferring first title/heading) and total heading count."""
    title: str | None = None
    heading_count = 0

    for line in markdown.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            heading_count += 1
            if title is None:
                title = match.group(2).strip()

    if title is None:
        texts = getattr(doc, "texts", None) or []
        for item in texts:
            label = str(getattr(item, "label", "")).lower()
            text = str(getattr(item, "text", "")).strip()
            if text and ("title" in label or "section_header" in label):
                title = text
                break

    return title, heading_count


def _resolve_format(file_path: Path, fmt: str) -> str:
    if not isinstance(fmt, str):
        raise InvalidParamsError("`format` must be a string", field="format")
    normalized = fmt.strip().lower()
    if normalized not in _SUPPORTED_FORMATS:
        raise InvalidParamsError(
            f"Unsupported format '{fmt}'. Expected one of: pdf, docx, pptx, auto",
            field="format",
        )
    if normalized == "auto":
        inferred = _EXT_TO_FORMAT.get(file_path.suffix.lower())
        if inferred is None:
            raise InvalidParamsError(
                f"Cannot infer document format from extension '{file_path.suffix}'. "
                "Supported extensions: .pdf, .docx, .pptx",
                field="format",
            )
        return inferred
    return normalized


def parse_document(
    *,
    path: str,
    fmt: str = "auto",
    engine: str = "docling",
    ocr: bool = False,
    allow_non_commercial: bool = False,
) -> dict[str, Any]:
    """Parse a local PDF, DOCX, or PPTX file into Markdown using MIT Docling."""
    if not isinstance(path, str) or not path.strip():
        raise InvalidParamsError("`path` must be a non-empty string", field="path")
    if not isinstance(engine, str) or not engine.strip():
        raise InvalidParamsError("`engine` must be a non-empty string", field="engine")
    if not isinstance(ocr, bool):
        raise InvalidParamsError("`ocr` must be a boolean", field="ocr")

    engine_norm = engine.strip().lower()
    validate_license(engine_norm, allow_non_commercial=allow_non_commercial)

    if engine_norm != "docling":
        raise InvalidParamsError(
            f"Unsupported document ETL engine '{engine}'. Only 'docling' is supported.",
            field="engine",
        )

    if not is_docling_available():
        raise CapabilityUnavailableError(
            "docling",
            "Install ETL support with `uv sync --extra etl`.",
        )

    file_path = Path(path).expanduser()
    resolved_format = _resolve_format(file_path, fmt)

    if not file_path.exists():
        raise EtlError("docling", f"Document does not exist: {file_path}", target=str(file_path))
    if not file_path.is_file():
        raise EtlError("docling", f"Path is not a regular file: {file_path}", target=str(file_path))

    resolved_path = file_path.resolve()

    try:
        converter = _get_converter(enable_ocr=ocr)
        conv_result = converter.convert(str(resolved_path))
        doc = conv_result.document
        markdown = doc.export_to_markdown().strip()
    except Exception as exc:
        raise EtlError(
            "docling",
            f"Docling failed to parse '{resolved_path.name}': {exc}",
            target=str(resolved_path),
        ) from exc

    title, heading_count = _extract_title_and_headings(doc, markdown)
    pages = getattr(doc, "pages", None)
    page_count = len(pages) if pages else None
    tables = getattr(doc, "tables", None)
    table_count = len(tables) if tables else 0

    return {
        "markdown": markdown,
        "title": title,
        "page_count": page_count,
        "engine": "docling",
        "metadata": {
            "source_path": str(resolved_path),
            "format": resolved_format,
            "char_count": len(markdown),
            "table_count": table_count,
            "heading_count": heading_count,
        },
    }
