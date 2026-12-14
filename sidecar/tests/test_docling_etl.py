"""Real MIT Docling PDF and DOCX parsing tests over the Unix domain socket."""

from __future__ import annotations

from pathlib import Path

from conftest import rpc_request
from docx import Document as DocxDocument
from fpdf import FPDF

from kb_sidecar.errors import ERR_ETL_FAILURE, ERR_INVALID_PARAMS


def _build_sample_pdf(dest: Path) -> Path:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 12, "ADR-042: LanceDB Storage Cutover", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        6,
        "Second Brain v2 adopts Embedded LanceDB with IVF_RQ quantization paired with a "
        "slim SQLite WAL catalog and a standalone non-cascading lance_outbox table.",
    )
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Storage Engine Comparison", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "", 10)
    with pdf.table() as table:
        for row_data in [
            ("Engine", "Quantization", "Latency"),
            ("LanceDB", "IVF_RQ", "15ms"),
            ("SQLite", "BruteForce", "450ms"),
        ]:
            row = table.row()
            for cell in row_data:
                row.cell(cell)

    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Operational Invariants", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(
        0,
        6,
        "All reader handles invoke checkout_latest after outbox reconciliation and idle "
        "compaction keeps a minimum retention window of 600 seconds.",
    )

    pdf.output(str(dest))
    return dest


def _build_sample_docx(dest: Path) -> Path:
    doc = DocxDocument()
    doc.add_heading("RFC-019: Union-Free MCP Schemas", level=1)
    doc.add_paragraph(
        "All rmcp tool definitions must flatten nullable properties so emitted JSON schemas "
        "contain zero anyOf, oneOf, or allOf union keywords."
    )
    doc.add_heading("Validation Matrix", level=2)
    table = doc.add_table(rows=3, cols=2)
    rows = [
        ("Keyword", "Allowed"),
        ("anyOf", "Forbidden"),
        ("type", "Required"),
    ]
    for idx, (col_a, col_b) in enumerate(rows):
        table.cell(idx, 0).text = col_a
        table.cell(idx, 1).text = col_b
    doc.save(str(dest))
    return dest


def test_parse_real_pdf_with_docling_over_unix_socket(
    sidecar_socket: Path,
    tmp_path: Path,
) -> None:
    pdf_path = _build_sample_pdf(tmp_path / "adr042.pdf")

    resp = rpc_request(
        sidecar_socket,
        "parse_document",
        {"path": str(pdf_path), "format": "pdf"},
        req_id=101,
        timeout=120.0,
    )
    assert "error" not in resp, f"Unexpected RPC error: {resp}"
    res = resp["result"]

    assert res["engine"] == "docling"
    assert res["page_count"] == 1
    assert res["title"] is not None
    assert "ADR-042" in res["title"]

    md = res["markdown"]
    assert "ADR-042" in md
    assert "LanceDB" in md
    assert "IVF" in md and "RQ" in md
    assert "Storage Engine Comparison" in md
    assert "Operational Invariants" in md
    assert "600 seconds" in md
    # Verify Markdown pipe table preservation
    assert "|" in md
    assert "15ms" in md
    assert "450ms" in md

    meta = res["metadata"]
    assert meta["format"] == "pdf"
    assert meta["table_count"] >= 1
    assert meta["heading_count"] >= 2
    assert meta["char_count"] == len(md)


def test_parse_real_docx_with_docling_over_unix_socket(
    sidecar_socket: Path,
    tmp_path: Path,
) -> None:
    docx_path = _build_sample_docx(tmp_path / "rfc019.docx")

    resp = rpc_request(
        sidecar_socket,
        "parse_document",
        {"path": str(docx_path), "format": "auto"},
        req_id=102,
        timeout=60.0,
    )
    assert "error" not in resp, f"Unexpected RPC error: {resp}"
    res = resp["result"]

    assert res["engine"] == "docling"
    assert res["title"] is not None
    assert "RFC-019" in res["title"]

    md = res["markdown"]
    assert "Union-Free MCP Schemas" in md
    assert "Validation Matrix" in md
    assert "anyOf" in md
    assert "Forbidden" in md
    assert "|" in md
    assert res["metadata"]["format"] == "docx"
    assert res["metadata"]["table_count"] >= 1


def test_parse_document_errors(sidecar_socket: Path, tmp_path: Path) -> None:
    missing_resp = rpc_request(
        sidecar_socket,
        "parse_document",
        {"path": str(tmp_path / "missing.pdf"), "format": "auto"},
        req_id=103,
    )
    assert missing_resp["error"]["code"] == ERR_ETL_FAILURE

    bad_fmt_resp = rpc_request(
        sidecar_socket,
        "parse_document",
        {"path": str(tmp_path / "notes.xyz"), "format": "auto"},
        req_id=104,
    )
    assert bad_fmt_resp["error"]["code"] == ERR_INVALID_PARAMS
