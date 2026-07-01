import csv
import io
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

OCR_MIN_TEXT_CHARS = 300


def _configure_tesseract() -> None:
    """Set pytesseract.tesseract_cmd from TESSERACT_CMD env var if set."""
    cmd = os.getenv("TESSERACT_CMD")
    if not cmd:
        return
    try:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = cmd
    except ImportError:
        pass


@dataclass
class ParsedDocument:
    filename: str
    title: str
    text: str
    source_path: str
    file_size: int | None = None
    modified_at: str | None = None
    parsed_at: str = ""
    parser: str = ""
    status: str = "parsed"
    error: str | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class ParserSpec:
    extension: str
    parser: Callable[[Path], ParsedDocument]
    binary: bool = False
    description: str = ""


def _parse_txt(path: Path) -> ParsedDocument:
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _make_doc(path, text, "txt")


def _parse_md(path: Path) -> ParsedDocument:
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _make_doc(path, text, "md")


def _parse_pdf(path: Path) -> ParsedDocument:
    import io

    import fitz
    from PIL import Image

    content = path.read_bytes()
    doc = fitz.open(stream=content, filetype="pdf")

    ocr_pages = 0
    page_texts = []
    _configure_tesseract()
    for page in doc:
        page_text = page.get_text()
        if len(page_text.strip()) < OCR_MIN_TEXT_CHARS:
            try:
                import pytesseract
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                page_text = pytesseract.image_to_string(image, lang="rus+eng")
                ocr_pages += 1
            except ImportError:
                logger.warning("OCR unavailable for page %d: pytesseract not installed", page.number + 1)
            except OSError:
                logger.warning("OCR unavailable for page %d: Tesseract not found", page.number + 1)
            except Exception:
                logger.warning("OCR failed for page %d — using extracted text", page.number + 1)
        page_texts.append(page_text)

    doc.close()

    total_pages = len(page_texts)
    ocr_used = ocr_pages > 0
    if ocr_pages == 0:
        text_source = "pdf_text"
    elif ocr_pages == total_pages:
        text_source = "ocr"
    else:
        text_source = "mixed"

    text = "\n\n".join(page_texts)
    doc_result = _make_doc(path, text, "pdf")
    doc_result.extra = {
        "ocr_used": ocr_used,
        "ocr_pages": ocr_pages,
        "text_source": text_source,
    }
    return doc_result


def _parse_docx(path: Path) -> ParsedDocument:
    from docx import Document

    doc = Document(path)
    paras = [p.text for p in doc.paragraphs]
    text = "\n\n".join(paras)
    return _make_doc(path, text, "docx")


def _parse_csv(path: Path) -> ParsedDocument:
    text = path.read_text("utf-8-sig")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    reader = csv.reader(io.StringIO(text))
    for row in reader:
        lines.append(" | ".join(row))
    output = "\n".join(lines)
    return _make_doc(path, output, "csv")


def _parse_xlsx(path: Path) -> ParsedDocument:
    import openpyxl

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    parts = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        parts.append(f"[{sheet_name}]")
        for row in ws.iter_rows(values_only=True):
            cells = [str(c) if c is not None else "" for c in row]
            joined = " | ".join(cells)
            if joined.strip():
                parts.append(joined)
    wb.close()
    text = "\n".join(parts)
    return _make_doc(path, text, "xlsx")


def _parse_image(path: Path) -> ParsedDocument:
    from PIL import Image

    _configure_tesseract()
    try:
        import pytesseract
        image = Image.open(path)
        text = pytesseract.image_to_string(image, lang="rus+eng")
    except ImportError:
        logger.error("OCR unavailable for %s: pytesseract not installed", path.name)
        st = path.stat() if path.exists() else None
        return ParsedDocument(
            filename=path.name,
            title=path.stem,
            text="",
            source_path=str(path),
            file_size=st.st_size if st else None,
            parser="image",
            status="parse_error",
            error="OCR недоступен: pytesseract не установлен",
        )
    except OSError:
        logger.error("OCR unavailable for %s: Tesseract not found", path.name)
        st = path.stat() if path.exists() else None
        return ParsedDocument(
            filename=path.name,
            title=path.stem,
            text="",
            source_path=str(path),
            file_size=st.st_size if st else None,
            parser="image",
            status="parse_error",
            error="OCR недоступен: Tesseract не найден",
        )
    except Exception as e:
        logger.error("Image OCR failed for %s: %s", path.name, e)
        st = path.stat() if path.exists() else None
        return ParsedDocument(
            filename=path.name,
            title=path.stem,
            text="",
            source_path=str(path),
            file_size=st.st_size if st else None,
            parser="image",
            status="parse_error",
            error=f"Ошибка OCR: {e}",
        )

    doc_result = _make_doc(path, text, "image")
    doc_result.extra = {
        "ocr_used": True,
        "ocr_pages": 1,
        "text_source": "ocr",
    }
    return doc_result


def _parse_html(path: Path) -> ParsedDocument:
    from bs4 import BeautifulSoup

    content = path.read_bytes()
    soup = BeautifulSoup(content, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "form", "button", "svg"]):
        tag.decompose()

    container = soup.find("main") or soup.find("article")
    if container:
        text = container.get_text(separator="\n", strip=True)
    else:
        text = soup.get_text(separator="\n", strip=True)

    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +", " ", text)

    title_tag = soup.find("title")
    page_title = title_tag.get_text(strip=True) if title_tag is not None else None
    return _make_doc(path, text.strip(), "html", title=page_title)


def _make_doc(path: Path, text: str, parser_name: str, title: str | None = None) -> ParsedDocument:
    st = path.stat()
    return ParsedDocument(
        filename=path.name,
        title=title or path.stem,
        text=text,
        source_path=str(path),
        file_size=st.st_size,
        modified_at=datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
        parsed_at=datetime.now(timezone.utc).isoformat(),
        parser=parser_name,
        status="parsed",
        error=None,
    )


DOCUMENT_PARSERS: dict[str, ParserSpec] = {
    ".txt": ParserSpec(".txt", _parse_txt, description="Plain text"),
    ".md": ParserSpec(".md", _parse_md, description="Markdown text"),
    ".pdf": ParserSpec(".pdf", _parse_pdf, binary=True, description="PDF via PyMuPDF"),
    ".docx": ParserSpec(".docx", _parse_docx, binary=True, description="DOCX via python-docx"),
    ".csv": ParserSpec(".csv", _parse_csv, description="CSV table text"),
    ".xlsx": ParserSpec(".xlsx", _parse_xlsx, binary=True, description="Excel workbook via openpyxl"),
    ".png": ParserSpec(".png", _parse_image, binary=True, description="PNG image OCR via Tesseract"),
    ".jpg": ParserSpec(".jpg", _parse_image, binary=True, description="JPEG image OCR via Tesseract"),
    ".jpeg": ParserSpec(".jpeg", _parse_image, binary=True, description="JPEG image OCR via Tesseract"),
    ".tif": ParserSpec(".tif", _parse_image, binary=True, description="TIFF image OCR via Tesseract"),
    ".tiff": ParserSpec(".tiff", _parse_image, binary=True, description="TIFF image OCR via Tesseract"),
    ".bmp": ParserSpec(".bmp", _parse_image, binary=True, description="BMP image OCR via Tesseract"),
    ".html": ParserSpec(".html", _parse_html, description="HTML document via BeautifulSoup"),
    ".htm": ParserSpec(".htm", _parse_html, description="HTML document via BeautifulSoup"),
}


def parse_file(path: Path) -> ParsedDocument:
    ext = path.suffix.lower()
    spec = DOCUMENT_PARSERS.get(ext)
    if spec is None:
        return ParsedDocument(
            filename=path.name,
            title=path.stem,
            text="",
            source_path=str(path),
            parser="",
            status="unsupported",
            error=f"Unsupported extension: {ext}",
        )
    try:
        doc = spec.parser(path)
    except Exception as e:
        logger.error("Parse error for %s: %s", path.name, e)
        st = path.stat() if path.exists() else None
        return ParsedDocument(
            filename=path.name,
            title=path.stem,
            text="",
            source_path=str(path),
            file_size=st.st_size if st else None,
            parser=spec.extension.lstrip("."),
            status="parse_error",
            error=str(e),
        )
    return doc


def normalize_document(doc: ParsedDocument) -> ParsedDocument:
    text = doc.text
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    text = text.strip()
    doc.text = text
    return doc
