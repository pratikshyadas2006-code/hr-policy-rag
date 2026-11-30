"""Document loading and chunking for PDF, text/markdown and HTML files."""
from dataclasses import dataclass, asdict
from pathlib import Path
import re

from .config import CHUNK_MAX_CHARS


@dataclass
class Chunk:
    chunk_id: str
    source: str      # file name
    doc_title: str
    section: str
    text: str

    def to_dict(self):
        return asdict(self)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_html(path: Path) -> str:
    raw = _read_text(path)
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()
        # turn headings into the same "## " markers used by our text files
        for h in soup.find_all(["h1", "h2", "h3"]):
            h.string = ("# " if h.name == "h1" else "## ") + h.get_text(strip=True)
        return soup.get_text("\n")
    except ImportError:
        return re.sub(r"<[^>]+>", "\n", raw)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        pages.append(f"## Page {i}\n{page.extract_text() or ''}")
    return "\n".join(pages)


def load_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        return _read_text(path)
    if suffix in {".html", ".htm"}:
        return _read_html(path)
    if suffix == ".pdf":
        return _read_pdf(path)
    raise ValueError(f"Unsupported file type: {path.name}")


def chunk_text(text: str, source: str, max_chars: int = CHUNK_MAX_CHARS) -> list:
    """Split a document into section-aware chunks.

    Lines starting with '# ' give the document title and lines starting with '## ' start a new
    section. Each section is split further on paragraph breaks if it is longer than max_chars.
    Every chunk is prefixed with its title and section so the embedding keeps that context.
    """
    title, section, buffer, chunks = Path(source).stem, "General", [], []

    def flush():
        body = " ".join(" ".join(buffer).split())
        buffer.clear()
        if not body:
            return
        # split long bodies on sentence boundaries
        parts, current = [], ""
        for sentence in re.split(r"(?<=[.!?])\s+", body):
            if current and len(current) + len(sentence) + 1 > max_chars:
                parts.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            parts.append(current)
        for part in parts:
            idx = len(chunks) + 1
            chunks.append(Chunk(
                chunk_id=f"{Path(source).stem}#{idx}",
                source=source, doc_title=title, section=section,
                text=f"{title} | {section}. {part}",
            ))

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            flush()
            section = stripped[3:].strip()
        elif stripped.startswith("# "):
            flush()
            title = stripped[2:].strip()
        elif stripped:
            buffer.append(stripped)
    flush()
    return chunks


def ingest_directory(directory: Path) -> list:
    directory = Path(directory)
    files = sorted(p for p in directory.iterdir()
                   if p.suffix.lower() in {".txt", ".md", ".html", ".htm", ".pdf"})
    if not files:
        raise FileNotFoundError(f"No supported documents found in {directory}")
    all_chunks = []
    for path in files:
        try:
            all_chunks.extend(chunk_text(load_document(path), path.name))
        except Exception as exc:  # keep going if one file is broken
            print(f"[warn] skipped {path.name}: {exc}")
    return all_chunks
