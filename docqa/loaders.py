"""Turn files into (section path, text) blocks. Markdown, plain text, PDF and Word."""
from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".md", ".markdown", ".txt", ".pdf", ".docx"}


@dataclass
class Block:
    doc: str          # file name
    title: str        # document title
    section: str      # "Heading > Subheading"
    text: str
    page: int | None = None


def _markdown_blocks(name: str, text: str) -> list[Block]:
    title, stack, buf, out = Path(name).stem, [], [], []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            out.append(Block(name, title, " > ".join(stack[1:]) or title, body))
        buf.clear()

    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            flush()
            level, head = len(m.group(1)), m.group(2).strip()
            if level == 1:
                title = head
            stack[:] = stack[: level - 1] + [head]
        else:
            buf.append(line)
    flush()
    return out


def _pdf_blocks(path: Path) -> list[Block]:
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    title = (reader.metadata.title if reader.metadata and reader.metadata.title else path.stem)
    out = []
    for i, page in enumerate(reader.pages, 1):
        txt = page.extract_text() or ""
        # numbered headings like "2. Exclusions" start a section
        parts = re.split(r"\n(?=\d+\.\s+[A-Z][^\n]{0,60}\n)", "\n" + txt)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            first, _, rest = part.partition("\n")
            sec = first.strip() if re.match(r"\d+\.\s", first) else title
            out.append(Block(path.name, title, sec, (rest if sec != title else part).strip(), page=i))
    return out


def _docx_blocks(path: Path) -> list[Block]:
    import docx
    d = docx.Document(str(path))
    title, section, buf, out = path.stem, None, [], []

    def flush():
        if buf:
            out.append(Block(path.name, title, section or title, "\n".join(buf)))
            buf.clear()

    for p in d.paragraphs:
        style = (p.style.name or "").lower()
        if style == "title":
            title = p.text.strip()
        elif style.startswith("heading"):
            flush()
            section = p.text.strip()
        elif p.text.strip():
            bullet = "- " if "list" in style else ""
            buf.append(bullet + p.text.strip())
    flush()
    return out


def load_file(path: Path) -> list[Block]:
    ext = path.suffix.lower()
    if ext in {".md", ".markdown"}:
        return _markdown_blocks(path.name, path.read_text(encoding="utf-8"))
    if ext == ".txt":
        return [Block(path.name, path.stem, path.stem, path.read_text(encoding="utf-8"))]
    if ext == ".pdf":
        return _pdf_blocks(path)
    if ext == ".docx":
        return _docx_blocks(path)
    raise ValueError(f"Unsupported file type: {path.name}")


def load_dir(folder: str | Path) -> list[Block]:
    folder = Path(folder)
    blocks = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED:
            blocks.extend(load_file(p))
    return blocks
