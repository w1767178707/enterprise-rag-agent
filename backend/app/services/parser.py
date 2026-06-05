from pathlib import Path
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader


class DocumentParser:
    def parse_path(self, path: str) -> str:
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix in {".txt", ".md"}:
            return p.read_text(encoding="utf-8", errors="ignore")
        if suffix in {".html", ".htm"}:
            soup = BeautifulSoup(p.read_text(encoding="utf-8", errors="ignore"), "html.parser")
            return soup.get_text("\n")
        if suffix == ".pdf":
            reader = PdfReader(str(p))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        if suffix == ".docx":
            doc = DocxDocument(str(p))
            return "\n".join(para.text for para in doc.paragraphs)
        return p.read_text(encoding="utf-8", errors="ignore")
