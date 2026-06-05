from dataclasses import dataclass, field
import re


@dataclass
class Chunk:
    text: str
    heading_path: str
    token_count: int
    metadata: dict = field(default_factory=dict)


class MarkdownAwareChunker:
    def __init__(self, target_chars: int = 900, overlap_chars: int = 120):
        self.target_chars = target_chars
        self.overlap_chars = overlap_chars

    def chunk(self, text: str, base_metadata: dict | None = None) -> list[Chunk]:
        sections = self._split_sections(text)
        chunks: list[Chunk] = []
        for heading, body in sections:
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
            buf = ""
            for para in paragraphs:
                if len(buf) + len(para) + 2 <= self.target_chars:
                    buf = (buf + "\n\n" + para).strip()
                else:
                    if buf:
                        chunks.append(self._make_chunk(buf, heading, base_metadata))
                    overlap = buf[-self.overlap_chars:] if self.overlap_chars and buf else ""
                    buf = (overlap + "\n\n" + para).strip()
                    while len(buf) > self.target_chars * 1.4:
                        cut = self._safe_cut(buf, self.target_chars)
                        chunks.append(self._make_chunk(buf[:cut], heading, base_metadata))
                        buf = (buf[max(0, cut - self.overlap_chars):]).strip()
            if buf:
                chunks.append(self._make_chunk(buf, heading, base_metadata))
        return chunks

    def _split_sections(self, text: str) -> list[tuple[str, str]]:
        lines = text.replace("\r\n", "\n").split("\n")
        path: list[str] = []
        current_heading = ""
        current_lines: list[str] = []
        sections: list[tuple[str, str]] = []
        for line in lines:
            m = re.match(r"^(#{1,6})\s+(.+)$", line.strip())
            if m:
                if current_lines:
                    sections.append((current_heading or "正文", "\n".join(current_lines).strip()))
                    current_lines = []
                level = len(m.group(1))
                title = m.group(2).strip()
                path = path[:level - 1] + [title]
                current_heading = " / ".join(path)
            else:
                current_lines.append(line)
        if current_lines:
            sections.append((current_heading or "正文", "\n".join(current_lines).strip()))
        return [(h, b) for h, b in sections if b]

    def _make_chunk(self, text: str, heading_path: str, base_metadata: dict | None) -> Chunk:
        metadata = dict(base_metadata or {})
        metadata["char_count"] = len(text)
        metadata["chunk_strategy"] = "markdown_heading_overlap"
        return Chunk(text=text.strip(), heading_path=heading_path, token_count=self._count_tokens(text), metadata=metadata)

    def _count_tokens(self, text: str) -> int:
        zh = len(re.findall(r"[\u4e00-\u9fff]", text))
        words = len(re.findall(r"[A-Za-z0-9_]+", text))
        return zh + words

    def _safe_cut(self, text: str, target: int) -> int:
        candidates = [text.rfind("。", 0, target), text.rfind("\n", 0, target), text.rfind(".", 0, target)]
        cut = max(candidates)
        return cut + 1 if cut > target * 0.5 else target
