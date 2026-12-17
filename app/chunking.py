"""文档切分：按段落聚合 + 滑动窗口重叠，保留来源元数据。"""
from dataclasses import dataclass, field
import re


@dataclass
class Chunk:
    text: str
    source: str          # 文档名
    chunk_id: int        # 文档内序号
    metadata: dict = field(default_factory=dict)

    @property
    def ref(self) -> str:
        return f"{self.source}#{self.chunk_id}"


def split_text(text: str, source: str, chunk_size: int = 300, overlap: int = 80) -> list[Chunk]:
    """先按段落切，段落过长再按句子/窗口切；相邻块保留 overlap 字符重叠。"""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    buf = ""
    for p in paragraphs:
        if len(buf) + len(p) + 1 <= chunk_size:
            buf = f"{buf}\n{p}" if buf else p
        else:
            if buf:
                pieces.append(buf)
            if len(p) <= chunk_size:
                buf = p
            else:  # 长段落滑动窗口
                step = max(1, chunk_size - overlap)
                for i in range(0, len(p), step):
                    pieces.append(p[i:i + chunk_size])
                buf = ""
    if buf:
        pieces.append(buf)
    # 给相邻块加尾部重叠上下文
    chunks = []
    for i, piece in enumerate(pieces):
        prefix = pieces[i - 1][-overlap:] if i > 0 and overlap else ""
        chunks.append(Chunk(text=(prefix + piece) if prefix else piece,
                            source=source, chunk_id=i))
    return chunks
