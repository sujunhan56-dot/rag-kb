"""文档切分：按段落聚合 + 滑动窗口重叠，保留来源元数据。"""
from dataclasses import dataclass, field
import re


@dataclass
class Chunk:
    """一个可检索的文本块。

    Attributes:
        text: 块正文（可能带上一块尾部的重叠上下文，见 split_text）。
        source: 来源文档名，问答引用溯源时原样返回。
        chunk_id: 文档内序号（从 0 起），与 source 拼成唯一引用 ref。
        metadata: 预留的扩展元数据，持久化时一并保存。
    """
    text: str
    source: str          # 文档名
    chunk_id: int        # 文档内序号
    metadata: dict = field(default_factory=dict)

    @property
    def ref(self) -> str:
        """引用标识，如 ``sample_电力基础.md#0``，用于答案溯源定位。"""
        return f"{self.source}#{self.chunk_id}"


def split_text(text: str, source: str, chunk_size: int = 300, overlap: int = 80) -> list[Chunk]:
    """把一篇文档切成 Chunk 列表。

    策略：先按空行分段，短段落聚合到 chunk_size 以内；单个段落超过
    chunk_size 时用步长 chunk_size-overlap 的滑动窗口硬切。最后给每个
    非首块拼上上一块尾部 overlap 个字符，避免关键句恰好落在块边界被
    截断、检索时两边都不完整。

    Args:
        text: 文档全文。
        source: 文档名，写入每个 Chunk.source。
        chunk_size: 单块目标最大字符数（拼重叠前缀后可略超）。
        overlap: 相邻块重叠字符数，0 表示不重叠。

    Returns:
        按原文顺序排列的 Chunk 列表，chunk_id 从 0 递增；空文本返回 []。
    """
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
