"""向量存储：numpy 余弦检索 + JSON 持久化（骨架实现）。

接口与 chromadb 对齐（add / query / count），后续可平滑替换为 chromadb，
上层 pipeline 不用改。"""
import json
from pathlib import Path

import numpy as np

from .chunking import Chunk


class VectorStore:
    """内存向量库：chunks 与 vectors 行一一对应。

    骨架规模下全量点积足够快；接口（add/query/count/save/load）刻意
    对齐 chromadb 风格，换真向量库时只改本文件。
    """

    def __init__(self):
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """追加 chunk 及其向量；vectors 行数须与 chunks 等长且已归一化。"""
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])

    def query(self, qvec: np.ndarray, top_k: int = 4) -> list[tuple[Chunk, float]]:
        """纯向量余弦检索，返回按相似度降序的 (chunk, 分数) 列表。

        注：问答主链路走 retrieval.hybrid_search，本方法供基线对比/调试。
        """
        if self.vectors is None or not self.chunks:
            return []
        scores = self.vectors @ qvec  # 已归一化，点积即余弦
        idx = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in idx]

    def count(self) -> int:
        """库内 chunk 总数，0 表示空库。"""
        return len(self.chunks)

    def save(self, path: str | Path) -> None:
        """把 chunk 元数据与向量矩阵写成单个 JSON（父目录自动创建）。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "chunks": [{"text": c.text, "source": c.source, "chunk_id": c.chunk_id,
                        "metadata": c.metadata} for c in self.chunks],
            "vectors": self.vectors.tolist() if self.vectors is not None else [],
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "VectorStore":
        """从 save 写出的 JSON 还原 VectorStore（向量恢复为 float32）。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls()
        store.chunks = [Chunk(**c) for c in data["chunks"]]
        store.vectors = np.array(data["vectors"], dtype=np.float32) if data["vectors"] else None
        return store
