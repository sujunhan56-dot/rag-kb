"""向量存储：numpy 余弦检索 + JSON 持久化（骨架实现）。

接口与 chromadb 对齐（add / query / count），后续可平滑替换为 chromadb，
上层 pipeline 不用改。"""
import json
from pathlib import Path

import numpy as np

from .chunking import Chunk


class VectorStore:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])

    def query(self, qvec: np.ndarray, top_k: int = 4) -> list[tuple[Chunk, float]]:
        if self.vectors is None or not self.chunks:
            return []
        scores = self.vectors @ qvec  # 已归一化，点积即余弦
        idx = np.argsort(-scores)[:top_k]
        return [(self.chunks[i], float(scores[i])) for i in idx]

    def count(self) -> int:
        return len(self.chunks)

    def save(self, path: str | Path) -> None:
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
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        store = cls()
        store.chunks = [Chunk(**c) for c in data["chunks"]]
        store.vectors = np.array(data["vectors"], dtype=np.float32) if data["vectors"] else None
        return store
