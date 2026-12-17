"""RAG pipeline：入库（切分→向量化→存储）与问答（检索→生成→引用溯源）。"""
from .chunking import split_text
from .embeddings import HashingTfidfEmbedder
from .llm import LLMClient
from .retrieval import hybrid_search
from .store import VectorStore

# 低于该相似度视为无相关内容，直接拒答，避免模型编造
REFUSAL_THRESHOLD = 0.56  # 混合检索重排分阈值，50题评测校准（应答≥0.574/拒答≤0.542）


class RagPipeline:
    def __init__(self, embedder=None, store=None, llm=None):
        self.embedder = embedder or HashingTfidfEmbedder()
        self.store = store or VectorStore()
        self.llm = llm or LLMClient()
        self._corpus: list[str] = []  # 保留原文块以便重建 IDF

    def ingest(self, text: str, source: str) -> int:
        """入库一篇文档，返回新增 chunk 数。"""
        chunks = split_text(text, source)
        self._corpus += [c.text for c in chunks]
        self.embedder.fit(self._corpus)
        # IDF 变化后全量重嵌，保证向量空间一致（骨架规模可接受）
        all_chunks = self.store.chunks + chunks
        vectors = self.embedder.embed([c.text for c in all_chunks])
        self.store = VectorStore()
        self.store.add(all_chunks, vectors)
        return len(chunks)

    def ask(self, question: str, top_k: int = 4) -> dict:
        qvec = self.embedder.embed([question])[0]
        ranked = hybrid_search(self.store.chunks, self.store.vectors,
                               qvec, question, top_k) if self.store.count() else []
        if not ranked or ranked[0][1] < REFUSAL_THRESHOLD:
            return {"answer": "知识库中没有找到相关内容，无法回答该问题。",
                    "citations": [], "refused": True}
        hits = [(c, s) for c, s, _ in ranked]
        answer = self.llm.chat(question, [c.text for c, _ in hits])
        citations = [{"ref": c.ref, "source": c.source, "chunk_id": c.chunk_id,
                      "score": round(s, 4), "snippet": c.text[:120]}
                     for c, s in hits]
        return {"answer": answer, "citations": citations, "refused": False}
