"""RAG pipeline：入库（切分→向量化→存储）与问答（检索→生成→引用溯源）。"""
from .chunking import split_text
from .embeddings import HashingTfidfEmbedder
from .llm import LLMClient
from .retrieval import hybrid_search
from .store import VectorStore

# 低于该相似度视为无相关内容，直接拒答，避免模型编造
REFUSAL_THRESHOLD = 0.56  # 混合检索重排分阈值，50题评测校准（应答≥0.574/拒答≤0.542）


class RagPipeline:
    """入库与问答的编排层，三个组件均可注入替换（便于测试/换实现）。"""

    def __init__(self, embedder=None, store=None, llm=None):
        """默认组装本地 TF-IDF + 内存向量库 + LLMClient（无 Key 时抽取式）。"""
        self.embedder = embedder or HashingTfidfEmbedder()
        self.store = store or VectorStore()
        self.llm = llm or LLMClient()
        self._corpus: list[str] = []  # 保留原文块以便重建 IDF

    def ingest(self, text: str, source: str) -> int:
        """入库一篇文档，返回该文档本次切出的 chunk 数。

        同名 source 再次入库视为更新：旧 chunk 先移除再放入新切分结果，
        重复调用（如连点两次 /ingest/sample）不会产生重复 chunk 与重复
        引用 ref；其他 source 的 chunk 不受影响。空文本切不出 chunk 时
        直接返回 0 且不改动库内已有内容，避免误传空文档删掉旧版。
        """
        chunks = split_text(text, source)
        if not chunks:
            return 0
        kept = [c for c in self.store.chunks if c.source != source]
        all_chunks = kept + chunks
        self._corpus = [c.text for c in all_chunks]
        self.embedder.fit(self._corpus)
        # IDF 变化后全量重嵌，保证向量空间一致（骨架规模可接受）
        vectors = self.embedder.embed(self._corpus)
        self.store = VectorStore()
        self.store.add(all_chunks, vectors)
        return len(chunks)

    def ask(self, question: str, top_k: int = 4) -> dict:
        """回答一个问题。

        流程：问题向量化 → 混合检索 → 最高重排分低于 REFUSAL_THRESHOLD
        （或空库）直接拒答、不调用大模型 → 否则把命中片段交给 LLM 生成，
        并附 citations（ref/source/chunk_id/score/snippet）溯源。

        Returns:
            {"answer": str, "citations": list[dict], "refused": bool}；
            拒答时 citations 为空、refused 为 True。
        """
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
