"""核心模块冒烟测试：python -m tests.test_core（无需 pytest）"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.chunking import split_text
from app.embeddings import HashingTfidfEmbedder
from app.pipeline import RagPipeline
from app.store import VectorStore
from app.retrieval import BM25Index, hybrid_search, tokenize
import numpy as np


def test_chunking():
    text = "第一段内容。\n\n" + "长" * 1200 + "\n\n最后一段。"
    chunks = split_text(text, "doc.md", chunk_size=500, overlap=50)
    assert len(chunks) >= 3 and chunks[0].ref == "doc.md#0"
    print(f"chunking ok: {len(chunks)} chunks")


def test_embeddings():
    emb = HashingTfidfEmbedder(dim=512).fit(["电力负荷预测", "数据质量检查"])
    v = emb.embed(["负荷预测方法", "数据质量", "红烧肉做法"])
    assert v.shape == (3, 512)
    assert abs(np.linalg.norm(v[0]) - 1) < 1e-5
    assert float(v[0] @ emb.embed(["电力负荷预测"])[0]) > float(v[2] @ emb.embed(["电力负荷预测"])[0])
    print("embeddings ok")


def test_pipeline_and_refusal():
    p = RagPipeline()
    n = p.ingest("电力负荷预测用于电网调度，评价指标是 MAPE。\n\n数据质量检查关注完整性和准确性。", "kb.md")
    assert n >= 1
    r = p.ask("负荷预测的评价指标是什么？")
    assert not r["refused"] and r["citations"][0]["source"] == "kb.md", r
    r2 = p.ask("怎么做红烧肉？")
    assert r2["refused"], r2
    print(f"pipeline ok: hit score={r['citations'][0]['score']}, refusal ok")


def test_store_persistence(tmp="/tmp/rag_store_test.json"):
    p = RagPipeline()
    p.ingest("测试文档内容，用于持久化验证。", "t.md")
    p.store.save(tmp)
    loaded = VectorStore.load(tmp)
    assert loaded.count() == p.store.count()
    print("store persistence ok")


def test_hybrid_retrieval():
    assert tokenize("IV 值 PDO") == ["iv", "值", "pdo"]
    bm = BM25Index(["WOE 分箱与 IV 筛选", "负荷预测 MAPE 指标"])
    s = bm.scores("IV 用来做什么")
    assert s[0] > s[1]
    p = RagPipeline()
    p.ingest("信用评分卡用 WOE 分箱和 IV 筛选变量。\n\n电力负荷预测用 MAPE 评价。", "kb.md")
    qv = p.embedder.embed(["IV 筛选"])[0]
    r = hybrid_search(p.store.chunks, p.store.vectors, qv, "IV 筛选", 2)
    assert r and "IV" in r[0][0].text and r[0][2]["bm25"] > 0
    print("hybrid retrieval ok")


if __name__ == "__main__":
    test_chunking(); test_embeddings(); test_pipeline_and_refusal(); test_store_persistence(); test_hybrid_retrieval()
    print("ALL TESTS PASSED")
