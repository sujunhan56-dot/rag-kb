"""核心模块测试：python -m tests.test_core（无需 pytest；装了 pytest 也可直接跑）。

覆盖：切分/重叠、向量化、混合检索、BM25 专有名词、pipeline 问答与拒答、
空库拒答、向量库持久化往返。
"""
import sys
import tempfile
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


def test_store_persistence():
    tmp = "/tmp/rag_store_test.json"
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


def test_empty_kb_refusal():
    """空库（未入库任何文档）提问应直接拒答，不抛异常、不编造引用。"""
    p = RagPipeline()
    assert p.store.count() == 0
    r = p.ask("负荷预测用什么指标评价？")
    assert r["refused"] and r["citations"] == [] and r["answer"], r
    print("empty kb refusal ok")


def test_chunk_overlap():
    """相邻 chunk 应带上一块尾部的 overlap 上下文，避免边界句被截断。"""
    text = "甲" * 200 + "\n\n" + "乙" * 200
    chunks = split_text(text, "doc.md", chunk_size=300, overlap=50)
    assert len(chunks) == 2, [len(c.text) for c in chunks]
    # 第二块以第一块尾部 50 个「甲」开头，随后才是自己的「乙」正文
    assert chunks[1].text.startswith("甲" * 50 + "乙"), chunks[1].text[:60]
    # overlap=0 时不拼前缀
    plain = split_text(text, "doc.md", chunk_size=300, overlap=0)
    assert plain[1].text.startswith("乙")
    print("chunk overlap ok")


def test_bm25_proper_noun():
    """BM25 对专有名词/缩写应精确命中含该词的 chunk，其余为 0 分。"""
    docs = ["向量索引常用 HNSW 图结构加速近似最近邻搜索。",
            "信用评分卡把 PDO 设为 20，表示 odds 翻倍对应的分数变化。",
            "电力负荷预测用 MAPE 评价误差。"]
    bm = BM25Index(docs)
    s = bm.scores("HNSW 是什么索引结构？")
    assert int(s.argmax()) == 0 and s[0] > 0 and s[1] == 0 and s[2] == 0, s
    s2 = bm.scores("PDO 设为多少？")
    assert int(s2.argmax()) == 1 and s2[1] > 0, s2
    print("bm25 proper noun ok")


def test_persistence_roundtrip():
    """持久化往返：save→load 后 chunk 元数据、向量与检索结果都不变。"""
    p = RagPipeline()
    p.ingest("电力负荷预测用于电网调度，评价指标是 MAPE。", "a.md")
    p.ingest("数据质量检查关注完整性和准确性。", "b.md")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "store.json"
        p.store.save(path)
        loaded = VectorStore.load(path)
    assert loaded.count() == p.store.count() == 2
    assert [(c.text, c.source, c.chunk_id, c.ref) for c in loaded.chunks] == \
           [(c.text, c.source, c.chunk_id, c.ref) for c in p.store.chunks]
    assert loaded.vectors.shape == p.store.vectors.shape
    assert np.allclose(loaded.vectors, p.store.vectors)
    qv = p.embedder.embed(["负荷预测评价指标"])[0]
    assert loaded.query(qv, 1)[0][0].ref == p.store.query(qv, 1)[0][0].ref == "a.md#0"
    print("persistence roundtrip ok")


if __name__ == "__main__":
    test_chunking(); test_embeddings(); test_pipeline_and_refusal()
    test_store_persistence(); test_hybrid_retrieval()
    test_empty_kb_refusal(); test_chunk_overlap()
    test_bm25_proper_noun(); test_persistence_roundtrip()
    print("ALL TESTS PASSED (9 tests)")
