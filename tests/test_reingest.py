"""同名文档重复入库测试：python -m tests.test_reingest（无需 pytest）。

覆盖：同 source 重复入库幂等、更新内容替换旧 chunk、其他 source 不受
影响、空文本不误删、/ingest/sample 连调两次总数不变。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.pipeline import RagPipeline


def test_reingest_same_text_idempotent():
    """同一文档重复入库，chunk 数与引用 ref 不应翻倍。"""
    p = RagPipeline()
    text = "电力负荷预测用于电网调度，评价指标是 MAPE。"
    assert p.ingest(text, "a.md") == 1
    assert p.ingest(text, "a.md") == 1
    assert p.store.count() == 1
    refs = [c.ref for c in p.store.chunks]
    assert refs == ["a.md#0"] and len(set(refs)) == len(refs)
    print("reingest idempotent ok")


def test_reingest_replaces_old_content():
    """同名文档更新后，旧内容应被新内容替换且不再可检索。"""
    p = RagPipeline()
    p.ingest("电力负荷预测用于电网调度，评价指标是 MAPE。", "a.md")
    p.ingest("数据质量检查关注完整性和准确性，异常值需要清洗。", "a.md")
    assert p.store.count() == 1
    assert "MAPE" not in p.store.chunks[0].text
    r = p.ask("数据质量检查关注什么？")
    assert not r["refused"] and r["citations"][0]["source"] == "a.md", r
    r_old = p.ask("负荷预测的评价指标 MAPE 是什么？")
    assert r_old["refused"] and r_old["citations"] == [], r_old
    print("reingest replace ok")


def test_reingest_keeps_other_sources():
    """替换某个 source 时，其他文档的 chunk 原样保留。"""
    p = RagPipeline()
    p.ingest("电力负荷预测用于电网调度，评价指标是 MAPE。", "a.md")
    p.ingest("信用评分卡用 WOE 分箱和 IV 筛选变量。", "b.md")
    p.ingest("数据质量检查关注完整性和准确性。", "a.md")
    assert p.store.count() == 2
    by_source = {c.source: c.text for c in p.store.chunks}
    assert "WOE" in by_source["b.md"] and "数据质量" in by_source["a.md"]
    print("reingest keeps others ok")


def test_ingest_empty_text_noop():
    """空/纯空白文本返回 0，不删掉同名文档的旧 chunk。"""
    p = RagPipeline()
    p.ingest("电力负荷预测用于电网调度，评价指标是 MAPE。", "a.md")
    assert p.ingest("   \n\n  ", "a.md") == 0
    assert p.store.count() == 1 and "MAPE" in p.store.chunks[0].text
    print("ingest empty noop ok")


def test_ingest_sample_twice_via_api():
    """连调两次 /ingest/sample，总 chunk 数不变（接口层幂等）。"""
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    first = client.post("/ingest/sample").json()
    second = client.post("/ingest/sample").json()
    assert first["chunks_added"] == second["chunks_added"] > 0
    assert second["total_chunks"] == first["total_chunks"], (first, second)
    assert client.get("/health").json()["chunks"] == first["total_chunks"]
    print(f"ingest sample twice ok: total={first['total_chunks']}")


if __name__ == "__main__":
    test_reingest_same_text_idempotent(); test_reingest_replaces_old_content()
    test_reingest_keeps_other_sources(); test_ingest_empty_text_noop()
    test_ingest_sample_twice_via_api()
    print("ALL TESTS PASSED (5 tests)")
