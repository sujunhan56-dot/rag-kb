"""50 题评测框架：检索命中率 + 拒答正确率 + 回答引用覆盖率。

用法：
  python -m app.eval            # 用 data/eval_questions.json 评测
评测集格式（JSON 数组）：{"question": ..., "expect_source": "文档名或null", "expect_refuse": false}
expect_source 为 null 且 expect_refuse=true 表示知识库外问题，应拒答。
指标定义写清分母：命中率 = 期望来源出现在引用中的题数 / 应答题总数。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.pipeline import RagPipeline  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def build_pipeline() -> RagPipeline:
    """把 data/ 下全部示例文档入库，构建评测用 pipeline。"""
    p = RagPipeline()
    for f in sorted(DATA_DIR.glob("*.md")):
        p.ingest(f.read_text(encoding="utf-8"), f.name)
    return p


def run_eval(questions: list[dict], pipeline: RagPipeline | None = None) -> dict:
    """跑一遍评测集，返回命中率/Top1/MRR/引用覆盖率/拒答正确率及分母明细。

    应答题与拒答题分开计分母，避免拒答题稀释检索指标；pipeline 可注入
    以便对不同检索配置（如纯向量基线）复用同一评测口径。
    """
    p = pipeline or build_pipeline()
    answerable = [q for q in questions if not q.get("expect_refuse")]
    refusals = [q for q in questions if q.get("expect_refuse")]
    hits = cited = top1 = 0
    rr_sum = 0.0
    for q in answerable:
        r = p.ask(q["question"])
        sources = [c["source"] for c in r["citations"]]
        if q.get("expect_source") in sources:
            hits += 1
            rr_sum += 1.0 / (sources.index(q["expect_source"]) + 1)
        if sources and sources[0] == q.get("expect_source"):
            top1 += 1
        if r["citations"]:
            cited += 1
    refused_ok = sum(1 for q in refusals if p.ask(q["question"])["refused"])
    return {
        "total": len(questions),
        "retrieval_hit_rate": hits / len(answerable) if answerable else None,
        "hit_detail": f"{hits}/{len(answerable)}",
        "citation_coverage": cited / len(answerable) if answerable else None,
        "refusal_accuracy": refused_ok / len(refusals) if refusals else None,
        "refusal_detail": f"{refused_ok}/{len(refusals)}",
        "top1_accuracy": top1 / len(answerable) if answerable else None,
        "top1_detail": f"{top1}/{len(answerable)}",
        "mrr": rr_sum / len(answerable) if answerable else None,
    }


if __name__ == "__main__":
    path = DATA_DIR / "eval_questions.json"
    questions = json.loads(path.read_text(encoding="utf-8"))
    print(f"评测集 {len(questions)} 题")
    result = run_eval(questions)
    for k, v in result.items():
        print(f"{k}: {v}")
