"""FastAPI 接口：文档入库 / 问答 / 健康检查。

运行：uvicorn app.main:app --reload --port 8000
文档：http://127.0.0.1:8000/docs
"""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .pipeline import RagPipeline

app = FastAPI(title="RAG 知识库问答", version="0.1.0")
pipeline = RagPipeline()
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


class IngestRequest(BaseModel):
    text: str = Field(..., min_length=1, description="文档全文")
    source: str = Field(..., description="文档名，作为引用来源")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(4, ge=1, le=10)


@app.get("/health")
def health():
    """健康检查：返回库内 chunk 数与大模型是否已启用。"""
    return {"status": "ok", "chunks": pipeline.store.count(),
            "llm_enabled": pipeline.llm.enabled}


@app.post("/ingest")
def ingest(req: IngestRequest):
    """入库一篇文档（全文+来源名），返回本次切出与总 chunk 数。

    同名 source 再次入库会替换其旧 chunk（更新语义），不产生重复。
    """
    n = pipeline.ingest(req.text, req.source)
    return {"source": req.source, "chunks_added": n,
            "total_chunks": pipeline.store.count()}


@app.post("/ingest/sample")
def ingest_sample():
    """把 data/ 下的示例文档全部入库，便于快速演示（重复调用幂等）。"""
    total = 0
    for f in sorted(DATA_DIR.glob("*.md")):
        total += pipeline.ingest(f.read_text(encoding="utf-8"), f.name)
    if total == 0:
        raise HTTPException(404, "data/ 下没有示例文档")
    return {"chunks_added": total, "total_chunks": pipeline.store.count()}


@app.post("/ask")
def ask(req: AskRequest):
    """问答：空库返回 400；无相关内容时 refused=true 而非编造答案。"""
    if pipeline.store.count() == 0:
        raise HTTPException(400, "知识库为空，请先调用 /ingest 入库文档")
    return pipeline.ask(req.question, req.top_k)
