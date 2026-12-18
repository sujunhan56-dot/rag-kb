# RAG 知识库问答

面向文档知识库的检索增强问答：文档切分 → 向量化 → 混合检索 → 重排 →
大模型生成（带引用溯源）→ 无相关内容时拒答。

## 架构

```mermaid
flowchart TD
    subgraph ingest["入库链路"]
        DOC["data/*.md 文档"] --> CHUNK["app/chunking.py<br/>段落聚合 + 滑动窗口重叠切分<br/>保留来源 / 序号"]
        CHUNK --> EMB["app/embeddings.py<br/>本地字符 n-gram TF-IDF 向量化<br/>离线零依赖"]
        EMB --> STORE[("app/store.py<br/>numpy 余弦检索 + JSON 持久化<br/>接口对齐 chromadb")]
    end
    subgraph ask["问答链路"]
        Q["用户问题"] --> RET["app/retrieval.py 混合检索<br/>向量 + BM25 关键词，RRF 融合<br/>再按问题词覆盖率与向量分重排"]
        STORE --> RET
        RET --> PIPE{"app/pipeline.py<br/>最高重排分 ≥ 阈值 0.56 ?"}
        PIPE -- "否 / 空库" --> REFUSE["拒答<br/>refused=true，不调用大模型"]
        PIPE -- "是" --> LLM["app/llm.py<br/>OpenAI 兼容大模型生成<br/>无 Key 时抽取式兜底"]
        LLM --> ANS["回答 + citations 引用列表<br/>ref / source / score / snippet"]
    end
    API["app/main.py FastAPI<br/>/health /ingest /ingest/sample /ask"] --> PIPE
    EVAL["app/eval.py 评测<br/>命中率 / Top1 / MRR / 引用覆盖率 / 拒答正确率"] --> PIPE
```

设计取舍：向量化与存储用本地实现，可离线评测；`embeddings.embed_api`
与 `store` 接口已预留，替换为大模型 embedding / chromadb 时上层不动。
混合检索中向量路对同义改写鲁棒，BM25 路对专有名词与缩写（IV、PDO、
HNSW 等）精确命中，RRF 融合不依赖两路分数的量纲对齐。

示例知识库 5 篇文档（电力基础、数据工程、机器学习、大模型应用、
信贷风控），共 11 个 chunk（小规模语料，见下方指标说明）。

## 快速开始

```bash
# 1) 建虚拟环境并装依赖
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 2) 启动服务（另开一个终端执行后续 curl）
.venv/bin/uvicorn app.main:app --port 8000

# 3) 把 data/ 下 5 篇示例文档入库
curl -X POST localhost:8000/ingest/sample

# 4) 提问（也可入库自己的文档：POST /ingest，body 为 {"text": "...", "source": "文档名"}；
#    同名 source 再次入库会替换旧 chunk，重复调用不产生重复）
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"负荷预测用什么指标评价？","top_k":2}'

# 5) 跑测试与评测（无需启动服务）
.venv/bin/python -m tests.test_core   # 共 14 个测试，无需 pytest；装了 pytest 也可 python -m pytest tests/
.venv/bin/python -m tests.test_reingest
.venv/bin/python -m app.eval          # 50 题评测集
```

Docker：

```bash
docker compose up --build   # 本机无 Docker 环境，镜像未实测构建
```

启用真实大模型（任一 OpenAI 兼容服务）：设置环境变量
`LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`。未设置时走抽取式兜底
（直接拼接引用片段），离线可演示、可评测。

## 运行示例

以下为本地实际运行的输出摘录（未配置 `LLM_API_KEY`，走抽取式兜底；
`answer` 与 `snippet` 过长处以 `…` 截断，第二条引用省略，非截图）。

入库示例文档：

```bash
$ curl -s localhost:8000/health
{"status":"ok","chunks":0,"llm_enabled":false}
$ curl -s -X POST localhost:8000/ingest/sample
{"chunks_added":11,"total_chunks":11}
```

带引用问答（命中电力基础文档，首条引用重排分 0.6744）：

```bash
$ curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
    -d '{"question":"负荷预测用什么指标评价？","top_k":2}'
{
  "answer": "根据知识库片段 [1]：# 示例知识库：电力系统基础\n## 电力负荷预测\n电力负荷预测是根据历史负荷数据、气象因素和日历特征，预测未来一段时间内用电需求的方法。…常用方法包括时间序列模型、回归分析和机器学习模型，评价指标常用平均绝对百分比误差 MAPE。…",
  "citations": [
    {"ref": "sample_电力基础.md#0", "source": "sample_电力基础.md",
     "chunk_id": 0, "score": 0.6744, "snippet": "# 示例知识库：电力系统基础…"}
    // 第二条引用 sample_机器学习.md#1（score 0.5578）省略
  ],
  "refused": false
}
```

知识库外问题拒答（不编造、引用为空）：

```bash
$ curl -s -X POST localhost:8000/ask -H 'Content-Type: application/json' \
    -d '{"question":"怎么做红烧肉？"}'
{"answer":"知识库中没有找到相关内容，无法回答该问题。","citations":[],"refused":true}
```

## 测试与评测

测试共 14 个（`tests/test_core.py` 9 个 + `tests/test_reingest.py` 5 个）：
切分、chunk 重叠、向量化、pipeline 问答与拒答、空库拒答、混合检索、
BM25 专有名词命中、向量库持久化与持久化往返（元数据/向量/检索结果
不变），以及同名文档重复入库幂等、更新替换旧 chunk、其他文档不受
影响、空文本不误删、`/ingest/sample` 连调两次总数不变。

评测集 `data/eval_questions.json` 共 50 题：40 题应答（5 篇文档各 8 题，
标注期望来源）+ 10 题知识库外拒答题。实测结果（本地 TF-IDF + BM25
混合检索，无大模型）：

| 指标 | 纯向量（基线） | 混合检索 + 重排 |
|---|---|---|
| 检索命中率 | 39/40（97.5%） | 40/40（100%） |
| Top1 准确率 | — | 40/40（100%） |
| MRR | — | 1.00 |
| 引用覆盖率 | 39/40 | 40/40 |
| 拒答正确率 | 1/10（10%） | 10/10（100%） |

拒答阈值按重排分校准为 0.56（应答题最低 0.574，拒答题最高 0.542）。
注意示例语料规模小（11 chunk），指标只验证链路与相对改进，不代表
大规模语料下的效果。

## 待办

- [ ] 接入大模型 embedding API（`embed_api`），与本地 TF-IDF 做命中率对比
- [ ] 向量存储替换 chromadb，支持元数据过滤与按文档删除（同名替换入库已实现）
- [ ] 文档解析扩展：PDF / Word / 网页抓取入库
- [ ] 扩充语料与评测集规模，加入改写/多跳类问题
