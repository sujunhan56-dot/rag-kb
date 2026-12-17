# RAG 知识库问答

面向文档知识库的检索增强问答：文档切分 → 向量化 → 混合检索 → 重排 → 大模型生成（带引用溯源）→ 无相关内容时拒答。

## 架构

```
data/*.md ──► app/chunking.py    段落聚合 + 滑动窗口重叠切分，保留来源/序号
           ──► app/embeddings.py  本地字符 n-gram TF-IDF 向量化（离线零依赖）
           ──► app/store.py       numpy 余弦检索 + JSON 持久化（接口对齐 chromadb）
问题 ──────► app/retrieval.py     混合检索：向量 + BM25 关键词，RRF 融合，
                                  再按问题词覆盖率与向量分重排
           ──► app/pipeline.py      检索 top_k → 阈值拒答 → 生成 → 引用列表
           ──► app/llm.py         OpenAI 兼容大模型调用；无 Key 时抽取式兜底
           ──► app/main.py        FastAPI：/health /ingest /ingest/sample /ask
           ──► app/eval.py        评测：命中率 / Top1 / MRR / 引用覆盖率 / 拒答正确率
```

设计取舍：向量化与存储用本地实现，可离线评测；`embeddings.embed_api`
与 `store` 接口已预留，替换为大模型 embedding / chromadb 时上层不动。
混合检索中向量路对同义改写鲁棒，BM25 路对专有名词与缩写（IV、PDO、
HNSW 等）精确命中，RRF 融合不依赖两路分数的量纲对齐。

示例知识库 5 篇文档（电力基础、数据工程、机器学习、大模型应用、
信贷风控），共 11 个 chunk。

## 快速开始

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --port 8000
curl -X POST localhost:8000/ingest/sample
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"负荷预测用什么指标评价？"}'
```

Docker：

```bash
docker compose up --build   # 本机无 Docker 环境，镜像未实测构建
```

启用真实大模型（任一 OpenAI 兼容服务）：设置环境变量
`LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`。

## 测试与评测

```bash
.venv/bin/python -m tests.test_core   # 切分/向量化/混合检索/pipeline/拒答/持久化
.venv/bin/python -m app.eval          # 50 题评测集
```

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
- [ ] 向量存储替换 chromadb，支持增量入库与元数据过滤
- [ ] 文档解析扩展：PDF / Word / 网页抓取入库
- [ ] 扩充语料与评测集规模，加入改写/多跳类问题
