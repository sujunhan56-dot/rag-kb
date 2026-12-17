"""混合检索：字符 n-gram TF-IDF 向量 + BM25 关键词，RRF 融合后重排。

两路召回互补：向量路对同义改写鲁棒，BM25 路对专有名词/缩写
（IV、PDO、HNSW 等）精确命中。融合用 Reciprocal Rank Fusion，
不依赖两路分数的量纲对齐；重排再叠加问题词覆盖率与向量分。
"""
import math
import re
from collections import Counter

import numpy as np

from .chunking import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+|[一-鿿]+")


def tokenize(text: str) -> list[str]:
    """英文/数字按词，中文按二元组切分（无分词器依赖）。"""
    tokens: list[str] = []
    for m in _TOKEN_RE.finditer(text.lower()):
        seg = m.group()
        if seg[0].isascii():
            tokens.append(seg)
        elif len(seg) == 1:
            tokens.append(seg)
        else:
            tokens += [seg[i:i + 2] for i in range(len(seg) - 1)]
    return tokens


class BM25Index:
    """标准 BM25（k1=1.5, b=0.75），语料为 chunk 文本。"""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.doc_len = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg_len = self.doc_len.mean() if len(texts) else 1.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(texts)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q_terms = tokenize(query)
        out = np.zeros(len(self.docs))
        for i, doc in enumerate(self.docs):
            norm = 1 - self.b + self.b * self.doc_len[i] / self.avg_len
            for t in q_terms:
                tf = doc.get(t, 0)
                if tf:
                    out[i] += self.idf.get(t, 0.0) * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return out


def _ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores)
    ranks = np.empty(len(scores), dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def hybrid_search(chunks: list[Chunk], vectors: np.ndarray, qvec: np.ndarray,
                  question: str, top_k: int = 4, candidate_k: int = 10,
                  rrf_k: int = 60) -> list[tuple[Chunk, float, dict]]:
    """返回 [(chunk, 重排分, 明细)]，明细含 vector/bm25/coverage 原始分。"""
    if not chunks:
        return []
    vec_scores = vectors @ qvec
    bm25_scores = BM25Index([c.text for c in chunks]).scores(question)
    rrf = 1.0 / (rrf_k + _ranks(vec_scores)) + 1.0 / (rrf_k + _ranks(bm25_scores))
    cand = np.argsort(-rrf)[:candidate_k]
    q_terms = set(tokenize(question))
    results = []
    for i in cand:
        doc_terms = set(tokenize(chunks[i].text))
        coverage = len(q_terms & doc_terms) / len(q_terms) if q_terms else 0.0
        # 重排：RRF 归一到 [0,1] 后与覆盖率、向量分加权
        rrf_norm = float(rrf[i]) / (2.0 / (rrf_k + 1))
        score = 0.5 * rrf_norm + 0.3 * coverage + 0.2 * float(vec_scores[i])
        results.append((chunks[i], score,
                        {"vector": round(float(vec_scores[i]), 4),
                         "bm25": round(float(bm25_scores[i]), 4),
                         "coverage": round(coverage, 4)}))
    results.sort(key=lambda x: -x[1])
    return results[:top_k]
