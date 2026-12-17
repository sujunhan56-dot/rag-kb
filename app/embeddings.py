"""本地向量化：字符 n-gram TF-IDF（零依赖、离线可用）。

设计意图：骨架阶段不依赖外部 embedding 服务，先用可解释的本地实现跑通
切分→索引→检索→引用全链路。生产可替换为大模型 embedding API
（见 embed_api 占位），接口保持 embed(texts)->ndarray 不变。
"""
import hashlib
import re
from collections import Counter

import numpy as np


def _ngrams(text: str, n_range=(2, 3)) -> list[str]:
    """去空白、小写化后切字符 n-gram（默认二元+三元）。

    字符级切分不需要中文分词器，对同义改写和错别字也相对鲁棒；
    代价是语义粒度粗，只适合骨架/离线演示，见模块 docstring。
    """
    text = re.sub(r"\s+", "", text.lower())
    grams = []
    for n in range(n_range[0], n_range[1] + 1):
        grams += [text[i:i + n] for i in range(len(text) - n + 1)]
    return grams


class HashingTfidfEmbedder:
    """哈希分桶 + TF-IDF 加权，维度固定，支持增量 fit。"""

    def __init__(self, dim: int = 2048):
        """dim 为哈希分桶维度；未 fit 前 idf 全 1，embed 仍可工作。"""
        self.dim = dim
        self.idf = np.ones(dim, dtype=np.float32)
        self._fitted = False

    def _bucket(self, gram: str) -> int:
        """把 n-gram 确定性哈希到 [0, dim) 桶（同词跨进程结果一致）。"""
        return int(hashlib.md5(gram.encode()).hexdigest(), 16) % self.dim

    def fit(self, texts: list[str]) -> "HashingTfidfEmbedder":
        """按语料统计每桶文档频率，更新 IDF（平滑公式 log((n+1)/(df+1))+1）。

        IDF 变化会改变整个向量空间，调用方（pipeline.ingest）须在 fit 后
        全量重嵌已有 chunk，否则新旧向量不可比。
        """
        df = np.zeros(self.dim, dtype=np.float32)
        for t in texts:
            for b in {self._bucket(g) for g in _ngrams(t)}:
                df[b] += 1
        n = max(len(texts), 1)
        self.idf = np.log((n + 1) / (df + 1)) + 1.0
        self._fitted = True
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        """把文本列表编码为 L2 归一化 TF-IDF 矩阵，形状 (len(texts), dim)。

        归一化后余弦相似度退化为点积，store/retrieval 直接用矩阵乘法。
        """
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            counts = Counter(self._bucket(g) for g in _ngrams(t))
            for b, c in counts.items():
                vecs[i, b] = (1 + np.log(c)) * self.idf[b]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-9)


def embed_api(texts: list[str]) -> np.ndarray:
    """大模型 embedding API 占位（OpenAI 兼容 /embeddings）。

    TODO: 读取 EMBED_API_KEY / EMBED_BASE_URL / EMBED_MODEL 后用 httpx 调用，
    返回 L2 归一化向量，替换 HashingTfidfEmbedder 即可。
    """
    raise NotImplementedError("配置 EMBED_* 环境变量后实现，见 README 待办")
