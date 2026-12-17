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
    text = re.sub(r"\s+", "", text.lower())
    grams = []
    for n in range(n_range[0], n_range[1] + 1):
        grams += [text[i:i + n] for i in range(len(text) - n + 1)]
    return grams


class HashingTfidfEmbedder:
    """哈希分桶 + TF-IDF 加权，维度固定，支持增量 fit。"""

    def __init__(self, dim: int = 2048):
        self.dim = dim
        self.idf = np.ones(dim, dtype=np.float32)
        self._fitted = False

    def _bucket(self, gram: str) -> int:
        return int(hashlib.md5(gram.encode()).hexdigest(), 16) % self.dim

    def fit(self, texts: list[str]) -> "HashingTfidfEmbedder":
        df = np.zeros(self.dim, dtype=np.float32)
        for t in texts:
            for b in {self._bucket(g) for g in _ngrams(t)}:
                df[b] += 1
        n = max(len(texts), 1)
        self.idf = np.log((n + 1) / (df + 1)) + 1.0
        self._fitted = True
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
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
