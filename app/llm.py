"""大模型调用：OpenAI 兼容接口占位 + 无 Key 时的抽取式兜底。

配置环境变量即可启用真实模型（任一 OpenAI 兼容服务）：
  LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
未配置时用抽取式回答（直接引用检索片段），保证离线可演示、可评测。
"""
import os

import httpx

SYSTEM_PROMPT = (
    "你是知识库问答助手。只能依据提供的参考片段回答，"
    "每个结论后标注引用编号如 [1]；片段中没有的信息明确说不知道，不要编造。"
)


class LLMClient:
    """OpenAI 兼容 chat 客户端；未配置 Key 时退化为抽取式回答。"""

    def __init__(self):
        """从环境变量读 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL（均有默认值）。"""
        self.api_key = os.getenv("LLM_API_KEY", "")
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.moonshot.cn/v1")
        self.model = os.getenv("LLM_MODEL", "kimi-k3.1-pro")

    @property
    def enabled(self) -> bool:
        """是否已配置 API Key（决定走真实模型还是抽取式兜底）。"""
        return bool(self.api_key)

    def chat(self, question: str, contexts: list[str]) -> str:
        """基于检索片段生成带 [n] 引用编号的回答。

        contexts 按引用顺序编号喂给模型，system prompt 约束其只能依据
        片段作答；无 Key 时返回抽取式拼接，保证离线链路可演示。
        """
        if not self.enabled:
            return self._extractive(contexts)
        numbered = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "temperature": 0.2, "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"参考片段：\n{numbered}\n\n问题：{question}"},
            ]}, timeout=60)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    @staticmethod
    def _extractive(contexts: list[str]) -> str:
        """无模型兜底：拼接引用片段，明确标注为抽取式回答。"""
        parts = [f"根据知识库片段 [{i + 1}]：{c.strip()[:200]}"
                 for i, c in enumerate(contexts)]
        return "\n".join(parts) if parts else "知识库中没有找到相关内容。"
