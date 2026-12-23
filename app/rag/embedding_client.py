
from openai import OpenAI
from app.core.config import settings


class EmbeddingClient:

    def __init__(self):
        self.client = OpenAI(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            timeout=settings.llm_timeout,
            max_retries=settings.llm_max_retries
        )

        # Embedding 模型与聊天模型是不同的模型
        self.model = settings.dashscope_embedding_model

    # 箭头 -> 后面的部分叫做返回值类型注解（Return Type Hint）。它本质上只是一个“给人类和工具看的注释”，对 Python 解释器来说是完全透明的
    def embed(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )

        return [
            item.embedding
            for item in response.data
        ]


if __name__ == "__main__":
    embedding_client = EmbeddingClient()

    texts = [
        "申请人应年满18周岁，具有完全民事行为能力。",
        "借款人需要具备什么基本条件？",
        "今天北京的天气怎么样？"
    ]

    vectors = embedding_client.embed(texts)

    print("Embedding 调用成功！")
    print("文本数量：", len(vectors))
    print("向量维度：", len(vectors[0]))
    print("第一个向量前10个数字：", vectors[0][:10])
