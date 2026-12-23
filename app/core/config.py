
import os
from dotenv import load_dotenv

# 加载项目根目录下的 .env
load_dotenv()


class Settings:

    def __init__(self):

        self.dashscope_api_key = os.getenv("DASHSCOPE_API_KEY")

        self.dashscope_base_url = os.getenv("DASHSCOPE_BASE_URL")

        self.dashscope_model = os.getenv("DASHSCOPE_MODEL")

        self.dashscope_embedding_model = os.getenv(
            "DASHSCOPE_EMBEDDING_MODEL",
            "text-embedding-v3"
        )

        # LLM 请求超时时间
        self.llm_timeout = float(
            os.getenv("LLM_TIMEOUT", "60")
        )

        # LLM 最大重试次数
        self.llm_max_retries = int(
            os.getenv("LLM_MAX_RETRIES", "2")
        )

        self.validate()

    def validate(self):

        if not self.dashscope_api_key:
            raise ValueError("缺少 DASHSCOPE_API_KEY")

        if not self.dashscope_base_url:
            raise ValueError("缺少 DASHSCOPE_BASE_URL")

        if not self.dashscope_model:
            raise ValueError("缺少 DASHSCOPE_MODEL")


# 创建全局配置对象
settings = Settings()
