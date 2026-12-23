from openai import OpenAI
from app.core.config import settings


class LLMClient:

    def __init__(self):
        self.model = settings.dashscope_model

        self.client = OpenAI(
            api_key=settings.dashscope_api_key,
            base_url=settings.dashscope_base_url,
            timeout=settings.llm_timeout,
            max_retries=settings.llm_max_retries
        )

    def chat(self, message):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "user", "content": message}
            ]
        )

        return response.choices[0].message.content

    def chat_with_history(self, messages):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages
        )

        return response.choices[0].message.content

    def chat_with_tools(self, messages, tools):
        """
        支持 Function Calling 的大模型调用
        """
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,       # 告诉 Qwen 当前有哪些工具可以使用
            tool_choice="auto" # 允许 Qwen 自行判断是否调用工具
        )

        # 返回完整 Message 对象
        return response.choices[0].message