
from app.core.llm_client import LLMClient
from app.agent.tools import TOOL_SCHEMAS

llm = LLMClient()

messages = [
    {
        "role": "system",
        "content": "你是一个金融计算助手。当用户询问贷款月供时，优先使用提供的金融计算工具。"
    },
    {
        "role": "user",
        "content": "帮我计算一笔30万元的贷款，年利率3.6%，期限36个月，采用等额本息还款。"
    }
]

response = llm.chat_with_tools(
    messages=messages,
    tools=TOOL_SCHEMAS
)

print("========== Qwen 返回结果 ==========")
print("回答内容：", response.content)
print("工具调用：", response.tool_calls)

if response.tool_calls:
    for tool_call in response.tool_calls:
        print("工具名称：", tool_call.function.name)
        print("工具参数：", tool_call.function.arguments)
