import json

from app.core.llm_client import LLMClient

from app.agent.tools import (
    TOOL_SCHEMAS,
    get_tool
)

class FinanceAgent:
    def __init__(self):
        self.llm_client = LLMClient()
        self.tools = TOOL_SCHEMAS

    def execute_tool(self, tool_name, arguments ):
        """
        执行指定的金融工具
        """

        # 1. 检查工具是否已注册
        tool_schema = next(  # next() 的作用是向生成器要第一个结果，None是默认值
            (
                item["function"]
                for item in self.tools
                if item["function"]["name"] == tool_name
            ),
            None
        )

        if tool_schema is None:
            raise ValueError(f"未授权的工具：{tool_name}")

        # 2. 检查参数是否为字典
        if not isinstance(arguments, dict):
            raise ValueError("工具参数必须是字典")

        parameters = tool_schema["parameters"]
        properties = parameters["properties"]
        required = parameters["required"]

        # 3. 检查必填参数
        for name in required:
            if name not in arguments:
                raise ValueError(f"缺少必填参数：{name}")

        # 4. 检查是否存在多余参数
        if parameters.get("additionalProperties") is False:
            extra_fields = set(arguments) - set(properties)

            if extra_fields:
                raise ValueError(
                    f"存在不允许的参数：{extra_fields}"
                )

        # 5. 检查参数类型
        for name, value in arguments.items():
            expected_type = properties[name]["type"]

            if expected_type == "number":
                valid = (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool) # Python 中 bool 是 int 的子类。如果不单独排除，True 也可能被当成数字 1
                )
            elif expected_type == "integer":
                valid = (
                    isinstance(value, int)
                    and not isinstance(value, bool)
                )
            else:
                valid = True

            if not valid:
                raise ValueError(
                    f"参数 {name} 类型错误，"
                    f"要求类型：{expected_type}"
                )
            
        # 6. 获取并执行已注册的 Python 函数
        tool_function = get_tool(tool_name)

        # 执行工具
        result = tool_function(**arguments) # 字典解包

        return result

    
    def run(self, question):
        """
        Agent 主运行入口
        """
        sources = []

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个专业的金融 AI 助手，"
                    "可以使用金融计算工具和金融知识库工具。"

                    "一、金融计算规则："
                    "当用户需要计算贷款月供、总利息或还款计划时，"
                    "必须调用对应的金融计算工具，"
                    "不要自行编造计算结果。"
                    "利率统一使用小数，例如3.6%为0.036。"

                    "二、金融知识查询规则："
                    "当用户询问信贷政策、贷款申请条件、"
                    "客户信息保护、审批规则等业务知识时，"
                    "必须调用 search_knowledge_base 工具检索知识库。"
                    "回答必须以知识库返回的资料为依据，"
                    "不得使用模型自身知识补充或编造政策内容。"
                    "如果知识库没有找到相关资料，"
                    "必须明确告知用户资料不足，不能自行推测。"

                    "三、综合问题处理规则："
                    "如果用户的问题同时涉及金融政策查询和贷款计算，"
                    "应同时调用知识库工具和对应的金融计算工具，"
                    "然后综合两部分结果回答。"

                    "四、来源引用规则："
                    "回答政策问题时，尽可能列出检索结果中的资料来源、"
                    "所属条款和页码。"
                )
            },
            {
                "role": "user",
                "content": question
            }
        ]

        # 第一次调用大模型
        response = self.llm_client.chat_with_tools(
            messages,
            self.tools
        )

        # 最多执行5轮工具调用，避免无限循环
        for _ in range(5):

            # 获取工具调用请求
            tool_calls = response.tool_calls

            # 没有工具调用，直接返回文本
            if not tool_calls:
                return {
                    "answer": response.content,
                    "sources": sources
                }

            # 将大模型的工具调用请求加入上下文
            messages.append(
                response.model_dump(exclude_none=True) # 把 Qwen 返回的完整消息转换为字典，保留工具调用信息，追加到下一轮对话上下文
            )

            # 一轮大模型决策中的工具调用
            for tool_call in tool_calls:

                tool_name = tool_call.function.name
                try:
                    arguments = json.loads(
                        tool_call.function.arguments
                    )
                    
                except (json.JSONDecodeError, TypeError) as e:
                    raise ValueError(
                        f"大模型返回的工具参数不是有效 JSON：{e}"
                    ) from e # 加上 from e 后，Python 解释器在打印错误日志时，会把两个异常的堆栈完整地串联起来

                try:
                    result = self.execute_tool(
                        tool_name,
                        arguments
                    )

                    # 如果是知识库检索工具，提取来源信息
                    if tool_name == "search_knowledge_base":
                        contexts = result.get("contexts", [])

                        for item in contexts:
                            source_info = {
                                "source": item.get("source"),
                                "section": item.get("section"),
                                "page_number": item.get("page_number")
                            }

                            # 根据文件、条款和页码去重
                            if source_info not in sources:
                                sources.append(source_info)

                    tool_result = {
                        "success": True,
                        "data": result
                    }
                except Exception as e:
                    tool_result = {
                        "success": False,
                        "error": str(e)
                    }

                # 将工具执行结果返回给大模型
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(
                        tool_result,
                        ensure_ascii=False
                    )
                })

            # 再次调用大模型，让它生成最终答案
            response = self.llm_client.chat_with_tools(
                messages,
                self.tools
            )

        raise RuntimeError("Agent 工具调用超过最大轮数")
