from app.rag.rag_pipeline import RAGPipeline

def calculate_equal_payment(
    principal: float,
    annual_rate: float,
    months: int
):
    """
    等额本息月供计算

    principal: 贷款本金
    annual_rate: 年利率，例如 0.036 表示 3.6%
    months: 贷款期限（月）
    """

    if principal <= 0:
        raise ValueError("贷款本金必须大于 0")

    if annual_rate < 0:
        raise ValueError("年利率不能小于 0")

    if months <= 0:
        raise ValueError("贷款期限必须大于 0")

    # 月利率
    monthly_rate = annual_rate / 12

    # 零利率特殊处理
    if monthly_rate == 0:
        monthly_payment = principal / months
    else:
        monthly_payment = (
            principal
            * monthly_rate
            * (1 + monthly_rate) ** months
            / ((1 + monthly_rate) ** months - 1)
        )

    total_payment = monthly_payment * months

    total_interest = total_payment - principal

    return {
        "principal": round(principal, 2),
        "monthly_payment": round(monthly_payment, 2),
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_interest, 2),
        "months": months
    }



def calculate_equal_principal(
    principal: float,
    annual_rate: float,
    months: int
):
    """
    等额本金计算

    principal: 贷款本金
    annual_rate: 年利率，例如 0.036 表示 3.6%
    months: 贷款期限（月）
    """

    if principal <= 0:
        raise ValueError("贷款本金必须大于 0")

    if annual_rate < 0:
        raise ValueError("年利率不能小于 0")

    if months <= 0:
        raise ValueError("贷款期限必须大于 0")

    # 每月固定归还本金
    monthly_principal = principal / months

    # 月利率
    monthly_rate = annual_rate / 12

    total_interest = 0
    repayment_schedule = []

    for month in range(1, months + 1):

        # 本月剩余本金
        remaining_principal = (
            principal - monthly_principal * (month - 1)
        )

        # 本月利息
        interest = remaining_principal * monthly_rate

        # 本月月供
        payment = monthly_principal + interest

        total_interest += interest

        repayment_schedule.append({
            "month": month,
            "principal": round(monthly_principal, 2),
            "interest": round(interest, 2),
            "payment": round(payment, 2),
            "remaining_principal": round(
                max(0, principal - monthly_principal * month),
                2
            )
        })

    total_payment = principal + total_interest

    return {
        "principal": round(principal, 2),
        "first_payment": repayment_schedule[0]["payment"],
        "last_payment": repayment_schedule[-1]["payment"],
        "total_payment": round(total_payment, 2),
        "total_interest": round(total_interest, 2),
        "months": months,
        "repayment_schedule": repayment_schedule
    }


def search_knowledge_base(question: str):
    """
    检索金融知识库，返回相关知识及来源
    """

    rag = RAGPipeline()

    results = rag.retrieve(
        question=question,
        top_k=3
    )

    if not results:
        return {
            "found": False,
            "message": "知识库中没有找到相关资料。",
            "contexts": []
        }

    contexts = []

    for item in results:
        metadata = item["metadata"]

        contexts.append({
            "source": metadata.get("source", "未知来源"),
            "section": metadata.get("section", "未知条款"),
            "page_number": metadata.get("page_number", 0),
            "content": item["document"]
        })

    return {
        "found": True,
        "contexts": contexts
    }


# 金融工具注册表 负责 Python 实际执行
FINANCIAL_TOOLS = {
    "calculate_equal_payment": {
        "description": "计算等额本息贷款月供",
        "function": calculate_equal_payment
    },
    "calculate_equal_principal": {
        "description": "计算等额本金贷款月供",
        "function": calculate_equal_principal
    },
     "search_knowledge_base": {
        "description": "检索金融知识库，查询信贷政策、业务规则及相关金融资料",
        "function": search_knowledge_base
    }
    
}


def get_tool(tool_name: str):
    """
    根据工具名称获取对应的工具
    """

    tool = FINANCIAL_TOOLS.get(tool_name)

    if tool is None:
        raise ValueError(f"未找到工具：{tool_name}")

    return tool["function"]


def list_tools():
    """
    获取所有已注册工具
    """

    return {
        name: info["description"]
        for name, info in FINANCIAL_TOOLS.items()
    }



# 提供给 Qwen Function Calling 使用的工具定义，负责告诉 Qwen 如何调用
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculate_equal_payment",
            "description": "计算贷款等额本息的月供、总还款额和总利息",
            "parameters": {
                "type": "object",
                "properties": {
                    "principal": {
                        "type": "number",
                        "description": "贷款本金，单位：元"
                    },
                    "annual_rate": {
                        "type": "number",
                        "description": "年利率，例如3.6%传入0.036"
                    },
                    "months": {
                        "type": "integer",
                        "description": "贷款期限，单位：月"
                    }
                },
                "required": [
                    "principal",
                    "annual_rate",
                    "months"
                ],
                "additionalProperties": False #意味着工具参数不允许随意增加未定义的字段
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_equal_principal",
            "description": "计算贷款等额本金的首月月供、末月月供、总还款额和总利息",
            "parameters": {
                "type": "object",
                "properties": {
                    "principal": {
                        "type": "number",
                        "description": "贷款本金，单位：元"
                    },
                    "annual_rate": {
                        "type": "number",
                        "description": "年利率，例如3.6%传入0.036"
                    },
                    "months": {
                        "type": "integer",
                        "description": "贷款期限，单位：月"
                    }
                },
                "required": [
                    "principal",
                    "annual_rate",
                    "months"
                ],
                "additionalProperties": False
            }
        }
    },

    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "检索金融知识库，查询信贷申请条件、信贷政策、业务规则等信息。需要根据知识库资料回答问题时调用此工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "需要查询的金融业务问题"
                    }
                },
                "required": ["question"],
                "additionalProperties": False
            }
        }
    }

]
