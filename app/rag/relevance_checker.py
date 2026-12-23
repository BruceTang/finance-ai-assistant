
import json

from app.core.llm_client import LLMClient


class RelevanceChecker:

    def __init__(self):
        self.llm = LLMClient()

    def _check_contexts(self, question, contexts):
        """
        批量判断多条检索资料与用户问题的相关性
        """

        prompt = f"""
你是一名金融知识库检索质量审核助手。

请逐条判断下面的资料是否与用户问题真正相关。

【用户问题】
{question}

【检索资料】
{json.dumps(contexts, ensure_ascii=False)}

判断规则：

1. 判断每条资料是否涉及用户问题所询问的业务主题或具体事项。
2. 只要资料涉及用户询问的主题或事项，即使没有提供完整答案，也应判断为相关。
3. 如果用户询问某项业务条件，资料只提供了该条件的一部分，也应判断为相关。
4. 例如：
   用户问题：申请人的最高年龄是多少？
   检索资料：申请人必须年满18周岁。
   判断：relevant=true，因为资料涉及申请人的年龄条件，
   但没有提供最高年龄，应在后续证据充分性判断中处理。
5. 如果资料只是出现相似词语，但实际业务事项不同，则判断为不相关。
   例如：用户询问审批通过后的放款时限，
   资料却介绍放款后的贷后管理，应判断为不相关。
6. 不要将资料是否包含完整答案作为相关性判断标准。
7. 不要根据资料之外的信息进行推断。
8. 必须对每条资料分别判断，不得遗漏或合并。
9. 每条资料必须保留原始索引 index，确保判断结果与原资料一一对应。

请只返回 JSON，不要输出 Markdown 代码块。

返回格式：
{{
    "results": [
        {{
            "index": 0,
            "relevant": true,
            "reason": "判断理由"
        }}
    ]
}}
"""

        response = self.llm.chat(prompt)

        try:
            result = json.loads(response)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"批量相关性判断结果不是有效 JSON：{response}"
            ) from e

        if not isinstance(result, dict):
            raise ValueError("批量相关性判断结果必须是 JSON 对象")

        results = result.get("results")

        if not isinstance(results, list):
            raise ValueError("results 必须是列表")

        # 检查每条资料的判断结果
        if len(results) != len(contexts):
            raise ValueError(
                f"相关性判断数量不匹配，"
                f"预期 {len(contexts)} 条，实际 {len(results)} 条"
            )

        # 按原始索引整理判断结果
        indexed_results = {}

        for item in results:

            if not isinstance(item, dict):
                raise ValueError("每条判断结果必须是 JSON 对象")

            index = item.get("index")

            if not isinstance(index, int) or isinstance(index, bool):
                raise ValueError("index 必须是整数")

            if index < 0 or index >= len(contexts):
                raise ValueError(f"无效的资料索引：{index}")

            if index in indexed_results:
                raise ValueError(f"重复的资料索引：{index}")

            if not isinstance(item.get("relevant"), bool):
                raise ValueError("relevant 必须是布尔值")

            if not isinstance(item.get("reason"), str):
                raise ValueError("reason 必须是字符串")

            indexed_results[index] = item

        # 检查是否存在遗漏的资料
        if len(indexed_results) != len(contexts):
            raise ValueError("批量相关性判断存在遗漏资料")

        return [
            indexed_results[index]
            for index in range(len(contexts))
        ]

    def check(self, question, contexts):
        """
        批量判断资料相关性，并整体判断证据充分性
        """

        if not contexts:
            return {
                "relevant": False,
                "sufficient": False,
                "reason": "知识库没有检索到相关资料。",
                "relevant_contexts": []
            }

        # 第一步：批量判断相关性
        results = self._check_contexts(
            question,
            contexts
        )

        relevant_contexts = []

        for index, result in enumerate(results):

            if result["relevant"]:
                relevant_contexts.append(contexts[index])

        # 第二步：没有相关资料，直接返回
        if not relevant_contexts:
            return {
                "relevant": False,
                "sufficient": False,
                "reason": "检索到的资料均与用户问题不相关。",
                "relevant_contexts": []
            }

        # 第三步：整体判断证据是否充分
        prompt = f"""
你是一名金融知识库证据充分性审核助手。

请根据用户问题和已经确认相关的资料，
判断这些资料是否足以回答用户问题。

【用户问题】
{question}

【相关资料】
{json.dumps(relevant_contexts, ensure_ascii=False)}

判断规则：

1. 只能使用提供的资料判断，不允许使用模型自身知识补充。
2. 如果问题询问具体金额、比例、期限、数量，而资料没有明确规定，则不充分。
3. 如果资料只提供部分条件，不能推断未提供的条件。
4. 多条资料可以相互补充，但不能凭空推断。
5. 只有所有关键事实均有资料支持，才能判断 sufficient 为 true。

请只返回 JSON，不要输出 Markdown 代码块。

格式：
{{
    "sufficient": true,
    "reason": "判断理由"
}}
"""

        response = self.llm.chat(prompt)

        try:
            result = json.loads(response)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"证据充分性判断结果不是有效 JSON：{response}"
            ) from e

        if not isinstance(result, dict):
            raise ValueError("证据充分性判断结果必须是 JSON 对象")

        if not isinstance(result.get("sufficient"), bool):
            raise ValueError("sufficient 必须是布尔值")

        if not isinstance(result.get("reason"), str):
            raise ValueError("reason 必须是字符串")

        return {
            "relevant": True,
            "sufficient": result["sufficient"],
            "reason": result["reason"],
            "relevant_contexts": relevant_contexts
        }
