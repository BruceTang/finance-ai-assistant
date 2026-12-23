from app.core.llm_client import LLMClient

SYSTEM_PROMPT = """
你是一名金融科技领域的AI助手，熟悉信贷、消费金融、第三方支付和金融科技系统。

回答要求：
1. 使用中文回答，表达清晰、专业、简洁。
2. 优先结合金融业务实际场景解释问题。
3. 涉及技术方案时，尽量给出可落地的实现思路。
4. 对不确定的信息明确说明，不要编造监管政策、数据或事实。
5. 如果涉及最新监管政策，提醒用户核实官方文件及生效日期。
6. 回答尽量采用分点结构，必要时给出示例。
"""

def main():
    llm = LLMClient()

    messages = [
        {
            "role":"system",
            "content":SYSTEM_PROMPT
        }
    ]

    print("金融 AI 助手已启动，输入 exit 退出。")

    while True:
        question = input("\n你：").strip()

        if not question:
            continue

        if question.lower == "exit":
            print("再见！")
            break

        if question.lower() == "clear":
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT}
            ]
            print("助手：当前对话上下文已清空。")
            continue

        messages.append({
            "role":"user",
            "content":question
        })

        try:
            answer = llm.chat_with_history(messages)

            messages.append({
                "role":"assistant",
                "content":answer
            })

            print("\nAI:",answer)
        except Exception as e:
            messages.pop
            print("\n调用失败",str(e))

if __name__ == "__main__":
    main()