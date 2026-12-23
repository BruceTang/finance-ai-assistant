from app.agent.agent import FinanceAgent

class ChatService:
    def __init__(self):
        self.agent = FinanceAgent()

    def chat(self,question:str):
        """
        金融 AI 助手问答业务
        """
        result = self.agent.run(question)

        return {
            "answer": result["answer"],
            "sources": result["sources"]
        }

