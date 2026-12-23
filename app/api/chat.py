from fastapi import APIRouter
from pydantic import BaseModel,Field

from app.services.chat_service import ChatService

# 创建路由 相当于 Java Spring MVC 中对 Controller 路由的组织管理
router = APIRouter()

# 初始化问答服务
chat_service = ChatService()

#定义请求参数 相当于 Java 中定义一个接收请求参数的 DTO。
class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        description="用户提出的金融业务问题"
    )

# 定义问答接口
@router.post("/chat")
def chat(request: ChatRequest):
     # 获取用户问题
    question = request.question

    # 调用 Service 处理业务
    result = chat_service.chat(question)

    # 返回问答结果
    return {
        "question": question,
        "answer": result["answer"],
        "sources": result["sources"]
    }