import logging

from fastapi import FastAPI,HTTPException,Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.api.chat import router as chat_router
from app.api.upload import router as upload_router
from app.core.exceptions import AppException

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# 创建 FastAPI 应用
app = FastAPI(
    title="金融 AI 助手",
    description="基于 RAG 的金融知识智能问答系统",
    version="1.0.0"
)

# 1. 处理自定义业务异常
@app.exception_handler(AppException)
async def app_exception_handler(
    request: Request,
    exc: AppException
):
    logger.error(
        "业务异常：%s，异常编码：%s",
        exc.message,
        exc.code
    )

    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": exc.code,
            "message": exc.message,
            "data": None
        }
    )


# 2. 处理 FastAPI HTTP 异常
@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request,
    exc: HTTPException
):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "code": exc.status_code,
            "message": str(exc.detail),
            "data": None
        }
    )


# 3. 处理请求参数校验异常
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):
    return JSONResponse(
        status_code=422,
        content={
            "code": 42200,
            "message": "请求参数校验失败",
            "data": None
        }
    )


# 4. 处理未预期的系统异常
@app.exception_handler(Exception)
async def global_exception_handler(
    request: Request,
    exc: Exception
):
    logger.exception("系统发生未预期异常")

    return JSONResponse(
        status_code=500,
        content={
            "code": 50000,
            "message": "系统内部错误，请稍后重试",
            "data": None
        }
    )

@app.get("/")
def home():
    return {
        "message": "金融 AI 助手 API 服务运行正常"
    }


# 注册问答路由
app.include_router(chat_router, prefix="/api")
app.include_router(upload_router, prefix="/api")