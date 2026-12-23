from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.rag.knowledge_manager import KnowledgeManager
from app.core.exceptions import AppException

router = APIRouter()

# 创建知识库管理实例
knowledge_manager = KnowledgeManager()

# 文件保存目录
UPLOAD_DIR = Path("data/raw")

# 自动创建目录
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    # 1. 获取文件名
    filename = Path(file.filename or "").name

    # 2. 校验文件格式
    if Path(filename).suffix.lower() not in [".pdf", ".md"]:
        raise HTTPException(
            status_code=400,
            detail="仅支持 PDF 和 Markdown 文件"
        )

    # 3. 保存文件
    file_path = UPLOAD_DIR / filename

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="上传文件不能为空"
            )

        file_path.write_bytes(content)

        # 4. 导入知识库
        result = knowledge_manager.import_document(
            str(file_path)
        )

        return {
            "filename": filename,
            "status": result,
            "message": "文档处理完成"
        }

    except HTTPException:
        raise

    except Exception as e:
        raise AppException(
            message="文档导入失败，请检查文件内容或稍后重试",
            code=50001,
            status_code=500
        )

    finally:
        await file.close()