from pathlib import Path
from pypdf import PdfReader

def load_document(file_path: str) -> str:
    """
    读取 Markdown 文档
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"文档不存在:{file_path}")

    suffix = path.suffix.lower();
    if suffix == ".md":
        return path.read_text(encoding="utf-8")

    if suffix == ".pdf":
        reader = PdfReader(str(path))

        pages = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text()
            if text:
                pages.append(
                    f"\n--- 第 {page_number} 页 ---\n{text}"
                )
        # 把列表中的多个字符串合并成一个字符串
        return "\n".join(pages)
    else:
        raise ValueError(f"暂不支持的文件格式：{suffix}")
        

if __name__ == "__main__":
    file_path = "data/raw/demo_credit_policy.pdf"

    content = load_document(file_path)

    print("文档加载成功！")
    print("提取字符数：", len(content))
    print("\n文档内容预览：")
    print(content[:500])