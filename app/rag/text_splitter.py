
import re


def split_text(
    text: str,
    chunk_size: int = 300,
    overlap: int = 50
) -> list[dict]:
    """
    按 Markdown 标题和政策条款切分文本，并保留 PDF 页码。

    支持：
    1. Markdown 一级标题和二级标题
    2. 中文政策条款，例如：第一条：申请人必须年满18周岁。
    3. 阿拉伯数字政策条款，例如：第1条：申请人必须年满18周岁。

    每个 Chunk 包含：
    section：所属章节或政策条款
    content：具体文本内容
    page_number：PDF 页码，Markdown 文档为 None

    如果某个条款过长，再按照 chunk_size 拆分，
    拆分后的 Chunk 保留相同的 section 和 page_number。
    """

    # 0. 参数校验
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须大于等于 0，且小于 chunk_size")

    # 1. 识别 PDF 页码标记
    page_pattern = re.compile(r"--- 第 (\d+) 页 ---")

    page_matches = list(page_pattern.finditer(text))

    # 2. 提取每一页的文本和页码
    pages = []

    if page_matches:
        for index, match in enumerate(page_matches):
            start = match.end()

            end = (
                page_matches[index + 1].start()
                if index + 1 < len(page_matches)
                else len(text)
            )

            page_number = int(match.group(1))
            page_content = text[start:end]

            pages.append({
                "page_number": page_number,
                "content": page_content
            })

    else:
        # Markdown 文档没有 PDF 页码
        pages.append({
            "page_number": None,
            "content": text
        })

    # 3. 识别 Markdown 标题和政策条款
    section_pattern = re.compile(
        r"^[ \t]*#{1,2}[ \t]*(?P<md_title>.+?)[ \t]*$"
        r"|^[ \t]*(?P<article>第[一二三四五六七八九十百千万零〇\d]+条)"
        r"[：:、]?[ \t]*(?P<article_content>.*?)[ \t]*$",
        re.MULTILINE
    )

    chunks = []

    for page in pages:

        page_number = page["page_number"]
        page_content = page["content"]

        section_matches = list(
            section_pattern.finditer(page_content)
        )

        sections = []

        # 4. 根据标题类型提取章节和正文
        if section_matches:

            for index, match in enumerate(section_matches):

                # 当前标题属于 Markdown 标题还是政策条款
                if match.group("md_title") is not None:

                    section = match.group("md_title").strip()

                    # Markdown 标题后面的正文
                    inline_content = ""

                else:

                    section = match.group("article").strip()

                    # 政策条款标题同行的正文
                    inline_content = (
                        match.group("article_content") or ""
                    ).strip()

                # 计算当前标题后面正文的范围
                start = match.end()

                end = (
                    section_matches[index + 1].start()
                    if index + 1 < len(section_matches)
                    else len(page_content)
                )

                following_content = page_content[start:end].strip()

                # 将同行正文和后续正文合并
                content_parts = []

                if inline_content:
                    content_parts.append(inline_content)

                if following_content:
                    content_parts.append(following_content)

                content = "\n".join(content_parts).strip()

                if content:
                    sections.append((section, content))

        else:

            # 没有 Markdown 标题和政策条款时，使用默认章节
            if page_content.strip():
                sections.append((
                    "未分类章节",
                    page_content.strip()
                ))

        # 5. 长条款进一步按照 chunk_size 切分
        for section, content in sections:

            start_index = 0

            while start_index < len(content):

                end_index = start_index + chunk_size

                chunk_content = content[start_index:end_index]

                if chunk_content.strip():

                    chunks.append({
                        "section": section,
                        "content": chunk_content.strip(),
                        "page_number": page_number
                    })

                if end_index >= len(content):
                    break

                start_index = end_index - overlap

    return chunks


if __name__ == "__main__":

    from app.rag.document_loader import load_document

    file_path = "data/raw/day8_test_policy.md"

    content = load_document(file_path)

    chunks = split_text(content)

    print(f"总共生成 {len(chunks)} 个 Chunk")

    for index, chunk in enumerate(chunks):

        print(f"\n========== Chunk {index} ==========")
        print("所属条款：", chunk["section"])
        print("PDF 页码：", chunk["page_number"])
        print("内容：", chunk["content"])
