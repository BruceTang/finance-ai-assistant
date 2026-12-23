import chromadb
from typing import Optional

class VectorStore:

    def __init__(self,persist_path = "data/chroma"):
        # 创建持久化向量数据库
        self.client = chromadb.PersistentClient(
            path=persist_path
        )

        # 创建或获取金融政策知识库
        # 指定了底层 HNSW 索引计算相似度时使用余弦距离（Cosine）。在金融信贷政策这种语义检索场景下，余弦相似度比默认的欧氏距离（L2）更准确
        self.collection = self.client.get_or_create_collection(
            name="credit_policy",
            metadata={"hnsw:space":"cosine"}
        )

    def add_documents(
        self,
        chunks: list[dict],
        embeddings: list[list[float]],
        source: str,
        file_hash: Optional[str] = None,  # 联合类型，类型为str或None，默认值是None
        version: Optional[str] = None
    ):
        """
        保存文本、向量和元数据  

        chunks 中每个元素包含：
        section：所属政策条款
        content：具体文本内容
        """

        if len(chunks) != len(embeddings):
            raise ValueError("Chunk 数量与 Embedding 数量不一致")

        documents = [
            chunk["content"]
            for chunk in chunks
        ]

        version_prefix = f"{source}_{version}" if version else source
        ids = [
            f"{version_prefix}_{i}"
            for i in range(len(chunks))
        ]

        # [{'source': 'demo_credit_policy', 'chunk_index': 0}, {'source': 'demo_credit_policy', 'chunk_index': 1}]
        metadatas = [
            {
                "source": source,
                "chunk_index": i,
                "section": chunk["section"],
                "page_number": (
                    chunk["page_number"]
                    if chunk["page_number"] is not None
                    else -1
                ),
                **({"file_hash":file_hash} if file_hash else {}), # 字典解包 **{"file_hash": "abc123"}，相当于在当前的字典里直接写了一行 "file_hash": "abc123"
                **({"version": version} if version else {})
            }
            for i, chunk in enumerate(chunks)
        ]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"成功保存 {len(documents)} 个文本块")

    def find_source_by_hash(self,source: str,file_hash: str):
        """
        仅在指定来源中检查文件哈希
        """
        result = self.collection.get(
            where={"source": source},
            include=["metadatas"]
        )

        for metadata in result["metadatas"]:
            if metadata.get("file_hash") == file_hash:
                return source

        return None

    def delete_by_source_and_version(
            self, 
            source: str,
            version: str
    ):
        """
        删除指定来源文档的全部 Chunk
        """
        result = self.collection.get(
            where={
                "$and":[
                    {"source": source},
                    {"version":version}
                ]
            },
            include=["metadatas"]
        )

        count = len(result["ids"])

        if count > 0:
            self.collection.delete(
                 where={
                        "$and":[
                            {"source": source},
                            {"version":version}
                        ]
                    }
            )

        print(f"已删除来源 {source} 的 {count} 个 Chunk")
        return count

    def get_versions_by_source(self, source: str):
        """
        获取指定来源的所有版本
        """
        result = self.collection.get(
            where={"source": source},
            include=["metadatas"]
        )

        versions = set()

        for metadata in result["metadatas"]:
            version = metadata.get("version")

            if version:
                versions.add(version)

        return versions

    def delete_legacy_by_source(self, source: str):
        """
        删除指定来源中没有版本号的历史记录
        """
        result = self.collection.get(
            where={"source": source},
            include=["metadatas"]
        )

        legacy_ids = [
            record_id
            for record_id, metadata in zip(
                result["ids"],
                result["metadatas"]
            )
            if not metadata.get("version")
        ]

        if legacy_ids:
            self.collection.delete(ids=legacy_ids)

        print(
            f"已删除来源 {source} 的旧格式记录：{len(legacy_ids)} 个"
        )

        return len(legacy_ids)

    def has_legacy_by_source(self, source: str) -> bool:
        """
        判断指定来源是否存在没有版本号的历史记录
        """
        result = self.collection.get(
            where={"source": source},
            include=["metadatas"]
        )

        return any(
            not metadata.get("version")
            for metadata in result["metadatas"]
        )

    def count_by_source_and_version(
        self,
        source: str,
        version: str
    ):
        """
        统计指定来源、指定版本的 Chunk 数量
        """
        result = self.collection.get(
            where={
                "$and": [
                    {"source": source},
                    {"version": version}
                ]
            },
            include=["metadatas"]
        )

        return len(result["ids"])

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        distance_threshold: float = 0.35
    ):
        """
        根据问题向量检索相关文本

        distance_threshold：
        最大允许的余弦距离，超过阈值的结果会被过滤。
        """

        count = self.collection.count()

        if count == 0:
            return []

        result = self.collection.query(
            # ChromaDB 的底层 API 签名强制要求 query_embeddings 必须是一个二维数组
            query_embeddings=[query_embedding], 
            # 防止用户要求查 Top 5，但库里只有 3 条数据时报错
            n_results=min(top_k, count),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        # 通过 [0][i] 提取出第一个查询向量对应的第 i 条结果，最后用列表推导式拼装成一个清晰的 List[Dict]
        results = [
            {
                "document": result["documents"][0][i],
                "metadata": result["metadatas"][0][i],
                "distance": result["distances"][0][i]
            }
            for i in range(len(result["documents"][0]))
        ]

        # 只保留距离小于等于阈值的结果
        filtered_results = [
            item
            for item in results
            if item["distance"] <= distance_threshold
        ]

        # 第二层：根据文档内容去重
        # (由于 ChromaDB 返回结果通常按照距离从小到大排列，因此重复内容会优先保留距离较小的版本)
        unique_results = []
        seen_documents = set()

        for item in filtered_results:
            # str.split() 方法不传入任何参数时，它会触发一种特殊的“智能分割”模式，会自动识别并丢弃所有的空白字符（包括空格、制表符 \t、换行符 \n 等），并将分割后的有效文本片段作为一个列表返回
            document = "".join(item["document"].split())

            if document in seen_documents:
                continue

            seen_documents.add(document)
            unique_results.append(item)

        return unique_results


if __name__ == "__main__":
    from app.rag.document_loader import load_document
    from app.rag.text_splitter import split_text
    from app.rag.embedding_client import EmbeddingClient

    # 1. 加载金融政策文档
    content = load_document(
        # "data/raw/demo_credit_policy.md"
        "data/raw/demo_credit_policy.pdf"
    )

    # 2. 按条款切分
    chunks = split_text(content)
    print(f"文档切分完成，共 {len(chunks)} 个 Chunk")

    # 3. 提取正文
    documents = [
        chunk["content"]
        for chunk in chunks
    ]

    # 4. 调用 Embedding 模型
    embedding_client = EmbeddingClient()
    embeddings = embedding_client.embed(documents)
    print("文本向量化完成")

    # 4. 保存到 ChromaDB
    vector_store = VectorStore()
    vector_store.add_documents(
        chunks=chunks,
        embeddings=embeddings,
        source="demo_credit_policy"
    )

    # 5. 测试语义检索
    question = "信贷申请人需要满足哪些基本条件？"
    # question = "贷后如何管理？"

    query_embedding = embedding_client.embed(
        [question]
    )[0]

    results = vector_store.search(
        query_embedding=query_embedding,
        top_k=3
    )

    print("\n===== 检索结果 =====")

    for index, item in enumerate(results):
        print(f"\n结果 {index + 1}")
        print("来源：", item["metadata"]["source"])
        print("条款：", item["metadata"]["section"])
        print("PDF 页码：", item["metadata"]["page_number"])
        print("Chunk 编号：", item["metadata"]["chunk_index"])
        print("距离：", item["distance"])
        print("内容：", item["document"])