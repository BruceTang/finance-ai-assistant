import hashlib
import uuid
from pathlib import Path


from app.rag.document_loader import load_document
from app.rag.text_splitter import split_text
from app.rag.embedding_client import EmbeddingClient
from app.rag.vector_store import VectorStore

class KnowledgeManager:

    def __init__(self):
        self.embedding_client = EmbeddingClient()
        self.vector_store = VectorStore()

    def calculate_file_hash(self, file_path: str) -> str:
        """
        计算文件 SHA-256 哈希值
        """
        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:
            for block in iter(lambda: file.read(8192), b""):
                sha256.update(block)

        return sha256.hexdigest()

    def generate_version(self) -> str:
        """
        生成唯一版本号
        """
        return uuid.uuid4().hex[:8]

    def import_document(self, file_path: str, force: bool = False):
        """
        导入单个 PDF 或 Markdown 文档，支持安全版本更新
        """
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"文档不存在：{file_path}")

        if path.suffix.lower() not in [".pdf", ".md"]:
            raise ValueError(f"暂不支持的文件格式：{path.suffix}")

        source = path.name
        file_hash = self.calculate_file_hash(str(path))

        # 1. 检查文件内容是否已经导入
        existing_source = self.vector_store.find_source_by_hash(
            source,
            file_hash
        )

        has_legacy = self.vector_store.has_legacy_by_source(source)
        if existing_source and not has_legacy and not force:
            print(f"跳过重复文档：{path.name}")
            print(f"知识库中已有来源：{existing_source}")
            return "duplicate"

        # 2. 读取并切分文档
        content = load_document(str(path))
        chunks = split_text(content)

        if not chunks:
            print(f"文档没有生成有效 Chunk：{path.name}")
            return "empty"

        # 3. 生成embedding向量
        documents = [
            chunk["content"]
            for chunk in chunks
        ]
        embeddings = self.embedding_client.embed(documents)
        if len(embeddings) != len(chunks):
            raise ValueError("Chunk 数量与 Embedding 数量不一致")

        #4. 生成新版本号
        version = self.generate_version()

        # 5. 写入知识库 不覆盖旧版本
        self.vector_store.add_documents(
            chunks=chunks,
            embeddings=embeddings,
            source=source,
            file_hash=file_hash,
            version=version
        )

        # 6. 验证新版本写入数量
        saved_count = self.vector_store.count_by_source_and_version(source,version)
        if saved_count != len(chunks):
            raise RuntimeError(
                f"新版本写入数量不一致:预期{len(chunks)},实际 {saved_count}"
            )

        
        # 7. 新版本确认成功后，清理其他旧版本
        old_versions = self.vector_store.get_versions_by_source(source)

        for old_version in old_versions:
            if old_version != version:
                self.vector_store.delete_by_source_and_version(
                    source,
                    old_version
                )
        
        # 8. 清理没有版本号的历史记录
        self.vector_store.delete_legacy_by_source(source)
        
        print(f"文档导入成功：{path.name}")
        print(f"版本号：{version}")
        print(f"保存 Chunk 数：{saved_count}")

        return "success"

    def import_directory(self, directory: str):
        """
        批量导入目录中的 PDF 和 Markdown 文档
        """
        directory_path = Path(directory)

        if not directory_path.exists():
            raise FileNotFoundError(f"目录不存在：{directory}")

        files = sorted(
            file
            for file in directory_path.iterdir()
            if file.is_file()
            and file.suffix.lower() in [".pdf", ".md"]
        )

        if not files:
            print("目录中没有找到 PDF 或 Markdown 文档")
            return

        success = 0
        duplicate = 0
        empty = 0
        failed = 0

        for file in files:
            print(f"\n开始处理：{file.name}")

            try:
                result = self.import_document(str(file))

                if result == "success":
                    success += 1
                elif result == "duplicate":
                    duplicate += 1
                elif result == "empty":
                    empty += 1

            except Exception as e:
                failed += 1
                print(f"导入失败：{file.name}")
                print(f"错误原因：{e}")

        print("\n========== 导入统计 ==========")
        print(f"成功：{success}")
        print(f"重复跳过：{duplicate}")
        print(f"空文档：{empty}")
        print(f"失败：{failed}")


if __name__ == "__main__":
    manager = KnowledgeManager()

    manager.import_directory("data/raw")