# 金融 AI 智能助手（Finance AI Assistant）

一个基于大语言模型（LLM）、RAG 和 AI Agent 构建的金融智能助手，主要面向信贷业务场景，实现信贷政策知识问答、知识库管理和贷款还款计算。

项目采用 Python 开发，通过 FastAPI 提供 REST API 服务，使用 Qwen 大语言模型提供自然语言理解和生成能力，结合 ChromaDB 实现知识库向量检索。

## 一、项目介绍

### 1.1 项目目标

构建一个能够理解金融业务问题、检索金融政策资料、调用金融计算工具的智能助手。

主要解决以下问题：

- 金融政策资料分散，人工查找效率低。
- 通用大模型容易产生幻觉，回答缺少可靠依据。
- 贷款计算需要准确的数学结果，不能完全依赖大模型生成。
- 需要将 AI 能力封装为标准 API，方便业务系统集成。

### 1.2 核心功能

| 功能模块 | 功能说明 |
|---|---|
| 大模型接入 | 接入 Qwen 大语言模型 |
| RAG 知识库 | 支持 PDF、Markdown 文档解析、切分、向量化和检索 |
| 金融知识问答 | 基于知识库检索结果回答信贷政策问题 |
| 来源追溯 | 返回回答对应的文件、条款和页码信息 |
| AI Agent | 根据用户问题自主选择和调用工具 |
| 金融计算工具 | 支持等额本息、等额本金贷款计算 |
| 知识库管理 | 支持文档上传和知识库导入 |
| API 服务 | 基于 FastAPI 对外提供服务 |
| 可靠性控制 | 检索相关性判断、证据充分性判断和无依据拒答 |

## 二、技术架构

### 2.1 技术栈

| 技术 | 用途 |
|---|---|
| Python | 后端开发语言 |
| Qwen | 大语言模型 |
| OpenAI-compatible API | 大模型 API 调用 |
| FastAPI | REST API 服务框架 |
| ChromaDB | 向量数据库 |
| RAG | 金融知识检索增强生成 |
| Agent / Function Calling | 智能工具调用 |
| PyPDF | PDF 文档解析 |
| VS Code | 开发与调试工具 |

### 2.2 整体架构

```text
                  用户
                   |
                   v
             FastAPI 接口层
                   |
                   v
              ChatService
                   |
                   v
              FinanceAgent
                   |
          +--------+--------+
          |                 |
          v                 v
      RAG 检索工具       金融计算工具
          |                 |
          v                 v
      RAGPipeline       Loan Calculator
          |
          v
      ChromaDB
          |
          v
      金融知识库

                   |
                   v
               Qwen LLM
                   |
                   v
              最终回答
                   |
                   v
          answer + sources
```

## 三、核心业务流程

### 3.1 金融知识问答

1. 用户提交金融政策问题。
2. FinanceAgent 判断是否需要调用知识库检索工具。
3. RAGPipeline 根据问题检索相关知识片段。
4. RelevanceChecker 判断检索内容的相关性和证据充分性。
5. 将有效检索内容交给大模型生成回答。
6. Agent 收集知识来源。
7. API 返回回答及来源信息。

### 3.2 贷款计算

1. 用户提交贷款本金、年利率、期限和还款方式。
2. Agent 判断需要调用贷款计算工具。
3. 执行等额本息或等额本金计算。
4. 将精确计算结果交给大模型组织语言。
5. 返回计算结果。

### 3.3 知识库导入

1. 用户上传 PDF 或 Markdown 文件。
2. 系统解析文档内容。
3. 对文档进行 Chunk 切分。
4. 生成文本向量。
5. 将向量及元数据保存到 ChromaDB。
6. 后续通过 RAG 检索知识库内容。

## 四、项目结构

```text
finance-ai-assistant/
│
├── app/
│   ├── api/                      # API 接口层
│   │   ├── chat.py               # 智能问答接口
│   │   └── upload.py             # 文档上传接口
│   │
│   ├── agent/                    # AI Agent
│   │   ├── agent.py              # Agent 核心逻辑
│   │   └── tools.py              # 工具定义与执行
│   │
│   ├── core/                     # 核心基础设施
│   │   ├── config.py             # 配置管理
│   │   ├── exceptions.py         # 自定义异常
│   │   └── llm_client.py         # 大模型客户端
│   │
│   ├── rag/                      # RAG 知识库模块
│   │   ├── document_loader.py    # 文档加载与解析
│   │   ├── embedding_client.py   # 文本向量化
│   │   ├── text_splitter.py      # 文本切分
│   │   ├── vector_store.py       # 向量数据库操作
│   │   ├── knowledge_manager.py  # 知识库管理
│   │   ├── rag_pipeline.py       # RAG 检索流程
│   │   └── relevance_checker.py  # 检索相关性与证据判断
│   │
│   ├── services/                 # 业务服务层
│   │   └── chat_service.py       # 问答业务服务
│   │
│   └── main.py                   # FastAPI 应用入口
│
├── data/
│   ├── raw/                      # 原始知识库文档
│   └── chroma/                   # ChromaDB 本地数据
│
├── .vscode/
│   └── launch.json               # VS Code 调试配置
│
├── .env                          # 本地环境变量，不提交
├── requirements.txt              # Python 依赖
├── test_function_calling.py      # Function Calling 测试
├── main.py                       # 项目测试入口
└── README.md                     # 项目说明
```

### 目录说明

- `app/api`：接收外部 HTTP 请求。
- `app/services`：组织业务流程，协调 Agent。
- `app/agent`：负责意图判断、工具选择和工具执行。
- `app/rag`：负责文档处理、向量检索和证据判断。
- `app/core`：负责模型客户端、系统配置和异常处理。
- `data/raw`：保存待导入的金融业务文档。
- `data/chroma`：保存本地向量数据库数据。

## 五、环境配置

### 5.1 环境要求

- Python 3.10+
- Qwen API Key
- macOS / Linux / Windows

### 5.2 安装依赖

```bash
git clone <your-repository-url>

cd finance-ai-assistant

python3 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt
```

### 5.3 配置环境变量

在项目根目录创建 `.env` 文件：

```env
# DashScope API 配置
DASHSCOPE_API_KEY=你的API_KEY
DASHSCOPE_BASE_URL=你的API_BASE_URL
DASHSCOPE_MODEL=你的模型名称

# Embedding 模型配置（可选）
DASHSCOPE_EMBEDDING_MODEL=text-embedding-v3

# LLM 请求配置（可选）
LLM_TIMEOUT=60
LLM_MAX_RETRIES=2
```

**配置项说明：**

| 环境变量 | 是否必填 | 默认值 | 说明 |
|---|---|---|---|
| DASHSCOPE_API_KEY | 是 | 无 | DashScope API Key |
| DASHSCOPE_BASE_URL | 是 | 无 | 大模型 API 地址 |
| DASHSCOPE_MODEL | 是 | 无 | 大模型名称 |
| DASHSCOPE_EMBEDDING_MODEL | 否 | text-embedding-v3 | 文本向量模型 |
| LLM_TIMEOUT | 否 | 60 | LLM 请求超时时间（秒） |
| LLM_MAX_RETRIES | 否 | 2 | LLM 最大重试次数 |

项目启动时会自动加载 `.env`，并检查三个必填配置项是否存在。

注意：`.env` 包含敏感 API Key，不要提交到 Git 仓库。建议通过 `.env.example` 提供不含真实密钥的配置模板。

## 六、启动项目

在项目根目录执行：

```bash
uvicorn app.main:app --reload
```

启动成功后访问：

```text
http://127.0.0.1:8000/docs
```

可以通过 Swagger UI 调试接口。

## 七、API 接口说明

### 7.1 智能问答

**接口：**

`POST /api/chat`

**请求示例：**

```json
{
  "question": "信贷申请人需要满足哪些基本条件？"
}
```

**返回示例：**

```json
{
  "answer": "信贷申请人需要满足以下基本条件……",
  "sources": [
    {
      "source": "demo_credit_policy.md",
      "section": "第一条：申请基本条件",
      "page_number": -1
    }
  ]
}
```

说明：

- answer：大模型生成的回答。
- sources：回答使用的知识库来源。
- Markdown 文档没有 PDF 页码时，page_number 为 -1。
- 不需要知识库的纯计算问题，sources 返回空数组。

### 7.2 文档上传

**接口：**

`POST /api/upload`

**请求方式：**

multipart/form-data

**支持文件：**

- PDF
- Markdown（MD）

上传成功后，系统将文档导入知识库，供后续问答使用。

## 八、功能测试

目前已完成以下核心场景验证：

| 测试场景 | 验证结果 |
|---|---|
| 信贷政策知识问答 | 通过 |
| 知识库来源返回 | 通过 |
| PDF 文档导入 | 通过 |
| Markdown 文档导入 | 通过 |
| 等额本息计算 | 通过 |
| 等额本金计算 | 通过 |
| Agent 工具调用 | 通过 |
| Agent + RAG 融合 | 通过 |
| 无相关知识时拒答 | 通过 |
| 证据不足时拒答 | 通过 |
| FastAPI 问答接口 | 通过 |
| 文档上传接口 | 通过 |

## 九、项目特点

1. **RAG 增强知识可靠性**：使用金融业务资料作为回答依据，降低通用大模型幻觉风险。
2. **Agent 工具调用**：根据用户意图选择知识检索或金融计算工具。
3. **答案来源可追溯**：返回引用文件、条款及页码。
4. **证据充分性判断**：对于知识库无法支持的问题，不直接编造答案。
5. **分层工程架构**：区分 API、Service、Agent、RAG 和工具模块，便于后续扩展。

## 十、后续规划

- 优化 RAG 检索准确率。
- 支持更多金融业务文档和知识库。
- 优化多轮对话和上下文管理。
- 增加更多金融业务工具。
- 完善日志、监控和自动化测试。
- 增加用户认证及权限控制。
- 探索金融业务场景下的智能审核和风险分析。

---

**项目名称：** Finance AI Assistant

**项目版本：** V1.0

**项目状态：** 核心功能开发及 API 集成测试已完成

