# 口腔诊疗知识助手

一个基于 LangChain + LangGraph 的 RAG 问答系统，支持单轮问答与带记忆的多轮对话。给定口腔健康类问题，系统从知识库检索相关资料，经相关性判定后生成带引用来源的回答；无关问题礼貌拒答。

## 功能

- **混合检索**：稠密向量（语义相似）+ BM25（关键词命中）两路召回，用 RRF 按名次融合，兼顾语义理解与专有名词的精确匹配
- **RAG 问答链路**：检索 → 相关性判定 → 生成 → 引用溯源，低于阈值的问题直接拒答，避免编造
- **多轮对话**：基于 `MessagesState` + `InMemorySaver`，按 `thread_id` 隔离会话记忆
- **问题改写**：追问（如"那大概要花多少钱呢"）会先结合对话历史补全省略的主语，再进行检索
- **流式输出**：FastAPI 提供 SSE 流式接口，前端逐字渲染

## 技术栈

LangChain · LangGraph · FastAPI · DashScope Embeddings · DeepSeek Chat · InMemoryVectorStore · SQLite（可选）

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置密钥：复制 .env.example 为 .env，填入
#    DEEPSEEK_API_KEY 和 DASHSCOPE_API_KEY

# 3. 构建索引（首次运行，之后自动加载 data/vectorstore.pkl）
python -m src.ingest

# 4. 运行测试
python -m unittest discover -s tests -v

# 5. 启动服务
uvicorn src.app:app --host 127.0.0.1 --port 8001
```

启动后：
- 单轮演示：`http://127.0.0.1:8001`
- 多轮对话：`http://127.0.0.1:8001/chat.html`

试试先问「种植牙疼不疼」，再追问「那大概要花多少钱呢」——助手会理解追问指的是种植牙。

## API

| 接口 | 说明 |
|------|------|
| `POST /api/ask` | 单轮问答 |
| `POST /api/ask/stream` | 单轮问答（SSE 流式） |
| `POST /api/retrieve` | 仅返回检索结果，便于调试 |
| `POST /api/chat` | 多轮问答，需传 `thread_id` |
| `POST /api/chat/stream` | 多轮问答（SSE 流式） |
| `GET /api/chat/history?thread_id=xxx` | 查看会话历史 |
| `DELETE /api/chat/history?thread_id=xxx` | 清空会话记忆 |

## 项目结构

```
src/
├── config.py      配置与密钥加载
├── ingest.py      文档切分与向量化建库
├── bm25.py        BM25 稀疏检索（中文 bigram 分词）
├── retrieval.py   混合检索与 RRF / 加权融合
├── agent.py       单轮问答图
├── chat.py        多轮对话图（含问题改写）
└── app.py         FastAPI 服务
kb/                知识库文档（Markdown）
data/              构建好的向量索引
static/            演示前端页面
tests/             单元测试
```

## 关于检索融合

稠密向量的余弦相似度取值在 0~1，BM25 分数没有上界，两者量纲不同，直接加权相加会被 BM25 主导。RRF（Reciprocal Rank Fusion）不看分数本身、只看名次：对每篇文档在两路检索中的名次 `r`，累加 `1/(k+r)`（k=60）。两路地位平等，实现简单，是本项目的默认融合策略；也支持通过 `ranker_type="weighted"` 切换为加权融合。

## 数据说明

`kb/` 中的文档为**演示用的模拟数据**（口腔健康科普常识），不含真实病例或患者信息，仅用于验证 RAG 全链路。真实业务场景中，这部分应替换为门诊的诊疗规范与病例库；数据可通过 SQL 查询取出后切分，接入同一条索引流水线。真实病例涉及隐私，生产环境需做脱敏处理。
