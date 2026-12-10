# 口腔诊疗知识助手 · 教程版

> 这个项目是**用你 B 站课程里学过的组件重写的 RAG 问答系统**。
> 每一行代码都能在你学过的第 4 章（RAG）和第 5 章（LangGraph）里找到对应。
> 与你另一个项目 `dental-rag-assistant` 的区别：那个是手写底层实现（更难、更显功力），这个是教程封装写法（更易读、更好讲）。

---

## 一、这个项目和教程的对应关系（重点看这里）

### 第 4 章 RAG → 建索引和检索

| 你学的课 | 课程里的写法 | 本项目对应代码 |
|---------|------------|--------------|
| 01 文档加载器 | `PyPDFLoader` 读 PDF | `ingest.py` 读 `kb/*.md`（这里是 Markdown，所以直接用 `read_text()`） |
| 04 结构感知切分 | `MarkdownHeaderTextSplitter(headers_to_split_on=...)` | `ingest.py` 的 `split_all_docs()`，一模一样的组件 |
| 05 向量化 | `DashScopeEmbeddings(model=...)` / `embed_query()` | `ingest.py` 的 `build_store()`，用 `text-embedding-v4` |
| 06 VectorStore | `InMemoryVectorStore(embeddings)` + `add_documents()` + `similarity_search_with_score()` | `ingest.py` 建库、`retrieval.py` 检索，一模一样的组件 |
| 09 Milvus 混合检索 | `BM25BuiltInFunction` + `ranker_type="rrf"` | 本项目简化了，只用向量检索（见下方"说明"） |

### 第 5 章 LangGraph → 问答编排

| 你学的课 | 课程里的写法 | 本项目对应代码 |
|---------|------------|--------------|
| 01 Node | `StateGraph(SimpleState)` + `add_node()` | `agent.py` 的 `GraphState` + 四个节点函数 |
| 05 条件边 | `add_conditional_edges("score", router)` | `agent.py` 的 `route_after_grade()`：相关走生成、不相关走拒答 |
| 07 LLM 调用 | `init_chat_model("deepseek...")` | `agent.py` 的 `generate_node()` |
| 07 Agentic RAG | 检索作为工具，让模型自己决定调用 | 本项目用固定的图（retrieve→grade→generate），更可控、更快 |
| 08 消息历史 | `MessagesState` 保存消息列表 | `chat.py` 的 `ChatState` 继承 `MessagesState` |
| 09 会话记忆 | `InMemorySaver` + `thread_id` | `chat.py` 的 `build_chat_graph()` + `make_config()`，一模一样的组件 |

### 教程没教、但多加的一步：问题改写（rewrite）

多轮 RAG 有个经典坑：用户追问「那大概要花多少钱呢」，如果直接拿这句话去检索，
什么也搜不到——因为它依赖上一轮的「种植牙」。

`chat.py` 的 `rewrite_node()` 在检索前先结合聊天历史，把追问还原成
「种植牙大概要花多少钱」再检索。第一轮没有历史时跳过改写，不浪费 LLM 调用。

**踩过的坑（真实调试记录，面试可讲）**：最初改写时把助手的历史回答也传给了改写模型，
结果实测把「种植牙大概要花多少钱」错误改写成「根管治疗大概要花多少钱」——
因为助手回答里顺带提了根管治疗，这些词干扰了判断。
修复：改写时只保留用户的历史提问。指代（「那」「它」）指向的是用户问过的主体，
助手回答不仅没用，反而是噪声源。修完实测改写正确，答案也不再跑题。

**一句话**：你学的每一个知识点，这个项目里都用了。你不是在"做新东西"，是在"把学过的零件组装成整机"。多轮对话是在教程 09 课基础上加了一个生产环境必备的改写步骤。

---

## 二、项目结构

```
dental-rag-course/
├── src/
│   ├── config.py      配置：路径、模型名、阈值（教程的 load_dotenv 在这里）
│   ├── ingest.py      建索引：切分 → 向量化 → 存 VectorStore（04/05/06 课）
│   ├── retrieval.py   检索：similarity_search_with_score（06 课）
│   ├── agent.py       单轮 LangGraph 图：State + Node + 条件边（第5章）
│   ├── chat.py        多轮对话图：MessagesState + 会话记忆 + 问题改写（08/09 课）
│   └── app.py         FastAPI 服务：单轮问答 / 多轮对话 / SSE 流式 / 检索调试
├── kb/                5 篇口腔科普 Markdown（模拟知识库，见"数据说明"）
├── data/              vectorstore.pkl（建好的向量索引）
├── static/
│   ├── index.html     单轮演示页面
│   └── chat.html      多轮对话演示页面（带会话记忆）
├── tests/             10 个单元测试（单轮 5 + 多轮 5）
└── requirements.txt
```

### 接口一览

| 接口 | 用途 |
|------|------|
| `POST /api/ask` | 单轮同步问答 |
| `POST /api/ask/stream` | 单轮流式问答（SSE） |
| `POST /api/retrieve` | 只返回检索结果，调试用 |
| `POST /api/chat` | 多轮同步问答，带 `thread_id` |
| `POST /api/chat/stream` | 多轮流式问答，逐 token 输出 |
| `GET /api/chat/history?thread_id=xxx` | 查看某会话记住的对话历史 |
| `DELETE /api/chat/history?thread_id=xxx` | 清空某会话记忆 |

## 三、怎么跑

```bash
# 1. 装依赖（你的环境已经全有了，这步可跳过）
pip install -r requirements.txt

# 2. 复制 .env.example 为 .env，填入 DEEPSEEK_API_KEY 和 DASHSCOPE_API_KEY

# 3. 建索引（第一次才需要；之后会自动加载 data/vectorstore.pkl）
python -m src.ingest

# 4. 跑测试
python -m unittest discover -s tests -v

# 5. 启动服务
uvicorn src.app:app --host 127.0.0.1 --port 8001
# 单轮演示：http://127.0.0.1:8001
# 多轮演示：http://127.0.0.1:8001/chat.html
```

**多轮对话怎么试**：打开 `/chat.html`，先问「种植牙疼不疼」，再追问「那大概要花多少钱呢」。
你会看到助手把追问理解成「种植牙大概要花多少钱」——这就是问题改写生效了。
点右上角「查看记忆」能看到 AI 记住的完整对话历史。

## 四、数据说明（面试务必如实讲）

`kb/` 里的 5 篇文档是**我构造的模拟知识库**（口腔科普常识），不是真实病例、也不是实习资料。

**面试正确说法**：
> "知识库是我自己构造的模拟数据，用来验证 RAG 全流程。真实业务中这部分应接门诊的诊疗规范和病例库——我实习时调研过患者、病例、影像等子系统，知道数据在哪里、该怎么接进来（SQL 查询 → 拼成文本 → 走同一条流水线）。真实病例涉及隐私，需要做脱敏处理。"

## 五、面试怎么讲这个项目

**30 秒版**：
> "我用 LangChain 和 LangGraph 做了一个口腔诊疗知识问答助手。文档按标题切分后用 DashScope 向量化存进 VectorStore；问答时用 LangGraph 编排检索、相关性判定、生成、引用溯源四个节点，无关问题走拒答分支。用 FastAPI 提供同步和流式两种接口，前端逐字显示。我还做了多轮对话版，用 MessagesState 加 InMemorySaver 按 thread_id 保存会话记忆，并加了问题改写解决追问检索的问题。"

**技术亮点（准备好被追问）**：
1. **为什么按标题切分**：保留语义边界，不会把一个问题切到两个块里——对应教程 04 课。
2. **为什么用 VectorStore**：把文字变成向量后，语义相近的问题能匹配到专业文档——对应教程 05/06 课。
3. **为什么用条件边做拒答**：检索分数低于阈值就不调大模型，省钱、避免编造——对应教程第 5 章 05 课。
4. **和 Agentic RAG 的区别**：教程 07 课让模型自己决定调不调检索工具；这里用固定流程，更可控、延迟更低。
5. **多轮对话怎么记住上下文**：用教程 09 课的 MessagesState + InMemorySaver，靠 thread_id 隔离不同会话；只有运行内存，服务重启会丢，生产要换成 Redis/数据库持久化（主动说局限是加分项）。
6. **为什么要做问题改写**：多轮 RAG 的追问（"那要花多少钱"）单独检索会失败，因为省略了主语。先结合历史把追问补成独立问题再检索，第一轮则跳过以省一次 LLM 调用——这是教程没教、但生产必备的一步。

## 六、和另一个项目怎么选

| | `dental-rag-course`（本项目） | `dental-rag-assistant`（手写版） |
|---|---|---|
| 写法 | 教程封装组件，`MarkdownHeaderTextSplitter` 等 | 手写 BM25、RRF、embedding 请求 |
| 代码量 | 少，易读 | 多，复杂 |
| 适合 | 讲清楚"我会用 LangChain/LangGraph" | 讲清楚"我懂底层原理" |
| 检索 | 纯向量检索 | 向量 + BM25 混合 + RRF 融合 |
| 面试建议 | 先讲这个，确保基础扎实 | 再讲这个，展示深度 |

两个都放进 GitHub，面试时先讲教程版，被追问原理时再亮手写版——这是最稳的讲法。
