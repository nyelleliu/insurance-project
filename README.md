# LangGraph 多智能体编排系统（Java + Python 双栈 · 智能顾问场景）

Supervisor 路由 + 三个子图编排的多智能体系统，业务场景为保险智能顾问。
Java 侧负责用户、会话与消息落库，Python 侧负责 Agent 编排，两侧以
HTTP REST + SSE 流式透传通信。

## 架构

```text
前端 → Spring Cloud Gateway → insurance-portal（会话/消息落 MySQL、Redis 缓存）
     → PythonAgentClient（RestTemplate 同步 / HttpURLConnection + SseEmitter 流式）
     → FastAPI server.py（/chat、/chat/stream、/health，端口 18084）
     → Supervisor 图（规则优先 + LLM 兜底路由）
         ├─ insurance_agent：画像抽取 → interrupt 追问 → MySQL 结构化过滤
         │                    → ChromaDB 语义检索补充 → LLM 生成推荐
         ├─ knowledge_agent：问题重写 → 意图识别（db / rag 分流）
         │                    → 结构化查询或 ChromaDB 知识检索 → 生成回答
         └─ crm_agent：客户分析链（演示数据，见边界说明）
```

- **编排**：LangGraph 四张 StateGraph；子图以节点方式嵌套调用，
  `thread_id:{child_name}` 派生隔离会话；缺字段时子图 `interrupt()` 追问。
- **路由**：关键词规则保底线（CRM 词、推荐意图词、保险+个人需求词），
  未命中才调 LLM 分类（temperature=0），LLM 失败默认 knowledge_agent。
- **向量检索**：默认 **ChromaDB**（嵌入式持久化，`pythonProject/src/shared/vector_store.py`），
  embedding 有 DashScope key 时用通义 text-embedding-v4（1024 维），
  无 key 时用 Chroma 默认模型，离线兜底为哈希向量。
  Milvus 保留为可选后端（`VECTOR_BACKEND=milvus`），数据量上来后切换，
  上层调用不变。选 Chroma 的理由：当前语料规模小、零运维、一键启动；
  Milvus 需要 etcd + MinIO 一整套部署，收益覆盖不了成本。
- **流式**：token 级 SSE。子图最终回答节点的 LLM token 经
  `astream(stream_mode="messages")` 逐个产出，由 Supervisor 节点通过
  `get_stream_writer()`（custom 模式）转发，FastAPI 逐 token 下发
  `delta` 事件，Java `SseEmitter` 原样透传。画像抽取、意图识别等
  内部 LLM 调用不外泄；模板兜底回答整段补发。
- **双栈分工**：会话、用户、落库、网关在 Java（Spring Boot 3.3.3 /
  Spring Cloud / MyBatis-Plus / Redis）；Agent 编排、RAG、评测在 Python
  （FastAPI / LangChain / LangGraph / ChromaDB）。LLM 为通义千问
  （DashScope，OpenAI 兼容模式）。

## 启动

Python 服务（需要 Python 3.13，依赖见 `pythonProject/pyproject.toml`）：

```bash
cd pythonProject
pip install fastapi uvicorn aiohttp langgraph langchain-core langchain-openai chromadb pymysql python-dotenv
DASHSCOPE_API_KEY=<your-key> python server.py   # http://127.0.0.1:18084
```

无 key 也能启动：路由走规则、画像走正则兜底、知识问答走 Chroma
种子语料 + 模板回答（离线演示路径，效果数字见下）。

Java 侧为多模块 Maven 工程（admin / common / gateway / file / portal），
`deploy/` 下有 dev/test/prd 三套 compose（MySQL、Redis、Nacos、RabbitMQ）。

## 评测与压测（2026-12-26 实跑留档）

原始输出在 `pythonProject/evals/results/`，口径务必连同条件一起读：

离线无 key 路径（规则路由 + 正则抽取 + Chroma 默认 embedding + 模板回答）：

| 指标 | 结果 | 说明 |
|---|---|---|
| Supervisor 路由准确率 | 9/10 = 90% | 唯一失败 R03「设计师，30岁，想配医疗险」无推荐关键词，规则未命中、离线无 LLM 兜底，默认 knowledge |
| 画像抽取完整率 | 10/10 = 100% | 正则兜底路径（四字段：年龄/职业/预算/险种） |
| 知识召回命中率 | 5/5 = 100% | Chroma 种子语料检索 + 模板拼接，关键词命中判定 |
| CRM 字段完整率 | 0/5 | CRM 生成依赖 LLM，离线不可用；客户数据为演示 mock |

压测（本机，`bench_perf.py`）：`/health` 空接口并发 20、5 秒
**4287 QPS，P95 10ms，P99 26ms**——这是 FastAPI 空接口吞吐，
不代表聊天接口性能（聊天瓶颈在 LLM 推理）。SSE 首 delta 离线
模板路径中位数约 118ms（首轮含 embedding 模型加载约 4.2s）。

带 key 的真实 LLM 评测（路由 LLM 兜底、画像 LLM 抽取、CRM 生成、
聊天接口 QPS）需在配置 `DASHSCOPE_API_KEY` 后重跑
`python eval_agent.py` 与 `python bench_perf.py` 并更新留档。

## 边界说明（主动交代）

- 业务场景就是保险顾问，仓库名、Java 包名、模块名均为 insurance；
  简历中的「智能顾问场景」与此一致。
- CRM 客户数据、MySQL 不可用时的产品数据为演示 mock；正常路径走
  MySQL 结构化过滤 + Chroma 语义检索。
- 跨会话画像 Store 有 Postgres 实现代码，同步路径下回退 MemorySaver，
  即当前跨会话记忆为进程内。
- Java 侧 admin/common/gateway/file 为通用微服务骨架，核心自写部分是
  chat 模块（PythonAgentClient / ChatController / ChatServiceImpl）与
  Python 全部。
