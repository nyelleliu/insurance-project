# Python Agent 服务（LangGraph 多智能体编排）

FastAPI 入口 `server.py`（端口 18084）：`/health`、`/chat`、`/chat/stream`（token 级 SSE）。
Supervisor 图做规则+LLM 混合路由，子图为 insurance / knowledge / crm 三个 Agent。
向量检索默认 ChromaDB（`src/shared/vector_store.py`），Milvus 为可选后端
（`VECTOR_BACKEND=milvus`）。项目总览、架构、评测数字与边界说明见仓库根目录 README。

## 运行

```bash
pip install fastapi uvicorn aiohttp langgraph langchain-core langchain-openai chromadb pymysql python-dotenv
DASHSCOPE_API_KEY=<your-key> python server.py
python eval_agent.py        # 30 条用例四类评测
python bench_perf.py        # health QPS / chat / SSE 首 token 压测
PYTHONPATH=src pytest tests/unit_tests -q
```

环境变量：`DASHSCOPE_API_KEY`（无则走离线兜底）、`EMBEDDING_MODEL`
（默认 text-embedding-v4）、`CHROMA_PERSIST_DIR`（默认 `./chroma_data`）、
`VECTOR_BACKEND`（默认 `chroma`）、`MYSQL_*`（产品结构化查询）。
