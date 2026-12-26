"""共享向量检索层 — 默认 ChromaDB，Milvus 为可选后端。

选型说明（面试口径与代码一致）：
- 默认后端是 ChromaDB（嵌入式、持久化到本地目录，零运维），
  简历与本地评测都跑在这条路径上。
- Milvus 保留为可选后端：设置 VECTOR_BACKEND=milvus 时才走
  shared/milvus_utils.py（需要单独部署 Milvus + pymilvus）。
  数据量上来后把 VECTOR_BACKEND 切过去即可，上层调用不变。

Embedding 策略（EMBEDDING_PROVIDER=auto|dashscope|default|hashing）：
- auto：有 DASHSCOPE_API_KEY 时用通义 text-embedding-v4（1024 维），
  否则用 Chroma 默认 embedding（all-MiniLM-L6-v2，本地 ONNX 推理）。
- default / hashing 为离线兜底：hashing 是字符 n-gram 哈希向量，
  不下载模型、结果可复现，只用于无网演示/CI，不代表语义效果。
不同 provider 维度不同，collection 名带 provider 后缀，避免混写。
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
from pathlib import Path
from typing import Any

# ── 配置 ──
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "chroma").lower()
_PROJECT_DIR = Path(__file__).resolve().parents[2]
CHROMA_PERSIST_DIR = os.getenv(
    "CHROMA_PERSIST_DIR",
    os.getenv("VECTOR_PERSIST_DIR", str(_PROJECT_DIR / "chroma_data")),
)
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "knowledge_base")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "1024"))
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "auto").lower()

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
DASHSCOPE_BASE_URL = os.getenv(
    "DASHSCOPE_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)

logger = logging.getLogger(__name__)
_client: Any = None
_provider_cache: str | None = None


# ── Embedding ────────────────────────────────────────────────────────────────

def _hashing_embed(texts: list[str], dim: int = 384) -> list[list[float]]:
    """字符二/三元组哈希向量（离线兜底，可复现）。"""
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        compact = "".join(text.split())
        grams = [compact[i : i + n] for n in (2, 3) for i in range(len(compact) - n + 1)]
        for gram in grams:
            digest = hashlib.md5(gram.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def _dashscope_embed(texts: list[str]) -> list[list[float]]:
    from langchain_openai import OpenAIEmbeddings

    emb = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url=DASHSCOPE_BASE_URL,
        dimensions=EMBEDDING_DIM,
    )
    return emb.embed_documents(texts)


def _default_embed(texts: list[str]) -> list[list[float]]:
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    return [list(map(float, v)) for v in DefaultEmbeddingFunction()(texts)]


def resolve_provider() -> str:
    """决定实际使用的 embedding provider（结果缓存，保证读写一致）。"""
    global _provider_cache
    if _provider_cache:
        return _provider_cache
    if EMBEDDING_PROVIDER in ("dashscope", "default", "hashing"):
        _provider_cache = EMBEDDING_PROVIDER
    elif DASHSCOPE_API_KEY:
        _provider_cache = "dashscope"
    else:
        _provider_cache = "default"
    return _provider_cache


def embed_texts(texts: list[str]) -> list[list[float]]:
    provider = resolve_provider()
    if provider == "dashscope":
        return _dashscope_embed(texts)
    if provider == "hashing":
        return _hashing_embed(texts)
    try:
        return _default_embed(texts)
    except Exception as exc:
        # 默认模型下载/加载失败时降级为哈希向量，并固定 provider，
        # 避免同一 collection 里混入不同维度的向量。
        global _provider_cache
        logger.warning("Chroma 默认 embedding 不可用(%s)，降级为 hashing 向量", exc)
        _provider_cache = "hashing"
        return _hashing_embed(texts)


# ── ChromaDB 客户端与 collection ─────────────────────────────────────────────

def get_client() -> Any:
    """ChromaDB 持久化客户端（单例）。"""
    global _client
    if _client is None:
        import chromadb

        Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return _client


def collection_name() -> str:
    return f"{CHROMA_COLLECTION}_{resolve_provider()}"


def get_collection() -> Any:
    """取（或建）知识库 collection，余弦距离。"""
    return get_client().get_or_create_collection(
        name=collection_name(),
        metadata={
            "hnsw:space": "cosine",
            "embedding_provider": resolve_provider(),
            "embedding_model": EMBEDDING_MODEL if resolve_provider() == "dashscope" else resolve_provider(),
        },
    )


def add_documents(documents: list[dict]) -> int:
    """写入文档。documents: [{id, text, metadata}]，同 id 覆盖（upsert）。"""
    if not documents:
        return 0
    collection = get_collection()
    texts = [d["text"] for d in documents]
    collection.upsert(
        ids=[d["id"] for d in documents],
        documents=texts,
        embeddings=embed_texts(texts),
        metadatas=[d.get("metadata") or {"source": "manual"} for d in documents],
    )
    return len(documents)


def delete_documents(ids: list[str]) -> None:
    if ids:
        get_collection().delete(ids=ids)


def _chroma_search(query_text: str, top_k: int) -> list[dict]:
    collection = get_collection()
    if collection.count() == 0:
        ensure_seeded()
    result = collection.query(
        query_embeddings=embed_texts([query_text]),
        n_results=min(top_k, max(collection.count(), 1)),
        include=["documents", "metadatas", "distances"],
    )
    hits: list[dict] = []
    ids = (result.get("ids") or [[]])[0]
    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]
    for doc_id, text, meta, distance in zip(ids, docs, metas, dists):
        meta = meta or {}
        hits.append(
            {
                "id": doc_id,
                "text": text or "",
                # 余弦距离 -> 相似度，越大越相关（与旧 Milvus IP 分数同向）
                "score": 1.0 - float(distance),
                "file_path": meta.get("source", ""),
                "file_type": meta.get("collection", ""),
                "metadata": meta,
            }
        )
    return hits


# ── 种子知识（原 mock 条目转为真实入库数据） ─────────────────────────────────
# 这些条目此前只存在于 _mock_rag_search 的写死列表里；现在作为种子语料
# 真实写入 Chroma，检索走向量召回。生产语料通过 add_documents 增量写入。

SEED_DOCUMENTS: list[dict] = [
    {"id": "seed-terms-waiting", "metadata": {"source": "保险条款知识库", "collection": "terms"},
     "text": "【等待期】等待期是指保险合同生效后，被保险人发生保险事故，保险公司不承担赔付责任的一段时间。重疾险等待期通常为90天或180天，医疗险等待期通常为30天。意外险一般无等待期。等待期的设置是为了防止带病投保。"},
    {"id": "seed-terms-hesitation", "metadata": {"source": "保险条款知识库", "collection": "terms"},
     "text": "【犹豫期】犹豫期是指投保人签收保单后，可以无条件退保的一段时间。长期保险的犹豫期通常为15天，短期保险可能没有犹豫期。在犹豫期内退保，保险公司扣除不超过10元的工本费后全额退还保费。"},
    {"id": "seed-terms-exclusion", "metadata": {"source": "保险条款知识库", "collection": "terms"},
     "text": "【免责条款】以下情况保险公司不承担赔付责任：投保人故意杀害、伤害被保险人；被保险人故意犯罪或抗拒依法采取的刑事强制措施；被保险人酒后驾驶、无证驾驶；战争、军事冲突、暴乱或武装叛乱；核爆炸、核辐射或核污染；被保险人吸毒或注射毒品；被保险人感染艾滋病病毒（特定产品除外）。"},
    {"id": "seed-terms-waiver", "metadata": {"source": "保险条款知识库", "collection": "terms"},
     "text": "【轻症豁免】轻症豁免是指在缴费期内，如果被保险人确诊合同约定的轻症疾病，后续保费无需再缴纳，但保险合同继续有效。这是重疾险中非常重要的保障条款，建议选择包含轻症豁免的产品。"},
    {"id": "seed-claims-process", "metadata": {"source": "理赔知识库", "collection": "claims"},
     "text": "【理赔流程】保险理赔一般流程：出险后及时报案（通常要求48小时内）；准备理赔材料（病历、诊断证明、费用清单、身份证明等）；提交理赔申请；保险公司审核（通常5-15个工作日）；赔付到账。建议出险后第一时间联系保险顾问，协助准备材料。"},
    {"id": "seed-claims-case", "metadata": {"source": "理赔案例库", "collection": "claims"},
     "text": "【理赔案例】张先生，30岁，程序员，2024年3月投保'安心保·重疾险（标准版）'，年缴保费4500元，保额50万元。2025年1月确诊甲状腺癌（属合同约定的重疾），提交理赔申请后10个工作日内获得50万元赔付，后续保费豁免。该产品诊断为恶性肿瘤即可赔付，无需等待治疗结束。"},
    {"id": "seed-faq-ci", "metadata": {"source": "投保建议库", "collection": "faq"},
     "text": "【投保建议-重疾险】保额建议为年收入的3-5倍，至少30万起步；选择包含轻症、中症责任的产品；优先选择含轻症豁免的产品；年轻人建议选定期重疾险（保费更低），中年人建议选终身重疾险；重疾险越早买越好，年龄越小保费越低且健康状况好核保容易通过。"},
    {"id": "seed-faq-medical", "metadata": {"source": "投保建议库", "collection": "faq"},
     "text": "【投保建议-医疗险】医疗险和重疾险不冲突，建议搭配购买；关注免赔额和赔付比例；确认是否包含自费药和进口药报销；优先选择保证续保的产品；百万医疗险保费低、保额高，适合作为基础保障。"},
    {"id": "seed-general-ci", "metadata": {"source": "险种通用知识", "collection": "faq"},
     "text": "【重疾险通用知识】保障范围覆盖恶性肿瘤、急性心肌梗死、脑中风后遗症、重大器官移植等核心重疾。投保规则通常要求被保险人年龄0-55岁，需健康告知，既往症可能除外或加费。等待期一般90-180天。保费随年龄增长，30岁左右年缴3000-8000元可获30-50万保额。注意事项：轻症赔付比例、多次赔付间隔期、是否含身故责任、豁免条款。"},
    {"id": "seed-general-medical", "metadata": {"source": "险种通用知识", "collection": "faq"},
     "text": "【医疗险通用知识】保障范围包括住院医疗、特殊门诊、门诊手术、住院前后门急诊，不限社保用药。投保规则0-65岁可投，部分产品支持带病投保（除外既往症），需注意续保条件。免赔额通常1万元/年，百万医疗险保费200-2000元/年。等待期一般30天，意外伤害无等待期。注意事项：续保条款、质子重离子覆盖、外购药报销、就医绿通。"},
    {"id": "seed-general-accident", "metadata": {"source": "险种通用知识", "collection": "faq"},
     "text": "【意外险通用知识】保障范围包括意外身故/伤残、意外医疗、猝死（部分产品）、意外住院津贴。投保规则18-60岁可投，无需健康告知，保费低、保额高。注意事项：职业类别限制、高风险运动除外、意外医疗免赔额与赔付比例。"},
]


def ensure_seeded() -> int:
    """collection 为空时写入种子知识，返回写入条数。"""
    collection = get_collection()
    if collection.count() > 0:
        return 0
    return add_documents(SEED_DOCUMENTS)


# ── 统一检索入口 ─────────────────────────────────────────────────────────────

def is_available() -> bool:
    if VECTOR_BACKEND == "milvus":
        from shared.milvus_utils import is_milvus_available

        return is_milvus_available()
    try:
        import chromadb  # noqa: F401

        return True
    except ImportError:
        return False


def search(query_text: str, top_k: int = 5) -> list[dict]:
    """向量检索统一入口。返回 [{id, text, score, file_path, file_type, metadata}]。

    默认 ChromaDB；VECTOR_BACKEND=milvus 时走可选 Milvus 后端。
    异常向上抛，由调用方决定是否降级到 mock 兜底。
    """
    if VECTOR_BACKEND == "milvus":
        from shared.milvus_utils import milvus_search

        return milvus_search(query_text, top_k=top_k)
    return _chroma_search(query_text, top_k)
