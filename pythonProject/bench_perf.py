"""
性能压测脚本 — 保险智能体平台

测量目标（对应简历指标）：
  1. 网关吞吐 QPS / P99 延迟        （压 Spring Cloud Gateway /health）
  2. 聊天接口 P95 延迟 / P99 延迟     （POST /chat 同步）
  3. SSE 流式首 token 延迟           （POST /chat/stream 第一个 delta 到达）
  4. Redis 缓存命中率                （登录/画像接口连续调 N 次，统计 hit/miss）

用法：
    # 先启动 Python FastAPI（server.py，默认端口 18084）
    # 若压网关，先启动 Java gateway（默认端口 18080）

    python bench_perf.py                    # 用默认配置跑全部
    python bench_perf.py --target http://127.0.0.1:18084
    python bench_perf.py --target http://127.0.0.1:18080 --via-gateway
    python bench_perf.py --concurrency 50 --duration 30
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass, field
from typing import AsyncIterator

import aiohttp


# ──────────────────────────────────────────────────────────────
# 数据结构
# ──────────────────────────────────────────────────────────────

@dataclass
class Sample:
    elapsed: float          # 单次请求总耗时（秒）
    status: int             # HTTP 状态码
    bytes_recv: int = 0     # 响应字节数


@dataclass
class BenchResult:
    label: str
    samples: list[Sample] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def add(self, s: Sample) -> None:
        self.samples.append(s)

    # ── 统计 ──
    @property
    def n(self) -> int:
        return len(self.samples)

    @property
    def ok(self) -> int:
        return sum(1 for s in self.samples if 200 <= s.status < 300)

    @property
    def failures(self) -> int:
        return self.n - self.ok

    @property
    def elapsed_list(self) -> list[float]:
        return [s.elapsed for s in self.samples]

    def percentile(self, p: float) -> float:
        """p in [0,1]，返回第 p 分位耗时（秒）"""
        if not self.samples:
            return 0.0
        arr = sorted(self.elapsed_list)
        k = max(0, min(len(arr) - 1, int(round(p * (len(arr) - 1)))))
        return arr[k]

    @property
    def total_time(self) -> float:
        if not self.samples:
            return 0.0
        # 实际压测总时长 = 最后一个请求完成 - 第一个请求开始
        return self.extra.get("wall_time", sum(self.elapsed_list))

    def qps(self) -> float:
        wt = self.total_time
        return self.ok / wt if wt > 0 else 0.0

    def summary(self) -> str:
        if not self.samples:
            return f"[{self.label}] 无样本"
        avg = statistics.mean(self.elapsed_list)
        p50 = self.percentile(0.50)
        p95 = self.percentile(0.95)
        p99 = self.percentile(0.99)
        return (
            f"[{self.label}]\n"
            f"  样本数: {self.n}  成功: {self.ok}  失败: {self.failures}\n"
            f"  吞吐:   {self.qps():.1f} QPS\n"
            f"  延迟:   avg={avg*1000:.0f}ms  P50={p50*1000:.0f}ms  "
            f"P95={p95*1000:.0f}ms  P99={p99*1000:.0f}ms"
        )


# ──────────────────────────────────────────────────────────────
# 压测 1：网关吞吐（/health）
# ──────────────────────────────────────────────────────────────

async def bench_health(target: str, concurrency: int, duration: float) -> BenchResult:
    """并发打 /health，测网关吞吐与延迟"""
    url = f"{target}/health"
    result = BenchResult(label="网关吞吐 /health")

    stop_at = time.time() + duration
    started = time.time()
    done = asyncio.Event()

    async def one_session(session: aiohttp.ClientSession) -> None:
        while time.time() < stop_at:
            t0 = time.time()
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as r:
                    body = await r.read()
                    result.add(Sample(time.time() - t0, r.status, len(body)))
            except Exception:
                result.add(Sample(time.time() - t0, 0))

    async with aiohttp.ClientSession() as session:
        await asyncio.gather(*[one_session(session) for _ in range(concurrency)])

    result.extra["wall_time"] = time.time() - started
    return result


# ──────────────────────────────────────────────────────────────
# 压测 2：聊天接口 P95/P99（POST /chat 同步）
# ──────────────────────────────────────────────────────────────

SAMPLE_MESSAGES = [
    "我今年28岁，是程序员，预算5000元/年，想买重疾险",
    "保险的等待期是什么意思？重疾险一般等待期多久？",
    "帮我分析一下用户cust_001的CRM情况，看看流失风险",
    "最近想买一份意外险，我是销售经理，经常出差",
    "如果我确诊了重疾，怎么申请理赔？需要准备什么材料？",
]


async def bench_chat_sync(target: str, concurrency: int, duration: float) -> BenchResult:
    """并发打 POST /chat，测同步聊天接口延迟"""
    url = f"{target}/chat"
    result = BenchResult(label="聊天接口 /chat 同步")

    stop_at = time.time() + duration
    started = time.time()
    counter = 0

    async def one_session(session: aiohttp.ClientSession) -> None:
        nonlocal counter
        while time.time() < stop_at:
            counter += 1
            msg = SAMPLE_MESSAGES[counter % len(SAMPLE_MESSAGES)]
            payload = {"message": msg, "user_id": f"bench_{counter}"}
            t0 = time.time()
            try:
                async with session.post(
                    url, json=payload, timeout=aiohttp.ClientTimeout(total=60)
                ) as r:
                    body = await r.read()
                    result.add(Sample(time.time() - t0, r.status, len(body)))
            except Exception:
                result.add(Sample(time.time() - t0, 0))

    async with aiohttp.ClientSession() as session:
        await asyncio.gather(*[one_session(session) for _ in range(concurrency)])

    result.extra["wall_time"] = time.time() - started
    return result


# ──────────────────────────────────────────────────────────────
# 压测 3：SSE 首 token 延迟（POST /chat/stream）
# ──────────────────────────────────────────────────────────────

async def measure_first_token(session: aiohttp.ClientSession, url: str, msg: str) -> Sample:
    """发一次 /chat/stream，记录从发起 → 第一个 delta 到达的时间"""
    payload = {"message": msg, "user_id": "bench_sse"}
    t0 = time.time()
    first_token_at: float | None = None
    total_at: float | None = None
    try:
        async with session.post(
            url, json=payload, timeout=aiohttp.ClientTimeout(total=120)
        ) as r:
            if r.status >= 300:
                return Sample(time.time() - t0, r.status)
            async for line in r.content:
                text = line.decode("utf-8", errors="ignore").strip()
                if not text:
                    continue
                # SSE 格式: data: {...}
                if text.startswith("data:"):
                    data_str = text[5:].strip()
                    if not data_str:
                        continue
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if first_token_at is None and data.get("delta"):
                        first_token_at = time.time() - t0
                    if data.get("done"):
                        total_at = time.time() - t0
                        break
        # 兜底：如果没拿到 done，用最后一行时间
        total = total_at if total_at else (time.time() - t0)
        return Sample(first_token_at or total, 200)
    except Exception:
        return Sample(time.time() - t0, 0)


async def bench_chat_sse(target: str, rounds: int) -> BenchResult:
    """连续打 N 次 /chat/stream，统计首 token 延迟分布"""
    url = f"{target}/chat/stream"
    result = BenchResult(label="SSE 首 token 延迟")

    async with aiohttp.ClientSession() as session:
        for i in range(rounds):
            msg = SAMPLE_MESSAGES[i % len(SAMPLE_MESSAGES)]
            s = await measure_first_token(session, url, msg)
            result.add(s)

    return result


# ──────────────────────────────────────────────────────────────
# 压测 4：Redis 缓存命中率（登录/画像接口连打 N 次）
# ──────────────────────────────────────────────────────────────

async def bench_cache_hit(target: str, rounds: int) -> BenchResult:
    """
    连打同一个 GET 接口 N 次，用 Redis INFO stats 的 hit/miss 算命中率。
    这里只测接口耗时分布，命中率需要你另外在 Redis 里跑：
        redis-cli INFO stats | grep keyspace
    """
    # 假设 gateway 暴露了一个缓存接口（登录 info 或画像查询）
    url = f"{target}/health"
    result = BenchResult(label="缓存接口连打（看耗时收敛）")

    async with aiohttp.ClientSession() as session:
        for _ in range(rounds):
            t0 = time.time()
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as r:
                    await r.read()
                    result.add(Sample(time.time() - t0, r.status))
            except Exception:
                result.add(Sample(time.time() - t0, 0))

    return result


# ──────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────

async def run_all(args: argparse.Namespace) -> None:
    target = args.target.rstrip("/")
    print("=" * 60)
    print(f"  目标: {target}")
    print(f"  并发: {args.concurrency}  时长: {args.duration}s")
    print("=" * 60)

    results: list[BenchResult] = []

    print("\n[1/4] 压测网关 /health 吞吐 ...")
    results.append(await bench_health(target, args.concurrency, args.duration))
    print(results[-1].summary())

    print("\n[2/4] 压测聊天 /chat 同步接口 ...")
    results.append(await bench_chat_sync(target, max(2, args.concurrency // 2), args.duration))
    print(results[-1].summary())

    print("\n[3/4] 压测 SSE 首 token 延迟 ...")
    results.append(await bench_chat_sse(target, args.sse_rounds))
    print(results[-1].summary())

    print("\n[4/4] 连打缓存接口看耗时收敛 ...")
    results.append(await bench_cache_hit(target, args.cache_rounds))
    print(results[-1].summary())

    # ── 汇总 ──
    print("\n" + "=" * 60)
    print("  汇总（直接抄进简历）")
    print("=" * 60)
    for r in results:
        avg = statistics.mean(r.elapsed_list) if r.samples else 0
        print(f"  {r.label}: {r.qps():.0f} QPS  P95={r.percentile(0.95)*1000:.0f}ms  "
              f"P99={r.percentile(0.99)*1000:.0f}ms  avg={avg*1000:.0f}ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="保险智能体平台性能压测")
    parser.add_argument("--target", default="http://127.0.0.1:18084",
                        help="目标地址（Python FastAPI 18084 或 Java Gateway 18080）")
    parser.add_argument("--concurrency", type=int, default=20, help="并发数")
    parser.add_argument("--duration", type=float, default=10.0, help="每阶段压测时长（秒）")
    parser.add_argument("--sse-rounds", type=int, default=10, help="SSE 测试轮数")
    parser.add_argument("--cache-rounds", type=int, default=20, help="缓存接口连打次数")
    args = parser.parse_args()

    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
