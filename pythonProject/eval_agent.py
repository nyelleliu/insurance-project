"""
智能体效果评测脚本 — 保险智能体平台

测量目标（对应简历指标）：
  1. 路由准确率     （Supervisor 是否把消息分到正确子 Agent）
  2. 画像抽取完整率 （insurance_agent 抽出来的 4 维字段 vs 期望值）
  3. 知识召回命中率 （knowledge_agent 返回的答案是否含关键词）
  4. CRM 字段完整率 （crm_agent 是否产出必填字段）

用法：
    cd pythonProject

    # 先加载 .env，再跑全部评测
    python eval_agent.py

    # 只跑路由测试
    python eval_agent.py --suite routing

    # 只跑画像抽取
    python eval_agent.py --suite profile

    # 输出 JSON 报告
    python eval_agent.py --report eval_report.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# ── 环境准备 ──
from dotenv import load_dotenv
ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(ENV_PATH)

sys.path.insert(0, str(Path(__file__).parent / "src"))

from supervisor_agent.graph import build_graph as build_supervisor_graph
from insurance_agent.graph import build_graph as build_insurance_graph
from insurance_agent.tools import extract_user_profile
# get_pg_store 改为延迟 import（在 main 里 try/except），
# 避免未安装 langgraph-checkpoint-postgres 时顶层 import 直接炸掉
# from shared.memory import get_pg_store


# ──────────────────────────────────────────────────────────────
# 数据结构
# ──────────────────────────────────────────────────────────────

@dataclass
class CaseResult:
    case_id: str
    message: str
    passed: bool
    detail: str
    elapsed: float = 0.0
    extra: dict = field(default_factory=dict)


@dataclass
class SuiteReport:
    suite_name: str
    results: list[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def accuracy(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def summary(self) -> str:
        acc = self.accuracy * 100
        return f"[{self.suite_name}] {self.passed}/{self.total}  准确率 {acc:.1f}%"


# ──────────────────────────────────────────────────────────────
# 加载用例
# ──────────────────────────────────────────────────────────────

CASES_PATH = Path(__file__).parent / "agent_eval_cases.json"


def load_cases() -> dict:
    with open(CASES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ──────────────────────────────────────────────────────────────
# Suite 1: 路由准确率
# ──────────────────────────────────────────────────────────────

async def eval_routing(supervisor_graph, cases: list[dict]) -> SuiteReport:
    """跑 Supervisor，看 route 是否等于 expected_route"""
    report = SuiteReport(suite_name="路由准确率")

    for c in cases:
        config = {"configurable": {"thread_id": f"eval_{c['id']}"}}
        input_data = {
            "messages": [{"role": "user", "content": c["message"]}],
            "user_id": f"eval_{c['id']}",
        }

        t0 = time.time()
        try:
            last_state = {}
            async for chunk in supervisor_graph.astream(input_data, config, stream_mode="values"):
                last_state = chunk
            elapsed = time.time() - t0

            route = last_state.get("route", "?")
            expected = c["expected_route"]
            passed = route == expected
            detail = f"预期={expected}  实际={route}"
            report.results.append(CaseResult(
                case_id=c["id"], message=c["message"],
                passed=passed, detail=detail, elapsed=elapsed,
                extra={"route_reason": last_state.get("route_reason", "")},
            ))
        except Exception as e:
            report.results.append(CaseResult(
                case_id=c["id"], message=c["message"],
                passed=False, detail=f"异常: {e}", elapsed=time.time() - t0,
            ))

    return report


# ──────────────────────────────────────────────────────────────
# Suite 2: 画像抽取完整率
# ──────────────────────────────────────────────────────────────

def _match_field(actual, expected, field_name: str, tol: float = 0.1) -> bool:
    """比对单个字段，None 也按相等算（即期望空时实际也必须空）"""
    if expected is None:
        return actual is None
    if actual is None:
        return False
    if field_name == "age":
        return int(actual) == int(expected)
    if field_name == "budget":
        return abs(float(actual) - float(expected)) / float(expected) < tol if expected else abs(float(actual) - float(expected)) < 1
    if field_name == "occupation":
        return str(expected) in str(actual) or str(actual) in str(expected)
    if field_name == "insurance_type":
        return str(expected) == str(actual)
    return False


def eval_profile_extraction(cases: list[dict]) -> SuiteReport:
    """直接调 extract_user_profile 工具，不跑完整图"""
    report = SuiteReport(suite_name="画像抽取完整率")

    for c in cases:
        t0 = time.time()
        try:
            # 直接调用 tool 拿到 dict
            raw = extract_user_profile.invoke({"conversation": c["message"]})
            elapsed = time.time() - t0

            expected = c["expected_profile"]
            matched = 0
            field_details = []
            for field_name in ["age", "occupation", "budget", "insurance_type"]:
                exp_val = expected.get(field_name)
                act_val = raw.get(field_name)
                ok = _match_field(act_val, exp_val, field_name)
                if ok:
                    matched += 1
                field_details.append(f"{field_name}: 期望={exp_val} 实际={act_val} {'✅' if ok else '❌'}")

            # 完整率 = 命中字段数 / 期望非空字段数
            expected_non_null = sum(1 for v in expected.values() if v is not None)
            rate = matched / 4  # 4 维全对才算通过
            passed = matched == 4
            detail = " | ".join(field_details)
            report.results.append(CaseResult(
                case_id=c["id"], message=c["message"],
                passed=passed, detail=detail, elapsed=elapsed,
                extra={"matched_fields": matched, "total_fields": 4},
            ))
        except Exception as e:
            report.results.append(CaseResult(
                case_id=c["id"], message=c["message"],
                passed=False, detail=f"异常: {e}", elapsed=time.time() - t0,
            ))

    return report


# ──────────────────────────────────────────────────────────────
# Suite 3: 知识召回命中率（关键词覆盖）
# ──────────────────────────────────────────────────────────────

async def eval_knowledge(supervisor_graph, cases: list[dict]) -> SuiteReport:
    """走 knowledge_agent，检查 final_answer 是否包含 must_contain_keywords"""
    report = SuiteReport(suite_name="知识召回命中率")

    for c in cases:
        config = {"configurable": {"thread_id": f"eval_{c['id']}"}}
        input_data = {
            "messages": [{"role": "user", "content": c["message"]}],
            "user_id": f"eval_{c['id']}",
        }

        t0 = time.time()
        try:
            last_state = {}
            async for chunk in supervisor_graph.astream(input_data, config, stream_mode="values"):
                last_state = chunk
            elapsed = time.time() - t0

            answer = last_state.get("final_answer", "")
            keywords = c["must_contain_keywords"]
            hit = sum(1 for kw in keywords if kw in answer)
            passed = hit == len(keywords)
            detail = f"关键词命中 {hit}/{len(keywords)}: {keywords}"
            report.results.append(CaseResult(
                case_id=c["id"], message=c["message"],
                passed=passed, detail=detail, elapsed=elapsed,
                extra={"answer_len": len(answer)},
            ))
        except Exception as e:
            report.results.append(CaseResult(
                case_id=c["id"], message=c["message"],
                passed=False, detail=f"异常: {e}", elapsed=time.time() - t0,
            ))

    return report


# ──────────────────────────────────────────────────────────────
# Suite 4: CRM 字段完整率
# ──────────────────────────────────────────────────────────────

async def eval_crm(supervisor_graph, cases: list[dict]) -> SuiteReport:
    """走 crm_agent，检查 child_result 是否含 must_have_fields"""
    report = SuiteReport(suite_name="CRM 字段完整率")

    for c in cases:
        config = {"configurable": {"thread_id": f"eval_{c['id']}"}}
        input_data = {
            "messages": [{"role": "user", "content": c["message"]}],
            "user_id": f"eval_{c['id']}",
        }

        t0 = time.time()
        try:
            last_state = {}
            async for chunk in supervisor_graph.astream(input_data, config, stream_mode="values"):
                last_state = chunk
            elapsed = time.time() - t0

            child = last_state.get("child_result", {}) or {}
            fields = c["must_have_fields"]
            hit = sum(1 for f in fields if child.get(f) not in (None, [], {}))
            passed = hit == len(fields)
            detail = f"字段命中 {hit}/{len(fields)}: {fields}"
            report.results.append(CaseResult(
                case_id=c["id"], message=c["message"],
                passed=passed, detail=detail, elapsed=elapsed,
            ))
        except Exception as e:
            report.results.append(CaseResult(
                case_id=c["id"], message=c["message"],
                passed=False, detail=f"异常: {e}", elapsed=time.time() - t0,
            ))

    return report


# ──────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────

async def run_eval(args: argparse.Namespace) -> None:
    cases = load_cases()
    print("=" * 64)
    print("  保险智能体效果评测")
    print(f"  用例数: {cases['meta']['total_cases']}  路由目标: {cases['meta']['routing_targets']}")
    print("=" * 64)

    # 检查环境变量
    env_checks = {
        "DASHSCOPE_API_KEY": bool(os.getenv("DASHSCOPE_API_KEY")),
        "MYSQL_HOST": os.getenv("MYSQL_HOST", ""),
    }
    for k, v in env_checks.items():
        flag = "✅" if v else "❌"
        print(f"  {flag} {k}: {v if isinstance(v, str) else ('已设置' if v else '未设置')}")

    # 构建图（无 PG Store 也能跑）
    print("\n  正在构建 Supervisor 图 ...")
    try:
        # 延迟 import：只有 PG 依赖装好时才尝试连 Store
        from shared.memory import get_pg_store
        async with get_pg_store() as store:
            supervisor_graph = build_supervisor_graph(store=store)
            print("  ✅ PG Store 已连接（跨会话记忆启用）")
            await run_suites(supervisor_graph, cases, args)
    except ImportError as e:
        print(f"  ⚠️ 未安装 PG 依赖 ({e})，回退到无 Store 模式")
        supervisor_graph = build_supervisor_graph(store=None)
        await run_suites(supervisor_graph, cases, args)
    except Exception as e:
        print(f"  ⚠️ PG Store 连接失败 ({e})，回退到无 Store 模式")
        supervisor_graph = build_supervisor_graph(store=None)
        await run_suites(supervisor_graph, cases, args)


async def run_suites(supervisor_graph, cases: dict, args: argparse.Namespace) -> None:
    reports: list[SuiteReport] = []

    if args.suite in ("all", "routing"):
        print("\n[Suite 1/4] 路由准确率 ...")
        reports.append(await eval_routing(supervisor_graph, cases["routing_cases"]))
        print("  " + reports[-1].summary())

    if args.suite in ("all", "profile"):
        print("\n[Suite 2/4] 画像抽取完整率 ...")
        reports.append(eval_profile_extraction(cases["profile_extraction_cases"]))
        print("  " + reports[-1].summary())

    if args.suite in ("all", "knowledge"):
        print("\n[Suite 3/4] 知识召回命中率 ...")
        reports.append(await eval_knowledge(supervisor_graph, cases["knowledge_cases"]))
        print("  " + reports[-1].summary())

    if args.suite in ("all", "crm"):
        print("\n[Suite 4/4] CRM 字段完整率 ...")
        reports.append(await eval_crm(supervisor_graph, cases["crm_cases"]))
        print("  " + reports[-1].summary())

    # ── 汇总 ──
    print("\n" + "=" * 64)
    print("  汇总（直接抄进简历）")
    print("=" * 64)
    for r in reports:
        print("  " + r.summary())

    # ── 失败明细 ──
    print("\n" + "=" * 64)
    print("  失败明细")
    print("=" * 64)
    for r in reports:
        failed = [x for x in r.results if not x.passed]
        if not failed:
            continue
        print(f"\n  [{r.suite_name}] 失败 {len(failed)} 条:")
        for x in failed:
            print(f"    - {x.case_id}: {x.message[:40]}...")
            print(f"        {x.detail}")

    # ── 写 JSON 报告 ──
    if args.report:
        out = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "suites": [
                {
                    "name": r.suite_name,
                    "total": r.total,
                    "passed": r.passed,
                    "accuracy": round(r.accuracy, 4),
                    "results": [
                        {
                            "id": x.case_id,
                            "message": x.message,
                            "passed": x.passed,
                            "detail": x.detail,
                            "elapsed": round(x.elapsed, 2),
                        }
                        for x in r.results
                    ],
                }
                for r in reports
            ],
        }
        Path(args.report).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  📝 JSON 报告已写入: {args.report}")


def main() -> None:
    parser = argparse.ArgumentParser(description="保险智能体效果评测")
    parser.add_argument("--suite", default="all",
                        choices=["all", "routing", "profile", "knowledge", "crm"],
                        help="跑哪个测试套件")
    parser.add_argument("--report", default="", help="输出 JSON 报告路径")
    args = parser.parse_args()

    asyncio.run(run_eval(args))


if __name__ == "__main__":
    main()
