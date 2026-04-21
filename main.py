"""
main.py — Benchmark Pipeline chinh
Chay: python main.py
"""

import asyncio
import json
import os
import time

from engine.runner import BenchmarkRunner
from engine.retrieval_eval import RetrievalEvaluator
from engine.llm_judge import LLMJudge
from agent.main_agent import MainAgent, MainAgentV2


async def run_benchmark(agent, agent_version: str, dataset: list) -> tuple:
    """Chay toan bo benchmark cho 1 phien ban Agent."""
    print(f"\nKhoi dong Benchmark: {agent_version} ({len(dataset)} cases)...")
    t_start = time.perf_counter()

    judge = LLMJudge()
    evaluator = RetrievalEvaluator()
    runner = BenchmarkRunner(agent, evaluator, judge)

    results = await runner.run_all(dataset, batch_size=5)
    total_time = round(time.perf_counter() - t_start, 2)

    # ---- Tong hop metrics ----
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "pass")

    avg_score = sum(r["judge"]["final_score"] for r in results) / total
    avg_faithfulness = sum(r["ragas"]["faithfulness"] for r in results) / total
    avg_relevancy = sum(r["ragas"]["relevancy"] for r in results) / total
    avg_hit_rate = sum(r["ragas"]["retrieval"]["hit_rate"] for r in results) / total
    avg_mrr = sum(r["ragas"]["retrieval"]["mrr"] for r in results) / total
    avg_agreement = sum(r["judge"]["agreement_rate"] for r in results) / total
    avg_latency = sum(r["latency"] for r in results) / total
    total_tokens = sum(r["tokens_used"] for r in results)
    total_cost = sum(r["est_cost_usd"] for r in results)

    summary = {
        "metadata": {
            "version": agent_version,
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": round(passed / total, 4),
            "total_time_sec": total_time,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "metrics": {
            "avg_score": round(avg_score, 4),
            "hit_rate": round(avg_hit_rate, 4),
            "mrr": round(avg_mrr, 4),
            "faithfulness": round(avg_faithfulness, 4),
            "relevancy": round(avg_relevancy, 4),
            "agreement_rate": round(avg_agreement, 4),
            "avg_latency_sec": round(avg_latency, 4),
            "total_tokens": total_tokens,
            "total_cost_usd": round(total_cost, 4),
            "cost_per_case_usd": round(total_cost / total, 6),
        },
    }

    return results, summary


def print_summary_table(v1: dict, v2: dict):
    """In bang so sanh V1 vs V2."""
    print("\n" + "=" * 55)
    print("  REGRESSION REPORT: V1 vs V2")
    print("=" * 55)
    m1 = v1["metrics"]
    m2 = v2["metrics"]

    fields = [
        ("Avg Judge Score (/5)", "avg_score"),
        ("Hit Rate", "hit_rate"),
        ("MRR", "mrr"),
        ("Faithfulness", "faithfulness"),
        ("Answer Relevancy", "relevancy"),
        ("Agreement Rate", "agreement_rate"),
        ("Avg Latency (s)", "avg_latency_sec"),
        ("Total Cost (USD)", "total_cost_usd"),
    ]

    print(f"  {'Metric':<22} {'V1':>8} {'V2':>8} {'Delta':>8}")
    print("-" * 55)
    for label, key in fields:
        val1 = m1.get(key, 0)
        val2 = m2.get(key, 0)
        delta = val2 - val1
        arrow = "+" if delta >= 0 else ""
        print(f"  {label:<22} {val1:>8.4f} {val2:>8.4f} {arrow}{delta:>+.4f}")

    print("=" * 55)
    meta2 = v2["metadata"]
    print(f"  Pass/Fail (V2): {meta2['passed']}/{meta2['failed']} "
          f"({meta2['pass_rate']*100:.1f}%)")
    print(f"  Total time (V2): {meta2['total_time_sec']}s")


def release_gate(v1_summary: dict, v2_summary: dict) -> bool:
    """
    Auto Release Gate:
    APPROVE neu V2 cai thien it nhat 1 trong 3 chi so chinh
    MA KHONG LAM XAU bat ky chi so nao qua nguong.
    """
    m1 = v1_summary["metrics"]
    m2 = v2_summary["metrics"]

    # Nguong toi thieu de APPROVE
    MIN_SCORE = 3.0
    MIN_HIT_RATE = 0.5
    MIN_AGREEMENT = 0.5

    # Kiem tra nguong toi thieu
    if m2["avg_score"] < MIN_SCORE:
        return False, "avg_score duoi nguong toi thieu (3.0)"
    if m2["hit_rate"] < MIN_HIT_RATE:
        return False, "hit_rate duoi nguong toi thieu (0.5)"
    if m2["agreement_rate"] < MIN_AGREEMENT:
        return False, "agreement_rate qua thap (< 0.5)"

    # Kiem tra V2 co tot hon V1 khong (it nhat 1 chi so cai thien, khong lam xau chi so khac qua 5%)
    score_delta = m2["avg_score"] - m1["avg_score"]
    hit_delta = m2["hit_rate"] - m1["hit_rate"]
    rel_delta = m2["relevancy"] - m1["relevancy"]

    improved = score_delta > 0 or hit_delta > 0 or rel_delta > 0
    regressed_badly = (
        score_delta < -0.05 * m1["avg_score"] or
        hit_delta < -0.1
    )

    if regressed_badly:
        return False, f"V2 bi giam chat luong dang ke (score_delta={score_delta:+.4f})"
    if improved:
        return True, f"V2 cai thien (score_delta={score_delta:+.4f}, hit_delta={hit_delta:+.4f})"
    return True, "V2 on dinh, khong co hoi quy"


async def main():
    # -- Kiem tra dataset --
    if not os.path.exists("data/golden_set.jsonl"):
        print("Thieu data/golden_set.jsonl. Chay 'python data/synthetic_gen.py' truoc.")
        return

    with open("data/golden_set.jsonl", "r", encoding="utf-8") as f:
        dataset = [json.loads(line) for line in f if line.strip()]

    if len(dataset) < 10:
        print(f"Dataset qua nho ({len(dataset)} cases). Can it nhat 10 cases.")
        return

    print(f"Dataset: {len(dataset)} cases")

    # -- Chay V1 --
    agent_v1 = MainAgent(version="v1")
    v1_results, v1_summary = await run_benchmark(agent_v1, "Agent_V1_Base", dataset)

    # -- Chay V2 --
    agent_v2 = MainAgentV2()
    v2_results, v2_summary = await run_benchmark(agent_v2, "Agent_V2_Optimized", dataset)

    # -- Hien thi bang so sanh --
    print_summary_table(v1_summary, v2_summary)

    # -- Release Gate --
    approved, reason = release_gate(v1_summary, v2_summary)
    print(f"\nRELEASE GATE: {'APPROVE' if approved else 'BLOCK'}")
    print(f"  Ly do: {reason}")

    # -- Luu reports --
    os.makedirs("reports", exist_ok=True)

    # summary.json luu V2 (phien ban moi nhat) + them regression info
    v2_summary["regression"] = {
        "v1_avg_score": v1_summary["metrics"]["avg_score"],
        "v2_avg_score": v2_summary["metrics"]["avg_score"],
        "delta_score": round(v2_summary["metrics"]["avg_score"] - v1_summary["metrics"]["avg_score"], 4),
        "release_decision": "APPROVE" if approved else "BLOCK",
        "release_reason": reason,
    }

    with open("reports/summary.json", "w", encoding="utf-8") as f:
        json.dump(v2_summary, f, ensure_ascii=False, indent=2)

    with open("reports/benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(v2_results, f, ensure_ascii=False, indent=2)

    # Luu them V1 results de tham khao
    with open("reports/v1_results.json", "w", encoding="utf-8") as f:
        json.dump({"summary": v1_summary, "results": v1_results}, f, ensure_ascii=False, indent=2)

    print("\nDa luu:")
    print("  reports/summary.json")
    print("  reports/benchmark_results.json")
    print("  reports/v1_results.json")


if __name__ == "__main__":
    asyncio.run(main())
