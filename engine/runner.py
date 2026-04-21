"""
Benchmark Runner — chay toan bo pipeline song song (async)
Bao gom: Agent query + Retrieval Eval + RAGAS (Faithfulness/Relevancy) + Multi-Judge
"""

import asyncio
import time
from typing import List, Dict
from engine.retrieval_eval import RetrievalEvaluator


class BenchmarkRunner:
    def __init__(self, agent, evaluator, judge):
        self.agent = agent
        self.evaluator = evaluator
        self.judge = judge
        self.retrieval_eval = RetrievalEvaluator()

    async def _compute_faithfulness(self, answer: str, contexts: List[str]) -> float:
        """
        Faithfulness = ty le menh de trong cau tra loi duoc ho tro boi context.
        Su dung GPT de tach menh de va kiem tra.
        """
        from openai import AsyncOpenAI
        from dotenv import load_dotenv
        import os, json
        load_dotenv()
        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        context_text = " ".join(contexts)
        prompt = (
            f"Context:\n{context_text}\n\n"
            f"Cau tra loi: {answer}\n\n"
            f"Tach cau tra loi thanh cac menh de nho. Voi moi menh de, kiem tra xem "
            f"no co duoc ho tro (supported) boi context hay khong.\n"
            f"Tra ve JSON: {{\"claims\": [{{\"claim\": \"...\", \"supported\": true/false}}]}}"
        )
        try:
            resp = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
                max_tokens=300,
            )
            data = json.loads(resp.choices[0].message.content)
            claims = data.get("claims", [])
            if not claims:
                return 1.0
            supported = sum(1 for c in claims if c.get("supported", False))
            return round(supported / len(claims), 4)
        except Exception:
            return 0.8  # fallback

    async def _compute_relevancy(self, question: str, answer: str) -> float:
        """
        Answer Relevancy = do lien quan cua cau tra loi voi cau hoi.
        GPT danh gia truc tiep tren thang 0-1.
        """
        from openai import AsyncOpenAI
        from dotenv import load_dotenv
        import os, json
        load_dotenv()
        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        prompt = (
            f"Cau hoi: {question}\n"
            f"Cau tra loi: {answer}\n\n"
            f"Danh gia muc do lien quan cua cau tra loi voi cau hoi (0.0 - 1.0).\n"
            f"1.0 = tra loi dung trong tam, 0.0 = hoan toan lac de.\n"
            f"Tra ve JSON: {{\"relevancy\": <0.0-1.0>, \"reason\": \"...\"}}"
        )
        try:
            resp = await client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
                max_tokens=100,
            )
            data = json.loads(resp.choices[0].message.content)
            return round(float(data.get("relevancy", 0.8)), 4)
        except Exception:
            return 0.8  # fallback

    async def run_single_test(self, test_case: Dict) -> Dict:
        """Chay toan bo pipeline cho 1 test case."""
        start_time = time.perf_counter()

        # 1. Goi Agent
        response = await self.agent.query(test_case["question"])
        latency = round(time.perf_counter() - start_time, 3)

        # 2. Retrieval Eval
        expected_ids = test_case.get("expected_retrieval_ids", [])
        retrieved_ids = response.get("retrieved_ids", [])
        hit_rate = self.retrieval_eval.calculate_hit_rate(expected_ids, retrieved_ids)
        mrr = self.retrieval_eval.calculate_mrr(expected_ids, retrieved_ids)

        # 3. RAGAS metrics (chay song song)
        contexts = response.get("contexts", [])
        faithfulness, relevancy = await asyncio.gather(
            self._compute_faithfulness(response["answer"], contexts),
            self._compute_relevancy(test_case["question"], response["answer"]),
        )

        # 4. Multi-Judge
        judge_result = await self.judge.evaluate_multi_judge(
            test_case["question"],
            response["answer"],
            test_case.get("expected_answer", ""),
        )

        # 5. Tinh cost uoc tinh (gpt-4o-mini: ~$0.15/1M input tokens)
        tokens = response["metadata"].get("tokens_used", 0)
        est_cost_usd = round(tokens / 1_000_000 * 0.15 + judge_result.get("tokens_used", 0) / 1_000_000 * 0.15, 6)

        return {
            "test_case": test_case["question"],
            "difficulty": test_case.get("difficulty", "unknown"),
            "type": test_case.get("type", "unknown"),
            "agent_response": response["answer"],
            "expected_answer": test_case.get("expected_answer", ""),
            "latency": latency,
            "expected_ids": expected_ids,
            "retrieved_ids": retrieved_ids,
            "ragas": {
                "faithfulness": faithfulness,
                "relevancy": relevancy,
                "retrieval": {"hit_rate": hit_rate, "mrr": mrr},
            },
            "judge": judge_result,
            "tokens_used": tokens,
            "est_cost_usd": est_cost_usd,
            "status": "fail" if judge_result["final_score"] < 3 else "pass",
        }

    async def run_all(self, dataset: List[Dict], batch_size: int = 5) -> List[Dict]:
        """
        Chay song song theo batch de tranh Rate Limit.
        batch_size=5 tuc la 5 cases chay cung luc.
        """
        results = []
        total = len(dataset)

        for i in range(0, total, batch_size):
            batch = dataset[i: i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (total + batch_size - 1) // batch_size
            print(f"  Batch {batch_num}/{total_batches} ({len(batch)} cases)...")

            tasks = [self.run_single_test(case) for case in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            for case, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    print(f"    LOI case '{case['question'][:40]}': {result}")
                    # Them ket qua loi de khong mat case
                    results.append({
                        "test_case": case["question"],
                        "difficulty": case.get("difficulty", "unknown"),
                        "type": case.get("type", "unknown"),
                        "agent_response": "ERROR",
                        "expected_answer": case.get("expected_answer", ""),
                        "latency": 0,
                        "expected_ids": case.get("expected_retrieval_ids", []),
                        "retrieved_ids": [],
                        "ragas": {"faithfulness": 0, "relevancy": 0, "retrieval": {"hit_rate": 0, "mrr": 0}},
                        "judge": {"final_score": 1, "agreement_rate": 0, "conflict_resolved": False, "individual_scores": {}, "reasoning": {}, "tokens_used": 0},
                        "tokens_used": 0,
                        "est_cost_usd": 0,
                        "status": "fail",
                    })
                else:
                    results.append(result)

        return results
