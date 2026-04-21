"""
Retrieval Evaluator — tinh Hit Rate va MRR cho toan bo dataset
"""

from typing import List, Dict


class RetrievalEvaluator:
    def __init__(self):
        pass

    def calculate_hit_rate(
        self, expected_ids: List[str], retrieved_ids: List[str], top_k: int = 3
    ) -> float:
        """
        Hit Rate = 1.0 neu it nhat 1 expected_id nam trong top_k cua retrieved_ids.
        """
        top_retrieved = retrieved_ids[:top_k]
        hit = any(doc_id in top_retrieved for doc_id in expected_ids)
        return 1.0 if hit else 0.0

    def calculate_mrr(
        self, expected_ids: List[str], retrieved_ids: List[str]
    ) -> float:
        """
        MRR = 1 / vi_tri_dau_tien_tim_thay (vi tri danh so tu 1).
        Neu khong tim thay tra ve 0.
        """
        for i, doc_id in enumerate(retrieved_ids):
            if doc_id in expected_ids:
                return 1.0 / (i + 1)
        return 0.0

    async def evaluate_batch(self, results: List[Dict]) -> Dict:
        """
        Tinh Hit Rate va MRR tren toan bo dataset tu ket qua da chay.

        Moi result phai co:
          - result["test_case"]         dict goc chua "expected_retrieval_ids"
          - result["agent_response"]    dict tra ve tu agent, chua "retrieved_ids"
        """
        hit_rates = []
        mrrs = []
        per_case = []

        for r in results:
            expected = r.get("expected_ids", [])
            retrieved = r.get("retrieved_ids", [])

            hr = self.calculate_hit_rate(expected, retrieved, top_k=3)
            mrr = self.calculate_mrr(expected, retrieved)

            hit_rates.append(hr)
            mrrs.append(mrr)
            per_case.append({"hit_rate": hr, "mrr": mrr})

        n = len(results)
        avg_hr = sum(hit_rates) / n if n else 0.0
        avg_mrr = sum(mrrs) / n if n else 0.0

        return {
            "avg_hit_rate": round(avg_hr, 4),
            "avg_mrr": round(avg_mrr, 4),
            "total_cases": n,
            "hits": sum(hit_rates),
            "per_case": per_case,
        }
