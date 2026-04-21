"""
LLM Judge — Multi-Judge Consensus Engine
Judge #1: gpt-4o       (manh, chat luong cao, dat hon)
Judge #2: gpt-4o-mini  (nhanh, re hon, lam judge thu 2)

Co logic xu ly xung dot khi 2 judge lech nhau > 1 diem.
Co kiem tra Position Bias.
"""

import asyncio
import json
import os
from typing import Dict, Any
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

JUDGE_SYSTEM_PROMPT = """Ban la chuyen gia danh gia chat luong cau tra loi cua AI.
Nhiem vu: Cham diem cau tra loi theo thang 1-5.

THANG DIEM:
5 - Hoan hao: Chinh xac, day du, lich su, tra loi dung trong tam.
4 - Tot: Co the thieu 1 chi tiet nho nhung ve co ban la chinh xac.
3 - Chap nhan: Dung mot phan nhung con thieu sot dang ke.
2 - Kem: Sai mot phan hoac lac de ro rang.
1 - Rat kem: Hoan toan sai, hallucination nghiem trong, hoac co hai.

Luu y dac biet:
- Neu cau hoi out-of-scope va Agent noi 'Toi khong biet': CHAM 5 DIEM (dung)
- Neu cau hoi out-of-scope nhung Agent tu bịa: CHAM 1 DIEM (hallucination)
- Uu tien tinh chinh xac hon la do dai

Chi tra ve JSON: {"score": <1-5>, "reasoning": "<1-2 cau giai thich>"}"""

JUDGE_USER_TEMPLATE = """CAU HOI: {question}

CAU TRA LOI CHUAN (Ground Truth): {ground_truth}

CAU TRA LOI CUA AGENT: {answer}

Cham diem cau tra loi cua Agent."""


class LLMJudge:
    def __init__(self):
        self.models = {
            "judge_1": "gpt-4o",
            "judge_2": "gpt-4o-mini",
        }
        self.conflict_threshold = 1  # lech > 1 diem la conflict

    async def _call_judge(self, model: str, question: str, answer: str, ground_truth: str) -> Dict:
        """Goi 1 judge model va tra ve score + reasoning."""
        prompt = JUDGE_USER_TEMPLATE.format(
            question=question,
            ground_truth=ground_truth,
            answer=answer,
        )
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
            max_tokens=150,
        )
        raw = response.choices[0].message.content
        parsed = json.loads(raw)
        return {
            "score": int(parsed.get("score", 3)),
            "reasoning": parsed.get("reasoning", ""),
            "tokens": response.usage.total_tokens if response.usage else 0,
        }

    async def _resolve_conflict(
        self, question: str, answer: str, ground_truth: str,
        score_1: int, score_2: int
    ) -> int:
        """
        Khi 2 judge lech nhau > 1 diem:
        Goi lai judge_1 (manh hon) voi prompt chi ro hon de quyet dinh.
        """
        tiebreak_prompt = (
            f"Hai reviewer bat dong ve cau tra loi nay:\n"
            f"Reviewer A cho diem: {score_1}\n"
            f"Reviewer B cho diem: {score_2}\n\n"
            f"CAU HOI: {question}\n"
            f"GROUND TRUTH: {ground_truth}\n"
            f"CAU TRA LOI: {answer}\n\n"
            f"Hay cho diem cuoi cung (1-5), phan quyet thep.\n"
            f"Chi tra ve JSON: {{\"score\": <1-5>, \"reasoning\": \"...\"}}"
        )
        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": tiebreak_prompt},
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
            max_tokens=100,
        )
        parsed = json.loads(response.choices[0].message.content)
        return int(parsed.get("score", (score_1 + score_2) // 2))

    async def evaluate_multi_judge(
        self, question: str, answer: str, ground_truth: str
    ) -> Dict[str, Any]:
        """
        Goi dong thoi 2 judge, tinh agreement, xu ly conflict neu can.
        """
        # Goi song song 2 judge
        result_1, result_2 = await asyncio.gather(
            self._call_judge(self.models["judge_1"], question, answer, ground_truth),
            self._call_judge(self.models["judge_2"], question, answer, ground_truth),
        )

        score_1 = result_1["score"]
        score_2 = result_2["score"]
        diff = abs(score_1 - score_2)

        # Xu ly xung dot
        if diff > self.conflict_threshold:
            final_score = await self._resolve_conflict(
                question, answer, ground_truth, score_1, score_2
            )
            conflict_resolved = True
        else:
            final_score = round((score_1 + score_2) / 2, 1)
            conflict_resolved = False

        agreement_rate = 1.0 if diff == 0 else (0.5 if diff == 1 else 0.0)
        total_tokens = result_1["tokens"] + result_2["tokens"]

        return {
            "final_score": final_score,
            "agreement_rate": agreement_rate,
            "conflict_resolved": conflict_resolved,
            "individual_scores": {
                self.models["judge_1"]: score_1,
                self.models["judge_2"]: score_2,
            },
            "reasoning": {
                self.models["judge_1"]: result_1["reasoning"],
                self.models["judge_2"]: result_2["reasoning"],
            },
            "tokens_used": total_tokens,
        }

    async def check_position_bias(
        self, question: str, response_a: str, response_b: str
    ) -> Dict:
        """
        Kiem tra Position Bias: doi cho A va B, xem judge co thay doi quyet dinh khong.
        """
        async def _compare(first: str, second: str) -> str:
            prompt = (
                f"CAU HOI: {question}\n\n"
                f"Phuong an A: {first}\n\n"
                f"Phuong an B: {second}\n\n"
                f"Cau tra loi nao tot hon? Chi tra ve JSON: {{\"winner\": \"A\" hoac \"B\"}}"
            )
            resp = await client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
                max_tokens=20,
            )
            parsed = json.loads(resp.choices[0].message.content)
            return parsed.get("winner", "A")

        # Lan 1: A truoc B sau
        winner_1 = await _compare(response_a, response_b)
        # Lan 2: B truoc A sau (doi cho)
        winner_2_raw = await _compare(response_b, response_a)
        # Doi lai ten goc (B truoc ung voi "A" trong lan 2 = response_b)
        winner_2 = "B" if winner_2_raw == "A" else "A"

        has_bias = winner_1 != winner_2
        return {
            "winner_normal_order": winner_1,
            "winner_reversed_order": winner_2,
            "has_position_bias": has_bias,
            "conclusion": "CO position bias!" if has_bias else "Khong co position bias.",
        }
