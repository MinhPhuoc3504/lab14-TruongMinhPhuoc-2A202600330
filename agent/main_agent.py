"""
Main Agent — RAG Agent thuc su (khong gia lap)
Su dung: In-memory vector search (cosine similarity) lam Vector DB
         GPT-4o-mini lam LLM generation
"""

import asyncio
import os
import json
import math
from typing import Dict, List
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# =====================================================
# Knowledge Base (phai giong voi synthetic_gen.py)
# =====================================================
KNOWLEDGE_BASE = [
    {
        "id": "doc_001",
        "title": "Chinh sach hoan tien",
        "content": (
            "Khach hang co the yeu cau hoan tien trong vong 30 ngay ke tu ngay mua hang. "
            "Qua trinh xu ly hoan tien mat 3-5 ngay lam viec. "
            "San pham phai con nguyen tem mac va chua qua su dung. "
            "Don hang tren 500.000 VND duoc mien phi van chuyen khi hoan tra."
        ),
    },
    {
        "id": "doc_002",
        "title": "Chinh sach bao mat tai khoan",
        "content": (
            "Mat khau phai co it nhat 8 ky tu, bao gom chu hoa, chu thuong va so. "
            "He thong tu dong khoa tai khoan sau 5 lan dang nhap sai. "
            "Nguoi dung nen thay mat khau dinh ky moi 3 thang. "
            "Xac thuc 2 yeu to (2FA) duoc khuyen khich bat buoc cho tai khoan doanh nghiep."
        ),
    },
    {
        "id": "doc_003",
        "title": "Dich vu ho tro khach hang",
        "content": (
            "Hotline ho tro: 1900-xxxx, hoat dong 8h-22h tat ca cac ngay trong tuan. "
            "Email ho tro: support@example.com, thoi gian phan hoi trong 24 gio. "
            "Chat truc tuyen co san tren website trong gio hanh chinh (8h-17h). "
            "Khach hang VIP duoc uu tien xu ly trong 2 gio."
        ),
    },
    {
        "id": "doc_004",
        "title": "Chinh sach van chuyen",
        "content": (
            "Giao hang noi thanh trong 1-2 ngay lam viec. "
            "Giao hang tinh/thanh pho khac trong 3-5 ngay lam viec. "
            "Phi van chuyen: 30.000 VND cho don duoi 200g, 50.000 VND cho don 200g-1kg. "
            "Don hang tren 500.000 VND duoc mien phi van chuyen toan quoc."
        ),
    },
    {
        "id": "doc_005",
        "title": "Chinh sach bao hanh san pham",
        "content": (
            "San pham dien tu duoc bao hanh 12 thang ke tu ngay mua. "
            "Bao hanh khong ap dung neu san pham bi hoc nuoc, va dap hoac tu y sua chua. "
            "Trong thoi gian bao hanh, tat ca chi phi sua chua duoc mien phi. "
            "Sau bao hanh, khach hang tra phi chan doan 50.000 VND."
        ),
    },
    {
        "id": "doc_006",
        "title": "Chuong trinh khach hang than thiet",
        "content": (
            "Khach hang tich luy diem thuong: cu 10.000 VND mua hang = 1 diem. "
            "100 diem co the doi lay phieu giam gia 50.000 VND. "
            "Khach hang Vang (tu 1000 diem): giam 5% tat ca don hang. "
            "Khach hang Kim Cuong (tu 5000 diem): giam 10% va giao hang mien phi."
        ),
    },
    {
        "id": "doc_007",
        "title": "Huong dan dat hang",
        "content": (
            "Buoc 1: Chon san pham va them vao gio hang. "
            "Buoc 2: Vao gio hang, kiem tra lai san pham va so luong. "
            "Buoc 3: Nhap dia chi giao hang va chon phuong thuc thanh toan. "
            "Buoc 4: Xac nhan dat hang va cho email xac nhan. "
            "Co the huy don hang trong vong 2 gio sau khi dat."
        ),
    },
    {
        "id": "doc_008",
        "title": "Phuong thuc thanh toan",
        "content": (
            "Chap nhan: The ATM noi dia, Visa/Mastercard, chuyen khoan ngan hang, tien mat (COD). "
            "Vi dien tu: MoMo, ZaloPay, VNPay. "
            "Tra gop 0% lai suat qua the tin dung cho don hang tu 3 trieu VND. "
            "Thanh toan COD chi ap dung cho don hang duoi 5 trieu VND."
        ),
    },
]


# =====================================================
# Vector DB don gian: embedding + cosine similarity
# =====================================================
class SimpleVectorDB:
    """
    In-memory Vector DB: embed tat ca documents khi khoi tao,
    tim kiem bang cosine similarity.
    """

    def __init__(self):
        self.docs = []
        self.embeddings = []
        self._ready = False

    async def build(self, docs: List[Dict]):
        """Embed tat ca documents va luu vao bo nho."""
        texts = [f"{d['title']}: {d['content']}" for d in docs]
        response = await client.embeddings.create(
            model="text-embedding-3-small", input=texts
        )
        self.docs = docs
        self.embeddings = [item.embedding for item in response.data]
        self._ready = True

    async def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """Tra ve top_k document lien quan nhat theo cosine similarity."""
        q_resp = await client.embeddings.create(
            model="text-embedding-3-small", input=[query]
        )
        q_vec = q_resp.data[0].embedding

        scores = [
            (self._cosine(q_vec, doc_vec), doc)
            for doc_vec, doc in zip(self.embeddings, self.docs)
        ]
        scores.sort(key=lambda x: x[0], reverse=True)
        return [
            {"id": doc["id"], "title": doc["title"], "content": doc["content"], "score": round(score, 4)}
            for score, doc in scores[:top_k]
        ]

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        return dot / (norm_a * norm_b + 1e-9)


# =====================================================
# MainAgent — V1 (base prompt)
# =====================================================
class MainAgent:
    def __init__(self, version: str = "v1", model: str = "gpt-4o-mini"):
        self.name = f"SupportAgent-{version}"
        self.version = version
        self.model = model
        self.db = SimpleVectorDB()
        self._initialized = False

        # V1: prompt co ban
        self._system_prompt = (
            "Ban la tro ly ho tro khach hang. "
            "Hay tra loi cau hoi dua tren context duoc cung cap. "
            "Neu thong tin khong co trong context, hay noi 'Toi khong co thong tin ve van de nay.'"
        )

    async def _ensure_initialized(self):
        if not self._initialized:
            await self.db.build(KNOWLEDGE_BASE)
            self._initialized = True

    async def query(self, question: str) -> Dict:
        await self._ensure_initialized()

        # Buoc 1: Retrieval
        retrieved_docs = await self.db.search(question, top_k=3)
        retrieved_ids = [d["id"] for d in retrieved_docs]
        context_text = "\n\n".join(
            f"[{d['id']}] {d['title']}:\n{d['content']}" for d in retrieved_docs
        )

        # Buoc 2: Generation
        user_msg = f"Context:\n{context_text}\n\nCau hoi: {question}"
        response = await client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            max_tokens=300,
        )

        answer = response.choices[0].message.content.strip()
        usage = response.usage

        return {
            "answer": answer,
            "contexts": [d["content"] for d in retrieved_docs],
            "retrieved_ids": retrieved_ids,
            "metadata": {
                "model": self.model,
                "tokens_used": usage.total_tokens if usage else 0,
                "prompt_tokens": usage.prompt_tokens if usage else 0,
                "completion_tokens": usage.completion_tokens if usage else 0,
                "sources": [d["id"] for d in retrieved_docs],
            },
        }


# =====================================================
# MainAgentV2 — cai tien prompt (cho Regression test)
# =====================================================
class MainAgentV2(MainAgent):
    """
    V2: System prompt chi tiet hon — nhac nhang phai tra loi
    chinh xac, tra loi 'Toi khong biet' voi out-of-scope,
    khong suy dien ngoai context.
    """

    def __init__(self):
        super().__init__(version="v2", model="gpt-4o-mini")
        self._system_prompt = (
            "Ban la chuyen vien ho tro khach hang chuyen nghiep. "
            "Quy tac:\n"
            "1. Chi tra loi dua HOAN TOAN vao context duoc cung cap.\n"
            "2. Neu thong tin khong co trong context, phai noi ro: "
            "'Xin loi, toi khong co thong tin ve van de nay trong he thong.'\n"
            "3. Khong duoc suy dien hoac them bat ky thong tin nao ngoai context.\n"
            "4. Tra loi ngan gon, chinh xac, lich su.\n"
            "5. Neu co so du lieu cu the (ngay, gio, so tien), phai neu chinh xac."
        )


if __name__ == "__main__":
    async def test():
        agent = MainAgent()
        resp = await agent.query("Chinh sach hoan tien la bao lau?")
        print("Answer:", resp["answer"])
        print("Retrieved:", resp["retrieved_ids"])
        print("Tokens:", resp["metadata"]["tokens_used"])

    asyncio.run(test())
