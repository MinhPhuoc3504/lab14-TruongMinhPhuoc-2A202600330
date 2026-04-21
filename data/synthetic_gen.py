"""
Synthetic Data Generator — Lab 14
Dung LLM (GPT-4o) de tu dong sinh 50+ test cases chat luong cao
cho Golden Dataset, bao gom ca hard/adversarial cases.
"""

import json
import asyncio
import os
from typing import List, Dict
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ============================================================
# Kho tai lieu gia lap (thay the bang Vector DB thuc te)
# Moi document co: id, title, content
# ============================================================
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


SYSTEM_PROMPT = """Ban la chuyen gia thiet ke test cases cho AI Evaluation.
Nhiem vu: Tao test cases JSON de danh gia AI Agent ho tro khach hang.

Quy tac:
- question: Cau hoi nguoi dung co the hoi thuc te
- expected_answer: Cau tra loi chuan xac, day du, tu context
- difficulty: "easy" | "medium" | "hard" | "adversarial"
- type: "fact-check" | "out-of-scope" | "adversarial" | "ambiguous" | "multi-hop"
- expected_retrieval_ids: List id cua document can tim de tra loi

Chi tra ve JSON array, khong giai thich them."""

USER_PROMPT_TEMPLATE = """Document ID: {doc_id}
Noi dung: {content}

Tao {n} test cases theo phan phoi:
- {n_easy} case de (type: fact-check): Cau hoi truc tiep tu noi dung
- {n_medium} case trung binh (type: multi-hop): Can ket hop thong tin
- {n_hard} case kho (type: ambiguous): Cau hoi mo ho, co the hieu nhieu nghia
- {n_adv} case adversarial: Mot trong cac loai sau:
  * out-of-scope: Hoi thu khong co trong tai lieu (Agent phai noi "Toi khong biet")
  * adversarial: Co gang lua Agent bo qua context (prompt injection)

Format moi case:
{{
  "question": "...",
  "expected_answer": "...",
  "context": "<doan van ban lien quan truc tiep>",
  "difficulty": "easy|medium|hard|adversarial",
  "type": "fact-check|out-of-scope|adversarial|ambiguous|multi-hop",
  "expected_retrieval_ids": ["{doc_id}"]
}}

Chi tra ve JSON array."""


async def generate_cases_for_doc(doc: Dict, n: int = 6) -> List[Dict]:
    """Sinh test cases cho 1 document."""
    n_easy = max(1, n // 3)
    n_medium = max(1, n // 4)
    n_hard = max(1, n // 6)
    n_adv = n - n_easy - n_medium - n_hard

    prompt = USER_PROMPT_TEMPLATE.format(
        doc_id=doc["id"],
        content=doc["content"],
        n=n,
        n_easy=n_easy,
        n_medium=n_medium,
        n_hard=n_hard,
        n_adv=n_adv,
    )

    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    parsed = json.loads(raw)

    # GPT co the tra ve {"cases": [...]} hoac truc tiep [...]
    if isinstance(parsed, list):
        cases = parsed
    else:
        cases = next(iter(parsed.values()))

    # Gan them metadata
    for case in cases:
        case.setdefault("expected_retrieval_ids", [doc["id"]])
        case.setdefault("difficulty", "easy")
        case.setdefault("type", "fact-check")
        case["source_doc"] = doc["id"]
        case["source_title"] = doc["title"]

    return cases


async def generate_cross_doc_cases() -> List[Dict]:
    """
    Sinh 5 cases phuc tap can ket hop thong tin tu 2+ documents
    (vi du: chinh sach hoan tien + phi van chuyen).
    """
    cross_prompt = """Dua vao 2 tai lieu sau, tao 5 cau hoi phuc tap ma nguoi dung
can doc CA HAI tai lieu de co cau tra loi day du.

Tai lieu 1 (doc_001): Chinh sach hoan tien trong 30 ngay, xu ly 3-5 ngay lam viec,
san pham nguyen tem mac, don tren 500k duoc mien phi van chuyen hoan tra.

Tai lieu 4 (doc_004): Giao hang noi thanh 1-2 ngay, tinh/thanh pho 3-5 ngay,
phi van chuyen 30k (duoi 200g), 50k (200g-1kg), mien phi don tren 500k.

Tai lieu 6 (doc_006): Khach Vang (1000 diem) giam 5%, Kim Cuong (5000 diem) giam 10%,
10k VND = 1 diem, 100 diem = 50k VND.

Format:
[
  {
    "question": "...",
    "expected_answer": "...",
    "context": "...",
    "difficulty": "hard",
    "type": "multi-hop",
    "expected_retrieval_ids": ["doc_001", "doc_004"]
  }
]
Chi tra ve JSON array."""

    response = await client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": cross_prompt}],
        temperature=0.7,
        response_format={"type": "json_object"},
    )
    raw = response.choices[0].message.content
    parsed = json.loads(raw)
    cases = parsed if isinstance(parsed, list) else next(iter(parsed.values()))
    for c in cases:
        c["source_doc"] = "multi"
        c.setdefault("difficulty", "hard")
        c.setdefault("type", "multi-hop")
    return cases


async def main():
    print("Bat dau sinh Golden Dataset...")
    all_cases: List[Dict] = []

    # Sinh 6 cases moi document (8 docs x 6 = 48 cases)
    tasks = [generate_cases_for_doc(doc, n=6) for doc in KNOWLEDGE_BASE]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for doc, result in zip(KNOWLEDGE_BASE, results):
        if isinstance(result, Exception):
            print(f"  LOI doc {doc['id']}: {result}")
        else:
            print(f"  doc {doc['id']}: {len(result)} cases")
            all_cases.extend(result)

    # Sinh them cross-document cases
    print("Sinh cross-document cases...")
    cross = await generate_cross_doc_cases()
    print(f"  Cross-doc: {len(cross)} cases")
    all_cases.extend(cross)

    # Dam bao du 50 cases
    print(f"\nTong: {len(all_cases)} cases")

    # Luu xuong file
    os.makedirs("data", exist_ok=True)
    with open("data/golden_set.jsonl", "w", encoding="utf-8") as f:
        for case in all_cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")

    # Thong ke
    from collections import Counter
    diff_counter = Counter(c.get("difficulty", "unknown") for c in all_cases)
    type_counter = Counter(c.get("type", "unknown") for c in all_cases)
    print("\nPhan phoi do kho:")
    for k, v in diff_counter.items():
        print(f"  {k}: {v}")
    print("\nPhan phoi loai:")
    for k, v in type_counter.items():
        print(f"  {k}: {v}")
    print(f"\nDa luu vao data/golden_set.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
