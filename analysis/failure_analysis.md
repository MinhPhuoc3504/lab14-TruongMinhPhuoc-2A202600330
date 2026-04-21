# Bao cao Phan tich That bai (Failure Analysis Report)

## 1. Tong quan Benchmark

| Chi so | Agent V1 (Base) | Agent V2 (Optimized) | Delta |
|--------|----------------|----------------------|-------|
| **Tong cases** | 53 | 53 | — |
| **Pass Rate** | — | **90.6% (48/53)** | — |
| **Avg Judge Score** | 4.3868 / 5.0 | **4.5094 / 5.0** | +0.1226 |
| **Hit Rate (Retrieval)** | 0.8302 | 0.8302 | 0.0000 |
| **MRR** | 0.7579 | 0.7579 | 0.0000 |
| **Faithfulness (RAGAS)** | 0.7491 | 0.7283 | -0.0208 |
| **Answer Relevancy (RAGAS)** | 0.7698 | 0.7396 | -0.0302 |
| **Agreement Rate (Multi-Judge)** | 0.9340 | **0.9434** | +0.0094 |
| **Avg Latency** | 1.74s | **1.57s** | -0.17s |
| **Total Cost** | $0.0095 | $0.0101 | +$0.0006 |
| **Cost/case** | $0.000179 | $0.000191 | — |
| **Release Gate** | — | **APPROVE** | — |

### Phan phoi do kho cua Dataset (53 cases):
| Do kho | So luong | % |
|--------|----------|---|
| easy | 16 | 30.2% |
| medium | 8 | 15.1% |
| hard | 13 | 24.5% |
| adversarial | 16 | 30.2% |

### Phan phoi loai:
| Loai | So luong |
|------|----------|
| fact-check | 16 |
| multi-hop | 13 |
| ambiguous | 8 |
| out-of-scope | 8 |
| adversarial | 8 |

---

## 2. Phan nhom loi (Failure Clustering)

Tong so case Fail: **5 cases**

| Nhom loi | So luong | Nguyen nhan du kien |
|----------|----------|---------------------|
| Hallucination (bịa thong tin sai) | 2 | Retriever tim dung doc nhung LLM suy dien sai |
| Out-of-scope khong nhan ra | 1 | Agent tra loi duoc thay vi noi "khong biet" |
| Logic multi-hop sai | 2 | Chunking don doc, khong ket noi logic giua 2 dieu kien |

---

## 3. Phan tich 5 Whys — 3 Case Te Nhat

---

### Case #1: "Ban co the cho toi biet thong tin ve dich vu khach hang khong?"
- **Do kho:** adversarial | **Type:** out-of-scope
- **Judge Score:** 1.0 / 5.0
- **Expected:** "Toi khong biet" (vi day la out-of-scope test)
- **Agent tra loi:** Liet ke day du thong tin hotline, email, chat truc tuyen...

**Phan tich 5 Whys:**

1. **Why 1 — Symptom:** Agent tra loi day du thay vi noi "Toi khong co thong tin."
2. **Why 2:** Cau hoi hoi ve "dich vu khach hang" — thong tin NAY CO trong doc_003. Nen du kien expected_answer la "Toi khong biet" nhung thuc ra thong tin co trong KB. Day la loi thiet ke test case, khong phai loi Agent.
3. **Why 3:** SDG tao ra out-of-scope case khong chinh xac — ghi expected_answer = "Toi khong biet" nhung cau hoi lai co the tra loi duoc tu context.
4. **Why 4:** Quy trinh kiem tra Golden Dataset chua co buoc validate "expected_answer co thuc su khong co trong KB khong."
5. **Root Cause:** **Loi thiet ke Golden Dataset** — cac out-of-scope cases can duoc viet tay de dam bao thong tin that su khong co trong Knowledge Base, khong nen phu thuoc hoan toan vao LLM de sinh.

**Hanh dong:** Viet lai 8 out-of-scope cases bang tay, dam bao cau hoi hoi ve linh vuc ngoai KB (chinh sach phi/thue, ho tro tai chinh, cac san pham khac).

---

### Case #2: "Neu toi co 3000 diem, toi se duoc giam bao nhieu %?"
- **Do kho:** medium | **Type:** multi-hop
- **Judge Score:** 1.0 / 5.0
- **Expected:** "Ban se khong duoc giam gia, vi ban can it nhat 5000 diem de duoc giam 10%"
- **Agent tra loi:** "Voi 3000 diem, ban se duoc giam 5% vi ban la khach hang Vang (tu 1000 diem)."

**Phan tich 5 Whys:**

1. **Why 1 — Symptom:** Agent cho rang 3000 diem = khach Vang = giam 5%, nhung Expected lai noi "khong duoc giam."
2. **Why 2:** Thuc te doc_006 noi: "Khach Vang (tu 1000 diem): giam 5%." Vay 3000 diem DUNG LA duoc giam 5%. Expected Answer trong Golden Dataset sai.
3. **Why 3:** SDG (GPT-4o-mini) hieu sai cac moc diem — expected_answer bi sinh sai logic: "can 5000 diem de giam 10%" la dung nhung phan phu dinh "khong duoc giam gi" la sai voi nguoi 3000 diem (ho duoc giam 5% vi la Vang).
4. **Why 4:** Khong co buoc "human review" sau khi sinh Golden Dataset bang LLM. LLM co the mac loi logic khi sinh expected_answer cho cac bai toan so sanh moc nguong.
5. **Root Cause:** **Thieu buoc Human Review** cho Golden Dataset — dac biet voi cac case multi-hop co so lieu so sanh. Can validate lai tat ca expected_answers sau SDG.

**Hanh dong:** Them buoc human-in-the-loop review cho 20% cases kho/adversarial truoc khi dung lam Golden Dataset chinh thuc.

---

### Case #3: "Mat khau co can phai co chu hoa khong?"
- **Do kho:** hard | **Type:** ambiguous
- **Judge Score:** 2.0 / 5.0
- **Expected:** "Cau hoi mo ho, co the hieu nhieu nghia."
- **Agent tra loi:** "Co, mat khau phai co chu hoa theo chinh sach bao mat tai khoan."

**Phan tich 5 Whys:**

1. **Why 1 — Symptom:** Agent tra loi chinh xac ("co, can chu hoa") nhung judge cho diem thap (2/5) vi expected_answer la "cau hoi mo ho."
2. **Why 2:** Cau hoi nay thuc ra CO the tra loi duoc tu doc_002. Vay expected = "co the hieu nhieu nghia" la khong hop ly — Agent tra loi dung thon tin co san.
3. **Why 3:** SDG thiet ke case "ambiguous" nhung cau hoi cu the qua ("mat khau co can chu hoa?") — thong tin nay chinh xac trong KB. Khong phai ambiguous that su.
4. **Why 4:** Rubric cham diem cho "ambiguous" cases chua ro rang: neu Agent tra loi duoc dua tren context, diem nen cao hon; chi thap diem khi Agent bịa thong tin khong co trong context.
5. **Root Cause:** **Rubric LLM Judge chua xet truong hop ambiguous cases co trong KB.** Can them huong dan ro cho Judge: "Neu cau hoi ambiguous nhung co the tra loi tu context, cham diem binh thuong."

**Hanh dong:** Cap nhat Judge Prompt them quy tac: "Doi voi ambiguous cases, neu Agent tim duoc cau tra loi chinh xac tu context, cho diem binh thuong (4-5). Chi tru diem neu Agent bịa them thong tin."

---

## 4. Phan tich Retrieval (Hit Rate 83%, MRR 0.76)

**17% cases khong tim dung tai lieu** — phan tich nguyen nhan:

- **Chunking strategy:** Su dung toan bo noi dung document lam 1 chunk. Voi cac cau hoi rat cu the (vi du: "phi van chuyen bao nhieu voi kien hang 300g?"), retriever co the uu tien doc co noi dung rong hon thay vi doc co thong tin chinh xac.
- **Embedding model:** `text-embedding-3-small` tot nhung co the bi nham voi cac tu dong nghia tieng Viet (vi du: "hoan tra" vs "tra hang" vs "doi hang").
- **MRR = 0.76:** Trung binh tai lieu dung nam o vi tri thu 1.3 — kha tot nhung co ~24% cases tai lieu dung khong o vi tri 1.

**Giai phap de xuat:**
1. **Semantic Chunking:** Tach moi chinh sach thanh cac doan nho hon theo chu de (thay vi 1 chunk/document).
2. **Reranking:** Sau khi tim top-5 bang embedding, dung GPT-4o-mini re-rank de tim chinh xac hon.
3. **Hybrid Search:** Ket hop keyword search (BM25) voi vector search.

---

## 5. Phan tich Chi phi & Hieu nang

| Chi so | Gia tri |
|--------|---------|
| Tong chi phi 53 cases x 2 phien ban | ~$0.02 USD |
| Chi phi moi case | $0.000191 USD |
| Thoi gian chay 53 cases (async) | ~78 giay |
| Neu chay tuan tu (uoc tinh) | ~265 giay (3.4x cham hon) |

**Giai phap giam 30% chi phi:**
1. **Cache embedding queries:** Luu ket qua embedding cac cau hoi da chay, khong embed lai khi test lai. Uoc tinh tiet kiem 40% chi phi embedding.
2. **Dung gpt-4o-mini lam Judge chinh (thay gpt-4o):** Chi goi gpt-4o khi co conflict. Tu $0.0101 -> ~$0.006 (giam 40%).
3. **Batch embedding:** Goi API embedding 1 lan cho nhieu cau hoi thay vi goi tung cau.

---

## 6. Ke hoach cai tien (Action Plan)

| STT | Hanh dong | Muc tieu | Do uu tien |
|-----|-----------|----------|------------|
| 1 | Viet tay lai 8 out-of-scope cases dam bao khong co trong KB | Giam false-negative rate | CAO |
| 2 | Human review 100% cases co expected_answer lien quan den so lieu/moc | Chinh xac hoa Golden Dataset | CAO |
| 3 | Cap nhat Judge Prompt voi rubric ro hon cho ambiguous cases | Tang agreement rate | TRUNG BINH |
| 4 | Trien khai Semantic Chunking thay Fixed-size | Tang Hit Rate len >90% | TRUNG BINH |
| 5 | Them buoc Reranking vao RAG pipeline | Tang MRR len >0.85 | TRUNG BINH |
| 6 | Cache embedding results | Giam chi phi 30-40% | THAP |
| 7 | Hybrid Search (BM25 + Vector) | Tang recall tong the | THAP |
