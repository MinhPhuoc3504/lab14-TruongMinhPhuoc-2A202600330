# Individual Reflection Report
## Lab Day 14 — AI Evaluation Factory

| Thong tin | Chi tiet |
|-----------|----------|
| **Ho va ten** | Truong Minh Phuoc |
| **Ma sinh vien** | 2A202600330 |
| **Ngay nop** | 2026-04-21 |
| **Repository** | Lab14-AI-Evaluation-Benchmarking |

---

## 1. Tom tat dong gop ca nhan

Vi lam viec doc lap (1 nguoi), toi tu thuc hien toan bo cac module cua he thong,
bao gom: thiet ke Golden Dataset, xay dung RAG Agent, Retrieval Evaluator,
Multi-Judge Engine, Async Runner, Regression Testing va Failure Analysis.

---

## 2. Nhung gi da xay dung

### 2.1 Moi truong & Cai dat
- Tao virtual environment (`venv`) de quan ly dependencies doc lap voi he thong.
- Cau hinh `.env` chua `OPENAI_API_KEY`, dam bao key khong duoc commit len git.
- Cai dat cac thu vien: `openai`, `python-dotenv`, `tqdm`.

### 2.2 Golden Dataset — `data/synthetic_gen.py`

Thiet ke Knowledge Base gom **8 documents** ve chinh sach cua mot he thong
ho tro khach hang (hoan tien, bao mat, van chuyen, bao hanh, thanh toan...).

Su dung `GPT-4o-mini` de tu dong sinh **53 test cases** theo phan phoi da dang:

| Do kho | So luong | Mo ta |
|--------|----------|-------|
| easy | 16 | Cau hoi truc tiep tu tai lieu |
| medium | 8 | Can suy luan don gian |
| hard | 13 | Cau hoi mo ho, nhieu nghia |
| adversarial | 16 | Out-of-scope, prompt injection |

| Loai case | So luong |
|-----------|----------|
| fact-check | 16 |
| multi-hop | 13 |
| ambiguous | 8 |
| out-of-scope | 8 |
| adversarial | 8 |

**Diem ky thuat:** Moi case co truong `expected_retrieval_ids` de tinh Hit Rate.
Cross-document cases (5 cases) yeu cau ket hop thong tin tu 2 documents khac nhau.

### 2.3 RAG Agent — `agent/main_agent.py`

Xay dung `SimpleVectorDB` dung **in-memory cosine similarity** tren embedding
`text-embedding-3-small`:

```
Cau hoi -> embed(cau_hoi) -> cosine_sim voi tat ca docs -> top-3 chunks
       -> GPT-4o-mini doc top-3 chunks -> sinh cau tra loi
```

Xay dung 2 phien ban Agent de phuc vu Regression Testing:

- **Agent V1:** System prompt co ban — "Tra loi dua tren context."
- **Agent V2:** System prompt chi tiet hon — Co 5 quy tac ro rang:
  chi dua tren context, phai noi "khong biet" neu out-of-scope,
  khong duoc suy dien, tra loi ngan gon chinh xac, neu so lieu chinh xac.

### 2.4 Retrieval Evaluator — `engine/retrieval_eval.py`

Implement day du 2 metrics:

**Hit Rate:** Kiem tra xem it nhat 1 expected_id co nam trong top-3 retrieved khong.
```
hit_rate = so_case_tim_dung / tong_so_case
```

**MRR (Mean Reciprocal Rank):** Do vi tri trung binh cua tai lieu dung.
```
MRR = trung_binh(1 / vi_tri_tai_lieu_dung)
```

Ket qua: Hit Rate = **83.0%**, MRR = **0.7579**

### 2.5 Multi-Judge Engine — `engine/llm_judge.py`

Trien khai **consensus logic** voi 2 model Judge khac nhau:

| Judge | Model | Vai tro |
|-------|-------|---------|
| Judge #1 | `gpt-4o` | Manh, chinh xac, lam trong tai khi conflict |
| Judge #2 | `gpt-4o-mini` | Nhanh, re, lam judge thu hai |

**Conflict Resolution Logic:**
- Neu `|score_1 - score_2| <= 1`: AGREE → `final_score = (s1+s2)/2`
- Neu `|score_1 - score_2| > 1`: CONFLICT → goi lai `gpt-4o` voi prompt de quyet dinh

**Agreement Rate do:** Tren 53 cases:
- Fully agree (diff=0): tinh agreement = 1.0
- Partial agree (diff=1): tinh agreement = 0.5
- Conflict (diff>1): tinh agreement = 0.0
- **Ket qua: Agreement Rate = 94.3%** (rat cao, 2 judge nhat quan)

**Position Bias Check:** Implement `check_position_bias()` — doi cho response A va B,
kiem tra xem judge co doi y khong. Dung de validate do tin cay cua judge.

### 2.6 RAGAS Metrics — trong `engine/runner.py`

Tinh 2 metrics RAGAS bang LLM (GPT-4o-mini):

**Faithfulness:** Tach cau tra loi thanh cac menh de (claims), kiem tra tung menh de
co duoc ho tro boi context hay khong. `faithfulness = claims_supported / total_claims`

**Answer Relevancy:** LLM danh gia truc tiep muc do lien quan cua cau tra loi
voi cau hoi (thang 0.0-1.0).

Ket qua V2: Faithfulness = **0.7283**, Relevancy = **0.7396**

### 2.7 Async Runner — `engine/runner.py`

Toan bo pipeline chay **bat dong bo (async)** bang `asyncio.gather()`:

```
Moi case: Agent.query() || Faithfulness() || Relevancy() chay song song
5 cases / batch chay song song (tranh Rate Limit)
53 cases hoan thanh trong 77 giay thay vi ~265 giay neu chay tuan tu
```

Ngoai ra tracking **cost per case**: uoc tinh chi phi API cho tung case
dua tren so token su dung.

### 2.8 Regression Testing & Release Gate — `main.py`

Chay ca V1 va V2 tren cung 1 dataset, so sanh tong hop:

| Metric | V1 (Base) | V2 (Optimized) | Delta |
|--------|-----------|----------------|-------|
| Avg Judge Score | 4.3868 | **4.5094** | +0.1226 |
| Hit Rate | 0.8302 | 0.8302 | 0.0000 |
| MRR | 0.7579 | 0.7579 | 0.0000 |
| Faithfulness | 0.7491 | 0.7283 | -0.0208 |
| Relevancy | 0.7698 | 0.7396 | -0.0302 |
| Agreement Rate | 0.9340 | **0.9434** | +0.0094 |
| Avg Latency | 1.737s | **1.569s** | -0.168s |

**Auto Release Gate Logic:**
```
APPROVE neu:
  - avg_score >= 3.0 (nguong toi thieu)
  - hit_rate >= 0.5
  - agreement_rate >= 0.5
  - V2 cai thien it nhat 1 chi so chinh
  - V2 khong giam qua 5% bat ky chi so chinh nao

BLOCK neu vi pham bat ky dieu kien tren
```

Ket qua: **APPROVE** — V2 cai thien Judge Score +0.12, latency giam 10%.

---

## 3. Ket qua cuoi cung

| Chi so | Gia tri | Nhan xet |
|--------|---------|---------|
| Tong test cases | 53 | Vuot muc yeu cau 50+ |
| Pass rate | 90.6% | 48/53 cases dat |
| Judge Score | 4.51 / 5.0 | Rat tot |
| Hit Rate | 83.0% | Kha tot, con cai thien |
| MRR | 0.7579 | Tai lieu dung trung binh o vi tri 1.3 |
| Faithfulness | 0.7283 | Can cai thien chunking |
| Agreement Rate | 94.3% | 2 judge rat nhat quan |
| Thoi gian chay | 77 giay | < 2 phut (dat yeu cau) |
| Chi phi / case | $0.000191 | Rat hieu qua |

---

## 4. Nhung khai niem da hieu sau qua lab nay

### Hit Rate vs MRR
Hit Rate chi no "co tim thay hay khong", MRR no "tim thay o vi tri thu may."
Mot he thong co Hit Rate cao nhung MRR thap co nghia la tai lieu dung thuong
nam cuoi danh sach — LLM co the bo qua, gay ra hallucination.

### Faithfulness vs Answer Relevancy
Hai chieu do doc lap nhau:
- **Faithfulness thap** = LLM bịa them thong tin (hallucination) — loi o generation
- **Relevancy thap** = tra loi lac de — loi o retrieval hoac prompting
Mot cau tra loi co the faithful (trung thuc voi context) nhung khong relevant (lac de),
va nguoc lai.

### Multi-Judge va Agreement Rate
Chi dung 1 judge thi ket qua bi pha thuoc vao model do (self-enhancement bias,
verbosity bias). Agreement Rate cao (94.3%) chung to he thong danh gia cua toi
kha khach quan. Khi 2 judge bat dong (conflict_resolved=True xay ra 1 lan trong 53 cases),
logic tu dong goi judge manh hon de quyet dinh.

### Position Bias
LLM judge co xu huong thich response duoc dat o vi tri dau tien.
Kiem tra bang cach doi cho A/B va xem judge co doi y khong.
Day la diem mat ngu trong cac he thong danh gia chi dua vao 1 lan goi.

### Async vs Sequential
Chay async giam thoi gian tu ~265 giay xuong 77 giay (3.4x nhanh hon).
Dieu nay quan trong trong moi truong san xuat voi hang nghin eval cases.

### Chi phi Eval
Tong chi phi: $0.0101 cho 53 cases x 2 phien ban = 106 lan chay.
Chi phi trung binh: $0.000191/case. De giam 30%, co the:
1. Cache embedding queries (tiet kiem ~40% embedding cost)
2. Chi goi gpt-4o khi conflict (thay vi moi case)
3. Batch embedding nhieu cau cung luc

---

## 5. Kho khan gap phai va cach giai quyet

### Van de 1: Unicode encoding tren Windows
**Trieu chung:** `UnicodeEncodeError: charmap codec can't encode character`
khi in ky tu tieng Viet va emoji ra console Windows.

**Giai quyet:** Them `sys.stdout.reconfigure(encoding='utf-8')` o dau cac script debug.
Trong code chinh, tranh dung emoji va ky tu Unicode dac biet trong print statements.

### Van de 2: Golden Dataset co expected_answer sai
**Trieu chung:** Case "3000 diem duoc giam bao nhieu %" — Agent tra loi dung (5%)
nhung ground truth ghi sai la "khong duoc giam gi."

**Giai quyet:** Phan tich trong failure_analysis.md: day la loi cua SDG process,
khong phai loi Agent. Can human review sau khi sinh dataset bang LLM.

### Van de 3: Out-of-scope cases bi sai thiet ke
**Trieu chung:** Case hoi ve "dich vu khach hang" — thong tin nay CO trong KB
nhung expected_answer ghi la "Toi khong biet."

**Giai quyet:** Root cause la out-of-scope cases can duoc viet tay, khong nen
hoan toan phu thuoc LLM de sinh. Da de xuat trong Action Plan.

### Van de 4: openai library version moi (v2.x) co API khac
**Trieu chung:** `AsyncOpenAI` API thay doi mot so tham so so voi v1.x.

**Giai quyet:** Doc lai documentation, su dung `response_format={"type": "json_object"}`
thay vi cac cach cu. Dam bao tat ca async calls dung `await`.

---

## 6. Nhung gi lam tot nhat

1. **Multi-Judge Consensus:** Logic xu ly conflict hoan chinh — goi judge thu 3 khi bat dong,
   khong chi lay trung binh. Day la cach tiep can chuan trong san xuat thuc te.

2. **Async Pipeline:** 53 cases chay xong trong 77 giay (< 2 phut yeu cau),
   su dung batch processing de tranh rate limit.

3. **Position Bias Check:** Day la tinh nang nang cao it nhom lam duoc,
   chung to hieu sau ve cac diem yeu cua LLM Judge.

4. **Cost Tracking:** Tracking chi phi tung case giup co cai nhin ro rang ve
   trade-off giua chat luong va chi phi khi scale len.

5. **Failure Analysis sau:** Phan tich 5 Whys phat hien duoc loi the su la o
   **Golden Dataset** (thiet ke sai), khong phai loi Agent —
   day la insight quan trong trong thuc te.

---

## 7. Neu co them thoi gian, se cai thien

1. **Semantic Chunking:** Tach moi document thanh cac chunks nho hon theo chu de
   → tang Hit Rate len khoang 90%+.

2. **Reranking Layer:** Sau khi tim top-5 bang embedding, dung cross-encoder
   de rerank → tang MRR.

3. **Human-in-the-loop cho Golden Dataset:** Review thu cong 100% cases
   co expected_answer phuc tap truoc khi dung lam ground truth.

4. **Embedding Cache:** Luu ket qua embedding vao SQLite de tai su dung
   khi chay lai benchmark → giam ~40% chi phi.

5. **Dashboard HTML:** Xuat ket qua benchmark ra file HTML voi bieu do
   thay vi chi co JSON.
