# Ma trận yêu cầu — Đề tài 12 (nhóm 4, lớp QT02)

Nguồn yêu cầu: `docs/assignment/list_of_projects.pdf` (bản 12/11/2026, 46 trang): phần I–II ở tr. 1–2, Đề tài 12 bắt đầu ở tr. 23 (đã kiểm tiêu đề; chưa đối chiếu từng dòng với PDF, nội dung A–D chép từ `docs/assignment/topic_12_task_en.md`). Hạn nộp dự kiến **01/12/2026, 23h59** (giả định, chưa xác nhận với thầy).

**Quy tắc:** chỉ ghi "Có bằng chứng" khi có file hoặc log chỉ ra được. Cột *Hiểu* chỉ tick khi người làm trả lời được các câu ở mục "Câu tự kiểm" mà không nhìn tài liệu, và người rà tự giải lại được một bước.
Trạng thái: **Có bằng chứng** (chưa rà chéo) · **Một phần** · **Chưa làm**. Cập nhật ngày: 30/11/2026 (A.1–A.4, D.2); 02/12/2026 (C.1–C.4; D.1, D.3, D.5); 02/12/2026 tối (kết quả D.2, D.4 từ Kaggle); 02/12/2026 chiều (B, D.2/D.4 notebook, báo cáo, datasheet, model card, tái lập); 03/12/2026 (B.4 sửa bảng; truy cập dữ liệu; checklist bảo vệ).

## Phần A — Cài đặt (20 điểm)

| ID | Yêu cầu | Bằng chứng hiện có | Trạng thái | Làm / rà | Hiểu |
|---|---|---|---|---|---|
| A.1 | Chấm trắc nghiệm theo log-prob các lựa chọn, xáo thứ tự để đo thiên vị vị trí | `scorer.py`, `check_scorer.py`; khớp `lm-eval` (0,320 vs 0,320 trên 100 câu VNHSGE; 0,500 vs 0,500 trên 100 câu MMLU). Chạy toàn bộ bằng code repo: `results/vnhsge_qwen2.5-0.5b.md` (15.827 câu × 4 lần xoay, Qwen2.5-0.5B: độ chính xác 0,4076 ± 0,0077; chọn A 55,8% trong khi đáp án A chỉ 25,6%) và `results/mmlu_3models.md` (3 mô hình) | Có bằng chứng | Bằng / người khác | ☐ |
| A.2 | Split conformal (điểm 1 − p̂) và APS | `conformal.py` (self-test pass 30/11); `results/vnhsge_qwen2.5-0.5b.md`: α=0,1 độ phủ 0,9009 / cỡ 3,111 (APS 0,8939 / 3,231), α=0,05 0,9519 / 3,410; 5 lần chia lại 0,8999 (0,0053); độ phủ theo môn 0,820–0,995. MMLU: `results/mmlu_3models.md` | Có bằng chứng | Bằng / người khác | ☐ |
| A.3 | Lượng tử hóa theo nhóm 8 bit và 4 bit, đối xứng và bất đối xứng, đo sai số từng lớp | `quantizer.py`, `check_quantizer.py`; mô hình tiny: MSE / (Δ²/12) = 0,96–1,02; Qwen2.5-0.5B (168 lớp): `results/quant_error_int{4,8}_{sym,asym}.csv`, tỉ số 0,93–1,01, sai số tương đối INT4 0,097–0,118 (bảng trong ghi chú change `2026-11-27-conformal-and-speculative-decoding`). Chưa so với `bitsandbytes` (đề không yêu cầu) | Có bằng chứng | Tùng / người khác | ☐ |
| A.4 | Speculative decoding (mô hình nhỏ + lớn, chung tokenizer), kiểm phân phối không đổi | `speculative.py` (self-test pass 30/11 trên mô hình đồ chơi). Cặp thật Qwen2.5-0.5B/1.5B **chạy bằng module repo**: `results/a4_speculative_qwen.md` (N = 200.000: χ² p = 0,817, đối chứng p = 0; tỉ lệ chấp nhận 0,8263 so với 1 − TV = 0,8275; vòng đầy đủ γ=4: 3,08 token/lượt so với công thức B.3 3,18) | Có bằng chứng | Tùng / người khác | ☐ |

## Phần B — Chứng minh (25 điểm)

Chứng minh B.1–B.6: `report/sections/phan_b.tex` (02/12). Cột *Hiểu* chỉ tick khi người phụ trách tự trình bày lại được.

| ID | Yêu cầu | Bằng chứng | Trạng thái | Làm / rà | Hiểu |
|---|---|---|---|---|---|
| B.1 | Độ phủ conformal: 1−α ≤ P ≤ 1−α+1/(n+1) | `report/sections/phan_b.tex` (PDF `report/phan_b_rieng.pdf`, cũng trong `report/main.pdf`), mục B.1. | Có bằng chứng | Claude viết / Bằng rà | ☐ |
| B.2 | Speculative: đầu ra có đúng phân phối p; xác suất chấp nhận = 1 − d_TV | `report/sections/phan_b.tex` (PDF `report/phan_b_rieng.pdf`, cũng trong `report/main.pdf`), mục B.2. Tuấn đã học (01/12) | Có bằng chứng | Claude viết / Tùng rà | ☐ |
| B.3 | Số token kỳ vọng mỗi lượt = (1 − a^(γ+1))/(1 − a) | `report/sections/phan_b.tex` (PDF `report/phan_b_rieng.pdf`, cũng trong `report/main.pdf`), mục B.3. | Có bằng chứng | Claude viết / Tùng rà | ☐ |
| B.4 | Lượng tử đều: MSE = Δ²/12; \|wᵀx − ŵᵀx\| ≤ (Δ/2)‖x‖₁; vì sao outlier làm tăng sai số | `report/sections/phan_b.tex` (PDF `report/phan_b_rieng.pdf`, cũng trong `report/main.pdf`), mục B.4. Người khác đã đọc | Có bằng chứng | Claude viết / Tùng rà | ☐ |
| B.5 | Dung lượng KV cache = 2·n_layer·n_ctx·n_kv·d_head·b; so MHA với GQA | `report/sections/phan_b.tex` (PDF `report/phan_b_rieng.pdf`, cũng trong `report/main.pdf`), mục B.5. Tuấn đã học và viết lại theo cách hiểu (01/12) | Có bằng chứng | Claude viết / Tuấn rà | ☐ |
| B.6 | McNemar: n₁₀ cho trước n₁₀+n₀₁ ~ Bin(·,1/2); vì sao kiểm định cặp mạnh hơn | `report/sections/phan_b.tex` (PDF `report/phan_b_rieng.pdf`, cũng trong `report/main.pdf`), mục B.6. | Có bằng chứng | Claude viết / Bằng rà | ☐ |

## Phần C — Bài tập (15 điểm)

| ID | Yêu cầu | Bằng chứng | Trạng thái | Làm / rà | Hiểu |
|---|---|---|---|---|---|
| C.1 | Bộ nhớ trọng số + KV cache của mô hình 7B (32 lớp, d=4096, ngữ cảnh 4096) ở FP16/INT8/INT4, so với GPU 16 GB | `report/sections/phan_c.tex` (PDF: `report/phan_c_rieng.pdf`): trọng số 13,04 / 6,52 / 3,26 GiB, KV 2 GiB ở FP16; FP16 tổng 15,04 GiB (16,15 GB), không phục vụ được trên thực tế; INT8 / INT4 vừa, chạy 4 / 6 chuỗi (KV FP16) hoặc 9 / 25 chuỗi (KV cùng độ chính xác). Giả định MHA, 1 chuỗi | Có bằng chứng | Tuấn (Claude viết) / người khác | ☐ |
| C.2 | Lượng tử tay w=(0,12; −0,5; 0,31; 2,4) 4 bit đối xứng, tính sai số, lặp lại sau khi tách outlier | `report/sections/phan_c.tex`: Δ = 2,4/7, q = (0, −1, 1, 7), MSE 0,0100; tách 2,4: Δ = 0,5/7, q = (2, −7, 4), MSE 0,00028 (giảm ~36 lần); khớp `quantize()` trong `quantizer.py` | Có bằng chứng | Tuấn (Claude viết) / Tùng rà | ☐ |
| C.3 | a=0,8, γ∈{2,4,8}: số token kỳ vọng và speedup lý thuyết, chi phí draft = 5% | `report/sections/phan_c.tex`: E[T] = 2,44 / 3,36 / 4,33; speedup 2,22× / 2,80× / 3,09× (chi phí γ·0,05 + 1); γ = 8 là γ nguyên tốt nhất | Có bằng chứng | Tuấn (Claude viết) / người khác | ☐ |
| C.4 | Từ 20 điểm nonconformity (**thầy cung cấp**), tính ngưỡng q̂ với α=0,1 và tập dự đoán | `report/sections/phan_c.tex`: cách làm đầy đủ (k = ⌈21·0,9⌉ = 19, q̂ = s₍₁₉₎); ví dụ bằng **số liệu minh họa** (q̂ = 0,84, tập {A, B}), khớp `threshold()`. **Chưa có bộ 20 điểm của thầy** | Một phần, chờ số liệu của thầy | Tuấn (Claude viết) / Bằng rà | ☐ |

## Phần D — Ứng dụng (30 điểm)

| ID | Yêu cầu | Bằng chứng hiện có | Trạng thái | Làm / rà | Hiểu |
|---|---|---|---|---|---|
| D.1 | ≥ 3.000 câu trắc nghiệm, chuẩn hóa, gắn môn / năm / độ khó | `data/processed/vnhsge.jsonl`: **15.827** bản ghi, id không trùng, chia calibration 7.909 / test 7.918; kiểm tay 30/30 khớp nguồn (ghi chú 20/11). Độ khó: `results/vnhsge_difficulty.csv`, theo tỉ lệ đúng trên 3 mô hình × 4 phép dịch: dễ 3.693 / trung bình 6.586 / khó 5.548. Đây là độ khó **thực nghiệm**, không phải mức chính thức (nguồn để trống `level`) | Có bằng chứng | Tuấn (Claude viết) / người khác | ☐ |
| D.2 | Kiểm soát nhiễm: tập sau cutoff, biến thể diễn đạt lại và xáo lựa chọn, so độ chính xác | Chạy trên Kaggle T4 ngày 02/12 (29 phút): `results/d2_contamination.md`, `d2_report_kaggle.txt`, `d2_report_local.txt`. Daily Oracle sau − trước cutoff +1,4/+4,5/+3,0 pp; hoán vị gốc − dịch +0,4–0,8 pp, tỉ lệ chữ cái cũ 0,965–1,023; diễn đạt lại 206 cặp (bộ lọc thêm luật chữ Hán và luật chứa nguyên văn phương án), −1 đến −4 pp, p ≥ 0,11. Báo cáo mục D.2, bảng 7 | Có bằng chứng | Tuấn | ☐ |
| D.3 | ≥ 3 mô hình mã nguồn mở: độ chính xác ± khoảng tin cậy, McNemar theo cặp, conformal α∈{0,05; 0,1}, độ phủ theo môn | `results/vnhsge_3models.md`: Qwen2.5-0.5B / 1.5B / 3B, độ chính xác 0,4076 / 0,5062 / 0,5874 (± 0,0077–0,0078); McNemar cả 3 cặp p ≤ 8,92e-105; độ phủ α = 0,1 qua 5 lần chia 0,8999 / 0,9009 / 0,8984; History thiếu phủ (0,820–0,842). Chỉ một họ mô hình | Có bằng chứng | Tuấn (Claude viết) / Bằng rà | ☐ |
| D.4 | So FP16/INT8/INT4 về độ chính xác, ECE, độ trễ, bộ nhớ; speedup speculative trên câu cần suy luận dài | Chạy trên Kaggle T4 ngày 02/12 (60 phút): `results/d4_deployment.md`, `d4_report_kaggle.txt`, `d4_spec_runs.csv`. INT8 không khác FP16 (p ≥ 0,36); NF4 −2,2–2,6 pp, INT4 A.3 −4,0–4,4 pp; bnb chậm hơn FP16 ở lô cỡ 1. Suy đoán γ=2/4/8: 1,06/0,93/0,69 lần, a ≈ 0,80, C.3 khớp đến 0,01 lần, c = 0,661. Báo cáo mục D.4 | Có bằng chứng | Tùng | ☐ |
| D.5 | Phân tích môn và dạng câu bất định; đề xuất luật từ chối dựa trên kích thước tập dự đoán | `results/vnhsge_3models.md`: câu có công thức và các môn Toán, Lý, Hóa, Sinh có tập lớn nhất. Luật cố định trước (chỉ trả lời khi tập α = 0,1 có 1 phương án): trả lời 0,091 / 0,212 / 0,298 số câu, đúng 0,7981 / 0,8711 / 0,8886; **không hơn** baseline chọn theo xác suất lớn nhất (0,8162 / 0,8765 / 0,8979) | Có bằng chứng | Tuấn (Claude viết) / Bằng rà | ☐ |

## Yêu cầu chung (PDF tr. 1–2)

| Yêu cầu | Bằng chứng | Trạng thái |
|---|---|---|
| Ít nhất một cài đặt phần A được dùng trực tiếp trong D | `scorer.py` (A.1) và `conformal.py` (A.2) chạy trong D.3 / D.5 (`notebooks/vnhsge_three_models.ipynb`) | Có bằng chứng |
| Seed cố định; **mean ± SD trên ≥ 5 lần chạy hoặc 5 fold**; siêu tham số chỉ chọn trên validation | D.3: 5 lần chia calibration/test (seed 0–4), mean (SD) độ phủ và kích thước tập cho 3 mô hình × 2 α (`results/vnhsge_3models.md`). Luật từ chối D.5 cố định trước khi chạy, không chọn gì trên test | Có bằng chứng |
| Báo cáo LaTeX 25–40 trang, đủ chứng minh | `report/main.tex` → `report/main.pdf`, 36 trang: A, B, C, D (đủ số liệu D.2, D.4), kết luận, tài liệu tham khảo, 4 phụ lục; 0 lỗi, 0 overfull. Phụ lục 3 (khai báo AI) chờ nhóm xác nhận | Có bằng chứng |
| Repo Git + tệp môi trường + lệnh tái lập | `pyproject.toml`, `uv.lock`, `README.md`, `reproduce.sh` (tải dữ liệu đã ghim, dựng lại JSONL, in hash, chạy mọi self-test; in thứ tự notebook Colab) | Có bằng chứng |
| Datasheet cho dữ liệu | `docs/datasheet_vnhsge.md`, `docs/datasheet_mmlu.md`, `docs/datasheet_dailyoracle.md`; tóm tắt ở Phụ lục 1 của báo cáo | Có bằng chứng |
| Model card cho mô hình ở D | `docs/model_card_qwen2.5.md` có dòng D.2, D.4; tóm tắt ở Phụ lục 2 | Có bằng chứng |
| Khai báo phạm vi dùng AI trong phụ lục (đề ghi "Không dùng bản AI miễn phí") | Bản nháp ở Phụ lục 3 của `report/main.tex` (dựa trên lịch sử Git); **nhóm phải đọc và xác nhận** | Một phần |
| Tuân thủ điều khoản nguồn, robots.txt, tốc độ truy cập | Mục *Access* trong 3 datasheet; ghi chú Truyện Kiều trong `README.md`; robots.txt đọc 03/12/2026; không cào web, mỗi nguồn một lần tải. Giấy phép ở mục "Distribution and licence" của từng datasheet (VNHSGE không có file license, không phân phối lại) | Có bằng chứng |
| Mốc: tuần 1 đề cương + kế hoạch dữ liệu; tuần 2 tiến độ (A, B, dữ liệu D); tuần 3 nộp + bảo vệ | Proposal đã soạn; chưa rõ đã nộp | Cần xác nhận |

## Điểm cần quyết định hoặc cần hỏi thầy

1. **Dữ liệu có đủ 3.000 câu không?** Câu có năm và loại đề chính thức/minh họa chỉ có 1.396 + 1.593 = **2.989** (< 3.000). Đạt 3.000 nhờ đề luyện (12.838 câu, không rõ nguồn/năm) hoặc thu thêm đề 2024/2025. Cần thầy xác nhận có chấp nhận đề luyện không.
2. **Bộ 20 điểm nonconformity cho C.4** từ thầy.
3. **Hạn nộp thật** (proposal ghi 3 tuần; kế hoạch 1 tuần ghi 27/11; giả định hiện tại 01/12).
4. **Mô hình và giấy phép** — xem bảng dưới.
5. **Cutoff dữ liệu huấn luyện** không có trong model card Qwen2.5-3B; cần nguồn khác hoặc ghi "chưa xác minh" (proposal đã dự phòng bằng kiểm biến thể diễn đạt lại).

## Mô hình ứng viên (kiểm ngày 24/11 qua API Hugging Face)

| Mô hình | Số tham số | Giấy phép (tag HF) | Truy cập | Ghi chú |
|---|---|---|---|---|
| Qwen2.5-0.5B | 0,49 B | Apache-2.0 | Mở | Đã tải vào cache máy; làm mô hình nháp |
| Qwen2.5-1.5B | 1,54 B | Apache-2.0 | Mở | |
| Qwen2.5-3B | 3,09 B | `other` (Qwen Research License) | Mở | Dùng cho nghiên cứu; đọc kỹ điều khoản trước khi công bố trọng số |
| Llama-3.2-3B | 3,21 B | llama3.2 | **Khóa, cần duyệt thủ công** | Cần tài khoản HF + chấp nhận giấy phép |
| Gemma-2-2B | 2,61 B | gemma | **Khóa, cần duyệt thủ công** | Như trên |
| Qwen3-4B (dự phòng) | 4,02 B | Apache-2.0 | Mở | Không bị khóa; cùng họ Qwen nên là "mô hình khác" ở mức yếu |

- **Cặp speculative:** Qwen2.5-3B và Qwen2.5-0.5B có `tokenizer.json` giống hệt (SHA-256 `c0382117…` cùng giá trị cho cả hai).
- **GPU máy này:** RTX 3050 Laptop **4 GB**. 0,5B FP16 chạy được tại chỗ; các mô hình ~3B (~6 GB FP16) cần Colab/Kaggle.
- Cutoff dữ liệu huấn luyện: model card Qwen2.5-3B không nêu; thẻ Llama/Gemma chưa đọc được do bị khóa.

## Câu tự kiểm (3 câu "vì sao" cho mỗi mục, để tick cột *Hiểu*)

Câu hỏi kèm đáp án ngắn, chia theo người phụ trách: `docs/notes/checklist_bao_ve.md`.

- **A.1:** Vì sao dùng log-prob thay vì để mô hình tự sinh chữ cái? Xáo thứ tự để đo gì? Sai lệch 0,32 → 0,37 khi lấy trung bình 4 phép dịch nói lên điều gì?
- **A.2 / B.1:** Vì sao lấy phân vị thứ ⌈(n+1)(1−α)⌉? "Hoán đổi được" đòi hỏi gì ở cách chia calibration/test? Vì sao cận trên cần điểm khác nhau?
- **A.3 / B.4 / C.2:** Δ lấy từ đâu trong code? Vì sao MSE = Δ²/12? Vì sao outlier làm Δ to ra?
- **A.4 / B.2 / B.3:** Vì sao phần dư (p−q)₊ được dùng khi bị loại? Vì sao xác suất chấp nhận = 1 − d_TV? Điều gì thay đổi khi a tăng?
- **B.5 / C.1:** KV cache lưu cái gì? Vì sao GQA làm nó nhỏ đi?
- **B.6 / D.3:** Vì sao chỉ nhìn các câu hai mô hình bất đồng? Vì sao kiểm định cặp mạnh hơn?
