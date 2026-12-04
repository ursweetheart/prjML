# Nghiên cứu và kế hoạch học — Đề tài 12

> Chuyển từ `docs/notes/research_original.txt` sang Markdown. Nội dung gốc giữ nguyên; mục 1 là phần tóm tắt **cả nhóm cần học gì**, thêm mới.

## 1. Cả nhóm cần học gì (tóm tắt)

### Học chung (ai cũng phải nói được bằng lời của mình)

1. **Từ số thực sang xác suất**: logit → softmax → log-prob → cross-entropy. Tự tính tay softmax của (2, 1, 0).
2. **Xác suất cơ bản**: kỳ vọng, phân phối đều, nhị thức. Tự làm lại tích phân E[e²] = Δ²/12.
3. **Bức tranh Transformer** (chỉ 5 ý, không cần sâu vào kiến trúc): đoán token kế tiếp · chấm trắc nghiệm bằng xác suất lựa chọn · trọng số là các ma trận W · KV cache (+ GQA) · kiểm tra song song.
4. **Đọc `tiny_transformer.py`**: biết hàm `attention` nhận gì, trả về gì.

### Học theo người (theo kế hoạch ngày)

| Người | Phải học | Dùng ở | Paper / nguồn |
|---|---|---|---|
| **Tuấn** | KV cache và GQA (công thức dung lượng); tốc độ speculative lý thuyết (C.3); chuẩn hóa dữ liệu, kiểm soát nhiễm (contamination); viết báo cáo LaTeX, datasheet, model card | B.5, C.1, C.3, D.1, D.2 | VNHSGE (Dao et al. 2023) |
| **Bằng** | log-prob, softmax của từng lựa chọn; conformal prediction (phân vị, "hoán đổi được", độ phủ) và APS; McNemar, khoảng tin cậy, nhị thức; phân tích bất định, luật từ chối | A.1, A.2, B.1, B.6, C.4, D.3, D.5 | Angelopoulos & Bates (gentle introduction); Romano et al. (APS) |
| **Tùng** | Lượng tử hóa (Δ, sai số Δ²/12, đối xứng/bất đối xứng, theo nhóm, outlier, so với `bitsandbytes`); speculative decoding và rejection sampling; GPU Colab/Kaggle; đo độ trễ, bộ nhớ | A.3, A.4, B.2, B.3, B.4, C.2, D.4 | Leviathan et al. (speculative decoding) |

### Kiến thức tối thiểu và chỗ dùng

| Chủ đề | Cần hiểu | Dùng ở |
|---|---|---|
| Xác suất cơ bản | Kỳ vọng, phân phối đều, nhị thức | B.1, B.4, B.6 |
| Mô hình ngôn ngữ cho xác suất | softmax, log-prob của từng lựa chọn | A.1 |
| Phân vị và "hoán đổi được" | Vì sao lấy phân vị cho độ phủ đảm bảo | A.2, B.1, C.4 |
| Làm tròn / lượng tử hóa | Δ là gì, sai số Δ²/12 | A.3, B.4, C.2 |
| Nhận–loại (rejection sampling) | Vì sao đầu ra đúng bằng phân phối mô hình lớn | A.4, B.2, B.3 |
| KV cache | Nhân các số: lớp × ngữ cảnh × đầu × chiều × byte | B.5, C.1 |
| So sánh cặp | Bảng 2×2 đúng/sai, vì sao chỉ nhìn các câu bất đồng | B.6 |

### Không cần học sâu

Kiến trúc Transformer chi tiết: bài báo chỉ dùng nó như công cụ.

---

## 2. Nội dung tìm hiểu (từ `research_content.md`)

- Từ số thực sang xác suất:
  - Điểm logit (gọi tắt là logit): giá trị thô, chưa chuẩn hóa, nằm trong (−∞, +∞) trước khi chuyển thành xác suất (0–1) trong các bài toán phân loại đa lớp (hồi quy logistic hoặc mạng neuron).
    - Điểm nào đi qua softmax cũng thành dương; softmax giữ nguyên thứ tự lớn nhỏ giữa các lớp (score cao vẫn cao, thấp vẫn thấp).

## 3. Kế hoạch theo ngày và theo người

| Ngày | Tuấn | Bằng | Tùng | Cổng cuối ngày |
|---|---|---|---|---|
| D1 · 24/11 | Dựng ma trận yêu cầu. Repo + môi trường + seed. Tải dữ liệu và kiểm điều khoản. Hỏi thầy | Chọn 3 mô hình, kiểm giấy phép và cutoff. Học log-prob, softmax | Kiểm GPU Colab/Kaggle và ghi log. Chọn cặp mô hình lớn/nhỏ cùng tokenizer. Học xác suất cơ bản | Ma trận đủ dòng; GPU có log |
| D2 · 25/11 | Chuẩn hóa dữ liệu. Chia calibration/test và khóa ngay. Khung datasheet | A.1: chấm theo xác suất lựa chọn + xáo thứ tự | B.4 và C.2 (dễ nhất, tạo đà). Bắt đầu học lượng tử hóa | A.1 chạy được trên vài câu |
| D3 · 26/11 | Kéo đề 2025 (nhóm post-cutoff). Bắt đầu biến thể xáo lựa chọn | So A.1 với lm-eval. Chạy cache log-prob 3 mô hình | A.3 quantizer (đối xứng trước) | Cổng D3 tối: cache có chưa? Còn kịp không? |
| D4 · 27/11 | Học KV cache, làm B.5, C.1. Làm 100 câu diễn đạt lại | Học conformal → A.2 (+ APS), B.1, C.4 | A.3 khớp bitsandbytes. Học speculative decoding | A.2: độ phủ ≈ 1−α |
| D5 · 28/11 | C.3. Khung báo cáo LaTeX | McNemar, khoảng tin cậy, B.6. D.3 trên 5 lần chia | A.4 + kiểm phân phối trên phân phối giả. B.2, B.3 | Cổng D5 tối: A.4 qua kiểm phân phối |
| D6 · 29/11 | D.2: chạy contamination (gốc / diễn đạt lại / xáo / 2025) | D.3 bảng kết quả. Bắt đầu D.5 | D.4: INT8 và INT4 (độ chính xác, ECE, độ trễ, bộ nhớ) | Mọi số là TB ± SD trên ≥5 lần chia |
| D7 · 30/11 | Viết phần dữ liệu + contamination | D.5 (môn không chắc, luật từ chối). Viết phần đánh giá | Speedup speculative trên cặp mô hình thật. Viết phần hiệu năng | Tối: khóa số liệu. Không chạy thêm |
| D8 · 1/12 | Ghép báo cáo, model card, README, nhật ký AI. Rà chéo | Rà chéo | Rà chéo | 20h00 khóa gói. Nộp trước 23h59 |

## 4. Kiến thức tối thiểu cần học

| Chủ đề | Cần hiểu | Dùng ở |
|---|---|---|
| Xác suất cơ bản | Kỳ vọng, phân phối đều, nhị thức | B.1, B.4, B.6 |
| Mô hình ngôn ngữ cho xác suất | softmax, log-prob của từng lựa chọn | A.1 |
| Phân vị và "hoán đổi được" | Vì sao lấy phân vị cho độ phủ đảm bảo | A.2, B.1, C.4 |
| Làm tròn / lượng tử hóa | Δ là gì, sai số Δ²/12 | A.3, B.4, C.2 |
| Nhận–loại (rejection sampling) | Vì sao đầu ra đúng bằng phân phối mô hình lớn | A.4, B.2, B.3 |
| KV cache | Nhân các số: lớp × ngữ cảnh × đầu × chiều × byte | B.5, C.1 |
| So sánh cặp | Bảng 2×2 đúng/sai, vì sao chỉ nhìn các câu bất đồng | B.6 |

**Link paper (đã tìm ngày 25/11/2026, chưa đọc nội dung):**

| Paper | Link | Dùng ở |
|---|---|---|
| Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification* | [arXiv 2107.07511](https://arxiv.org/abs/2107.07511) · [code](https://github.com/aangelopoulos/conformal-prediction) | A.2, B.1, C.4 |
| Romano, Sesia, Candès, *Classification with Valid and Adaptive Coverage* (APS) | [arXiv 2006.02544](https://arxiv.org/abs/2006.02544) | A.2 (APS) |
| Leviathan, Kalman, Matias, *Fast Inference from Transformers via Speculative Decoding* | [arXiv 2211.17192](https://arxiv.org/abs/2211.17192) | A.4, B.2, B.3, C.3 |
| Dao et al., *VNHSGE: VietNamese High School Graduation Examination Dataset for LLMs* | [arXiv 2305.12199](https://arxiv.org/abs/2305.12199) · [repo](https://github.com/Xdao85/VNHSGE) | D.1, D.2 |

**Paper (đọc đúng đoạn cần):** conformal thì Angelopoulos & Bates (gentle introduction), APS thì Romano et al., speculative thì Leviathan et al., dữ liệu thì bài VNHSGE (Dao et al. 2023). Các tên này lấy từ proposal của bạn, mình chưa kiểm xem đã đọc chưa.

## 5. Transformer: chỉ cần hiểu 5 ý

Do trong bài báo của ta chỉ sử dụng Transformer như một công cụ nên không cần tập trung quá sâu vào kiến trúc chi tiết.

| Ý | Nghĩa đơn giản | Dùng ở |
|---|---|---|
| 1. Mô hình đoán token kế tiếp | Đọc một chuỗi chữ, trả về một bảng xác suất cho token tiếp theo (logits → softmax) | A.1, A.2, A.4 |
| 2. Chấm trắc nghiệm | Ghép câu hỏi với từng lựa chọn, xem mô hình cho xác suất cao hơn ở lựa chọn nào | A.1 |
| 3. Trọng số là các ma trận lớn | Phần lớn dung lượng nằm ở các ma trận W (lớp Linear). Lượng tử hóa là làm tròn các số trong W | A.3, B.4 |
| 4. KV cache | Khi sinh chữ, mô hình lưu lại hai bảng K và V của các token trước để khỏi tính lại. Dung lượng = 2 × số lớp × độ dài ngữ cảnh × số đầu KV × chiều mỗi đầu × byte | B.5, C.1 |
| 5. Kiểm tra song song | Mô hình lớn có thể chấm nhiều token nháp trong một lần chạy, nhờ vậy speculative decoding nhanh hơn | A.4, B.2, B.3 |

Ý 4 cần thêm một nhánh: GQA là dùng ít đầu K/V hơn số đầu thường (multi-head), nên KV cache nhỏ đi.

## 6. Kế hoạch học tối nay

| Giờ | Việc | Xong khi |
|---|---|---|
| 40 phút | 1. Từ số thực sang xác suất. Học softmax: cho điểm (logits) 2, 1, 0 → chia thành xác suất cộng lại bằng 1. Rồi học log-prob và cross-entropy là gì. Tự tính tay một ví dụ | Bạn tự tính được softmax của (2, 1, 0) và nói được vì sao chọn lựa chọn có xác suất cao nhất |
| 40 phút | 2. Xác suất cơ bản. Kỳ vọng, phân phối đều. Dùng tích phân để tính E[e²] với e đều trên [−Δ/2, Δ/2], ra Δ²/12 (đây chính là phần 1 của B.4) | Bạn tự làm lại phép tích phân, không nhìn lời giải, và ra Δ²/12 |
| 40 phút | 3. Bức tranh Transformer. Xem một video giải thích, rồi tự vẽ lại một khối decoder lên giấy: vào → attention → cộng → MLP → ra | Bạn nói được 5 ý mình liệt kê hôm trước bằng lời của bạn |
| 30 phút | 4. Đọc `tiny_transformer.py`. Từ trên xuống. Cạnh mỗi hàm ghi 1 câu "nó làm gì". Chỉ đọc, không sửa | Bạn trả lời được "hàm attention nhận gì, trả về gì" |
| 10 phút | 5. Ghi lại 3 câu bạn chưa hiểu, để mình giảng sáng mai | Có danh sách câu hỏi |

Giữa các khối, nghỉ 5 phút.

Gợi ý nguồn học (mình chưa kiểm xem link còn dùng được): chuỗi video về mạng nơ-ron và Transformer của 3Blue1Brown (tìm trên YouTube); với softmax thì tự làm bằng giấy và máy tính cầm tay là đủ.

### Tối nay không nên làm

- Không viết lại tiny Transformer.
- Không đọc paper conformal hay speculative decoding; để D3 và D5.
- Không chỉnh code hay chạy huấn luyện.
