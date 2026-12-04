# Kế hoạch 4 ngày — Đề tài 12 (cả nhóm cùng học toàn bộ kiến thức)

Giả định: 3 thành viên, mỗi người làm 8–10 giờ/ngày, GPU miễn phí (Colab hoặc Kaggle, T4 16 GB).

**Nguyên tắc:** ba người cùng học tất cả 7 chủ đề, không chia phần học. Việc **viết code và chạy thí nghiệm** vẫn chia người chính / người rà, vì thế mới kịp 4 ngày. Mỗi mô-đun phải qua một bước rà mà người rà tự chạy lại được.

## Năm quyết định kỹ thuật để kịp 4 ngày

| # | Quyết định | Lý do |
|---|---|---|
| 1 | Dùng bộ VNHSGE công khai trên GitHub (khoảng 19k câu trắc nghiệm đề THPT), không scrape PDF. Đề 2025 chỉ lấy nếu còn giờ. | OCR và parse PDF là việc chậm nhất. |
| 2 | Chạy mỗi mô hình đúng một lần, lưu log-prob của A/B/C/D ra đĩa. Mọi thống kê (CI, McNemar, conformal, APS, ECE) tính trên CPU từ cache. | "≥ 5 lần chạy" thành 5 lần chia calibration/test khác nhau trên cache, không tốn thêm GPU. |
| 3 | Dùng 4 mô hình nhỏ: Qwen2.5-0.5B, 1.5B, 3B và một mô hình họ khác (Gemma-2-2B hoặc Llama-3.2-3B, cả hai phải xin quyền truy cập). Dự phòng: Qwen3-4B. | Cặp suy đoán là 0.5B (nháp) và 3B (đích), cùng tokenizer. |
| 4 | Hoán vị phương án (4 phép dịch vòng) trên mọi câu. Diễn đạt lại chỉ làm trên 200–300 câu mẫu. | Hoán vị chỉ tốn thêm lượt chạy mô hình. Diễn đạt lại tiếng Việt chất lượng cao không kịp cho hàng nghìn câu. |
| 5 | Không huấn luyện Transformer nhỏ. Kiểm chứng A.4 bằng LM giả (bảng chuyển trạng thái ngẫu nhiên, từ vựng 20–50 token), dùng đúng hàm `speculative_decode()`, đếm tần suất so với phân phối đích chính xác. Sau đó kiểm thêm trên cặp Qwen. | Tiết kiệm khoảng nửa ngày. Điều cần chứng minh là "phân phối không đổi", LM giả đủ để chứng minh. |

## Khối lượng học: khoảng 14,5 giờ mỗi người

| # | Chủ đề | Giờ | Học ở | Gắn với |
|---|---|---|---|---|
| 1 | Nền chung: mô hình ngôn ngữ, tokenizer, log-prob | 2 | Ngày 1 | A.1 |
| 2 | Dữ liệu và nhiễm dữ liệu (VNHSGE, hoán vị, diễn đạt lại) | 1,5 | Ngày 1 | D.1, D.2 |
| 3 | Dự đoán phù hợp và APS | 3 | Ngày 1 | A.2, B.1, C.4 |
| 4 | Thống kê đánh giá: CI, McNemar, ECE | 1,5 | Ngày 2 | B.6, D.3 |
| 5 | Lượng tử hóa | 3 | Ngày 2 | A.3, B.4, C.2 |
| 6 | Giải mã suy đoán | 3 | Ngày 3 | A.4, B.2, B.3, C.3 |
| 7 | KV cache và GQA | 1,5 | Ngày 3 | B.5, C.1 |

Thứ tự theo phụ thuộc: chủ đề nào cần cho code của ngày nào thì học trước đó.

## Cách học chung (4 bước cho mỗi chủ đề)

1. **Đọc riêng 40–60 phút**: mỗi người đọc cùng tài liệu (mục đọc ở bảng cuối).
2. **Thảo luận 20–30 phút**: một người đứng bảng giải thích, hai người kia chất vấn. Mỗi chủ đề đổi người đứng bảng.
3. **Tự kiểm viết tay**: mỗi người trả lời các câu hỏi của chủ đề, không nhìn tài liệu. Sai thì đọc lại.
4. **Viết chứng minh liên quan ngay tại chỗ**: một người viết lên bảng, hai người kia kiểm từng bước. Cuối ngày mỗi người tự chép lại **một** chứng minh bằng lời của mình.

Mẹo: **khởi động tác vụ chạy cache trên GPU rồi mới đi học**. GPU chạy trong lúc cả nhóm đọc.

## Lịch 4 ngày

### Ngày 1 — Nền, dữ liệu, conformal (học khoảng 6,5 giờ)

| Giờ | Việc |
|---|---|
| 1 | Chủ đề 1. Cùng chạy Qwen2.5-0.5B trong Colab, in log-prob token kế tiếp. |
| 2 | Chủ đề 2. Tải VNHSGE và xem cấu trúc. |
| 3 | **Code, chia việc:** người 1 chuyển dữ liệu sang JSONL (câu hỏi, 4 phương án, đáp án, môn, năm, loại đề; bỏ câu có hình, đáp án rỗng, trùng, môn Văn; chia calibration/test phân tầng theo môn). Người 2 viết A.1 (scorer, hoán vị). Người 3 chuẩn bị môi trường và khởi động chạy cache mô hình đầu tiên. |
| 3 | Chủ đề 3, đọc và thảo luận (B.1). |
| 1 | Viết `conformal.py` (A.2) trên log-prob giả, mỗi người cùng xem. |
| 0,5 | Tự kiểm viết tay, teach-back. |

**Cuối ngày 1:** có JSONL, scorer khớp `lm-eval` (trong khoảng 1% trên 100 câu), cache đang chạy, mọi người trả lời được câu tự kiểm của chủ đề 1–3.

### Ngày 2 — Thống kê, lượng tử hóa (học khoảng 4,5 giờ)

| Giờ | Việc |
|---|---|
| 1,5 | Chủ đề 4 (B.6). |
| 3 | Chủ đề 5 (B.4), kèm tính tay C.2 cùng nhau. |
| 4 | **Code, chia việc:** người 1 làm D.3 (CI, McNemar, conformal, APS, độ phủ theo môn, 5 lần chia). Người 2 làm D.2 (so gốc, hoán vị, diễn đạt lại). Người 3 viết `quantizer.py` (A.3), kiểm MSE ≈ Δ²/12. |
| 1 | Mỗi người rà phần của người khác. |

**Cuối ngày 2:** D.2, D.3 có số liệu; quantizer đạt test. Bài kiểm viết tay chủ đề 1–5.

### Ngày 3 — Suy đoán, KV cache, thí nghiệm hiệu quả (học khoảng 4,5 giờ)

| Giờ | Việc |
|---|---|
| 3 | Chủ đề 6 (B.2, B.3). Chủ đề khó nhất, để thời gian dư. |
| 1,5 | Chủ đề 7 (B.5), cùng tính C.1. |
| 4 | **Code, chia việc:** người 1 viết `speculative_decode()` (A.4) trên LM giả và kiểm phân phối. Người 2 chạy D.4 lượng tử trên Qwen (độ chính xác, ECE, độ trễ, bộ nhớ; dùng `bitsandbytes` cho độ trễ thật). Người 3 làm C.3, C.4 và D.5 (luật từ chối theo kích thước tập dự đoán). |
| 1 | Rà chéo. |

**Cuối ngày 3:** chốt số liệu, **không chạy thí nghiệm mới sau tối nay**. Bài kiểm viết tay cả 7 chủ đề.

### Ngày 4 — Báo cáo và vấn đáp

| Giờ | Việc |
|---|---|
| Sáng | Mỗi người viết LaTeX một phần, nhưng **phần viết là phần của người khác làm ra**, để kiểm tra đã hiểu chưa. |
| Trưa | Ghép báo cáo (25–40 trang), datasheet, model card, phụ lục khai báo dùng AI. Chạy lại repo trên môi trường sạch (seed cố định, tệp môi trường, lệnh tái lập). |
| Chiều | Vấn đáp thử: mỗi người bị hỏi cả chứng minh lẫn code của cả ba phần. Bài kiểm viết tay cuối. Sửa lỗi rồi nộp. |

## Bảng tài liệu và câu tự kiểm

Tên tài liệu ghi theo trí nhớ, chưa kiểm lại đường dẫn; hãy tìm lại bằng tên để lấy đúng bản.

| Chủ đề | Tài liệu và mục đọc | Câu tự kiểm |
|---|---|---|
| 1. Nền chung | Karpathy "Let's build GPT" (phần đầu); khóa LLM của Hugging Face (tokenizer, model) | Vì sao chấm trắc nghiệm bằng log-prob của token A/B/C/D? Tokenizer có phân biệt "A" và " A" không? |
| 2. Dữ liệu và nhiễm | Bài báo VNHSGE; README `lm-evaluation-harness` | Câu gốc đúng nhiều hơn câu diễn đạt lại thì gợi ý điều gì, và vì sao chưa kết luận chắc? |
| 3. Conformal, APS | Angelopoulos & Bates, "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification" (phần 1–2, phụ lục); Romano et al. 2020 (APS) | Vì sao chỉ số ⌈(n+1)(1−α)⌉? Vì sao cận trên cần các điểm phân biệt? Độ phủ biên khác độ phủ có điều kiện thế nào? |
| 4. Thống kê | Guo et al. 2017 "On Calibration of Modern Neural Networks" (ECE); tài liệu scipy `binomtest` | Vì sao McNemar chỉ dùng n₁₀, n₀₁? Vì sao ghép cặp mạnh hơn so hai tỷ lệ độc lập? |
| 5. Lượng tử | Jacob et al. 2018 (mục 2); Dettmers et al. 2022 "LLM.int8()" (phần outlier) | MSE = Δ²/12 từ đâu? Vì sao một outlier làm sai số cả nhóm tăng? |
| 6. Suy đoán | **Leviathan et al. 2023** "Fast Inference from Transformers via Speculative Decoding" (mục 2–3, phụ lục); Chen et al. 2023 (DeepMind) | Vì sao đầu ra đúng phân phối p? Vì sao xác suất chấp nhận = 1 − d_TV? Vì sao E[token] = (1−a^(γ+1))/(1−a)? |
| 7. KV cache, GQA | Shazeer 2019 (MQA); Ainslie et al. 2023 (GQA) | Vì sao có hệ số 2? GQA giảm KV cache bao nhiêu lần? |

Các bài báo ở chủ đề 3 và 6 có sẵn chứng minh gần với B.1–B.3. Đọc để hiểu, rồi **viết lại bằng lời của mình**. Chép nguyên văn sẽ không qua được vấn đáp.

## Cắt giảm nếu trễ

**Phần học và bài kiểm viết tay không được cắt.** Chỉ cắt thí nghiệm, theo thứ tự:

1. Bỏ tập 2025, chỉ giữ kiểm tra bằng câu diễn đạt lại.
2. Giảm câu diễn đạt lại xuống 100 câu.
3. Hoán vị đủ 4 phép dịch vòng chỉ trên tập con 3.000 câu.
4. Lượng tử bất đối xứng chỉ chạy trên mô hình nhỏ nhất.
5. Báo cáo xuống 25 trang.

**Không được cắt:** cache log-prob, test phân phối A.4, sáu chứng minh B, bài kiểm viết tay, buổi vấn đáp thử.

## Việc hỏi thầy ngay ngày 1

- 20 điểm không phù hợp cho C.4.
- Có chấp nhận đề luyện VNHSGE không (đề gốc yêu cầu đề thi chính thức và đề minh họa; câu có năm và loại đề rõ ràng thì tách riêng để dự phòng).
- Hạn nộp thật.

## Rủi ro

- Học 14,5 giờ mỗi người trong 3 ngày đầu chiếm khoảng 40% thời gian làm việc, nên phần thí nghiệm sẽ mỏng.
- Chủ đề 6 (suy đoán) có thể chạy quá giờ và lấn sang buổi code của ngày 3.
- Mô hình thứ 4 bị khóa quyền truy cập: xin quyền HF ngay hôm nay, hoặc dùng Qwen3-4B làm dự phòng.
- Chưa kiểm: tài liệu còn truy cập được không, giấy phép của VNHSGE, GPU miễn phí có đủ cho 4 mô hình trong một buổi không.
