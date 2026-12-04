# Báo cáo tiến độ, Nhóm 4, lớp QT02 (30/11/2026)

Trạng thái tính đến commit `70dd8b8` trên nhánh `Tuan` (30/11/2026). Số liệu lấy từ repo, các file kế hoạch và các lần chạy đã ghi trong `results/`.

## 1. Nhóm và đề tài

- **Nhóm 4, lớp QT02:** Trần Xuân Tuấn (nhóm trưởng), Trần Xuân Bằng, Phạm Việt Tùng.
- **Đề tài 12** (GVHD: TS. Phạm Văn Khánh): *"Đánh giá có bảo đảm thống kê, lượng tử hóa và suy luận hiệu quả cho mô hình ngôn ngữ"*, áp dụng trên đề thi trắc nghiệm tiếng Việt.

## 2. Hiểu đề tài một cách đơn giản

Cho các mô hình ngôn ngữ mã nguồn mở làm đề trắc nghiệm, rồi trả lời 4 câu hỏi:

1. **Điểm có thật không**, hay mô hình đã thuộc đề? (kiểm soát nhiễm dữ liệu) (kiểm tra xem mô hình có từng được huấn luyện trên tập data này hay không)
2. **Tin kết quả được đến đâu?** Không chỉ đưa một đáp án, mô hình đưa một *tập đáp án* có bảo đảm chứa đáp án đúng với xác suất 90% hoặc 95% (conformal prediction).
3. **Thu nhỏ mô hình** từ 16 bit xuống 8 hoặc 4 bit thì chất lượng giảm bao nhiêu? (lượng tử hóa)
4. **Sinh văn bản nhanh hơn** mà không đổi kết quả? Dùng một mô hình nhỏ đoán trước, mô hình lớn kiểm lại (speculative decoding).

Đề có 4 phần: A (cài đặt, 20 điểm), B (chứng minh, 25), C (bài tập, 15), D (ứng dụng, 30), cộng 10 điểm báo cáo và bảo vệ.

## 3. Quá trình tìm hiểu đề tài

- Đọc đề (`docs/assignment/`), tách thành **ma trận yêu cầu** (`docs/planning/requirements-matrix.md`): mỗi mục A–D một dòng, ghi bằng chứng, trạng thái và người làm.
- Lập danh sách kiến thức cần học: 7 chủ đề, khoảng 14,5 giờ mỗi người, gắn với từng mục (log-prob và softmax, conformal, thống kê, lượng tử hóa, speculative decoding, KV cache). Mỗi chủ đề có tài liệu gốc, ví dụ Angelopoulos & Bates cho conformal và Leviathan et al. cho speculative decoding.
- Ghi chú phần đã học (logit → softmax, các bước của A.1) trong `docs/notes/`.
- Chốt quyết định kỹ thuật lớn: **chạy mỗi mô hình một lần, lưu log-prob ra đĩa**, mọi thống kê tính lại từ cache, không tốn thêm GPU.
- Khi phát hiện hai bộ dữ liệu ban đầu đều ra đời trước cutoff của mô hình, nhóm đi tìm và kiểm tra các bộ dữ liệu có ngày, hỏi thầy, và được đồng ý dùng dữ liệu tiếng Anh cho phần kiểm soát nhiễm.

## 4. Công cụ

| Nhóm việc | Công cụ |
|---|---|
| Mô hình và tính toán | Python, PyTorch, Hugging Face `transformers`; NumPy và SciPy cho thống kê |
| Kiểm chứng | `lm-evaluation-harness`, dùng để đối chiếu bộ chấm tự viết; self-test cho mỗi module |
| Mô hình | Qwen2.5-0.5B / 1.5B / 3B (giấy phép mở, cùng tokenizer nên dùng được cho speculative decoding) |
| GPU | Google Colab T4, chạy thẳng từ VS Code qua extension Colab; máy cá nhân RTX 3050 4 GB để chạy thử |
| Quản lý | Git và GitHub (mỗi phần một Pull Request), OpenSpec (mỗi tính năng có proposal, thiết kế và danh sách việc trước khi code), Google Drive (`My Drive/prjML/`) lưu dữ liệu và kết quả |
| Trợ lý AI | Claude Code hỗ trợ viết code và tra cứu. **Sẽ khai báo đầy đủ trong phụ lục** theo yêu cầu của đề | (NOTE: trong slide tôi không muốn nói về cái này)

## 5. Tập dữ liệu

| Tập | Số câu | Dùng cho | Lý do chọn |
|---|---|---|---|
| **VNHSGE** (đề thi THPT, Dao et al. 2023) | 15.827 câu sạch (từ 17.054 câu gốc: bỏ câu có hình, câu trùng, môn Văn) | Bộ chính cho A và D | Công khai, đúng đề thi tiếng Việt, không phải scrape PDF |
| **MMLU** (Hendrycks et al. 2021) | 13.826 câu | Bộ tiếng Anh đối chứng | Benchmark chuẩn, so được với các công bố khác |
| **Daily Oracle** (ICML 2025, CC-BY-4.0) | 18.555 câu, mỗi câu có ngày đăng | **D.2, kiểm soát nhiễm** | VNHSGE và MMLU đều ra đời trước khi Qwen2.5 phát hành. Daily Oracle có **2.680 câu sau ngày phát hành Qwen2.5**, cùng quy trình và cùng nguồn tin với các câu trước đó, nên so được độ chính xác trước và sau cutoff một cách công bằng |

## 6. Phân công (NOTE: Tôi chưa muốn đề cập đến phần này: khi nào chúng ta làm xong tôi sẽ chia đầu việc sau hiểu đơn giản là ta làm trước rồi chia sau)

- **Tuấn:** dữ liệu, kiểm soát nhiễm, test bed Transformer tự viết, KV cache (B.5, C.1, C.3), ghép báo cáo.
- **Bằng:** đánh giá và thống kê (A.1, A.2, B.1, B.6, C.4, D.3, D.5).
- **Tùng:** hiệu năng, gồm lượng tử hóa và speculative decoding (A.3, A.4, B.2–B.4, C.2, D.4).
- Nguyên tắc: mỗi module có một người rà chéo, để cả ba đều giải thích được khi vấn đáp.

## 7. Đã làm được

**Phần A: hoàn thành, mọi kết quả chạy bằng chính code trong repo**

- **A.1, bộ chấm:** khớp `lm-eval` 100% trên 100 câu. Trên 15.827 câu VNHSGE với Qwen2.5-0.5B (T4, 8,8 phút): độ chính xác **0,408 ± 0,008**. Mô hình thiên vị rõ đáp án A: **chọn A ở 56% số câu, trong khi A chỉ đúng ở 26%**. Lấy trung bình qua 4 lần xoay đáp án nâng độ chính xác từ 0,36 lên 0,41.
- **A.2, conformal:** α = 0,1 cho độ phủ **0,901**; α = 0,05 cho **0,952**, đúng với lý thuyết; 5 lần chia lại ngẫu nhiên ổn định quanh 0,900. Theo từng môn thì lệch, từ 0,82 (Sử) đến 0,995 (Toán), vì bảo đảm conformal chỉ đúng trên toàn bộ tập.
- **A.3, lượng tử hóa:** chạy trên 168 lớp của Qwen 0.5B. Sai số khớp công thức Δ²/12 (tỉ số 0,93–1,01); ở 4 bit, bất đối xứng tốt hơn đối xứng (sai số tương đối 9,7% so với 11,8%).
- **A.4, speculative decoding:** kiểm trên mô hình nhỏ và trên cặp thật Qwen 0.5B (nháp) / 1.5B (đích) bằng chính module trong repo: 200.000 lần chạy, phân phối đầu ra khớp phân phối mô hình đích (χ² p = 0,82; đối chứng bằng mô hình nháp bị bác bỏ hoàn toàn), tỉ lệ chấp nhận 0,826 so với lý thuyết 1 − TV = 0,828. Vòng sinh đầy đủ (γ = 4) cho 3,08 token mỗi lượt gọi mô hình lớn, gần công thức B.3 (3,18).

**Phần D: đã bắt đầu**

- **D.1:** VNHSGE 15.827 câu đã chuẩn hóa, chia calibration/test; datasheet cho MMLU và Daily Oracle.
- **D.2:** đã có tập sau cutoff (Daily Oracle, 18.555 câu có ngày), tiền xử lý tái lập được (chạy local và Colab cho file giống hệt từng byte).
- **D.3:** trên MMLU đủ 3 mô hình (độ chính xác 0,49 / 0,61 / 0,66, McNemar theo từng cặp đều có ý nghĩa, conformal theo nhóm môn). Trên VNHSGE mới có cache log-prob của 0.5B (1/3 mô hình).

**Hạ tầng:** repo đã sắp lại (`src/`, `notebooks/`, `results/`, `docs/`, `openspec/`); mỗi notebook Colab nhúng sẵn code repo và kiểm sha256 dữ liệu, chạy thử trên máy trước khi chạy Colab.

Chi tiết: `results/vnhsge_qwen2.5-0.5b.md`, `results/a4_speculative_qwen.md`, `results/mmlu_3models.md`, `results/quant_error_*.csv`.

## 8. Vướng mắc

2. **C.4** cần bộ 20 điểm nonconformity do thầy cung cấp, nhóm chưa có.
3. **Yêu cầu ≥ 3.000 câu đề chính thức:** đề chính thức và đề minh họa có năm rõ ràng chỉ được **2.989 câu**. Đủ 3.000 phải tính cả đề luyện, cần thầy cho phép.
4. **Cutoff của Qwen2.5** không được công bố. Nhóm dùng ngày phát hành (19/09/2024) làm mốc an toàn.
5. **GPU:** máy cá nhân chỉ 4 GB, Colab gói miễn phí có giới hạn và cần giữ máy kết nối khi chạy, nên mô hình 3B và các phép đo độ trễ phải xếp lịch chạy trên Colab.
6. **Mô hình khác họ** (Llama, Gemma) bị khóa, phải xin quyền; nếu không được thì dùng Qwen3-4B làm dự phòng.
7. **Phần B và C chưa có bản viết nào**, và cột "Hiểu" trong ma trận còn trống ở mọi mục: rủi ro lớn nhất cho vấn đáp.

## 9. Kiến thức còn thiếu: ước lượng cho Tuấn

Cách ước lượng: so 7 chủ đề trong kế hoạch học (14,5 giờ, đã gán trọng số theo giờ) với những gì Tuấn đã ghi chú, đã hỏi và đã làm. Chỉ dựa trên những gì quan sát được (phiên làm việc, ghi chú trong repo), nên đây là **ước lượng thô**.

| Chủ đề | Giờ | Bằng chứng | Ước lượng |
|---|---|---|---|
| 1. Mô hình ngôn ngữ, tokenizer, log-prob | 2 | Có ghi chú logit → softmax và các bước A.1 | ~50% |
| 2. Dữ liệu và nhiễm dữ liệu | 1,5 | Đã tự đặt câu hỏi về cutoff, chọn dataset, hiểu vì sao cần câu sau cutoff | ~60% |
| 3. Conformal, APS | 3 | Chưa thấy câu hỏi hay ghi chú nào về cơ chế | ~10% |
| 4. CI, McNemar, ECE | 1,5 | Chưa có | ~5% |
| 5. Lượng tử hóa | 3 | Chưa có | ~5% |
| 6. Speculative decoding | 3 | Chưa có | ~5% |
| 7. KV cache, GQA (phần của Tuấn: B.5, C.1) | 1,5 | Chưa có | ~5% |

**Kiến thức lý thuyết: khoảng 15–25% (điểm giữa khoảng 18%).** Phần vận hành (Git, Colab, Drive, quy trình OpenSpec, quản lý dữ liệu) vững hơn nhiều. Các câu hỏi gần đây (Colab, quota, chọn notebook, chạy thử và chạy thật) đều thuộc phần vận hành, nên ước lượng lý thuyết chưa đổi.

## 10. Kế hoạch 2 ngày tới (30/11 và 01/12)

Nguyên tắc: **B (25 điểm) và C (15 điểm) không cần GPU** nên điểm thu được trên mỗi giờ là cao nhất. Bật các lượt chạy GPU trước, rồi viết chứng minh trong lúc chờ (giữ VS Code mở để phiên Colab không bị ngắt).

**Hôm nay, 30/11**

| | Tuấn | Bằng | Tùng |
|---|---|---|---|
| Sáng | Bật Colab: chấm VNHSGE với 1.5B và 3B (khoảng 90 phút); tạo notebook chấm Daily Oracle với 0.5B (khoảng 8 phút) | Học conformal, viết **B.1** | Học speculative decoding, viết **B.2, B.3** (có sẵn số liệu A.4 để minh họa) |
| Chiều | Học KV cache, viết **B.5, C.1, C.3**. Viết D.2 (so độ chính xác trước và sau cutoff) | **B.6**, D.3 trên VNHSGE (CI, McNemar, conformal từ cache) | **B.4, C.2** |
| Tối | Rà chéo: mỗi người đọc và giải thích lại một chứng minh của người khác; mở Pull Request `Tuan` → `master` | | |

**Ngày mai, 01/12**

| | Tuấn | Bằng | Tùng |
|---|---|---|---|
| Sáng | Ghép báo cáo LaTeX; datasheet VNHSGE, model card | D.5 (luật từ chối theo kích thước tập dự đoán); C.4 nếu có dữ liệu của thầy | D.4 tối thiểu: INT8/INT4 trên 0.5B (độ chính xác, bộ nhớ) |
| Chiều | Phụ lục khai báo AI; README chạy lại | Viết phần đánh giá | Viết phần hiệu năng |
| Tối | **Vấn đáp thử**, rồi nộp trước 23h59 | | |

**Nếu không kịp, cắt theo thứ tự:** biến thể diễn đạt lại (D.2) → đo độ trễ D.4 → mô hình 3B. **Không cắt:** 6 chứng minh B, buổi vấn đáp thử.

*Kế hoạch 2 ngày là đề xuất, chưa có cả nhóm đồng ý; cần sửa nếu hạn nộp thật khác 01/12.*
