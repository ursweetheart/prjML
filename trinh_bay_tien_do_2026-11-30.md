# Báo cáo tiến độ: Nhóm 4, lớp QT02 (30/11/2026)

*Bản trình bày ngắn. Bản đầy đủ: `bao_cao_tien_do_2026-11-30.md`. Trạng thái tính đến commit `70dd8b8` trên nhánh `Tuan`.*

## 1. Nhóm và đề tài

Nhóm 4, lớp QT02: **Trần Xuân Tuấn** (nhóm trưởng), **Trần Xuân Bằng**, **Phạm Việt Tùng**.
**Đề tài 12** (TS. Phạm Văn Khánh): *"Đánh giá có bảo đảm thống kê, lượng tử hóa và suy luận hiệu quả cho mô hình ngôn ngữ"*, áp dụng trên đề thi trắc nghiệm tiếng Việt.

## 2. Hiểu đề tài một cách đơn giản

Cho các mô hình ngôn ngữ mã nguồn mở làm đề trắc nghiệm, rồi trả lời 4 câu hỏi:

1. **Điểm có thật không**, hay mô hình đã thuộc đề? (kiểm soát nhiễm dữ liệu)
2. **Tin kết quả được đến đâu?** Mô hình đưa một *tập đáp án* có bảo đảm chứa đáp án đúng với xác suất 90% hoặc 95% (conformal prediction).
3. **Thu nhỏ mô hình** từ 16 bit xuống 8 hoặc 4 bit thì chất lượng giảm bao nhiêu? (lượng tử hóa)
4. **Sinh nhanh hơn** mà không đổi kết quả? Mô hình nhỏ đoán trước, mô hình lớn kiểm lại (speculative decoding).

Thang điểm: A (cài đặt) 20, B (chứng minh) 25, C (bài tập) 15, D (ứng dụng) 30, báo cáo và bảo vệ 10.

## 3. Quá trình tìm hiểu

- Đọc đề, tách thành **ma trận yêu cầu**: mỗi mục một dòng, ghi bằng chứng, trạng thái và người làm.
- Lập lộ trình học 7 chủ đề (khoảng 14,5 giờ mỗi người), gắn với từng mục, mỗi chủ đề có tài liệu gốc (Angelopoulos & Bates, Leviathan et al.…).
- Chốt quyết định kỹ thuật lớn: **chạy mỗi mô hình một lần, lưu log-prob**, mọi thống kê tính lại từ cache.
- Phát hiện hai bộ dữ liệu ban đầu đều ra đời trước cutoff của mô hình, nên đi tìm và kiểm tra các bộ có ngày. Thầy đồng ý dùng tiếng Anh cho phần kiểm soát nhiễm.

## 4. Công cụ

- **Mô hình và tính toán:** PyTorch, Hugging Face `transformers`, NumPy và SciPy.
- **Kiểm chứng:** `lm-eval` và self-test của từng module.
- **Mô hình:** Qwen2.5 0.5B / 1.5B / 3B, dùng chung tokenizer.
- **GPU:** Colab T4 chạy thẳng từ VS Code; máy cá nhân 4 GB dùng để chạy thử.
- **Quản lý:** Git và GitHub (Pull Request), OpenSpec, Google Drive.
- **AI:** Claude Code, sẽ khai báo trong phụ lục.

## 5. Tập dữ liệu

| Tập | Số câu | Dùng cho |
|---|---|---|
| **VNHSGE** (đề THPT) | 15.827 câu sạch, từ 17.054 câu gốc | Bộ chính cho A và D |
| **MMLU** | 13.826 | Đối chứng tiếng Anh |
| **Daily Oracle** (ICML 2025) | 18.555 câu có ngày đăng, **2.680 câu sau khi Qwen2.5 phát hành** | D.2: so độ chính xác trước và sau cutoff trên cùng nguồn dữ liệu |

## 6. Phân công

- **Tuấn:** dữ liệu, kiểm soát nhiễm, KV cache (B.5, C.1, C.3), ghép báo cáo.
- **Bằng:** đánh giá và thống kê (A.1, A.2, B.1, B.6, C.4, D.3, D.5).
- **Tùng:** lượng tử hóa và speculative decoding (A.3, A.4, B.2–B.4, C.2, D.4).

Mỗi module có người rà chéo. Kế hoạch 1 tuần ban đầu bị trễ, nhóm chuyển sang kế hoạch 8 ngày (24/11–01/12).

## 7. Đã làm được

**Phần A: hoàn thành, mọi kết quả chạy bằng chính code trong repo.**

- **A.1:** khớp `lm-eval` 100% trên 100 câu. Chấm 15.827 câu VNHSGE: độ chính xác **0,408 ± 0,008**. Mô hình **chọn A ở 56% số câu, trong khi A chỉ đúng ở 26%**. Lấy trung bình qua 4 lần xoay đáp án nâng độ chính xác từ 0,36 lên 0,41.
- **A.2:** độ phủ **0,901** (α = 0,1) và **0,952** (α = 0,05), đúng lý thuyết. Theo môn thì lệch, từ 0,82 (Sử) đến 0,995 (Toán).
- **A.3:** 168 lớp của Qwen 0.5B, sai số khớp Δ²/12 (tỉ số 0,93–1,01). Ở 4 bit, bất đối xứng tốt hơn đối xứng (9,7% so với 11,8%).
- **A.4:** cặp Qwen 0.5B/1.5B, 200.000 lần chạy. Phân phối đầu ra khớp mô hình đích (p = 0,82); đối chứng bằng mô hình nháp bị bác bỏ hoàn toàn. Tỉ lệ chấp nhận **0,826 so với 1 − TV = 0,828**. Vòng sinh đầy đủ: 3,08 token mỗi lượt, công thức B.3 cho 3,18.

**Phần D: đã bắt đầu**

- **D.1:** dữ liệu sạch; datasheet cho MMLU và Daily Oracle.
- **D.2:** tập sau cutoff đã sẵn sàng; tiền xử lý chạy trên máy và trên Colab cho kết quả giống hệt từng byte.
- **D.3:** trên MMLU đủ 3 mô hình (0,49 / 0,61 / 0,66, McNemar đều có ý nghĩa). Trên VNHSGE mới có 0.5B (1/3 mô hình).

**Hạ tầng:** repo đã sắp lại. Mỗi notebook nhúng sẵn code repo, kiểm sha256 dữ liệu và được chạy thử trước khi chạy trên Colab.

## 8. Vướng mắc

1. Hạn nộp chưa xác nhận, nhóm đang giả định 23h59 ngày 01/12.
2. C.4 cần bộ 20 điểm của thầy, nhóm chưa có.
3. Đề chính thức và minh họa chỉ có **2.989 câu**, chưa đủ 3.000. Cần thầy cho tính cả đề luyện.
4. Cutoff của Qwen2.5 không công bố; nhóm dùng ngày phát hành (19/09/2024) làm mốc.
5. GPU hạn chế: máy 4 GB, Colab miễn phí phải giữ kết nối khi chạy.
6. Llama và Gemma bị khóa, dự phòng bằng Qwen3-4B.
7. **Phần B và C chưa có bản viết nào; cột "Hiểu" còn trống ở mọi mục.** Đây là rủi ro lớn nhất cho vấn đáp.

## 9. Kiến thức còn thiếu (ước lượng cho Tuấn)

| Chủ đề | Ước lượng |
|---|---|
| Mô hình ngôn ngữ, log-prob | ~50% |
| Dữ liệu và nhiễm dữ liệu | ~60% |
| Conformal, APS | ~10% |
| CI, McNemar, ECE | ~5% |
| Lượng tử hóa | ~5% |
| Speculative decoding | ~5% |
| KV cache, GQA (phần của Tuấn) | ~5% |

**Lý thuyết đạt khoảng 15–25% (điểm giữa khoảng 18%), tính theo trọng số giờ học.** Phần vận hành thì vững. Đây là ước lượng thô, chỉ dựa trên những gì quan sát được.

## 10. Kế hoạch 2 ngày tới

B và C không cần GPU, nên đem lại nhiều điểm nhất trên mỗi giờ. Bật GPU trước, viết chứng minh trong lúc chờ.

| | Tuấn | Bằng | Tùng |
|---|---|---|---|
| **30/11 sáng** | Colab: chấm VNHSGE với 1.5B và 3B (khoảng 90 phút); notebook chấm Daily Oracle với 0.5B | Học conformal, viết **B.1** | Viết **B.2, B.3** (có số liệu A.4 để minh họa) |
| **30/11 chiều** | **B.5, C.1, C.3**; viết D.2 | **B.6**, D.3 trên VNHSGE | **B.4, C.2** |
| **30/11 tối** | Rà chéo chứng minh; mở PR `Tuan` → `master` | | |
| **01/12 sáng** | Ghép LaTeX, datasheet VNHSGE, model card | D.5; C.4 (nếu có dữ liệu) | D.4 tối thiểu: INT8/INT4 trên 0.5B |
| **01/12 chiều** | Phụ lục AI, README chạy lại | Viết phần đánh giá | Viết phần hiệu năng |
| **01/12 tối** | **Vấn đáp thử**, nộp trước 23h59 | | |

Nếu không kịp, cắt theo thứ tự: biến thể diễn đạt lại → đo độ trễ D.4 → mô hình 3B. **Không cắt:** 6 chứng minh B và buổi vấn đáp thử.

*Kế hoạch 2 ngày là đề xuất, cả nhóm chưa thống nhất; cần sửa nếu hạn nộp thật khác 01/12.*
