**Kịch bản thuyết trình Đề tài 12 (bản gọn, khoảng 4,5–5 phút)**  
File slide: `~/Downloads/Topic_12.pptx` (9 slide). Bản dài, để đọc hiểu và chuẩn bị hỏi đáp: `kich_ban_thuyet_trinh_ban_dai.md`.  
Cách đọc:  
- **\[LÀM\]** là việc làm bằng tay.  
- **\[NÓI\]** là lời nói. Nói xong một đoạn thì ngừng một nhịp.  
- **\[chỉ …\]** đứng đầu đoạn là lúc chỉ tay vào đâu trên slide.  
- Mốc thời gian tính theo tốc độ đọc thực tế của bạn (bản dài 3.280 tiếng đọc hết 14 phút).  
  
---  
**Trước khi lên (không tính giờ)**  
**\[LÀM\]**  
1. Mở `Topic_12.pptx`, kiểm tra chữ tiếng Việt hiển thị đúng.  
2. Mở sẵn 2 tab Colab (bản **đã có output**; nếu output bị cắt thì bấm `scrollable element`):  
  - Tab A: `vnhsge_three_models.ipynb`, ô cuối (ô 6). Cuộn sẵn đến dòng `== D.3 accuracy`.  
  - Tab B: `d4_deployment.ipynb`, ô cuối (ô 7). Cuộn sẵn đến dòng `== Part 1`.  
3. Zoom trình duyệt 125–150%. **Không bấm Run.**  
4. Về file slide, bấm **F5**. Dùng **Alt+Tab** để qua lại.  
  
---  
**Slide 1 · Bìa (0:00)**  
**\[NÓI\]**  
Kính chào thầy và các bạn. Nhóm 4 lớp QT02 xin trình bày Đề tài 12: đánh giá có bảo đảm thống kê, lượng tử hóa và suy luận hiệu quả cho mô hình ngôn ngữ.  
Nói gọn: nhóm cho AI làm đề thi trắc nghiệm, rồi đo xem kết quả đáng tin đến đâu và chạy trên máy yếu ra sao.  
**\[LÀM\]** Bấm sang slide 2.  
  
---  
**Slide 2 · Tổng quan (0:15)**  
**\[NÓI\]**  
**\[chỉ 4 thẻ\]** Đề tài có bốn phần: A viết code, B chứng minh lý thuyết, C làm bài tập tính toán, D chạy tất cả trên dữ liệu thật.  
**\[chỉ dòng dữ liệu\]** Dữ liệu chính là đề thi tốt nghiệp THPT của Việt Nam. Để so sánh, nhóm dùng thêm hai bộ đề tiếng Anh là MMLU và Daily Oracle.  
**\[LÀM\]** Bấm sang slide 3.  
  
---  
**Slide 3 · Bài toán (0:35)**  
**\[NÓI\]**  
Khi cho mô hình làm đề thi, người ta thường chỉ báo một con số, ví dụ đúng 59%. Con số đó chưa nói được ba điều.  
**\[chỉ thẻ 01\]** Một: câu nào thì tin được? Nhóm muốn mỗi câu trả lời kèm một lời hứa, kiểu "đáp án đúng nằm trong nhóm này, xác suất 90%".  
**\[chỉ thẻ 02\]** Hai: mô hình hiểu bài hay đã học thuộc đề? Đề thi có sẵn trên mạng, nên mô hình có thể đã "đọc" trước.  
**\[chỉ thẻ 03\]** Ba: chạy trên máy yếu như GPU T4 miễn phí thì được gì, mất gì?  
**\[LÀM\]** Bấm sang slide 4.  
  
---  
**Slide 4 · Bốn module (1:05)**  
**\[NÓI\]**  
Nhóm tự viết bốn module, và so mỗi module với một nguồn chuẩn để chắc code đúng.  
**\[chỉ A.1\]** A.1 chấm điểm: hỏi mô hình trong A, B, C, D thì chữ nào khả năng cao nhất. Kết quả giống hệt thư viện chuẩn lm-eval.  
**\[chỉ A.2\]** A.2 là conformal prediction: mô hình đưa ra một nhóm đáp án, và hứa đáp án đúng nằm trong nhóm đó với xác suất 90%.  
**\[chỉ A.3\]** A.3 là quantization: lưu mô hình bằng ít bit hơn, giống làm tròn số, cho nhẹ hơn.  
**\[chỉ A.4\]** A.4 là speculative decoding: mô hình nhỏ đoán trước vài chữ, mô hình lớn kiểm tra một lượt. Kết quả vẫn như chỉ dùng mô hình lớn.  
**\[LÀM\]** Bấm sang slide 5.  
  
---  
**Slide 5 · Độ chính xác (1:35)**  
**\[NÓI\]**  
**\[chỉ ba số lớn\]** Ba mô hình đạt 0,408, 0,506 và 0,587, tức là đúng khoảng 41, 51 và 59% số câu, và mô hình càng lớn càng giỏi. Trên đề tiếng Anh MMLU, cả ba còn làm tốt hơn, nên đề tiếng Việt khó hơn với các mô hình này.  
**\[chỉ ô McNemar\]** Kiểm định McNemar xác nhận mô hình lớn giỏi hơn thật, không phải do may.  
**\[chỉ ô Position bias\]** Một điều thú vị: mô hình nhỏ rất thích chọn A, giống học sinh không biết thì khoanh A. Nhóm đảo thứ tự đáp án rồi lấy trung bình để sửa.  
**\[LÀM\]** Bấm sang slide 6.  
  
---  
**Slide 6 · Conformal (2:00)**  
**\[NÓI\]**  
**\[chỉ cột Coverage\]** Với conformal, nhóm đặt mục tiêu nhóm đáp án chứa đáp án đúng ở 90% số câu. Kết quả thực tế đúng 90% ở cả ba mô hình.  
**\[chỉ cột Set size\]** Mô hình càng giỏi thì nhóm đáp án càng gọn: từ hơn 3 đáp án xuống khoảng 2.  
**\[chỉ ô bên trái\]** Hạn chế là con số 90% chỉ đúng khi tính cả đề. Môn Lịch sử chỉ đạt khoảng 82%.  
**\[chỉ ô bên phải\]** Còn nếu chỉ trả lời khi chắc chắn, mô hình đúng tới 80–89%.  
  
---  
**Mở notebook lần 1 (2:25, Tab A)**  
**\[LÀM\] Alt+Tab** sang Tab A.  
**\[NÓI\]** Các con số này lấy từ notebook chạy trên GPU T4.  
**\[LÀM\]** Chỉ dòng `== D.3 accuracy` (0.4076 / 0.5062 / 0.5874). Cuộn xuống `five random 50/50 re-splits`, chỉ ba dòng `alpha 0.1` (coverage 0.8999 / 0.9009 / 0.8984).  
**\[NÓI\]** Đây là độ chính xác, và đây là tỉ lệ 90% của conformal. Em xin quay lại slide.  
**\[LÀM\] Alt+Tab** về slide 6, bấm sang slide 7.  
  
---  
**Slide 7 · Học thuộc đề (2:45)**  
**\[NÓI\]**  
Mô hình có học thuộc đề không? Nhóm làm ba phép thử.  
**\[chỉ hàng 1\]** Một: so câu hỏi cũ với câu hỏi ra đời sau khi mô hình được huấn luyện. Câu mới không khó hơn với mô hình.  
**\[chỉ hàng 2\]** Hai: đảo thứ tự đáp án. Nếu mô hình nhớ "đáp án là C", nó sẽ sai khi C đổi chỗ. Thực tế gần như không khác.  
**\[chỉ hàng 3\]** Ba: viết lại câu hỏi bằng từ khác. Kết quả chỉ giảm nhẹ, không đáng kể.  
Vậy nhóm không thấy dấu hiệu học thuộc đề.  
**\[LÀM\]** Bấm sang slide 8.  
  
---  
**Slide 8 · Chạy trên máy yếu (3:10)**  
**\[NÓI\]**  
**\[chỉ hàng INT8\]** Lưu bằng 8 bit: độ chính xác không đổi, bộ nhớ giảm gần một nửa.  
**\[chỉ hàng NF4 và INT4\]** Lưu bằng 4 bit: bộ nhớ giảm hai phần ba, nhưng đúng ít hơn 2–4%.  
**\[chỉ dòng chữ nhỏ\]** Bất ngờ là nhẹ hơn nhưng không nhanh hơn: bản 8 bit còn chậm hơn gần 4 lần.  
**\[chỉ 1,06×\]** Speculative decoding chỉ nhanh hơn 6%. **\[chỉ ô Lý do\]** Lý do là mô hình nhỏ vẫn tốn tới hai phần ba thời gian của mô hình lớn. Công thức ở bài C.3 dự đoán đúng con số này.  
  
---  
**Mở notebook lần 2 (3:30, Tab B)**  
**\[LÀM\] Alt+Tab** sang Tab B. Chỉ bảng `Part 1`, rồi cuộn xuống `Part 2`, chỉ dòng γ = 2 có **1.06x**.  
**\[NÓI\]** Đây là số đo thật trên T4, và đây là con số 1,06 lần.  
**\[LÀM\] Alt+Tab** về slide 8, bấm sang slide 9.  
  
---  
**Slide 9 · Kết luận (3:55)**  
**\[NÓI\]**  
Tóm lại, nhóm rút ra ba điều.  
**\[chỉ ý 1\]** Một: conformal giữ đúng lời hứa 90%, nhưng chỉ khi tính cả đề, chưa đều theo từng môn.  
**\[chỉ ý 2\]** Hai: không thấy mô hình học thuộc đề.  
**\[chỉ ý 3\]** Ba: 8 bit là lựa chọn an toàn khi thiếu bộ nhớ. Speculative decoding chỉ có ích khi mô hình nhỏ thật sự rẻ hơn nhiều.  
**\[chỉ dòng hạn chế\]** Hạn chế là nhóm chỉ dùng một họ mô hình và đã bỏ các câu có hình.  
Nhóm xin cảm ơn thầy và các bạn đã lắng nghe, và sẵn sàng trả lời câu hỏi.  
  
---  
**Phụ lục: câu hỏi thầy có thể hỏi**  
  
|  |  |  |  
| - | - | - |  
| **Thầy hỏi** |  **Trả lời ngắn** |  **Mở gì** |  
| "± 0,009 trên slide sao trong notebook là ± 0.0077?" |  Hai con số đo hai thứ khác nhau. Trong notebook là khoảng tin cậy 95%. Trên slide là độ lệch giữa 5 phần dữ liệu, tính bằng `five_folds.py`. |  `results/five_folds.txt` |  
| "Sao độ chính xác thấp vậy?" |  Đoán bừa chỉ 25%. Mô hình nhỏ (lớn nhất 3B), không có ví dụ mẫu, đề có nhiều công thức. Mục tiêu là đo độ tin cậy và chi phí, không phải làm điểm cao. |  Slide 5 |  
| "Số MMLU ở đâu?" |  Chạy trên Colab, kết quả lưu thành bảng. |  `results/mmlu_3models.md` |  
| "Số đảo đáp án và viết lại câu hỏi ở đâu?" |  Kết quả cuối ở file tổng hợp. Bản chạy trên Kaggle thiếu dữ liệu cho phần đảo đáp án và dùng bộ lọc cũ (216 câu); bộ lọc mới còn 206 câu. |  `results/d2_contamination.md` |  
| "Speculative decoding có giữ đúng kết quả không?" |  Có. Thử 200 nghìn lần, kiểm định chi-squared cho p = 0,817. |  `a4_speculative_check.ipynb`, ô 6 |  
| "Các module liên quan nhau thế nào?" |  A.1 là gốc. A.2 dùng kết quả của A.1. A.3 được chấm lại bằng A.1. A.4 chung mục tiêu tiết kiệm với A.3. |  Slide 4 |  
| "Sao 8 bit lại chậm hơn?" |  Bản 8 bit tách mỗi phép nhân thành phần 8 bit và phần giữ 16 bit rồi ghép lại, nên chậm 3,7–4,4 lần. Ở đây quantization đổi tốc độ lấy bộ nhớ. |  Tab B, cột `lat p50` |  
  
   
Tránh mở `d2_contamination_kaggle_run.ipynb` khi thuyết trình: phần đảo đáp án trong file đó báo lỗi, và số câu viết lại (216) không khớp với slide.  
