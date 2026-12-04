# Kịch bản thuyết trình Đề tài 12 (bản dài, khoảng 20 phút)

File slide: `~/Downloads/Topic_12.pptx` (9 slide).

Cách đọc:
- **[LÀM]** là việc làm bằng tay.
- **[NÓI]** là lời nói. Mỗi đoạn là một ý, nói xong một đoạn thì ngừng một nhịp.
- **[chỉ …]** đứng đầu đoạn là lúc chỉ tay vào đâu trên slide.
- Mốc thời gian (0:00, 0:50…) là lúc bắt đầu phần đó.
- Đoạn có dấu ✂ có thể bỏ nếu thiếu giờ.

---

## Trước khi lên (không tính giờ)

**[LÀM]**
1. Mở `Topic_12.pptx`, kiểm tra chữ tiếng Việt hiển thị đúng. Chưa bật trình chiếu.
2. Mở trình duyệt, mở sẵn 2 tab Colab (bản **đã có output**):
   - Tab A: `vnhsge_three_models.ipynb`. Cuộn đến **ô cuối** (ô 6), dừng ở dòng `== D.3 accuracy`.
   - Tab B: `d4_deployment.ipynb`. Cuộn đến **ô cuối** (ô 7), dừng ở dòng `== Part 1`.
3. Zoom trình duyệt lên 125–150% (Ctrl + `+`).
4. **Không bấm Run** ở ô nào. Nếu Colab hiện "Reconnect", bỏ qua.
5. Quay lại file slide, bấm **F5**.
6. Dùng **Alt+Tab** để qua lại giữa slide và trình duyệt. Thử một lần trước giờ.

---

## Slide 1 · Bìa (0:00)

**[LÀM]** Đứng cạnh màn hình, nhìn về phía thầy.

**[NÓI]**

Kính chào thầy và các bạn. Nhóm 4 lớp QT02 xin trình bày Đề tài 12.

Tên đề tài là: đánh giá có bảo đảm thống kê, lượng tử hóa và suy luận hiệu quả cho mô hình ngôn ngữ.

Tên nghe hơi dài, nên em xin nói gọn lại. Nhóm cho các mô hình AI làm đề thi trắc nghiệm. Sau đó nhóm trả lời hai câu hỏi lớn. Một: kết quả của mô hình đáng tin đến mức nào? Hai: làm sao cho mô hình chạy được trên máy yếu mà không mất quá nhiều độ chính xác?

Nhóm có ba thành viên. Tuấn lo phần dữ liệu và kiểm tra mô hình có học thuộc đề không. Bằng lo phần chấm điểm và thống kê. Tùng lo phần làm mô hình chạy nhẹ hơn và nhanh hơn.

**[LÀM]** Bấm sang slide 2.

---

## Slide 2 · Tổng quan (0:50)

**[LÀM]** Chỉ lần lượt 4 thẻ, rồi dòng dữ liệu ở cuối.

**[NÓI]**

Trước khi vào nội dung, em xin giới thiệu cấu trúc của đề tài. Đề tài có bốn phần, nối tiếp nhau.

**[chỉ Phần A]** Phần A là viết code cho các phương pháp. Nhóm viết bốn module. Mỗi module là một công cụ, em sẽ giới thiệu ở slide sau.

**[chỉ Phần B]** Phần B là chứng minh lý thuyết. Có sáu chứng minh. Chúng giải thích vì sao các module ở phần A cho kết quả đúng. Nói cách khác, phần A là "làm", còn phần B là "vì sao làm vậy thì đúng".

**[chỉ Phần C]** Phần C là bài tập tính toán. Có bốn bài. Các bài này dùng lại công thức của phần B để tính ra con số cụ thể. Ví dụ, một bài tính trước xem speculative decoding sẽ nhanh hơn bao nhiêu lần.

**[chỉ Phần D]** Phần D là chạy tất cả trên dữ liệu thật, bằng chính code của phần A. Phần lớn kết quả em trình bày hôm nay nằm ở phần D.

**[chỉ dòng dữ liệu]** Dữ liệu chính là đề thi trắc nghiệm tốt nghiệp THPT của Việt Nam, gồm 8 môn. Để so sánh, nhóm dùng thêm hai bộ đề tiếng Anh. Bộ thứ nhất là MMLU, một bộ đề kiến thức tổng hợp rất phổ biến. Bộ thứ hai là Daily Oracle, gồm các câu hỏi về tin tức, mỗi câu có ghi ngày tháng. Em sẽ giải thích vì sao cần ngày tháng ở phần sau.

**[LÀM]** Bấm sang slide 3.

---

## Slide 3 · Bài toán (2:10)

**[LÀM]** Chỉ lần lượt thẻ 01, 02, 03.

**[NÓI]**

Khi cho mô hình AI làm đề thi, người ta thường chỉ báo một con số. Ví dụ: mô hình làm đúng 59%. Con số này dễ hiểu, nhưng nó chưa nói được ba điều.

**[chỉ thẻ 01]** Điều thứ nhất: câu nào thì tin được? Đúng 59% cả đề không có nghĩa là câu nào cũng đáng tin. Có câu mô hình rất chắc, có câu mô hình gần như đoán. Người dùng cần biết đâu là câu nào. Vì vậy nhóm muốn mỗi câu trả lời có kèm một lời hứa rõ ràng. Ví dụ: "đáp án đúng chắc chắn nằm trong nhóm này, với xác suất ít nhất 90%".

**[chỉ thẻ 02]** Điều thứ hai: mô hình hiểu bài hay chỉ học thuộc? Đề thi THPT có sẵn trên mạng từ lâu. Các mô hình AI được huấn luyện bằng rất nhiều văn bản lấy từ mạng. Vậy rất có thể mô hình đã "đọc" đề này rồi. Giống như một học sinh được xem trước đề: điểm cao chưa chắc là do giỏi.

**[chỉ thẻ 03]** Điều thứ ba: chạy trên máy yếu thì sao? Không phải ai cũng có máy mạnh. Nhóm dùng GPU T4 miễn phí trên Colab và Kaggle, chỉ có 16 GB bộ nhớ. Có hai cách để mô hình nhẹ hơn hoặc nhanh hơn: quantization và speculative decoding. Nhưng không có gì miễn phí. Mỗi cách đều phải đánh đổi một thứ gì đó, và nhóm muốn đo xem đánh đổi bao nhiêu.

**[chỉ dòng dữ liệu]** Nhóm kiểm tra cả ba điều trên 15.827 câu thi tiếng Việt và hai bộ đề tiếng Anh. Nhóm dùng ba mô hình Qwen2.5, từ nhỏ đến lớn: 0.5B, 1.5B và 3B. Chữ B nghĩa là tỉ, tức số tham số của mô hình. Mô hình 3B lớn gấp sáu lần mô hình 0.5B.

**[LÀM]** Bấm sang slide 4.

---

## Slide 4 · Bốn module (4:00)

**[LÀM]** Đi từ trái sang phải theo 4 thẻ. Khi nói con số, chỉ vào dòng in đậm cuối thẻ.

**[NÓI]**

Đây là bốn module nhóm tự viết. Nhóm không chỉ viết code, mà với mỗi module, nhóm đều so kết quả với một nguồn chuẩn bên ngoài. Mục đích là chắc chắn code đúng trước khi chạy trên dữ liệu thật.

**[chỉ A.1]** A.1 là cách chấm điểm. Ví dụ có câu hỏi: "Loài động vật nào sau đây hô hấp bằng mang?", với bốn đáp án A, B, C, D. Mô hình không viết ra câu trả lời. Nhóm chỉ hỏi mô hình: trong bốn chữ A, B, C, D, chữ nào khả năng cao nhất? Chữ đó là đáp án. Cách này gọi là chấm bằng log-prob.

Cách này có hai cái lợi. Một, chạy bao nhiêu lần cũng ra cùng một kết quả. Hai, nhóm biết luôn mô hình tự tin đến mức nào ở từng đáp án. Nhóm so với thư viện chuẩn lm-eval trên 100 câu: kết quả giống hệt, cùng 0,320.

**[chỉ A.2]** A.2 là conformal prediction. Thay vì đưa ra một đáp án, mô hình đưa ra một nhóm đáp án. Ví dụ: "đáp án là B hoặc C". Câu dễ thì nhóm chỉ có một đáp án. Câu khó thì nhóm có thể có ba, bốn đáp án. Phương pháp này hứa rằng đáp án đúng nằm trong nhóm đó, với xác suất ít nhất 90%. Lời hứa này được chứng minh ở phần B.1.

**[chỉ A.3]** A.3 là quantization. Mô hình là một tập rất nhiều con số. Bình thường mỗi con số được lưu bằng 16 bit. Quantization lưu bằng ít bit hơn, 8 bit hoặc 4 bit. Giống như làm tròn số tiền: 1.234.567 đồng làm tròn thành 1,2 triệu. Gọn hơn, nhưng mất một chút chính xác. ✂ Lý thuyết ở phần B dự đoán sai số do làm tròn bằng bao nhiêu. Nhóm đo thực tế trên 168 lớp của mô hình thì khớp với dự đoán.

**[chỉ A.4]** A.4 là speculative decoding. Mô hình lớn viết từng chữ một, nên chậm. Ý tưởng là dùng một mô hình nhỏ đoán trước vài chữ. Sau đó mô hình lớn kiểm tra một lượt. Đoán đúng thì giữ, sai thì sửa. Giống như thư ký viết nháp, còn sếp chỉ cần đọc và duyệt. Yêu cầu quan trọng là kết quả cuối phải giống như chỉ dùng mô hình lớn. Nhóm thử 200 nghìn lần, và kiểm định thống kê xác nhận là giống.

Bốn module này liên quan đến nhau. A.1 là gốc. A.2 dùng kết quả của A.1 để tạo nhóm đáp án. Và A.1 cũng là thước đo để biết A.3 làm mô hình kém đi bao nhiêu.

**[LÀM]** Bấm sang slide 5.

---

## Slide 5 · Độ chính xác (6:30)

**[LÀM]** Chỉ ba số lớn từ trái sang phải, rồi hai ô màu xanh đậm.

**[NÓI]**

Bây giờ là kết quả. Đầu tiên là câu hỏi đơn giản nhất: mô hình làm đúng bao nhiêu?

**[chỉ ba số lớn]** Trên 15.827 câu thi tiếng Việt, ba mô hình đạt 0,408, 0,506 và 0,587, tức là đúng khoảng 41%, 51% và 59% số câu. Mỗi câu có bốn đáp án, nên nếu đoán bừa thì chỉ đúng 25%. Vậy cả ba mô hình đều làm tốt hơn đoán bừa, và mô hình càng lớn thì càng giỏi.

Đề yêu cầu chia dữ liệu làm 5 phần và tính lại trên từng phần. Kết quả giữa các phần chỉ chênh nhau khoảng 1%. Nghĩa là con số này ổn định, không phải ăn may ở một phần dữ liệu nào.

Trên đề tiếng Anh MMLU, cả ba mô hình đều làm tốt hơn, từ 49% đến 66%. Vậy đề tiếng Việt khó hơn với các mô hình này. Lý do thứ nhất là tiếng Việt: các mô hình này được huấn luyện với ít tiếng Việt hơn tiếng Anh. Lý do thứ hai là đề thi Việt Nam có nhiều câu chứa công thức Toán, Lý, Hóa.

**[chỉ ô McNemar]** Câu hỏi tiếp theo: mô hình lớn giỏi hơn thật, hay chỉ do may? Nhóm dùng kiểm định McNemar. Hãy tưởng tượng hai bạn học sinh làm cùng một đề. Những câu cả hai cùng đúng hoặc cùng sai thì không nói lên ai giỏi hơn. Kiểm định này chỉ nhìn vào những câu mà một bạn đúng, bạn kia sai.

Ví dụ, so 1.5B với 3B: có khoảng 1.400 câu chỉ 1.5B đúng, nhưng có tới 2.600 câu chỉ 3B đúng. Chênh lệch lớn như vậy thì không thể là do may. Cả ba cặp mô hình đều cho kết luận như thế.

**[chỉ ô Position bias]** Nhóm còn phát hiện một điều thú vị. Mô hình nhỏ nhất rất thích chọn A. Nó chọn A ở 56% số câu, trong khi đáp án đúng là A chỉ ở 26% số câu. Giống như một học sinh không biết làm thì khoanh A. Hiện tượng này gọi là position bias.

Để sửa, nhóm đảo thứ tự các đáp án bốn lần. Lần đầu giữ nguyên, lần sau đưa đáp án B lên vị trí A, và cứ thế. Sau đó nhóm lấy trung bình bốn lần. Như vậy không đáp án nào được lợi vì đứng ở vị trí A. Chỉ riêng bước này đã giúp mô hình nhỏ tăng từ 36% lên 41%.

**[LÀM]** Bấm sang slide 6.

---

## Slide 6 · Conformal (8:50)

**[LÀM]** Chỉ cột Coverage, rồi cột Set size, rồi ô bên trái, rồi ô bên phải.

**[NÓI]**

Quay lại điều thứ nhất ở đầu bài: câu nào thì tin được. Đây là chỗ dùng conformal prediction.

Cách làm như sau. Nhóm chia dữ liệu làm đôi, mỗi nửa khoảng 7.900 câu. Nửa thứ nhất dùng để tìm ngưỡng, giống như đặt một vạch trên thước. Đáp án nào có điểm vượt vạch thì được đưa vào nhóm. Nửa thứ hai dùng để kiểm tra xem lời hứa có đúng không.

**[chỉ cột Coverage]** Nhóm đặt mục tiêu: nhóm đáp án phải chứa đáp án đúng ở 90% số câu. Cột này là kết quả thực tế, trung bình qua năm lần chia dữ liệu khác nhau: 0,900, 0,901 và 0,898. Tức là đúng 90%, đúng như lý thuyết hứa, ở cả ba mô hình. Điều đáng chú ý là lời hứa này vẫn đúng với mô hình nhỏ, dù mô hình nhỏ chỉ đúng 41%.

**[chỉ cột Set size]** Vậy cái giá ở đâu? Cái giá là kích thước nhóm đáp án. Cột này cho biết nhóm đáp án lớn cỡ nào. Mô hình nhỏ cần trung bình hơn 3 đáp án, gần như giữ cả bốn, nên ít hữu ích. Mô hình lớn chỉ cần khoảng 2,3 đáp án. Tức là lời hứa thì như nhau, nhưng mô hình càng giỏi thì nhóm đáp án càng gọn, càng có ích.

**[chỉ ô bên trái]** Nhưng có một hạn chế. Con số 90% chỉ đúng khi tính trung bình cả đề. Tách riêng từng môn thì khác. Môn Lịch sử chỉ đạt khoảng 82–84%, tức là thấp hơn lời hứa. Môn Toán thì ngược lại, vượt quá 90%. Lý do là cả đề dùng chung một vạch. Môn nào mô hình quá tự tin thì bị thiếu, môn nào mô hình thiếu tự tin thì bị thừa. Muốn môn nào cũng đạt 90% thì phải đặt vạch riêng cho từng môn.

**[chỉ ô bên phải]** Nhóm cũng thử một luật đơn giản, được quyết định trước khi chạy. Luật là: chỉ trả lời khi nhóm đáp án có đúng một lựa chọn, còn lại thì nói "không chắc". Mô hình lớn nhất trả lời khoảng 30% số câu, và trong số đó đúng tới 89%. Vậy nếu chấp nhận bỏ qua những câu khó, mô hình trở nên khá đáng tin.

✂ Nhưng nhóm cũng so với một cách còn đơn giản hơn: chỉ trả lời những câu mà mô hình tự tin nhất, cùng số lượng câu. Cách đó cho kết quả ngang bằng. Lý do là khi nhóm đáp án chỉ có một lựa chọn, thì gần như chắc chắn đó cũng là câu mô hình tự tin nhất. Vậy điểm mạnh của conformal là lời hứa 90%, chứ không phải ở việc chọn câu để trả lời.

---

## Mở notebook lần 1 (11:30, Tab A)

**[LÀM]** Vừa nói câu đầu vừa bấm **Alt+Tab** sang trình duyệt, Tab A.

**[NÓI]** Các con số trên slide đều lấy từ notebook chạy trên GPU T4. Em mở nhanh để thầy xem kết quả gốc.

**[LÀM]** Chỉ chuột vào dòng `== D.3 accuracy` (0.4076 / 0.5062 / 0.5874).

**[NÓI]** Đây là độ chính xác của ba mô hình: 0.4076, 0.5062 và 0.5874, tức là 41, 51 và 59%, giống trên slide. ✂ Các cột bên cạnh là kết quả khi chưa đảo thứ tự đáp án. Chúng thấp hơn, vì mô hình còn thích chọn A.

**[LÀM]** Cuộn xuống tới `== D.3 McNemar`, chỉ vào các cột `n10`, `n01`, `p`.

**[NÓI]** Đây là kiểm định McNemar. Hai cột này là số câu mà mỗi cặp mô hình trả lời khác nhau, và cột cuối là mức ý nghĩa.

**[LÀM]** Cuộn tiếp tới `five random 50/50 re-splits`, chỉ vào cột coverage (0.8999 / 0.9009 / 0.8984).

**[NÓI]** Còn đây là tỉ lệ 90% của conformal, đo qua năm lần chia dữ liệu. Em xin quay lại slide.

**[LÀM]** **Alt+Tab** về slide 6, bấm sang slide 7.

Nếu lỡ cuộn mất chỗ: Ctrl+F, gõ `D.3 accuracy`, `McNemar` hoặc `re-splits`.

---

## Slide 7 · Học thuộc đề (12:25)

**[LÀM]** Chỉ lần lượt ba hàng, rồi dòng chữ nhỏ dưới cùng.

**[NÓI]**

Điều thứ hai: mô hình có học thuộc đề không? Lo ngại này có cơ sở. Đề thi có từ trước năm 2024, còn Qwen2.5 ra mắt tháng 9 năm 2024. Hãng cũng không công bố dữ liệu huấn luyện dừng ở thời điểm nào.

Không có cách nào nhìn vào bên trong mô hình để biết nó đã đọc đề hay chưa. Nên nhóm làm ba phép thử gián tiếp. Mỗi phép thử tìm một dấu hiệu khác nhau của việc học thuộc. Nếu cả ba đều không thấy dấu hiệu, thì có thể yên tâm hơn.

**[chỉ hàng 1]** Phép thử thứ nhất dùng câu hỏi có ngày tháng, từ bộ Daily Oracle. Ý tưởng là: câu hỏi ra đời sau khi mô hình được huấn luyện thì mô hình không thể học thuộc. Nhóm so khoảng 2.300 câu cũ, từ năm 2023, với 2.700 câu mới, từ sau tháng 9 năm 2024.

Nếu mô hình học thuộc câu cũ, nó phải làm câu cũ tốt hơn hẳn câu mới. Thực tế không phải vậy. Câu mới không kém hơn, mà còn nhỉnh hơn một chút, từ 1,4 đến 4,5%. Vậy không có dấu hiệu mô hình nhớ câu cũ.

**[chỉ hàng 2]** Phép thử thứ hai là đảo thứ tự đáp án. Giả sử mô hình nhớ "câu này đáp án là C". Khi đảo thứ tự, đáp án đúng chuyển sang vị trí khác, nhưng mô hình vẫn chọn C theo trí nhớ, và thế là sai. Vậy nếu mô hình học thuộc, nó sẽ làm thứ tự gốc tốt hơn hẳn.

Kết quả: thứ tự gốc chỉ tốt hơn chưa tới 1%, gần như không khác. ✂ Nhóm cũng đếm số lần mô hình chọn lại đúng chữ cái cũ khi làm sai. Con số này đúng bằng mức bình thường. Vậy mô hình không nhớ chữ cái đáp án.

**[chỉ hàng 3]** Phép thử thứ ba là viết lại câu hỏi bằng từ khác, giữ nguyên ý. Ví dụ, câu gốc là: "Dạng đột biến nào sau đây làm thay đổi cấu trúc nhiễm sắc thể?". Câu viết lại là: "Dạng đột biến nào dưới đây dẫn đến sự thay đổi trong cấu trúc của nhiễm sắc thể?". Ý giống hệt, chỉ khác chữ.

Nhóm nhờ một mô hình lớn hơn viết lại 300 câu, lọc bỏ các bản lỗi, còn 206 câu. Nếu mô hình chỉ nhớ mặt chữ, nó sẽ làm sai nhiều khi câu hỏi đổi chữ. Thực tế chỉ giảm 1–4%, và mức giảm này không đáng kể về mặt thống kê.

**[chỉ dòng chữ nhỏ]** Nói cho công bằng: các phép thử này không loại trừ việc mô hình đã học kiến thức từ sách ôn thi. Nhưng học kiến thức thì đúng là điều đề thi muốn kiểm tra. Điều nhóm lo là học thuộc mặt chữ của đề, và ba phép thử đều không thấy điều đó.

**[LÀM]** Bấm sang slide 8.

---

## Slide 8 · Chạy trên máy yếu (15:15)

**[LÀM]** Chỉ bảng bên trái theo từng hàng, rồi dòng chữ nhỏ dưới bảng, rồi số 1,06× và ô "Lý do tăng tốc thấp".

**[NÓI]**

Điều thứ ba: chạy trên máy yếu thì được gì, mất gì. Nhóm thử trên GPU T4 với hai mô hình 1.5B và 3B. Mỗi cách chạy được thử trên cùng 3.000 câu, để so sánh công bằng.

**[chỉ hàng INT8]** Cách thứ nhất là lưu bằng 8 bit. Độ chính xác gần như không đổi: kiểm định McNemar không thấy khác biệt so với bản gốc. Bộ nhớ thì giảm gần một nửa. Ví dụ mô hình 3B, bản gốc cần khoảng 5,8 GB, bản 8 bit chỉ cần khoảng 3,2 GB. Đây là lựa chọn an toàn.

**[chỉ hàng NF4 và INT4]** Cách thứ hai là lưu bằng 4 bit. Bộ nhớ giảm khoảng hai phần ba: mô hình 3B chỉ còn khoảng 1,9 GB. Nhưng lần này mô hình đúng ít hơn 2–4%, và mức giảm này có ý nghĩa thống kê. ✂ Trong hai kiểu 4 bit, NF4 tốt hơn. Lý do là NF4 chia các mức giá trị dày ở giữa, thưa ở hai đầu, khớp với cách các con số trong mô hình phân bố. Còn kiểu 4 bit của nhóm chia đều.

**[chỉ dòng chữ nhỏ]** Điều bất ngờ là: nhẹ hơn nhưng không nhanh hơn. Bản 8 bit còn chậm hơn bản gốc gần 4 lần. Với mô hình 1.5B, bản gốc trả lời một câu mất khoảng 48 mili giây, bản 8 bit mất khoảng 210 mili giây. Lý do là mỗi phép tính phải tách làm hai phần, một phần 8 bit và một phần giữ 16 bit, rồi ghép lại. Vậy quantization giúp tiết kiệm bộ nhớ, chứ không giúp chạy nhanh hơn trên máy này.

**[chỉ 1,06×]** Còn speculative decoding thì sao? Nhóm cho mô hình 0.5B đoán, mô hình 3B kiểm tra, trên 30 câu Toán cần viết lời giải dài. Kết quả: chỉ nhanh hơn 6%, ở cấu hình tốt nhất là đoán trước 2 chữ. Cho mô hình nhỏ đoán xa hơn, 4 hoặc 8 chữ, thì còn chậm hơn cả không dùng.

**[chỉ ô Lý do]** Vì sao ít vậy? Mô hình nhỏ đoán đúng khoảng 80%, khá tốt. Vấn đề là mô hình nhỏ chưa đủ "rẻ". Nó chỉ bằng một phần sáu mô hình lớn, nhưng tốn tới hai phần ba thời gian. Trên T4, thời gian chủ yếu là để đọc dữ liệu từ bộ nhớ, chứ không phải để tính toán. Mô hình nhỏ vẫn phải đọc gần như chừng ấy lần.

Quay lại ví dụ thư ký và sếp: nếu thư ký viết nháp chậm gần bằng sếp tự viết, thì nhờ thư ký cũng không tiết kiệm được bao nhiêu. Điểm hay là công thức ở bài C.3 dự đoán đúng con số 1,06 này, lệch không quá 0,01.

---

## Mở notebook lần 2 (17:50, Tab B)

**[LÀM]** **Alt+Tab** sang trình duyệt, chọn Tab B. Chỉ chuột vào bảng `Part 1`.

**[NÓI]** Đây là kết quả đo thật trên T4. Mỗi dòng là một cách chạy, có độ chính xác, thời gian và bộ nhớ. ✂ Thầy có thể thấy cột thời gian: bản 8 bit cao gấp khoảng 4 lần bản gốc, còn cột bộ nhớ thì giảm dần khi số bit giảm.

**[LÀM]** Cuộn xuống `Part 2`, chỉ dòng γ = 2 có **1.06x**.

**[NÓI]** Và đây là speculative decoding: nhanh hơn 1,06 lần. Cột gần cuối là con số công thức C.3 dự đoán, cũng 1,06 lần.

**[LÀM]** **Alt+Tab** về slide 8, bấm sang slide 9.

---

## Slide 9 · Kết luận (18:40)

**[LÀM]** Chỉ lần lượt ý 1, 2, 3, rồi dòng hạn chế. Khi cảm ơn, quay mặt về phía thầy.

**[NÓI]**

Tóm lại, nhóm trả lời được ba điều đặt ra từ đầu.

**[chỉ ý 1]** Một: có thể biết câu nào đáng tin. Conformal giữ đúng lời hứa 90%, với cả ba mô hình. Mô hình càng giỏi thì nhóm đáp án càng gọn. Nhưng lời hứa chỉ đúng khi tính cả đề. Muốn đúng cho từng môn thì phải đặt vạch riêng cho từng môn.

**[chỉ ý 2]** Hai: ba phép thử độc lập đều không thấy mô hình học thuộc đề. Câu hỏi mới không khó hơn, đảo đáp án không ảnh hưởng, đổi chữ cũng không ảnh hưởng.

**[chỉ ý 3]** Ba: trên máy yếu, 8 bit là lựa chọn an toàn khi thiếu bộ nhớ. 4 bit tiết kiệm hơn nữa, nhưng kém chính xác hơn. Cả hai đều không làm mô hình chạy nhanh hơn trên T4. Speculative decoding chỉ có ích khi mô hình nhỏ thật sự rẻ hơn nhiều so với mô hình lớn.

**[chỉ dòng hạn chế]** Đề tài còn hạn chế. Nhóm chỉ dùng một họ mô hình là Qwen2.5, nên chưa biết kết quả có giống với các họ mô hình khác không. Nhóm bỏ các câu có hình vẽ, vì mô hình chỉ đọc được chữ. Và bài C.4 dùng số liệu minh họa.

Nhóm xin cảm ơn thầy và các bạn đã lắng nghe. Nhóm sẵn sàng trả lời câu hỏi.

**[LÀM]** Để nguyên slide 9 trong lúc hỏi đáp.

---

## Phụ lục: câu hỏi thầy có thể hỏi

| Thầy hỏi | Trả lời ngắn | Mở gì |
|---|---|---|
| "± 0,009 trên slide sao trong notebook là ± 0.0077?" | Hai con số đo hai thứ khác nhau. Trong notebook là khoảng tin cậy 95%. Trên slide là độ lệch giữa 5 phần dữ liệu, tính bằng `five_folds.py`. | `results/five_folds.txt` |
| "Số MMLU ở đâu?" | Chạy trên Colab, kết quả lưu thành bảng. | `results/mmlu_3models.md` |
| "Số đảo đáp án và viết lại câu hỏi ở đâu?" | Kết quả cuối ở file tổng hợp. Bản chạy trên Kaggle thiếu dữ liệu cho phần đảo đáp án, và dùng bộ lọc cũ (216 câu). Bộ lọc mới loại thêm các bản có chữ Hán, còn 206 câu. | `results/d2_contamination.md` |
| "Speculative decoding có giữ đúng kết quả không?" | Có. Tần suất đo được trùng với xác suất lý thuyết, ví dụ 0.6084 so với 0.6089. Kiểm định chi-squared cho p = 0,817. | `a4_speculative_check.ipynb`, ô 6 |
| "Các module liên quan nhau thế nào?" | A.1 là gốc. A.2 dùng kết quả của A.1. A.3 được chấm lại bằng A.1. A.4 chung mục tiêu tiết kiệm với A.3. | Slide 4 |
| "Sao 8 bit lại chậm hơn?" | Bản 8 bit (LLM.int8) tách mỗi phép nhân thành phần 8 bit và phần giá trị lớn bất thường giữ ở 16 bit, nên chậm 3,7–4,4 lần. NF4 phải giải nén mỗi lần dùng, nên chậm 1,6–1,7 lần. Ở đây quantization đổi tốc độ lấy bộ nhớ. | Tab B, cột `lat p50` |

Tránh mở `d2_contamination_kaggle_run.ipynb` khi thuyết trình: phần đảo đáp án trong file đó báo lỗi "no D.3 cache", và số câu viết lại trong đó (216 câu) là của bộ lọc cũ, không khớp với slide.
