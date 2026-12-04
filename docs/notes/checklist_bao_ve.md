# Checklist ôn bảo vệ — Đề tài 12, nhóm 4

File này chỉ để ôn. Khi có chỗ nào khác với `report/main.pdf`, **lấy báo cáo làm chuẩn**.

Cách dùng: che phần trả lời, tự nói lại bằng lời của mình, rồi mới mở ra so. Trả lời được hết các câu của một mục mà không nhìn tài liệu thì tick cột *Hiểu* của mục đó trong `docs/planning/requirements-matrix.md`.

Các câu ghi *(câu tự kiểm)* được chép nguyên văn từ ma trận yêu cầu.

Người phụ trách lấy theo cột *Làm / rà* của ma trận:

| Người | Mục |
|---|---|
| Bằng | A.1, A.2, B.1, B.6, C.4, D.3, D.5 |
| Tùng | A.3, A.4, B.2, B.3, B.4, C.2, D.4 |
| Tuấn | B.5, C.1, C.3, D.1, D.2 (D.3 và D.5 làm cùng Bằng, đáp án nằm ở phần Bằng) |

---

## Bằng

### A.1 Chấm trắc nghiệm theo log-prob, xáo thứ tự phương án

- **Vì sao dùng log-prob thay vì để mô hình tự sinh chữ cái?** *(câu tự kiểm)*
  Ta chỉ lấy logit của 4 token " A"… " D" ở vị trí cuối rồi chuẩn hóa lại bằng softmax. Không sinh văn bản, không lấy mẫu, nên kết quả tất định và luôn ra đúng một trong 4 đáp án. Cách này cũng giống hệt cách `lm-eval` chấm: trên 100 câu, độ chính xác 0,320 = 0,320 (VNHSGE) và 0,500 = 0,500 (MMLU).
  Nguồn: báo cáo A.1, đoạn "Phương pháp" và "Kiểm chứng".
- **Xáo thứ tự để đo gì?** *(câu tự kiểm)*
  Đo thiên vị vị trí: so tỉ lệ mỗi chữ cái được chọn với tỉ lệ nó là đáp án đúng. Qwen2.5-0.5B chọn A ở 55,8% số câu, trong khi A chỉ là đáp án đúng ở 25,6%. Ta dùng 4 phép dịch vòng: phép thứ k đặt phương án gốc thứ (i+k) mod 4 vào vị trí i.
  Nguồn: báo cáo A.1, bảng `tab:a1-bias`.
- **Sai lệch 0,32 → 0,37 khi lấy trung bình 4 phép dịch nói lên điều gì?** *(câu tự kiểm)*
  Số trong báo cáo hiện tại: mỗi phép dịch riêng cho độ chính xác 0,357–0,366, lấy trung bình xác suất của cả 4 phép dịch thì lên 0,4076 ± 0,0077. Phần tăng đó là phần bị thiên vị vị trí "ăn mất". Lấy trung bình 4 phép dịch khử được phần lớn thiên vị, vì mỗi phương án được đứng ở mỗi vị trí đúng một lần.
  Nguồn: báo cáo A.1, đoạn "Kiểm chứng".
- **Vì sao chỉ giữ logit ở vị trí cuối?**
  Ma trận logit đầy đủ có 151.936 cột cho mỗi vị trí và không vừa bộ nhớ, nên dùng `logits_to_keep=1`. Code cũng kiểm mỗi chữ cái đúng là một token; nếu không thì báo lỗi.
  Nguồn: báo cáo A.1, đoạn "Cài đặt".

### A.2 Split conformal (điểm 1 − p̂) và APS

Ba câu tự kiểm của A.2 trùng với B.1, xem mục B.1 ngay dưới.

- **LAC và APS khác nhau thế nào?**
  LAC dùng s = 1 − p̂(y|x): trung bình cho tập nhỏ nhất, nhưng câu khó và câu dễ dùng chung một ngưỡng. APS cộng dồn xác suất của các phương án xếp trước y, cộng thêm U·p̂(y|x): câu mà mô hình phân vân sẽ có tập lớn hơn. Với Qwen2.5-0.5B ở α = 0,1: LAC phủ 0,9009 với cỡ tập 3,111, còn APS phủ 0,8939 với cỡ 3,231.
  Nguồn: báo cáo A.2.
- **`threshold` trả về +∞ khi nào?**
  Khi ⌈(n+1)(1−α)⌉ > n, tức tập hiệu chỉnh quá nhỏ so với α. Lúc đó tập dự đoán giữ cả 4 phương án.
  Nguồn: báo cáo A.2, đoạn "Cài đặt".

### B.1 Độ phủ conformal: 1−α ≤ P ≤ 1−α+1/(n+1)

- **Vì sao lấy phân vị thứ ⌈(n+1)(1−α)⌉?** *(câu tự kiểm)*
  Nhờ tính hoán đổi được, thứ hạng của điểm câu kiểm tra trong n+1 điểm rơi vào mỗi vị trí với khả năng như nhau. Vì vậy xác suất nó nằm trong k vị trí nhỏ nhất là k/(n+1). Chọn k nhỏ nhất sao cho k/(n+1) ≥ 1−α thì được đúng k = ⌈(n+1)(1−α)⌉.
  Nguồn: báo cáo B.1, đoạn "Ý tưởng".
- **"Hoán đổi được" đòi hỏi gì ở cách chia calibration/test?** *(câu tự kiểm)*
  Hai tập phải được chia ngẫu nhiên từ cùng một tập câu hỏi, và hàm điểm phải cố định trước, không học từ tập calibration. Trong dự án: xáo với seed 0 trong `convert_vnhsge.py`, rồi chia đôi trong từng nhóm (môn, loại đề). Qwen2.5 không được huấn luyện thêm trên tập calibration.
  Nguồn: báo cáo B.1, nhận xét 3; D.1, đoạn "Kết quả".
- **Vì sao cận trên cần điểm khác nhau?** *(câu tự kiểm)*
  Khi có điểm bằng nhau, nhiều hơn k điểm có thể ≤ q̂, nên độ phủ có thể vượt 1−α+1/(n+1). Điểm LAC có thể trùng nhau (nhất là khi chạy float16). Số ngẫu nhiên U của APS làm các điểm khác nhau hầu chắc chắn.
  Nguồn: báo cáo B.1, nhận xét 2.
- **Bảo đảm là "biên" nghĩa là gì?**
  Xác suất được lấy đồng thời theo cách rút tập calibration và câu kiểm tra. Định lý không bảo đảm cho một lần chia cố định, cũng không bảo đảm cho từng môn. Vì vậy Lịch sử chỉ phủ 0,820, còn Toán phủ 0,995 (mô hình 0.5B).
  Nguồn: báo cáo B.1, nhận xét 1.

### B.6 McNemar

- **Vì sao chỉ nhìn các câu hai mô hình bất đồng?** *(câu tự kiểm)*
  Hiệu độ chính xác bằng (n₁₀ − n₀₁)/n: câu cả hai cùng đúng hoặc cùng sai không làm đổi hiệu. Dưới H₀, p₁ = p₂ tương đương π₁₀ = π₀₁. Do đó, biết tổng m = n₁₀ + n₀₁ thì n₁₀ ~ Bin(m, 1/2).
  Nguồn: báo cáo B.6, Phần 1, Bước 1 và 7.
- **Vì sao kiểm định cặp mạnh hơn?** *(câu tự kiểm)*
  Var_cặp = Var_độc lập − (2/n)·Cov(c₁, c₂). Hai mô hình thường cùng đúng ở câu dễ và cùng sai ở câu khó, nên Cov > 0 và phương sai của kiểm định cặp nhỏ hơn. Ví dụ trên MMLU, so 1.5B với 3B: z = −15,3 với kiểm định cặp, chỉ −9,3 với kiểm định hai tỉ lệ độc lập.
  Nguồn: báo cáo B.6, Phần 2 Bước 4–5, và nhận xét.
- **Chứng minh đi qua những bước nào?**
  (n₁₀, n₀₁, phần còn lại) có phân phối đa thức. Tổng M = n₁₀ + n₀₁ có phân phối Bin(n, ρ). Chia hai xác suất cho nhau thì được Bin(m, π₁₀/ρ). Dưới H₀ thì π₁₀/ρ = 1/2.
  Nguồn: báo cáo B.6, Phần 1, Bước 2–7.

### C.4 Ngưỡng q̂ từ 20 điểm, α = 0,1

- **Cách tính?**
  Sắp 20 điểm tăng dần, lấy k = ⌈21·0,9⌉ = ⌈18,9⌉ = 19, rồi q̂ = s₍₁₉₎. Tập dự đoán gồm các y có 1 − p̂(y) ≤ q̂, tức là p̂(y) ≥ 1 − q̂.
  Nguồn: báo cáo C.4.
- **Kết quả trong báo cáo là bao nhiêu?**
  q̂ = 0,84 và tập {A, B}. **Đây là số liệu minh họa do nhóm tự đặt, chưa phải số của thầy.** Khi có bộ 20 điểm thật, chỉ cần thay hai bảng rồi đọc lại s₍₁₉₎.
  Nguồn: báo cáo C.4, đoạn "Ví dụ với số liệu minh họa".
- **Có ít điểm quá thì sao?**
  Với n = 8: k = ⌈9·0,9⌉ = 9 > 8, nên q̂ = ∞ và tập chứa cả 4 phương án. Hàm `threshold` trả về `inf` trong trường hợp này.
  Nguồn: báo cáo C.4, nhận xét 2.

### D.3 Đánh giá có bảo đảm (làm cùng Tuấn)

- **Độ chính xác của 3 mô hình?**
  Qwen2.5-0.5B / 1.5B / 3B trên 15.827 câu VNHSGE: 0,4076 / 0,5062 / 0,5874, khoảng tin cậy 95% là ±0,0077–0,0078. Khoảng tin cậy tính theo xấp xỉ chuẩn p̂ ± 1,96·√(p̂(1−p̂)/n).
  Nguồn: báo cáo D.3, bảng `tab:d3-acc`.
- **McNemar cho kết quả gì?**
  Cả 3 cặp đều khác nhau rất xa mức ngẫu nhiên. Ví dụ 0.5B so với 1.5B: n₁₀ = 1.834, n₀₁ = 3.395, p = 8,9·10⁻¹⁰⁵.
  Nguồn: báo cáo D.3, bảng `tab:d3-mcnemar`.
- **Độ phủ conformal có đạt không?**
  Có, nếu lấy trung bình 5 lần chia (seed 0–4): độ phủ 0,8984–0,9009 ở α = 0,1 và 0,9504–0,9518 ở α = 0,05. Riêng mô hình 3B, ở lần chia chính thức, chỉ phủ 0,8910. Đó không phải vi phạm: bảo đảm là về kỳ vọng, và riêng nửa kiểm tra đã có sai số chuẩn khoảng 0,0034.
  Nguồn: báo cáo D.3, đoạn "Tập dự đoán conformal" và bảng `tab:d3-conf`.
- **Môn nào bị phủ thiếu, vì sao?**
  Lịch sử: 0,820 / 0,842 / 0,842 ở α = 0,1. Bảo đảm chỉ là biên. Muốn bảo đảm cho từng môn thì phải hiệu chỉnh riêng theo môn (Mondrian), khi đó mỗi môn chỉ còn khoảng 900 câu hiệu chỉnh.
  Nguồn: báo cáo D.3, đoạn "Độ phủ theo môn".
- **Nếu bị hỏi "3 mô hình cùng họ Qwen có được không?"**
  Đề yêu cầu ít nhất 3 mô hình mã nguồn mở, và 3 mô hình này đạt yêu cầu đó. Llama-3.2 và Gemma-2 bị khóa trên Hugging Face, phải xin duyệt thủ công. Ba kích cỡ cùng họ còn cho phép so riêng ảnh hưởng của kích cỡ mô hình.
  Nguồn: ma trận yêu cầu, bảng "Mô hình ứng viên"; Phụ lục 2.

### D.5 Bất định và luật từ chối (làm cùng Tuấn)

- **Môn và dạng câu nào bất định nhất?**
  Toán, Lý, Hóa, Sinh và câu có công thức. Ở mô hình 3B, câu có công thức có cỡ tập 2,84 và độ chính xác 0,473; câu không có công thức là 1,99 và 0,645. Tiếng Anh và GDCD bất định thấp nhất.
  Nguồn: báo cáo D.5, bảng `tab:d5-tags`.
- **Luật từ chối là gì, kết quả ra sao?**
  Luật được cố định trước khi chạy: chỉ trả lời khi tập α = 0,1 có đúng 1 phương án. Tỉ lệ câu được trả lời là 0,091 / 0,212 / 0,298; độ chính xác trên các câu đó là 0,7981 / 0,8711 / 0,8886. Kết quả này **không hơn** mốc chọn theo xác suất lớn nhất với cùng tỉ lệ trả lời (0,8162 / 0,8765 / 0,8979).
  Nguồn: báo cáo D.5, bảng `tab:d5-rule`.
- **Vì sao luật không hơn mốc?**
  Tập có 1 phương án nghĩa là chỉ phương án đầu có p̂ ≥ 1 − q̂ ≈ 0,2. Điều đó gần như tương đương với xác suất lớn nhất đủ cao, nên hai cách chọn ra gần cùng một nhóm câu. Giá trị của conformal nằm ở bảo đảm độ phủ của tập, không nằm ở cách chọn câu để trả lời.
  Nguồn: báo cáo D.5, đoạn sau bảng.
- **Đề xuất cuối cùng?**
  Tập có 1 phương án thì trả lời. Tập có 2–3 phương án thì trả về cả tập kèm mức bảo đảm 1−α. Tập có cả 4 phương án thì từ chối. Với môn bị phủ thiếu như Lịch sử, hiệu chỉnh ngưỡng riêng trước khi dùng.
  Nguồn: báo cáo D.5, đoạn "Đề xuất".

---

## Tùng

### A.3 Lượng tử hóa theo nhóm

- **Δ lấy từ đâu trong code?** *(câu tự kiểm)*
  Trong `quantizer.py`, mỗi nhóm 64 phần tử có Δ riêng. Đối xứng: Δ = max|w| / (2^(b−1) − 1), với 4 bit là max|w|/7. Bất đối xứng: Δ = (max w − min w)/(2^b − 1), kèm điểm không z.
  Nguồn: báo cáo A.3, đoạn "Phương pháp".
- **Đo sai số từng lớp ra sao?**
  Trên 168 lớp Linear của Qwen2.5-0.5B, tỉ số MSE/(Δ²/12) nằm trong 0,93–1,01, khớp B.4. INT4 có sai số tương đối lớn hơn INT8 khoảng 17–18 lần. Lớp tệ nhất là `layers.16.self_attn.v_proj`.
  Nguồn: báo cáo A.3, bảng `tab:a3`.
- **Vì sao bất đối xứng tốt hơn ở 4 bit?**
  Bất đối xứng dùng hết 16 mức cho đoạn [min w, max w], thay vì đặt các mức đối xứng quanh 0. Sai số tương đối trung bình: 0,0970 so với 0,1179.
  Nguồn: báo cáo A.3.

### A.4 Speculative decoding, kiểm phân phối

- **Kiểm "phân phối không đổi" thế nào?**
  Dùng nháp Qwen2.5-0.5B, đích 1.5B, chạy N = 200.000 lần, kiểm định χ²: p = 0,817, tức là không bác bỏ. Lô đối chứng lấy mẫu từ riêng mô hình nháp bị bác bỏ với p = 0, chứng tỏ kiểm định đủ mạnh. Tỉ lệ chấp nhận 0,8263, so với 1 − d_TV = 0,8275.
  Nguồn: báo cáo A.4, đoạn "Kiểm chứng trên mô hình thật".
- **Vì sao `speculative.py` không dùng để đo tốc độ?**
  Mô-đun này không có KV cache, nên chỉ dùng để kiểm tính đúng. Tốc độ được đo ở D.4 bằng cài đặt có cache của Hugging Face.
  Nguồn: báo cáo A.4, đoạn "Cài đặt".
- Ba câu tự kiểm của A.4 nằm ở B.2 và B.3 bên dưới.

### B.2 Speculative giữ nguyên phân phối p

- **Vì sao phần dư (p−q)₊ được dùng khi bị loại?** *(câu tự kiểm)*
  Bước chấp nhận cho mỗi token x đúng phần xác suất min{p(x), q(x)}. Phần còn thiếu để đạt p(x) là (p(x) − q(x))₊. Rút lại từ phân phối tỉ lệ với phần dư đó thì bù đúng phần thiếu, nên tổng ra đúng p(x).
  Nguồn: báo cáo B.2, đoạn "Ý tưởng" và bổ đề (c).
- **Vì sao xác suất chấp nhận = 1 − d_TV?** *(câu tự kiểm)*
  Xác suất chấp nhận là Σₓ min{p(x), q(x)}. Mà Σ min = 1 − Σ (p−q)₊ = 1 − d_TV, vì Σ (p−q)₊ = ½ Σ |p−q|.
  Nguồn: báo cáo B.2, bổ đề (a) và (b).

### B.3 Số token kỳ vọng mỗi lần gọi đích

- **Công thức đến từ đâu?**
  Mỗi lượt sinh ra N token nháp được chấp nhận cộng đúng 1 token từ mô hình đích. Tính E[N] bằng tổng đuôi, với P(N ≥ i) = aⁱ. Kết quả E[T] = 1 + a + … + a^γ = (1 − a^(γ+1))/(1 − a). Khi a = 1 thì E[T] = γ + 1.
  Nguồn: báo cáo B.3.
- **Điều gì thay đổi khi a tăng?** *(câu tự kiểm)*
  E[T] tăng dần lên giới hạn γ + 1. Với a nhỏ, tăng γ gần như không có lợi vì aⁱ giảm nhanh. Đo ở A.4: a = 0,771, γ = 4, thực tế 3,08 token/lượt so với 3,18 theo công thức. Hai số lệch nhau vì a thật thay đổi theo ngữ cảnh.
  Nguồn: báo cáo B.3, nhận xét.

### B.4 Lượng tử đều: MSE = Δ²/12; |wᵀx − ŵᵀx| ≤ (Δ/2)‖x‖₁

- **Vì sao MSE = Δ²/12?** *(câu tự kiểm)*
  Sai số e có phân phối đều trên [−Δ/2, Δ/2], mật độ 1/Δ. Tính E[e²] = (1/Δ)∫t²dt = (1/Δ)·(Δ³/12) = Δ²/12. Vì E[e] = 0, đây cũng là phương sai của sai số.
  Nguồn: báo cáo B.4, Phần 1.
- **Vì sao outlier làm Δ to ra?** *(câu tự kiểm)*
  Vì Δ = max|w|/q_max: một giá trị lớn kéo Δ của cả nhóm lên, mọi phần tử khác bị làm tròn thô hơn. Dự án lượng tử theo nhóm 64 để khoanh ảnh hưởng của một outlier trong nhóm của nó (xem C.2).
  Nguồn: báo cáo B.4, đoạn "Hệ quả".
- **Vì sao outlier trong activation làm tăng sai số?**
  Sai số là Σ eⱼxⱼ. eⱼ bị chặn bởi Δ/2, nhưng nếu |xⱼ| lớn thì tích cũng lớn. Ví dụ x = (1,1,1,1) có ‖x‖₁ = 4, còn x = (1,1,1,100) có ‖x‖₁ = 103: cận sai số tăng gần 26 lần.
  Nguồn: báo cáo B.4, Phần 3.

### C.2 Lượng tử tay w = (0,12; −0,5; 0,31; 2,4)

- **Cả vector?**
  Δ = 2,4/7 ≈ 0,342857, q = (0, −1, 1, 7), MSE ≈ 0,0100.
  Nguồn: báo cáo C.2.
- **Tách outlier 2,4 ra?**
  Ba phần tử còn lại có Δ = 0,5/7 ≈ 0,071429 và q = (2, −7, 4); MSE tính trên cả 4 phần tử ≈ 0,000278, giảm khoảng 36 lần. Hàm `quantize()` trong `quantizer.py` cho đúng các số này.
  Nguồn: báo cáo C.2, bảng tổng hợp và nhận xét.
- **Liên hệ B.4?**
  Outlier làm Δ to, mà MSE tỉ lệ với Δ². Đây chính là ví dụ cụ thể cho Phần 3 của B.4.

### D.4 FP16 / INT8 / INT4 và speculative

- **Lượng tử hóa mất bao nhiêu độ chính xác?**
  Đo trên 3.000 câu. INT8 (cả `bitsandbytes` lẫn A.3) không khác FP16 theo McNemar (p ≥ 0,36). NF4 mất 2,2–2,6 điểm phần trăm, INT4 A.3 mất 4,0–4,4. NF4 tốt hơn vì 16 mức của nó đặt theo phân vị phân phối chuẩn, khớp với phân bố hình chuông của trọng số.
  Nguồn: báo cáo D.4, bảng `tab:d4-quant`.
- **Vì sao lượng tử hóa lại chậm hơn?**
  Trên T4, lô cỡ 1: INT8 chậm 3,7–4,4 lần vì LLM.int8 tách phép nhân thành phần INT8 và phần ngoại lai FP16; NF4 chậm 1,6–1,7 lần vì phải giải lượng tử mỗi lần gọi. Ở đây lượng tử hóa đổi tốc độ lấy bộ nhớ: INT8 giảm 42–45%, NF4 giảm 64–68% bộ nhớ trọng số.
  Nguồn: báo cáo D.4, đoạn "Kết quả lượng tử hóa".
- **Speculative tăng tốc bao nhiêu, vì sao ít?**
  Với γ = 2/4/8, tốc độ là 1,06 / 0,93 / 0,69 lần so với chỉ dùng mô hình đích, a ≈ 0,80. Mô hình nháp quá đắt: c = 0,661, tức là mô hình 0.5B tốn 2/3 thời gian của 3B cho mỗi token, vì ở lô cỡ 1 thời gian bị chi phối bởi số lần gọi kernel và băng thông bộ nhớ. Công thức C.3 với c đo được dự đoán khớp đến 0,01 lần.
  Nguồn: báo cáo D.4, bảng `tab:d4-spec`.
- **Vì sao văn bản không giống hệt ở 4–8/30 câu?**
  Nhiều khả năng do làm tròn FP16: kiểm γ+1 token trong một lượt dùng kernel khác với sinh từng token. Nhóm chưa kiểm điều này đến từng token. χ² của A.4 chạy FP32 đã xác nhận phân phối được giữ nguyên.
  Nguồn: báo cáo D.4, ý cuối của "Kết quả giải mã suy đoán".

---

## Tuấn

### B.5 KV cache; MHA và GQA

- **KV cache lưu cái gì?** *(câu tự kiểm)*
  Ở mỗi lớp, với mỗi token đã xử lý, cache lưu n_kv vector khóa k và n_kv vector giá trị v, mỗi vector d_head số, mỗi số b byte. Query không cần lưu. Cộng lại cho mọi lớp và mọi token: 2·n_layer·n_ctx·n_kv·d_head·b byte. Ví dụ Qwen2.5-0.5B: 2·24·2·64·2 = 12 KiB mỗi token, 48 MiB cho 4.096 token.
  Nguồn: báo cáo B.5, hình kiến trúc và bảng.
- **Vì sao GQA làm nó nhỏ đi?** *(câu tự kiểm)*
  Trong GQA, n_head đầu truy vấn chia thành n_kv nhóm, mỗi nhóm dùng chung một cặp K,V. Do đó cache nhỏ hơn MHA đúng n_head/n_kv lần: với Qwen2.5-0.5B là 14/2 = 7 lần. MQA là trường hợp riêng n_kv = 1. Cái giá phải trả là khả năng biểu diễn giảm nhẹ, nhưng chất lượng của GQA vẫn gần MHA.
  Nguồn: báo cáo B.5, đoạn "So sánh MHA và GQA".

### C.1 Bộ nhớ của mô hình 7B

- **Kết quả?**
  Trọng số 13,04 / 6,52 / 3,26 GiB ở FP16 / INT8 / INT4. KV cache ở FP16 là 2 GiB cho 4.096 token, theo công thức B.5 với MHA. Ở FP16 tổng là 15,04 GiB = 16,15 GB, vượt 16 GB và không phục vụ được trên thực tế. INT8 và INT4 vừa: còn chỗ cho 4 hoặc 6 chuỗi nếu KV giữ ở FP16.
  Nguồn: báo cáo C.1.
- **Giả định nào cần nói rõ?**
  MHA (n_kv = n_head), 1 chuỗi, chưa tính activation và CUDA context, GiB = 2³⁰ byte. Nếu mô hình dùng GQA thì KV cache chia thêm cho n_head/n_kv.
  Nguồn: báo cáo C.1.

### C.3 Speedup với a = 0,8, γ ∈ {2, 4, 8}

- **Kết quả?**
  E[T] = 2,44 / 3,36 / 4,33 token mỗi lượt. Chi phí một lượt là γ·0,05 + 1, nên speedup là 2,22× / 2,80× / 3,09×. Trong các giá trị γ nguyên, γ = 8 là tốt nhất.
  Nguồn: báo cáo C.3.
- **Vì sao D.4 đo thật lại chậm hơn?**
  Đề cho chi phí nháp c = 0,05, còn chi phí đo thật là c = 0,661. Thay c thật vào cùng công thức thì dự đoán khớp thực tế (xem D.4 ở phần Tùng).

### D.1 Dữ liệu

- **Bao nhiêu câu, lấy từ đâu?**
  15.827 câu, 8 môn, từ VNHSGE ở commit `04c845d`. Gồm 1.396 câu đề chính thức (2019–2023), 1.593 câu đề minh họa và 12.838 câu đề luyện. Bỏ 888 câu có hình, 227 câu trùng, 69 câu không tách được phương án, 30 câu môn Văn, 13 câu có đáp án lỗi. Kiểm tay 30/30 câu khớp nguồn.
  Nguồn: báo cáo D.1.
- **Độ khó lấy từ đâu?**
  Nguồn không có nhãn độ khó. Đây là **độ khó thực nghiệm**: tỉ lệ đúng trên 12 lần chấm của mỗi câu (3 mô hình × 4 phép dịch). Dễ ≥ 0,75 (3.693 câu), khó ≤ 0,25 (5.548 câu), còn lại trung bình (6.586 câu). Đây là độ khó đối với 3 mô hình này, không phải mức độ chính thức của đề.
  Nguồn: báo cáo D.1, đoạn "Độ khó".
- **Có đủ 3.000 câu không?**
  Tổng thì đủ. Nhưng nếu chỉ tính đề chính thức và đề minh họa thì có 1.396 + 1.593 = 2.989 câu, thiếu 11. Đây là câu đang chờ thầy trả lời (xem "Hỏi thầy").
- **Có cào web không?**
  Không. Mỗi nguồn là một lần tải đã ghim phiên bản; robots.txt đọc ngày 03/12/2026.
  Nguồn: mục *Access* trong `docs/datasheet_*.md`.

### D.2 Kiểm soát nhiễm

- **Ba phép kiểm là gì?**
  1. Câu sau ngày cắt: dùng Daily Oracle tiếng Anh, so 2.680 câu sau với 2.255 câu trước.
  2. Hoán vị phương án: so thứ tự gốc với 3 thứ tự đã dịch, và xem mô hình có giữ chữ cái cũ không.
  3. Diễn đạt lại: 300 câu được Qwen2.5-7B viết lại, còn 206 cặp sau bộ lọc.

  Nguồn: báo cáo D.2.
- **Kết quả?**
  Không phép nào thấy dấu hiệu học thuộc. Sau ngày cắt độ chính xác còn tăng: +1,4 / +4,5 / +3,0 điểm phần trăm. Thứ tự gốc chỉ hơn các thứ tự đã dịch 0,4–0,8 điểm, và tỉ lệ giữ chữ cái cũ bằng 0,965–1,023 lần mức kỳ vọng. Diễn đạt lại làm giảm 1–4 điểm nhưng không có ý nghĩa (p ≥ 0,11).
  Nguồn: báo cáo D.2, bảng `tab:d2`.
- **Hạn chế?**
  Câu Daily Oracle là câu dự báo, nên con số đó chỉ là cận trên của tác động nhiễm. Với 206 cặp, một mức giảm vài điểm vẫn có thể không phát hiện được. Các phép kiểm cũng không loại trừ việc mô hình đã học nội dung kiến thức từ tài liệu ôn thi.
  Nguồn: báo cáo D.2.

### D.3, D.5

Xem phần Bằng ở trên: D.3 và D.5 do hai người cùng làm, nên đáp án chỉ ghi một lần.

---

## Hỏi thầy (chưa có câu trả lời)

1. **C.4:** xin bộ 20 điểm nonconformity và xác suất của câu hỏi mới. Hiện báo cáo đang dùng số liệu minh họa.
2. **D.1:** đề chính thức và đề minh họa chỉ có 2.989 câu (< 3.000). Thầy có tính cả 12.838 câu đề luyện (không rõ năm, không rõ nguồn) không?
3. **Hạn nộp thật:** ma trận đang giả định 01/12/2026, mốc này chưa được xác nhận.
