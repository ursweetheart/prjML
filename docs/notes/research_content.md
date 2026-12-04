nội dung tìm hiểu:
- từ số thực sang xác suất:
  - điểm logit  (được gọi tắt là logit): là một giá trị thô - chưa được chuẩn hóa nằm trong khoảng giá trị từ âm vô cực tới dương vô cực trước khi được chuyển thành xác suất (nằm trong khoảng từ 0-1 ) trong các bài toán binary classification đa lớp (hồi quy logistic hoặc mạng neuron):
    + điểm score nào đi qua softmax cũng sẽ đều dương, khi đi qua softmax, thứ tự của các score được giữ nguyên: score cao đi qua softmax vẫn sẽ cao, score thấp cũng vậy(không làm đảo lộn thứ tự lớn nhỏ giữ các lớp)
