# Case study: Định giá nhà ở Sindian, Tân Bắc, Đài Loan (2012–2013)

## 1. Bài toán

Một người môi giới biết vị trí, tuổi nhà, khoảng cách đến ga MRT và số cửa hàng tiện lợi gần nhà. Họ muốn ước lượng giá trên một đơn vị diện tích.

Có hai cách làm:

- **KNN Regression:** tìm các căn tương tự rồi lấy trung bình giá.
- **Polynomial Regression:** học một công thức chung cho mọi căn.

**Câu hỏi:** cách nào dự đoán tốt hơn, và trong trường hợp nào?

## 2. Dữ liệu

- **Nguồn:** [Real Estate Valuation, UCI](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set)
- **Kích thước:** 414 giao dịch, 6 đặc trưng, 1 biến mục tiêu, không có giá trị thiếu.
- **Chia dữ liệu:** 331 train, 83 test (`test_size=0.2`, `random_state=42`).
- **Vị trí file:** `data/` trên nhánh `Dũng`.

| Cột | Ý nghĩa | Nhỏ nhất | Trung vị | Lớn nhất |
|---|---|---:|---:|---:|
| `transaction_date` | Thời điểm giao dịch (năm thập phân) | 2012.667 | 2013.167 | 2013.583 |
| `house_age` | Tuổi nhà (năm) | 0 | 16.1 | 43.8 |
| `distance_to_mrt` | Khoảng cách đến ga MRT gần nhất (m) | 23.4 | 492.2 | 6488.0 |
| `convenience_stores` | Số cửa hàng tiện lợi gần nhà | 0 | 4 | 10 |
| `latitude` | Vĩ độ | 24.932 | 24.971 | 25.015 |
| `longitude` | Kinh độ | 121.474 | 121.539 | 121.566 |
| **`house_price`** | **Giá cần dự đoán (10.000 Đài tệ/ping, 1 ping ≈ 3,3 m²)** | 7.6 | 38.45 | 117.5 |

Ví dụ một dòng: nhà 43.8 tuổi, cách ga 57.6 m, có 7 cửa hàng tiện lợi gần đó, giá 42.7.

**Điểm cần chú ý:**

- `distance_to_mrt` lệch phải mạnh (độ lệch 1.89): đa số nhà gần ga, một số ít ở rất xa.
- `distance_to_mrt` và `longitude` tương quan -0.81, tức là chứa nhiều thông tin trùng nhau.
- `transaction_date` hầu như không liên quan đến giá (tương quan 0.09).
- Căn có giá 117.5 là ngoại lệ rõ nhất. Bài giữ lại căn này vì chưa có căn cứ để coi là lỗi nhập liệu.

## 3. Vì sao một bộ dữ liệu dùng được cho cả hai thuật toán

Không phải bộ dữ liệu nào hợp với KNN cũng hợp với Polynomial, nên cần kiểm tra trước. Kết quả CV trên tập train:

- **Hợp với KNN:** giá nhà có tính khu vực. KNN có RMSE 7.64, so với 13.64 khi luôn đoán giá trung bình.
- **Hợp với Polynomial:** quan hệ giữa đặc trưng và giá có dạng cong. Với cả 6 đặc trưng, RMSE giảm từ 9.11 (bậc 1) xuống 8.12 (bậc 2).

Hai thuật toán dùng chung dữ liệu gốc, cách chia train/test và CV để so sánh công bằng. **Đặc trưng và tiền xử lý được chọn riêng cho từng thuật toán.**

## 4. Cách xử lý cho từng thuật toán

| | KNN | Polynomial |
|---|---|---|
| Cách dự đoán | Dựa vào các căn gần nhất | Dựa vào một công thức chung |
| Nhạy với | Thang đo, cột gây nhiễu | Bậc cao, đa cộng tuyến, ngoại lệ |
| Bỏ cột | `transaction_date` | `longitude` |
| `distance_to_mrt` | Lấy log | Giữ nguyên |
| Chuẩn hóa | Bắt buộc | Nên có, để tính toán ổn định |
| Tham số | K=30, Manhattan, trọng số theo khoảng cách | Bậc 2 (20 cột) |
| CV RMSE trước → sau xử lý riêng | 7.99 → **7.64** | 8.12 → **7.90** |

"Trước" là dùng cả 6 đặc trưng, không lấy log; KNN khi đó dùng K=20, Polynomial dùng bậc 2.

### 4.1. KNN Regression

1. **Bỏ `transaction_date`.** Sau chuẩn hóa, mọi cột đều ảnh hưởng ngang nhau đến khoảng cách, nên cột ít liên quan sẽ gây nhiễu.
2. **Lấy log `distance_to_mrt`.** Chênh lệch 100 m quan trọng khi nhà sát ga, nhưng gần như không đáng kể khi nhà cách ga 5 km. Log thể hiện được điều này.
3. **Chuẩn hóa bằng `StandardScaler`.** Nếu không, cột tính bằng mét sẽ lấn át cột tọa độ.
4. **Chọn K bằng CV.** Đã thử từ 5 đến 60; K=30 cho RMSE thấp nhất, nhưng các giá trị từ 25 đến 60 gần như ngang nhau.
5. **Dự đoán** bằng trung bình giá có trọng số `1 / khoảng cách`.

### 4.2. Polynomial Regression

1. **Bỏ `longitude`.** Cột này trùng nhiều thông tin với `distance_to_mrt`. Bỏ đi thì số cột bậc 2 giảm từ 27 xuống 20 và RMSE giảm từ 8.12 xuống 7.90.
2. **Giữ nguyên `distance_to_mrt`.** Log giúp nhiều ở bậc 1 (9.11 → 8.30) nhưng không giúp ở bậc 2, vì số hạng bậc 2 đã mô tả được phần lớn độ cong.
3. **Chuẩn hóa, tạo đặc trưng bậc 2, rồi chuẩn hóa lại.** Bậc 2 gồm các cột gốc, bình phương và tích từng cặp cột.
4. **Giải bằng bình phương tối thiểu** để tìm hệ số.
5. **Dừng ở bậc 2.** Với cả 6 đặc trưng, bậc 3 có 83 cột và RMSE tăng lên 13.91, dấu hiệu của overfitting.

**Lưu ý chung:** scaler chỉ được fit trên phần train của mỗi fold. Tập test chỉ dùng một lần, khi đã chốt cả hai mô hình.

## 5. Ba tình huống phân tích

Số liệu dưới đây tính bằng CV trên tập train, dùng cấu hình ở mục 4.

### Tình huống 1: Nhà gần và xa ga MRT

Sai số tuyệt đối trung bình (MAE):

| Khoảng cách đến ga | Số căn | Giá trung bình | KNN | Polynomial |
|---|---:|---:|---:|---:|
| Dưới 500 m | 169 | 46.5 | 6.14 | 6.63 |
| 500–1500 m | 85 | 35.2 | 4.00 | 4.38 |
| Trên 1500 m | 77 | 24.1 | 3.56 | 4.47 |

KNN có sai số thấp hơn ở cả ba nhóm, rõ nhất ở nhóm xa ga.

### Tình huống 2: Căn đoán tốt và căn đoán sai

| Căn nhà | Giá thật | KNN | Polynomial |
|---|---:|---:|---:|
| Cách ga 1415 m, 18 tuổi | 26.6 | 26.5 | 19.0 |
| Cách ga 253 m, 10.8 tuổi | 117.5 | 40.6 | 42.7 |

Ở căn thứ hai, sáu láng giềng gần nhất chỉ có giá từ 26.5 đến 45.3. Cả hai mô hình đều sai nặng, nên có thể giá này phụ thuộc vào thông tin không có trong dữ liệu, hoặc là một giao dịch bất thường.

### Tình huống 3: Nhà ở vị trí chưa có giao dịch

Nhiều căn trong dữ liệu trùng tọa độ. Để mô phỏng vị trí mới, các căn cùng tọa độ được xếp chung một fold. RMSE trung bình qua 10 lần chia:

| Cách chia | KNN | Polynomial |
|---|---:|---:|
| Ngẫu nhiên | 7.62 | 8.03 |
| Tách theo vị trí | 8.28 | 8.24 |

Ở vị trí mới, KNN mất lợi thế và hai mô hình gần như ngang nhau.

## 6. Kết luận tạm thời

- **Khu vực đã có nhiều giao dịch:** ưu tiên KNN.
- **Vị trí mới:** hai mô hình ngang nhau. Polynomial có thêm lợi thế là có công thức để giải thích.
- **Căn có giá bất thường:** không nên tin hoàn toàn vào mô hình nào.

## 7. Giới hạn

- Dữ liệu nhỏ và RMSE giữa các fold dao động khoảng 2.4, nên các chênh lệch nhỏ chưa đủ để khẳng định mô hình nào tốt hơn.
- Cấu hình được chọn và báo cáo trên cùng các fold CV, nên RMSE ở mục 4 có thể hơi lạc quan.
- Số liệu lấy từ bản chạy thử bằng Scikit-learn. Phần Polynomial tự cài đặt chưa có, và hai cấu hình ở mục 4 chưa được đánh giá trên tập test.
- Dữ liệu chỉ thuộc một quận trong khoảng một năm, không nên áp dụng cho nơi khác hoặc thời điểm hiện tại.
