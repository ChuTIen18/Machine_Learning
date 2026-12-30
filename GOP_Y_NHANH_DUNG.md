# Góp ý cho nhánh `Dũng`

Phần KNN đã chạy được và có nền tốt. Bài còn thiếu chủ yếu ở phần lập luận: vì sao chọn cách làm này, và kết quả nói lên điều gì. Ba việc nên làm trước:

1. Viết câu hỏi nghiên cứu cho bài.
2. Chọn cách xử lý đặc trưng riêng cho KNN và Polynomial, có lý do lấy từ EDA.
3. Thêm nhận xét sau mỗi kết quả và phần case study (có gợi ý bên dưới).

Góp ý dựa trên commit `88d5270`. Các số không có sẵn trong notebook được tính thêm từ `train.csv` và `test.csv` của nhánh. "CV RMSE" là trung bình 5-fold trên tập train, cùng cách chia với notebook 02.

## Phần đã làm tốt, nên giữ

- Scaler chỉ fit trên train và nằm trong pipeline khi chạy CV, nên không rò rỉ dữ liệu.
- Tham số KNN được chọn bằng CV, không chọn bằng tập test.
- KNN tự cài cho kết quả khớp Scikit-learn (RMSE test 6.134, R² 0.776).

## Phần cần cải thiện

### 1. Chưa có câu hỏi nghiên cứu

README mới nêu việc sẽ làm (cài đặt, so sánh), chưa nêu điều muốn tìm hiểu. Có thể dùng câu hỏi như:

> KNN dự đoán theo các căn lân cận, Polynomial học một công thức chung. Với dữ liệu nhà đất này, cách nào tốt hơn, và trong trường hợp nào?

### 2. Mỗi mô hình cần cách xử lý đặc trưng riêng

Hai mô hình nên dùng **chung** bộ dữ liệu, train/test và cách chia CV để so sánh công bằng. Đặc trưng, phép biến đổi và tham số thì nên chọn **riêng**. Phần Polynomial hiện còn trống, nên đây là lúc phù hợp để lên kế hoạch.

**KNN** phụ thuộc vào khoảng cách. Sau chuẩn hóa, mọi cột có ảnh hưởng ngang nhau, kể cả cột ít liên quan đến giá. Ví dụ `transaction_date` chỉ tương quan 0.09 với giá; bỏ cột này, CV RMSE giảm từ 7.99 xuống 7.80.

**Polynomial** phụ thuộc vào dạng quan hệ và số cột sinh ra:

- Với 6 đặc trưng, bậc 2 có 27 cột, bậc 3 có 83 cột, trong khi train chỉ có 331 mẫu.
- CV RMSE của bậc 2 là 8.12, nhưng bậc 3 tăng lên 13.91.
- `distance_to_mrt` và `longitude` tương quan -0.81, nên cần chú ý đa cộng tuyến.

### 3. EDA chưa dẫn tới quyết định

Notebook 01 có biểu đồ, độ lệch và bảng ngoại lệ nhưng chưa có nhận xét. Sau mỗi biểu đồ nên có 1–2 câu: thấy gì, và vì thế sẽ làm gì.

Ví dụ `distance_to_mrt` có độ lệch 1.89. Nếu lấy log cột này:

- Hồi quy bậc 1: CV RMSE giảm từ 9.11 xuống 8.30.
- KNN: chỉ giảm từ 7.99 xuống 7.82.

### 4. Chưa phân tích ngoại lệ và độ dao động

Căn có giá 117.5 nằm trong tập train, trong khi giá cao nhất của tập test là 63.3. RMSE của KNN dao động từ 5.5 đến 12.5 giữa các fold, nhưng notebook chỉ báo trung bình. Nên báo thêm độ lệch chuẩn và nói rõ cách xử lý căn này. Không nên xóa nếu chưa có lý do.

### 5. Kết quả chưa được giải thích

- R² train 0.998 không phải thành tích của mô hình. Với `weights="distance"`, mỗi điểm train tìm thấy chính nó ở khoảng cách 0. Nên ghi rõ điều này.
- Biểu đồ phần dư cần nhận xét: mô hình sai nhiều ở nhóm giá nào?
- Notebook 02 cần một đoạn kết luận.

### 6. Chưa có mốc so sánh

R² 0.776 sẽ có ý nghĩa hơn khi đặt cạnh các mô hình đơn giản. RMSE trên tập test:

- Luôn đoán giá trung bình: 13.11
- Hồi quy tuyến tính: 7.31
- KNN hiện tại: 6.13

## Gợi ý case study: định giá nhà ở Sindian, Tân Bắc, Đài Loan (2012–2013)

> Một người môi giới biết vị trí, tuổi nhà, khoảng cách đến ga MRT và số cửa hàng tiện lợi. Nên định giá bằng cách xem các căn tương tự (KNN) hay dùng một công thức chung (Polynomial)? Khi nào nên tin cách nào?

Giá tính theo 10.000 Đài tệ/ping (1 ping khoảng 3,3 m²). Các số Polynomial dưới đây lấy từ bản chạy thử bậc 2 bằng Scikit-learn với cả 6 đặc trưng. Hãy tính lại khi có bản chính thức của nhóm.

### Tình huống 1: Nhà gần và xa ga MRT

Sai số tuyệt đối trung bình (MAE), tính bằng 5-fold CV trên tập train:

| Khoảng cách đến ga | Số căn | Giá trung bình | KNN | Polynomial bậc 2 |
|---|---:|---:|---:|---:|
| Dưới 500 m | 169 | 46.5 | 6.54 | 6.76 |
| 500–1500 m | 85 | 35.2 | 4.60 | 4.49 |
| Trên 1500 m | 77 | 24.1 | 3.48 | 4.77 |

Dưới 1500 m, hai mô hình gần như ngang nhau. Trên 1500 m, KNN tốt hơn; tập test cũng cho kết quả tương tự (3.26 so với 4.28, trên 22 căn). Có thể nhà ở xa tập trung thành từng cụm có giá giống nhau, nhưng điều này cần kiểm tra thêm.

### Tình huống 2: Một căn đoán tốt và một căn đoán sai

Cả hai căn đều thuộc tập test:

| Căn nhà | Giá thật | KNN | Polynomial bậc 2 |
|---|---:|---:|---:|
| Cách ga 2185 m, 20.5 tuổi | 25.6 | 25.6 | 18.9 |
| Cách ga 805 m, 38.6 tuổi | 62.9 | 38.3 | 37.6 |

Ở căn thứ hai, sáu láng giềng gần nhất chỉ có giá 31.5–40.8 nên KNN đoán thấp. Có thể căn này đắt vì yếu tố không có trong dữ liệu, như nội thất, tầng hay tình trạng nhà.

### Tình huống 3: Nhà ở vị trí chưa có giao dịch

44/83 căn trong test trùng tọa độ với một căn trong train, điều này có thể có lợi cho KNN. Khi chia CV sao cho các căn cùng tọa độ luôn nằm chung một fold, RMSE thay đổi như sau (tính trên cả 414 mẫu):

- KNN: 7.66 → 8.16
- Polynomial bậc 2: 7.84 → 8.02

Thứ hạng hai mô hình đảo lại, dù chênh lệch nhỏ.

### Kết luận có thể rút ra

- **Khu vực đã có nhiều giao dịch tương tự:** KNN là lựa chọn hợp lý.
- **Vị trí mới:** Polynomial đáng cân nhắc, nhưng chênh lệch còn quá nhỏ để khẳng định.
- **Căn có giá bất thường:** cả hai có thể sai nhiều, vì dữ liệu thiếu thông tin.

## Lỗi nhỏ cần sửa

- `src/polynomial/` có hai file bị đặt tên `.py.py`; cần đổi thành `.py` để import được.
- Notebook 02, mục 3 nhắc đến `scale=True` và khoảng cách Minkowski, nhưng `knn_scratch.py` không có hai phần này.
- Notebook 03, 04 và hai file trong `src/polynomial/` đang trống.

## Lưu ý khi đọc các con số

Dữ liệu chỉ có 414 mẫu và sai số giữa các fold dao động lớn. Các chênh lệch khoảng 0.1–0.5 RMSE ở trên là gợi ý để thử tiếp, chưa đủ để kết luận mô hình nào tốt hơn. Nên chọn đặc trưng và tham số bằng CV, và chỉ dùng tập test cho lần đánh giá cuối.
