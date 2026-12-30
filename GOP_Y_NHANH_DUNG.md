# Góp ý phần KNN cho Dũng

Phần lý thuyết (bước 1–6) đã có bạn khác làm. Dũng phụ trách **bước 7–10 cho KNN**. Notebook 02 đã có nền tốt, nhưng còn một số chỗ chưa phù hợp và chưa đủ 4 bước này.

Các số đối chiếu bên dưới được tính bằng Scikit-learn từ `train.csv` và `test.csv` của nhánh. Dũng cần chạy lại trong notebook, không chép số vào bài.

## Bước 7–10 đã đủ chưa?

**Chưa đủ.** Tình trạng hiện tại của phần KNN:

| Bước | Tình trạng | Đã có | Còn thiếu |
|---|---|---|---|
| 7. EDA, case study, chọn tham số | Một phần | Biểu đồ EDA, chọn tham số bằng CV | Nhận xét EDA, case study, giải thích overfitting và underfitting |
| 8. Giải thích hàm tự viết | Một phần | Code KNN tự viết, danh sách các bước ngắn | Giải thích từng hàm, hàm chuẩn hóa tự viết, ví dụ tính tay, ưu nhược điểm |
| 9. So bản tự viết với thư viện | Một phần | Bảng so sai số và thời gian | Mức lệch từng căn, lý do lệch, nhận xét, so bản chất với Polynomial |
| 10. Bảng chấm điểm | Một phần | MAE, RMSE, R² trên test | MSE, mốc so sánh, chia lại 100 lần, bảng chấm điểm, kết luận |

## Phần đã tốt, nên giữ

- Scaler chỉ fit trên train và nằm trong pipeline khi chạy CV.
- Tham số được chọn bằng CV, không chọn bằng tập test.
- Đã có bản tự viết và bản Scikit-learn chạy trên cùng dữ liệu.

## Phần chưa phù hợp

1. **Đang dùng 6 biến, nhóm thống nhất 5 biến.** Cần bỏ `transaction_date`. Cột này chỉ tương quan 0.09 với giá, nhưng sau chuẩn hóa lại ảnh hưởng đến khoảng cách ngang các cột khác. Với K=20, RMSE validation giảm từ 7.99 xuống 7.80 khi bỏ cột này.
2. **Chưa thử K=25 và K=100.** Lưới hiện tại là 1, 3, 5, 10, 15, 20, 30. Thiếu K lớn nên chưa thấy được underfitting.
3. **Chưa giải thích vì sao chọn tham số.** Notebook chỉ lấy dòng có RMSE thấp nhất.
4. **EDA chưa có nhận xét.** Mỗi biểu đồ cần 1–2 câu: thấy gì, và điều đó liên quan thế nào đến KNN.
5. **R² train 0.998 chưa được giải thích.** Với `weights="distance"`, mỗi điểm train là láng giềng của chính nó. Không dùng số này để khen mô hình.
6. **Mô tả không khớp code.** Mục 3 của notebook nhắc đến `scale=True` và khoảng cách Minkowski, nhưng `knn_scratch.py` không có hai phần này.
7. **Chưa có kết luận** ở cuối notebook.

## Xử lý dữ liệu

**Phần đã đúng:** chia lại từ file Excel gốc cho ra đúng `train.csv` và `test.csv` hiện có. Dữ liệu có 414 căn, không thiếu, không có dòng trùng hoàn toàn, và không căn nào nằm ở cả train lẫn test.

**Phần cần sửa hoặc nói rõ:**

- [ ] Bỏ `transaction_date`, chỉ dùng 5 biến: `house_age`, `distance_to_mrt`, `convenience_stores`, `latitude`, `longitude`.
- [ ] Giữ đúng thứ tự: chia train/test → chia fold → tính mean và std từ phần train của fold → chuẩn hóa → tính khoảng cách.
- [ ] Nêu trường hợp khoảng cách bằng 0. Khi còn 5 biến, 18/83 căn test giống hệt cả 5 biến với ít nhất một căn train. Khi đó bản có trọng số chỉ lấy giá của các căn trùng, không dùng đủ K láng giềng.
- [ ] EDA đang vẽ trên cả 414 căn. Có thể giữ để mô tả dữ liệu, nhưng không dùng tập test để chọn tham số.

## Yêu cầu cần làm: bước 7–10

### Bước 7. EDA, case study, chọn tham số

Phải trả lời được: *chọn tham số nào, vì sao?* Bước này chỉ dựa trên validation, chưa kết luận thuật toán nào thắng.

- [ ] Giải thích vì sao dữ liệu hợp với KNN: các căn gần nhau thường có giá gần nhau, và thang đo các biến rất khác nhau.
- [ ] Nói rõ cách xử lý căn giá 117.5 (nhóm giữ lại).
- [ ] Lập bảng RMSE train và validation theo K, cho cả hai kiểu trọng số.
- [ ] **Case K nhỏ:** K=1 là overfitting.
- [ ] **Case K lớn:** K=100 với trung bình cộng là underfitting.
- [ ] So sánh có và không chuẩn hóa.
- [ ] Kết luận chọn K, khoảng cách và trọng số, kèm lý do.

Số đối chiếu (5 biến, Manhattan, RMSE):

| K | Train, trung bình cộng | Validation, trung bình cộng | Validation, có trọng số |
|---:|---:|---:|---:|
| 1 | 1.57 | 10.20 | 10.20 |
| 5 | 6.85 | 8.25 | 8.08 |
| 20 | 8.18 | 8.25 | 7.80 |
| 25 | 8.33 | 8.33 | **7.79** |
| 30 | 8.50 | 8.45 | 7.83 |
| 100 | 10.07 | 9.96 | 8.15 |

- Nhóm chọn **K=25, Manhattan, có trọng số**. K từ 20 đến 30 gần như ngang nhau, nên không nói 25 là con số đặc biệt.
- Không chuẩn hóa: 7.91. Có chuẩn hóa: 7.79. Có lợi nhưng không lớn.
- K=1 có thể lệch nhẹ giữa các lần cài đặt, vì có những căn cách đều nhau.

Nên thêm ba tình huống thực tế:

- [ ] **Gần và xa ga MRT.** MAE validation: dưới 500 m là 6.29, từ 500 đến 1500 m là 4.14, trên 1500 m là 3.55.
- [ ] **Một căn đoán tốt, một căn đoán sai.** Căn test 38.6 tuổi có giá 62.9 nhưng KNN chỉ đoán 39.2. Hãy in các láng giềng để giải thích.
- [ ] **Vị trí chưa có giao dịch.** Xếp các căn cùng tọa độ vào chung một fold: RMSE tăng từ 7.81 lên 8.47 (trung bình 10 lần chia).

### Bước 8. Giải thích hàm tự viết

Phải trả lời được: *hàm này làm gì, ứng với phần nào của Scikit-learn?*

- [ ] Với mỗi hàm, ghi input, công thức, output và một ví dụ nhỏ.

| Việc cần giải thích | Code hiện có | Scikit-learn |
|---|---|---|
| Chuẩn hóa, chỉ học từ train | **Chưa tự viết**, đang dùng `StandardScaler` | `StandardScaler` |
| Tính khoảng cách | `calculate_distance` | Tham số `metric` |
| Lấy K điểm gần nhất, tính trung bình | `KNNRegressorScratch.predict` | `KNeighborsRegressor` |

- [ ] Viết thêm hàm chuẩn hóa để đủ ba phần.
- [ ] Kiểm tra lại bằng ví dụ tính tay ở phần lý thuyết: Q=(3, 3), K=3 cho 120 với trung bình cộng và 118.12 với trọng số.

**Ưu, nhược điểm so với Linear và Logistic Regression:**

- [ ] Ưu điểm: không cần giả định công thức, dễ hiểu.
- [ ] Nhược điểm: phải giữ cả 331 căn train, dự đoán chậm hơn, không đoán được vượt khoảng giá đã thấy.
- [ ] Nêu thuật toán bổ sung từng thiếu sót và kiểm chứng bằng số: KNN có trọng số (K=25: 8.33 xuống 7.79), SVR (chỉ giữ một phần điểm train), Random Forest (chịu được biến nhiễu tốt hơn). KD-Tree và Ball Tree giúp tìm láng giềng nhanh hơn.

### Bước 9. So bản tự viết với thư viện

Phải trả lời được: *hai bản có ra cùng kết quả không, nếu lệch thì vì sao?*

- [ ] Báo số căn bị lệch và mức lệch lớn nhất, không chỉ so RMSE.
- [ ] Giải thích chỗ lệch. Với K=25, `knn_scratch.py` lệch Scikit-learn ở 2/83 căn, nhiều nhất 0.16. Hãy kiểm tra xem có phải do láng giềng thứ 25 và 26 cách đều nhau không.
- [ ] So thời gian train và dự đoán, đo nhiều lần rồi lấy trung vị. Máy khác sẽ cho số khác.
- [ ] Điền cột KNN trong bảng so sánh bản chất với Polynomial: cách dự đoán, học cái gì, tham số phải chọn, loại bài toán, ngoài vùng dữ liệu, nên dùng khi nào.

### Bước 10. Bảng chấm điểm

Phải trả lời được: *trên tập test, mô hình đoán tốt đến đâu?* Chỉ dùng tập test ở bước này.

- [ ] Báo đủ MSE, RMSE, MAE và R². Notebook hiện thiếu MSE.
- [ ] So với mốc đơn giản.

| Mô hình (tập test) | MSE | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| Luôn đoán giá trung bình | 171.97 | 13.11 | 10.92 | -0.025 |
| Linear Regression | 54.58 | 7.39 | 5.35 | 0.675 |
| KNN Scikit-learn, K=25 | 35.65 | 5.97 | 4.34 | 0.787 |

- [ ] Chia lại train/test 100 lần, báo RMSE trung bình và độ lệch chuẩn để chắc kết quả không do may mắn.
- [ ] Điền phần KNN vào bảng chấm điểm chung: độ chính xác, thời gian train, thời gian dự đoán, bộ nhớ, an toàn khi ngoại suy, dễ giải thích.

Tien phụ trách phần Polynomial. Hai bên cần giữ chung 5 biến, file train/test và cách chia CV (`KFold(5, shuffle=True, random_state=42)`) để ghép được bảng cuối.

**Câu hỏi dễ bị hỏi, cần tự trả lời được:**

- [ ] Sao không chọn K bằng tập test?
- [ ] Sao RMSE test (5.97) lại thấp hơn validation (7.79)?
- [ ] Sao RMSE train của KNN có trọng số chỉ khoảng 1.2?
- [ ] Mô hình sai nhiều nhất ở căn nào, vì sao?

## Xong khi

- Notebook 02 chạy lại từ đầu không lỗi.
- Mỗi bảng và biểu đồ đều có nhận xét.
- Trả lời được bốn câu hỏi ở đầu các bước 7–10.
