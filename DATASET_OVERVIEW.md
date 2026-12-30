# Tổng quan dữ liệu và nội dung branch `Dũng`

## Phạm vi

Branch này chứa dự án dự đoán giá bất động sản với bộ dữ liệu **Real Estate Valuation** (UCI Machine Learning Repository, dataset 477). File dữ liệu gốc đang có tại `data/raw/Real_estate_valuation.xlsx`.

Các số liệu thống kê bên dưới được tính từ hai file CSV đã lưu trong `data/processed/`. Môi trường rà soát không có thư viện `openpyxl`, nên chưa đọc lại trực tiếp workbook Excel để đối chiếu.

## Bộ dữ liệu hiện có

- Tổng số dòng trong các CSV: **414** (331 train + 83 test).
- Số cột: **7**.
- Train/test: khoảng **80/20**, phù hợp với cách chia trong notebook EDA (`test_size=0.2`, `random_state=42`).
- Các cột đều là dữ liệu số; không thấy giá trị thiếu trong hai file CSV.
- Biến mục tiêu: `house_price`.
- Sáu biến đầu vào: `transaction_date`, `house_age`, `distance_to_mrt`, `convenience_stores`, `latitude`, `longitude`.

| Cột | Ý nghĩa | Loại | Đơn vị / ghi chú |
|---|---|---|---|
| `transaction_date` | Thời điểm giao dịch | Số thực | Năm dạng thập phân |
| `house_age` | Tuổi căn nhà | Số thực | Năm |
| `distance_to_mrt` | Khoảng cách đến ga MRT gần nhất | Số thực | Tài liệu UCI mô tả theo mét |
| `convenience_stores` | Số cửa hàng tiện lợi gần đó | Số nguyên | Số lượng |
| `latitude` | Vĩ độ vị trí bất động sản | Số thực | Tọa độ địa lý |
| `longitude` | Kinh độ vị trí bất động sản | Số thực | Tọa độ địa lý |
| `house_price` | Giá nhà trên một đơn vị diện tích | Số thực | Biến cần dự đoán; tài liệu UCI dùng 10.000 TWD/ping |

## Thống kê gộp train và test

| Biến | Trung bình | Độ lệch chuẩn | Nhỏ nhất | Trung vị | Lớn nhất |
|---|---:|---:|---:|---:|---:|
| `transaction_date` | 2013.149 | 0.282 | 2012.667 | 2013.167 | 2013.583 |
| `house_age` | 17.712 | 11.392 | 0.000 | 16.100 | 43.800 |
| `distance_to_mrt` | 1083.886 | 1262.109 | 23.383 | 492.231 | 6488.021 |
| `convenience_stores` | 4.094 | 2.946 | 0 | 4 | 10 |
| `latitude` | 24.969 | 0.012 | 24.932 | 24.971 | 25.015 |
| `longitude` | 121.533 | 0.015 | 121.474 | 121.539 | 121.566 |
| `house_price` | 37.980 | 13.606 | 7.600 | 38.450 | 117.500 |

Các con số gộp được tính lại từ CSV train và test, không phải kết quả của một phép fit mô hình. Train có 331 dòng, test có 83 dòng.

## Nội dung đã có trên branch

- `notebooks/01_EDA.ipynb`: khám phá dữ liệu, biểu đồ phân phối/tương quan vị trí và chia train/test.
- `notebooks/02_KNN.ipynb`: chuẩn hóa đặc trưng, thử KNN scratch và Scikit-learn, chọn tham số bằng cross-validation, đánh giá MAE/RMSE/R² và so sánh thời gian.
- `src/knn/knn_scratch.py` và `src/knn/knn_sklearn.py`: cài đặt KNN thủ công và hàm tạo mô hình Scikit-learn.
- `results/figures/`: các biểu đồ EDA và biểu đồ lỗi được commit.

## Phần chưa hoàn thành / giới hạn khi đọc branch

- Hai notebook `03_Polynomial_Regression.ipynb`, `04_Model_Comparison.ipynb` và hai file trong `src/polynomial/` hiện đang trống. Vì vậy Polynomial Regression và so sánh tổng hợp hai thuật toán chưa được triển khai trong các file này.
- README nêu Polynomial Regression là mục tiêu dự án, nhưng nội dung có thể kiểm chứng hiện tại chủ yếu là EDA và KNN.
- Notebook KNN có phần mô tả Minkowski tổng quát, trong khi mã scratch hiện chỉ nhận `euclidean` và `manhattan`.
- README trỏ tới trang dữ liệu UCI: <https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set>.
