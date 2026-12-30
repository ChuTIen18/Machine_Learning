# Polynomial Regression: cấu trúc theo clean architecture

```text
notebooks/03_Polynomial_Regression.ipynb   Trình bày: ghép các lớp, vẽ hình, nhận xét
src/polynomial/
  infrastructure/                          Bên ngoài: file và thư viện
    du_lieu.py                             Đọc CSV
    mo_hinh_sklearn.py                     Bản Scikit-learn
  application/                             Các việc cần làm với mô hình
    chon_bac.py                            Chọn bậc n bằng cross-validation
    danh_gia.py                            MSE, RMSE, MAE, R2
  domain/                                  Lõi
    polynomial_regression.py               4 hàm tự viết và class PolynomialScratch
tests/test_polynomial.py                   Kiểm tra cả ba lớp
```

## Quy tắc phụ thuộc

- `domain` chỉ dùng numpy, không import lớp nào khác.
- `application` không import `infrastructure`, pandas hay Scikit-learn. Mô hình được truyền vào qua tham số.
- `infrastructure` không chứa công thức của thuật toán.
- Notebook là nơi duy nhất ghép các lớp lại với nhau.

Nhờ vậy, `chon_bac` chạy được với cả bản tự viết lẫn bản Scikit-learn mà không phải sửa code.

## Cách chạy

1. Cài thư viện: `pip install -r requirements.txt`
2. Kiểm tra code: `python tests/test_polynomial.py`, cả 4 dòng phải báo `OK`.
3. Mở notebook 03 và chọn Run All. Hình được lưu vào `results/figures/poly_*.png`.

Nên đọc code theo thứ tự: `domain`, `application`, `infrastructure`, rồi notebook.
