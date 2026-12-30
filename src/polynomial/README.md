# Polynomial Regression: cấu trúc theo clean architecture

```text
notebooks/03_Polynomial_Regression.ipynb   Trình bày: ghép các lớp, vẽ hình, nhận xét
src/polynomial/
  infrastructure/                          Bên ngoài: file và thư viện
    du_lieu.py                             Đọc CSV (đã xong)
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

## Thứ tự làm

1. `domain/polynomial_regression.py`
2. `application/danh_gia.py`, rồi `application/chon_bac.py`
3. `infrastructure/mo_hinh_sklearn.py`
4. Notebook 03, bước 7–10

Sau mỗi bước, chạy `python tests/test_polynomial.py`. Dòng `TODO` là chưa viết, `OK` là đã đúng.
