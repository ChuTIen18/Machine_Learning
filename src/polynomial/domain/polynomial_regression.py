# DOMAIN: thuật toán Polynomial Regression tự viết. Chỉ dùng numpy.
# Kiểm tra bằng: python tests/test_polynomial.py

from itertools import combinations_with_replacement

import numpy as np


# 1. Chuẩn hóa (Scikit-learn: StandardScaler)
def chuan_hoa(X_train, X):
    """Đưa X về cùng thang đo: z = (x - mean) / std.

    mean và std chỉ tính từ X_train, kể cả khi X là validation hoặc test.
    """
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    return (X - mean) / std


# 2. Tạo đặc trưng đa thức (Scikit-learn: PolynomialFeatures)
def tao_dac_trung(X, n):
    """Trả về ma trận Z gồm cột 1, các biến, lũy thừa và tích đến bậc n.

    Ví dụ 2 biến, bậc 2: [1, x1, x2, x1^2, x1*x2, x2^2].
    Với 5 biến, bậc 2 phải ra 21 cột.
    """
    so_bien = X.shape[1]
    cot = [np.ones(len(X))]

    for bac in range(1, n + 1):
        # Mỗi tổ hợp là một cột: (0, 0) là x1^2, (0, 1) là x1*x2
        for to_hop in combinations_with_replacement(range(so_bien), bac):
            cot.append(np.prod(X[:, to_hop], axis=1))

    return np.column_stack(cot)


# 3. Tìm hệ số (Scikit-learn: LinearRegression.fit)
def poly_fit(Z, y):
    """Trả về vector b làm MSE = mean((y - Z @ b)^2) nhỏ nhất.

    Dùng lstsq vì ổn định hơn nghịch đảo ma trận Z^T Z.
    """
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return b


# 4. Dự đoán (Scikit-learn: LinearRegression.predict)
def poly_predict(Z, b):
    """Trả về y_du_doan = Z @ b."""
    return Z @ b


# Ghép 4 hàm trên, có fit/predict giống mô hình Scikit-learn
class PolynomialScratch:

    def __init__(self, n=2):
        self.n = n

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float)
        Z = tao_dac_trung(chuan_hoa(self.X_train, self.X_train), self.n)
        self.b = poly_fit(Z, np.asarray(y, dtype=float))
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return poly_predict(tao_dac_trung(chuan_hoa(self.X_train, X), self.n), self.b)
