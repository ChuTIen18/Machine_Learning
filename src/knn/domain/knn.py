"""KNN Regression tự viết: chuẩn hóa, tìm láng giềng, dự đoán."""
import numpy as np

from .distance import KHOANG_CACH


class ChuanHoa:
    """Chuẩn hóa z = (x - mean) / std. Tương ứng `StandardScaler`.

    `fit` chỉ được gọi trên dữ liệu train (hoặc phần train của fold).
    std tính với ddof=0, giống Scikit-learn. Cột hằng số dùng std = 1.
    Ví dụ: cột train [1, 3] có mean=2, std=1; giá trị 5 -> z = 3.
    """

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class KNNTuViet:
    """Tương ứng `KNeighborsRegressor`.

    k       : số láng giềng.
    metric  : "euclidean" hoặc "manhattan".
    weights : "uniform" (trung bình cộng) hoặc "distance" (w = 1/d).
    """

    def __init__(self, k=5, metric="manhattan", weights="distance"):
        if k < 1:
            raise ValueError("k phải >= 1")
        if metric not in KHOANG_CACH:
            raise ValueError(f"metric không hỗ trợ: {metric}")
        if weights not in ("uniform", "distance"):
            raise ValueError(f"weights không hỗ trợ: {weights}")
        self.k, self.metric, self.weights = k, metric, weights

    def fit(self, X, y):
        """KNN không học công thức: chỉ lưu lại toàn bộ train."""
        self.X_ = np.asarray(X, float)
        self.y_ = np.asarray(y, float)
        if self.k > len(self.X_):
            raise ValueError("k lớn hơn số mẫu train")
        return self

    def lang_gieng(self, X, k=None):
        """Trả về (khoảng cách, chỉ số) của k điểm train gần nhất, shape (m, k).

        Khi hai điểm cách đều nhau, điểm đứng trước trong train được chọn.
        """
        k = self.k if k is None else k
        D = KHOANG_CACH[self.metric](X, self.X_)
        chi_so = np.argsort(D, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(D, chi_so, axis=1), chi_so

    def predict(self, X):
        """uniform : y = mean(y_i)
        distance: y = sum(y_i / d_i) / sum(1 / d_i)
        Nếu có láng giềng cách 0, chỉ lấy trung bình các láng giềng đó.
        """
        d, chi_so = self.lang_gieng(X)
        y = self.y_[chi_so]
        if self.weights == "uniform":
            return y.mean(axis=1)
        trung = d == 0
        with np.errstate(divide="ignore"):
            w = 1.0 / d
        co_trung = trung.any(axis=1)
        w[co_trung] = trung[co_trung]
        return (w * y).sum(axis=1) / w.sum(axis=1)
