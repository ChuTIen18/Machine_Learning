"""Bước 7: chọn K, khoảng cách, trọng số. Chỉ dùng tập train."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold

from ..infrastructure.mo_hinh_sklearn import tao_knn

DANH_SACH_K = [1, 3, 5, 10, 15, 20, 25, 30, 100]


def cv_chung():
    """Cách chia dùng chung với phần Polynomial."""
    return KFold(n_splits=5, shuffle=True, random_state=42)


def rmse(y, du_doan):
    return float(np.sqrt(np.mean((np.asarray(y) - du_doan) ** 2)))


def danh_gia_cv(model, X, y, cv=None, groups=None):
    """Trả về (RMSE train, RMSE validation), trung bình trên các fold."""
    cv = cv or cv_chung()
    tr_loi, va_loi = [], []
    for tr, va in cv.split(X, y, groups):
        m = clone(model).fit(X[tr], y[tr])
        tr_loi.append(rmse(y[tr], m.predict(X[tr])))
        va_loi.append(rmse(y[va], m.predict(X[va])))
    return float(np.mean(tr_loi)), float(np.mean(va_loi))


def luoi_tham_so(X, y, ks=DANH_SACH_K):
    dong = []
    for k in ks:
        for metric in ("euclidean", "manhattan"):
            for weights in ("uniform", "distance"):
                tr, va = danh_gia_cv(tao_knn(k, metric, weights), X, y)
                dong.append({"K": k, "metric": metric, "weights": weights,
                             "rmse_train": tr, "rmse_val": va})
    return pd.DataFrame(dong)


def du_doan_ngoai_fold(model, X, y):
    """Mỗi căn train được dự đoán bởi mô hình không nhìn thấy nó."""
    kq = np.empty(len(y))
    for tr, va in cv_chung().split(X):
        kq[va] = clone(model).fit(X[tr], y[tr]).predict(X[va])
    return kq


def rmse_theo_vi_tri(model, X, y, toa_do, so_lan=100):
    """Các căn cùng tọa độ nằm chung một fold, mô phỏng vị trí mới.

    Trả về RMSE validation trung bình của `so_lan` cách chia.
    """
    nhom = pd.DataFrame(toa_do).groupby([0, 1], sort=False).ngroup().to_numpy()
    kq = [danh_gia_cv(model, X, y,
                      GroupKFold(5, shuffle=True, random_state=s), nhom)[1]
          for s in range(so_lan)]
    return float(np.mean(kq))
