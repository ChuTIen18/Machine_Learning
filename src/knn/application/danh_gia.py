"""Bước 9 và 10: so bản tự viết với thư viện, chấm điểm trên test."""
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score)
from sklearn.model_selection import KFold, train_test_split


def chi_so(y, du_doan):
    mse = mean_squared_error(y, du_doan)
    return {"MSE": mse, "RMSE": float(np.sqrt(mse)),
            "MAE": mean_absolute_error(y, du_doan),
            "R2": r2_score(y, du_doan)}


def bang_diem(cac_mo_hinh, X_tr, y_tr, X_te, y_te):
    return pd.DataFrame({
        ten: chi_so(y_te, clone(m).fit(X_tr, y_tr).predict(X_te))
        for ten, m in cac_mo_hinh.items()}).T


def chia_lai_nhieu_lan(cac_mo_hinh, X, y, so_lan=100, ty_le_test=0.2):
    """RMSE test trung bình và độ lệch chuẩn qua nhiều lần chia."""
    kq = {ten: [] for ten in cac_mo_hinh}
    for seed in range(so_lan):
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=ty_le_test, random_state=seed)
        for ten, m in cac_mo_hinh.items():
            du_doan = clone(m).fit(X_tr, y_tr).predict(X_te)
            kq[ten].append(np.sqrt(mean_squared_error(y_te, du_doan)))
    return pd.DataFrame(kq)


def so_sanh_kfold(cac_mo_hinh, X, y, cac_so_fold=(5, 10), seed=42):
    """Chấm các mô hình bằng K-fold, mỗi dòng là một fold của một mô hình.

    Với mỗi số fold, mọi mô hình dùng chung cách chia để so sánh công bằng.
    Mỗi căn được làm test đúng một lần.
    """
    dong = []
    for so_fold in cac_so_fold:
        cv = KFold(n_splits=so_fold, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(cv.split(X), start=1):
            for ten, m in cac_mo_hinh.items():
                du_doan = clone(m).fit(X[tr], y[tr]).predict(X[te])
                dong.append({"so_fold": so_fold, "fold": fold, "mo_hinh": ten,
                             "n_train": len(tr), "n_test": len(te),
                             **chi_so(y[te], du_doan)})
    return pd.DataFrame(dong)


def do_lech(a, b, nguong=1e-8):
    """Số mẫu lệch, mức lệch lớn nhất và vị trí các mẫu lệch."""
    d = np.abs(np.asarray(a) - np.asarray(b))
    return {"so_can_lech": int((d > nguong).sum()),
            "lech_lon_nhat": float(d.max()),
            "vi_tri": np.flatnonzero(d > nguong)}


def hoa_tai_bien(model, X, nguong=1e-9):
    """True nếu láng giềng thứ K và K+1 cách đều mẫu cần đoán."""
    d, _ = model.lang_gieng(X, model.k + 1)
    return np.abs(d[:, -1] - d[:, -2]) <= nguong


def do_thoi_gian(tao_model, X_tr, y_tr, X_te, so_lan=30):
    """Trung vị thời gian train và dự đoán (mili giây)."""
    t_fit, t_du_doan = [], []
    for _ in range(so_lan):
        m = tao_model()
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        t1 = time.perf_counter()
        m.predict(X_te)
        t2 = time.perf_counter()
        t_fit.append(t1 - t0)
        t_du_doan.append(t2 - t1)
    return {"train_ms": 1000 * float(np.median(t_fit)),
            "du_doan_ms": 1000 * float(np.median(t_du_doan))}


def kich_thuoc_kb(model):
    """Bộ nhớ xấp xỉ: kích thước mô hình khi lưu bằng pickle."""
    return len(pickle.dumps(model)) / 1024
