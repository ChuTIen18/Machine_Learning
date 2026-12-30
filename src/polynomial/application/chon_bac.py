# APPLICATION: chọn bậc n bằng cross-validation (bước 7)

import numpy as np

from polynomial.application.danh_gia import danh_gia


def chon_bac(tao_mo_hinh, X, y, cac_bac, folds):
    """Trả về list dict {"n", "rmse_train", "rmse_val"}, mỗi bậc một dòng.

    tao_mo_hinh: hàm nhận n, trả về mô hình có fit và predict.
                 Truyền PolynomialScratch hoặc tao_mo_hinh_sklearn đều được.
    X, y:        mảng numpy của tập train, không truyền tập test.
    folds:       list các cặp (chỉ số train, chỉ số validation).
    RMSE là trung bình qua các fold, tính bằng danh_gia.
    """
    ket_qua = []

    for n in cac_bac:
        rmse = []

        for train, val in folds:
            mo_hinh = tao_mo_hinh(n).fit(X[train], y[train])
            rmse.append([
                danh_gia(y[phan], mo_hinh.predict(X[phan]))["RMSE"]
                for phan in (train, val)
            ])

        rmse_train, rmse_val = np.mean(rmse, axis=0)
        ket_qua.append({"n": n, "rmse_train": rmse_train, "rmse_val": rmse_val})

    return ket_qua
