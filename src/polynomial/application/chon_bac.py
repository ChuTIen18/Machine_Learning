# APPLICATION: chọn bậc n bằng cross-validation (bước 7)


def chon_bac(tao_mo_hinh, X, y, cac_bac, folds):
    """Trả về list dict {"n", "rmse_train", "rmse_val"}, mỗi bậc một dòng.

    tao_mo_hinh: hàm nhận n, trả về mô hình có fit và predict.
                 Truyền PolynomialScratch hoặc tao_mo_hinh_sklearn đều được.
    X, y:        mảng numpy của tập train, không truyền tập test.
    folds:       list các cặp (chỉ số train, chỉ số validation).
    RMSE là trung bình qua các fold, tính bằng danh_gia.
    """
    raise NotImplementedError("TODO: chon_bac")
