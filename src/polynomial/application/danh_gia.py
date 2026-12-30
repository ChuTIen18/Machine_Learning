# APPLICATION: chấm điểm dự đoán (dùng ở bước 7, 9 và 10)

import numpy as np


def danh_gia(y_that, y_du_doan):
    """Trả về dict {"MSE", "RMSE", "MAE", "R2"}."""
    sai_so = np.asarray(y_that, dtype=float) - np.asarray(y_du_doan, dtype=float)
    mse = np.mean(sai_so ** 2)
    return {
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "MAE": np.mean(np.abs(sai_so)),
        "R2": 1 - mse / np.var(y_that),
    }
