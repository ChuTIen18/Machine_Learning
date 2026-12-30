"""Đọc dữ liệu train/test đã chia sẵn."""
from pathlib import Path

import pandas as pd

GOC = Path(__file__).resolve().parents[3]
THU_MUC_DU_LIEU = GOC / "data" / "processed"
THU_MUC_HINH = GOC / "results" / "figures"

# 5 biến nhóm đã thống nhất (không dùng transaction_date)
FEATURES = ["house_age", "distance_to_mrt", "convenience_stores",
            "latitude", "longitude"]
TARGET = "house_price"


def doc_du_lieu():
    """Trả về (train_df, test_df), giữ nguyên mọi cột."""
    return (pd.read_csv(THU_MUC_DU_LIEU / "train.csv"),
            pd.read_csv(THU_MUC_DU_LIEU / "test.csv"))


def tach_xy(df, features=FEATURES):
    return df[features].to_numpy(float), df[TARGET].to_numpy(float)
