# INFRASTRUCTURE: đọc dữ liệu từ file CSV

from pathlib import Path

import pandas as pd

PROCESSED = Path(__file__).resolve().parents[3] / "data" / "processed"

# 5 biến theo thống nhất của nhóm, không dùng transaction_date
FEATURES = ["house_age", "distance_to_mrt", "convenience_stores", "latitude", "longitude"]
TARGET = "house_price"


def doc_du_lieu():
    """Trả về X_train, X_test, y_train, y_test."""
    train = pd.read_csv(PROCESSED / "train.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    return train[FEATURES], test[FEATURES], train[TARGET], test[TARGET]
