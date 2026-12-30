"""Các mô hình Scikit-learn dùng để đối chiếu."""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def tao_knn(k=25, metric="manhattan", weights="distance", chuan_hoa=True):
    """Pipeline bảo đảm scaler chỉ fit trên phần train (kể cả khi chạy CV)."""
    buoc = [("scaler", StandardScaler())] if chuan_hoa else []
    buoc.append(("knn", KNeighborsRegressor(
        n_neighbors=k, metric=metric, weights=weights)))
    return Pipeline(buoc)


def tao_linear():
    return LinearRegression()


def tao_moc_trung_binh():
    """Mốc đơn giản: luôn đoán giá trung bình của train."""
    return DummyRegressor(strategy="mean")


def tao_svr(C=10.0):
    return Pipeline([("scaler", StandardScaler()), ("svr", SVR(C=C))])


def tao_rf():
    return RandomForestRegressor(n_estimators=300, random_state=42)
