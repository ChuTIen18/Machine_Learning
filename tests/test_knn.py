import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from knn.domain.distance import euclidean, manhattan
from knn.domain.knn import ChuanHoa, KNNTuViet


def test_khoang_cach():
    assert euclidean([[0, 0]], [[3, 4]])[0, 0] == 5
    assert manhattan([[0, 0]], [[3, 4]])[0, 0] == 7


def test_chuan_hoa_giong_sklearn():
    rng = np.random.default_rng(0)
    X, moi = rng.normal(size=(30, 4)), rng.normal(size=(5, 4))
    np.testing.assert_allclose(ChuanHoa().fit(X).transform(moi),
                               StandardScaler().fit(X).transform(moi))


def test_cot_hang_so_khong_chia_cho_0():
    assert np.isfinite(ChuanHoa().fit_transform([[1, 2], [1, 3]])).all()


def test_vi_du_tinh_tay():
    # Q=0, hai điểm gần nhất cách 1 và 2, giá 10 và 40
    X, y = [[1], [2], [10]], [10, 40, 999]
    deu = KNNTuViet(k=2, weights="uniform").fit(X, y)
    co_ts = KNNTuViet(k=2, weights="distance").fit(X, y)
    assert deu.predict([[0]])[0] == 25          # (10 + 40) / 2
    assert co_ts.predict([[0]])[0] == 20        # (10 + 20) / 1.5


def test_khoang_cach_bang_0():
    m = KNNTuViet(k=3).fit([[0], [0], [1]], [10, 20, 500])
    assert m.predict([[0]])[0] == 15


@pytest.mark.parametrize("metric", ["euclidean", "manhattan"])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_giong_sklearn_khi_khong_hoa(metric, weights):
    rng = np.random.default_rng(1)
    X, y, Q = rng.random((60, 3)), rng.random(60), rng.random((10, 3))
    a = KNNTuViet(7, metric, weights).fit(X, y).predict(Q)
    b = KNeighborsRegressor(n_neighbors=7, metric=metric,
                            weights=weights).fit(X, y).predict(Q)
    np.testing.assert_allclose(a, b)


def test_k_qua_lon():
    with pytest.raises(ValueError):
        KNNTuViet(k=5).fit([[1], [2]], [1, 2])
