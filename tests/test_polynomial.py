# Chạy: python tests/test_polynomial.py

import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from polynomial.application.chon_bac import chon_bac
from polynomial.application.danh_gia import danh_gia
from polynomial.domain.polynomial_regression import (
    PolynomialScratch, chuan_hoa, poly_fit, poly_predict, tao_dac_trung
)
from polynomial.infrastructure.du_lieu import doc_du_lieu
from polynomial.infrastructure.mo_hinh_sklearn import tao_mo_hinh_sklearn


def test_du_lieu():
    X_train, X_test, y_train, y_test = doc_du_lieu()
    assert X_train.shape == (331, 5) and X_test.shape == (83, 5)
    train, test = X_train.assign(gia=y_train), X_test.assign(gia=y_test)
    assert not train.isna().any().any() and not test.isna().any().any()
    # Không căn nào vừa nằm trong train vừa nằm trong test
    assert train.merge(test).empty


def test_domain():
    # Chuẩn hóa test phải dùng mean và std của train
    train = np.array([[0.0], [2.0]])
    assert np.allclose(chuan_hoa(train, np.array([[4.0]])), [[3.0]])

    assert tao_dac_trung(np.ones((3, 5)), 2).shape == (3, 21)
    assert np.allclose(np.sort(tao_dac_trung(np.array([[2.0, 3.0]]), 2)[0]), [1, 2, 3, 4, 6, 9])

    # Công thức trong bài lý thuyết: y = x^2 - 3.2x + 5.6, tháng 6 ra 22.4
    x = np.arange(1, 6, dtype=float).reshape(-1, 1)
    y = x[:, 0] ** 2 - 3.2 * x[:, 0] + 5.6
    b = poly_fit(tao_dac_trung(x, 2), y)
    assert np.allclose(b, [5.6, -3.2, 1.0])
    assert np.allclose(poly_predict(tao_dac_trung(np.array([[6.0]]), 2), b), 22.4)


def test_application():
    kq = danh_gia(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]))
    assert np.allclose([kq["MSE"], kq["RMSE"], kq["MAE"], kq["R2"]], [4 / 3, (4 / 3) ** 0.5, 2 / 3, -1])

    x = np.arange(8, dtype=float).reshape(-1, 1)
    i = np.arange(8)
    folds = [(i[i % 2 == 0], i[i % 2 == 1]), (i[i % 2 == 1], i[i % 2 == 0])]
    bac_1, bac_2 = chon_bac(PolynomialScratch, x, x[:, 0] ** 2, [1, 2], folds)
    assert bac_2["rmse_val"] < 1e-6 < bac_1["rmse_val"]


def test_khop_sklearn():
    X_train, X_test, y_train, _ = doc_du_lieu()
    tu_viet = PolynomialScratch(2).fit(X_train, y_train).predict(X_test)
    thu_vien = tao_mo_hinh_sklearn(2).fit(X_train, y_train).predict(X_test)
    assert np.allclose(tu_viet, thu_vien)


if __name__ == "__main__":
    for test in (test_du_lieu, test_domain, test_application, test_khop_sklearn):
        try:
            test()
            print("OK  ", test.__name__)
        except NotImplementedError as loi:
            print("TODO", test.__name__, "-", loi)
