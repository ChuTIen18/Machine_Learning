# INFRASTRUCTURE: bản Scikit-learn để đối chiếu với bản tự viết

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def tao_mo_hinh_sklearn(n=2):
    """Trả về Pipeline: StandardScaler -> PolynomialFeatures(n) -> LinearRegression.

    Dùng include_bias=False vì LinearRegression đã tự thêm hệ số chặn.
    """
    return make_pipeline(
        StandardScaler(),
        PolynomialFeatures(n, include_bias=False),
        LinearRegression(),
    )
