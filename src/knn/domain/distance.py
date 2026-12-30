"""Hàm khoảng cách tự viết. Tương ứng tham số `metric` của Scikit-learn."""
import numpy as np


def euclidean(A, B):
    """Khoảng cách Euclid: d(a, b) = sqrt(sum_j (a_j - b_j)^2).

    Input : A có shape (m, p), B có shape (n, p).
    Output: ma trận (m, n), ô [i, k] là khoảng cách từ A[i] đến B[k].
    Ví dụ : euclidean([[0, 0]], [[3, 4]]) -> [[5.0]]
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    hieu = A[:, None, :] - B[None, :, :]
    return np.sqrt((hieu ** 2).sum(axis=2))


def manhattan(A, B):
    """Khoảng cách Manhattan: d(a, b) = sum_j |a_j - b_j|.

    Input, output như `euclidean`.
    Ví dụ : manhattan([[0, 0]], [[3, 4]]) -> [[7.0]]
    """
    A, B = np.asarray(A, float), np.asarray(B, float)
    return np.abs(A[:, None, :] - B[None, :, :]).sum(axis=2)


KHOANG_CACH = {"euclidean": euclidean, "manhattan": manhattan}
