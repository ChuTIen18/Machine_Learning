# src/knn/knn_sklearn.py

from sklearn.neighbors import KNeighborsRegressor


def create_knn_model(k=5, metric="euclidean", weights="uniform"):

    model = KNeighborsRegressor(
        n_neighbors=k,
        metric=metric,
        weights=weights
    )

    return model