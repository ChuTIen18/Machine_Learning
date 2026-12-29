
# src/knn/knn_scratch.py

import numpy as np


# 1. Hàm tính khoảng cách giữa hai điểm dữ liệu
def calculate_distance(x1, x2, metric="euclidean"):

    if metric == "euclidean":
        distance = np.sqrt(np.sum((x1 - x2) ** 2))

    elif metric == "manhattan":
        distance = np.sum(np.abs(x1 - x2))

    else:
        raise ValueError("Metric không hợp lệ!")

    return distance


# 2. Xây dựng thuật toán KNN Regression
class KNNRegressorScratch:

    def __init__(self, k=5, metric="euclidean", weights="uniform"):
        self.k = k
        self.metric = metric
        self.weights = weights

    # Lưu dữ liệu huấn luyện
    def fit(self, X, y):

        self.X_train = np.asarray(X, dtype=float)
        self.y_train = np.asarray(y, dtype=float)

        if self.k < 1:
            raise ValueError("K phải lớn hơn hoặc bằng 1!")

        if self.k > len(self.X_train):
            raise ValueError("K không được lớn hơn số mẫu train!")

        if self.metric not in ["euclidean", "manhattan"]:
            raise ValueError("Metric không hợp lệ!")

        return self

    # Dự đoán giá trị cho dữ liệu mới
    def predict(self, X):

        X = np.asarray(X, dtype=float)
        predictions = []

        for x in X:

            distances = []

            # Bước 1: Tính khoảng cách đến từng điểm train
            for x_train in self.X_train:

                distance = calculate_distance(
                    x,
                    x_train,
                    self.metric
                )

                distances.append(distance)

            distances = np.array(distances)

            # Bước 2: Tìm K điểm gần nhất
            nearest_indices = np.argsort(distances)[:self.k]

            nearest_values = self.y_train[nearest_indices]
            nearest_distances = distances[nearest_indices]

            # Bước 3: Tính giá trị dự đoán
            if self.weights == "uniform":

                prediction = np.mean(nearest_values)

            elif self.weights == "distance":

                if np.any(nearest_distances == 0):

                    prediction = np.mean(
                        nearest_values[nearest_distances == 0]
                    )

                else:

                    weights = 1 / nearest_distances

                    prediction = np.sum(
                        weights * nearest_values
                    ) / np.sum(weights)

            else:
                raise ValueError("Weights không hợp lệ!")

            predictions.append(prediction)

        return np.array(predictions)
