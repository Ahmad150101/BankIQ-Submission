import numpy as np


class NumpyKNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=float).copy()
        self.y_train = np.asarray(y).copy()
        if not 1 <= self.k <= len(self.X_train):
            raise ValueError("k must be between 1 and the training size")
        return self

    def predict(self, X):
        predictions = []
        for sample in np.asarray(X, dtype=float):
            distances = np.sqrt(np.sum((self.X_train - sample) ** 2, axis=1))
            # Equal distances retain training order. Equal votes favor the lower label.
            neighbors = np.argsort(distances, kind="stable")[:self.k]
            labels, counts = np.unique(self.y_train[neighbors], return_counts=True)
            predictions.append(labels[np.argmax(counts)])
        return np.asarray(predictions)
