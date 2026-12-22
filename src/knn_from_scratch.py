"""Educational KNN classifier implemented with NumPy only (no sklearn KNN)."""
import numpy as np

class KNNFromScratch:
    def __init__(self, n_neighbors=5, batch_size=64):
        self.n_neighbors = int(n_neighbors)
        self.batch_size = int(batch_size)
        self.X_train_ = None
        self.y_train_ = None

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y, dtype=int)
        if self.X_train_.ndim != 2:
            raise ValueError("X must be a 2D array")
        if len(self.X_train_) != len(self.y_train_):
            raise ValueError("X and y must have the same number of rows")
        if self.n_neighbors < 1 or self.n_neighbors > len(self.X_train_):
            raise ValueError("n_neighbors must be between 1 and the training-set size")
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X_train_.shape[1]:
            raise ValueError("X must be 2D and have the same number of features as training data")
        # Chunked distance matrix: ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b.
        train_sq = np.sum(self.X_train_ ** 2, axis=1)[None, :]
        outputs = []
        for start in range(0, len(X), self.batch_size):
            batch = X[start:start + self.batch_size]
            batch_sq = np.sum(batch ** 2, axis=1)[:, None]
            distances_sq = np.maximum(batch_sq + train_sq - 2.0 * batch @ self.X_train_.T, 0.0)
            nearest = np.argpartition(distances_sq, self.n_neighbors - 1, axis=1)[:, :self.n_neighbors]
            neighbor_labels = self.y_train_[nearest]
            positive_rate = neighbor_labels.mean(axis=1)
            outputs.append(np.column_stack([1.0 - positive_rate, positive_rate]))
        return np.vstack(outputs) if outputs else np.empty((0, 2))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
