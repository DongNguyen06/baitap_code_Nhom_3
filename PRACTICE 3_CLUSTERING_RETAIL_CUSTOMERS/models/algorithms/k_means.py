"""
Thuật toán: K-Means Clustering (tự cài đặt bằng NumPy)
Dự án: Practice 3 — Phân cụm khách hàng bán lẻ (Nhóm 3)
Kế thừa BaseEstimator, ClusterMixin (có sẵn get_params, set_params, fit_predict).
Lý thuyết chi tiết: docs/description/algorithms/k_means_clustering.md
"""

from typing import Optional, Any, Union
import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin


class KMeansClustering(BaseEstimator, ClusterMixin):
    """Thuật toán gom cụm K-Means tự cài đặt bằng NumPy."""

    def __init__(
        self,
        n_clusters: int = 5,          # Số lượng cụm K cần chia
        init: str = "k-means++",      # Cách chọn tâm ban đầu ('k-means++' hoặc 'random')
        n_init: int = 10,             # Số lần chạy khởi tạo lại để chọn kết quả WCSS nhỏ nhất
        max_iter: int = 300,          # Số vòng lặp cập nhật tâm tối đa mỗi lần chạy
        tol: float = 1e-4,            # Ngưỡng dịch chuyển tâm để coi là đã hội tụ và dừng sớm
        random_state: Optional[int] = 42,  # Hạt giống ngẫu nhiên giúp tái lặp kết quả
    ):
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _init_centroids(self, X: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
        """Khởi tạo K tâm cụm ban đầu bằng k-means++ hoặc chọn ngẫu nhiên."""
        n_samples, n_features = X.shape

        if self.init == "random":
            # Chọn ngẫu nhiên không lặp K điểm có sẵn làm tâm ban đầu
            chosen = rng.choice(n_samples, size=self.n_clusters, replace=False)
            return X[chosen].copy()

        if self.init == "k-means++":
            centroids = np.empty((self.n_clusters, n_features), dtype=np.float64)
            centroids[0] = X[rng.randint(0, n_samples)]  # Tâm đầu tiên chọn ngẫu nhiên

            # Các tâm sau ưu tiên điểm nằm xa các tâm đã chọn (xác suất tỷ lệ D(x)^2)
            for c_idx in range(1, self.n_clusters):
                dist_sq = self._compute_distances(X, centroids[:c_idx])
                min_sq_dists = np.min(dist_sq, axis=1)  # Khoảng cách^2 tới tâm gần nhất
                total = float(np.sum(min_sq_dists))
                if total > 0.0:
                    next_idx = rng.choice(n_samples, p=min_sq_dists / total)
                else:
                    next_idx = rng.randint(0, n_samples)
                centroids[c_idx] = X[next_idx]
            return centroids

        raise ValueError(f"Cách khởi tạo '{self.init}' không hợp lệ (chỉ dùng 'k-means++' hoặc 'random').")

    @staticmethod
    def _compute_distances(X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """Tính bình phương khoảng cách Euclidean ||x - mu||^2 từ mọi điểm tới từng tâm."""
        return np.sum((X[:, np.newaxis, :] - centers[np.newaxis, :, :]) ** 2, axis=2)

    def _fit_single(self, X: np.ndarray, rng: np.random.RandomState):
        """Chạy 1 lượt K-Means từ bước khởi tạo tới khi tâm hội tụ."""
        n_samples = X.shape[0]
        centroids = self._init_centroids(X, rng)          # Tọa độ K tâm cụm hiện tại
        labels = np.zeros(n_samples, dtype=np.int64)      # Nhãn cụm của từng khách hàng
        n_iter = 0

        for iteration in range(1, self.max_iter + 1):
            n_iter = iteration

            # Bước 1 (Gán cụm): mỗi điểm về với tâm có khoảng cách nhỏ nhất
            dist_sq = self._compute_distances(X, centroids)
            new_labels = np.argmin(dist_sq, axis=1)

            # Bước 2 (Cập nhật tâm): tính trung bình tọa độ các điểm thuộc từng cụm
            new_centroids = np.zeros_like(centroids)
            for k in range(self.n_clusters):
                members = X[new_labels == k]
                if len(members) > 0:
                    new_centroids[k] = np.mean(members, axis=0)
                else:
                    # Nếu cụm bị rỗng, đặt lại tâm tại điểm đang xa tâm của nó nhất
                    new_centroids[k] = X[int(np.argmax(np.min(dist_sq, axis=1)))]

            # Bước 3 (Kiểm tra hội tụ): tổng độ dịch chuyển của cả K tâm cụm
            shift = float(np.sum(np.sqrt(np.sum((new_centroids - centroids) ** 2, axis=1))))
            centroids = new_centroids
            labels = new_labels
            if shift < self.tol:
                break

        # Tính tổng bình phương khoảng cách nội cụm WCSS (Inertia)
        final_dist_sq = self._compute_distances(X, centroids)
        inertia = float(np.sum(np.min(final_dist_sq, axis=1)))
        return centroids, labels, inertia, n_iter

    def fit(self, X: Union[np.ndarray, Any], y: Optional[Any] = None) -> "KMeansClustering":
        """Huấn luyện K-Means với n_init lần khởi tạo và giữ lại kết quả WCSS nhỏ nhất."""
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X_arr.shape

        if self.n_clusters < 1 or self.n_clusters > n_samples:
            raise ValueError(f"n_clusters={self.n_clusters} không hợp lệ với {n_samples} mẫu.")
        if self.n_init < 1:
            raise ValueError(f"n_init={self.n_init} phải >= 1.")

        self.n_features_in_ = n_features
        rng = np.random.RandomState(self.random_state)

        best_inertia = float("inf")  # Lưu mức WCSS nhỏ nhất qua các lần thử
        best_result = None

        for _ in range(self.n_init):
            centroids, labels, inertia, n_iter = self._fit_single(X_arr, rng)
            if inertia < best_inertia:
                best_inertia = inertia
                best_result = (centroids, labels, inertia, n_iter)

        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best_result
        return self

    def predict(self, X: Union[np.ndarray, Any]) -> np.ndarray:
        """Gán nhãn cụm cho khách hàng mới dựa vào tâm cụm gần nhất."""
        if not hasattr(self, "cluster_centers_"):
            raise ValueError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")
        X_arr = np.asarray(X, dtype=np.float64)
        return np.argmin(self._compute_distances(X_arr, self.cluster_centers_), axis=1)
