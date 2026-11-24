"""
Thuật toán: DBSCAN Clustering (tự cài đặt bằng NumPy)
Dự án: Practice 3 — Phân cụm khách hàng bán lẻ (Nhóm 3)
Kế thừa BaseEstimator, ClusterMixin (có sẵn get_params, set_params, fit_predict).
Lý thuyết chi tiết: docs/description/algorithms/dbscan_clustering.md
"""

from collections import deque
from typing import Optional, Any, Union, List
import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin


class DBSCANClustering(BaseEstimator, ClusterMixin):
    """Thuật toán gom cụm theo mật độ DBSCAN tự cài đặt bằng NumPy (dùng khoảng cách Euclidean)."""

    def __init__(
        self,
        eps: float = 0.5,         # Bán kính vùng lân cận để xét mật độ quanh mỗi điểm
        min_samples: int = 5,     # Số điểm tối thiểu trong bán kính eps để trở thành điểm lõi
    ):
        self.eps = eps
        self.min_samples = min_samples

    @staticmethod
    def _pairwise_euclidean(X: np.ndarray) -> np.ndarray:
        """Tính ma trận khoảng cách Euclidean giữa mọi cặp điểm dữ liệu (N x N)."""
        diff = X[:, np.newaxis, :] - X[np.newaxis, :, :]
        return np.sqrt(np.sum(diff ** 2, axis=2))

    def fit(self, X: Union[np.ndarray, Any], y: Optional[Any] = None) -> "DBSCANClustering":
        """Tìm các cụm mật độ liên thông qua hàng đợi BFS và gán nhãn -1 cho điểm nhiễu."""
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X_arr.shape
        self.n_features_in_ = n_features

        # 1. Tính khoảng cách giữa mọi cặp điểm và tìm láng giềng trong bán kính eps
        dist_matrix = self._pairwise_euclidean(X_arr)
        neighbors: List[np.ndarray] = [
            np.where(dist_matrix[i] <= self.eps)[0] for i in range(n_samples)
        ]

        # 2. Xác định điểm lõi (Core point): có đủ ít nhất min_samples điểm trong bán kính eps
        is_core = np.array([len(nb) >= self.min_samples for nb in neighbors], dtype=bool)
        self.core_sample_indices_ = np.where(is_core)[0]
        self.components_ = X_arr[self.core_sample_indices_].copy()

        # 3. Lan truyền mở rộng từng cụm mật độ bằng duyệt chiều rộng (BFS)
        labels = np.full(n_samples, -1, dtype=np.int64)  # Mặc định -1 là nhiễu / chưa phân cụm
        cluster_id = 0

        for i in range(n_samples):
            # Chỉ mở cụm mới từ một điểm lõi chưa thuộc cụm nào
            if not is_core[i] or labels[i] != -1:
                continue

            labels[i] = cluster_id
            queue = deque(int(nb) for nb in neighbors[i] if nb != i)  # Hàng đợi mở rộng lân cận

            while queue:
                current = queue.popleft()
                if labels[current] == -1:
                    labels[current] = cluster_id  # Gán điểm biên hoặc điểm lõi mới chạm tới
                    if is_core[current]:
                        # Điểm lõi tiếp tục kéo thêm láng giềng chưa gán nhãn vào cụm
                        for nb in neighbors[current]:
                            if labels[nb] == -1:
                                queue.append(int(nb))

            cluster_id += 1

        self.labels_ = labels
        self.n_clusters_ = cluster_id                    # Tổng số cụm mật độ tìm được
        self.n_noise_ = int(np.sum(labels == -1))        # Tổng số điểm nhiễu (nhãn -1)
        return self
