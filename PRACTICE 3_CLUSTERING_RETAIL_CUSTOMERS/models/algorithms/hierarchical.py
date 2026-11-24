"""
Thuật toán: Hierarchical Agglomerative Clustering (tự cài đặt bằng NumPy)
Dự án: Practice 3 — Phân cụm khách hàng bán lẻ (Nhóm 3)
Kế thừa BaseEstimator, ClusterMixin (có sẵn get_params, set_params, fit_predict).
Xuất ma trận liên kết linkage_matrix_ tương thích scipy.cluster.hierarchy.dendrogram.
Lý thuyết chi tiết: docs/description/algorithms/hierarchical_clustering.md
"""

from typing import Optional, Dict, Any, Union, List
import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin


class HierarchicalClustering(BaseEstimator, ClusterMixin):
    """Thuật toán gom cụm phân cấp từ dưới lên (Agglomerative) tự cài đặt bằng NumPy."""

    def __init__(
        self,
        n_clusters: int = 5,      # Số cụm K cần cắt ra từ cây phân cấp
        linkage: str = "ward",    # Cách đo khoảng cách gộp cụm ('ward', 'complete', 'average')
    ):
        self.n_clusters = n_clusters
        self.linkage = linkage

    def _compute_cluster_distance(
        self,
        c1: Dict[str, Any],
        c2: Dict[str, Any],
        point_dist: np.ndarray,
    ) -> float:
        """Tính khoảng cách giữa 2 cụm theo tiêu chí linkage đã chọn."""
        if self.linkage == "ward":
            # Khoảng cách Ward: tăng phương sai nội cụm ít nhất khi gộp 2 cụm
            n1, n2 = c1["size"], c2["size"]
            center_dist = float(np.sqrt(np.sum((c1["centroid"] - c2["centroid"]) ** 2)))
            return float(np.sqrt(2.0 * n1 * n2 / (n1 + n2)) * center_dist)

        if self.linkage == "complete":
            # Liên kết đầy đủ: khoảng cách lớn nhất giữa 2 điểm bất kỳ thuộc 2 cụm
            return float(np.max(point_dist[np.ix_(c1["members"], c2["members"])]))

        if self.linkage == "average":
            # Liên kết trung bình: trung bình khoảng cách giữa mọi cặp điểm thuộc 2 cụm
            return float(np.mean(point_dist[np.ix_(c1["members"], c2["members"])]))

        raise ValueError(f"Tiêu chí linkage '{self.linkage}' không hỗ trợ (chỉ dùng 'ward', 'complete', 'average').")

    def fit(self, X: Union[np.ndarray, Any], y: Optional[Any] = None) -> "HierarchicalClustering":
        """Gộp dần từ N cụm đơn lẻ thành cây phân cấp và lấy nhãn ở lát cắt n_clusters."""
        X_arr = np.asarray(X, dtype=np.float64)
        n_samples, n_features = X_arr.shape

        if self.n_clusters < 1 or self.n_clusters > n_samples:
            raise ValueError(f"n_clusters={self.n_clusters} không hợp lệ với {n_samples} mẫu.")

        self.n_features_in_ = n_features
        self.n_clusters_ = self.n_clusters

        # 1. Ma trận khoảng cách Euclidean giữa từng cặp điểm (N x N)
        diff = X_arr[:, np.newaxis, :] - X_arr[np.newaxis, :, :]
        point_dist = np.sqrt(np.sum(diff ** 2, axis=2))

        # 2. Ban đầu mỗi điểm dữ liệu là 1 cụm riêng có mã từ 0 đến N-1
        active: Dict[int, Dict[str, Any]] = {
            i: {"members": [i], "size": 1, "centroid": X_arr[i].copy()}
            for i in range(n_samples)
        }

        linkage_rows: List[List[float]] = []  # Lưu từng bước gộp [c1, c2, dist, size] cho Dendrogram
        labels_snapshot = np.arange(n_samples, dtype=np.int64) if self.n_clusters == n_samples else None

        # 3. Thực hiện đúng N - 1 bước gộp cặp cụm gần nhau nhất
        next_id = n_samples  # Mã cụm mới tạo ra bắt đầu từ N theo quy ước SciPy
        for _ in range(n_samples - 1):
            keys = list(active.keys())
            num_active = len(keys)

            # Chụp lại nhãn phân cụm đúng thời điểm còn đúng K cụm đang hoạt động
            if num_active == self.n_clusters and labels_snapshot is None:
                lbls = np.zeros(n_samples, dtype=np.int64)
                for cluster_idx, cid in enumerate(keys):
                    for member_idx in active[cid]["members"]:
                        lbls[member_idx] = cluster_idx
                labels_snapshot = lbls

            # Quét mọi cặp cụm đang hoạt động để tìm cặp gần nhất
            min_dist = float("inf")
            best_pair = (-1, -1)
            for i in range(num_active):
                c1_id = keys[i]
                c1_info = active[c1_id]
                for j in range(i + 1, num_active):
                    c2_id = keys[j]
                    dist = self._compute_cluster_distance(c1_info, active[c2_id], point_dist)
                    if dist < min_dist:
                        min_dist = dist
                        best_pair = (c1_id, c2_id)

            # Gộp 2 cụm gần nhất (u, v) thành cụm mới có mã next_id
            u_id, v_id = best_pair
            u_info, v_info = active[u_id], active[v_id]
            new_members = u_info["members"] + v_info["members"]
            new_size = u_info["size"] + v_info["size"]
            new_centroid = (u_info["size"] * u_info["centroid"] + v_info["size"] * v_info["centroid"]) / new_size

            # Ghi dòng [id_nhỏ, id_lớn, khoảng_cách, kích_thước] chuẩn SciPy Dendrogram
            c_low, c_high = (u_id, v_id) if u_id < v_id else (v_id, u_id)
            linkage_rows.append([float(c_low), float(c_high), float(min_dist), float(new_size)])

            del active[u_id]
            del active[v_id]
            active[next_id] = {"members": new_members, "size": new_size, "centroid": new_centroid}
            next_id += 1

        self.labels_ = labels_snapshot if labels_snapshot is not None else np.zeros(n_samples, dtype=np.int64)
        self.linkage_matrix_ = np.array(linkage_rows, dtype=np.float64)
        self.children_ = self.linkage_matrix_[:, :2].astype(np.int64)
        self.distances_ = self.linkage_matrix_[:, 2].astype(np.float64)
        return self
