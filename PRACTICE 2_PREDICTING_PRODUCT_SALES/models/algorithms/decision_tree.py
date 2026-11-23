"""
Thuật toán: Decision Tree Regressor (Cây quyết định hồi quy tự viết bằng NumPy)
Dự án: Practice 2 - Predicting Product Sales (Nhóm 3)
Tách nhánh theo tiêu chí giảm sai số bình phương (MSE) kết hợp chọn mốc phân vị (Quantile)
để chạy nhanh trên tập dữ liệu lớn.
"""
from typing import Optional, Union
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin


class TreeNode:
    """Một nút (nút rẽ nhánh hoặc nút lá) trong cây quyết định."""

    def __init__(
        self,
        feature: Optional[int] = None,        # Chỉ số cột đặc trưng dùng để tách
        threshold: Optional[float] = None,    # Ngưỡng tách (<= sang trái, > sang phải)
        left: Optional["TreeNode"] = None,    # Nhánh con bên trái
        right: Optional["TreeNode"] = None,   # Nhánh con bên phải
        value: Optional[float] = None         # Giá trị dự đoán tại nút (trung bình y)
    ):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    @property
    def is_leaf(self) -> bool:
        """Kiểm tra nút hiện tại có phải nút lá hay không."""
        return self.left is None and self.right is None


class DecisionTreeRegressorScratch(BaseEstimator, RegressorMixin):
    """Cây quyết định hồi quy tự cài đặt bằng NumPy."""

    def __init__(
        self,
        max_depth: int = 6,                                    # Độ sâu tối đa của cây (chống học vẹt)
        min_samples_split: int = 10,                           # Số mẫu ít nhất để tách tiếp một nút
        min_samples_leaf: int = 5,                             # Số mẫu ít nhất ở mỗi nút lá
        max_features: Optional[Union[int, float, str]] = None, # Số đặc trưng xét ngẫu nhiên ở mỗi nút
        n_quantiles: int = 20,                                 # Số mốc phân vị ứng viên để tìm ngưỡng chia
        random_state: int = 42                                 # Hạt giống ngẫu nhiên để tái lập kết quả
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_quantiles = n_quantiles
        self.random_state = random_state

    def _to_dense(self, X) -> np.ndarray:
        """Đưa dữ liệu đầu vào về mảng NumPy 2 chiều kiểu float64."""
        X_mat = X.toarray().astype(np.float64) if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
        return X_mat.reshape(1, -1) if X_mat.ndim == 1 else X_mat

    def fit(self, X, y):
        """Xây dựng cây quyết định từ tập huấn luyện."""
        X_mat = self._to_dense(X)
        y_vec = np.asarray(y, dtype=np.float64).ravel()
        _, n_features = X_mat.shape

        self.n_features_in_ = n_features
        self.feature_importances_ = np.zeros(n_features, dtype=np.float64) # Độ quan trọng từng đặc trưng
        self.rng_ = np.random.RandomState(int(self.random_state))          # Bộ sinh số ngẫu nhiên riêng

        # Bắt đầu mọc cây đệ quy từ nút gốc (độ sâu = 0)
        self.root_ = self._build_tree(X_mat, y_vec, depth=0)

        # Chuẩn hóa độ quan trọng đặc trưng về tổng bằng 1.0
        total_imp = np.sum(self.feature_importances_)
        if total_imp > 0:
            self.feature_importances_ /= total_imp

        return self

    def _get_feature_indices(self, total_features: int) -> np.ndarray:
        """Chọn danh sách cột đặc trưng ứng viên tại mỗi nút (dùng khi tạo rừng ngẫu nhiên)."""
        if self.max_features is None:
            return np.arange(total_features)
        if self.max_features == "sqrt":
            k = max(1, int(np.sqrt(total_features)))
        elif self.max_features == "log2":
            k = max(1, int(np.log2(total_features)))
        elif isinstance(self.max_features, float) and 0 < self.max_features <= 1.0:
            k = max(1, int(self.max_features * total_features))
        elif isinstance(self.max_features, (int, np.integer)):
            k = min(total_features, max(1, int(self.max_features)))
        else:
            return np.arange(total_features)
        return self.rng_.choice(total_features, size=k, replace=False)

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        """Xây cây đệ quy: chọn nhát cắt giảm sai số MSE nhiều nhất."""
        n_samples, n_features = X.shape
        leaf_val = float(np.mean(y)) if n_samples > 0 else 0.0 # Giá trị dự đoán nếu dừng thành lá

        # Dừng mọc cây khi chạm độ sâu tối đa, quá ít mẫu, hoặc toàn bộ nhãn đã giống hệt nhau
        if (
            depth >= int(self.max_depth)
            or n_samples < int(self.min_samples_split)
            or np.all(y == y[0])
        ):
            return TreeNode(value=leaf_val)

        feat_indices = self._get_feature_indices(n_features)
        sum_total = float(np.sum(y))                           # Tổng y của nút cha
        node_score = (sum_total ** 2) / n_samples              # Điểm gốc của nút cha trước khi tách

        best_score = -1e18                                     # Điểm tách tốt nhất tìm được
        best_feat = None                                       # Cột tách tốt nhất
        best_thresh = None                                     # Ngưỡng tách tốt nhất
        min_leaf = int(self.min_samples_leaf)
        n_q = int(self.n_quantiles)

        for feat in feat_indices:
            col = X[:, feat]
            unique_vals = np.unique(col)
            if len(unique_vals) <= 1:                          # Cột chỉ có 1 giá trị thì không tách được
                continue

            # Chọn các mốc ngưỡng ứng viên (bỏ giá trị lớn nhất vì luôn đẩy hết mẫu sang trái)
            if len(unique_vals) <= n_q:
                candidates = unique_vals[:-1]
            else:
                qs = np.linspace(0.05, 0.95, n_q)
                candidates = np.unique(np.quantile(col, qs))

            for t in candidates:
                mask_left = col <= t
                n_l = int(np.count_nonzero(mask_left))         # Số mẫu rơi sang nhánh trái
                n_r = n_samples - n_l                          # Số mẫu rơi sang nhánh phải

                if n_l < min_leaf or n_r < min_leaf:           # Bỏ qua nếu nhánh con quá ít mẫu
                    continue

                sum_l = float(np.sum(y[mask_left]))
                sum_r = sum_total - sum_l
                # Điểm số càng lớn tương đương tổng sai số bình phương (MSE) của 2 nhánh con càng nhỏ
                score = (sum_l ** 2 / n_l) + (sum_r ** 2 / n_r)

                if score > best_score:
                    best_score = score
                    best_feat = feat
                    best_thresh = t

        # Nếu không có nhát cắt nào hợp lệ thì biến thành nút lá
        if best_feat is None:
            return TreeNode(value=leaf_val)

        # Cộng dồn mức giảm sai số vào độ quan trọng của đặc trưng vừa chọn
        reduction = best_score - node_score
        if reduction > 0:
            self.feature_importances_[best_feat] += reduction

        # Đệ quy xây tiếp nhánh trái và nhánh phải
        left_mask = X[:, best_feat] <= best_thresh
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)

        return TreeNode(
            feature=best_feat,
            threshold=best_thresh,
            left=left_child,
            right=right_child,
            value=leaf_val
        )

    def _predict_row(self, x: np.ndarray, node: TreeNode) -> float:
        """Cho một mẫu đi từ gốc theo điều kiện trái/phải cho đến khi chạm nút lá."""
        curr = node
        while not curr.is_leaf:
            curr = curr.left if x[curr.feature] <= curr.threshold else curr.right
        return curr.value

    def predict(self, X) -> np.ndarray:
        """Dự đoán giá trị mục tiêu cho toàn bộ bảng đầu vào X."""
        X_mat = self._to_dense(X)
        return np.array([self._predict_row(x, self.root_) for x in X_mat], dtype=np.float64)
