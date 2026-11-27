"""
Thuật toán: Decision Tree Regressor (Tự cài đặt bằng NumPy theo tiêu chí giảm phương sai MSE)
Dự án: Practice 4: Predicting House Prices — Nhóm 3
Kế thừa: BaseEstimator, RegressorMixin (dùng sẵn get_params, set_params, score R2 của scikit-learn).
Đặc tả chi tiết: docs/description/algorithms/decision_tree_regressor.md
"""
from typing import Optional, Union
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class TreeNode:
    """Một nút trong cây quyết định hồi quy (nút chia nhánh hoặc nút lá)."""

    def __init__(
        self,
        feature: Optional[int] = None,
        threshold: Optional[float] = None,
        left: Optional["TreeNode"] = None,
        right: Optional["TreeNode"] = None,
        value: Optional[float] = None,
    ):
        self.feature = feature      # Chỉ số cột dùng để tách nhánh
        self.threshold = threshold  # Ngưỡng cắt: <= threshold sang trái, > sang phải
        self.left = left
        self.right = right
        self.value = value          # Giá trị dự đoán trung bình tại nút

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


class DecisionTreeRegressorScratch(BaseEstimator, RegressorMixin):
    """Cây quyết định hồi quy tìm nhát cắt theo phân vị giúp giảm MSE lớn nhất."""

    def __init__(
        self,
        max_depth: int = 6,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        max_features: Optional[Union[int, float, str]] = None,
        n_quantiles: int = 20,
        random_state: int = 42,
    ):
        self.max_depth = max_depth                  # Độ sâu tối đa của cây
        self.min_samples_split = min_samples_split  # Số mẫu tối thiểu để tách nút
        self.min_samples_leaf = min_samples_leaf    # Số mẫu tối thiểu ở mỗi lá
        self.max_features = max_features            # Số đặc trưng xét tại mỗi nút
        self.n_quantiles = n_quantiles              # Số ngưỡng phân vị thử trên mỗi cột
        self.random_state = random_state            # Hạt giống cố định kết quả

    def _to_array(self, X) -> np.ndarray:
        """Ép đầu vào thành ma trận 2 chiều kiểu float64."""
        X_mat = np.asarray(X, dtype=np.float64)
        if X_mat.ndim == 1:
            X_mat = X_mat.reshape(1, -1)
        return X_mat

    def fit(self, X, y):
        """Xây cây quyết định hồi quy đệ quy từ nút gốc."""
        X_mat = self._to_array(X)
        y_vec = np.asarray(y, dtype=np.float64).ravel()
        _, n_features = X_mat.shape

        self.n_features_in_ = n_features
        self.feature_importances_ = np.zeros(n_features, dtype=np.float64)
        self.rng_ = np.random.RandomState(int(self.random_state))

        self.root_ = self._build_tree(X_mat, y_vec, depth=0)

        # Chuẩn hóa tổng mức độ quan trọng của các đặc trưng về 1.0
        total_imp = np.sum(self.feature_importances_)
        if total_imp > 0:
            self.feature_importances_ /= total_imp

        return self

    def _get_feature_indices(self, total_features: int) -> np.ndarray:
        """Chọn danh sách chỉ số đặc trưng ứng viên tại nút hiện tại."""
        if self.max_features is None:
            return np.arange(total_features)
        if self.max_features == "sqrt":
            k = max(1, int(np.sqrt(total_features)))
            return self.rng_.choice(total_features, size=k, replace=False)
        if self.max_features == "log2":
            k = max(1, int(np.log2(total_features)))
            return self.rng_.choice(total_features, size=k, replace=False)
        if isinstance(self.max_features, float) and 0 < self.max_features <= 1.0:
            k = max(1, int(self.max_features * total_features))
            return self.rng_.choice(total_features, size=k, replace=False)
        if isinstance(self.max_features, (int, np.integer)):
            k = min(total_features, max(1, int(self.max_features)))
            return self.rng_.choice(total_features, size=k, replace=False)
        return np.arange(total_features)

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> TreeNode:
        """Tách đệ quy tập mẫu thành nhánh trái/phải cho đến khi đạt điều kiện dừng."""
        n_samples, n_features = X.shape
        leaf_val = float(np.mean(y)) if n_samples > 0 else 0.0

        # Dừng tạo lá nếu chạm độ sâu tối đa, quá ít mẫu hoặc tất cả giá trị y đã giống nhau
        if (
            depth >= int(self.max_depth)
            or n_samples < int(self.min_samples_split)
            or np.all(y == y[0])
        ):
            return TreeNode(value=leaf_val)

        feat_indices = self._get_feature_indices(n_features)
        sum_total = float(np.sum(y))
        # Tối đa hóa (sum_L^2 / n_L + sum_R^2 / n_R) tương đương giảm tổng bình phương sai số SSE
        node_score = (sum_total ** 2) / n_samples

        best_score = -1e18
        best_feat = None
        best_thresh = None
        min_leaf = int(self.min_samples_leaf)
        n_q = int(self.n_quantiles)

        for feat in feat_indices:
            col = X[:, feat]
            uniq = np.unique(col)
            if len(uniq) <= n_q:
                candidates = uniq
            else:
                # Lấy các mốc phân vị để duyệt nhanh mà vẫn phủ đều miền dữ liệu
                qs = np.linspace(0.05, 0.95, n_q)
                candidates = np.unique(np.quantile(col, qs))

            for t in candidates:
                mask_left = col <= t
                n_l = int(np.count_nonzero(mask_left))
                n_r = n_samples - n_l
                if n_l < min_leaf or n_r < min_leaf:
                    continue

                sum_l = float(np.sum(y[mask_left]))
                sum_r = sum_total - sum_l
                score = (sum_l ** 2 / n_l) + (sum_r ** 2 / n_r)

                if score > best_score:
                    best_score = score
                    best_feat = feat
                    best_thresh = float(t)

        # Không tìm được nhát cắt hợp lệ -> kết thúc thành nút lá
        if best_feat is None:
            return TreeNode(value=leaf_val)

        # Cộng dồn mức giảm sai số SSE làm độ quan trọng của đặc trưng được chọn
        reduction = best_score - node_score
        if reduction > 0:
            self.feature_importances_[best_feat] += reduction

        left_mask = X[:, best_feat] <= best_thresh
        left_child = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)

        return TreeNode(
            feature=best_feat,
            threshold=best_thresh,
            left=left_child,
            right=right_child,
            value=leaf_val,
        )

    def _predict_row(self, x: np.ndarray, node: TreeNode) -> float:
        """Đưa một mẫu nhà đi từ nút gốc xuống nút lá theo chuỗi điều kiện cắt."""
        curr = node
        while not curr.is_leaf:
            if x[curr.feature] <= curr.threshold:
                curr = curr.left
            else:
                curr = curr.right
        return curr.value

    def predict(self, X) -> np.ndarray:
        """Dự đoán giá nhà cho toàn bộ các dòng trong ma trận X."""
        X_mat = self._to_array(X)
        return np.array([self._predict_row(x, self.root_) for x in X_mat], dtype=np.float64)
