"""
Thuật toán: Random Forest Regressor (Rừng ngẫu nhiên hồi quy tự viết bằng NumPy)
Dự án: Practice 2 - Predicting Product Sales (Nhóm 3)
Kết hợp nhiều cây quyết định: mỗi cây học trên một tập mẫu bốc lặp (Bootstrap)
và chỉ xét ngẫu nhiên một nhóm đặc trưng ở mỗi nút (Random Subspace), sau đó lấy trung bình dự đoán.
"""
from typing import List, Optional, Union
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin
from .decision_tree import DecisionTreeRegressorScratch


class RandomForestRegressorScratch(BaseEstimator, RegressorMixin):
    """Rừng ngẫu nhiên hồi quy tự cài đặt bằng NumPy."""

    def __init__(
        self,
        n_estimators: int = 20,                                  # Số lượng cây quyết định trong rừng
        max_depth: int = 8,                                      # Độ sâu tối đa của từng cây
        min_samples_split: int = 10,                             # Số mẫu ít nhất để tách tiếp một nút
        min_samples_leaf: int = 5,                               # Số mẫu ít nhất tại mỗi nút lá
        max_features: Optional[Union[str, float, int]] = "sqrt", # Số đặc trưng chọn ngẫu nhiên ở mỗi nút
        bootstrap: bool = True,                                  # Có lấy mẫu lặp lại (Bootstrap) cho từng cây không
        n_quantiles: int = 15,                                   # Số mốc phân vị tìm điểm cắt cho từng cây
        random_state: int = 42                                   # Hạt giống ngẫu nhiên để tái lập kết quả
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.n_quantiles = n_quantiles
        self.random_state = random_state

    def _to_dense(self, X) -> np.ndarray:
        """Đưa dữ liệu đầu vào về mảng NumPy 2 chiều kiểu float64."""
        X_mat = X.toarray().astype(np.float64) if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
        return X_mat.reshape(1, -1) if X_mat.ndim == 1 else X_mat

    def fit(self, X, y):
        """Huấn luyện lần lượt n_estimators cây quyết định độc lập."""
        X_mat = self._to_dense(X)
        y_vec = np.asarray(y, dtype=np.float64).ravel()
        n_samples, n_features = X_mat.shape

        self.n_features_in_ = n_features
        self.trees_: List[DecisionTreeRegressorScratch] = []         # Danh sách các cây đã huấn luyện
        self.rng_ = np.random.RandomState(int(self.random_state))    # Bộ sinh số ngẫu nhiên của cả rừng

        importances_sum = np.zeros(n_features, dtype=np.float64)     # Cộng dồn độ quan trọng đặc trưng từ các cây

        for _ in range(int(self.n_estimators)):
            tree_seed = int(self.rng_.randint(0, 1_000_000))         # Hạt giống riêng để mỗi cây khác nhau

            # Bốc mẫu ngẫu nhiên có hoàn lại (Bootstrap) tạo tập dữ liệu riêng cho từng cây
            if self.bootstrap:
                boot_idx = self.rng_.choice(n_samples, size=n_samples, replace=True)
                X_b, y_b = X_mat[boot_idx], y_vec[boot_idx]
            else:
                X_b, y_b = X_mat, y_vec

            tree = DecisionTreeRegressorScratch(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                n_quantiles=self.n_quantiles,
                random_state=tree_seed
            )
            tree.fit(X_b, y_b)
            self.trees_.append(tree)
            importances_sum += tree.feature_importances_

        # Tính độ quan trọng đặc trưng trung bình của cả rừng (chuẩn hóa về tổng = 1.0)
        tot = np.sum(importances_sum)
        if tot > 0:
            self.feature_importances_ = importances_sum / tot
        else:
            self.feature_importances_ = np.ones(n_features, dtype=np.float64) / n_features

        return self

    def predict(self, X) -> np.ndarray:
        """Dự đoán bằng cách lấy trung bình cộng kết quả của tất cả các cây trong rừng."""
        X_mat = self._to_dense(X)
        if not hasattr(self, "trees_") or len(self.trees_) == 0:
            raise ValueError("Mô hình chưa được huấn luyện (chưa gọi hàm fit)!")

        all_preds = np.array([tree.predict(X_mat) for tree in self.trees_])
        return np.mean(all_preds, axis=0)
