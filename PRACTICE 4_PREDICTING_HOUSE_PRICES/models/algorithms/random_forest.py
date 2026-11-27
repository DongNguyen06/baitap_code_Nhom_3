"""
Thuật toán: Random Forest Regressor (Tự cài đặt bằng NumPy với Bagging & Chọn ngẫu nhiên đặc trưng)
Dự án: Practice 4: Predicting House Prices — Nhóm 3
Kế thừa: BaseEstimator, RegressorMixin (dùng sẵn get_params, set_params, score R2 của scikit-learn).
Đặc tả chi tiết: docs/description/algorithms/random_forest_regressor.md
"""
from typing import List, Union
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from .decision_tree import DecisionTreeRegressorScratch


class RandomForestRegressorScratch(BaseEstimator, RegressorMixin):
    """Rừng ngẫu nhiên hồi quy kết hợp nhiều cây quyết định độc lập để giảm phương sai."""

    def __init__(
        self,
        n_estimators: int = 50,
        max_depth: int = 6,
        min_samples_split: int = 10,
        min_samples_leaf: int = 5,
        max_features: Union[str, float, int] = "sqrt",
        bootstrap: bool = True,
        n_quantiles: int = 15,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators            # Số cây trong rừng
        self.max_depth = max_depth                  # Độ sâu tối đa mỗi cây
        self.min_samples_split = min_samples_split  # Số mẫu tối thiểu để tách nút
        self.min_samples_leaf = min_samples_leaf    # Số mẫu tối thiểu ở nút lá
        self.max_features = max_features            # Số đặc trưng ngẫu nhiên tại mỗi nút
        self.bootstrap = bootstrap                  # Lấy mẫu có hoàn lại (Bagging)
        self.n_quantiles = n_quantiles              # Số ngưỡng phân vị mỗi cột
        self.random_state = random_state            # Hạt giống cố định kết quả

    def _to_array(self, X) -> np.ndarray:
        """Ép đầu vào thành ma trận 2 chiều kiểu float64."""
        X_mat = np.asarray(X, dtype=np.float64)
        if X_mat.ndim == 1:
            X_mat = X_mat.reshape(1, -1)
        return X_mat

    def fit(self, X, y):
        """Huấn luyện n_estimators cây quyết định độc lập và tổng hợp độ quan trọng đặc trưng."""
        X_mat = self._to_array(X)
        y_vec = np.asarray(y, dtype=np.float64).ravel()
        n_samples, n_features = X_mat.shape

        self.n_features_in_ = n_features
        self.trees_: List[DecisionTreeRegressorScratch] = []
        self.rng_ = np.random.RandomState(int(self.random_state))
        importances_sum = np.zeros(n_features, dtype=np.float64)

        for _ in range(int(self.n_estimators)):
            # Cấp hạt giống riêng cho từng cây để các cây chọn tập đặc trưng khác nhau
            tree_seed = int(self.rng_.randint(0, 1_000_000))

            if self.bootstrap:
                # Lấy mẫu có hoàn lại kích thước N (xấp xỉ 63.2% mẫu gốc vào mỗi cây)
                boot_idx = self.rng_.choice(n_samples, size=n_samples, replace=True)
                X_b, y_b = X_mat[boot_idx], y_vec[boot_idx]
            else:
                X_b, y_b = X_mat, y_vec

            tree = DecisionTreeRegressorScratch(
                max_depth=int(self.max_depth),
                min_samples_split=int(self.min_samples_split),
                min_samples_leaf=int(self.min_samples_leaf),
                max_features=self.max_features,
                n_quantiles=int(self.n_quantiles),
                random_state=tree_seed,
            )
            tree.fit(X_b, y_b)
            self.trees_.append(tree)
            importances_sum += tree.feature_importances_

        # Chuẩn hóa trung bình độ quan trọng đặc trưng trên toàn bộ rừng cây
        tot = np.sum(importances_sum)
        if tot > 0:
            self.feature_importances_ = importances_sum / tot
        else:
            self.feature_importances_ = np.ones(n_features, dtype=np.float64) / n_features

        return self

    def predict(self, X) -> np.ndarray:
        """Dự đoán giá nhà bằng trung bình cộng kết quả của tất cả các cây."""
        X_mat = self._to_array(X)
        if not hasattr(self, "trees_") or len(self.trees_) == 0:
            raise ValueError("Mô hình chưa được huấn luyện (chưa gọi fit).")

        all_preds = np.array([tree.predict(X_mat) for tree in self.trees_])
        return np.mean(all_preds, axis=0)
