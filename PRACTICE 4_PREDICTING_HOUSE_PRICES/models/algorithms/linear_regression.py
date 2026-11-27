"""
Thuật toán: Linear Regression (Tự cài đặt bằng NumPy với nghiệm đóng Normal Equation & điều chuẩn Ridge L2)
Dự án: Practice 4: Predicting House Prices — Nhóm 3
Kế thừa: BaseEstimator, RegressorMixin (dùng sẵn get_params, set_params, score R2 của scikit-learn).
Đặc tả chi tiết: docs/description/algorithms/linear_regression.md
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class LinearRegressionScratch(BaseEstimator, RegressorMixin):
    """Hồi quy tuyến tính giải bằng nghiệm đóng Normal Equation có phạt Ridge L2."""

    def __init__(self, l2: float = 1e-4):
        # Hệ số điều chuẩn Ridge L2 giúp ma trận luôn khả nghịch và giảm quá khớp
        self.l2 = l2

    def _to_array(self, X) -> np.ndarray:
        """Ép đầu vào thành ma trận 2 chiều kiểu float64."""
        X_mat = np.asarray(X, dtype=np.float64)
        if X_mat.ndim == 1:
            X_mat = X_mat.reshape(1, -1)
        return X_mat

    def fit(self, X, y):
        """Học hệ số chặn (intercept_) và vector trọng số (coef_) từ tập huấn luyện."""
        X_mat = self._to_array(X)
        y_vec = np.asarray(y, dtype=np.float64).ravel()
        n_samples, n_features = X_mat.shape

        # Ghép cột toàn số 1 vào đầu để tính đồng thời hệ số chặn b và trọng số w
        ones = np.ones((n_samples, 1), dtype=np.float64)
        X_b = np.hstack([ones, X_mat])

        # Ma trận phạt L2 (đặt phần tử [0, 0] = 0 để không phạt hệ số chặn b)
        reg_matrix = float(self.l2) * np.eye(n_features + 1, dtype=np.float64)
        reg_matrix[0, 0] = 0.0

        # Giải hệ phương trình chuẩn: (X^T X + l2 * I') * theta = X^T y
        XtX = X_b.T @ X_b + reg_matrix
        Xty = X_b.T @ y_vec
        try:
            theta = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            # Dự phòng bằng nghiệm bình phương tối thiểu nếu ma trận suy biến
            theta = np.linalg.lstsq(XtX, Xty, rcond=None)[0]

        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:]
        self.n_features_in_ = n_features
        return self

    def predict(self, X) -> np.ndarray:
        """Dự đoán giá nhà y_hat = X @ w + b."""
        X_mat = self._to_array(X)
        return X_mat @ self.coef_ + self.intercept_
