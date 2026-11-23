"""
Thuật toán: Linear Regression (Hồi quy tuyến tính tự viết bằng NumPy)
Dự án: Practice 2 - Predicting Product Sales (Nhóm 3)
Kế thừa BaseEstimator (có sẵn get_params/set_params) và RegressorMixin (có sẵn score R2)
để tương thích với Pipeline và GridSearchCV của scikit-learn.
"""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin


class LinearRegressionScratch(BaseEstimator, RegressorMixin):
    """Hồi quy tuyến tính giải bằng công thức nghiệm đóng kèm phạt L2 (Ridge)."""

    def __init__(
        self,
        l2: float = 1e-4,          # Hệ số phạt L2 giúp ma trận ổn định, tránh suy biến
        fit_intercept: bool = True # Có học hệ số chặn (giá trị nền) hay không
    ):
        self.l2 = l2
        self.fit_intercept = fit_intercept

    def _to_dense(self, X) -> np.ndarray:
        """Đưa dữ liệu đầu vào về mảng NumPy 2 chiều kiểu float64."""
        X_mat = X.toarray().astype(np.float64) if sparse.issparse(X) else np.asarray(X, dtype=np.float64)
        return X_mat.reshape(1, -1) if X_mat.ndim == 1 else X_mat

    def fit(self, X, y):
        """Học bộ trọng số (coef_) và hệ số chặn (intercept_) từ tập huấn luyện."""
        X_mat = self._to_dense(X)                           # Ma trận đặc trưng đầu vào
        y_vec = np.asarray(y, dtype=np.float64).ravel()     # Vector giá trị mục tiêu
        n_samples, n_features = X_mat.shape                 # Số mẫu và số đặc trưng
        l2_val = float(self.l2)

        if self.fit_intercept:
            # Ghép thêm cột toàn số 1 vào đầu ma trận để học hệ số chặn
            X_b = np.hstack([np.ones((n_samples, 1), dtype=np.float64), X_mat])
            reg_matrix = l2_val * np.eye(n_features + 1, dtype=np.float64)
            reg_matrix[0, 0] = 0.0                          # Không áp phạt L2 lên hệ số chặn
        else:
            X_b = X_mat
            reg_matrix = l2_val * np.eye(n_features, dtype=np.float64)

        # Giải phương trình nghiệm đóng: (X^T X + l2 * I) * theta = X^T y
        XtX = X_b.T @ X_b + reg_matrix
        Xty = X_b.T @ y_vec
        try:
            theta = np.linalg.solve(XtX, Xty)               # Nghiệm bộ tham số tối ưu
        except np.linalg.LinAlgError:
            theta = np.linalg.lstsq(XtX, Xty, rcond=None)[0]

        if self.fit_intercept:
            self.intercept_ = float(theta[0])               # Hệ số chặn đã học
            self.coef_ = theta[1:]                          # Trọng số từng đặc trưng
        else:
            self.intercept_ = 0.0
            self.coef_ = theta

        return self

    def predict(self, X) -> np.ndarray:
        """Dự đoán giá trị mục tiêu theo công thức: y_hat = X @ coef_ + intercept_."""
        X_mat = self._to_dense(X)
        return X_mat @ self.coef_ + self.intercept_
