"""
Thuật toán: Multilayer Perceptron Regressor (Mạng Nơ-ron Đa tầng cài đặt bằng PyTorch)
Dự án: Practice 4: Predicting House Prices — Nhóm 3
Kế thừa: BaseEstimator, RegressorMixin (tương thích trực tiếp Pipeline và GridSearchCV của scikit-learn).
Đặc tả chi tiết: docs/description/algorithms/multilayer_perceptron.md
"""
from pathlib import Path
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, RegressorMixin


def build_mlp_network(input_dim: int, hidden_layers: Tuple[int, ...] = (32, 16)) -> nn.Sequential:
    """
    Khởi tạo kiến trúc mạng nơ-ron truyền thẳng PyTorch:
    Input(input_dim) -> [Linear -> ReLU] x len(hidden_layers) -> Linear(1) (tuyến tính).
    """
    layers = []
    in_dim = int(input_dim)
    for units in hidden_layers:
        # Lớp kết nối đầy đủ kèm hàm kích hoạt phi tuyến ReLU
        layers.append(nn.Linear(in_dim, int(units)))
        layers.append(nn.ReLU())
        in_dim = int(units)
    # Lớp đầu ra 1 nơ-ron tuyến tính dự đoán trực tiếp giá trị thực của giá nhà
    layers.append(nn.Linear(in_dim, 1))
    return nn.Sequential(*layers)


class MLPRegressorPyTorch(BaseEstimator, RegressorMixin):
    """Mạng Nơ-ron Đa tầng hồi quy bằng PyTorch (Adam + MSELoss)."""

    def __init__(
        self,
        hidden_layers: Tuple[int, ...] = (32, 16),
        learning_rate: float = 0.001,
        epochs: int = 100,
        batch_size: int = 32,
        weight_decay: float = 0.01,
        random_state: int = 42,
    ):
        self.hidden_layers = hidden_layers  # Số nơ-ron mỗi lớp ẩn (mặc định (32, 16) theo đề bài)
        self.learning_rate = learning_rate  # Tốc độ học của bộ tối ưu Adam
        self.epochs = epochs                # Số vòng lặp huấn luyện trên toàn tập Train
        self.batch_size = batch_size        # Kích thước mỗi mini-batch
        self.weight_decay = weight_decay    # Hệ số phạt L2 chống quá khớp trên trọng số
        self.random_state = random_state    # Hạt giống cố định để tái lập kết quả trên CPU

    def fit(self, X, y, X_val=None, y_val=None):
        """Huấn luyện mạng MLP PyTorch bằng mini-batch Adam tối thiểu hóa MSELoss."""
        seed = int(self.random_state)
        torch.manual_seed(seed)
        np.random.seed(seed)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        n_samples, n_features = X_arr.shape

        self.n_features_in_ = n_features
        self.model_ = build_mlp_network(n_features, tuple(self.hidden_layers))

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(
            self.model_.parameters(),
            lr=float(self.learning_rate),
            weight_decay=float(self.weight_decay),
        )

        X_tensor = torch.from_numpy(X_arr)
        y_tensor = torch.from_numpy(y_arr)
        has_val = X_val is not None and y_val is not None
        if has_val:
            X_val_t = torch.from_numpy(np.asarray(X_val, dtype=np.float32))
            y_val_t = torch.from_numpy(np.asarray(y_val, dtype=np.float32).reshape(-1, 1))

        # Trộn chỉ số mẫu theo hạt giống cố định để mọi lần chạy ra kết quả giống hệt nhau
        gen = torch.Generator()
        gen.manual_seed(seed)
        bs = max(1, int(self.batch_size))

        history = {"loss": [], "mae": []}
        if has_val:
            history["val_loss"] = []
            history["val_mae"] = []

        for _ in range(int(self.epochs)):
            self.model_.train()
            perm = torch.randperm(n_samples, generator=gen)
            for start in range(0, n_samples, bs):
                idx = perm[start : start + bs]
                optimizer.zero_grad()             # Xóa đạo hàm cũ trước khi lan truyền ngược
                preds = self.model_(X_tensor[idx])
                loss = criterion(preds, y_tensor[idx])
                loss.backward()                   # Lan truyền ngược tính gradient
                optimizer.step()                  # Cập nhật trọng số bằng Adam

            # Theo dõi MSE & MAE cuối mỗi epoch ở chế độ eval (không cập nhật trọng số)
            self.model_.eval()
            with torch.no_grad():
                tr_pred = self.model_(X_tensor)
                history["loss"].append(float(criterion(tr_pred, y_tensor).item()))
                history["mae"].append(float(torch.mean(torch.abs(tr_pred - y_tensor)).item()))
                if has_val:
                    va_pred = self.model_(X_val_t)
                    history["val_loss"].append(float(criterion(va_pred, y_val_t).item()))
                    history["val_mae"].append(float(torch.mean(torch.abs(va_pred - y_val_t)).item()))

        self.history_ = history
        return self

    def predict(self, X) -> np.ndarray:
        """Dự đoán giá nhà liên tục (mảng 1 chiều float64)."""
        if not hasattr(self, "model_"):
            raise ValueError("Mô hình MLP PyTorch chưa được huấn luyện (chưa gọi fit).")
        X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.model_.eval()
        with torch.no_grad():
            preds = self.model_(X_tensor).cpu().numpy().ravel()
        return preds.astype(np.float64)

    def count_params(self) -> int:
        """Đếm tổng số trọng số và độ lệch huấn luyện được trong mạng."""
        if not hasattr(self, "model_"):
            return 0
        return int(sum(p.numel() for p in self.model_.parameters() if p.requires_grad))

    def architecture_str(self) -> str:
        """Chuỗi mô tả kiến trúc mạng ngắn gọn."""
        in_dim = getattr(self, "n_features_in_", 12)
        hidden_part = " -> ".join(f"Linear({u}, ReLU)" for u in self.hidden_layers)
        return f"Input({in_dim}) -> {hidden_part} -> Linear(1)"


def save_pytorch_mlp(mlp_est: MLPRegressorPyTorch, path: Path) -> Path:
    """Lưu trọng số (state_dict) và siêu tham số mạng MLP PyTorch ra tệp .pt."""
    out_p = Path(path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "input_dim": int(mlp_est.n_features_in_),
        "params": {
            "hidden_layers": [int(u) for u in mlp_est.hidden_layers],
            "learning_rate": float(mlp_est.learning_rate),
            "epochs": int(mlp_est.epochs),
            "batch_size": int(mlp_est.batch_size),
            "weight_decay": float(mlp_est.weight_decay),
            "random_state": int(mlp_est.random_state),
        },
        "state_dict": mlp_est.model_.state_dict(),
    }
    torch.save(checkpoint, out_p)
    return out_p


def load_pytorch_mlp(path: Path) -> MLPRegressorPyTorch:
    """Nạp lại mô hình MLP PyTorch đã lưu từ tệp .pt (an toàn với weights_only=True)."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    params = dict(ckpt["params"])
    params["hidden_layers"] = tuple(params["hidden_layers"])
    est = MLPRegressorPyTorch(**params)
    est.n_features_in_ = int(ckpt["input_dim"])
    est.model_ = build_mlp_network(est.n_features_in_, est.hidden_layers)
    est.model_.load_state_dict(ckpt["state_dict"])
    est.model_.eval()
    return est
