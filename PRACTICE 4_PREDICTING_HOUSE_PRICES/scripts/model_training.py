import os
from pathlib import Path
import sys
import time
import joblib
import numpy as np
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import RANDOM_STATE, SAVED_MODELS_DIR
from models.algorithms import (
    LinearRegressionScratch,
    DecisionTreeRegressorScratch,
    RandomForestRegressorScratch
)

tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


def build_mlp_model(input_dim: int = 13) -> Sequential:
    """
    Xây dựng kiến trúc Multilayer Perceptron (MLP) theo đúng đặc tả PDF:
    - Lớp ẩn 1: 32 nơ-ron, hàm kích hoạt ReLU
    - Lớp ẩn 2: 16 nơ-ron, hàm kích hoạt ReLU
    - Lớp đầu ra: 1 nơ-ron, tuyến tính (Linear)
    - Bộ tối ưu: Adam, Hàm mất mát: Mean Squared Error (MSE)
    """
    model = Sequential([
        Dense(32, activation="relu", input_dim=input_dim, name="dense_hidden_1"),
        Dense(16, activation="relu", name="dense_hidden_2"),
        Dense(1, activation="linear", name="dense_output")
    ], name="MLP_House_Price_Regressor")

    model.compile(
        optimizer="adam",
        loss="mean_squared_error",
        metrics=["mae"]
    )
    return model


def train_mlp_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 100,
    batch_size: int = 32,
    verbose: int = 0
):
    """Huấn luyện mô hình MLP và thu thập lịch sử học tập (loss/val_loss, mae/val_mae)."""
    tf.random.set_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    model = build_mlp_model(input_dim=X_train.shape[1])

    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        verbose=verbose
    )
    return model, history


def train_and_save_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 100,
    batch_size: int = 32,
    verbose: int = 0
) -> dict:
    """
    Huấn luyện đồng bộ cả 4 mô hình (MLP Keras + 3 mô hình Scratch Nhóm 3),
    đánh giá 5-Fold Cross-Validation trên tập Train và lưu hiện vật vào models/saved_models/.
    """
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    training_records = []

    # 1. Huấn luyện MLP Keras
    t0 = time.time()
    mlp_model, history = train_mlp_model(
        X_train, y_train, X_val, y_val,
        epochs=epochs, batch_size=batch_size, verbose=verbose
    )
    mlp_time = round(time.time() - t0, 3)
    mlp_path = SAVED_MODELS_DIR / "mlp_house_price.h5"
    mlp_model.save(mlp_path)

    y_tr_mlp = mlp_model.predict(X_train, verbose=0).ravel()
    mlp_train_r2 = float(r2_score(y_train, y_tr_mlp))
    mlp_train_rmse = float(np.sqrt(mean_squared_error(y_train, y_tr_mlp)))

    training_records.append({
        "model_name": "Multilayer Perceptron (Keras)",
        "architecture": "Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(1, Linear)",
        "train_r2": round(mlp_train_r2, 4),
        "train_rmse": round(mlp_train_rmse, 4),
        "train_time_sec": mlp_time,
        "saved_file": mlp_path.name
    })

    # 2. Huấn luyện 3 mô hình Scratch Nhóm 3
    scratch_specs = [
        (
            "Random Forest (Scratch Nhóm 3)",
            RandomForestRegressorScratch(n_estimators=50, max_depth=6, random_state=RANDOM_STATE),
            "random_forest.joblib",
            "n_estimators=50, max_depth=6, max_features='sqrt'"
        ),
        (
            "Decision Tree (Scratch Nhóm 3)",
            DecisionTreeRegressorScratch(max_depth=5, random_state=RANDOM_STATE),
            "decision_tree.joblib",
            "max_depth=5, min_samples_split=10, min_samples_leaf=5"
        ),
        (
            "Linear Regression (Scratch Nhóm 3)",
            LinearRegressionScratch(method="normal_equation"),
            "linear_regression.joblib",
            "method='normal_equation', l2=1e-4"
        )
    ]

    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for name, est, filename, hyper_str in scratch_specs:
        t0 = time.time()
        est.fit(X_train, y_train)
        fit_time = round(time.time() - t0, 3)

        save_p = SAVED_MODELS_DIR / filename
        joblib.dump(est, save_p)

        y_tr_pred = est.predict(X_train)
        tr_r2 = float(r2_score(y_train, y_tr_pred))
        tr_rmse = float(np.sqrt(mean_squared_error(y_train, y_tr_pred)))

        # 5-Fold CV trên tập Train
        cv_r2s = []
        for tr_idx, val_idx in kf.split(X_train):
            fold_est = est.__class__(**est.get_params())
            fold_est.fit(X_train[tr_idx], y_train[tr_idx])
            p_val = fold_est.predict(X_train[val_idx])
            cv_r2s.append(float(r2_score(y_train[val_idx], p_val)))

        training_records.append({
            "model_name": name,
            "architecture": hyper_str,
            "train_r2": round(tr_r2, 4),
            "train_rmse": round(tr_rmse, 4),
            "cv_r2_mean": round(float(np.mean(cv_r2s)), 4),
            "cv_r2_std": round(float(np.std(cv_r2s)), 4),
            "train_time_sec": fit_time,
            "saved_file": filename
        })

    return {
        "mlp_model": mlp_model,
        "history": history.history,
        "training_records": training_records
    }
