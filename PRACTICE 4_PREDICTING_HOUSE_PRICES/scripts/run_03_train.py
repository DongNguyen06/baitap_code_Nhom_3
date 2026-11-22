from datetime import datetime
import json
import logging
from pathlib import Path
import sys
import time
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import (
    PROCESSED_DIR, SAVED_MODELS_DIR, LOGS_DIR,
    save_stage_result, require_files
)
from scripts.model_training import train_and_save_all_models
from scripts.model_evaluation import plot_mlp_learning_curve
from scripts.logger_utils import setup_logger, timed


def run_training(epochs: int = 100, batch_size: int = 32, verbose: int = 0, extra_handler: logging.Handler = None):
    """Chặng 03: Huấn luyện MLP Keras (100 Epochs) + 3 mô hình Scratch Nhóm 3 và vẽ Learning Curve."""
    t_start = time.time()
    started_at = datetime.now().isoformat()
    logger, log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_03_train", extra_handler=extra_handler)

    logger.info("=" * 75)
    logger.info("STAGE 03: HUẤN LUYỆN MẠNG NƠ-RON MLP (KERAS) & 3 MÔ HÌNH HỒI QUY SCRATCH")
    logger.info(f"Tệp nhật ký chặng 3: {log_file.name}")
    logger.info(f"Cấu hình MLP: Epochs = {epochs} | Batch size = {batch_size} | Optimizer = Adam | Loss = MSE")
    logger.info("=" * 75)

    req = [
        PROCESSED_DIR / "X_train_scaled.npy",
        PROCESSED_DIR / "X_test_scaled.npy",
        PROCESSED_DIR / "y_train.npy",
        PROCESSED_DIR / "y_test.npy"
    ]
    require_files(logger, req, hint="Hãy chạy run_02_fe.py trước.")
    timings = {}

    with timed(logger, "Nạp mảng dữ liệu đã chuẩn hóa từ data/processed/") as b1:
        X_train = np.load(PROCESSED_DIR / "X_train_scaled.npy")
        X_test = np.load(PROCESSED_DIR / "X_test_scaled.npy")
        y_train = np.load(PROCESSED_DIR / "y_train.npy")
        y_test = np.load(PROCESSED_DIR / "y_test.npy")
        logger.info(f"Kích thước tập Train: {X_train.shape} | Tập Test: {X_test.shape}")
    timings["load_data_sec"] = b1.elapsed

    with timed(logger, f"Huấn luyện MLP Keras ({epochs} Epochs) & 3 mô hình Scratch + 5-Fold CV") as b2:
        train_out = train_and_save_all_models(
            X_train, y_train, X_test, y_test,
            epochs=epochs, batch_size=batch_size, verbose=verbose
        )
        history = train_out["history"]
        records = train_out["training_records"]
        mlp_model = train_out["mlp_model"]

        final_train_mse = float(history["loss"][-1])
        final_val_mse = float(history["val_loss"][-1])
        final_train_mae = float(history["mae"][-1])
        final_val_mae = float(history["val_mae"][-1])
        logger.info(f"MLP Final Train MSE: {final_train_mse:.4f} | Final Val MSE: {final_val_mse:.4f}")
        for rec in records:
            cv_str = f" | 5-Fold CV R²: {rec['cv_r2_mean']:.4f} ± {rec['cv_r2_std']:.4f}" if "cv_r2_mean" in rec else ""
            logger.info(f"  • {rec['model_name']:<35} -> Train R²: {rec['train_r2']:.4f}{cv_str} ({rec['saved_file']})")
    timings["training_all_models_sec"] = b2.elapsed

    with timed(logger, "Đánh giá nhanh MLP trên tập kiểm thử") as b3:
        test_eval = mlp_model.evaluate(X_test, y_test, verbose=0)
        test_loss, test_mae = float(test_eval[0]), float(test_eval[1])
        logger.info(f"Kết quả MLP Test Loss (MSE): {test_loss:.4f} | Test MAE: {test_mae:.4f} ($1,000s)")
    timings["quick_eval_sec"] = b3.elapsed

    with timed(logger, "Trực quan hóa đường cong học tập (model_01_mlp_learning_curve.png)") as b4:
        curve_path = plot_mlp_learning_curve(history, "model_01_mlp_learning_curve.png")
        logger.info(f"-> Đã lưu đồ thị quá trình học: {curve_path.name}")
    timings["plot_curve_sec"] = b4.elapsed

    duration = round(time.time() - t_start, 2)
    envelope = save_stage_result("03", {
        "status": "success",
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(),
        "duration_sec": duration,
        "log_file": str(log_file),
        "config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "optimizer": "Adam",
            "loss_function": "MSE",
            "mlp_architecture": "Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(1, Linear)",
            "total_params": int(mlp_model.count_params())
        },
        "metrics": {
            "final_train_mse": round(final_train_mse, 4),
            "final_val_mse": round(final_val_mse, 4),
            "final_train_mae": round(final_train_mae, 4),
            "final_val_mae": round(final_val_mae, 4),
            "test_mse": round(test_loss, 4),
            "test_mae": round(test_mae, 4),
            "total_models_trained": len(records)
        },
        "tables": {
            "training_records": records,
            "history_tail": {
                "epochs": list(range(max(1, epochs - 9), epochs + 1)),
                "loss": [round(float(x), 4) for x in history["loss"][-10:]],
                "val_loss": [round(float(x), 4) for x in history["val_loss"][-10:]],
                "mae": [round(float(x), 4) for x in history["mae"][-10:]],
                "val_mae": [round(float(x), 4) for x in history["val_mae"][-10:]]
            }
        },
        "figures": [curve_path.name],
        "timings": timings,
        "epochs": epochs,
        "batch_size": batch_size,
        "test_mse": round(test_loss, 4),
        "test_mae": round(test_mae, 4),
        "model_file": str(SAVED_MODELS_DIR / "mlp_house_price.h5"),
        "figure_file": str(curve_path)
    })

    logger.info(f"✔ Đã lưu phong bì kết quả Chặng 03: {envelope.name} ({duration:.2f}s)\n")
    with open(envelope, "r", encoding="utf-8") as f:
        return json.load(f)


def main(extra_handler: logging.Handler = None):
    return run_training(extra_handler=extra_handler)


if __name__ == "__main__":
    run_training()
