"""
Chặng 03: Huấn luyện, kiểm định chéo 5-Fold CV (5 độ đo) & tìm siêu tham số cho MLP PyTorch và 3 mô hình Scratch.
Tuyệt đối không nạp hay chạm tập Test ở Chặng 3 để chống rò rỉ dữ liệu 100%.
"""
from datetime import datetime
import json
import logging
from pathlib import Path
import sys
import time
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import (
    LOGS_DIR,
    MLP_MODEL_PATH,
    RANDOM_STATE,
    TRAIN_TEST_JOBLIB,
    require_files,
    save_stage_result,
)
from scripts.logger_utils import setup_logger, timed
from scripts.model_evaluation import plot_mlp_learning_curve
from scripts.model_training import (
    evaluate_cv_models,
    get_default_models,
    get_default_param_grids,
    tune_and_train_all_models,
)


def run_training(cv_splits: int = 5, extra_handler: logging.Handler = None) -> dict:
    """Chặng 03: 5-Fold CV mặc định -> GridSearchCV cho cả 4 mô hình -> 5-Fold CV sau tối ưu -> Learning Curve nội bộ -> Fit 100% Train."""
    t_start = time.time()
    started_at = datetime.now().isoformat()
    logger, log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_03_train", extra_handler=extra_handler)

    logger.info("=" * 80)
    logger.info("STAGE 03: HUẤN LUYỆN & TÌM SIÊU THAM SỐ (MLP PYTORCH + 3 MÔ HÌNH SCRATCH)")
    logger.info(f"Tệp nhật ký chặng 3: {log_file.name}")
    logger.info("Nguyên tắc: Chỉ dùng tập Train (StandardScaler fit bên trong từng fold, không chạm Test)")
    logger.info("=" * 80)

    require_files(logger, [TRAIN_TEST_JOBLIB], hint="Hãy chạy python scripts/run_02_fe.py trước.")
    timings = {}

    with timed(logger, "Nạp tập Train (chưa và đã chuẩn hóa) từ data/processed/train_test_data.joblib") as b1:
        bundle = joblib.load(TRAIN_TEST_JOBLIB)
        X_train_raw = bundle["X_train_raw"]
        X_train_scaled = bundle["X_train"]
        y_train = bundle["y_train"]
        logger.info(f"Tập Train nạp vào: {X_train_raw.shape[0]} mẫu x {X_train_raw.shape[1]} đặc trưng (KHÔNG nạp tập Test)")
    timings["load_data_sec"] = b1.elapsed

    with timed(logger, f"Mục 1 — Kiểm định chéo {cv_splits}-Fold CV (tham số mặc định, đủ 5 độ đo)") as b2:
        default_models = get_default_models()
        cv_default_summary = evaluate_cv_models(
            default_models, X_train_raw, y_train, cv=cv_splits, random_state=RANDOM_STATE,
            logger=logger, stage_label="mặc định",
        )
    timings["cv_default_sec"] = b2.elapsed

    with timed(logger, f"Mục 2–5 — GridSearchCV, chấm lại {cv_splits}-Fold CV, Hội tụ MLP & Fit 100% Train") as b3:
        tune_out = tune_and_train_all_models(
            X_train_raw=X_train_raw,
            X_train_scaled=X_train_scaled,
            y_train=y_train,
            cv=cv_splits,
            random_state=RANDOM_STATE,
            logger=logger,
        )
        gs_summary = tune_out["grid_search_summary"]
        history = tune_out["mlp_history"]
    timings["tuning_and_fit_sec"] = b3.elapsed

    with timed(logger, "Vẽ đường cong học tập MLP PyTorch (model_01_mlp_learning_curve.png)") as b4:
        curve_path = plot_mlp_learning_curve(history, "model_01_mlp_learning_curve.png")
        logger.info(f"-> Đã lưu đồ thị quá trình học: {curve_path.name}")
    timings["plot_curve_sec"] = b4.elapsed

    best_cv_row = gs_summary[0]
    param_grids_clean = {
        name: {
            k.replace("regressor__", ""): [list(v) if isinstance(v, tuple) else v for v in vals]
            for k, vals in grid.items()
        }
        for name, grid in get_default_param_grids().items()
    }
    total_epochs = len(history["loss"])

    duration = round(time.time() - t_start, 2)
    envelope = save_stage_result("03", {
        "status": "success",
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(),
        "duration_sec": duration,
        "log_file": str(log_file),
        "config": {
            "framework": "PyTorch",
            "cv_splits": cv_splits,
            "random_state": RANDOM_STATE,
            "mlp_architecture": tune_out["mlp_architecture"],
            "mlp_total_params": tune_out["mlp_total_params"],
            "mlp_best_params": tune_out["mlp_best_params"],
            "mlp_learning_curve_mode": tune_out["mlp_learning_curve_mode"],
            "optimizer": "Adam",
            "loss_function": "MSELoss",
            "leakage_free_cv": True,
        },
        "metrics": {
            "models_count": len(gs_summary),
            "cv_splits": cv_splits,
            "train_samples_used": int(len(y_train)),
            "best_cv_model": best_cv_row["Mô hình"],
            "best_cv_r2": best_cv_row["Best CV R2"],
            "best_cv_rmse": best_cv_row["Best CV RMSE ($1000s)"],
            "best_cv_mae": best_cv_row["Best CV MAE ($1000s)"],
            "best_cv_mse": best_cv_row["Best CV MSE"],
            "best_cv_mape": best_cv_row["Best CV MAPE (%)"],
            "mlp_epochs": total_epochs,
            "final_train_mse": round(float(history["loss"][-1]), 4),
            "final_val_mse": round(float(history["val_loss"][-1]), 4),
            "final_train_mae": round(float(history["mae"][-1]), 4),
            "final_val_mae": round(float(history["val_mae"][-1]), 4),
        },
        "tables": {
            "cv_summary": cv_default_summary,
            "grid_search_summary": gs_summary,
            "param_grids": param_grids_clean,
            "history_milestones": tune_out["mlp_history_milestones"],
            "history_tail": {
                "epochs": list(range(max(1, total_epochs - 9), total_epochs + 1)),
                "loss": [round(float(x), 4) for x in history["loss"][-10:]],
                "val_loss": [round(float(x), 4) for x in history["val_loss"][-10:]],
                "mae": [round(float(x), 4) for x in history["mae"][-10:]],
                "val_mae": [round(float(x), 4) for x in history["val_mae"][-10:]],
            },
        },
        "figures": [curve_path.name],
        "timings": timings,
        "model_file": str(MLP_MODEL_PATH),
        "figure_file": str(curve_path),
    })

    # Nếu chạy lẻ script này thì tự cập nhật báo cáo Chặng 3, nhật ký và trang chủ
    if extra_handler is None:
        import scripts.report_builder as report_builder
        report_builder.build_report_03()
        report_builder.build_run_log_page()
        report_builder.build_index()

    logger.info(f"✔ Đã lưu phong bì kết quả Chặng 03: {envelope.name} ({duration:.2f}s)\n")
    with open(envelope, "r", encoding="utf-8") as f:
        return json.load(f)


def main(extra_handler: logging.Handler = None):
    return run_training(extra_handler=extra_handler)


if __name__ == "__main__":
    run_training()
