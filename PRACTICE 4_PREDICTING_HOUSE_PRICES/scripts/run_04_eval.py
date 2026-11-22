from datetime import datetime
import json
import logging
import os
from pathlib import Path
import sys
import time
import joblib
import numpy as np
import pandas as pd

os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from tensorflow.keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import (
    PROCESSED_DIR, SAVED_MODELS_DIR, OUTPUTS_DIR, LOGS_DIR,
    FEATURE_NAMES, RANDOM_STATE, save_stage_result, require_files
)
from scripts.model_evaluation import (
    calculate_metrics,
    plot_actual_vs_predicted_grid,
    plot_residuals_grid,
    plot_performance_comparison,
    export_model_metadata
)
from scripts.logger_utils import setup_logger, timed
from models.algorithms import (
    LinearRegressionScratch,
    DecisionTreeRegressorScratch,
    RandomForestRegressorScratch
)


def run_evaluation(extra_handler: logging.Handler = None):
    """Chặng 04: Đánh giá độc lập 4 mô hình (MLP Keras + 3 Scratch Nhóm 3) trên tập Test & xuất 3 biểu đồ + metadata.json."""
    t_start = time.time()
    started_at = datetime.now().isoformat()
    logger, log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_04_eval", extra_handler=extra_handler)

    logger.info("=" * 75)
    logger.info("STAGE 04: ĐỐI CHUẨN ĐA CHIỀU 5 ĐỘ ĐO & ĐÁNH GIÁ MÔ HÌNH (TASK 6)")
    logger.info(f"Tệp nhật ký chặng 4: {log_file.name}")
    logger.info("=" * 75)

    req = [
        PROCESSED_DIR / "X_train_scaled.npy",
        PROCESSED_DIR / "X_test_scaled.npy",
        PROCESSED_DIR / "y_train.npy",
        PROCESSED_DIR / "y_test.npy",
        SAVED_MODELS_DIR / "mlp_house_price.h5"
    ]
    require_files(logger, req, hint="Hãy chạy run_02_fe.py và run_03_train.py trước.")
    timings = {}

    with timed(logger, "Nạp dữ liệu Train/Test từ data/processed/") as b1:
        X_train = np.load(PROCESSED_DIR / "X_train_scaled.npy")
        X_test = np.load(PROCESSED_DIR / "X_test_scaled.npy")
        y_train = np.load(PROCESSED_DIR / "y_train.npy")
        y_test = np.load(PROCESSED_DIR / "y_test.npy")
    timings["load_data_sec"] = b1.elapsed

    results = {}

    with timed(logger, "Nạp mô hình MLP Keras và suy luận trên tập Test (102 mẫu)") as b2:
        mlp_model = load_model(SAVED_MODELS_DIR / "mlp_house_price.h5")
        t_inf0 = time.time()
        y_pred_mlp = mlp_model.predict(X_test, verbose=0).ravel()
        inf_ms_mlp = round((time.time() - t_inf0) * 1000 / len(X_test), 4)
        results["Multilayer Perceptron (Keras)"] = {
            "y_pred": y_pred_mlp,
            "metrics": calculate_metrics(y_test, y_pred_mlp),
            "type": "Deep Learning",
            "latency_ms": inf_ms_mlp
        }
    timings["eval_mlp_sec"] = b2.elapsed

    with timed(logger, "Nạp / Huấn luyện 3 mô hình Scratch Nhóm 3 (models.algorithms)") as b3:
        scratch_configs = [
            (
                "Random Forest (Scratch Nhóm 3)",
                SAVED_MODELS_DIR / "random_forest.joblib",
                lambda: RandomForestRegressorScratch(n_estimators=50, max_depth=6, random_state=RANDOM_STATE)
            ),
            (
                "Decision Tree (Scratch Nhóm 3)",
                SAVED_MODELS_DIR / "decision_tree.joblib",
                lambda: DecisionTreeRegressorScratch(max_depth=5, random_state=RANDOM_STATE)
            ),
            (
                "Linear Regression (Scratch Nhóm 3)",
                SAVED_MODELS_DIR / "linear_regression.joblib",
                lambda: LinearRegressionScratch(method="normal_equation")
            )
        ]

        rf_model_loaded = None
        for name, job_path, factory in scratch_configs:
            if job_path.exists():
                est = joblib.load(job_path)
            else:
                est = factory()
                est.fit(X_train, y_train)
                joblib.dump(est, job_path)

            if "Random Forest" in name:
                rf_model_loaded = est

            t_inf0 = time.time()
            y_pred_s = est.predict(X_test)
            inf_ms = round((time.time() - t_inf0) * 1000 / len(X_test), 4)
            results[name] = {
                "y_pred": y_pred_s,
                "metrics": calculate_metrics(y_test, y_pred_s),
                "type": "Scratch Algorithm",
                "latency_ms": inf_ms
            }
    timings["eval_scratch_sec"] = b3.elapsed

    # Tổng hợp bảng kết quả
    table_rows = []
    for name, data in results.items():
        m = data["metrics"]
        table_rows.append({
            "Mô hình": name,
            "Phân loại": data["type"],
            "R2": m["R2"],
            "RMSE ($1000s)": m["RMSE"],
            "MAE ($1000s)": m["MAE"],
            "MSE": m["MSE"],
            "MAPE (%)": f"{m['MAPE (%)']:.2f}%",
            "Latency (ms/mẫu)": data["latency_ms"]
        })

    eval_df = pd.DataFrame(table_rows)
    eval_df = eval_df.sort_values(by="R2", ascending=False).reset_index(drop=True)

    logger.info("\n" + "=" * 85)
    logger.info("BẢNG TỔNG HỢP SO SÁNH HIỆU NĂNG 4 MÔ HÌNH TRÊN TẬP KIỂM THỬ (TEST SET - 102 MẪU)")
    logger.info("=" * 85)
    for line in eval_df.to_string(index=False).split("\n"):
        logger.info(line)
    logger.info("=" * 85)

    eval_dir = OUTPUTS_DIR / "evaluations"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_csv_path = eval_dir / "benchmark_comparison.csv"
    eval_df.to_csv(eval_csv_path, index=False)
    logger.info(f"-> Đã lưu bảng so sánh: {eval_csv_path.name}")

    # Trích xuất mức độ quan trọng đặc trưng từ Random Forest Scratch
    top_features = []
    if rf_model_loaded is not None and hasattr(rf_model_loaded, "feature_importances_"):
        imps = rf_model_loaded.feature_importances_
        pairs = sorted(zip(FEATURE_NAMES, imps), key=lambda x: x[1], reverse=True)
        top_features = [{"feature": f, "importance": round(float(val), 4)} for f, val in pairs]

    with timed(logger, "Đóng gói metadata.json và best_model.joblib vào models/saved_models/") as b4:
        meta_path = export_model_metadata(eval_df, top_features)
        logger.info(f"-> Đã lưu siêu dữ liệu mô hình: {meta_path.name}")
    timings["export_metadata_sec"] = b4.elapsed

    with timed(logger, "Vẽ bộ 3 biểu đồ đánh giá mô hình (model_02, model_03, model_04)") as b5:
        p2 = plot_actual_vs_predicted_grid(results, y_test, "model_02_actual_vs_predicted.png")
        p3 = plot_residuals_grid(results, y_test, "model_03_residuals.png")
        p4 = plot_performance_comparison(eval_df, "model_04_performance_comparison.png")
        logger.info(f"-> Đã lưu biểu đồ: {p2.name}, {p3.name}, {p4.name}")
    timings["plotting_sec"] = b5.elapsed

    duration = round(time.time() - t_start, 2)
    best_row = eval_df.iloc[0].to_dict()
    envelope = save_stage_result("04", {
        "status": "success",
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(),
        "duration_sec": duration,
        "log_file": str(log_file),
        "config": {
            "test_samples": int(len(y_test)),
            "models_evaluated": len(eval_df),
            "metrics_list": ["R2", "RMSE ($1000s)", "MAE ($1000s)", "MSE", "MAPE (%)"]
        },
        "metrics": {
            "best_model": str(best_row["Mô hình"]),
            "best_r2": float(best_row["R2"]),
            "best_rmse": float(best_row["RMSE ($1000s)"]),
            "best_mae": float(best_row["MAE ($1000s)"]),
            "best_mse": float(best_row["MSE"]),
            "best_mape": str(best_row["MAPE (%)"])
        },
        "tables": {
            "benchmark_summary": eval_df.to_dict(orient="records"),
            "top_features": top_features
        },
        "figures": [p2.name, p3.name, p4.name],
        "timings": timings,
        "benchmark_summary": eval_df.to_dict(orient="records"),
        "best_model": str(best_row["Mô hình"]),
        "best_r2": float(best_row["R2"]),
        "eval_csv": str(eval_csv_path)
    })

    logger.info(f"✔ Đã lưu phong bì kết quả Chặng 04: {envelope.name} ({duration:.2f}s)\n")
    with open(envelope, "r", encoding="utf-8") as f:
        return json.load(f)


def main(extra_handler: logging.Handler = None):
    return run_evaluation(extra_handler=extra_handler)


if __name__ == "__main__":
    run_evaluation()
