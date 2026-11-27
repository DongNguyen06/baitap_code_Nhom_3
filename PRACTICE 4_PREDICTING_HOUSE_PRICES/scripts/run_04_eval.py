"""
Chặng 04: Đánh giá độc lập 4 mô hình (MLP PyTorch + 3 mô hình Scratch đã tinh chỉnh) trên tập Test.
Xuất bảng đối chuẩn 5 độ đo, 3 biểu đồ (model_02..04), metadata.json và best_model.joblib.
"""
from datetime import datetime
import json
import logging
from pathlib import Path
import sys
import time
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.common import (
    FEATURE_NAMES,
    FEATURE_VI_MAP,
    LOGS_DIR,
    MLP_MODEL_PATH,
    OUTPUTS_DIR,
    SAVED_MODELS_DIR,
    TRAIN_TEST_JOBLIB,
    require_files,
    save_stage_result,
)
from scripts.logger_utils import setup_logger, timed
from scripts.model_evaluation import (
    calculate_metrics,
    export_model_metadata,
    plot_actual_vs_predicted_grid,
    plot_performance_comparison,
    plot_residuals_grid,
)
from scripts.model_training import load_pytorch_mlp


def _measure_latency_ms_per_sample(predict_fn, X_test: np.ndarray, min_repeats: int = 20) -> float:
    """Đo thời gian suy luận chính xác (ms/mẫu) bằng time.perf_counter() (tự tăng lượt lặp nếu mô hình quá nhanh)."""
    _ = predict_fn(X_test)
    repeats = min_repeats
    while True:
        t0 = time.perf_counter()
        for _ in range(repeats):
            _ = predict_fn(X_test)
        elapsed_s = time.perf_counter() - t0
        if elapsed_s >= 0.01 or repeats >= 2000:
            break
        repeats *= 5
    return round((elapsed_s * 1000.0) / (repeats * len(X_test)), 6)


def run_evaluation(extra_handler: logging.Handler = None) -> dict:
    """Chặng 04: Nạp 4 mô hình đã huấn luyện, đánh giá độc lập trên tập Test và xuất hiện vật."""
    t_start = time.time()
    started_at = datetime.now().isoformat()
    logger, log_file = setup_logger(log_dir=LOGS_DIR, prefix="run_04_eval", extra_handler=extra_handler)

    logger.info("=" * 80)
    logger.info("STAGE 04: ĐÁNH GIÁ ĐỘC LẬP 5 ĐỘ ĐO TRÊN TẬP TEST (MLP PYTORCH vs 3 SCRATCH)")
    logger.info(f"Tệp nhật ký chặng 4: {log_file.name}")
    logger.info("=" * 80)

    req = [
        TRAIN_TEST_JOBLIB,
        MLP_MODEL_PATH,
        SAVED_MODELS_DIR / "random_forest.joblib",
        SAVED_MODELS_DIR / "decision_tree.joblib",
        SAVED_MODELS_DIR / "linear_regression.joblib",
    ]
    require_files(logger, req, hint="Hãy chạy run_02_fe.py và run_03_train.py trước.")
    timings = {}

    with timed(logger, "Nạp tập kiểm thử độc lập (X_test, y_test) từ train_test_data.joblib") as b1:
        bundle = joblib.load(TRAIN_TEST_JOBLIB)
        X_test = bundle["X_test"]
        y_test = bundle["y_test"]
        feat_names = bundle.get("feature_names", FEATURE_NAMES)
        logger.info(f"Tập kiểm thử (Hold-out Test): {X_test.shape[0]} mẫu x {X_test.shape[1]} đặc trưng")
    timings["load_data_sec"] = b1.elapsed

    results = {}

    with timed(logger, "Nạp MLP PyTorch (mlp_house_price.pt) và suy luận trên tập Test") as b2:
        mlp_model = load_pytorch_mlp(MLP_MODEL_PATH)
        y_pred_mlp = mlp_model.predict(X_test)
        inf_ms_mlp = _measure_latency_ms_per_sample(mlp_model.predict, X_test)
        results["Multilayer Perceptron (PyTorch)"] = {
            "y_pred": y_pred_mlp,
            "metrics": calculate_metrics(y_test, y_pred_mlp),
            "type": "Deep Learning (PyTorch)",
            "latency_ms": inf_ms_mlp,
        }
    timings["eval_mlp_sec"] = b2.elapsed

    with timed(logger, "Nạp 3 mô hình Scratch đã tinh chỉnh (.joblib) và suy luận trên tập Test") as b3:
        scratch_files = [
            ("Random Forest (Scratch Nhóm 3)", SAVED_MODELS_DIR / "random_forest.joblib"),
            ("Decision Tree (Scratch Nhóm 3)", SAVED_MODELS_DIR / "decision_tree.joblib"),
            ("Linear Regression (Scratch Nhóm 3)", SAVED_MODELS_DIR / "linear_regression.joblib"),
        ]
        rf_model_loaded = None
        for name, job_path in scratch_files:
            est = joblib.load(job_path)
            if "Random Forest" in name:
                rf_model_loaded = est
            y_pred_s = est.predict(X_test)
            inf_ms = _measure_latency_ms_per_sample(est.predict, X_test)
            results[name] = {
                "y_pred": y_pred_s,
                "metrics": calculate_metrics(y_test, y_pred_s),
                "type": "Scratch Algorithm",
                "latency_ms": inf_ms,
            }
    timings["eval_scratch_sec"] = b3.elapsed

    # Tổng hợp bảng so sánh & thống kê phần dư từng mô hình
    table_rows = []
    residual_stats = []
    for name, data in results.items():
        m = data["metrics"]
        res_arr = y_test - data["y_pred"]
        table_rows.append({
            "Mô hình": name,
            "Phân loại": data["type"],
            "R2": m["R2"],
            "RMSE ($1000s)": m["RMSE"],
            "MAE ($1000s)": m["MAE"],
            "MSE": m["MSE"],
            "MAPE (%)": f"{m['MAPE (%)']:.2f}%",
            "Latency (ms/mẫu)": data["latency_ms"],
        })
        residual_stats.append({
            "Mô hình": name,
            "mean_residual": round(float(res_arr.mean()), 4),
            "std_residual": round(float(res_arr.std()), 4),
            "max_abs_error": round(float(np.max(np.abs(res_arr))), 4),
        })

    eval_df = pd.DataFrame(table_rows)
    eval_df = eval_df.sort_values(by=["R2", "RMSE ($1000s)"], ascending=[False, True]).reset_index(drop=True)

    # Sắp xếp lại thứ tự results theo thứ tự xếp hạng để biểu đồ rõ ràng
    ordered_results = {name: results[name] for name in eval_df["Mô hình"].tolist()}

    logger.info("\n" + "=" * 92)
    logger.info(f"BẢNG SO SÁNH 5 ĐỘ ĐO CỦA 4 MÔ HÌNH TRÊN TẬP KIỂM THỬ ĐỘC LẬP ({len(y_test)} MẪU)")
    logger.info("=" * 92)
    for line in eval_df.to_string(index=False).split("\n"):
        logger.info(line)
    logger.info("=" * 92)

    eval_dir = OUTPUTS_DIR / "evaluations"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_csv_path = eval_dir / "benchmark_comparison.csv"
    eval_df.to_csv(eval_csv_path, index=False)
    logger.info(f"-> Đã lưu bảng so sánh: {eval_csv_path.name}")

    # Trích xuất mức độ quan trọng của 12 đặc trưng (kèm chú thích tiếng Việt) từ Random Forest Scratch
    top_features = []
    if rf_model_loaded is not None and hasattr(rf_model_loaded, "feature_importances_"):
        imps = rf_model_loaded.feature_importances_
        pairs = sorted(zip(feat_names, imps), key=lambda x: x[1], reverse=True)
        top_features = [
            {
                "feature": f,
                "vi_meaning": FEATURE_VI_MAP.get(f, ""),
                "importance": round(float(val), 4),
            }
            for f, val in pairs
        ]

    with timed(logger, "Đóng gói metadata.json và best_model.joblib (tự động chọn)") as b4:
        meta_path = export_model_metadata(eval_df, top_features)
        logger.info(f"-> Đã lưu siêu dữ liệu mô hình: {meta_path.name}")
    timings["export_metadata_sec"] = b4.elapsed

    with timed(logger, "Vẽ bộ 3 biểu đồ đánh giá mô hình (model_02, model_03, model_04)") as b5:
        p2 = plot_actual_vs_predicted_grid(ordered_results, y_test, "model_02_actual_vs_predicted.png")
        p3 = plot_residuals_grid(ordered_results, y_test, "model_03_residuals.png")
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
            "framework": "PyTorch + NumPy Scratch",
            "test_samples": int(len(y_test)),
            "models_evaluated": len(eval_df),
            "selection_criterion": "R2 cao nhất (ưu tiên RMSE thấp hơn nếu hòa)",
            "metrics_list": ["R2", "RMSE ($1000s)", "MAE ($1000s)", "MSE", "MAPE (%)"],
        },
        "metrics": {
            "test_samples": int(len(y_test)),
            "best_model": str(best_row["Mô hình"]),
            "best_r2": float(best_row["R2"]),
            "best_rmse": float(best_row["RMSE ($1000s)"]),
            "best_mae": float(best_row["MAE ($1000s)"]),
            "best_mse": float(best_row["MSE"]),
            "best_mape": str(best_row["MAPE (%)"]),
            "best_latency_ms": float(best_row["Latency (ms/mẫu)"]),
        },
        "tables": {
            "benchmark_summary": eval_df.to_dict(orient="records"),
            "residual_stats": residual_stats,
            "top_features": top_features,
        },
        "figures": [p2.name, p3.name, p4.name],
        "timings": timings,
        "benchmark_summary": eval_df.to_dict(orient="records"),
        "best_model": str(best_row["Mô hình"]),
        "best_r2": float(best_row["R2"]),
        "eval_csv": str(eval_csv_path),
    })

    if extra_handler is None:
        import scripts.report_builder as report_builder
        report_builder.build_report_04()
        report_builder.build_run_log_page()
        report_builder.build_index()

    logger.info(f"✔ Đã lưu phong bì kết quả Chặng 04: {envelope.name} ({duration:.2f}s)\n")
    with open(envelope, "r", encoding="utf-8") as f:
        return json.load(f)


def main(extra_handler: logging.Handler = None):
    return run_evaluation(extra_handler=extra_handler)


if __name__ == "__main__":
    run_evaluation()
